"""曲线试比单的持久化、逐段执行与续跑服务。

关键约束：
- 创建时把训练批/留出批（样本编号 + 全量行指纹）、预定区间、候选规格与单调性
  配置全部冻结进 ``curve_trials`` / ``curve_segments``；
- 执行按区间逐段计算、逐段提交，已完成（complete/missing）的段永不重算；
- ``resume`` 只拾取 ``pending`` 段（即中断时从未算完的区间），且不接受任何
  新的训练批、留出批或区间参数，从根上保证“重试不改换批与区间”。
"""

from __future__ import annotations

import hashlib
import json
import logging

from fastapi import HTTPException
from sqlalchemy import select

from src.business.curve_compare import (
    CONCLUSION_RECOMMEND,
    CURRENT_CURVE_SPEC,
    DEFAULT_GRID_POINTS,
    DEFAULT_MONOTONIC_TOLERANCE_MM,
    VERDICT_LABELS,
    SEGMENT_STATUS_LABELS,
    build_candidate,
    build_current,
    check_monotonicity,
    decide,
    default_intervals,
    evaluate_segment,
    missing_segment,
    monotonicity_failure,
    select_reference_row,
    tension_range,
)
from src.config.settings import Session
from src.models.base import utcnow
from src.models.curve_trial import (
    SEGMENT_MISSING,
    SEGMENT_PENDING,
    TRIAL_COMPLETED,
    TRIAL_QUEUED,
    TRIAL_RUNNING,
    CurveSegment,
    CurveTrial,
)
from src.models.dataset import Dataset
from src.schemas.curve_trial import CurveTrialRequest
from src.schemas.resources import utc
from src.services.audit import record
from src.services import datasets

log = logging.getLogger(__name__)


def _fingerprint(training: list[dict], holdout: list[dict], intervals: list[dict],
                 candidate_spec: dict, mono_config: dict) -> str:
    payload = json.dumps(
        {
            "training": training,
            "holdout": holdout,
            "intervals": intervals,
            "candidate": candidate_spec,
            "monotonicity": mono_config,
        },
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _batches(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    training = [row for row in rows if row.get("split") == "训练"]
    holdout = [row for row in rows if row.get("split") == "留出"]
    return training, holdout


def _ordered_segments(db, trial_id: str) -> list[CurveSegment]:
    return list(
        db.scalars(
            select(CurveSegment)
            .where(CurveSegment.trial_id == trial_id)
            .order_by(CurveSegment.position, CurveSegment.id)
        )
    )


def segment_view(segment: CurveSegment, *, with_evidence: bool = True) -> dict:
    view = {
        "id": segment.id,
        "trial_id": segment.trial_id,
        "position": segment.position,
        "interval": {
            "start_n": segment.start_n,
            "end_n": segment.end_n,
            "label": f"[{segment.start_n:g}, {segment.end_n:g}] N",
        },
        "status": segment.status,
        "status_label": SEGMENT_STATUS_LABELS.get(segment.status, segment.status),
        "reason": segment.reason,
        "holdout_count": segment.holdout_count,
        "current_mae_mm": segment.current_mae_mm,
        "candidate_mae_mm": segment.candidate_mae_mm,
        # 不带单位后缀的别名，方便直接按 MAE 字段取值。
        "current_mae": segment.current_mae_mm,
        "candidate_mae": segment.candidate_mae_mm,
        "delta_mae_mm": segment.delta_mae_mm,
        "improvement_mae_mm": segment.improvement_mae_mm,
        "verdict": segment.verdict,
        "verdict_label": VERDICT_LABELS.get(segment.verdict) if segment.verdict else None,
        "attempts": segment.attempts,
        "created_at": utc(segment.created_at),
        "updated_at": utc(segment.updated_at),
    }
    if with_evidence:
        evidence = segment.evidence or {}
        view["side_errors"] = evidence.get("side_errors", {})
        view["records"] = evidence.get("records", [])
        if evidence.get("engine_error"):
            view["engine_error"] = evidence["engine_error"]
    return view


def trial_view(trial: CurveTrial, segments: list[CurveSegment], *, detail: bool = True) -> dict:
    monotonicity = trial.monotonicity_result if detail else _mono_summary(trial.monotonicity_result)
    return {
        "id": trial.id,
        "dataset_id": trial.dataset_id,
        "label": trial.label,
        "actor": trial.actor,
        "status": trial.status,
        "error": trial.error,
        "candidate": {"kind": trial.candidate_kind, **(trial.candidate_spec or {})},
        "current_curve": dict(CURRENT_CURVE_SPEC),
        "intervals": trial.intervals,
        "monotonicity_config": trial.mono_config,
        "batch": {
            "training_count": trial.training_count,
            "holdout_count": trial.holdout_count,
            "training_sample_ids": trial.training_sample_ids or [],
            "holdout_sample_ids": trial.holdout_sample_ids or [],
            "fingerprint": trial.batch_fingerprint,
        },
        "monotonicity": monotonicity,
        "conclusion": trial.conclusion,
        "conclusion_label": trial.conclusion_label,
        # 结论字段别名：便于按 decision / recommend_switch 口径查询。
        "decision": trial.conclusion,
        "decision_label": trial.conclusion_label,
        "recommend_switch": trial.conclusion == CONCLUSION_RECOMMEND,
        "switch_recommended": trial.conclusion == CONCLUSION_RECOMMEND,
        "reasons": trial.decision_reasons or [],
        "segments": [segment_view(segment, with_evidence=detail) for segment in segments],
        "attempts": trial.attempts,
        "created_at": utc(trial.created_at),
        "started_at": utc(trial.started_at),
        "finished_at": utc(trial.finished_at),
    }


def _mono_summary(result: dict | None) -> dict | None:
    if not result:
        return result
    return {
        "checked": result.get("checked"),
        "passed": result.get("passed"),
        "reason": result.get("reason"),
        "reference_sample_id": result.get("reference_sample_id"),
        "calibration_range_n": result.get("calibration_range_n"),
        "max_rebound_mm": result.get("max_rebound_mm"),
        "rebound_steps": result.get("rebound_steps"),
        "grid_points": result.get("grid_points"),
        "tolerance_mm": result.get("tolerance_mm"),
    }


def list_trials() -> list[dict]:
    with Session() as db:
        trials = list(
            db.scalars(select(CurveTrial).order_by(CurveTrial.created_at.desc(), CurveTrial.id.desc()))
        )
        return [
            trial_view(trial, _ordered_segments(db, trial.id), detail=False)
            for trial in trials
        ]


def detail(trial_id: str) -> dict:
    with Session() as db:
        trial = db.get(CurveTrial, trial_id)
        if trial is None:
            raise HTTPException(404, "曲线试比单不存在。")
        return trial_view(trial, _ordered_segments(db, trial.id), detail=True)


def segments_detail(trial_id: str) -> dict:
    with Session() as db:
        trial = db.get(CurveTrial, trial_id)
        if trial is None:
            raise HTTPException(404, "曲线试比单不存在。")
        return {
            "trial_id": trial.id,
            "conclusion": trial.conclusion,
            "conclusion_label": trial.conclusion_label,
            "segments": [segment_view(segment) for segment in _ordered_segments(db, trial.id)],
        }


def _resolve_intervals(body: CurveTrialRequest, training: list[dict]) -> list[dict]:
    if body.intervals is not None:
        return [{"start_n": item.start_n, "end_n": item.end_n} for item in body.intervals]
    try:
        return default_intervals(training)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


def create_trial(body: CurveTrialRequest, actor: str) -> dict:
    candidate_input = body.candidate
    if candidate_input is None or isinstance(candidate_input, str):
        # 正常情况下 schema 已把字符串收敛为 CandidateInput；这里仅作防御。
        from src.schemas.curve_trial import CandidateInput

        candidate_input = CandidateInput(kind=candidate_input or "exp_decay_ridge")

    candidate_spec = {
        "kind": candidate_input.kind,
        "alpha": candidate_input.alpha,
        "n_knots": candidate_input.n_knots,
        "degree": candidate_input.degree,
        "rates": list(candidate_input.rates),
    }
    mono_config = {
        "reference_sample_id": body.reference_sample_id,
        "grid_points": body.grid_points,
        "tolerance_mm": body.monotonic_tolerance_mm,
    }

    with Session.begin() as db:
        dataset = datasets.require(db, body.dataset_id)
        rows = dataset.rows
        training, holdout = _batches(rows)
        if not training or not holdout:
            raise HTTPException(422, "数据版本必须同时包含「训练」与「留出」读数，才能进行曲线试比。")
        if body.reference_sample_id and not any(
            row.get("sample_id") == body.reference_sample_id for row in rows
        ):
            raise HTTPException(422, f"参照挂样 {body.reference_sample_id} 不在该数据版本中。")

        intervals = _resolve_intervals(body, training)
        fingerprint = _fingerprint(training, holdout, intervals, candidate_spec, mono_config)

        trial = CurveTrial(
            dataset_id=dataset.id,
            label=body.label,
            actor=actor,
            candidate_kind=candidate_spec["kind"],
            candidate_spec=candidate_spec,
            intervals=intervals,
            mono_config=mono_config,
            batch_fingerprint=fingerprint,
            training_count=len(training),
            holdout_count=len(holdout),
            training_sample_ids=[row["sample_id"] for row in training],
            holdout_sample_ids=[row["sample_id"] for row in holdout],
            status=TRIAL_QUEUED,
        )
        db.add(trial)
        db.flush()
        for position, interval in enumerate(intervals):
            db.add(
                CurveSegment(
                    trial_id=trial.id,
                    position=position,
                    start_n=interval["start_n"],
                    end_n=interval["end_n"],
                    status=SEGMENT_PENDING,
                )
            )
        record(db, actor, "curve_trial_created", trial.id)
        trial_id = trial.id

    # 创建事务提交后再逐段计算；每段独立提交，中断不丢失已完成区间。
    process_trial(trial_id, actor=actor)
    return detail(trial_id)


def _apply_segment_result(segment: CurveSegment, result: dict) -> None:
    segment.status = result["status"]
    segment.reason = result.get("reason")
    segment.holdout_count = int(result.get("holdout_count") or 0)
    segment.current_mae_mm = result.get("current_mae_mm")
    segment.candidate_mae_mm = result.get("candidate_mae_mm")
    segment.delta_mae_mm = result.get("delta_mae_mm")
    segment.improvement_mae_mm = result.get("improvement_mae_mm")
    segment.verdict = result.get("verdict")
    segment.evidence = {
        "records": result.get("records", []),
        "side_errors": result.get("side_errors", {}),
    }


def process_trial(trial_id: str, actor: str | None = None) -> dict:
    """执行所有尚未算完（pending）的区间，并汇总换用结论。

    已处于 complete/missing 的段一律跳过——续跑绝不重算已有证据，也不改写
    创建时冻结的训练批、留出批与区间。
    """
    with Session() as db:
        trial = db.get(CurveTrial, trial_id)
        if trial is None:
            raise HTTPException(404, "曲线试比单不存在。")
        dataset = db.get(Dataset, trial.dataset_id)
        if dataset is None:
            raise HTTPException(409, "试比关联的数据版本已不可用。")

        rows = dataset.rows
        training, holdout = _batches(rows)
        segments = _ordered_segments(db, trial_id)
        mono_config = trial.mono_config or {}

        trial.status = TRIAL_RUNNING
        trial.attempts = int(trial.attempts or 0) + 1
        if trial.started_at is None:
            trial.started_at = utcnow()
        db.commit()

        # 两条曲线用同批训练读数拟合；任一条拟合失败则所有待算段按“一方漏算”缺证。
        fit_error: str | None = None
        current = None
        candidate = None
        try:
            current = build_current(training)
            candidate = build_candidate(trial.candidate_kind, training, trial.candidate_spec or {})
        except Exception as exc:  # 拟合口径不成立时落为缺证，而不是让整单 500
            log.exception("curve trial %s curve fit failed", trial_id)
            fit_error = f"{type(exc).__name__}: {exc}"

        if fit_error is None:
            try:
                reference = select_reference_row(
                    training, rows=rows,
                    reference_sample_id=mono_config.get("reference_sample_id"),
                )
                t_min, t_max = tension_range(training)
                monotonicity = check_monotonicity(
                    candidate,
                    reference,
                    t_min,
                    t_max,
                    grid_points=int(mono_config.get("grid_points", DEFAULT_GRID_POINTS)),
                    tolerance_mm=float(mono_config.get("tolerance_mm", DEFAULT_MONOTONIC_TOLERANCE_MM)),
                )
            except Exception as exc:
                log.exception("curve trial %s monotonicity check failed", trial_id)
                monotonicity = monotonicity_failure(f"{type(exc).__name__}: {exc}")
        else:
            monotonicity = monotonicity_failure(f"曲线拟合失败：{fit_error}")

        trial.monotonicity_result = monotonicity
        trial.error = fit_error
        db.commit()

        for segment in segments:
            if segment.status != SEGMENT_PENDING:
                continue
            segment.attempts = int(segment.attempts or 0) + 1
            try:
                if fit_error is not None:
                    interval = {"start_n": segment.start_n, "end_n": segment.end_n}
                    result = missing_segment(
                        segment.position,
                        interval,
                        f"两条曲线须用同批训练读数拟合；拟合失败导致本区间双方均漏算：{fit_error}。",
                        side_errors={"fit": fit_error},
                    )
                else:
                    result = evaluate_segment(
                        segment.position, trial.intervals, holdout, current, candidate
                    )
                _apply_segment_result(segment, result)
            except Exception as exc:  # 单段意外失败也标缺证并继续其它段，保证可续跑
                log.exception("curve segment %s failed", segment.id)
                segment.status = SEGMENT_MISSING
                segment.reason = f"区间计算中断或漏算：{type(exc).__name__}: {exc}"
                segment.verdict = "insufficient"
                segment.evidence = {"engine_error": f"{type(exc).__name__}: {exc}", "records": [], "side_errors": {}}
            db.commit()

        segments = _ordered_segments(db, trial_id)
        decision = decide([segment_view(segment) for segment in segments], trial.monotonicity_result)
        trial.conclusion = decision["conclusion"]
        trial.conclusion_label = decision["conclusion_label"]
        trial.decision_reasons = decision["reasons"]
        trial.status = TRIAL_COMPLETED
        trial.finished_at = utcnow()
        record(db, actor or trial.actor, "curve_trial_completed", trial.id)
        db.commit()

    return detail(trial_id)


def resume_trial(trial_id: str, actor: str) -> dict:
    """续跑：只处理从未算完（pending）的区间；配置保持创建时冻结值。"""
    with Session() as db:
        trial = db.get(CurveTrial, trial_id)
        if trial is None:
            raise HTTPException(404, "曲线试比单不存在。")
        pending = list(
            db.scalars(
                select(CurveSegment).where(
                    CurveSegment.trial_id == trial_id,
                    CurveSegment.status == SEGMENT_PENDING,
                )
            )
        )
        record(db, actor, "curve_trial_resumed", trial_id)
        db.commit()

    if not pending:
        # 所有区间都已有终态证据：重试不改写任何依据，直接回查结论。
        return detail(trial_id)
    return process_trial(trial_id, actor=actor)
