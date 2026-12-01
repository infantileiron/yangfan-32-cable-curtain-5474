"""候选曲线与现行样条的分段试比核心。

业务规则（与任务口径一一对应）：

1. 两条曲线用**同批训练读数**拟合；现行样条是生产环境的三次 B 样条 + 岭回归
   （:class:`src.business.curve.DropCurve`），候选曲线由本模块的注册表提供，
   也可以直接注入任意带 ``predict_rows`` / ``predict_at`` 的已拟合曲线。
2. 对同一挂样，在训练标定范围 ``[tension_min, tension_max]`` 上加密扫描加力过程，
   候选曲线的预测垂量不得回升（张力增大时垂量不得出现正向反弹）。
3. 按**预定张力区间**，把**同批留出读数**归入各段，分别计算两条曲线的平均绝对误差
   （MAE）。区间为空，或任一方在该段漏算/产生非有限预测，该段一律标 ``missing``
   （缺证）。
4. 只有各段证据齐全、候选在每一段都不变差（MAE 不高于现行，容差见 :data:`EPS_MAE`）
   且至少一段严格变好，结论才是 ``recommend_switch``（建议换用）；否则给出
   ``keep_current`` 或 ``insufficient_evidence`` / ``monotonicity_rejected``。

本模块不依赖 Web 框架与数据库，所有函数都是确定性的，便于离线复算与单测。
"""

from __future__ import annotations

import math
import statistics
from typing import Any, Callable, Sequence

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, SplineTransformer

from .curve import DropCurve, observation_features

# ---------------------------------------------------------------------------
# 结论 / 段状态 / 判定码
# ---------------------------------------------------------------------------

CONCLUSION_RECOMMEND = "recommend_switch"
CONCLUSION_KEEP = "keep_current"
CONCLUSION_NO_EVIDENCE = "insufficient_evidence"
CONCLUSION_MONOTONICITY_REJECTED = "monotonicity_rejected"

CONCLUSION_LABELS = {
    CONCLUSION_RECOMMEND: "建议换用候选曲线",
    CONCLUSION_KEEP: "维持现行样条",
    CONCLUSION_NO_EVIDENCE: "证据不足，暂不换用",
    CONCLUSION_MONOTONICITY_REJECTED: "不建议换用：候选曲线预测垂量回升",
}

SEGMENT_COMPLETE = "complete"
SEGMENT_MISSING = "missing"

SEGMENT_STATUS_LABELS = {
    SEGMENT_COMPLETE: "证据齐全",
    SEGMENT_MISSING: "缺证",
}

VERDICT_BETTER = "better"
VERDICT_WORSE = "worse"
VERDICT_TIE = "tie"
VERDICT_MISSING = "insufficient"

VERDICT_LABELS = {
    VERDICT_BETTER: "候选更优",
    VERDICT_WORSE: "候选变差",
    VERDICT_TIE: "持平",
    VERDICT_MISSING: "缺证",
}

#: MAE 比较的浮点容差（mm）：小于该差值视为数值持平，避免浮点噪声误判“变好/变差”。
EPS_MAE = 1e-9
DEFAULT_INTERVAL_COUNT = 4
DEFAULT_GRID_POINTS = 61
DEFAULT_MONOTONIC_TOLERANCE_MM = 1e-6

CURRENT_CURVE_SPEC = {
    "kind": "spline_ridge",
    "label": "现行三次 B 样条（6 等距节点 + 标准化岭回归 α=0.15）",
    "n_knots": 6,
    "degree": 3,
    "alpha": 0.15,
}

CANDIDATE_KINDS = ("linear_ridge", "exp_decay_ridge", "spline_ridge")
CANDIDATE_LABELS = {
    "linear_ridge": "线性张力岭回归候选曲线",
    "exp_decay_ridge": "指数衰减张力岭回归候选曲线",
    "spline_ridge": "可调节点 B 样条岭回归候选曲线",
}
DEFAULT_CANDIDATE_KIND = "exp_decay_ridge"
DEFAULT_CANDIDATE_PARAMS = {
    "linear_ridge": {"alpha": 0.15},
    "exp_decay_ridge": {"alpha": 0.15, "rates": [0.1, 0.2, 0.4]},
    "spline_ridge": {"alpha": 0.15, "n_knots": 8, "degree": 3},
}


# ---------------------------------------------------------------------------
# 区间与批数据辅助
# ---------------------------------------------------------------------------

def format_n(value: float) -> str:
    """紧凑格式化张力数值，用于中文依据文案。"""
    number = float(value)
    if abs(number - round(number)) < 1e-9:
        return str(int(round(number)))
    return f"{number:.3f}".rstrip("0").rstrip(".")


def normalize_intervals(intervals: Sequence[dict | Sequence[float]] | None) -> list[dict[str, float]]:
    """把多种区间写法规范化为 ``[{"start_n": float, "end_n": float}, ...]``。

    支持 ``{"start_n": a, "end_n": b}``、``{"lo": a, "hi": b}``、
    ``{"start": a, "end": b}`` 以及 ``[a, b]`` / ``(a, b)``。
    """
    if not intervals:
        raise ValueError("必须预定至少一个张力区间。")
    normalized: list[dict[str, float]] = []
    for raw in intervals:
        if isinstance(raw, (list, tuple)):
            if len(raw) != 2:
                raise ValueError("张力区间须为 [起点, 终点] 两元组。")
            lo, hi = raw[0], raw[1]
        elif isinstance(raw, dict):
            lo = raw.get("start_n", raw.get("start", raw.get("lo")))
            hi = raw.get("end_n", raw.get("end", raw.get("hi")))
            if lo is None or hi is None:
                raise ValueError("张力区间须包含 start_n/end_n（或 lo/hi）。")
        else:
            raise ValueError("张力区间格式无法识别。")
        lo, hi = float(lo), float(hi)
        if not (math.isfinite(lo) and math.isfinite(hi)):
            raise ValueError("张力区间端点必须是有限数字。")
        if lo > hi:
            raise ValueError(f"张力区间起点 {format_n(lo)} 不得大于终点 {format_n(hi)}。")
        normalized.append({"start_n": lo, "end_n": hi})
    return normalized


def default_intervals(training: Sequence[dict], count: int = DEFAULT_INTERVAL_COUNT) -> list[dict[str, float]]:
    """未显式预定区间时，在训练标定范围内等宽切出 ``count`` 段（创建时即冻结）。"""
    tensions = [float(row["trial_tension_n"]) for row in training if row.get("trial_tension_n") is not None]
    if not tensions:
        raise ValueError("训练批没有张力读数，无法确定标定范围与默认区间。")
    t_min, t_max = min(tensions), max(tensions)
    if t_max <= t_min:
        raise ValueError("训练批张力跨度为 0，无法划分张力区间。")
    edges = np.linspace(t_min, t_max, int(count) + 1)
    return [{"start_n": float(edges[i]), "end_n": float(edges[i + 1])} for i in range(int(count))]


def tension_range(rows: Sequence[dict]) -> tuple[float, float]:
    tensions = [float(row["trial_tension_n"]) for row in rows if row.get("trial_tension_n") is not None]
    if not tensions:
        raise ValueError("读数中没有可用的实测张力。")
    return min(tensions), max(tensions)


def interval_position(tension: float, intervals: Sequence[dict[str, float]]) -> int | None:
    """返回读数所属区间下标；区间按左闭右开分配，最后一段右端点闭合。

    这样相邻区间在边界点上不会重复计数，且覆盖 ``[首段起点, 末段终点]``。
    落在所有区间之外（含间隙）返回 ``None``。
    """
    value = float(tension)
    last = len(intervals) - 1
    for index, interval in enumerate(intervals):
        lo, hi = float(interval["start_n"]), float(interval["end_n"])
        if index == last:
            if lo <= value <= hi:
                return index
        elif lo <= value < hi:
            return index
    return None


def select_reference_row(training: Sequence[dict], rows: Sequence[dict] | None = None,
                         reference_sample_id: str | None = None) -> dict:
    """选择“同一挂样”的静态属性行。

    显式指定 ``reference_sample_id`` 时从全部登记行中查找（允许选待调挂样）；
    未指定时取跨度最接近训练集中位数的训练行，平局按样本编号确定性取小。
    """
    pool = list(rows if rows is not None else training)
    if reference_sample_id:
        for row in pool:
            if row.get("sample_id") == reference_sample_id:
                return row
        raise KeyError(f"参照挂样 {reference_sample_id} 不在该数据版本中。")
    if not training:
        raise ValueError("训练批为空，无法选择参照挂样。")
    median_span = statistics.median(float(row["span_cm"]) for row in training)
    return min(training, key=lambda row: (abs(float(row["span_cm"]) - median_span), str(row["sample_id"])))


# ---------------------------------------------------------------------------
# 曲线适配：现行样条 + 候选注册表
# ---------------------------------------------------------------------------

class RowCurve:
    """所有试比曲线的最小接口：按行自身张力预测，或按指定张力扫描。"""

    label = "曲线"

    def predict_rows(self, rows: Sequence[dict]) -> np.ndarray:
        raise NotImplementedError

    def predict_at(self, row: dict, tensions: Sequence[float]) -> np.ndarray:
        raise NotImplementedError


class CurrentSplineCurve(RowCurve):
    """现行样条：直接复用生产 :class:`DropCurve`，保证试比对象就是线上曲线。"""

    kind = CURRENT_CURVE_SPEC["kind"]
    label = CURRENT_CURVE_SPEC["label"]

    def __init__(self, training: Sequence[dict]):
        self.drop_curve = DropCurve(list(training))
        self.tension_min = self.drop_curve.tension_min
        self.tension_max = self.drop_curve.tension_max

    def predict_rows(self, rows: Sequence[dict]) -> np.ndarray:
        return np.asarray(
            self.drop_curve.model.predict(
                [observation_features(row, row["trial_tension_n"]) for row in rows]
            ),
            dtype=float,
        )

    def predict_at(self, row: dict, tensions: Sequence[float]) -> np.ndarray:
        return np.asarray(self.drop_curve.predict(row, [float(t) for t in tensions]), dtype=float)

    def spec(self) -> dict[str, Any]:
        return dict(CURRENT_CURVE_SPEC)


class _FeaturePipelineCurve(RowCurve):
    """以统一特征构造 + 标准化岭回归拟合的候选曲线基类。"""

    kind = "candidate"
    label = "候选曲线"

    def __init__(self, training: Sequence[dict], feature_fn: Callable[[dict, float], list[float]],
                 alpha: float = 0.15):
        self.feature_fn = feature_fn
        self.alpha = float(alpha)
        x = [feature_fn(row, float(row["trial_tension_n"])) for row in training]
        y = [float(row["measured_drop_mm"]) for row in training]
        self.model = make_pipeline(StandardScaler(), Ridge(alpha=self.alpha)).fit(x, y)

    def predict_rows(self, rows: Sequence[dict]) -> np.ndarray:
        return np.asarray(
            self.model.predict([self.feature_fn(row, float(row["trial_tension_n"])) for row in rows]),
            dtype=float,
        )

    def predict_at(self, row: dict, tensions: Sequence[float]) -> np.ndarray:
        return np.asarray(
            self.model.predict([self.feature_fn(row, float(tension)) for tension in tensions]),
            dtype=float,
        )


def _raw_features(row: dict, tension: float) -> list[float]:
    return observation_features(row, tension)


class LinearRidgeCandidate(_FeaturePipelineCurve):
    """候选 A：与现行样条同特征口径的线性张力基线（张力作为普通线性项）。"""

    kind = "linear_ridge"
    label = CANDIDATE_LABELS["linear_ridge"]

    def __init__(self, training: Sequence[dict], alpha: float = 0.15):
        super().__init__(training, _raw_features, alpha=alpha)


class ExpDecayRidgeCandidate(_FeaturePipelineCurve):
    """候选 B：以一族指数衰减基函数刻画“加力后垂量先快后慢下降”的物理形状。

    张力项为 ``exp(-k*(t - t_min))``（速率可配），其余跨度/布重/卷边/布种与
    现行曲线一致，仍用同批训练读数做标准化岭回归。该族对张力天然单调方向受控，
    但最终是否回升仍由 :func:`check_monotonicity` 实测判定。
    """

    kind = "exp_decay_ridge"
    label = CANDIDATE_LABELS["exp_decay_ridge"]

    def __init__(self, training: Sequence[dict], alpha: float = 0.15,
                 rates: Sequence[float] = (0.1, 0.2, 0.4)):
        t_min, _ = tension_range(training)
        rate_values = [float(rate) for rate in rates] or list(DEFAULT_CANDIDATE_PARAMS["exp_decay_ridge"]["rates"])

        def features(row: dict, tension: float) -> list[float]:
            decay = [math.exp(-rate * (float(tension) - t_min)) for rate in rate_values]
            return [
                *decay,
                float(row["span_cm"]),
                float(row["cloth_g_m2"]),
                float(row["edge_fold_cm"]),
                *(float(row["fabric"] == level) for level in ("细绢", "仿麻", "短绒")),
            ]

        super().__init__(training, features, alpha=alpha)
        self.rates = rate_values
        self.tension_origin = t_min


class SplineRidgeCandidate(RowCurve):
    """候选 C：与现行样条同族但节点数/次数/正则可配的 B 样条候选。"""

    kind = "spline_ridge"
    label = CANDIDATE_LABELS["spline_ridge"]

    def __init__(self, training: Sequence[dict], alpha: float = 0.15, n_knots: int = 8, degree: int = 3):
        x = [_raw_features(row, float(row["trial_tension_n"])) for row in training]
        y = [float(row["measured_drop_mm"]) for row in training]
        design = ColumnTransformer(
            [("tension_spline",
              SplineTransformer(n_knots=int(n_knots), degree=int(degree),
                                 knots="uniform", include_bias=False),
              [0])],
            remainder="passthrough",
        )
        self.model = make_pipeline(design, StandardScaler(), Ridge(alpha=float(alpha))).fit(x, y)
        self.alpha = float(alpha)
        self.n_knots = int(n_knots)
        self.degree = int(degree)

    def predict_rows(self, rows: Sequence[dict]) -> np.ndarray:
        return np.asarray(
            self.model.predict([_raw_features(row, float(row["trial_tension_n"])) for row in rows]),
            dtype=float,
        )

    def predict_at(self, row: dict, tensions: Sequence[float]) -> np.ndarray:
        return np.asarray(
            self.model.predict([_raw_features(row, float(tension)) for tension in tensions]),
            dtype=float,
        )


def build_current(training: Sequence[dict]) -> CurrentSplineCurve:
    """用同批训练读数拟合现行样条。"""
    return CurrentSplineCurve(training)


def build_candidate(kind: str, training: Sequence[dict], spec: dict | None = None) -> RowCurve:
    """按注册表用同批训练读数拟合候选曲线。

    ``spec`` 为冻结的候选参数（如 ``{"kind": "exp_decay_ridge", "alpha": 0.15,
    "rates": [0.1, 0.2, 0.4]}``）；未知 kind 抛 ``ValueError``。
    """
    spec = spec or {}
    kind = str(spec.get("kind", kind))
    if kind == "linear_ridge":
        return LinearRidgeCandidate(training, alpha=float(spec.get("alpha", 0.15)))
    if kind == "exp_decay_ridge":
        return ExpDecayRidgeCandidate(
            training,
            alpha=float(spec.get("alpha", 0.15)),
            rates=spec.get("rates") or DEFAULT_CANDIDATE_PARAMS["exp_decay_ridge"]["rates"],
        )
    if kind == "spline_ridge":
        return SplineRidgeCandidate(
            training,
            alpha=float(spec.get("alpha", 0.15)),
            n_knots=int(spec.get("n_knots", 8)),
            degree=int(spec.get("degree", 3)),
        )
    raise ValueError(f"未知候选曲线类型：{kind}")


# ---------------------------------------------------------------------------
# 单调性（不回升）检查
# ---------------------------------------------------------------------------

def check_monotonicity(candidate: RowCurve, reference: dict, t_min: float, t_max: float,
                       grid_points: int = DEFAULT_GRID_POINTS,
                       tolerance_mm: float = DEFAULT_MONOTONIC_TOLERANCE_MM) -> dict[str, Any]:
    """在标定范围上对同一挂样加密扫描候选预测，检查垂量是否随加力回升。

    期望方向为垂量不增（``pred(t+dt) <= pred(t)``）。相邻扫描点的正向差超过
    ``tolerance_mm`` 即记一个回升步；返回完整扫描网格与回升明细作为依据。
    """
    points = int(grid_points)
    if points < 2:
        raise ValueError("单调性扫描至少需要 2 个张力点。")
    grid = np.linspace(float(t_min), float(t_max), points)
    predictions = [float(value) for value in candidate.predict_at(reference, grid)]
    if len(predictions) != len(grid) or not all(math.isfinite(v) for v in predictions):
        raise ValueError("候选曲线单调性扫描产生了非有限或长度不符的预测。")
    diffs = np.diff(np.asarray(predictions, dtype=float))
    rebounds: list[dict[str, Any]] = []
    for index, delta in enumerate(diffs):
        delta = float(delta)
        if delta > float(tolerance_mm):
            rebounds.append({
                "from_tension_n": round(float(grid[index]), 6),
                "to_tension_n": round(float(grid[index + 1]), 6),
                "from_drop_mm": round(predictions[index], 6),
                "to_drop_mm": round(predictions[index + 1], 6),
                "rebound_mm": round(delta, 6),
            })
    max_rebound = max(0.0, float(np.max(diffs))) if len(diffs) else 0.0
    return {
        "checked": True,
        "passed": not rebounds,
        "reference_sample_id": reference.get("sample_id"),
        "reference_exhibit": reference.get("exhibit"),
        "reference_fabric": reference.get("fabric"),
        "reference_span_cm": reference.get("span_cm"),
        "calibration_range_n": [round(float(t_min), 6), round(float(t_max), 6)],
        "grid_points": points,
        "tolerance_mm": float(tolerance_mm),
        "max_rebound_mm": round(max_rebound, 6),
        "rebound_steps": len(rebounds),
        "rebounds": rebounds[:50],
        "grid": [
            {"tension_n": round(float(t), 6), "predicted_drop_mm": round(p, 6)}
            for t, p in zip(grid, predictions, strict=True)
        ],
    }


def monotonicity_failure(reason: str) -> dict[str, Any]:
    """回升检查本身无法完成时的缺证式结果。"""
    return {"checked": False, "passed": False, "reason": reason,
            "max_rebound_mm": None, "rebound_steps": 0, "rebounds": [], "grid": []}


# ---------------------------------------------------------------------------
# 分段 MAE 证据
# ---------------------------------------------------------------------------

def missing_segment(position: int, interval: dict[str, float], reason: str,
                    side_errors: dict | None = None) -> dict[str, Any]:
    return {
        "position": position,
        "start_n": float(interval["start_n"]),
        "end_n": float(interval["end_n"]),
        "status": SEGMENT_MISSING,
        "status_label": SEGMENT_STATUS_LABELS[SEGMENT_MISSING],
        "reason": reason,
        "holdout_count": 0,
        "current_mae_mm": None,
        "candidate_mae_mm": None,
        "delta_mae_mm": None,
        "improvement_mae_mm": None,
        "verdict": VERDICT_MISSING,
        "verdict_label": VERDICT_LABELS[VERDICT_MISSING],
        "side_errors": side_errors or {},
        "records": [],
    }


def evaluate_segment(position: int, intervals: Sequence[dict[str, float]],
                     holdout: Sequence[dict], current: RowCurve,
                     candidate: RowCurve) -> dict[str, Any]:
    """计算单个预定区间上两条曲线的留出 MAE 与逐条依据。

    空区间、任一方抛错或产生非有限预测，都返回 ``status=missing`` 的缺证段，
    而不是抛异常中断整轮试比（保证其它段仍可继续、可续跑）。
    """
    interval = intervals[position]
    lo, hi = float(interval["start_n"]), float(interval["end_n"])
    assigned = [
        row for row in holdout
        if row.get("trial_tension_n") is not None
        and interval_position(row["trial_tension_n"], intervals) == position
    ]
    if not assigned:
        return missing_segment(
            position, interval,
            f"张力区间 [{format_n(lo)}, {format_n(hi)}] N 内没有同批留出读数，空区间按缺证处理。",
        )

    side_errors: dict[str, str] = {}
    try:
        current_pred = [float(v) for v in current.predict_rows(assigned)]
    except Exception as exc:  # 一方漏算必须落为缺证，不能拖垮整轮
        current_pred = None
        side_errors["current"] = f"{type(exc).__name__}: {exc}"
    try:
        candidate_pred = [float(v) for v in candidate.predict_rows(assigned)]
    except Exception as exc:
        candidate_pred = None
        side_errors["candidate"] = f"{type(exc).__name__}: {exc}"

    if current_pred is None or candidate_pred is None:
        missing_side = "现行样条" if current_pred is None else "候选曲线"
        other = "候选曲线" if current_pred is None else "现行样条"
        return missing_segment(
            position, interval,
            f"{missing_side}在本区间漏算（{side_errors.get('current' if current_pred is None else 'candidate')}），"
            f"另一方{other}即便已算，本区间仍标缺证。",
            side_errors=side_errors,
        )

    actual = [float(row["measured_drop_mm"]) for row in assigned]
    if not all(math.isfinite(v) for v in actual + current_pred + candidate_pred):
        return missing_segment(
            position, interval, "本区间出现非有限的实测或预测垂量，无法计算 MAE，按漏算标缺证。",
            side_errors=side_errors or {"value": "non-finite prediction"},
        )

    current_mae = float(mean_absolute_error(actual, current_pred))
    candidate_mae = float(mean_absolute_error(actual, candidate_pred))
    delta = candidate_mae - current_mae       # 正：候选更差
    improvement = current_mae - candidate_mae   # 正：候选更好
    if delta > EPS_MAE:
        verdict = VERDICT_WORSE
    elif delta < -EPS_MAE:
        verdict = VERDICT_BETTER
    else:
        verdict = VERDICT_TIE

    records = []
    for index, row in enumerate(assigned):
        records.append({
            "sample_id": row.get("sample_id"),
            "exhibit": row.get("exhibit"),
            "fabric": row.get("fabric"),
            "tension_n": float(row["trial_tension_n"]),
            "measured_drop_mm": float(row["measured_drop_mm"]),
            "current_predicted_drop_mm": round(current_pred[index], 6),
            "candidate_predicted_drop_mm": round(candidate_pred[index], 6),
            "current_abs_error_mm": round(abs(actual[index] - current_pred[index]), 6),
            "candidate_abs_error_mm": round(abs(actual[index] - candidate_pred[index]), 6),
        })

    return {
        "position": position,
        "start_n": lo,
        "end_n": hi,
        "status": SEGMENT_COMPLETE,
        "status_label": SEGMENT_STATUS_LABELS[SEGMENT_COMPLETE],
        "reason": None,
        "holdout_count": len(assigned),
        "current_mae_mm": current_mae,
        "candidate_mae_mm": candidate_mae,
        "delta_mae_mm": delta,
        "improvement_mae_mm": improvement,
        "verdict": verdict,
        "verdict_label": VERDICT_LABELS[verdict],
        "side_errors": {},
        "records": records,
    }


# ---------------------------------------------------------------------------
# 换用结论
# ---------------------------------------------------------------------------

def _segment_range_label(segment: dict[str, Any]) -> str:
    """生成段区间文案，兼容引擎扁平结构与 API 视图的嵌套 ``interval``。"""
    interval = segment.get("interval")
    if isinstance(interval, dict):
        lo, hi = interval.get("start_n"), interval.get("end_n")
    else:
        lo, hi = segment.get("start_n"), segment.get("end_n")
    return f"[{format_n(lo)}, {format_n(hi)}] N"


def decide(segments: Sequence[dict[str, Any]], monotonicity: dict[str, Any] | None) -> dict[str, Any]:
    """按预定口径给出换用结论与逐条依据。

    优先级：回升检查未完成/有缺证段 → 证据不足；候选回升 → 否决；
    有变差段 → 维持；无变好段 → 维持（持平）；全部不变差且至少一段变好 → 建议换用。
    """
    if monotonicity is None or not monotonicity.get("checked"):
        reason = (monotonicity or {}).get("reason", "回升检查未执行")
        return {
            "conclusion": CONCLUSION_NO_EVIDENCE,
            "conclusion_label": CONCLUSION_LABELS[CONCLUSION_NO_EVIDENCE],
            "switch_recommended": False,
            "reasons": [f"候选曲线回升检查未完成（{reason}），证据不足，暂不换用。"],
        }

    missing = [segment for segment in segments if segment.get("status") == SEGMENT_MISSING]
    if missing:
        details = []
        for segment in missing:
            details.append(
                f"第 {segment['position'] + 1} 段 {_segment_range_label(segment)}："
                f"{segment.get('reason') or '缺证'}"
            )
        return {
            "conclusion": CONCLUSION_NO_EVIDENCE,
            "conclusion_label": CONCLUSION_LABELS[CONCLUSION_NO_EVIDENCE],
            "switch_recommended": False,
            "reasons": [
                "各段证据须齐全才可建议换用；存在空区间或一方漏算的区间已标缺证。",
                *details,
            ],
        }

    if not monotonicity.get("passed"):
        return {
            "conclusion": CONCLUSION_MONOTONICITY_REJECTED,
            "conclusion_label": CONCLUSION_LABELS[CONCLUSION_MONOTONICITY_REJECTED],
            "switch_recommended": False,
            "reasons": [
                f"同一挂样在标定范围 "
                f"[{format_n(monotonicity['calibration_range_n'][0])}, "
                f"{format_n(monotonicity['calibration_range_n'][1])}] N 内加力扫描时，"
                f"候选预测垂量出现回升：最大回升 {monotonicity.get('max_rebound_mm')} mm、"
                f"{monotonicity.get('rebound_steps')} 个扫描步超过容差 "
                f"{monotonicity.get('tolerance_mm')} mm，不满足“不回升”口径。",
            ],
        }

    worse = [segment for segment in segments if segment.get("verdict") == VERDICT_WORSE]
    better = [segment for segment in segments if segment.get("verdict") == VERDICT_BETTER]

    if worse:
        details = "；".join(
            f"第 {segment['position'] + 1} 段 {_segment_range_label(segment)}：候选 MAE "
            f"{segment['candidate_mae_mm']:.4f} mm 高于现行 {segment['current_mae_mm']:.4f} mm"
            f"（+{segment['delta_mae_mm']:.4f}）"
            for segment in worse
        )
        return {
            "conclusion": CONCLUSION_KEEP,
            "conclusion_label": CONCLUSION_LABELS[CONCLUSION_KEEP],
            "switch_recommended": False,
            "reasons": [f"换用要求候选在每一段都不变差；以下区间候选变差：{details}。"],
        }

    if not better:
        return {
            "conclusion": CONCLUSION_KEEP,
            "conclusion_label": CONCLUSION_LABELS[CONCLUSION_KEEP],
            "switch_recommended": False,
            "reasons": [
                "各段候选 MAE 与现行样条持平（差异在数值容差内），没有至少一段变好，不满足换用条件。",
                *[
                    f"第 {segment['position'] + 1} 段 {_segment_range_label(segment)}："
                    f"现行 {segment['current_mae_mm']:.4f}，候选 {segment['candidate_mae_mm']:.4f} mm。"
                    for segment in segments
                ],
            ],
        }

    gains = "；".join(
        f"第 {segment['position'] + 1} 段 {_segment_range_label(segment)}：候选 MAE "
        f"{segment['candidate_mae_mm']:.4f} mm 低于现行 {segment['current_mae_mm']:.4f} mm"
        f"（改善 {segment['improvement_mae_mm']:.4f}）"
        for segment in better
    )
    ties = [segment for segment in segments if segment.get("verdict") == VERDICT_TIE]
    reasons = [
        "各段证据齐全；候选在全部预定区间 MAE 均不高于现行样条，且至少一段变好，满足换用口径。",
        f"变好区间：{gains}。",
    ]
    if ties:
        reasons.append(
            "持平区间：" + "、".join(f"第 {segment['position'] + 1} 段" for segment in ties) + "。"
        )
    return {
        "conclusion": CONCLUSION_RECOMMEND,
        "conclusion_label": CONCLUSION_LABELS[CONCLUSION_RECOMMEND],
        "switch_recommended": True,
        "reasons": reasons,
    }


# ---------------------------------------------------------------------------
# 一站式试比（供脚本 / 直接调用 / 测试使用；Web 服务按段落库以支持续跑）
# ---------------------------------------------------------------------------

def run_comparison(*, training: Sequence[dict], holdout: Sequence[dict],
                   intervals: Sequence[dict | Sequence[float]] | None = None,
                   current: RowCurve | None = None, candidate: RowCurve | None = None,
                   candidate_kind: str = DEFAULT_CANDIDATE_KIND,
                   candidate_spec: dict | None = None,
                   reference_sample_id: str | None = None,
                   reference_rows: Sequence[dict] | None = None,
                   grid_points: int = DEFAULT_GRID_POINTS,
                   monotonic_tolerance_mm: float = DEFAULT_MONOTONIC_TOLERANCE_MM,
                   progress: Callable[[dict[str, Any]], None] | None = None) -> dict[str, Any]:
    """完整跑一轮试比并返回全部依据。

    注入已拟合的 ``current`` / ``candidate`` 时跳过拟合（便于用桩曲线精确构造
    决策场景）；否则用同批 ``training`` 分别拟合现行样条与注册表候选。
    ``progress`` 在每段算完后回调，可用于逐段持久化或模拟中断。
    """
    if not training:
        raise ValueError("训练批为空，无法拟合曲线。")
    frozen_intervals = normalize_intervals(
        intervals if intervals is not None else default_intervals(training)
    )
    if current is None:
        current = build_current(training)
    if candidate is None:
        candidate = build_candidate(candidate_kind, training, candidate_spec)

    t_min, t_max = tension_range(training)
    reference = select_reference_row(
        training, rows=reference_rows, reference_sample_id=reference_sample_id
    )
    monotonicity = check_monotonicity(
        candidate, reference, t_min, t_max,
        grid_points=grid_points, tolerance_mm=monotonic_tolerance_mm,
    )

    segment_results: list[dict[str, Any]] = []
    for position in range(len(frozen_intervals)):
        result = evaluate_segment(position, frozen_intervals, holdout, current, candidate)
        segment_results.append(result)
        if progress is not None:
            progress(result)

    decision = decide(segment_results, monotonicity)
    return {
        "intervals": frozen_intervals,
        "calibration_range_n": [t_min, t_max],
        "current_curve": current.spec() if hasattr(current, "spec") else {"label": getattr(current, "label", "注入曲线")},
        "candidate": {
            "kind": getattr(candidate, "kind", candidate_kind),
            "label": getattr(candidate, "label", CANDIDATE_LABELS.get(candidate_kind, candidate_kind)),
            **(candidate_spec or {}),
        },
        "monotonicity": monotonicity,
        "segments": segment_results,
        **decision,
    }
