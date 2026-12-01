"""曲线试比 HTTP 接口与续跑持久化测试（SQLite + TestClient + 演示种子数据）。"""

import pytest


def _create_trial(client, headers, dataset_id, payload):
    response = client.post("/api/curve-trials", headers=headers, json=payload)
    assert response.status_code == 201, response.text
    return response.json()


def test_endpoints_require_authentication(client, seed_dataset_id):
    assert client.get("/api/curve-trials").status_code == 401
    assert client.get(f"/api/curve-trials/{seed_dataset_id}").status_code == 401
    assert client.post("/api/curve-trials", json={}).status_code == 401


def test_analyst_can_run_two_band_switch_and_query_basis(client, analyst_headers, seed_dataset_id):
    # 种子数据上，指数衰减候选在 [8,12) 与 [16,20] 两段 MAE 均低于现行样条，
    # 且单调性扫描无回升 → 满足“齐全 + 都不变差 + 至少一段变好”。
    payload = {
        "dataset_id": seed_dataset_id,
        "label": "候选指数曲线 vs 现行样条·两段试比",
        "candidate": {"kind": "exp_decay_ridge", "alpha": 0.15, "rates": [0.1, 0.2, 0.4]},
        "intervals": [
            {"start_n": 8, "end_n": 12},
            {"start_n": 16, "end_n": 20},
        ],
        "grid_points": 61,
    }
    body = _create_trial(client, analyst_headers, seed_dataset_id, payload)

    assert body["status"] == "completed"
    assert body["conclusion"] == "recommend_switch", body["reasons"]
    assert body["decision"] == "recommend_switch"
    assert body["recommend_switch"] is True
    assert body["switch_recommended"] is True
    assert body["conclusion_label"] == "建议换用候选曲线"
    assert body["batch"]["training_count"] == 112
    assert body["batch"]["holdout_count"] == 36
    assert len(body["batch"]["fingerprint"]) == 64
    assert body["monotonicity"]["passed"] is True
    assert body["monotonicity"]["rebound_steps"] == 0
    assert len(body["monotonicity"]["grid"]) == 61

    segments = body["segments"]
    assert [s["position"] for s in segments] == [0, 1]
    assert all(s["status"] == "complete" for s in segments)
    assert all(s["verdict"] == "better" for s in segments)
    assert all(s["candidate_mae_mm"] < s["current_mae_mm"] for s in segments)
    assert all(len(s["records"]) == s["holdout_count"] and s["holdout_count"] > 0 for s in segments)
    assert any("变好区间" in reason for reason in body["reasons"])

    trial_id = body["id"]
    # 主查询接口
    fetched = client.get(f"/api/curve-trials/{trial_id}", headers=analyst_headers)
    assert fetched.status_code == 200
    assert fetched.json()["conclusion"] == "recommend_switch"

    # 别名路径与分段依据子资源
    alias = client.get(f"/api/curve-comparisons/{trial_id}", headers=analyst_headers)
    assert alias.status_code == 200 and alias.json()["id"] == trial_id
    domain = client.get(f"/api/domain/curve-trials/{trial_id}", headers=analyst_headers)
    assert domain.status_code == 200 and domain.json()["id"] == trial_id
    seg_resp = client.get(f"/api/curve-trials/{trial_id}/segments", headers=analyst_headers)
    assert seg_resp.status_code == 200
    assert len(seg_resp.json()["segments"]) == 2

    # 列表能查到该结论
    listing = client.get("/api/curve-trials", headers=analyst_headers).json()
    assert any(item["id"] == trial_id and item["conclusion"] == "recommend_switch" for item in listing)


def test_default_four_bands_keep_current_when_candidate_worse_somewhere(
    client, analyst_headers, seed_dataset_id
):
    # 不显式给区间 → 按标定范围等宽 4 段并冻结；指数候选在低段/中段略差，
    # 尽管有两段变好，按“各段都不变差”口径仍不得建议换用。
    payload = {
        "dataset_id": seed_dataset_id,
        "label": "默认四段试比",
        "candidate": "exp_decay_ridge",  # 字符串形态也应被接受
    }
    body = _create_trial(client, analyst_headers, seed_dataset_id, payload)
    assert len(body["intervals"]) == 4
    assert body["intervals"][0]["start_n"] == 4.0
    assert body["intervals"][-1]["end_n"] == 20.0
    assert body["conclusion"] == "keep_current", body["reasons"]
    assert body["switch_recommended"] is False
    verdicts = {s["position"]: s["verdict"] for s in body["segments"]}
    assert "worse" in verdicts.values() and "better" in verdicts.values()
    assert any("变差" in reason for reason in body["reasons"])


def test_empty_interval_is_marked_evidence_missing(client, analyst_headers, seed_dataset_id):
    payload = {
        "dataset_id": seed_dataset_id,
        "label": "含空区间的试比",
        "candidate": {"kind": "linear_ridge"},
        "intervals": [
            {"start_n": 4, "end_n": 20},
            {"start_n": 21, "end_n": 25},
        ],
    }
    body = _create_trial(client, analyst_headers, seed_dataset_id, payload)
    assert body["conclusion"] == "insufficient_evidence"
    assert body["switch_recommended"] is False
    empty = body["segments"][1]
    assert empty["status"] == "missing"
    assert empty["holdout_count"] == 0
    assert "空区间" in empty["reason"] and "缺证" in empty["reason"]
    assert body["segments"][0]["status"] == "complete"
    assert any("缺证" in reason for reason in body["reasons"])


def test_viewer_can_read_but_not_create_or_resume(client, viewer_headers, seed_dataset_id):
    assert client.get("/api/curve-trials", headers=viewer_headers).status_code == 200
    payload = {"dataset_id": seed_dataset_id, "label": "观察员提交应被拒", "intervals": [{"start_n": 4, "end_n": 20}]}
    denied = client.post("/api/curve-trials", headers=viewer_headers, json=payload)
    assert denied.status_code == 403

    # 分析员先建一单
    analyst_token = None
    login_resp = client.post(
        "/api/auth/login",
        json={"email": "analyst@demo.local", "password": "Yangfan-demo-2026"},
    )
    analyst_headers = {"Authorization": f"Bearer {login_resp.json()['token']}"}
    body = _create_trial(
        client, analyst_headers, seed_dataset_id,
        {"dataset_id": seed_dataset_id, "label": "权限续跑单", "intervals": [{"start_n": 4, "end_n": 20}]},
    )
    resume_denied = client.post(
        f"/api/curve-trials/{body['id']}/resume", headers=viewer_headers
    )
    assert resume_denied.status_code == 403
    ok = client.post(f"/api/curve-trials/{body['id']}/resume", headers=analyst_headers)
    assert ok.status_code == 200 and ok.json()["id"] == body["id"]


def test_request_validation_and_missing_dataset(client, analyst_headers):
    base = {"dataset_id": "00000000-0000-0000-0000-000000000000", "label": "校验"}
    bad_order = {**base, "intervals": [{"start_n": 10, "end_n": 2}]}
    assert client.post("/api/curve-trials", headers=analyst_headers, json=bad_order).status_code == 422

    bad_kind = {**base, "candidate": {"kind": "not_a_curve"}}
    assert client.post("/api/curve-trials", headers=analyst_headers, json=bad_kind).status_code == 422

    bad_dataset = {
        "dataset_id": "11111111-1111-1111-1111-111111111111",
        "label": "不存在的数据版本",
        "intervals": [{"start_n": 4, "end_n": 20}],
    }
    assert client.post("/api/curve-trials", headers=analyst_headers, json=bad_dataset).status_code == 404

    too_short_id = {**base, "dataset_id": "short"}
    assert client.post("/api/curve-trials", headers=analyst_headers, json=too_short_id).status_code == 422


def test_resume_continues_only_pending_segments_and_never_changes_frozen_batches(
    bootstrap, monkeypatch
):
    """模拟进程在第 2 段提交后中断：续跑只算 pending 段，冻结配置不变。"""
    from sqlalchemy import select

    from src.business import curve_compare as cc
    from src.config.settings import Session
    from src.models.curve_trial import CurveSegment, CurveTrial
    from src.models.dataset import Dataset
    from src.services import curve_trials as svc

    with Session() as db:
        dataset = db.scalar(
            select(Dataset).where(Dataset.name == "缆幕_缩比挂样织条_2026-11-29.csv")
        )
        rows = dataset.rows
        training = [r for r in rows if r.get("split") == "训练"]
        holdout = [r for r in rows if r.get("split") == "留出"]
        intervals = cc.default_intervals(training, 5)
        spec = {"kind": "exp_decay_ridge", "alpha": 0.15, "n_knots": 8, "degree": 3,
                "rates": [0.1, 0.2, 0.4]}
        mono_config = {"reference_sample_id": None, "grid_points": 41, "tolerance_mm": 1e-6}
        fingerprint = svc._fingerprint(training, holdout, intervals, spec, mono_config)

        trial = CurveTrial(
            dataset_id=dataset.id, label="中断续跑场景", actor="analyst@demo.local",
            candidate_kind=spec["kind"], candidate_spec=spec, intervals=intervals,
            mono_config=mono_config, batch_fingerprint=fingerprint,
            training_count=len(training), holdout_count=len(holdout),
            training_sample_ids=[r["sample_id"] for r in training],
            holdout_sample_ids=[r["sample_id"] for r in holdout],
            status="running",
        )
        db.add(trial)
        db.flush()
        for position, interval in enumerate(intervals):
            segment = CurveSegment(
                trial_id=trial.id, position=position,
                start_n=interval["start_n"], end_n=interval["end_n"],
                status="complete" if position < 2 else "pending",
            )
            if position < 2:  # 已提交的历史证据
                segment.holdout_count = 8
                segment.current_mae_mm = 0.123
                segment.candidate_mae_mm = 0.123
                segment.delta_mae_mm = 0.0
                segment.improvement_mae_mm = 0.0
                segment.verdict = "tie"
                segment.evidence = {"records": [], "side_errors": {"fabricated": True}}
            db.add(segment)
        db.commit()
        trial_id = trial.id
        frozen = {
            "fingerprint": fingerprint,
            "intervals": [dict(item) for item in intervals],
            "training_ids": list(trial.training_sample_ids),
            "holdout_ids": list(trial.holdout_sample_ids),
        }

    real_evaluate = cc.evaluate_segment
    called_positions = []

    def spy(position, intervals_arg, holdout_arg, current, candidate):
        called_positions.append(position)
        return real_evaluate(position, intervals_arg, holdout_arg, current, candidate)

    monkeypatch.setattr(svc, "evaluate_segment", spy)

    view = svc.resume_trial(trial_id, "analyst@demo.local")
    assert called_positions == [2, 3, 4]  # 只续跑从未算完的区间
    assert len(view["segments"]) == 5
    assert all(s["status"] in ("complete", "missing") for s in view["segments"])
    # 已完成段的证据原样保留（未重算）
    for segment in view["segments"][:2]:
        assert segment["side_errors"].get("fabricated") is True
        assert segment["current_mae_mm"] == pytest.approx(0.123)
    # 训练批/留出批/区间/指纹一律未被重试改写
    assert view["batch"]["fingerprint"] == frozen["fingerprint"]
    assert view["intervals"] == frozen["intervals"]
    assert view["batch"]["training_sample_ids"] == frozen["training_ids"]
    assert view["batch"]["holdout_sample_ids"] == frozen["holdout_ids"]
    assert view["status"] == "completed"
    assert view["conclusion"] in {
        cc.CONCLUSION_RECOMMEND, cc.CONCLUSION_KEEP, cc.CONCLUSION_NO_EVIDENCE
    }

    # 再次续跑：没有 pending 段，不再触发任何区间计算，结论稳定
    called_positions.clear()
    second = svc.resume_trial(trial_id, "analyst@demo.local")
    assert called_positions == []
    assert second["conclusion"] == view["conclusion"]
