"""曲线试比核心规则测试：单调性、分段 MAE、缺证、换用决策矩阵与续跑回调。"""

import math

import pytest

from src.business import curve_compare as cc


class StubCurve(cc.RowCurve):
    """按 (row, tension) 返回确定性预测的桩曲线，并记录调用。"""

    kind = "stub"
    label = "桩曲线"

    def __init__(self, value_fn, kind="stub", label="桩曲线", raise_on_rows=False):
        self.value_fn = value_fn
        self.kind = kind
        self.label = label
        self.raise_on_rows = raise_on_rows
        self.row_calls = 0
        self.at_calls = 0

    def predict_rows(self, rows):
        self.row_calls += 1
        if self.raise_on_rows:
            raise RuntimeError("桩曲线漏算")
        return [float(self.value_fn(row, row["trial_tension_n"])) for row in rows]

    def predict_at(self, row, tensions):
        self.at_calls += 1
        return [float(self.value_fn(row, float(t))) for t in tensions]

    def spec(self):
        return {"kind": self.kind}


def make_rows(tensions, y_fn, sample_prefix="T"):
    return [
        {
            "sample_id": f"{sample_prefix}{i:03d}",
            "split": "训练",
            "exhibit": "桩挂样",
            "fabric": "细绢",
            "span_cm": 50,
            "cloth_g_m2": 150,
            "edge_fold_cm": 3,
            "trial_tension_n": float(t),
            "measured_drop_mm": float(y_fn(t)),
        }
        for i, t in enumerate(tensions)
    ]


@pytest.fixture()
def calibration():
    # 训练标定范围 4–20 N，张力点覆盖每 2 N。
    train_tensions = list(range(4, 21, 2))
    train = make_rows(train_tensions, lambda t: 60 - 2 * t)
    # 留出读数：每段各放若干，真实垂量 = 60 - 2t。
    holdout_tensions = [4, 5, 7, 9, 11, 13, 15, 17, 19, 20]
    holdout = make_rows(holdout_tensions, lambda t: 60 - 2 * t, sample_prefix="H")
    intervals = [
        {"start_n": 4, "end_n": 10},
        {"start_n": 10, "end_n": 16},
        {"start_n": 16, "end_n": 20},
    ]
    return train, holdout, intervals


def test_switch_when_all_segments_better_and_monotone(calibration):
    train, holdout, intervals = calibration
    truth = lambda row, t: 60 - 2 * t  # noqa: E731
    current = StubCurve(lambda row, t: truth(row, t) + 1.0, kind="current")  # 恒定 +1 偏差
    candidate = StubCurve(truth, kind="candidate")  # 精确且单调下降

    result = cc.run_comparison(
        training=train, holdout=holdout, intervals=intervals,
        current=current, candidate=candidate, grid_points=41,
    )

    assert result["conclusion"] == cc.CONCLUSION_RECOMMEND
    assert result["switch_recommended"] is True
    assert result["monotonicity"]["passed"] is True
    assert result["monotonicity"]["max_rebound_mm"] == 0.0
    assert [s["verdict"] for s in result["segments"]] == ["better", "better", "better"]
    assert all(s["status"] == cc.SEGMENT_COMPLETE for s in result["segments"])
    for segment in result["segments"]:
        assert segment["current_mae_mm"] == pytest.approx(1.0)
        assert segment["candidate_mae_mm"] == pytest.approx(0.0)
        assert segment["holdout_count"] >= 1
        assert len(segment["records"]) == segment["holdout_count"]
    # 依据文案包含各段改善量
    assert any("变好区间" in reason for reason in result["reasons"])


def test_empty_interval_marks_missing_and_blocks_switch(calibration):
    train, holdout, _ = calibration
    intervals = [
        {"start_n": 4, "end_n": 8},    # 有读数 4,5,7
        {"start_n": 8, "end_n": 12},   # 有读数 9,11
        {"start_n": 12, "end_n": 16},  # 有读数 13,15
        {"start_n": 16, "end_n": 20}, # 有读数 17,19,20
        {"start_n": 21, "end_n": 25}, # 空区间
    ]
    candidate = StubCurve(lambda row, t: 60 - 2 * t)
    current = StubCurve(lambda row, t: 60 - 2 * t + 0.2)

    result = cc.run_comparison(
        training=train, holdout=holdout, intervals=intervals,
        current=current, candidate=candidate,
    )

    assert result["conclusion"] == cc.CONCLUSION_NO_EVIDENCE
    assert result["switch_recommended"] is False
    missing = result["segments"][-1]
    assert missing["status"] == cc.SEGMENT_MISSING
    assert missing["holdout_count"] == 0
    assert "空区间" in missing["reason"] and "缺证" in missing["reason"]
    assert all(s["status"] == cc.SEGMENT_COMPLETE for s in result["segments"][:-1])
    assert any("缺证" in reason for reason in result["reasons"])


def test_one_side_missed_computation_marks_segment_missing(calibration):
    train, holdout, intervals = calibration
    current = StubCurve(lambda row, t: 60 - 2 * t, raise_on_rows=True, kind="current")
    candidate = StubCurve(lambda row, t: 60 - 2 * t, kind="candidate")

    result = cc.run_comparison(
        training=train, holdout=holdout, intervals=intervals,
        current=current, candidate=candidate,
    )

    assert result["conclusion"] == cc.CONCLUSION_NO_EVIDENCE
    assert all(s["status"] == cc.SEGMENT_MISSING for s in result["segments"])
    segment = result["segments"][0]
    assert "current" in segment["side_errors"]
    assert "漏算" in segment["reason"]


def test_candidate_worse_in_any_segment_keeps_current(calibration):
    train, holdout, intervals = calibration
    # 现行精确；候选恒定 +1 偏差 → 每段都变差，但候选本身仍单调（无回升）。
    current = StubCurve(lambda row, t: 60 - 2 * t, kind="current")
    candidate = StubCurve(lambda row, t: 59 - 2 * t, kind="candidate")

    result = cc.run_comparison(
        training=train, holdout=holdout, intervals=intervals,
        current=current, candidate=candidate,
    )

    assert result["monotonicity"]["passed"] is True
    assert result["conclusion"] == cc.CONCLUSION_KEEP
    assert result["switch_recommended"] is False
    assert all(s["verdict"] == cc.VERDICT_WORSE for s in result["segments"])
    assert any("候选变差" in reason for reason in result["reasons"])


def test_all_segments_tie_does_not_recommend(calibration):
    train, holdout, intervals = calibration
    current = StubCurve(lambda row, t: 60 - 2 * t, kind="current")
    candidate = StubCurve(lambda row, t: 60 - 2 * t + 1e-12, kind="candidate")

    result = cc.run_comparison(
        training=train, holdout=holdout, intervals=intervals,
        current=current, candidate=candidate,
    )
    assert result["conclusion"] == cc.CONCLUSION_KEEP
    assert all(s["verdict"] == cc.VERDICT_TIE for s in result["segments"])
    assert any("没有至少一段变好" in reason for reason in result["reasons"])


def test_candidate_rebound_blocks_switch_even_if_mae_better(calibration):
    train, holdout, intervals = calibration

    def wiggly(row, t):
        # 总体接近真值，但在 12–14 N 之间制造一个明显回升台阶。
        base = 60 - 2 * t
        if 12.0 <= t <= 14.0:
            return base + 4.0
        return base

    current = StubCurve(lambda row, t: 60 - 2 * t + 0.5, kind="current")
    candidate = StubCurve(wiggly, kind="candidate")

    mono = cc.check_monotonicity(candidate, train[0], 4, 20, grid_points=81, tolerance_mm=1e-6)
    assert mono["passed"] is False
    assert mono["rebound_steps"] >= 1
    assert mono["max_rebound_mm"] > 3.0

    result = cc.run_comparison(
        training=train, holdout=holdout, intervals=intervals,
        current=current, candidate=candidate, grid_points=81,
    )
    assert result["conclusion"] == cc.CONCLUSION_MONOTONICITY_REJECTED
    assert result["switch_recommended"] is False
    assert any("回升" in reason for reason in result["reasons"])


def test_progress_callback_fires_per_segment_and_can_simulate_interruption(calibration):
    train, holdout, intervals = calibration
    current = StubCurve(lambda row, t: 60 - 2 * t + 1.0, kind="current")
    candidate = StubCurve(lambda row, t: 60 - 2 * t, kind="candidate")

    completed = []

    def progress(segment):
        completed.append(segment["position"])
        if len(completed) == 2:
            raise KeyboardInterrupt("模拟试比进程在第 2 段后中断")

    with pytest.raises(KeyboardInterrupt):
        cc.run_comparison(
            training=train, holdout=holdout, intervals=intervals,
            current=current, candidate=candidate, progress=progress,
        )
    assert completed == [0, 1]
    # 续跑视角：逐段结果本身可独立重算，已算段证据可直接复用。
    resumed = cc.run_comparison(
        training=train, holdout=holdout, intervals=intervals,
        current=current, candidate=candidate,
    )
    assert [s["position"] for s in resumed["segments"]] == [0, 1, 2]
    assert resumed["conclusion"] == cc.CONCLUSION_RECOMMEND


def test_interval_normalization_accepts_shapes_and_rejects_bad():
    assert cc.normalize_intervals([[4, 8], {"lo": 8, "hi": 12}, {"start": 12, "end": 16}]) == [
        {"start_n": 4.0, "end_n": 8.0},
        {"start_n": 8.0, "end_n": 12.0},
        {"start_n": 12.0, "end_n": 16.0},
    ]
    with pytest.raises(ValueError):
        cc.normalize_intervals([{"start_n": 10, "end_n": 2}])
    with pytest.raises(ValueError):
        cc.normalize_intervals([])


def test_interval_assignment_boundary_semantics():
    intervals = cc.normalize_intervals([(4, 8), (8, 12), (12, 20)])
    assert cc.interval_position(4.0, intervals) == 0
    assert cc.interval_position(7.999, intervals) == 0
    assert cc.interval_position(8.0, intervals) == 1   # 边界归下一段
    assert cc.interval_position(12.0, intervals) == 2
    assert cc.interval_position(20.0, intervals) == 2  # 末段右端闭合
    assert cc.interval_position(20.5, intervals) is None


def test_builtin_candidates_fit_same_batch_and_are_finite():
    from src.business.demo import demo_rows
    from src.business.observations import partition

    rows = demo_rows()
    train, holdout, _ = partition(rows)
    for kind in cc.CANDIDATE_KINDS:
        candidate = cc.build_candidate(kind, train, cc.DEFAULT_CANDIDATE_PARAMS[kind])
        preds = candidate.predict_rows(holdout[:5])
        assert len(preds) == 5
        assert all(math.isfinite(float(p)) for p in preds)
    current = cc.build_current(train)
    assert len(current.predict_rows(holdout[:5])) == 5
