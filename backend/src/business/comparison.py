"""曲线试比核心的兼容入口。

主实现位于 :mod:`src.business.curve_compare`；本模块把最常用的入口与
``compare_curves`` 别名集中转出，方便脚本、评测与其它业务模块直接引用。
"""

from .curve_compare import (
    CANDIDATE_KINDS,
    CANDIDATE_LABELS,
    CONCLUSION_KEEP,
    CONCLUSION_MONOTONICITY_REJECTED,
    CONCLUSION_NO_EVIDENCE,
    CONCLUSION_RECOMMEND,
    CONCLUSION_LABELS,
    CURRENT_CURVE_SPEC,
    DEFAULT_CANDIDATE_KIND,
    DEFAULT_CANDIDATE_PARAMS,
    DEFAULT_GRID_POINTS,
    DEFAULT_INTERVAL_COUNT,
    DEFAULT_MONOTONIC_TOLERANCE_MM,
    EPS_MAE,
    SEGMENT_COMPLETE,
    SEGMENT_MISSING,
    SEGMENT_STATUS_LABELS,
    VERDICT_BETTER,
    VERDICT_LABELS,
    VERDICT_MISSING,
    VERDICT_TIE,
    VERDICT_WORSE,
    CurrentSplineCurve,
    ExpDecayRidgeCandidate,
    LinearRidgeCandidate,
    RowCurve,
    SplineRidgeCandidate,
    build_candidate,
    build_current,
    check_monotonicity,
    decide,
    default_intervals,
    evaluate_segment,
    format_n,
    interval_position,
    missing_segment,
    monotonicity_failure,
    normalize_intervals,
    run_comparison,
    select_reference_row,
    tension_range,
)

#: 语义化别名：一轮完整的候选/现行曲线分段试比。
compare_curves = run_comparison
compare_trial = run_comparison

__all__ = [
    "CANDIDATE_KINDS", "CANDIDATE_LABELS", "CONCLUSION_KEEP",
    "CONCLUSION_MONOTONICITY_REJECTED", "CONCLUSION_NO_EVIDENCE",
    "CONCLUSION_RECOMMEND", "CONCLUSION_LABELS", "CURRENT_CURVE_SPEC",
    "DEFAULT_CANDIDATE_KIND", "DEFAULT_CANDIDATE_PARAMS", "DEFAULT_GRID_POINTS",
    "DEFAULT_INTERVAL_COUNT", "DEFAULT_MONOTONIC_TOLERANCE_MM", "EPS_MAE",
    "SEGMENT_COMPLETE", "SEGMENT_MISSING", "SEGMENT_STATUS_LABELS",
    "VERDICT_BETTER", "VERDICT_LABELS", "VERDICT_MISSING", "VERDICT_TIE",
    "VERDICT_WORSE", "CurrentSplineCurve", "ExpDecayRidgeCandidate",
    "LinearRidgeCandidate", "RowCurve", "SplineRidgeCandidate",
    "build_candidate", "build_current", "check_monotonicity", "compare_curves",
    "compare_trial", "decide", "default_intervals", "evaluate_segment",
    "format_n", "interval_position", "missing_segment", "monotonicity_failure",
    "normalize_intervals", "run_comparison", "select_reference_row",
    "tension_range",
]
