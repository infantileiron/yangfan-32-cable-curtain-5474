from math import ceil, floor


def propose(row, curve, margin, tolerance):
    desired = row["target_drop_mm"]
    below, above = desired - tolerance, desired + tolerance
    low = ceil(curve.tension_min * 2)
    high = floor(min(curve.tension_max, row["rack_limit_n"]) * 2)
    gap = curve.uncovered(row)
    available = None
    if gap:
        action, reason = "补测台架曲线", f"{gap}超训练覆盖"
    elif high < low:
        action, reason = "缩跨重挂", "台架上限低于最低标定张力"
    else:
        tensions = [step / 2 for step in range(low, high + 1)]
        estimates = curve.predict(row, tensions)
        options = [
            (tension, estimate) for tension, estimate in zip(tensions, estimates, strict=True)
            if below <= estimate - margin and estimate + margin <= above
        ]
        if options:
            available = options[0]
            action, reason = "签发试调", "预测垂量及留出留量落入目标带"
        elif min(estimates) - margin > above:
            action, reason = "缩跨重挂", "可用张力范围内仍下垂过量"
        else:
            action, reason = "复核目标垂量", "可用刻度的垂量覆盖未进入目标带"
    return {
        "sample_id": row["sample_id"], "exhibit": row["exhibit"], "fabric": row["fabric"],
        "span_cm": row["span_cm"], "target_drop_mm": desired,
        "acceptable_min_mm": round(below, 3), "acceptable_max_mm": round(above, 3),
        "rack_limit_n": row["rack_limit_n"],
        "start_tension_n": low / 2 if available is not None else None,
        "trial_tension_n": available[0] if available is not None else None,
        "predicted_drop_mm": round(float(available[1]), 3) if available is not None else None,
        "decision": action, "reason": reason,
    }


def trial_cards(rows):
    rows = sorted(rows, key=lambda row: row["sample_id"])
    return {
        "rows": rows,
        "cards": [
            {
                "sample_id": row["sample_id"],
                "start_n": row["start_tension_n"],
                "stop_n": row["trial_tension_n"],
                "increment_n": 0.5,
                "acceptable_drop_mm": [row["acceptable_min_mm"], row["acceptable_max_mm"]],
                "observation_seconds": 10,
            }
            for row in rows if row["trial_tension_n"] is not None
        ],
        "shutdown_rule": "仅用于缩比台架。逐档等待读数稳定，实测垂量进入目标带即停。到试调张力仍不满足则撤回试单。",
    }
