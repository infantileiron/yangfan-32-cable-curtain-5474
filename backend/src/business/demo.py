from math import exp
from random import Random

from .observations import FABRICS


def demo_rows():
    rng = Random(291132)
    rows = []
    for stage, marker, count in (("训练", "T", 112), ("留出", "H", 36)):
        for index in range(count):
            fabric = FABRICS[index % 3]
            tension = 4 + index % 33 * 0.5
            span, weight, fold = rng.randint(30, 75), rng.randint(85, 250), rng.randint(1, 6)
            if index in {0, 1}:
                span, weight, fold = [(30, 85, 1), (75, 250, 6)][index]
            drop = (36 * exp(-0.135 * (tension - 4)) + 0.29 * span + 0.025 * weight
                    + 0.6 * fold + (0, 1.8, 4.0)[index % 3] + rng.gauss(0, 0.28))
            rows.append(record(f"LM-{marker}{index + 1:03}", stage, f"往期幕条 {index % 12 + 1:02}",
                               fabric, span, weight, fold, tension, round(drop, 2), None, None))
    trials = [
        ("回廊细绢", "细绢", 48, 140, 3, 32, 20),
        ("背投厚幕", "短绒", 66, 205, 5, 25, 11),
        ("折返长跨", "仿麻", 86, 150, 3, 38, 20),
        ("侧门试条", "仿麻", 45, 125, 2, 53, 19),
        ("矮隔断", "细绢", 37, 110, 2, 35, 3),
    ]
    for index, values in enumerate(trials, 1):
        name, fabric, span, weight, fold, desired, cap = values
        rows.append(record(f"LM-P{index:02}", "待调", name, fabric, span, weight, fold, None, None, desired, cap))
    return rows


def record(sid, stage, exhibit, fabric, span, weight, fold, tension, drop, target, rack_cap):
    return {
        "sample_id": sid, "split": stage, "exhibit": exhibit, "fabric": fabric,
        "span_cm": span, "cloth_g_m2": weight, "edge_fold_cm": fold,
        "trial_tension_n": tension, "measured_drop_mm": drop, "target_drop_mm": target, "rack_limit_n": rack_cap,
    }
