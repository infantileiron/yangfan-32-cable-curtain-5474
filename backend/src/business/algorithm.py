from .curve import DropCurve
from .observations import partition
from .trial import propose, trial_cards


def analyze(rows, parameter):
    training, holdout, pending = partition(rows)
    curve = DropCurve(training)
    metrics, margin = curve.evaluate(holdout)
    sheet = trial_cards([propose(row, curve, margin, parameter) for row in pending])
    return {
        "summary": f"{len(pending)} 幅缩比标样，{len(sheet['cards'])} 幅可进入台架试调。",
        "rows": sheet["rows"], "metrics": metrics,
        "notes": [
            "待调只扫描历史张力内、台架允许的半牛顿刻度。",
            "误差带使用同台架模拟留出样本的经验 P90；上架前应在试条上重新测量。",
            "结果适用于展陈缩比标样，现场结构承载由独立工程验收负责。",
        ],
    }
