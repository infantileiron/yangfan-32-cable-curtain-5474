"""登记一条演示用曲线试比单：指数衰减候选 vs 现行样条，默认标定范围等宽四段。

用法（backend/ 目录下，与 seed_demo 相同的数据库环境）：

    python -m scripts.seed_curve_trial

同标签只登记一次；重复执行直接回查已有结论。
"""

import json
import logging

from sqlalchemy import select

from migrations.bootstrap import migrate
from src.config.settings import Session, engine
from src.models.curve_trial import CurveTrial
from src.models.dataset import Dataset
from src.schemas.curve_trial import CurveTrialRequest
from src.services.curve_trials import create_trial

DEMO_TRIAL_LABEL = "候选指数曲线 vs 现行样条·预定四段试比（2026-11-29 班次）"
SEED_DATASET_NAME = "缆幕_缩比挂样织条_2026-11-29.csv"
SEED_ACTOR = "seed@demo.local"

log = logging.getLogger(__name__)


def ensure_demo_curve_trial() -> dict:
    with Session() as db:
        existing = db.scalar(select(CurveTrial).where(CurveTrial.label == DEMO_TRIAL_LABEL))
        if existing is not None:
            return {"id": existing.id, "created": False, "conclusion": existing.conclusion}
        dataset = db.scalar(select(Dataset).where(Dataset.name == SEED_DATASET_NAME))
        if dataset is None:
            raise RuntimeError("演示数据集不存在，请先运行 python -m scripts.seed_demo。")
        dataset_id = dataset.id

    body = CurveTrialRequest(
        dataset_id=dataset_id,
        label=DEMO_TRIAL_LABEL,
        candidate={"kind": "exp_decay_ridge"},
        # 不指定 intervals：服务按训练标定范围 [4, 20] N 等宽切 4 段并冻结。
    )
    view = create_trial(body, SEED_ACTOR)
    return {
        "id": view["id"],
        "created": True,
        "conclusion": view["conclusion"],
        "conclusion_label": view["conclusion_label"],
        "segments": len(view["segments"]),
        "label": DEMO_TRIAL_LABEL,
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    migrate(engine)
    print(json.dumps(ensure_demo_curve_trial(), ensure_ascii=False, indent=2))
