from fastapi import APIRouter, HTTPException

from src.config.settings import Session
from src.constants.workflow import Stage
from src.services.runs import require

from .trial import trial_cards

router = APIRouter()


@router.get("/domain/curtain-trial/{run_id}", summary="读取缩比织幕的台架试调卡")
def read_trial_cards(run_id: str):
    with Session() as db:
        run = require(db, run_id)
        if run.status != Stage.SUCCEEDED.value or run.result is None:
            raise HTTPException(409, "计算完成后才能领取试调卡。")
        return {"run_id": run.id, **trial_cards(run.result["rows"])}
