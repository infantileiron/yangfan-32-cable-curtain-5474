"""曲线试比接口：创建试比、查询换用结论与各段依据、中断后续跑。

主路径 ``/api/curve-trials``；同时登记 ``/api/curve-comparisons`` 与
``/api/domain/curve-trials`` 等别名，语义完全一致。所有接口都要求登录，
创建与续跑仅分析员可操作，观察员/复核员可只读查询。
"""

from fastapi import APIRouter, Depends

from src.routes.dependencies import analyst, current_account
from src.schemas.curve_trial import CurveTrialRequest
from src.services import curve_trials as service

router = APIRouter(dependencies=[Depends(current_account)])


@router.get("/curve-trials", summary="查询曲线试比单列表（含换用结论摘要）")
@router.get("/curve-comparisons", summary="查询曲线试比单列表（别名）")
@router.get("/curve-comparison", summary="查询曲线试比单列表（单数别名）")
def list_curve_trials(_account=Depends(current_account)):
    return service.list_trials()


@router.post("/curve-trials", status_code=201, summary="提交候选曲线与现行样条的分段试比")
@router.post("/curve-comparisons", status_code=201, summary="提交曲线试比（别名）")
@router.post("/curve-comparison", status_code=201, summary="提交曲线试比（单数别名）")
def create_curve_trial(body: CurveTrialRequest, account=Depends(analyst)):
    return service.create_trial(body, account.email)


@router.get("/curve-trials/{trial_id}", summary="查询换用结论与各段依据")
@router.get("/curve-comparisons/{trial_id}", summary="查询换用结论与各段依据（别名）")
@router.get("/curve-comparison/{trial_id}", summary="查询换用结论与各段依据（单数别名）")
@router.get("/domain/curve-trials/{trial_id}", summary="域接口：曲线试比结论与分段依据")
@router.get("/domain/curve-comparison/{trial_id}", summary="域接口：曲线试比结论与分段依据（别名）")
def get_curve_trial(trial_id: str, _account=Depends(current_account)):
    return service.detail(trial_id)


@router.post("/curve-trials/{trial_id}/resume", summary="续跑中断后从未算完的区间（冻结批次与区间）")
@router.post("/curve-comparisons/{trial_id}/resume", summary="续跑曲线试比（别名）")
@router.post("/curve-comparison/{trial_id}/resume", summary="续跑曲线试比（单数别名）")
def resume_curve_trial(trial_id: str, account=Depends(analyst)):
    return service.resume_trial(trial_id, account.email)


@router.get("/curve-trials/{trial_id}/segments", summary="只读取各张力区间的试比依据")
@router.get("/curve-comparisons/{trial_id}/segments", summary="只读取各张力区间依据（别名）")
@router.get("/curve-comparison/{trial_id}/segments", summary="只读取各张力区间依据（单数别名）")
def get_curve_segments(trial_id: str, _account=Depends(current_account)):
    return service.segments_detail(trial_id)
