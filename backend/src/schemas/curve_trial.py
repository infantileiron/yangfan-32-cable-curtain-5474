from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, StringConstraints, field_validator, model_validator

from src.schemas.requests import Name, Request

TrialDatasetId = Annotated[str, StringConstraints(min_length=36, max_length=36)]
ReferenceSampleId = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=120)]

CandidateKind = Literal["linear_ridge", "exp_decay_ridge", "spline_ridge"]


class IntervalInput(BaseModel):
    """预定张力区间，端点单位 N，允许 [起点, 终点] 闭/半开分配由引擎统一处理。"""

    model_config = ConfigDict(extra="forbid")

    start_n: FiniteFloat = Field(ge=-1000.0, le=10000.0)
    end_n: FiniteFloat = Field(ge=-1000.0, le=10000.0)

    @model_validator(mode="after")
    def _check_order(self):
        if self.start_n > self.end_n:
            raise ValueError("张力区间起点不得大于终点。")
        return self


class CandidateInput(BaseModel):
    """候选曲线规格；默认指数衰减岭回归候选（物理形状贴合垂量随张力先快后慢下降）。"""

    model_config = ConfigDict(extra="forbid")

    kind: CandidateKind = "exp_decay_ridge"
    alpha: FiniteFloat = Field(default=0.15, ge=0.0, le=100.0)
    n_knots: int = Field(default=8, ge=4, le=20)
    degree: int = Field(default=3, ge=1, le=5)
    rates: list[Annotated[FiniteFloat, Field(ge=0.0001, le=10.0)]] = Field(
        default_factory=lambda: [0.1, 0.2, 0.4], max_length=8
    )


class CurveTrialRequest(Request):
    """创建曲线试比单。

    - ``intervals`` 可省略：省略时按训练标定范围等宽切 4 段，并在落库时冻结；
    - 区间元素兼容 ``{"start_n":..,"end_n":..}``、``{"lo":..,"hi":..}`` 与 ``[lo, hi]``；
    - ``candidate`` 兼容类型字符串（如 ``"linear_ridge"``）或完整规格对象。
    """

    dataset_id: TrialDatasetId
    label: Name
    intervals: list[IntervalInput] | None = Field(default=None, max_length=20)
    candidate: CandidateInput | str | None = None
    reference_sample_id: ReferenceSampleId | None = None
    grid_points: int = Field(default=61, ge=9, le=501)
    monotonic_tolerance_mm: FiniteFloat = Field(default=1e-6, ge=0.0, le=1.0)

    @field_validator("intervals", mode="before")
    @classmethod
    def _coerce_intervals(cls, value):
        if value is None:
            return None
        if not isinstance(value, (list, tuple)):
            raise ValueError("intervals 必须是区间列表。")
        coerced = []
        for item in value:
            if isinstance(item, (list, tuple)):
                if len(item) != 2:
                    raise ValueError("张力区间须为 [起点, 终点] 两元组。")
                coerced.append({"start_n": item[0], "end_n": item[1]})
            elif isinstance(item, dict):
                if "start_n" not in item and "start" in item:
                    item = {**item, "start_n": item["start"], "end_n": item["end"]}
                if "start_n" not in item and "lo" in item:
                    item = {**item, "start_n": item["lo"], "end_n": item["hi"]}
                coerced.append(item)
            else:
                coerced.append(item)
        return coerced

    @field_validator("candidate", mode="before")
    @classmethod
    def _coerce_candidate(cls, value):
        if isinstance(value, str):
            return {"kind": value}
        return value

    @field_validator("reference_sample_id", mode="before")
    @classmethod
    def _blank_reference(cls, value):
        if value is None:
            return None
        if isinstance(value, str) and not value.strip():
            return None
        return value
