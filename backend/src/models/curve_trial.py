from datetime import datetime

from sqlalchemy import JSON, Float, ForeignKey, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from src.models.base import Base, new_id, utcnow

#: 试比单生命周期：已建单待算 / 计算中 / 已算完（结论可能是建议换用、维持或缺证）。
TRIAL_QUEUED = "queued"
TRIAL_RUNNING = "running"
TRIAL_COMPLETED = "completed"

#: 区间段状态：待算（中断后由续跑拾取）/ 证据齐全 / 缺证（空区间或一方漏算，终态）。
SEGMENT_PENDING = "pending"
SEGMENT_COMPLETE = "complete"
SEGMENT_MISSING = "missing"


class CurveTrial(Base):
    """一条候选曲线与现行样条的一次试比。

    创建时即冻结训练批、留出批、预定区间与候选参数，并写入指纹；
    续跑/重试只读取这些冻结字段，绝不接受新的批次或区间。
    """

    __tablename__ = "curve_trials"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    dataset_id: Mapped[str] = mapped_column(String(36), ForeignKey("datasets.id"), index=True)
    label: Mapped[str] = mapped_column(String(100))
    actor: Mapped[str] = mapped_column(String(160))

    candidate_kind: Mapped[str] = mapped_column(String(60))
    candidate_spec: Mapped[dict] = mapped_column(JSON)
    intervals: Mapped[list] = mapped_column(JSON)
    mono_config: Mapped[dict] = mapped_column(JSON)

    batch_fingerprint: Mapped[str] = mapped_column(String(64))
    training_count: Mapped[int] = mapped_column(Integer, default=0)
    holdout_count: Mapped[int] = mapped_column(Integer, default=0)
    training_sample_ids: Mapped[list] = mapped_column(JSON)
    holdout_sample_ids: Mapped[list] = mapped_column(JSON)

    status: Mapped[str] = mapped_column(String(20), default=TRIAL_QUEUED, index=True)
    conclusion: Mapped[str | None] = mapped_column(String(40), nullable=True, index=True)
    conclusion_label: Mapped[str | None] = mapped_column(String(120), nullable=True)
    decision_reasons: Mapped[list | None] = mapped_column(JSON, nullable=True)
    monotonicity_result: Mapped[dict | None] = mapped_column(JSON, nullable=True)

    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    attempts: Mapped[int] = mapped_column(Integer, default=0)

    created_at: Mapped[datetime] = mapped_column(default=utcnow)
    started_at: Mapped[datetime | None]
    finished_at: Mapped[datetime | None]


class CurveSegment(Base):
    """一个预定张力区间的试比依据；每段算完即提交，中断后只续跑 pending 段。"""

    __tablename__ = "curve_segments"
    __table_args__ = (UniqueConstraint("trial_id", "position", name="uq_curve_segment_position"),)

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    trial_id: Mapped[str] = mapped_column(String(36), ForeignKey("curve_trials.id"), index=True)
    position: Mapped[int] = mapped_column(Integer)
    start_n: Mapped[float] = mapped_column(Float)
    end_n: Mapped[float] = mapped_column(Float)

    status: Mapped[str] = mapped_column(String(20), default=SEGMENT_PENDING, index=True)
    reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    holdout_count: Mapped[int] = mapped_column(Integer, default=0)

    current_mae_mm: Mapped[float | None] = mapped_column(Float, nullable=True)
    candidate_mae_mm: Mapped[float | None] = mapped_column(Float, nullable=True)
    delta_mae_mm: Mapped[float | None] = mapped_column(Float, nullable=True)
    improvement_mae_mm: Mapped[float | None] = mapped_column(Float, nullable=True)
    verdict: Mapped[str | None] = mapped_column(String(20), nullable=True)

    #: 逐留出读数预测/误差、双方漏算错误等完整依据。
    evidence: Mapped[dict | None] = mapped_column(JSON, nullable=True)

    attempts: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[datetime] = mapped_column(default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(default=utcnow, onupdate=utcnow)
