from sqlalchemy import Boolean, Index, SmallInteger, String
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from src.core.base_model import BaseModel


class KnowledgeFeedback(BaseModel):
    """用户对知识问答回答的反馈记录。"""
    __tablename__ = "knowledge_feedback"

    user_id: Mapped[str] = mapped_column(String(64), nullable=False, comment="用户 ID")
    question: Mapped[str] = mapped_column(String(500), nullable=False, comment="用户提问")
    answer_preview: Mapped[str] = mapped_column(String(500), default="", comment="系统回答预览")
    rating: Mapped[int] = mapped_column(SmallInteger, default=0, comment="1=有用, -1=无用, 0=未评价")
    comment: Mapped[str] = mapped_column(String(1000), default="", comment="用户文字反馈")
    intent: Mapped[str] = mapped_column(String(50), default="", comment="检索意图")
    channels: Mapped[str] = mapped_column(String(100), default="", comment="使用的检索通道")

    __table_args__ = (
        Index("ix_knowledge_feedback_user", "user_id"),
        Index("ix_knowledge_feedback_rating", "rating"),
    )


class KnowledgeNotification(BaseModel):
    """知识文档更新通知。"""
    __tablename__ = "knowledge_notifications"

    doc_name: Mapped[str] = mapped_column(String(256), nullable=False, comment="文档名称")
    doc_type: Mapped[str] = mapped_column(String(50), nullable=False, comment="文档类型")
    category: Mapped[str] = mapped_column(String(100), nullable=False, comment="所属分类")
    action: Mapped[str] = mapped_column(String(20), default="upload", comment="操作类型")
    is_read: Mapped[bool] = mapped_column(Boolean, default=False, comment="是否已读")

    __table_args__ = (
        Index("ix_knowledge_notifications_category", "category"),
        Index("ix_knowledge_notifications_is_read", "is_read"),
    )


class PrescriptionSubmission(BaseModel):
    """医生已审核并确认风险后提交的处方记录，不存患者联系方式或证件号。"""
    __tablename__ = "prescription_submissions"

    doctor_id: Mapped[str] = mapped_column(String(64), nullable=False, comment="提交医生账号 ID")
    review_id: Mapped[str | None] = mapped_column(String(36), nullable=True, comment="已消费的审核快照 ID；历史记录为空")
    drugs: Mapped[list] = mapped_column(JSONB, nullable=False, comment="提交药品及剂量")
    risks: Mapped[list] = mapped_column(JSONB, nullable=False, comment="风险详情及医生确认状态")

    __table_args__ = (
        Index("ix_prescription_submissions_doctor", "doctor_id"),
        Index("uq_prescription_submissions_review", "review_id", unique=True),
    )
