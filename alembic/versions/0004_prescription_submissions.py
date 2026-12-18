"""处方提交与风险确认记录。"""
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from alembic import op

revision = "0004"
down_revision = "0003"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "prescription_submissions",
        sa.Column("id", sa.BigInteger(), primary_key=True, autoincrement=True),
        sa.Column("created_at", sa.DateTime(), nullable=False, server_default=sa.func.now()),
        sa.Column("updated_at", sa.DateTime(), nullable=False, server_default=sa.func.now()),
        sa.Column("doctor_id", sa.String(64), nullable=False, comment="提交医生账号 ID"),
        sa.Column("drugs", postgresql.JSONB(astext_type=sa.Text()), nullable=False, comment="提交药品及剂量"),
        sa.Column("risks", postgresql.JSONB(astext_type=sa.Text()), nullable=False, comment="风险详情及医生确认状态"),
    )
    op.create_index("ix_prescription_submissions_doctor", "prescription_submissions", ["doctor_id"])


def downgrade() -> None:
    op.drop_index("ix_prescription_submissions_doctor", table_name="prescription_submissions")
    op.drop_table("prescription_submissions")
