"""提交记录关联唯一审核快照，兼容已有无快照记录。"""
import sqlalchemy as sa

from alembic import op

revision = "0005"
down_revision = "0004"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "prescription_submissions",
        sa.Column("review_id", sa.String(36), nullable=True, comment="已消费的审核快照 ID；历史记录为空"),
    )
    op.create_index("uq_prescription_submissions_review", "prescription_submissions", ["review_id"], unique=True)


def downgrade() -> None:
    op.drop_index("uq_prescription_submissions_review", table_name="prescription_submissions")
    op.drop_column("prescription_submissions", "review_id")
