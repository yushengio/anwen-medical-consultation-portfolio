"""服务端账号及权限绑定。"""
import sqlalchemy as sa
from alembic import op

revision = "0003"
down_revision = "0002"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "accounts",
        sa.Column("id", sa.BigInteger(), primary_key=True, autoincrement=True),
        sa.Column("created_at", sa.DateTime(), nullable=False, server_default=sa.func.now(), comment="创建时间"),
        sa.Column("updated_at", sa.DateTime(), nullable=False, server_default=sa.func.now(), comment="更新时间"),
        sa.Column("username", sa.String(64), unique=True, nullable=False),
        sa.Column("password_hash", sa.String(60), nullable=False),
        sa.Column("role", sa.String(16), nullable=False),
        sa.Column("active", sa.Boolean(), nullable=False, server_default=sa.true()),
        sa.Column("patient_id", sa.BigInteger(), sa.ForeignKey("patients.id", ondelete="SET NULL"), unique=True),
        sa.Column("department_id", sa.BigInteger(), sa.ForeignKey("departments.id", ondelete="SET NULL")),
        sa.CheckConstraint("role IN ('patient', 'doctor', 'pharmacist', 'operation')", name="ck_accounts_role"),
        sa.CheckConstraint("patient_id IS NULL OR role = 'patient'", name="ck_accounts_patient"),
        sa.CheckConstraint("role = 'doctor' OR department_id IS NULL", name="ck_accounts_department"),
    )


def downgrade() -> None:
    op.drop_table("accounts")
