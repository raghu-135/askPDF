"""Add durable post-accept task follow-up turns."""

from alembic import op
import sqlalchemy as sa


revision = "a1d3e8f6b2c4"
down_revision = "c7f2a9d4e1b8"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "agent_task_turns",
        sa.Column("id", sa.String(), nullable=False),
        sa.Column("task_id", sa.String(), nullable=False),
        sa.Column("thread_id", sa.String(), nullable=False),
        sa.Column("sequence", sa.Integer(), nullable=False),
        sa.Column("instruction", sa.Text(), nullable=False),
        sa.Column("canvas_id", sa.String(), nullable=True),
        sa.Column("section_title", sa.String(length=200), nullable=True),
        sa.Column("excerpt", sa.String(length=400), nullable=True),
        sa.Column("source_run_id", sa.String(), nullable=True),
        sa.Column("linked_run_id", sa.String(), nullable=True),
        sa.Column("idempotency_key", sa.String(), nullable=False),
        sa.Column("status", sa.String(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint("sequence >= 1", name="ck_agent_task_turns_sequence"),
        sa.CheckConstraint(
            "length(btrim(instruction)) > 0 and length(instruction) <= 20000",
            name="ck_agent_task_turns_instruction",
        ),
        sa.CheckConstraint(
            "status in ('queued','running','completed','failed','cancelled')",
            name="ck_agent_task_turns_status",
        ),
        sa.CheckConstraint(
            "length(btrim(idempotency_key)) > 0 and length(idempotency_key) <= 200",
            name="ck_agent_task_turns_idempotency",
        ),
        sa.ForeignKeyConstraint(["task_id"], ["agent_tasks.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("task_id", "idempotency_key", name="uq_agent_task_turn_task_idempotency"),
        sa.UniqueConstraint("task_id", "sequence", name="uq_agent_task_turn_sequence"),
    )
    op.create_index("ix_agent_task_turns_task_id", "agent_task_turns", ["task_id"])
    op.create_index("ix_agent_task_turns_thread_id", "agent_task_turns", ["thread_id"])


def downgrade() -> None:
    op.drop_index("ix_agent_task_turns_thread_id", table_name="agent_task_turns")
    op.drop_index("ix_agent_task_turns_task_id", table_name="agent_task_turns")
    op.drop_table("agent_task_turns")