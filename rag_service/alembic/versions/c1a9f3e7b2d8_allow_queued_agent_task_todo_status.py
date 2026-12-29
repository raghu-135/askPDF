"""Allow queued status on agent_task_todos."""

from alembic import op


revision = "c1a9f3e7b2d8"
down_revision = "a1d3e8f6b2c4"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.drop_constraint("ck_agent_task_todos_status", "agent_task_todos", type_="check")
    op.create_check_constraint(
        "ck_agent_task_todos_status",
        "agent_task_todos",
        "status in ('pending','ready','queued','running','blocked','completed','failed','skipped','cancelled')",
    )


def downgrade() -> None:
    op.drop_constraint("ck_agent_task_todos_status", "agent_task_todos", type_="check")
    op.create_check_constraint(
        "ck_agent_task_todos_status",
        "agent_task_todos",
        "status in ('pending','ready','running','blocked','completed','failed','skipped','cancelled')",
    )