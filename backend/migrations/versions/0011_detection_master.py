"""Add is_master flag to detections for weighted character reference pictures.

Revision ID: 0011_detection_master
Revises: 0010_primary_path_not_null
Create Date: 2026-12-31 00:00:00
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0011_detection_master"
down_revision = "0010_primary_path_not_null"
branch_labels = None
depends_on = None


def upgrade() -> None:
    bind = op.get_bind()
    insp = sa.inspect(bind)
    cols = {c["name"] for c in insp.get_columns("detections")}
    if "is_master" not in cols:
        op.add_column(
            "detections",
            sa.Column(
                "is_master",
                sa.Boolean(),
                nullable=False,
                server_default=sa.text("false"),
            ),
        )


def downgrade() -> None:
    op.drop_column("detections", "is_master")
