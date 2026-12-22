"""Backfill and enforce NOT NULL DEFAULT '' on images.primary_path for indexed sort.

Revision ID: 0010_primary_path_not_null
Revises: 0009_primary_path
Create Date: 2026-12-13 00:00:00
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0010_primary_path_not_null"
down_revision = "0009_primary_path"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        "UPDATE images SET primary_path = COALESCE("
        "(SELECT MIN(path) FROM image_paths WHERE image_paths.image_id = images.id), "
        "''"
        ") WHERE primary_path IS NULL"
    )
    with op.batch_alter_table("images") as batch:
        batch.alter_column(
            "primary_path",
            existing_type=sa.String(1024),
            nullable=False,
            server_default="",
        )


def downgrade() -> None:
    with op.batch_alter_table("images") as batch:
        batch.alter_column(
            "primary_path",
            existing_type=sa.String(1024),
            nullable=True,
            server_default=None,
        )
