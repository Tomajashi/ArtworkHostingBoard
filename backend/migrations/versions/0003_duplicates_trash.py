"""Duplicate review: "keep all" marker, trash state for images and paths.

Idempotent like 0002 (0001 builds the schema from the current models).

Revision ID: 0003_duplicates_trash
Revises: 0002_nas_search_indexes
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0003_duplicates_trash"
down_revision = "0002_nas_search_indexes"
branch_labels = None
depends_on = None


def _columns(table: str) -> set[str]:
    return {c["name"] for c in sa.inspect(op.get_bind()).get_columns(table)}


def upgrade() -> None:
    images = _columns("images")
    if "dup_keep" not in images:
        op.add_column(
            "images",
            sa.Column("dup_keep", sa.Boolean(), nullable=False, server_default=sa.false()),
        )
    if "trashed_at" not in images:
        op.add_column("images", sa.Column("trashed_at", sa.DateTime(timezone=True)))
    if "trash_path" not in _columns("image_paths"):
        op.add_column("image_paths", sa.Column("trash_path", sa.String(1024)))


def downgrade() -> None:
    op.drop_column("image_paths", "trash_path")
    op.drop_column("images", "trashed_at")
    op.drop_column("images", "dup_keep")
