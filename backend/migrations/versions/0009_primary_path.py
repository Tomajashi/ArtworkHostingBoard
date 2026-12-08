"""Add denormalised primary_path on images for indexed sort:name / sort:path.

Revision ID: 0009_primary_path
Revises: 0008_scale_and_clustering
Create Date: 2026-12-02 00:00:00
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0009_primary_path"
down_revision = "0008_scale_and_clustering"
branch_labels = None
depends_on = None


def upgrade() -> None:
    bind = op.get_bind()
    insp = sa.inspect(bind)
    cols = {c["name"] for c in insp.get_columns("images")}
    if "primary_path" not in cols:
        op.add_column("images", sa.Column("primary_path", sa.String(1024), nullable=True))
        op.execute(
            "UPDATE images SET primary_path = ("
            "SELECT MIN(path) FROM image_paths WHERE image_paths.image_id = images.id"
            ")"
        )
    indexes = {ix["name"] for ix in insp.get_indexes("images")}
    if "ix_images_primary_path_id" not in indexes:
        op.create_index("ix_images_primary_path_id", "images", ["primary_path", "id"])


def downgrade() -> None:
    op.drop_index("ix_images_primary_path_id", table_name="images", if_exists=True)
    op.drop_column("images", "primary_path")
