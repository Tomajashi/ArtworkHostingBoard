"""Videos: media kind on images, frame timestamps on detections.

Revision ID: 0005_videos
Revises: 0004_variant_groups
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0005_videos"
down_revision = "0004_variant_groups"
branch_labels = None
depends_on = None


def upgrade() -> None:
    bind = op.get_bind()
    columns = {c["name"] for c in sa.inspect(bind).get_columns("images")}
    if "media_kind" not in columns:
        op.add_column(
            "images",
            sa.Column("media_kind", sa.String(16), nullable=False, server_default="image"),
        )
    indexes = {i["name"] for i in sa.inspect(bind).get_indexes("images")}
    if "ix_images_media_kind" not in indexes:
        op.create_index("ix_images_media_kind", "images", ["media_kind"])
    detection_columns = {c["name"] for c in sa.inspect(bind).get_columns("detections")}
    if "frame_ms" not in detection_columns:
        op.add_column("detections", sa.Column("frame_ms", sa.Integer()))


def downgrade() -> None:
    op.drop_column("detections", "frame_ms")
    op.drop_index("ix_images_media_kind", table_name="images")
    op.drop_column("images", "media_kind")
