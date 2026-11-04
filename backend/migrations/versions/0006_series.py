"""Image series: ordered groups of linked pictures (comic pages, multi-page posts).

Idempotent like 0002+ (0001 builds the schema from the current models, so a fresh
database already has these tables).

Revision ID: 0006_series
Revises: 0005_videos
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0006_series"
down_revision = "0005_videos"
branch_labels = None
depends_on = None


def upgrade() -> None:
    tables = set(sa.inspect(op.get_bind()).get_table_names())
    if "series" not in tables:
        op.create_table(
            "series",
            sa.Column("id", sa.Integer(), primary_key=True),
            sa.Column("title", sa.String(256), nullable=False, server_default=""),
            sa.Column("kind", sa.String(32), nullable=False, server_default="auto"),
            sa.Column("detect_key", sa.String(40), unique=True),
            sa.Column("custom_order", sa.Boolean(), nullable=False, server_default=sa.false()),
            sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
            sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
        )
        op.create_index("ix_series_kind", "series", ["kind"])
    if "series_images" not in tables:
        op.create_table(
            "series_images",
            sa.Column("id", sa.BigInteger().with_variant(sa.Integer(), "sqlite"), primary_key=True),
            sa.Column(
                "series_id",
                sa.Integer(),
                sa.ForeignKey("series.id", ondelete="CASCADE"),
                nullable=False,
            ),
            sa.Column(
                "image_id",
                sa.BigInteger().with_variant(sa.Integer(), "sqlite"),
                sa.ForeignKey("images.id", ondelete="CASCADE"),
                nullable=False,
            ),
            sa.Column("position", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("status", sa.String(32), nullable=False, server_default="member"),
            sa.Column("added_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
            sa.UniqueConstraint("series_id", "image_id", name="uq_series_image"),
        )
        op.create_index("ix_series_images_image_id", "series_images", ["image_id"])
        op.create_index(
            "ix_series_images_series_position",
            "series_images",
            ["series_id", "status", "position"],
        )
        op.create_index(
            "uq_series_images_member",
            "series_images",
            ["image_id"],
            unique=True,
            postgresql_where=sa.text("status = 'member'"),
            sqlite_where=sa.text("status = 'member'"),
        )


def downgrade() -> None:
    op.drop_table("series_images")
    op.drop_table("series")
