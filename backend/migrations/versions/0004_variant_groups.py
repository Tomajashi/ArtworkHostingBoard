"""Variant groups (same base art, local differences) next to same-image groups.

Revision ID: 0004_variant_groups
Revises: 0003_duplicates_trash
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0004_variant_groups"
down_revision = "0003_duplicates_trash"
branch_labels = None
depends_on = None


def upgrade() -> None:
    bind = op.get_bind()
    columns = {c["name"] for c in sa.inspect(bind).get_columns("images")}
    if "variant_group" not in columns:
        op.add_column("images", sa.Column("variant_group", sa.String(32)))
    indexes = {i["name"] for i in sa.inspect(bind).get_indexes("images")}
    if "ix_images_variant_group" not in indexes:
        op.create_index("ix_images_variant_group", "images", ["variant_group"])
    # pHash-only groups from 0003 included variant sets; recompute with verification
    op.execute("UPDATE images SET dup_group = NULL")


def downgrade() -> None:
    op.drop_index("ix_images_variant_group", table_name="images")
    op.drop_column("images", "variant_group")
