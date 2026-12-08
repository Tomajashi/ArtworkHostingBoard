"""Scale indexes and detection clustering watermark.

Revision ID: 0008_scale_and_clustering
Revises: 0007_reverse_searches
Create Date: 2026-12-02 00:00:00
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0008_scale_and_clustering"
down_revision = "0007_reverse_searches"
branch_labels = None
depends_on = None


def upgrade() -> None:
    bind = op.get_bind()
    insp = sa.inspect(bind)

    det_cols = {c["name"] for c in insp.get_columns("detections")}
    if "clustered_at" not in det_cols:
        op.add_column(
            "detections",
            sa.Column("clustered_at", sa.DateTime(timezone=True), nullable=True),
        )

    def has_index(table: str, name: str) -> bool:
        return any(ix["name"] == name for ix in insp.get_indexes(table))

    if not has_index("detections", "ix_detections_unclustered"):
        op.create_index("ix_detections_unclustered", "detections", ["clustered_at", "id"])
    if not has_index("images", "ix_images_width_id"):
        op.create_index("ix_images_width_id", "images", ["width", "id"])
    if not has_index("jobs", "ix_jobs_eta"):
        op.create_index("ix_jobs_eta", "jobs", ["type", "status", "finished_at"])

    if bind.dialect.name == "postgresql":
        op.execute(
            "CREATE INDEX IF NOT EXISTS ix_tags_lower_name_pattern "
            "ON tags (lower(name) text_pattern_ops)"
        )
        op.execute(
            "CREATE INDEX IF NOT EXISTS ix_tag_aliases_lower_alias_pattern "
            "ON tag_aliases (lower(alias) text_pattern_ops)"
        )


def downgrade() -> None:
    bind = op.get_bind()
    if bind.dialect.name == "postgresql":
        op.execute("DROP INDEX IF EXISTS ix_tag_aliases_lower_alias_pattern")
        op.execute("DROP INDEX IF EXISTS ix_tags_lower_name_pattern")
    op.drop_index("ix_jobs_eta", table_name="jobs", if_exists=True)
    op.drop_index("ix_images_width_id", table_name="images", if_exists=True)
    op.drop_index("ix_detections_unclustered", table_name="detections", if_exists=True)
    op.drop_column("detections", "clustered_at")
