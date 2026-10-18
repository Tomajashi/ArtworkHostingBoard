"""Keyset sort column, pattern/HNSW indexes.

Revision 0001 builds the schema from the current models, so on a fresh database every
object below already exists; each step is therefore idempotent and only fills in what an
older database is missing.

Revision ID: 0002_nas_search_indexes
Revises: 0001_initial
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0002_nas_search_indexes"
down_revision = "0001_initial"
branch_labels = None
depends_on = None


def _columns(table: str) -> set[str]:
    return {c["name"] for c in sa.inspect(op.get_bind()).get_columns(table)}


def _indexes(table: str) -> set[str]:
    return {i["name"] for i in sa.inspect(op.get_bind()).get_indexes(table)}


def upgrade() -> None:
    bind = op.get_bind()
    postgres = bind.dialect.name == "postgresql"

    if "file_mtime" not in _columns("images"):
        op.add_column(
            "images", sa.Column("file_mtime", sa.Float(), nullable=False, server_default="0")
        )
        op.execute(
            "UPDATE images SET file_mtime = COALESCE("
            "(SELECT max(p.mtime) FROM image_paths p WHERE p.image_id = images.id), 0)"
        )

    existing = _indexes("images")
    for name, cols in (
        ("ix_images_mtime_id", ["file_mtime", "id"]),
        ("ix_images_size_id", ["size_bytes", "id"]),
    ):
        if name not in existing:
            op.create_index(name, "images", cols)

    if postgres:
        if "ix_image_paths_path_pattern" not in _indexes("image_paths"):
            op.execute(
                "CREATE INDEX ix_image_paths_path_pattern ON image_paths (path text_pattern_ops)"
            )
        if "ix_detections_embedding_hnsw" not in _indexes("detections"):
            op.execute(
                "CREATE INDEX ix_detections_embedding_hnsw ON detections "
                "USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64)"
            )


def downgrade() -> None:
    bind = op.get_bind()
    if bind.dialect.name == "postgresql":
        op.execute("DROP INDEX IF EXISTS ix_detections_embedding_hnsw")
        op.execute("DROP INDEX IF EXISTS ix_image_paths_path_pattern")
    for name in ("ix_images_mtime_id", "ix_images_size_id"):
        op.drop_index(name, table_name="images")
    op.drop_column("images", "file_mtime")
