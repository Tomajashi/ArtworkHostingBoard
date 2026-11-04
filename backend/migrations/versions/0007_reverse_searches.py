"""Reverse image search results (SauceNAO), one row per image and provider.

Revision ID: 0007_reverse_searches
Revises: 0006_series
"""

from __future__ import annotations

from alembic import op

from app import models

revision = "0007_reverse_searches"
down_revision = "0006_series"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # A fresh install already has the table: 0001 creates every table in app.models.
    models.ReverseSearch.__table__.create(bind=op.get_bind(), checkfirst=True)


def downgrade() -> None:
    models.ReverseSearch.__table__.drop(bind=op.get_bind(), checkfirst=True)
