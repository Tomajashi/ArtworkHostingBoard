"""Duplicate review in bulk: every group of a tab at once, keeping the recommended version.

The Duplicates page resolves one group per click. With thousands of groups that is not a
review anyone finishes, so "Delete in all groups" runs this as a background job: per group
it keeps :func:`trash.recommend_keep`'s choice, moves the other versions to the NAS trash
(restorable) and copies the user's own tags, favourite and collections to the kept one.
"""

from __future__ import annotations

import logging
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ..models import Image
from .scope import in_scope_clause
from .trash import TrashError, recommend_keep, resolve_duplicates

log = logging.getLogger(__name__)
KINDS = ("similar", "variants")


def group_column(kind: str):
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {', '.join(KINDS)}")
    return Image.dup_group if kind == "similar" else Image.variant_group


def visible_filters() -> list:
    """Images the Duplicates page shows: not trashed, inside the folders to index."""
    out = [Image.trashed_at.is_(None), Image.media_kind == "image"]
    if (scope := in_scope_clause()) is not None:
        out.append(scope)
    return out


def groups_query(kind: str):
    """Group labels with 2+ visible members, biggest first (the order the page lists them)."""
    column = group_column(kind)
    return (
        select(column)
        .where(column.isnot(None), *visible_filters())
        .group_by(column)
        .having(func.count() > 1)
        .order_by(func.count().desc(), column)
    )


def summary(session: Session, kind: str) -> dict[str, int]:
    """How many groups a "delete in all groups" would touch, and how many versions go."""
    sizes = (
        select(func.count().label("n"))
        .where(group_column(kind).isnot(None), *visible_filters())
        .group_by(group_column(kind))
        .having(func.count() > 1)
        .subquery()
    )
    groups, members = session.execute(
        select(func.count(), func.coalesce(func.sum(sizes.c.n), 0))
    ).one()
    return {"groups": int(groups), "versions": int(members) - int(groups)}


def resolve_all(
    session: Session, kind: str, *, merge: bool = True, job=None, commit_every: int = 1
) -> dict[str, Any]:
    """Keep the recommended version of every group; trash the rest. Commits per group."""
    from . import queue

    column = group_column(kind)
    labels = list(session.execute(groups_query(kind)).scalars())
    out: dict[str, Any] = {"groups": 0, "trashed_images": 0, "merged_tags": 0, "errors": []}
    for index, label in enumerate(labels, start=1):
        members = list(
            session.execute(select(Image).where(column == label, *visible_filters())).scalars()
        )
        if len(members) < 2:
            continue
        keep = recommend_keep(members)
        others = [m.id for m in members if m.id != keep]
        try:
            result = resolve_duplicates(
                session, keep=keep, trash_images=others, trash_paths=[], merge=merge
            )
        except TrashError as exc:  # deleting was switched off meanwhile: stop, keep what's done
            session.rollback()
            out["errors"].append(str(exc))
            break
        out["groups"] += 1
        out["trashed_images"] += result.trashed_images
        out["merged_tags"] += result.merged_tags
        out["errors"] += result.errors[:3]
        if result.trashed_images == len(others):
            keeper = session.get(Image, keep)
            if keeper is not None:  # nothing left to compare it with
                setattr(keeper, column.key, None)
        if index % commit_every == 0:
            session.commit()
        if job is not None and (index % 20 == 0 or index == len(labels)):
            queue.set_progress(session, job, index, len(labels))
            session.commit()
    session.commit()
    out["errors"] = out["errors"][:50]
    log.info(
        "resolved %d %s groups: %d versions trashed, %d tags merged, %d problems",
        out["groups"],
        kind,
        out["trashed_images"],
        out["merged_tags"],
        len(out["errors"]),
    )
    return out
