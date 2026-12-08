"""Shared enums. Stored as VARCHAR so they are easy to migrate and read by eye."""

from __future__ import annotations

import enum
from typing import Any

from sqlalchemy import Enum as SAEnum


class TagCategory(str, enum.Enum):
    general = "general"
    character = "character"
    series = "series"
    artist = "artist"
    meta = "meta"
    custom = "custom"


class TagSource(str, enum.Enum):
    wd14 = "wd14"
    cluster = "cluster"
    knn = "knn"
    manual = "manual"
    import_ = "import"
    weaklabel = "weaklabel"


class TagStatus(str, enum.Enum):
    confirmed = "confirmed"
    suggested = "suggested"
    rejected = "rejected"


class DetectionStatus(str, enum.Enum):
    unassigned = "unassigned"
    suggested = "suggested"
    confirmed = "confirmed"
    rejected = "rejected"
    ignored = "ignored"


class ClusterState(str, enum.Enum):
    new = "new"
    named = "named"
    ignored = "ignored"


class JobType(str, enum.Enum):
    scan = "scan"
    rescan = "rescan"
    backfill = "backfill"
    stats = "stats"
    tag = "tag"
    detect = "detect"
    embed = "embed"
    cluster = "cluster"
    assign = "assign"
    artist_import = "artist_import"
    export = "export"
    dedup = "dedup"
    calibrate = "calibrate"
    resolve_duplicates = "resolve_duplicates"  # keep the best version in every group
    series = "series"  # find picture series (comic pages, multi-page posts)
    saucenao = "saucenao"  # reverse image search of one picture, queued from a selection
    delete = "delete"  # a delete asked for in the UI: the file moves (pipeline/trash_jobs.py)
    gc = "gc"  # cache & temp garbage collection (pipeline/gc.py)


class SeriesKind(str, enum.Enum):
    auto = "auto"  # proposed by the series detector
    manual = "manual"  # made by hand from a selection


class SeriesMemberStatus(str, enum.Enum):
    member = "member"
    removed = "removed"  # taken out by a human: detection never adds it back


class JobStatus(str, enum.Enum):
    pending = "pending"
    running = "running"
    done = "done"
    failed = "failed"
    cancelled = "cancelled"
    paused = "paused"


class PathFlag(str, enum.Enum):
    ok = "ok"
    missing = "missing"
    corrupt = "corrupt"
    too_large = "too_large"
    trashed = "trashed"  # moved into the trash folder by a duplicate cleanup


def pg_enum(enum_cls: type[enum.Enum], name: str) -> SAEnum[Any]:
    """Portable enum column: stored as VARCHAR, validated by SQLAlchemy."""
    return SAEnum(
        enum_cls,
        name=name,
        native_enum=False,
        length=32,
        values_callable=lambda e: [m.value for m in e],
        validate_strings=True,
    )
