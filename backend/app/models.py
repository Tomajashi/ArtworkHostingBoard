"""SQLAlchemy models for the whole schema (see docs/ARCHITECTURE.md)."""

from __future__ import annotations

import datetime as dt
from typing import Any

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    JSON,
    BigInteger,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from .db import Base
from .enums import (
    ClusterState,
    DetectionStatus,
    JobStatus,
    JobType,
    PathFlag,
    SeriesKind,
    SeriesMemberStatus,
    TagCategory,
    TagSource,
    TagStatus,
    pg_enum,
)

EMBED_DIM = 768  # CCIP ViT-B/16 output size

# JSONB on Postgres; the generic JSON type on SQLite so dict/list values are
# serialised instead of rejected by the driver.
JsonType = JSONB().with_variant(JSON(), "sqlite")

# BIGSERIAL on Postgres; plain rowid INTEGER on SQLite (BIGINT PKs do not autoincrement)
BigIntPK = BigInteger().with_variant(Integer, "sqlite")


def utcnow() -> dt.datetime:
    return dt.datetime.now(dt.UTC)


class Image(Base):
    """A unique piece of artwork, identified by content hash (never by path)."""

    __tablename__ = "images"
    __table_args__ = (
        # keyset pagination: every sort is (column, id)
        Index("ix_images_mtime_id", "file_mtime", "id"),
        Index("ix_images_size_id", "size_bytes", "id"),
        Index("ix_images_width_id", "width", "id"),
        Index("ix_images_primary_path_id", "primary_path", "id"),
    )

    id: Mapped[int] = mapped_column(BigIntPK, primary_key=True)
    sha256: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    phash: Mapped[str | None] = mapped_column(String(16), index=True)
    phash_int: Mapped[int | None] = mapped_column(BigInteger, index=True)
    width: Mapped[int] = mapped_column(Integer)
    height: Mapped[int] = mapped_column(Integer)
    format: Mapped[str] = mapped_column(String(16))
    has_alpha: Mapped[bool] = mapped_column(Boolean, default=False)
    size_bytes: Mapped[int] = mapped_column(BigInteger, default=0)
    duration_ms: Mapped[int | None] = mapped_column(Integer)  # videos and animated sources
    # "image" or "video" (videos live under VIDEO_PATH and are tagged from sampled frames)
    media_kind: Mapped[str] = mapped_column(
        String(16), default="image", server_default="image", index=True
    )
    # newest mtime across the image's paths, denormalised so sort:newest is an index scan
    file_mtime: Mapped[float] = mapped_column(Float, default=0.0)
    # lexicographically first live path, denormalised so sort:name / sort:path is an index scan
    primary_path: Mapped[str] = mapped_column(
        String(1024), nullable=False, default="", server_default=""
    )

    # WD14 rating scores, kept denormalised for fast rating filtering
    rating_general: Mapped[float] = mapped_column(Float, default=0.0)
    rating_sensitive: Mapped[float] = mapped_column(Float, default=0.0)
    rating_questionable: Mapped[float] = mapped_column(Float, default=0.0)
    rating_explicit: Mapped[float] = mapped_column(Float, default=0.0)
    # argmax of the four scores, materialised so `rating:` filters and safe mode are cheap
    rating: Mapped[str] = mapped_column(String(16), default="general", index=True)

    # pipeline bookkeeping: which model produced each stage, so upgrades can re-run just a stage
    tag_model: Mapped[str | None] = mapped_column(String(64))
    detect_model: Mapped[str | None] = mapped_column(String(64))
    embed_model: Mapped[str | None] = mapped_column(String(64))
    tagged_at: Mapped[dt.datetime | None] = mapped_column(DateTime(timezone=True))
    detected_at: Mapped[dt.datetime | None] = mapped_column(DateTime(timezone=True))

    person_count: Mapped[int] = mapped_column(Integer, default=0)
    has_embedding: Mapped[bool] = mapped_column(Boolean, default=False)

    dup_group: Mapped[str | None] = mapped_column(String(32), index=True)  # near-duplicate grouping
    # same base art with local differences (edits, censored/uncensored, text versions)
    variant_group: Mapped[str | None] = mapped_column(String(32), index=True)
    # a human looked at this image's duplicate group and chose to keep every version
    dup_keep: Mapped[bool] = mapped_column(Boolean, default=False)
    # set when every copy of the file was moved to the trash; hidden from search
    trashed_at: Mapped[dt.datetime | None] = mapped_column(DateTime(timezone=True))
    favorite: Mapped[bool] = mapped_column(Boolean, default=False, index=True)

    added_at: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    updated_at: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )

    paths: Mapped[list[ImagePath]] = relationship(
        back_populates="image", cascade="all, delete-orphan"
    )
    tags: Mapped[list[ImageTag]] = relationship(
        back_populates="image", cascade="all, delete-orphan"
    )
    detections: Mapped[list[Detection]] = relationship(
        back_populates="image", cascade="all, delete-orphan"
    )

    @property
    def best_path(self) -> str:
        for p in self.paths:
            if p.flag == PathFlag.ok:
                return p.path
        return self.paths[0].path if self.paths else ""


class ImagePath(Base):
    """Where an image currently lives. One image can appear at several paths."""

    __tablename__ = "image_paths"
    __table_args__ = (
        UniqueConstraint("path", name="uq_image_paths_path"),
        # LIKE 'prefix%' (folder: searches, scan scoping) needs pattern ops on Postgres
        Index(
            "ix_image_paths_path_pattern",
            "path",
            postgresql_ops={"path": "text_pattern_ops"},
        ).ddl_if(dialect="postgresql"),
    )

    id: Mapped[int] = mapped_column(BigIntPK, primary_key=True)
    image_id: Mapped[int] = mapped_column(ForeignKey("images.id", ondelete="CASCADE"), index=True)
    path: Mapped[str] = mapped_column(String(1024))
    mtime: Mapped[float] = mapped_column(Float, default=0.0)
    size_bytes: Mapped[int] = mapped_column(BigInteger, default=0)
    flag: Mapped[PathFlag] = mapped_column(
        pg_enum(PathFlag, "path_flag"), default=PathFlag.ok, index=True
    )
    error: Mapped[str | None] = mapped_column(Text)
    trash_path: Mapped[str | None] = mapped_column(String(1024))  # where a trashed file went
    first_seen_at: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    last_seen_at: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    image: Mapped[Image] = relationship(back_populates="paths")


class ImageScore(Base):
    """Raw WD14 output. Thresholds are applied at read time, so they can be retuned."""

    __tablename__ = "image_scores"

    image_id: Mapped[int] = mapped_column(
        ForeignKey("images.id", ondelete="CASCADE"), primary_key=True
    )
    model: Mapped[str] = mapped_column(String(64))
    general: Mapped[dict[str, float]] = mapped_column(JsonType, default=dict)
    character: Mapped[dict[str, float]] = mapped_column(JsonType, default=dict)
    rating: Mapped[dict[str, float]] = mapped_column(JsonType, default=dict)


class Tag(Base):
    __tablename__ = "tags"
    __table_args__ = (UniqueConstraint("name", "category", name="uq_tags_name_category"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(256), index=True)
    category: Mapped[TagCategory] = mapped_column(
        pg_enum(TagCategory, "tag_category"), default=TagCategory.general, index=True
    )
    display_name: Mapped[str | None] = mapped_column(String(256))
    series_tag_id: Mapped[int | None] = mapped_column(ForeignKey("tags.id", ondelete="SET NULL"))
    merged_into_id: Mapped[int | None] = mapped_column(ForeignKey("tags.id", ondelete="SET NULL"))
    description: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    aliases: Mapped[list[TagAlias]] = relationship(
        back_populates="tag", cascade="all, delete-orphan"
    )
    count: Mapped[TagCount | None] = relationship(back_populates="tag", uselist=False)

    @property
    def pretty(self) -> str:
        return self.display_name or self.name.replace("_", " ")


class TagAlias(Base):
    __tablename__ = "tag_aliases"
    __table_args__ = (UniqueConstraint("alias", name="uq_tag_aliases_alias"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    tag_id: Mapped[int] = mapped_column(ForeignKey("tags.id", ondelete="CASCADE"), index=True)
    alias: Mapped[str] = mapped_column(String(256))
    tag: Mapped[Tag] = relationship(back_populates="aliases")


class TagImplication(Base):
    """character -> series, general -> general (kept for future use)."""

    __tablename__ = "tag_implications"
    __table_args__ = (UniqueConstraint("tag_id", "implied_tag_id", name="uq_tag_implications"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    tag_id: Mapped[int] = mapped_column(ForeignKey("tags.id", ondelete="CASCADE"), index=True)
    implied_tag_id: Mapped[int] = mapped_column(
        ForeignKey("tags.id", ondelete="CASCADE"), index=True
    )


class TagCount(Base):
    """Denormalised counts so autocomplete and query chips stay fast at 500k images."""

    __tablename__ = "tag_counts"

    tag_id: Mapped[int] = mapped_column(ForeignKey("tags.id", ondelete="CASCADE"), primary_key=True)
    total: Mapped[int] = mapped_column(Integer, default=0)
    confirmed: Mapped[int] = mapped_column(Integer, default=0)
    suggested: Mapped[int] = mapped_column(Integer, default=0)
    tag: Mapped[Tag] = relationship(back_populates="count")


class ImageTag(Base):
    __tablename__ = "image_tags"
    __table_args__ = (
        UniqueConstraint("image_id", "tag_id", name="uq_image_tags_image_tag"),
        Index("ix_image_tags_tag_status_image", "tag_id", "status", "image_id"),
        Index("ix_image_tags_image_status", "image_id", "status"),
    )

    id: Mapped[int] = mapped_column(BigIntPK, primary_key=True)
    image_id: Mapped[int] = mapped_column(ForeignKey("images.id", ondelete="CASCADE"))
    tag_id: Mapped[int] = mapped_column(ForeignKey("tags.id", ondelete="CASCADE"))
    source: Mapped[TagSource] = mapped_column(
        pg_enum(TagSource, "tag_source"), default=TagSource.wd14
    )
    status: Mapped[TagStatus] = mapped_column(
        pg_enum(TagStatus, "tag_status"), default=TagStatus.confirmed
    )
    confidence: Mapped[float] = mapped_column(Float, default=1.0)
    created_at: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    image: Mapped[Image] = relationship(back_populates="tags")
    tag: Mapped[Tag] = relationship(lazy="joined")


class Cluster(Base):
    __tablename__ = "clusters"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    size: Mapped[int] = mapped_column(Integer, default=0, index=True)
    cohesion: Mapped[float] = mapped_column(Float, default=0.0)
    suggested_name: Mapped[str | None] = mapped_column(String(256))
    suggested_score: Mapped[float] = mapped_column(Float, default=0.0)
    state: Mapped[ClusterState] = mapped_column(
        pg_enum(ClusterState, "cluster_state"), default=ClusterState.new, index=True
    )
    named_tag_id: Mapped[int | None] = mapped_column(
        ForeignKey("tags.id", ondelete="SET NULL"), index=True
    )
    centroid: Mapped[list[float] | None] = mapped_column(Vector(EMBED_DIM))
    review_needed: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    updated_at: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )

    named_tag: Mapped[Tag | None] = relationship(foreign_keys=[named_tag_id], lazy="select")


class Detection(Base):
    """One detected person/head in an image, with its identity embedding."""

    __tablename__ = "detections"
    __table_args__ = (
        Index("ix_detections_status_cluster", "status", "cluster_id"),
        Index("ix_detections_char", "character_tag_id"),
        Index("ix_detections_unclustered", "clustered_at", "id"),
        # pgvector HNSW for "visually similar" and candidate retrieval (spec section 4)
        Index(
            "ix_detections_embedding_hnsw",
            "embedding",
            postgresql_using="hnsw",
            postgresql_with={"m": 16, "ef_construction": 64},
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ).ddl_if(dialect="postgresql"),
    )

    id: Mapped[int] = mapped_column(BigIntPK, primary_key=True)
    image_id: Mapped[int] = mapped_column(ForeignKey("images.id", ondelete="CASCADE"), index=True)
    # normalised bbox (0..1) so it survives thumbnail scaling
    x: Mapped[float] = mapped_column(Float)
    y: Mapped[float] = mapped_column(Float)
    w: Mapped[float] = mapped_column(Float)
    h: Mapped[float] = mapped_column(Float)
    detector: Mapped[str] = mapped_column(String(32), default="person")
    detector_score: Mapped[float] = mapped_column(Float, default=0.0)
    # videos: presentation time of the frame this box was found in
    frame_ms: Mapped[int | None] = mapped_column(Integer)
    embedding: Mapped[list[float] | None] = mapped_column(Vector(EMBED_DIM))
    cluster_id: Mapped[int | None] = mapped_column(
        ForeignKey("clusters.id", ondelete="SET NULL"), index=True
    )
    character_tag_id: Mapped[int | None] = mapped_column(
        ForeignKey("tags.id", ondelete="SET NULL"), index=True
    )
    status: Mapped[DetectionStatus] = mapped_column(
        pg_enum(DetectionStatus, "detection_status"), default=DetectionStatus.unassigned, index=True
    )
    source: Mapped[TagSource] = mapped_column(
        pg_enum(TagSource, "detection_source"), default=TagSource.cluster
    )
    confidence: Mapped[float] = mapped_column(Float, default=0.0)
    is_master: Mapped[bool] = mapped_column(
        Boolean, default=False, server_default=text("false"), nullable=False
    )
    weak_label: Mapped[str | None] = mapped_column(String(256))
    embed_model: Mapped[str] = mapped_column(String(64), default="")
    clustered_at: Mapped[dt.datetime | None] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    image: Mapped[Image] = relationship(back_populates="detections")
    cluster: Mapped[Cluster | None] = relationship(lazy="select")
    character_tag: Mapped[Tag | None] = relationship(foreign_keys=[character_tag_id], lazy="select")


class Job(Base):
    """Postgres-backed queue. Claimed with SELECT ... FOR UPDATE SKIP LOCKED."""

    __tablename__ = "jobs"
    __table_args__ = (
        Index("ix_jobs_claim", "status", "run_after", "priority"),
        Index("ix_jobs_eta", "type", "status", "finished_at"),
        Index(
            "uq_jobs_dedupe",
            "dedupe_key",
            unique=True,
            postgresql_where=text("status IN ('pending','running')"),
            sqlite_where=text("status IN ('pending','running')"),
        ),
    )

    id: Mapped[int] = mapped_column(BigIntPK, primary_key=True)
    type: Mapped[JobType] = mapped_column(pg_enum(JobType, "job_type"), index=True)
    payload: Mapped[dict[str, Any]] = mapped_column(JsonType, default=dict)
    dedupe_key: Mapped[str | None] = mapped_column(String(128))
    status: Mapped[JobStatus] = mapped_column(
        pg_enum(JobStatus, "job_status"), default=JobStatus.pending, index=True
    )
    priority: Mapped[int] = mapped_column(Integer, default=50)
    attempts: Mapped[int] = mapped_column(Integer, default=0)
    max_attempts: Mapped[int] = mapped_column(Integer, default=4)
    error: Mapped[str | None] = mapped_column(Text)
    run_after: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), index=True
    )
    progress_done: Mapped[int] = mapped_column(Integer, default=0)
    progress_total: Mapped[int] = mapped_column(Integer, default=0)
    eta_seconds: Mapped[float | None] = mapped_column(Float)
    created_at: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    started_at: Mapped[dt.datetime | None] = mapped_column(DateTime(timezone=True))
    finished_at: Mapped[dt.datetime | None] = mapped_column(DateTime(timezone=True))


class ArtistRule(Base):
    """How to derive artist tags from paths / sidecars / embedded metadata."""

    __tablename__ = "artist_rules"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(128))
    kind: Mapped[str] = mapped_column(
        String(32), default="folder_regex"
    )  # folder|filename|sidecar|embedded
    pattern: Mapped[str] = mapped_column(String(512))
    group: Mapped[int] = mapped_column(Integer, default=1)
    enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    priority: Mapped[int] = mapped_column(Integer, default=50)


class Collection(Base):
    __tablename__ = "collections"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(128), unique=True)
    description: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    images: Mapped[list[CollectionImage]] = relationship(
        back_populates="collection", cascade="all, delete-orphan"
    )


class CollectionImage(Base):
    __tablename__ = "collection_images"
    __table_args__ = (UniqueConstraint("collection_id", "image_id", name="uq_collection_image"),)

    id: Mapped[int] = mapped_column(BigIntPK, primary_key=True)
    collection_id: Mapped[int] = mapped_column(
        ForeignKey("collections.id", ondelete="CASCADE"), index=True
    )
    image_id: Mapped[int] = mapped_column(ForeignKey("images.id", ondelete="CASCADE"), index=True)
    added_at: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    collection: Mapped[Collection] = relationship(back_populates="images")


class Series(Base):
    """An ordered group of linked pictures: comic pages, a multi-page post, a numbered set."""

    __tablename__ = "series"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    title: Mapped[str] = mapped_column(String(256), default="")
    kind: Mapped[SeriesKind] = mapped_column(
        pg_enum(SeriesKind, "series_kind"), default=SeriesKind.auto, index=True
    )
    # sha1 of what the detector grouped on (folder + filename stem / sidecar post id), so a
    # later run updates this series instead of proposing it again; NULL for manual series
    detect_key: Mapped[str | None] = mapped_column(String(40), unique=True)
    # a human reordered it: detection then only appends new pages at the end
    custom_order: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    updated_at: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )

    images: Mapped[list[SeriesImage]] = relationship(
        back_populates="series", cascade="all, delete-orphan"
    )


class SeriesImage(Base):
    """A picture's place in a series. Removed pictures stay as ``removed`` rows."""

    __tablename__ = "series_images"
    __table_args__ = (
        UniqueConstraint("series_id", "image_id", name="uq_series_image"),
        Index("ix_series_images_series_position", "series_id", "status", "position"),
        # a picture is a member of at most one series (removed rows do not count)
        Index(
            "uq_series_images_member",
            "image_id",
            unique=True,
            postgresql_where=text("status = 'member'"),
            sqlite_where=text("status = 'member'"),
        ),
    )

    id: Mapped[int] = mapped_column(BigIntPK, primary_key=True)
    series_id: Mapped[int] = mapped_column(ForeignKey("series.id", ondelete="CASCADE"))
    image_id: Mapped[int] = mapped_column(ForeignKey("images.id", ondelete="CASCADE"), index=True)
    position: Mapped[int] = mapped_column(Integer, default=0)
    status: Mapped[SeriesMemberStatus] = mapped_column(
        pg_enum(SeriesMemberStatus, "series_member_status"), default=SeriesMemberStatus.member
    )
    added_at: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    series: Mapped[Series] = relationship(back_populates="images")


class SavedSearch(Base):
    __tablename__ = "saved_searches"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(128), unique=True)
    query: Mapped[str] = mapped_column(Text)
    created_at: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )


class ReverseSearch(Base):
    """Latest reverse image search of one image on an outside service (SauceNAO).

    Only successful searches are stored; ``results`` holds the trimmed matches
    (see pipeline/saucenao.py), best first.
    """

    __tablename__ = "reverse_searches"
    __table_args__ = (UniqueConstraint("image_id", "provider", name="uq_reverse_search"),)

    id: Mapped[int] = mapped_column(BigIntPK, primary_key=True)
    image_id: Mapped[int] = mapped_column(ForeignKey("images.id", ondelete="CASCADE"), index=True)
    provider: Mapped[str] = mapped_column(String(32), default="saucenao")
    top_similarity: Mapped[float | None] = mapped_column(Float)
    results: Mapped[list[dict[str, Any]]] = mapped_column(JsonType, default=list)
    searched_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class SettingKV(Base):
    """User-tunable settings that override env defaults at runtime (thresholds etc.)."""

    __tablename__ = "settings_kv"

    key: Mapped[str] = mapped_column(String(64), primary_key=True)
    value: Mapped[str] = mapped_column(Text)
    updated_at: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )


class Stats(Base):
    """Single-row cache of library-wide counters for the dashboard."""

    __tablename__ = "stats"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, default=1)
    data: Mapped[dict[str, Any]] = mapped_column(JsonType, default=dict)
    updated_at: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )


__all__ = [
    "ArtistRule",
    "Cluster",
    "Collection",
    "CollectionImage",
    "Detection",
    "EMBED_DIM",
    "Image",
    "ImagePath",
    "ImageScore",
    "ImageTag",
    "Job",
    "ReverseSearch",
    "SavedSearch",
    "Series",
    "SeriesImage",
    "SettingKV",
    "Stats",
    "Tag",
    "TagAlias",
    "TagCount",
    "TagImplication",
]
