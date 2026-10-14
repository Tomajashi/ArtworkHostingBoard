"""Request/response models for the REST API."""

from __future__ import annotations

import datetime as dt
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class ORMModel(BaseModel):
    model_config = ConfigDict(from_attributes=True)


# --------------------------------------------------------------------------- tags


class TagOut(ORMModel):
    id: int
    name: str
    category: str
    display_name: str | None = None
    series_tag_id: int | None = None
    total: int = 0
    confirmed: int = 0


class TagRef(BaseModel):
    id: int
    name: str
    category: str


class TagInput(BaseModel):
    name: str = Field(min_length=1, max_length=128)
    category: Literal["general", "character", "series", "artist", "meta", "custom"] = "general"


class AliasInput(BaseModel):
    alias: str = Field(min_length=1, max_length=128)


class MergeInput(BaseModel):
    from_tag: int
    into_tag: int


class ImplicationInput(BaseModel):
    tag: int
    implies: int


# --------------------------------------------------------------------------- images


class DetectionOut(ORMModel):
    id: int
    x: float
    y: float
    w: float
    h: float
    status: str
    confidence: float | None = None
    detector_score: float | None = None
    character_tag_id: int | None = None
    character: str | None = None
    weak_label: str | None = None
    cluster_id: int | None = None
    has_embedding: bool = False


class ImageOut(ORMModel):
    id: int
    sha256: str
    path: str | None = None
    width: int
    height: int
    format: str | None = None
    has_alpha: bool = False
    size_bytes: int | None = None
    rating: str
    rating_general: float = 0.0
    rating_sensitive: float = 0.0
    rating_questionable: float = 0.0
    rating_explicit: float = 0.0
    favorite: bool = False
    dup_group: str | None = None
    person_count: int = 0
    missing: bool = False
    added_at: dt.datetime | None = None
    tag_model: str | None = None
    detect_model: str | None = None


class ImageDetail(ImageOut):
    tags: dict[str, list[TagRef]] = Field(default_factory=dict)
    detections: list[DetectionOut] = Field(default_factory=list)
    collections: list[str] = Field(default_factory=list)
    similar: list[int] = Field(default_factory=list)
    exif: dict[str, str] = Field(default_factory=dict)
    paths: list[dict[str, Any]] = Field(default_factory=list)


class SearchResponse(BaseModel):
    query: str
    parsed_warnings: list[str] = Field(default_factory=list)
    total: int
    count_exact: bool = True
    items: list[ImageOut]
    next_cursor: str | None = None
    limit: int


# --------------------------------------------------------------------------- characters


class ClusterOut(ORMModel):
    id: int
    size: int
    state: str
    cohesion: float | None = None
    suggested_name: str | None = None
    suggested_score: float | None = None
    review_needed: int = 0
    named_tag_id: int | None = None
    named_tag: str | None = None
    sample_image_ids: list[int] = Field(default_factory=list)


class InboxItem(BaseModel):
    detection: DetectionOut
    image: ImageOut
    cluster: ClusterOut | None = None
    candidates: list[dict[str, Any]] = Field(default_factory=list)


class NameClusterInput(BaseModel):
    name: str = Field(min_length=1, max_length=128)
    series: str | None = None
    create_alias: bool = True


class AssignInput(BaseModel):
    tag: int


class ReviewDecision(BaseModel):
    action: Literal["accept", "reject", "ignore", "undo"]
    tag: int | None = None


class BulkAcceptInput(BaseModel):
    min_confidence: float = 0.85


# --------------------------------------------------------------------------- jobs / system


class JobOut(ORMModel):
    id: int
    type: str
    status: str
    priority: int
    attempts: int
    max_attempts: int
    error: str | None = None
    progress_done: int = 0
    progress_total: int = 0
    eta_seconds: float | None = None
    created_at: dt.datetime | None = None
    started_at: dt.datetime | None = None
    finished_at: dt.datetime | None = None


class EnqueueInput(BaseModel):
    type: str
    payload: dict[str, Any] = Field(default_factory=dict)
    priority: int = 50


class SettingsPatch(BaseModel):
    values: dict[str, Any]


class ArtistRuleInput(BaseModel):
    name: str = Field(min_length=1, max_length=128)
    kind: str = "folder_regex"
    pattern: str = Field(min_length=1, max_length=512)
    group: int = 1
    enabled: bool = True
    priority: int = 50


class CollectionInput(BaseModel):
    name: str = Field(min_length=1, max_length=128)
    description: str | None = None


class SavedSearchInput(BaseModel):
    name: str = Field(min_length=1, max_length=128)
    query: str = Field(min_length=1, max_length=512)


class LoginInput(BaseModel):
    password: str


class TagBulkInput(BaseModel):
    image_ids: list[int] = Field(default_factory=list, max_length=2000)
    tags: list[TagInput] = Field(default_factory=list)
