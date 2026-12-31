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
    source: str | None = None


class TagInput(BaseModel):
    name: str = Field(min_length=1, max_length=256)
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
    image_id: int | None = None
    source: str | None = None
    detector: str | None = None
    x: float
    y: float
    w: float
    h: float
    status: str
    confidence: float | None = None
    is_master: bool = False
    detector_score: float | None = None
    character_tag_id: int | None = None
    character: str | None = None
    weak_label: str | None = None
    cluster_id: int | None = None
    has_embedding: bool = False
    frame_ms: int | None = None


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
    trashed: bool = False
    added_at: dt.datetime | None = None
    tag_model: str | None = None
    detect_model: str | None = None
    media_kind: str = "image"
    duration_ms: int | None = None
    series: SeriesRef | None = None  # filled for grids and the detail view


class SeriesRef(BaseModel):
    """The series a picture is in: where it sits (1-based) and how many pages there are."""

    id: int
    title: str
    position: int
    size: int


class ImageDetail(ImageOut):
    tags: dict[str, list[TagRef]] = Field(default_factory=dict)
    suggested_tags: dict[str, list[TagRef]] = Field(default_factory=dict)
    versions: list[int] = Field(default_factory=list)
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
    seed: int | None = None


# --------------------------------------------------------------------------- series


class SeriesCharacterRef(BaseModel):
    """A character appearing in a series and how many of its pages carry it."""

    id: int
    name: str
    display_name: str | None = None
    count: int


class SeriesOut(BaseModel):
    id: int
    title: str
    kind: str
    custom_order: bool = False
    size: int
    images: list[ImageOut] = Field(default_factory=list)  # in reading order
    removed: list[ImageOut] = Field(default_factory=list)  # taken out by hand, kept out
    characters: list[SeriesCharacterRef] = Field(default_factory=list)
    created_at: dt.datetime | None = None
    updated_at: dt.datetime | None = None


class SeriesSummary(BaseModel):
    """One row of the series list: its first page as the cover."""

    id: int
    title: str
    kind: str
    size: int
    cover: ImageOut | None = None
    updated_at: dt.datetime | None = None


class SeriesListOut(BaseModel):
    total: int
    offset: int
    items: list[SeriesSummary] = Field(default_factory=list)


class SeriesBulkInput(BaseModel):
    """A selection on the Series tab."""

    series_ids: list[int] = Field(min_length=1, max_length=5000)


class SeriesCreateInput(BaseModel):
    image_ids: list[int] = Field(min_length=2, max_length=2000)
    title: str | None = Field(default=None, max_length=256)


class SeriesImagesInput(BaseModel):
    image_ids: list[int] = Field(min_length=1, max_length=2000)


class SeriesPatch(BaseModel):
    title: str = Field(min_length=1, max_length=256)


class SeriesCharactersInput(BaseModel):
    """Bulk-assign one or more characters to a series (or selected pages of it)."""

    characters: list[str] = Field(min_length=1, max_length=50)
    image_ids: list[int] | None = Field(default=None, max_length=5000)


class SeriesRemoveCharactersInput(BaseModel):
    """Remove one or more characters from a series (or selected pages of it)."""

    tag_ids: list[int] = Field(min_length=1, max_length=50)
    image_ids: list[int] | None = Field(default=None, max_length=5000)


class SeriesBulkCharactersInput(BaseModel):
    """Bulk-assign one or more characters to every picture in the selected series."""

    series_ids: list[int] = Field(min_length=1, max_length=5000)
    characters: list[str] = Field(min_length=1, max_length=50)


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
    name: str = Field(min_length=1, max_length=256)
    series: str | None = None
    aliases: list[str] = Field(default_factory=list, max_length=20)
    create_alias: bool = True


class SplitInput(BaseModel):
    detection_ids: list[int] = Field(min_length=1, max_length=5000)
    # new_cluster: move to a fresh cluster (optionally named) | reject: not a character /
    # false detection | unassign: back to the pool for re-clustering
    action: Literal["new_cluster", "reject", "unassign"] = "new_cluster"
    name: str | None = None


class DetectionBox(BaseModel):
    x: float = Field(ge=0, le=1)
    y: float = Field(ge=0, le=1)
    w: float = Field(gt=0, le=1)
    h: float = Field(gt=0, le=1)
    tag: int | None = None
    name: str | None = None


class DetectionPatch(BaseModel):
    x: float | None = Field(default=None, ge=0, le=1, allow_inf_nan=False)
    y: float | None = Field(default=None, ge=0, le=1, allow_inf_nan=False)
    w: float | None = Field(default=None, gt=0, le=1, allow_inf_nan=False)
    h: float | None = Field(default=None, gt=0, le=1, allow_inf_nan=False)


class AssignInput(BaseModel):
    tag: int


class ReviewDecision(BaseModel):
    action: Literal["accept", "reject", "ignore", "undo"]
    tag: int | None = None
    name: str | None = None  # accept as a (possibly new) character by name


class BulkAcceptInput(BaseModel):
    min_confidence: float = 0.85


class MoveImagesInput(BaseModel):
    """Take pictures off a character: give them to another one, or just remove the link."""

    image_ids: list[int] = Field(min_length=1, max_length=2000)
    tag: int | None = None  # move to this character
    name: str | None = None  # ... or to a (possibly new) character by name


class VerifyImagesInput(BaseModel):
    """Mark pictures of a character as manually verified."""

    image_ids: list[int] = Field(min_length=1, max_length=2000)


class MasterImagesInput(BaseModel):
    """Mark or unmark pictures of a character as master reference pictures."""

    image_ids: list[int] = Field(min_length=1, max_length=2000)
    is_master: bool = True
    rerun: bool = True


class MasterDetectionInput(BaseModel):
    """Toggle master reference status on a single detection."""

    is_master: bool = True
    rerun: bool = True


class PruneCharacterTagsInput(BaseModel):
    """Scan detected images and remove character tags not present in the image."""

    dry_run: bool = False
    include_unassigned: bool = False
    tag_id: int | None = None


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


class EnqueuePayload(BaseModel):
    model_config = ConfigDict(extra="forbid")


class EnqueueInput(BaseModel):
    type: Literal["stats", "cluster", "gc"]
    payload: EnqueuePayload = Field(default_factory=EnqueuePayload)
    priority: int = Field(default=50, ge=10, le=100)


class SettingsPatch(BaseModel):
    values: dict[str, Any]


class ArtistRuleInput(BaseModel):
    name: str = Field(min_length=1, max_length=128)
    kind: Literal["folder_regex", "filename_regex", "series_regex", "character_regex"] = (
        "folder_regex"
    )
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
    password: str = Field(max_length=1024)


class SetupInput(LoginInput):
    setup_token: str = Field(default="", max_length=256)


class PasswordChange(BaseModel):
    current: str = Field(max_length=1024)
    new: str = Field(max_length=1024)


class TagBulkInput(BaseModel):
    image_ids: list[int] = Field(default_factory=list, max_length=2000)
    tags: list[TagInput] = Field(default_factory=list)
