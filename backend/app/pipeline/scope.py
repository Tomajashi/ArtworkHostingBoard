"""Which part of the library is indexed: the "folders to index" setting.

An empty ``scan_folders`` means the whole library. Otherwise only those folders are scanned,
and artwork with no file inside them is hidden from browsing and duplicate review (like
trashed artwork). Nothing is deleted: adding a folder back shows its artwork again.
"""

from __future__ import annotations

from pathlib import Path

from sqlalchemy import ColumnElement, exists, or_, select

from ..models import Image, ImagePath
from ..settings import settings


def like_prefix(value: str) -> str:
    """Escape ``value`` for a ``LIKE 'value%' ESCAPE '\\'`` prefix match."""
    return value.replace("\\", "\\\\").replace("%", r"\%").replace("_", r"\_")


def scan_roots() -> list[Path]:
    """Directories a library scan walks."""
    folders = settings.scan_folder_list
    if not folders:
        return [settings.library_path]
    return [settings.library_path / folder for folder in folders]


def folder_prefixes() -> list[str]:
    base = settings.library_path.as_posix().rstrip("/")
    return [f"{base}/{folder}/" for folder in settings.scan_folder_list]


def in_scope_clause() -> ColumnElement[bool] | None:
    """SQL condition "this image has a file inside the chosen folders" (None = no limit)."""
    prefixes = folder_prefixes()
    if not prefixes:
        return None
    # the video library is its own root: "folders to index" only narrows the art library
    prefixes.append(settings.video_path.as_posix().rstrip("/") + "/")
    return exists(
        select(ImagePath.id).where(
            ImagePath.image_id == Image.id,
            or_(*(ImagePath.path.like(like_prefix(p) + "%", escape="\\") for p in prefixes)),
        )
    )


def path_in_scope(path: str) -> bool:
    prefixes = folder_prefixes()
    return not prefixes or any(path.startswith(p) for p in prefixes)
