"""Auth gating, settings plumbing and metadata import."""

from __future__ import annotations

import json

from sqlalchemy import select

from app.enums import TagCategory
from app.models import Image, ImagePath, ImageTag, Tag
from app.settings import Settings, settings


def test_database_url_is_built_from_parts_with_quoting(monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    s = Settings(_env_file=None, postgres_password="p@ss:w/rd", postgres_host="db")
    assert s.database_url == "postgresql+psycopg://board:p%40ss%3Aw%2Frd@db:5432/board"


def test_placeholder_session_secret_is_not_used(monkeypatch):
    from app.api import deps

    monkeypatch.setattr(settings, "session_secret", "replace-this-with-a-long-random-value")
    monkeypatch.setattr(deps, "_generated_key", None)
    assert deps._secret() != b"replace-this-with-a-long-random-value"


def test_password_mode_protects_thumbnails_and_files(client, monkeypatch):
    from app.api.deps import hash_password

    monkeypatch.setattr(settings, "auth_mode", "password")
    monkeypatch.setattr(settings, "password_hash", hash_password("correct horse"))
    assert client.get("/api/config").status_code == 200  # the login page must load
    for url in ("/api/search", "/thumbs/1/256", "/thumbs/1/crop/1", "/api/images/1/file"):
        assert client.get(url).status_code == 401, url
    assert client.post("/api/login", json={"password": "nope"}).status_code == 401
    assert client.post("/api/login", json={"password": "correct horse"}).status_code == 200
    assert client.get("/api/search").status_code == 200


def test_first_run_password_setup(client, monkeypatch):
    monkeypatch.setattr(settings, "auth_mode", "password")
    monkeypatch.setattr(settings, "password_hash", "")
    assert client.get("/api/config").json()["needs_setup"] is True
    assert client.get("/api/search").status_code == 401
    assert client.post("/api/setup", json={"password": "short"}).status_code == 422
    assert client.post("/api/setup", json={"password": "long enough pw"}).status_code == 200
    assert client.get("/api/search").status_code == 200  # setup logs you in
    assert client.get("/api/config").json()["needs_setup"] is False
    assert client.post("/api/setup", json={"password": "hijack attempt"}).status_code == 409
    client.cookies.clear()
    assert client.post("/api/login", json={"password": "long enough pw"}).status_code == 200


def test_proxy_header_requires_a_trusted_peer(client, monkeypatch):
    monkeypatch.setattr(settings, "auth_mode", "proxy-header")
    monkeypatch.setattr(settings, "trusted_proxies", "10.0.0.0/8")
    headers = {"x-forwarded-user": "me"}
    assert client.get("/api/search", headers=headers).status_code == 401  # testclient peer
    monkeypatch.setattr(settings, "trusted_proxies", "")
    assert client.get("/api/search", headers=headers).status_code == 200


def _image_at(session, rel: str) -> Image:
    img = Image(sha256=rel, width=10, height=10, format="png")
    session.add(img)
    session.flush()
    path = (settings.library_path / rel).as_posix()
    session.add(ImagePath(image_id=img.id, path=path))
    session.flush()
    return img


def test_gallery_dl_and_pixiv_metadata_import(session, library):
    from app.pipeline.artist_rules import apply_rules

    target = library / "pixiv" / "12345678_p0.png"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"")
    (library / "pixiv" / "12345678_p0.png.json").write_text(
        json.dumps(
            {
                "category": "pixiv",
                "user": {"id": 1, "name": "Wamu", "account": "wamudraws"},
                "tags": ["blue hair", "smile"],
            }
        ),
        encoding="utf-8",
    )
    booru = library / "booru" / "x.jpg"
    booru.parent.mkdir()
    booru.write_bytes(b"")
    (library / "booru" / "x.jpg.json").write_text(
        json.dumps(
            {
                "tag_string_artist": "some_artist other",
                "tag_string_character": "rem_(re:zero)",
                "tag_string_copyright": "re:zero",
            }
        ),
        encoding="utf-8",
    )
    a = _image_at(session, "pixiv/12345678_p0.png")
    b = _image_at(session, "booru/x.jpg")
    session.commit()

    result = apply_rules(session)
    assert result["artists"] == 2 and result["pixiv_ids"] == 1

    def names(image, category):
        return set(
            session.execute(
                select(Tag.name)
                .join(ImageTag, ImageTag.tag_id == Tag.id)
                .where(ImageTag.image_id == image.id, Tag.category == category)
            ).scalars()
        )

    assert names(a, TagCategory.artist) == {"wamu"}
    assert names(a, TagCategory.meta) == {"pixiv_12345678"}
    assert {"blue_hair", "smile"} <= names(a, TagCategory.general)
    assert names(b, TagCategory.artist) == {"some_artist"}
    assert names(b, TagCategory.character) == {"rem_(re:zero)"}
    assert names(b, TagCategory.series) == {"re:zero"}


def test_bulk_assign_folder(session, library):
    from app.pipeline.artist_rules import bulk_assign_folder

    _image_at(session, "artists/foo/1.png")
    _image_at(session, "artists/foo/2.png")
    _image_at(session, "artists/foobar/3.png")
    session.commit()
    assert bulk_assign_folder(session, "artists/foo", "Foo") == 2


def test_export_symlinks_point_at_the_nas_path(monkeypatch, tmp_path):
    from app.pipeline.exporter import symlink_target

    monkeypatch.setattr(settings, "export_symlink_root", "/mnt/tank/art")
    src = settings.library_path / "a" / "b.png"
    assert symlink_target(src) == "/mnt/tank/art/a/b.png"


def test_remove_tag_via_api_is_remembered(client, session):
    from app.pipeline.tags import get_tag

    img = _image_at(session, "r.png")
    tag = get_tag(session, "hat", TagCategory.general)
    session.commit()
    assert client.post(f"/api/images/{img.id}/tags", json={"name": "hat"}).status_code == 201
    assert client.delete(f"/api/images/{img.id}/tags/{tag.id}").status_code == 204
    row = session.execute(select(ImageTag).where(ImageTag.image_id == img.id)).scalar_one()
    assert row.status.value == "rejected"
    detail = client.get(f"/api/images/{img.id}").json()
    assert "general" not in detail["tags"]
