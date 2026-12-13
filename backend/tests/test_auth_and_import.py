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
    from app.api import routes_system

    routes_system.clear_setup_token()
    monkeypatch.setattr(settings, "auth_mode", "password")
    monkeypatch.setattr(settings, "password_hash", "")
    assert client.get("/api/config").json()["needs_setup"] is True
    token = routes_system.ensure_setup_token()
    assert client.get("/api/search").status_code == 401
    assert client.post("/api/setup", json={"password": "long enough pw"}).status_code == 403
    assert (
        client.post(
            "/api/setup", json={"password": "long enough pw", "setup_token": "wrong"}
        ).status_code
        == 403
    )
    assert (
        client.post("/api/setup", json={"password": "short", "setup_token": token}).status_code
        == 422
    )
    assert (
        client.post(
            "/api/setup", json={"password": "long enough pw", "setup_token": token}
        ).status_code
        == 200
    )
    assert client.get("/api/search").status_code == 200  # setup logs you in
    assert client.get("/api/config").json()["needs_setup"] is False
    assert (
        client.post(
            "/api/setup", json={"password": "hijack attempt", "setup_token": token}
        ).status_code
        == 409
    )
    client.cookies.clear()
    assert client.post("/api/login", json={"password": "long enough pw"}).status_code == 200


def test_proxy_header_requires_a_trusted_peer(client, monkeypatch):
    monkeypatch.setattr(settings, "auth_mode", "proxy-header")
    monkeypatch.setattr(settings, "trusted_proxies", "10.0.0.0/8")
    headers = {"x-forwarded-user": "me"}
    assert client.get("/api/search", headers=headers).status_code == 401  # testclient peer
    # Invalid TRUSTED_PROXIES must fail closed, never open.
    monkeypatch.setattr(settings, "trusted_proxies", "caddy")
    assert client.get("/api/search", headers=headers).status_code == 401
    monkeypatch.setattr(settings, "trusted_proxies", "192.168.1.999")
    assert client.get("/api/search", headers=headers).status_code == 401
    monkeypatch.setattr(settings, "trusted_proxies", "")
    assert client.get("/api/search", headers=headers).status_code == 200
    assert "TRUSTED_PROXIES" in " ".join(
        client.get("/api/system/info", headers=headers).json()["warnings"]
    )
    monkeypatch.setattr(settings, "trusted_proxies", "caddy")
    from app.api.routes_system import _config_warnings

    assert any("failing closed" in w for w in _config_warnings())


def test_ipv4_mapped_ipv6_trusted_proxy_normalized(monkeypatch):
    from types import SimpleNamespace

    from app.api import deps

    monkeypatch.setattr(settings, "trusted_proxies", "172.18.0.0/16")
    req = SimpleNamespace(client=SimpleNamespace(host="::ffff:172.18.0.5"))
    assert deps.from_trusted_proxy(req) is True
    bad = SimpleNamespace(client=SimpleNamespace(host="::ffff:192.168.1.5"))
    assert deps.from_trusted_proxy(bad) is False


def test_cors_and_csp_headers_apply_on_auth_failures(monkeypatch):
    from fastapi.testclient import TestClient

    from app.main import create_app

    monkeypatch.setattr(settings, "auth_mode", "password")
    monkeypatch.setattr(settings, "password_hash", "pbkdf2_sha256$1$aa$bb")
    monkeypatch.setattr(settings, "cors_origins", "*, https://board.local")
    test_app = create_app()
    with TestClient(test_app) as c:
        r = c.get("/api/search", headers={"origin": "https://board.local"})
        assert r.status_code == 401
        assert r.headers.get("access-control-allow-origin") == "https://board.local"
        assert "Content-Security-Policy" in r.headers
        # Wildcard '*' must be dropped when credentials=True
        r_evil = c.get("/api/search", headers={"origin": "https://evil.example"})
        assert r_evil.status_code == 401
        assert "access-control-allow-origin" not in r_evil.headers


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
