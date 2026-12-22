"""End-to-end API coverage over SQLite (no Postgres, no models required)."""

from __future__ import annotations


def test_health_and_config(client):
    r = client.get("/healthz")
    assert r.status_code == 200

    r = client.get("/api/config")
    assert r.status_code == 200
    body = r.json()
    assert len(body["tag_categories"]) == 6
    assert body["sorts"]


def test_stats_and_system_info(client):
    r = client.get("/api/stats")
    assert r.status_code == 200
    assert r.json()["images"] == 0

    r = client.get("/api/system/info")
    body = r.json()
    assert body["database"] == "sqlite"
    assert body["counts"]["images"] == 0


def test_queue_lifecycle(client):
    r = client.get("/api/queue")
    assert r.status_code == 200

    r = client.post("/api/enqueue", json={"type": "stats"})
    assert r.status_code == 200 and r.json()["queued"]

    r = client.post("/api/enqueue", json={"type": "nope"})
    assert r.status_code == 422

    for bad in (
        {"type": "scan", "payload": {"root": "/host"}},
        {"type": "delete", "payload": {"op": "delete", "image_ids": [1], "permanent": True}},
        {"type": "saucenao", "payload": {"image_id": 1}},
        {"type": "cluster", "payload": {"max_passes": 999999}},
        {"type": "stats", "priority": 0},
    ):
        assert client.post("/api/enqueue", json=bad).status_code == 422, bad

    r = client.get("/api/queue?status=pending")
    assert r.json()["total"] >= 1
    job_id = r.json()["items"][0]["id"]

    r = client.post(f"/api/jobs/{job_id}/cancel")
    assert r.status_code == 200 and r.json()["status"] == "cancelled"

    r = client.post(f"/api/jobs/{job_id}/retry")
    assert r.status_code == 200 and r.json()["status"] == "pending"

    r = client.get(f"/api/jobs/{job_id}")
    assert r.status_code == 200 and r.json()["id"] == job_id

    r = client.post("/api/queue/pause")
    assert r.status_code == 200 and r.json()["paused"]
    assert client.get("/api/queue").json()["paused"] is True

    r = client.post("/api/queue/resume")
    assert r.status_code == 200 and not r.json()["paused"]

    r = client.post("/api/queue/cancel")
    assert r.status_code == 200

    r = client.post("/api/queue/retry-failed")
    assert r.status_code == 200 and r.json()["retried"] == 0

    r = client.delete("/api/queue/failed")
    assert r.status_code == 200

    r = client.get("/api/queue/running")
    assert r.status_code == 200


def test_pipeline_triggers_are_idempotent(client):
    r = client.post("/api/scan")
    assert r.status_code == 200 and r.json()["queued"]
    first = r.json()["job"]["id"]

    # "Scan now" again pulls the same queued scan forward instead of stacking another
    r = client.post("/api/scan")
    assert r.status_code == 200 and r.json()["job"]["id"] == first

    assert client.post("/api/backfill").status_code == 200
    assert client.post("/api/backfill?stages=tag,bogus").status_code == 422
    assert client.post("/api/dedup").status_code == 200
    assert client.post("/api/cluster").status_code == 200
    assert client.post("/api/export").status_code == 200


def test_settings_round_trip(client):
    body = client.get("/api/settings").json()
    assert len(body["schema"]) >= 25
    assert "general_threshold" in body["values"]
    assert body["defaults"]["general_threshold"] == body["values"]["general_threshold"]

    r = client.put("/api/settings", json={"values": {"general_threshold": 0.5, "bogus": 1}})
    body = r.json()
    assert r.status_code == 200
    assert body["applied"] == {"general_threshold": 0.5}
    assert "bogus" in body["rejected"]

    assert client.put("/api/settings", json={"values": {"general_threshold": 5}}).json()["rejected"]
    assert client.put("/api/settings", json={"values": {"cluster_method": "nope"}}).json()[
        "rejected"
    ]

    body = client.get("/api/settings").json()
    assert body["values"]["general_threshold"] == 0.5
    assert body["overrides"]

    r = client.delete("/api/settings/general_threshold")
    assert r.status_code == 200 and r.json()["ok"]
    body = client.get("/api/settings").json()
    assert not body["overrides"]


def test_models_registry(client):
    body = client.get("/api/models").json()
    assert len(body["models"]) >= 3
    assert body["selected"]["tagger_model"]

    assert client.post("/api/models/reset").status_code == 200


def test_artist_rule_crud(client):
    assert client.get("/api/rules").json() == []

    r = client.post("/api/rules", json={"name": "artist", "pattern": r"[/](?P<a>[^/]+)$"})
    assert r.status_code == 200 and r.json()["id"]
    assert r.json()["name"] == "artist"
    rule_id = r.json()["id"]

    assert client.post("/api/rules", json={"name": "bad", "pattern": "("}).status_code == 422

    r = client.put(
        f"/api/rules/{rule_id}", json={"name": "artist2", "pattern": r"(?P<a>\w+)", "priority": 10}
    )
    assert r.status_code == 200 and r.json()["name"] == "artist2"

    assert client.post("/api/rules/apply").status_code == 200

    r = client.delete(f"/api/rules/{rule_id}")
    assert r.status_code == 200 and r.json()["ok"]
    assert client.get("/api/rules").json() == []


def test_empty_browse_endpoints(client):
    assert client.get("/api/tags?limit=5").json()["total"] == 0
    assert client.get("/api/search?q=1girl").json()["total"] == 0
    assert client.get("/api/search/count?q=1girl").json()["total"] == 0
    assert client.get("/api/autocomplete?q=gu").status_code == 200
    assert client.get("/api/duplicates").status_code == 200
    assert client.get("/api/inbox").json()["items"] == []
    assert client.get("/api/inbox/stats").status_code == 200
    assert client.get("/api/clusters").json()["items"] == []
    assert client.get("/api/characters").json()["items"] == []
    assert client.get("/api/collections").json() == []
    assert client.get("/api/saved-searches").json() == []


def test_missing_records_are_404(client):
    assert client.get("/api/images/999").status_code == 404
    assert (
        client.post("/api/images/999/tags", json={"name": "x", "category": "general"}).status_code
        == 404
    )
    assert client.delete("/api/images/999/tags/1").status_code == 204
    assert client.get("/api/images/999/detections").status_code == 404
    assert client.get("/api/tags/999").status_code == 404
    assert client.get("/api/clusters/999").status_code == 404
    assert client.get("/api/characters/999").status_code == 404
    assert client.post("/api/detections/999/decision", json={"action": "reject"}).status_code == 404
    assert client.delete("/api/detections/999").status_code == 404
    assert client.get("/api/jobs/999").status_code == 404


def test_bulk_tag_add_and_remove_ignore_missing_ids_and_update_counts(client, session):
    from app.enums import TagCategory, TagSource, TagStatus
    from app.models import Image, ImagePath, ImageTag, Tag, TagCount
    from app.pipeline.tags import get_tag

    img = Image(sha256="bulk-1", width=64, height=64, format="png")
    session.add(img)
    session.flush()
    session.add(ImagePath(image_id=img.id, path="/library/bulk-1.png"))
    suggested_tag = get_tag(session, "smile", TagCategory.general)
    session.add(
        ImageTag(
            image_id=img.id,
            tag_id=suggested_tag.id,
            source=TagSource.wd14,
            status=TagStatus.suggested,
        )
    )
    session.add(TagCount(tag_id=suggested_tag.id, total=1, confirmed=0, suggested=1))
    session.commit()

    r_add = client.post(
        "/api/bulk/tags",
        json={
            "image_ids": [img.id, 999999],
            "tags": [{"name": "smile", "category": "general"}, {"name": "blue_hair"}],
        },
    )
    assert r_add.status_code == 200
    assert r_add.json() == {"applied": 2, "images": 1}

    session.expire_all()
    tc_smile = session.get(TagCount, suggested_tag.id)
    assert (tc_smile.total, tc_smile.confirmed, tc_smile.suggested) == (1, 1, 0)

    blue = session.query(Tag).filter(Tag.name == "blue_hair").one()
    r_rm = client.post(
        "/api/bulk/tags/remove",
        json={"image_ids": [img.id, 999999], "tag_ids": [blue.id, 999999]},
    )
    assert r_rm.status_code == 200
    assert r_rm.json() == {"removed": 1}
    session.expire_all()
    tc_blue = session.get(TagCount, blue.id)
    assert tc_blue is None or tc_blue.total == 0


def test_stats_refresh_cooldown_skips_redundant_recompute(client, monkeypatch):
    from app.api import routes_system

    calls = 0
    orig = routes_system.compute_stats

    def spy(session):
        nonlocal calls
        calls += 1
        return orig(session)

    monkeypatch.setattr(routes_system, "compute_stats", spy)
    assert client.get("/api/stats").status_code == 200
    assert calls == 1
    assert client.get("/api/stats?refresh=true").status_code == 200
    assert calls == 1  # within 20s cooldown
