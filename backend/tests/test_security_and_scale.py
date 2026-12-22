"""Regression tests for security hardening, clustering watermark, and scale fixes."""

from __future__ import annotations

import numpy as np
import pytest

from app import library_config as lc
from app import overrides
from app.api import deps
from app.enums import DetectionStatus, JobType
from app.ml import cluster
from app.ml.embed import FallbackEmbedder
from app.ml.store import delete_model, model_dir
from app.models import Detection, Image
from app.pipeline import artist_rules, hashing, queue
from app.settings import settings


def test_delete_model_rejects_traversal_and_unknown_keys(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "models_path", tmp_path / "models")
    settings.models_path.mkdir()
    sentinel = tmp_path / "keep.txt"
    sentinel.write_text("safe", encoding="utf-8")

    for bad in ("..", ".", "../models", "a/b", "unregistered_model"):
        assert delete_model(bad) is False
    assert sentinel.is_file()

    for invalid in ("", ".", "..", "a/b", "a\\b"):
        with pytest.raises(ValueError):
            model_dir(invalid)


def test_overrides_rejects_unregistered_model_keys():
    with pytest.raises(ValueError):
        overrides.coerce("detector_model", "../../etc")
    with pytest.raises(ValueError):
        overrides.coerce("embed_model", "not-a-registered-model")
    assert overrides.coerce("embed_model", "fallback-hist768") == "fallback-hist768"


def test_reusable_password_requires_matching_host_and_user():
    lc.save({"kind": "smb", "host": "nas", "share": "art", "username": "reader"}, "s3cr3t")
    assert (
        lc.reusable_password({"kind": "smb", "host": "nas", "share": "other", "username": "reader"})
        == "s3cr3t"
    )
    assert (
        lc.reusable_password(
            {"kind": "smb", "host": "attacker.local", "share": "art", "username": "reader"}
        )
        == ""
    )
    assert (
        lc.reusable_password({"kind": "smb", "host": "nas", "share": "art", "username": "other"})
        == ""
    )
    # Saving a new host without a password clears the old secret.
    lc.save({"kind": "smb", "host": "other-nas", "share": "art", "username": "reader"}, None)
    assert lc.load_password() == ""
    assert "1.0" not in lc.SMB_VERSIONS


def test_validate_regex_blocks_nested_quantifiers():
    assert artist_rules.validate_regex(r"^([^/]+)/\d+_p\d+").search("alice/12345_p0.png")
    for evil in (r"(a+)+$", r"^(.+/)+artist$", r"([a-z]*)*x", r"(a)\1"):
        with pytest.raises(ValueError):
            artist_rules.validate_regex(evil)


def test_python_fallback_blocks_adjacent_repeats_and_apply_rules_skips_bad(
    session, library, make_image, monkeypatch
):
    from app.models import ArtistRule
    from app.pipeline import scan as scan_mod

    monkeypatch.setattr(settings, "native_accel", False)
    with pytest.raises(ValueError):
        artist_rules.validate_regex(r".*.*.*.*a")

    make_image("alice/1.png", seed=1)
    scan_mod.scan(session)
    session.add(ArtistRule(name="bad", kind="folder_regex", pattern=r"(a+)+$", priority=1))
    session.add(ArtistRule(name="good", kind="folder_regex", pattern=r"^([^/]+)/", priority=2))
    session.commit()

    res = artist_rules.apply_rules(session)
    assert res["artists"] == 1
    assert any("skipped invalid regex" in e for e in res["errors"])


def test_session_token_password_binding_and_revocation():
    h1 = deps.hash_password("first-password")
    h2 = deps.hash_password("second-password")
    tok = deps.make_token("owner", h1)
    assert deps.read_token(tok, expected_pw_hash=h1) == "owner"
    assert deps.read_token(tok, expected_pw_hash=h2) is None
    before = len(deps._revoked_order)
    deps.revoke_token("a.forged_junk_signature")
    assert len(deps._revoked_order) == before
    deps.revoke_token(tok)
    assert deps.read_token(tok, expected_pw_hash=h1) is None


def test_handler_defense_in_depth_and_crop_ownership(client, session, tmp_path, monkeypatch):
    from app.models import Job
    from app.pipeline import saucenao, scan, thumbs, trash_jobs
    from app.tasks import handlers

    outside = tmp_path / "outside"
    outside.mkdir()
    with pytest.raises(scan.ScanAborted):
        scan.scan(session, root=outside)

    bad_scan = Job(type=JobType.scan, payload={"root": str(outside)})
    with pytest.raises(handlers.StageError):
        handlers.handle_scan(session, bad_scan)

    img1 = Image(sha256="crop-1", width=64, height=64, format="png")
    img2 = Image(sha256="crop-2", width=64, height=64, format="png")
    session.add_all([img1, img2])
    session.flush()
    det = Detection(image_id=img1.id, x=0.1, y=0.1, w=0.5, h=0.5)
    session.add(det)
    session.commit()

    # S1 SauceNAO consent gate inside search_image
    monkeypatch.setattr(settings, "saucenao_enabled", True)
    monkeypatch.setattr(settings, "saucenao_api_key", "key-123")
    with pytest.raises(saucenao.SauceNaoError) as exc_info:
        saucenao.search_image(session, img1)
    assert exc_info.value.kind == "consent"

    # S1 delete / resolve_duplicates confirmation checks inside workers
    monkeypatch.setattr(settings, "allow_delete", True)
    from app.enums import JobStatus

    unconfirmed_del = Job(
        type=JobType.delete,
        status=JobStatus.running,
        attempts=1,
        payload={"op": "delete", "image_ids": [img1.id]},
        max_attempts=1,
    )
    session.add(unconfirmed_del)
    session.commit()
    trash_jobs.run(session, unconfirmed_del)
    session.refresh(unconfirmed_del)
    assert unconfirmed_del.status.value == "failed"
    assert "confirmation" in (unconfirmed_del.error or "")

    unconfirmed_res = Job(type=JobType.resolve_duplicates, payload={"kind": "similar"})
    with pytest.raises(handlers.StageError):
        handlers.handle_resolve_duplicates(session, unconfirmed_res)

    # S9 crop size allowlist and image_id ownership
    cached = thumbs.crop_path(img1.id, det.id, 224)
    cached.parent.mkdir(parents=True, exist_ok=True)
    cached.write_bytes(b"jpeg-bytes")
    assert client.get(f"/thumbs/{img1.id}/crop/{det.id}?size=123").status_code == 400
    assert client.get(f"/thumbs/{img2.id}/crop/{det.id}?size=224").status_code == 404
    assert client.get(f"/thumbs/{img1.id}/crop/{det.id}?size=224").status_code == 200


def test_clustering_advances_past_noise_detections(session):
    rng = np.random.default_rng(7)
    # Create 6 orthogonal-ish noise detections at the lowest IDs, then 4 tight detections.
    for i in range(6):
        img = Image(sha256=f"noise-{i}", width=100, height=100, format="png")
        session.add(img)
        session.flush()
        vec = rng.normal(size=768).astype(np.float32)
        vec /= np.linalg.norm(vec)
        session.add(
            Detection(
                image_id=img.id,
                x=0.1,
                y=0.1,
                w=0.5,
                h=0.5,
                embedding=vec.tolist(),
                status=DetectionStatus.unassigned,
            )
        )
    base = rng.normal(size=768).astype(np.float32)
    base /= np.linalg.norm(base)
    for i in range(4):
        img = Image(sha256=f"char-{i}", width=100, height=100, format="png")
        session.add(img)
        session.flush()
        vec = base + rng.normal(scale=0.005, size=768).astype(np.float32)
        vec /= np.linalg.norm(vec)
        session.add(
            Detection(
                image_id=img.id,
                x=0.1,
                y=0.1,
                w=0.5,
                h=0.5,
                embedding=vec.tolist(),
                status=DetectionStatus.unassigned,
            )
        )
    session.commit()

    embedder = FallbackEmbedder()
    assert cluster.pending_count(session) == 10
    # Pass 1 sees only the 6 noise detections (limit=6) and stamps clustered_at on them.
    s1 = cluster.run_clustering(session, embedder, limit=6)
    assert s1.detections == 6
    assert s1.clusters == 0
    assert cluster.pending_count(session) == 4
    # Pass 2 MUST advance to the 4 tight detections instead of stalling on the first 6.
    s2 = cluster.run_clustering(session, embedder, limit=6)
    assert s2.detections == 4
    assert s2.clusters == 1
    assert cluster.pending_count(session) == 0


def test_supported_extensions_include_heic_and_tiff():
    assert {".heic", ".heif", ".tif", ".tiff"} <= hashing.SUPPORTED_EXTENSIONS


def test_queue_enqueue_dedupe_is_conflict_safe(session):
    j1 = queue.enqueue(session, JobType.scan, {}, dedupe_key="scan-test")
    j2 = queue.enqueue(session, JobType.scan, {}, dedupe_key="scan-test")
    assert j1 is not None
    assert j2 is None
