"""Master pictures for characters: weighted recognition and automatic image re-run."""

from __future__ import annotations

import numpy as np
from sqlalchemy import select

from app.enums import ClusterState, DetectionStatus, JobType, TagCategory, TagSource, TagStatus
from app.ml.assign import named_clusters, score_against
from app.ml.cluster import recompute_centroid
from app.models import EMBED_DIM, Cluster, Detection, ImageTag, Job
from app.pipeline.tags import get_tag, sync_character_tags
from app.settings import settings
from app.tasks.handlers import handle_assign
from tests.test_characters import make_image


class _CosineEmbedder:
    """Deterministic unit-vector embedder using cosine similarity (no ONNX needed)."""

    has_metric = False
    name = "test-cosine"

    def differences(self, feats: np.ndarray) -> np.ndarray:
        norm = feats / (np.linalg.norm(feats, axis=1, keepdims=True) + 1e-9)
        return 1.0 - (norm @ norm.T)


def _unit_vec(axis: int, blend_axis: int | None = None, blend: float = 0.0) -> list[float]:
    v = np.zeros(EMBED_DIM, dtype=np.float32)
    v[axis] = 1.0
    if blend_axis is not None and blend:
        v[blend_axis] = blend
    v /= np.linalg.norm(v)
    return v.tolist()


def _add_det(
    session,
    image,
    vec: list[float],
    *,
    tag_id: int | None = None,
    cluster_id: int | None = None,
    status: DetectionStatus = DetectionStatus.confirmed,
    source: TagSource = TagSource.cluster,
    confidence: float = 0.9,
    is_master: bool = False,
) -> Detection:
    d = Detection(
        image_id=image.id,
        x=0.1,
        y=0.1,
        w=0.4,
        h=0.5,
        detector="test",
        detector_score=0.95,
        embedding=vec,
        character_tag_id=tag_id,
        cluster_id=cluster_id,
        status=status,
        source=source,
        confidence=confidence,
        is_master=is_master,
        embed_model="test-cosine",
    )
    session.add(d)
    session.flush()
    return d


def test_master_centroid_gives_higher_weight_to_master_crops(session):
    tag = get_tag(session, "reimu", TagCategory.character)
    cluster = Cluster(state=ClusterState.named, named_tag_id=tag.id, size=3)
    session.add(cluster)
    session.flush()

    vec_a = _unit_vec(0)  # master direction
    vec_b = _unit_vec(1)  # two regular crops along orthogonal axis

    img_master = make_image(session, 9001)
    img_r1 = make_image(session, 9002)
    img_r2 = make_image(session, 9003)

    d_master = _add_det(
        session, img_master, vec_a, tag_id=tag.id, cluster_id=cluster.id, is_master=False
    )
    _add_det(session, img_r1, vec_b, tag_id=tag.id, cluster_id=cluster.id, is_master=False)
    _add_det(session, img_r2, vec_b, tag_id=tag.id, cluster_id=cluster.id, is_master=False)
    session.commit()

    # Without master flag, 2 crops on axis 1 outweigh 1 crop on axis 0.
    recompute_centroid(session, cluster.id)
    session.refresh(cluster)
    c_plain = np.asarray(cluster.centroid, dtype=np.float32)
    assert c_plain[1] > c_plain[0]

    # With master flag (default 5x weight), the 1 master crop outweighs the 2 regular crops.
    d_master.is_master = True
    session.commit()
    recompute_centroid(session, cluster.id)
    session.refresh(cluster)
    c_master = np.asarray(cluster.centroid, dtype=np.float32)
    assert c_master[0] > c_master[1]


def test_master_samples_prioritized_and_boost_recognition_score(session):
    embedder = _CosineEmbedder()
    tag = get_tag(session, "marisa", TagCategory.character)
    cluster = Cluster(state=ClusterState.named, named_tag_id=tag.id, size=4)
    session.add(cluster)
    session.flush()

    vec_master = _unit_vec(2)
    vec_drift = _unit_vec(3)

    # Create master crop first, then several drifted regular crops with higher IDs.
    img_m = make_image(session, 9101)
    _add_det(session, img_m, vec_master, tag_id=tag.id, cluster_id=cluster.id, is_master=True)
    for idx in range(5):
        img = make_image(session, 9102 + idx)
        _add_det(session, img, vec_drift, tag_id=tag.id, cluster_id=cluster.id, is_master=False)
    recompute_centroid(session, cluster.id)

    targets = [t for t in named_clusters(session) if t.tag_id == tag.id]
    assert len(targets) == 1
    target = targets[0]
    assert target.master_samples is not None
    assert len(target.master_samples) == 1

    # A query matching the master picture scores much higher than one matching drifted crops.
    sim_near_master, _ = score_against(
        embedder, np.asarray(vec_master, dtype=np.float32), target, False
    )
    sim_near_drift, _ = score_against(
        embedder, np.asarray(vec_drift, dtype=np.float32), target, False
    )
    assert sim_near_master > sim_near_drift
    assert sim_near_master >= settings.assign_confirm_sim
    assert sim_near_drift < settings.assign_suggest_sim


def test_set_master_api_queues_recheck_and_filters_master_pictures(client, session):
    tag = get_tag(session, "sakuya", TagCategory.character)
    cluster = Cluster(state=ClusterState.named, named_tag_id=tag.id, size=2)
    session.add(cluster)
    session.flush()

    img1 = make_image(session, 9201)
    img2 = make_image(session, 9202)
    img_no_det = make_image(session, 9203)
    img_wd14_unassigned = make_image(session, 9204)

    _add_det(session, img1, _unit_vec(4), tag_id=tag.id, cluster_id=cluster.id)
    _add_det(session, img2, _unit_vec(4, 5, 0.1), tag_id=tag.id, cluster_id=cluster.id)
    _add_det(session, img_wd14_unassigned, _unit_vec(4, 5, 0.05), status=DetectionStatus.unassigned)
    sync_character_tags(session, img1.id)
    sync_character_tags(session, img2.id)
    session.add(
        ImageTag(
            image_id=img_no_det.id,
            tag_id=tag.id,
            source=TagSource.wd14,
            status=TagStatus.confirmed,
            confidence=0.92,
        )
    )
    session.add(
        ImageTag(
            image_id=img_wd14_unassigned.id,
            tag_id=tag.id,
            source=TagSource.wd14,
            status=TagStatus.confirmed,
            confidence=0.91,
        )
    )
    recompute_centroid(session, cluster.id)

    res = client.post(
        f"/api/characters/{tag.id}/images/master",
        json={
            "image_ids": [img1.id, img_no_det.id, img_wd14_unassigned.id],
            "is_master": True,
            "rerun": True,
        },
    )
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["updated"] == 2
    assert body["skipped_no_detection"] == 1
    assert body["master_count"] == 2
    assert body["job_id"] is not None

    job = session.get(Job, body["job_id"])
    assert job is not None
    assert job.type == JobType.assign
    assert job.payload["recheck_character"] is True
    assert job.payload["character_tag_id"] == tag.id

    # Character detail reports master_count and master_weight.
    detail = client.get(f"/api/characters/{tag.id}").json()
    assert detail["master_count"] == 2
    assert detail["master_weight"] == settings.master_weight

    # ?verified=master returns only the master pictures.
    masters = client.get(f"/api/characters/{tag.id}/images?verified=master").json()
    assert masters["total"] == 2
    assert {item["image"]["id"] for item in masters["items"]} == {img1.id, img_wd14_unassigned.id}
    assert all(item["is_master"] is True for item in masters["items"])

    # Removing master status clears is_master and queues a re-run.
    res_off = client.post(
        f"/api/characters/{tag.id}/images/master",
        json={"image_ids": [img1.id], "is_master": False, "rerun": True},
    )
    assert res_off.status_code == 200
    assert res_off.json()["master_count"] == 1


def test_recheck_character_reevaluates_images_and_assigns_pool(client, session, monkeypatch):
    embedder = _CosineEmbedder()
    monkeypatch.setattr("app.tasks.handlers.get_embedder", lambda: embedder)

    tag = get_tag(session, "flandre", TagCategory.character)
    cluster = Cluster(state=ClusterState.named, named_tag_id=tag.id, size=4)
    session.add(cluster)
    session.flush()

    vec_true = _unit_vec(10)
    vec_wrong = _unit_vec(20)

    # 1. Master picture (true character)
    img_master = make_image(session, 9301)
    _add_det(
        session,
        img_master,
        vec_true,
        tag_id=tag.id,
        cluster_id=cluster.id,
        is_master=True,
        source=TagSource.manual,
    )
    sync_character_tags(session, img_master.id)

    # 2. Auto-assigned true match (should stay confirmed)
    img_match = make_image(session, 9302)
    det_match = _add_det(
        session,
        img_match,
        _unit_vec(10, 11, 0.1),
        tag_id=tag.id,
        cluster_id=cluster.id,
        source=TagSource.knn,
    )
    sync_character_tags(session, img_match.id)

    # 3. Auto-assigned false positive (should be removed when re-run against master)
    img_false_knn = make_image(session, 9303)
    det_false_knn = _add_det(
        session,
        img_false_knn,
        vec_wrong,
        tag_id=tag.id,
        cluster_id=cluster.id,
        source=TagSource.knn,
    )
    sync_character_tags(session, img_false_knn.id)

    # 4. WD14-tagged false positive with embedded person (unverified -> should be removed)
    img_false_wd14 = make_image(session, 9304)
    _add_det(session, img_false_wd14, vec_wrong, status=DetectionStatus.unassigned)
    session.add(
        ImageTag(
            image_id=img_false_wd14.id,
            tag_id=tag.id,
            source=TagSource.wd14,
            status=TagStatus.confirmed,
            confidence=0.88,
        )
    )

    # 5. Manually verified image with different embedding (human decision -> must be preserved)
    img_manual = make_image(session, 9305)
    det_manual = _add_det(
        session,
        img_manual,
        vec_wrong,
        tag_id=tag.id,
        cluster_id=cluster.id,
        source=TagSource.manual,
    )
    session.add(
        ImageTag(
            image_id=img_manual.id,
            tag_id=tag.id,
            source=TagSource.manual,
            status=TagStatus.confirmed,
            confidence=1.0,
        )
    )

    # 6. Unassigned image in pool that matches the master picture (should land in Suggestions!)
    img_pool = make_image(session, 9306)
    det_pool = _add_det(
        session, img_pool, _unit_vec(10, 12, 0.05), status=DetectionStatus.unassigned
    )

    # 7. Another image already manually verified as a different character (must NOT be suggested!)
    other_tag = get_tag(session, "remilia", TagCategory.character)
    img_other_verified = make_image(session, 9307)
    _add_det(
        session, img_other_verified, _unit_vec(10, 13, 0.05), status=DetectionStatus.unassigned
    )
    session.add(
        ImageTag(
            image_id=img_other_verified.id,
            tag_id=other_tag.id,
            source=TagSource.manual,
            status=TagStatus.confirmed,
            confidence=1.0,
        )
    )
    recompute_centroid(session, cluster.id)

    # Trigger recheck via API and run the queued job through handle_assign.
    r = client.post(f"/api/characters/{tag.id}/recheck")
    assert r.status_code == 200, r.text
    job = session.get(Job, r.json()["job_id"])
    assert job is not None
    handle_assign(session, job)

    session.expire_all()
    assert session.get(Detection, det_match.id).status == DetectionStatus.confirmed
    assert session.get(Detection, det_false_knn.id).status == DetectionStatus.unassigned
    assert session.get(Detection, det_false_knn.id).character_tag_id is None
    assert (
        session.execute(
            select(ImageTag).where(ImageTag.image_id == img_false_knn.id, ImageTag.tag_id == tag.id)
        ).scalar_one_or_none()
        is None
    )
    # WD14 false positive tag was removed (deleted, not permanently rejected).
    assert (
        session.execute(
            select(ImageTag).where(
                ImageTag.image_id == img_false_wd14.id, ImageTag.tag_id == tag.id
            )
        ).scalar_one_or_none()
        is None
    )
    # Manually verified image stays intact.
    assert session.get(Detection, det_manual.id).status == DetectionStatus.confirmed
    assert (
        session.execute(
            select(ImageTag).where(ImageTag.image_id == img_manual.id, ImageTag.tag_id == tag.id)
        )
        .scalar_one()
        .status
        == TagStatus.confirmed
    )
    # Unassigned pool image matching the master landed in Suggestions; other-verified was skipped.
    assert session.get(Detection, det_pool.id).status == DetectionStatus.suggested
    assert session.get(Detection, det_pool.id).character_tag_id == tag.id

    sug_page = client.get(f"/api/characters/{tag.id}/images?verified=suggested").json()
    assert sug_page["total"] == 1
    assert sug_page["items"][0]["image"]["id"] == img_pool.id
    assert sug_page["items"][0]["suggested"] is True
    assert client.get(f"/api/characters/{tag.id}").json()["suggested"] == 1

    # Accepting the suggestion confirms it and removes it from Suggestions.
    acc = client.post(
        f"/api/characters/{tag.id}/images/suggestions/accept",
        json={"image_ids": [img_pool.id]},
    )
    assert acc.status_code == 200, acc.text
    assert acc.json()["accepted"] == 1
    assert acc.json()["job_id"] is not None
    assert client.get(f"/api/characters/{tag.id}/images?verified=suggested").json()["total"] == 0
    session.expire_all()
    assert session.get(Detection, det_pool.id).status == DetectionStatus.confirmed

    # Verifying an unverified picture also queues a suggestion search.
    ver = client.post(f"/api/characters/{tag.id}/images/verify", json={"image_ids": [img_match.id]})
    assert ver.status_code == 200, ver.text
    assert ver.json()["verified"] == 1
    assert ver.json()["job_id"] is not None


def test_detection_master_toggle_and_clear_on_undo(client, session):
    tag = get_tag(session, "patchouli", TagCategory.character)
    cluster = Cluster(state=ClusterState.named, named_tag_id=tag.id, size=1)
    session.add(cluster)
    session.flush()
    img = make_image(session, 9401)
    det = _add_det(session, img, _unit_vec(30), tag_id=tag.id, cluster_id=cluster.id)
    recompute_centroid(session, cluster.id)

    r = client.post(f"/api/detections/{det.id}/master", json={"is_master": True, "rerun": True})
    assert r.status_code == 200, r.text
    assert r.json()["detection"]["is_master"] is True
    assert r.json()["job_id"] is not None

    # Undoing the detection must clear is_master.
    r2 = client.post(f"/api/detections/{det.id}/decision", json={"action": "undo"})
    assert r2.status_code == 200
    assert r2.json()["detection"]["is_master"] is False
    assert r2.json()["detection"]["status"] == "unassigned"
