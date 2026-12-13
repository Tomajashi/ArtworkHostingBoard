"""The character workflow (spec section 6) end to end, on a labelled synthetic fixture.

Embeddings are synthetic 768-d vectors: one random direction per character plus small
noise, so cosine clustering separates them the way CCIP separates real characters. The
fallback (cosine) embedder is used, which is what runs when no CCIP model is installed.
"""

from __future__ import annotations

import datetime as dt

import numpy as np
import pytest
from sqlalchemy import select

from app.enums import ClusterState, DetectionStatus, TagCategory, TagSource, TagStatus
from app.ml.assign import apply_cluster_name, assign_pending, refresh_weak_label
from app.ml.cluster import merge_by_weak_label, run_clustering
from app.ml.embed import FallbackEmbedder
from app.models import Cluster, Detection, Image, ImagePath, ImageScore, ImageTag, Tag
from app.pipeline.tags import get_tag, reject_tag, sync_character_tags
from app.search.query import parse_query, search_statement

RNG = np.random.default_rng(7)
BASES = {name: RNG.normal(size=768) for name in ("alice", "bob", "carol")}


def vec(name: str, noise: float = 0.05) -> list[float]:
    v = BASES[name] + RNG.normal(scale=noise * np.linalg.norm(BASES[name]) / 28, size=768)
    return [float(x) for x in v / np.linalg.norm(v)]


def make_image(session, n: int) -> Image:
    img = Image(sha256=f"sha-{n}", width=100, height=100, format="png", file_mtime=float(n))
    session.add(img)
    session.flush()
    session.add(ImagePath(image_id=img.id, path=f"/library/{n}.png"))
    session.flush()
    return img


def detection(session, image: Image, who: str, noise: float = 0.05, **kw) -> Detection:
    d = Detection(
        image_id=image.id,
        x=0.1,
        y=0.1,
        w=0.5,
        h=0.8,
        detector="test",
        detector_score=0.9,
        embedding=vec(who, noise),
        embed_model="fallback-hist768",
        **kw,
    )
    session.add(d)
    session.flush()
    return d


@pytest.fixture
def library(session):
    """6 alice, 5 bob, 4 carol solo images + 2 multi-character images (alice+bob)."""
    truth: dict[int, str] = {}
    n = 0
    for who, count in (("alice", 6), ("bob", 5), ("carol", 4)):
        for _ in range(count):
            n += 1
            img = make_image(session, n)
            truth[detection(session, img, who).id] = who
    for _ in range(2):
        n += 1
        img = make_image(session, n)
        truth[detection(session, img, "alice").id] = "alice"
        truth[detection(session, img, "bob").id] = "bob"
    session.commit()
    return truth


def ids_for(session, query: str) -> set[int]:
    return {r.id for r in session.execute(search_statement(session, parse_query(query))).scalars()}


def test_clustering_is_pure_on_the_fixture(session, library):
    stats = run_clustering(session, FallbackEmbedder())
    assert stats.clusters == 3
    for cluster in session.execute(select(Cluster)).scalars():
        members = session.execute(
            select(Detection.id).where(Detection.cluster_id == cluster.id)
        ).scalars()
        names = {library[d] for d in members}
        assert len(names) == 1, f"cluster {cluster.id} mixes {names}"


def test_naming_a_cluster_tags_every_member_image(session, library):
    run_clustering(session, FallbackEmbedder())
    alice_det = next(d for d, who in library.items() if who == "alice")
    cluster = session.get(Cluster, session.get(Detection, alice_det).cluster_id)
    tag = get_tag(session, "Alice Liddell", TagCategory.character)
    confirmed = apply_cluster_name(session, cluster, tag)
    session.commit()

    assert tag.name == "alice_liddell"  # canonical Danbooru-style spelling
    assert confirmed == 8  # 6 solo + 2 group shots
    assert cluster.state == ClusterState.named
    statuses = set(
        session.execute(
            select(Detection.status).where(Detection.cluster_id == cluster.id)
        ).scalars()
    )
    assert statuses == {DetectionStatus.confirmed}
    assert len(ids_for(session, "character:alice_liddell")) == 8
    # multi-character images: every detection is assigned independently
    assert len(ids_for(session, "characters:>=1")) == 8


def test_human_decisions_survive_reclustering_and_assignment(session, library):
    run_clustering(session, FallbackEmbedder())
    first = session.get(Detection, next(iter(library)))
    cluster = session.get(Cluster, first.cluster_id)
    apply_cluster_name(session, cluster, get_tag(session, "alice", TagCategory.character))
    rejected = session.execute(
        select(Detection).where(Detection.cluster_id == cluster.id).limit(1)
    ).scalar_one()
    rejected.status = DetectionStatus.rejected
    rejected.character_tag_id = None
    sync_character_tags(session, rejected.image_id)
    session.commit()

    run_clustering(session, FallbackEmbedder())
    assign_pending(session, FallbackEmbedder())
    session.refresh(rejected)
    assert rejected.status == DetectionStatus.rejected
    assert rejected.character_tag_id is None


def test_new_images_are_matched_to_named_characters(session, library):
    run_clustering(session, FallbackEmbedder())
    for cluster in session.execute(select(Cluster)).scalars().all():
        member = session.execute(
            select(Detection.id).where(Detection.cluster_id == cluster.id).limit(1)
        ).scalar_one()
        apply_cluster_name(
            session, cluster, get_tag(session, library[member], TagCategory.character)
        )
    session.commit()

    fresh = make_image(session, 999)
    new = detection(session, fresh, "carol", noise=0.08)
    session.commit()
    assign_pending(session, FallbackEmbedder())
    session.refresh(new)
    assert new.status in (DetectionStatus.confirmed, DetectionStatus.suggested)
    assert new.source == TagSource.knn
    assert session.get(Tag, new.character_tag_id).name == "carol"
    if new.status == DetectionStatus.confirmed:
        assert fresh.id in ids_for(session, "carol")


def test_rejecting_a_character_tag_on_an_image_sticks(session, library):
    run_clustering(session, FallbackEmbedder())
    det = session.get(Detection, next(d for d, who in library.items() if who == "bob"))
    cluster = session.get(Cluster, det.cluster_id)
    tag = get_tag(session, "bob", TagCategory.character)
    apply_cluster_name(session, cluster, tag)
    session.commit()
    assert det.image_id in ids_for(session, "bob")

    reject_tag(session, det.image_id, tag.id)
    sync_character_tags(session, det.image_id)
    session.commit()
    assert det.image_id not in ids_for(session, "bob")

    # neither re-assignment nor re-naming may put it back
    assign_pending(session, FallbackEmbedder())
    apply_cluster_name(session, cluster, tag)
    session.commit()
    assert det.image_id not in ids_for(session, "bob")
    row = session.execute(
        select(ImageTag).where(ImageTag.image_id == det.image_id, ImageTag.tag_id == tag.id)
    ).scalar_one()
    assert row.status == TagStatus.rejected


def test_sync_does_not_clash_with_an_existing_wd14_tag(session):
    img = make_image(session, 1)
    tag = get_tag(session, "rem_(re:zero)", TagCategory.character)
    session.add(
        ImageTag(
            image_id=img.id,
            tag_id=tag.id,
            source=TagSource.wd14,
            status=TagStatus.confirmed,
            confidence=0.9,
        )
    )
    d = detection(session, img, "alice")
    d.character_tag_id = tag.id
    d.status = DetectionStatus.confirmed
    session.flush()
    sync_character_tags(session, img.id)  # used to raise a unique-constraint error
    session.commit()
    assert session.get(Tag, tag.series_tag_id).name == "re:zero"


def test_suggested_detections_stay_out_of_search(session):
    img = make_image(session, 1)
    tag = get_tag(session, "alice", TagCategory.character)
    d = detection(session, img, "alice")
    d.character_tag_id = tag.id
    d.status = DetectionStatus.suggested
    session.flush()
    sync_character_tags(session, img.id)
    session.commit()
    row = session.execute(select(ImageTag).where(ImageTag.image_id == img.id)).scalar_one()
    assert row.status == TagStatus.suggested
    assert not ids_for(session, "alice")


def test_weak_labels_need_a_solo_confident_image(session):
    solo = make_image(session, 1)
    group = make_image(session, 2)
    for img in (solo, group):
        session.add(
            ImageScore(
                image_id=img.id,
                model="wd",
                general={"solo": 0.95},
                character={"alice_(wonderland)": 0.93},
                rating={},
            )
        )
    solo_det = detection(session, solo, "alice")
    group_a = detection(session, group, "alice")
    detection(session, group, "bob")
    session.flush()
    refresh_weak_label(session, solo.id)
    refresh_weak_label(session, group.id)
    assert solo_det.weak_label == "alice_(wonderland)"
    assert group_a.weak_label is None


def test_clusters_sharing_a_weak_label_are_merged(session):
    for n in range(6):
        img = make_image(session, n)
        detection(session, img, "alice", weak_label="alice")
    session.commit()
    a = Cluster(state=ClusterState.new, size=3)
    b = Cluster(state=ClusterState.new, size=3)
    session.add_all([a, b])
    session.flush()
    dets = session.execute(select(Detection).order_by(Detection.id)).scalars().all()
    for i, d in enumerate(dets):
        d.cluster_id = a.id if i < 3 else b.id
    session.commit()

    assert merge_by_weak_label(session) == 1
    remaining = session.execute(select(Cluster)).scalars().all()
    assert len(remaining) == 1 and remaining[0].size == 6
    assert remaining[0].suggested_name == "alice"
    assert remaining[0].state == ClusterState.new  # merged, but never auto-named


def test_inbox_api_name_merge_split_ignore(client, session, library):
    run_clustering(session, FallbackEmbedder())
    session.commit()
    clusters = client.get("/api/clusters?state=new").json()["items"]
    assert len(clusters) == 3 and clusters[0]["samples"]

    big, second, third = clusters
    r = client.post(f"/api/clusters/{big['id']}/name", json={"name": "Alice", "series": "Wonder"})
    assert r.status_code == 200 and r.json()["confirmed"] == big["size"]
    assert len(client.get("/api/search?q=character:alice").json()["items"]) == big["image_count"]
    assert client.get("/api/search?q=series:wonder").json()["total"] == big["image_count"]

    # merge the second cluster into the named one: its images become "alice" too
    r = client.post(f"/api/clusters/{second['id']}/merge?into={big['id']}")
    assert r.status_code == 200
    assert client.get("/api/search?q=alice").json()["total"] >= big["image_count"]

    # split one crop out as a false detection
    detail = client.get(f"/api/clusters/{big['id']}").json()
    victim = detail["detections"][0]["id"]
    r = client.post(
        f"/api/clusters/{big['id']}/split", json={"detection_ids": [victim], "action": "reject"}
    )
    assert r.status_code == 200 and r.json()["moved"] == 1
    assert client.get(f"/api/images/{detail['detections'][0]['image_id']}").status_code == 200

    # ignore the last one
    r = client.post(f"/api/clusters/{third['id']}/ignore")
    assert r.json()["cluster"]["state"] == "ignored"
    states = set(
        session.execute(
            select(Detection.status).where(Detection.cluster_id == third["id"])
        ).scalars()
    )
    assert states == {DetectionStatus.ignored}

    # spot check and character listing
    chars = client.get("/api/characters").json()["items"]
    alice = next(c for c in chars if c["name"] == "alice")
    sample = client.get(f"/api/characters/{alice['id']}/spot-check?n=5&seed=1").json()
    assert len(sample["items"]) == 5


def test_manual_box_and_reassign_from_the_overlay(client, session):
    img = make_image(session, 1)
    session.commit()
    r = client.post(
        f"/api/images/{img.id}/detections",
        json={"x": 0.1, "y": 0.1, "w": 0.3, "h": 0.5, "name": "Zed"},
    )
    assert r.status_code == 201
    det_id = r.json()["detection"]["id"]
    assert client.get("/api/search?q=character:zed").json()["total"] == 1

    r = client.post(f"/api/detections/{det_id}/decision", json={"action": "accept", "name": "Yan"})
    assert r.json()["detection"]["character"] == "yan"
    assert client.get("/api/search?q=character:zed").json()["total"] == 0
    assert client.get("/api/search?q=character:yan").json()["total"] == 1


def test_review_queue_lists_hints_and_cluster_per_suggestion(client, session):
    """The "needs review" list: top 5 character hints per image, best first, one cluster."""
    cluster = Cluster(size=2, state=ClusterState.new)
    session.add(cluster)
    session.flush()
    images = [make_image(session, 900 + n) for n in range(2)]
    for n, image in enumerate(images):
        detection(
            session,
            image,
            "alice",
            status=DetectionStatus.suggested,
            confidence=0.5 + n / 10,
            cluster_id=cluster.id,
        )
    for rank in range(6):  # six character tags on the first image, only five come back
        tag = get_tag(session, f"char_{rank}", TagCategory.character)
        session.add(
            ImageTag(
                image_id=images[0].id,
                tag_id=tag.id,
                source=TagSource.wd14,
                status=TagStatus.confirmed,
                confidence=0.9 - rank / 10,
            )
        )
    rejected = get_tag(session, "char_rejected", TagCategory.character)
    session.add(
        ImageTag(
            image_id=images[1].id,
            tag_id=rejected.id,
            source=TagSource.wd14,
            status=TagStatus.rejected,
            confidence=0.99,
        )
    )
    session.commit()

    body = client.get("/api/inbox?status=review&limit=60").json()
    assert body["total"] == 2
    first, second = body["items"]  # least confident first
    assert first["image"]["id"] == images[0].id and first["image"]["path"].endswith("900.png")
    assert [c["name"] for c in first["candidates"]] == [f"char_{r}" for r in range(5)]
    assert second["candidates"] == []  # rejected tags are no hint
    assert first["cluster"]["id"] == second["cluster"]["id"] == cluster.id
    assert first["cluster"]["image_count"] == 2


def test_review_queue_skips_pictures_in_the_trash(client, session):
    """Deleting a picture from "needs review" takes its cards away until it is restored."""
    kept, trashed = (make_image(session, 950 + n) for n in range(2))
    for image in (kept, trashed):
        detection(session, image, "alice", status=DetectionStatus.suggested, confidence=0.6)
    trashed.trashed_at = dt.datetime.now(dt.UTC)
    session.commit()

    body = client.get("/api/inbox?status=review&limit=60").json()
    assert body["total"] == 1
    assert [i["image"]["id"] for i in body["items"]] == [kept.id]

    trashed.trashed_at = None  # restored from the trash
    session.commit()
    assert client.get("/api/inbox?status=review&limit=60").json()["total"] == 2


def _name_all_clusters(session, library) -> None:
    run_clustering(session, FallbackEmbedder())
    for cluster in session.execute(select(Cluster)).scalars().all():
        member = session.execute(
            select(Detection.id).where(Detection.cluster_id == cluster.id).limit(1)
        ).scalar_one()
        apply_cluster_name(
            session, cluster, get_tag(session, library[member], TagCategory.character)
        )
    session.commit()


def test_recheck_needs_a_named_character(client):
    response = client.post("/api/inbox/recheck")
    assert response.status_code == 409 and "Name a character first" in response.json()["detail"]


def test_recheck_rematches_stale_suggestions_against_the_characters_now(
    client, session, library, monkeypatch
):
    from app.enums import JobStatus, JobType
    from app.models import Job
    from app.pipeline import queue
    from app.tasks import handlers

    _name_all_clusters(session, library)
    # a suggestion made when only bob was known: the crop is really alice
    stale = detection(
        session,
        make_image(session, 500),
        "alice",
        status=DetectionStatus.suggested,
        character_tag_id=get_tag(session, "bob", TagCategory.character).id,
        confidence=0.51,
    )
    session.commit()

    body = client.post("/api/inbox/recheck").json()
    assert body["suggested"] == 1
    job = session.get(Job, body["job_id"])
    assert job.type == JobType.assign and job.priority == 30

    monkeypatch.setattr(handlers, "get_embedder", lambda: FallbackEmbedder())
    claimed = queue.claim(session, [JobType.assign])
    assert claimed is not None and claimed.id == job.id
    handlers.handle_assign(session, claimed)
    session.refresh(stale)
    assert session.get(Tag, stale.character_tag_id).name == "alice"
    assert stale.status in (DetectionStatus.confirmed, DetectionStatus.suggested)
    assert session.get(Job, job.id).status == JobStatus.done


def test_recheck_runs_a_waiting_assignment_now_instead_of_queueing_another(
    client, session, library
):
    from app.enums import JobType
    from app.models import Job
    from app.pipeline import queue

    _name_all_clusters(session, library)
    later = dt.datetime.now(dt.UTC) + dt.timedelta(minutes=5)
    waiting = queue.enqueue(
        session, JobType.assign, {"reason": "new detections"}, dedupe_key="assign",
        priority=60, run_after=later,
    )  # fmt: skip
    session.commit()
    body = client.post("/api/inbox/recheck").json()
    assert body["job_id"] == waiting.id
    session.expire_all()
    assert session.query(Job).filter(Job.type == JobType.assign).count() == 1
    job = session.get(Job, waiting.id)
    assert job.priority == 30
    assert job.run_after.replace(tzinfo=dt.UTC) <= dt.datetime.now(dt.UTC)


def test_patch_detection_rejects_nan_and_invalid_values(client, session):
    img = make_image(session, 701)
    session.commit()
    det = detection(session, img, "alice")
    session.commit()
    for bad in ({"x": "nan"}, {"y": "inf"}, {"w": 0}, {"x": -0.1}):
        assert client.patch(f"/api/detections/{det.id}", json=bad).status_code == 422, bad
    assert (
        client.patch(
            f"/api/detections/{det.id}",
            content=b'{"y": NaN}',
            headers={"content-type": "application/json"},
        ).status_code
        == 422
    )
    assert client.patch(f"/api/detections/{det.id}", json={"x": 0.2, "w": 0.3}).status_code == 200


def test_unassigned_inbox_count_matches_items_filter(client, session):
    img = make_image(session, 702)
    session.commit()
    cluster = Cluster(size=1, state=ClusterState.new)
    session.add(cluster)
    session.flush()
    # One with embedding + no cluster (shown), one without embedding, one already clustered
    session.add_all(
        [
            Detection(
                image_id=img.id,
                x=0.1,
                y=0.1,
                w=0.2,
                h=0.2,
                status=DetectionStatus.unassigned,
                embedding=[0.1] * 768,
                cluster_id=None,
            ),
            Detection(
                image_id=img.id,
                x=0.3,
                y=0.1,
                w=0.2,
                h=0.2,
                status=DetectionStatus.unassigned,
                embedding=None,
                cluster_id=None,
            ),
            Detection(
                image_id=img.id,
                x=0.5,
                y=0.1,
                w=0.2,
                h=0.2,
                status=DetectionStatus.unassigned,
                embedding=[0.1] * 768,
                cluster_id=cluster.id,
            ),
        ]
    )
    session.commit()
    body = client.get("/api/inbox?status=unassigned").json()
    assert body["total"] == 1
    assert len(body["items"]) == 1
