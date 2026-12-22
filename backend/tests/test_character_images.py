"""The character page's picture grid: list a character's pictures, move or remove them."""

from __future__ import annotations

import datetime as dt

from sqlalchemy import select

from app.enums import ClusterState, DetectionStatus, TagCategory, TagSource, TagStatus
from app.models import Cluster, Detection, ImageTag
from app.pipeline.tags import get_tag, sync_character_tags
from tests.test_characters import detection, ids_for, make_image


def named_character(session, who: str, count: int, start: int):
    """A named character with `count` pictures, one confirmed crop each, all in one cluster."""
    tag = get_tag(session, who, TagCategory.character)
    cluster = Cluster(state=ClusterState.named, named_tag_id=tag.id, size=count)
    session.add(cluster)
    session.flush()
    images = []
    for n in range(count):
        image = make_image(session, start + n)
        detection(
            session,
            image,
            who,
            status=DetectionStatus.confirmed,
            character_tag_id=tag.id,
            cluster_id=cluster.id,
            source=TagSource.cluster,
            confidence=1.0,
        )
        sync_character_tags(session, image.id)
        images.append(image)
    session.commit()
    return tag, cluster, images


def link(session, image_id: int, tag_id: int) -> ImageTag | None:
    return session.execute(
        select(ImageTag).where(ImageTag.image_id == image_id, ImageTag.tag_id == tag_id)
    ).scalar_one_or_none()


def test_the_character_page_lists_its_pictures_newest_first(client, session):
    alice, _cluster, images = named_character(session, "alice", 3, 100)
    wd14_only = make_image(session, 200)  # tagged by WD14, no person found
    session.add(
        ImageTag(
            image_id=wd14_only.id,
            tag_id=alice.id,
            source=TagSource.wd14,
            status=TagStatus.confirmed,
            confidence=0.9,
        )
    )
    images[0].trashed_at = dt.datetime.now(dt.UTC)  # in the NAS trash: not shown
    session.commit()

    body = client.get(f"/api/characters/{alice.id}/images?limit=2").json()
    assert body["total"] == 3
    assert [i["image"]["id"] for i in body["items"]] == [wd14_only.id, images[2].id]
    assert body["items"][0]["source"] == "wd14" and body["items"][0]["people"] == 0
    assert body["items"][1]["people"] == 1
    rest = client.get(f"/api/characters/{alice.id}/images?limit=2&offset=2").json()
    assert [i["image"]["id"] for i in rest["items"]] == [images[1].id]
    assert client.get("/api/characters/999999/images").status_code == 404


def test_moving_a_picture_gives_it_and_its_crop_to_the_other_character(client, session):
    alice, alice_cluster, images = named_character(session, "alice", 3, 300)
    bob, bob_cluster, _ = named_character(session, "bob", 2, 400)
    picture = images[0]

    r = client.post(
        f"/api/characters/{alice.id}/images/move", json={"image_ids": [picture.id], "tag": bob.id}
    )
    assert r.status_code == 200, r.text
    assert r.json() == {"moved": 1, "to": {"id": bob.id, "name": "bob"}}

    session.expire_all()
    assert link(session, picture.id, alice.id).status == TagStatus.rejected  # remembered
    assert link(session, picture.id, bob.id).status == TagStatus.confirmed
    crop = session.execute(select(Detection).where(Detection.image_id == picture.id)).scalar_one()
    assert crop.character_tag_id == bob.id and crop.status == DetectionStatus.confirmed
    assert crop.cluster_id == bob_cluster.id and crop.source == TagSource.manual
    assert session.get(Cluster, alice_cluster.id).size == 2  # centroids follow
    assert session.get(Cluster, bob_cluster.id).size == 3
    assert picture.id not in ids_for(session, "character:alice")
    assert picture.id in ids_for(session, "character:bob")
    assert client.get(f"/api/characters/{alice.id}/images").json()["total"] == 2


def test_removing_a_picture_sends_its_crop_back_to_the_pool(client, session):
    alice, alice_cluster, images = named_character(session, "alice", 2, 500)
    picture = images[1]

    r = client.post(f"/api/characters/{alice.id}/images/move", json={"image_ids": [picture.id]})
    assert r.json() == {"moved": 1, "to": None}

    session.expire_all()
    assert link(session, picture.id, alice.id).status == TagStatus.rejected
    crop = session.execute(select(Detection).where(Detection.image_id == picture.id)).scalar_one()
    assert crop.status == DetectionStatus.unassigned and crop.cluster_id is None
    assert crop.character_tag_id is None
    assert session.get(Cluster, alice_cluster.id).size == 1
    sync_character_tags(session, picture.id)  # nothing puts it back
    assert link(session, picture.id, alice.id).status == TagStatus.rejected


def test_several_pictures_go_to_a_new_character_by_name(client, session):
    alice, _cluster, images = named_character(session, "alice", 3, 600)
    stranger = make_image(session, 700)  # not alice's: left alone
    session.commit()

    r = client.post(
        f"/api/characters/{alice.id}/images/move",
        json={"image_ids": [images[0].id, images[2].id, stranger.id], "name": "Dana"},
    )
    assert r.json()["moved"] == 2 and r.json()["to"]["name"] == "dana"

    session.expire_all()
    dana = r.json()["to"]["id"]
    assert ids_for(session, "character:dana") == {images[0].id, images[2].id}
    assert ids_for(session, "character:alice") == {images[1].id}
    assert link(session, stranger.id, alice.id) is None  # no "not alice" note on a stranger
    named = session.execute(select(Cluster).where(Cluster.named_tag_id == dana)).scalars().all()
    assert len(named) == 1 and named[0].size == 2

    same = client.post(
        f"/api/characters/{alice.id}/images/move",
        json={"image_ids": [images[1].id], "tag": alice.id},
    )
    assert same.status_code == 400


def test_character_images_filter_by_verified_and_sort_by_confidence(client, session):
    alice = get_tag(session, "alice", TagCategory.character)
    cluster = Cluster(state=ClusterState.named, named_tag_id=alice.id, size=3)
    session.add(cluster)
    session.flush()

    manual_tag_img = make_image(session, 801)
    session.add(
        ImageTag(
            image_id=manual_tag_img.id,
            tag_id=alice.id,
            source=TagSource.manual,
            status=TagStatus.confirmed,
            confidence=1.0,
        )
    )

    manual_det_img = make_image(session, 802)
    detection(
        session,
        manual_det_img,
        "alice",
        status=DetectionStatus.confirmed,
        character_tag_id=alice.id,
        cluster_id=cluster.id,
        source=TagSource.manual,
        confidence=1.0,
    )
    sync_character_tags(session, manual_det_img.id)

    knn_high_img = make_image(session, 803)
    detection(
        session,
        knn_high_img,
        "alice",
        status=DetectionStatus.confirmed,
        character_tag_id=alice.id,
        cluster_id=cluster.id,
        source=TagSource.knn,
        confidence=0.92,
    )
    sync_character_tags(session, knn_high_img.id)

    wd14_mid_img = make_image(session, 804)
    session.add(
        ImageTag(
            image_id=wd14_mid_img.id,
            tag_id=alice.id,
            source=TagSource.wd14,
            status=TagStatus.confirmed,
            confidence=0.75,
        )
    )

    # Legacy knn row where ImageTag.confidence was 1.0 but Detection.confidence holds the real score
    knn_low_img = make_image(session, 805)
    detection(
        session,
        knn_low_img,
        "alice",
        status=DetectionStatus.confirmed,
        character_tag_id=alice.id,
        cluster_id=cluster.id,
        source=TagSource.knn,
        confidence=0.61,
    )
    session.add(
        ImageTag(
            image_id=knn_low_img.id,
            tag_id=alice.id,
            source=TagSource.knn,
            status=TagStatus.confirmed,
            confidence=1.0,
        )
    )
    session.commit()

    verified_only = client.get(f"/api/characters/{alice.id}/images?verified=verified").json()
    assert verified_only["total"] == 2
    assert {i["image"]["id"] for i in verified_only["items"]} == {
        manual_tag_img.id,
        manual_det_img.id,
    }
    assert all(i["verified"] is True and i["confidence"] == 1.0 for i in verified_only["items"])

    unverified_only = client.get(f"/api/characters/{alice.id}/images?verified=unverified").json()
    assert unverified_only["total"] == 3
    assert {i["image"]["id"] for i in unverified_only["items"]} == {
        knn_high_img.id,
        wd14_mid_img.id,
        knn_low_img.id,
    }
    assert all(i["verified"] is False for i in unverified_only["items"])

    asc = client.get(
        f"/api/characters/{alice.id}/images?verified=unverified&sort=confidence_asc"
    ).json()
    assert [i["image"]["id"] for i in asc["items"]] == [
        knn_low_img.id,
        wd14_mid_img.id,
        knn_high_img.id,
    ]
    assert [i["confidence"] for i in asc["items"]] == [0.61, 0.75, 0.92]

    desc = client.get(f"/api/characters/{alice.id}/images?sort=confidence_desc").json()
    assert [i["image"]["id"] for i in desc["items"]] == [
        manual_det_img.id,
        manual_tag_img.id,
        knn_high_img.id,
        wd14_mid_img.id,
        knn_low_img.id,
    ]

    oldest = client.get(f"/api/characters/{alice.id}/images?sort=oldest").json()
    assert [i["image"]["id"] for i in oldest["items"]] == [
        manual_tag_img.id,
        manual_det_img.id,
        knn_high_img.id,
        wd14_mid_img.id,
        knn_low_img.id,
    ]

    assert client.get(f"/api/characters/{alice.id}/images?verified=bogus").status_code == 400
    assert client.get(f"/api/characters/{alice.id}/images?sort=bogus").status_code == 400


def test_verify_character_images_and_accept_decision(client, session):
    alice, cluster, images = named_character(session, "alice", 2, 900)
    suggested_img = make_image(session, 910)
    sug_det = detection(
        session,
        suggested_img,
        "alice",
        status=DetectionStatus.suggested,
        character_tag_id=alice.id,
        cluster_id=cluster.id,
        source=TagSource.knn,
        confidence=0.77,
    )
    sync_character_tags(session, suggested_img.id)
    session.commit()

    # Initially both cluster images are unverified
    before = client.get(f"/api/characters/{alice.id}/images?verified=unverified").json()
    assert before["total"] == 2

    # Manually verify one picture directly
    r = client.post(f"/api/characters/{alice.id}/images/verify", json={"image_ids": [images[0].id]})
    assert r.status_code == 200, r.text
    assert r.json() == {"verified": 1}

    # Accept the suggested detection via review decision: also counts as manually verified
    acc = client.post(f"/api/detections/{sug_det.id}/decision", json={"action": "accept"})
    assert acc.status_code == 200, acc.text

    verified = client.get(f"/api/characters/{alice.id}/images?verified=verified").json()
    assert {i["image"]["id"] for i in verified["items"]} == {images[0].id, suggested_img.id}
    unverified = client.get(f"/api/characters/{alice.id}/images?verified=unverified").json()
    assert [i["image"]["id"] for i in unverified["items"]] == [images[1].id]


def test_prune_missing_character_tags_respects_manual_and_detection_state(client, session):
    alice = get_tag(session, "alice", TagCategory.character)
    bob = get_tag(session, "bob", TagCategory.character)
    now = dt.datetime.now(dt.UTC)

    # 1. Detected image with 0 people + WD14 tag -> should be pruned (no_people)
    scenery = make_image(session, 1001)
    scenery.detected_at = now
    session.add(
        ImageTag(
            image_id=scenery.id,
            tag_id=bob.id,
            source=TagSource.wd14,
            status=TagStatus.confirmed,
            confidence=0.8,
        )
    )

    # 2. Detected image with 1 confirmed person (alice) + false WD14 tag (bob) -> bob pruned
    solo_alice = make_image(session, 1002)
    solo_alice.detected_at = now
    detection(
        session,
        solo_alice,
        "alice",
        status=DetectionStatus.confirmed,
        character_tag_id=alice.id,
        source=TagSource.cluster,
        confidence=1.0,
    )
    sync_character_tags(session, solo_alice.id)
    session.add(
        ImageTag(
            image_id=solo_alice.id,
            tag_id=bob.id,
            source=TagSource.wd14,
            status=TagStatus.confirmed,
            confidence=0.72,
        )
    )

    # 3. Manually verified character tag on a 0-people image -> NEVER pruned
    manual_img = make_image(session, 1003)
    manual_img.detected_at = now
    session.add(
        ImageTag(
            image_id=manual_img.id,
            tag_id=bob.id,
            source=TagSource.manual,
            status=TagStatus.confirmed,
            confidence=1.0,
        )
    )

    # 4. Undetected image (detected_at is None) -> NEVER pruned
    pending_img = make_image(session, 1004)
    pending_img.detected_at = None
    session.add(
        ImageTag(
            image_id=pending_img.id,
            tag_id=bob.id,
            source=TagSource.wd14,
            status=TagStatus.confirmed,
            confidence=0.7,
        )
    )

    # 5. Unassigned person + WD14 tag -> kept in safe mode, pruned when include_unassigned=True
    unassigned_img = make_image(session, 1005)
    unassigned_img.detected_at = now
    detection(
        session,
        unassigned_img,
        "carol",
        status=DetectionStatus.unassigned,
        character_tag_id=None,
    )
    session.add(
        ImageTag(
            image_id=unassigned_img.id,
            tag_id=bob.id,
            source=TagSource.wd14,
            status=TagStatus.confirmed,
            confidence=0.68,
        )
    )
    session.commit()

    # Dry run (safe mode): previews scenery + solo_alice without modifying DB
    preview = client.post("/api/characters/prune-missing", json={"dry_run": True}).json()
    assert preview["dry_run"] is True
    assert preview["tags_removed"] == 2
    assert preview["images_affected"] == 2
    assert preview["reasons"]["no_people"] == 1
    assert preview["reasons"]["other_characters_only"] == 1
    assert link(session, scenery.id, bob.id).status == TagStatus.confirmed

    # Apply safe mode
    applied = client.post("/api/characters/prune-missing", json={"dry_run": False}).json()
    assert applied["tags_removed"] == 2
    session.expire_all()
    assert link(session, scenery.id, bob.id).status == TagStatus.rejected
    assert link(session, solo_alice.id, bob.id).status == TagStatus.rejected
    assert link(session, solo_alice.id, alice.id).status == TagStatus.confirmed
    assert link(session, manual_img.id, bob.id).status == TagStatus.confirmed
    assert link(session, pending_img.id, bob.id).status == TagStatus.confirmed
    assert link(session, unassigned_img.id, bob.id).status == TagStatus.confirmed

    # Strict mode (include_unassigned=True) prunes unassigned_img too, keeps manual & undetected
    strict = client.post(
        "/api/characters/prune-missing", json={"dry_run": False, "include_unassigned": True}
    ).json()
    assert strict["tags_removed"] == 1
    assert strict["reasons"]["no_matching_detection"] == 1
    session.expire_all()
    assert link(session, unassigned_img.id, bob.id).status == TagStatus.rejected
    assert link(session, manual_img.id, bob.id).status == TagStatus.confirmed
    assert link(session, pending_img.id, bob.id).status == TagStatus.confirmed
