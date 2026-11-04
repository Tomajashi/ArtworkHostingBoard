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
