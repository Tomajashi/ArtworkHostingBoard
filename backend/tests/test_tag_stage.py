"""New pictures are read once: the tag stage also finds the people in them."""

from __future__ import annotations

from PIL import Image as PILImage
from sqlalchemy import select

from app.enums import JobType
from app.models import Detection, Image, Job
from app.pipeline import queue
from app.pipeline import scan as scan_mod
from app.tasks import handlers
from tests.test_videos import ColourDetector, ColourEmbedder, ColourTagger


def test_a_new_picture_is_read_once_for_tags_and_people(session, library, monkeypatch):
    path = library / "red" / "one.png"
    path.parent.mkdir(parents=True)
    PILImage.new("RGB", (160, 120), (220, 40, 40)).save(path)  # the fakes see one person
    scan_mod.scan(session)
    session.commit()
    jobs = session.execute(select(Job.type)).scalars().all()
    assert jobs == [JobType.tag]  # no separate detect job any more

    monkeypatch.setattr(handlers, "get_tagger", lambda: ColourTagger())
    monkeypatch.setattr(handlers, "get_detector", lambda: ColourDetector())
    monkeypatch.setattr(handlers, "get_embedder", lambda: ColourEmbedder())
    reads = []
    real = handlers.open_source
    monkeypatch.setattr(
        handlers, "open_source", lambda image: reads.append(image.id) or real(image)
    )

    job = queue.claim(session, types=[JobType.tag])
    session.commit()
    handlers.handle_tag(session, job)
    session.commit()

    image = session.execute(select(Image)).scalar_one()
    assert image.tag_model == "fake-tagger" and image.detect_model == "fake-detector"
    found = session.execute(select(Detection).where(Detection.image_id == image.id)).scalars().all()
    assert len(found) == 1 and found[0].embedding is not None
    assert reads == [image.id]  # one read and decode of the file for both stages


def test_a_bad_picture_fails_only_its_own_job(session, library, monkeypatch):
    good = library / "b" / "good.png"
    good.parent.mkdir(parents=True)
    PILImage.new("RGB", (160, 120), (220, 40, 40)).save(good)
    bad = library / "b" / "bad.png"
    PILImage.new("RGB", (160, 120), (40, 200, 60)).save(bad)
    scan_mod.scan(session)
    session.commit()
    bad.write_bytes(b"not a png any more")  # broken after the scan

    monkeypatch.setattr(handlers, "get_tagger", lambda: ColourTagger())
    monkeypatch.setattr(handlers, "get_detector", lambda: ColourDetector())
    monkeypatch.setattr(handlers, "get_embedder", lambda: ColourEmbedder())
    job = queue.claim(session, types=[JobType.tag])
    session.commit()
    handlers.handle_tag(session, job)
    session.commit()

    states = {
        session.get(Image, j.payload["image_id"]).paths[0].path.rsplit("/", 1)[-1]: j.status.value
        for j in session.execute(select(Job)).scalars()
    }
    assert states["good.png"] == "done"
    assert states["bad.png"] in ("pending", "failed")  # retried later, the batch went on
