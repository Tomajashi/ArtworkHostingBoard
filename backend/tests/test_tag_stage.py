"""New pictures are read once: the tag stage also finds the people in them."""

from __future__ import annotations

import weakref

import numpy as np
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
    real = handlers.open_image
    monkeypatch.setattr(handlers, "open_image", lambda p: reads.append(p.name) or real(p))

    job = queue.claim(session, types=[JobType.tag])
    session.commit()
    handlers.handle_tag(session, job)
    session.commit()

    image = session.execute(select(Image)).scalar_one()
    assert image.tag_model == "fake-tagger" and image.detect_model == "fake-detector"
    found = session.execute(select(Detection).where(Detection.image_id == image.id)).scalars().all()
    assert len(found) == 1 and found[0].embedding is not None
    assert reads == ["one.png"]  # one read and decode of the file for both stages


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


class PreparingTagger(ColourTagger):
    """Like WD14, it shrinks each picture to its model input as soon as it is read."""

    def preprocess(self, img):
        return np.asarray(img.resize((16, 16)))

    def run(self, images):
        return super().run([PILImage.fromarray(a) for a in images])


def test_a_batch_never_holds_all_its_pictures_decoded(session, library, monkeypatch):
    """Artworks are often 35 MP (~100 MB decoded): a batch keeps only a few in memory."""
    folder = library / "big"
    folder.mkdir(parents=True)
    for n in range(10):
        PILImage.new("RGB", (160, 120), (220, 40 + 5 * n, 40)).save(folder / f"{n}.png")
    scan_mod.scan(session)
    session.commit()

    monkeypatch.setattr(handlers, "get_tagger", lambda: PreparingTagger())
    monkeypatch.setattr(handlers, "get_detector", lambda: ColourDetector())
    monkeypatch.setattr(handlers, "get_embedder", lambda: ColourEmbedder())
    alive, most = [0], [0]

    def forget(_ref):
        alive[0] -= 1

    real = handlers.to_rgb

    def tracked(img):
        pil = real(img)
        alive[0] += 1
        most[0] = max(most[0], alive[0])
        refs.append(weakref.ref(pil, forget))
        return pil

    refs: list = []
    monkeypatch.setattr(handlers, "to_rgb", tracked)

    job = queue.claim(session, types=[JobType.tag])
    session.commit()
    handlers.handle_tag(session, job)
    session.commit()

    assert len(refs) == 10  # every picture was read once, in one batch
    assert most[0] <= handlers.READ_AHEAD + 1
    assert session.execute(select(Image).where(Image.tag_model.is_(None))).first() is None
    assert len(session.execute(select(Detection)).scalars().all()) == 10
