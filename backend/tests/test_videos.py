"""Videos: a second library root, scanned, thumbnailed, searchable and served for playback."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
from sqlalchemy import select

from app.enums import PathFlag
from app.models import Image, ImagePath
from app.pipeline import scan as scan_mod
from app.pipeline import thumbs
from app.pipeline.video import frame_at, quick_hash, sample_frames
from app.settings import settings

COLOURS = [(220, 40, 40), (40, 200, 60), (50, 80, 230), (240, 220, 40)]


def write_video(
    path: Path, *, seconds: int = 4, fps: int = 8, size=(160, 120), colours=COLOURS, codec="mpeg4"
):
    """A small clip: one solid colour per second (both encoders ship with PyAV)."""
    import av
    import numpy as np

    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), "w") as out:
        stream = out.add_stream(codec, rate=fps)
        stream.width, stream.height = size
        stream.pix_fmt = "yuv420p"
        stream.gop_size = fps  # a keyframe every second, like real encodes
        for i in range(seconds * fps):
            colour = colours[(i // fps) % len(colours)]
            arr = np.zeros((size[1], size[0], 3), dtype=np.uint8)
            arr[:, :] = colour
            arr[size[1] // 3 : size[1] // 2, 10 : 10 + 4 * (i % fps + 1)] = 255  # moves per frame
            frame = av.VideoFrame.from_ndarray(arr, format="rgb24")
            for packet in stream.encode(frame):
                out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)
    return path


@pytest.fixture
def videos():
    root = settings.video_path
    shutil.rmtree(root, ignore_errors=True)
    root.mkdir(parents=True)
    yield root
    shutil.rmtree(root, ignore_errors=True)


@pytest.fixture
def clip(session, library, make_image, videos):
    """One picture in the art library and one clip in the video library, scanned."""
    make_image("art/pic.png", seed=1)
    path = write_video(videos / "season 1" / "ep01.mp4")
    scan_mod.scan(session)
    session.commit()
    row = session.execute(select(ImagePath).where(ImagePath.path == path.as_posix())).scalar_one()
    return path, row.image_id


def test_frames_are_sampled_across_the_video(videos):
    path = write_video(videos / "a.mp4")
    frames = sample_frames(path, 4)
    assert [f.ms // 1000 for f in frames] == [0, 1, 2, 3]  # one per second, all different
    reds = [f.image.getpixel((5, 5))[0] for f in frames]
    assert reds[0] > 180 and reds[2] < 90  # red second, then blue
    exact = frame_at(path, 2125)
    assert exact.getpixel((5, 5))[2] > 180  # blue second


def test_scan_registers_videos_from_the_video_root(session, clip):
    path, image_id = clip
    image = session.get(Image, image_id)
    assert image.media_kind == "video"
    assert image.format == "mp4"
    assert (image.width, image.height) == (160, 120)
    assert 3500 <= image.duration_ms <= 4500
    assert image.sha256 == quick_hash(path)
    assert thumbs.thumb_path(image_id, settings.thumb_size).is_file()  # the grid has a poster
    kinds = set(session.execute(select(Image.media_kind)).scalars())
    assert kinds == {"image", "video"}


def test_a_renamed_video_keeps_its_identity(session, clip, videos):
    path, image_id = clip
    moved = videos / "season 1" / "episode 01.mp4"
    path.rename(moved)
    stats = scan_mod.scan(session)
    session.commit()
    assert stats.moved == 1 and stats.new_images == 0
    rows = dict(session.execute(select(ImagePath.path, ImagePath.flag)).all())
    assert rows[moved.as_posix()] == PathFlag.ok
    assert rows[path.as_posix()] == PathFlag.missing
    assert (
        session.execute(
            select(ImagePath.image_id).where(ImagePath.path == moved.as_posix())
        ).scalar_one()
        == image_id
    )


def test_an_unmounted_video_share_flags_nothing(session, clip, videos):
    _path, image_id = clip
    shutil.rmtree(videos / "season 1")  # the share is mounted but shows up empty
    stats = scan_mod.scan(session)
    session.commit()
    assert any("video share not mounted" in e for e in stats.errors)
    flags = set(
        session.execute(select(ImagePath.flag).where(ImagePath.image_id == image_id)).scalars()
    )
    assert flags == {PathFlag.ok}


def test_search_filters_by_type(client, clip):
    _path, image_id = clip
    every = client.get("/api/search?q=").json()["items"]
    assert {i["media_kind"] for i in every} == {"image", "video"}
    videos = client.get("/api/search?q=type:video").json()["items"]
    assert [v["id"] for v in videos] == [image_id]
    assert 3500 <= videos[0]["duration_ms"] <= 4500
    assert all(
        i["media_kind"] == "image" for i in client.get("/api/search?q=type:image").json()["items"]
    )
    assert client.get("/api/search?q=type:audio").status_code == 400


def test_videos_stream_with_range_requests_and_have_previews(client, clip):
    _path, image_id = clip
    r = client.get(f"/api/images/{image_id}/file", headers={"Range": "bytes=0-99"})
    assert r.status_code == 206 and r.headers["content-type"] == "video/mp4"
    assert len(r.content) == 100  # the browser can seek without downloading everything
    preview = client.get(f"/thumbs/{image_id}/{settings.preview_size}")
    assert preview.status_code == 200 and preview.headers["content-type"] == "image/jpeg"
    detail = client.get(f"/api/images/{image_id}?exif=true").json()
    assert detail["media_kind"] == "video" and detail["exif"] == {}


def test_folders_to_index_do_not_hide_videos(client, clip, monkeypatch):
    _path, image_id = clip
    monkeypatch.setattr(settings, "scan_folders", "elsewhere")
    assert [i["id"] for i in client.get("/api/search?q=").json()["items"]] == [image_id]


# ------------------------------------------------------------------- tagging from frames


class ColourTagger:
    """Stands in for WD14: "sees" each frame's dominant colour."""

    key = "fake-tagger"

    def __init__(self):
        self.calls: list[int] = []

    def run(self, images):
        from app.ml.wd14 import TagPrediction

        self.calls.append(len(images))
        out = []
        for img in images:
            r, g, b = img.getpixel((5, 5))[:3]
            pred = TagPrediction(model=self.key, rating={"general": 0.6, "explicit": 0.05})
            if r > 180 and g < 100:  # red second: the character, and a strong general tag
                pred.characters["rem_(re:zero)"] = 0.95
                pred.general["red_theme"] = 0.9
                pred.general["one_frame_only"] = 0.6
            elif g > 150 and r < 100:  # green
                pred.general["red_theme"] = 0.1
            elif b > 180:  # blue: the explicit scene
                pred.general["night"] = 0.8
                pred.rating = {"general": 0.1, "explicit": 0.8}
            else:  # yellow
                pred.general["night"] = 0.5
            out.append(pred)
        return out


def _run_tag_jobs(session, monkeypatch, tagger):
    from app.enums import JobType
    from app.pipeline import queue
    from app.tasks import handlers

    monkeypatch.setattr(handlers, "get_tagger", lambda: tagger)
    job = queue.claim(session, types=[JobType.tag])
    session.commit()
    handlers.handle_tag(session, job)
    session.commit()


def _tag_names(client, image_id) -> set[str]:
    detail = client.get(f"/api/images/{image_id}").json()
    return {t["name"] for group in detail["tags"].values() for t in group}


def test_merging_frames_follows_the_video_rules():
    from app.ml.wd14 import TagPrediction, merge_predictions

    merged = merge_predictions(
        [
            TagPrediction(general={"a": 0.9, "b": 0.6}, characters={"x": 0.9}, rating={"e": 0.1}),
            TagPrediction(general={"a": 0.5}, characters={"x": 0.4, "y": 0.86}, rating={"e": 0.7}),
            TagPrediction(general={"a": 0.1}, rating={"e": 0.2}),
        ]
    )
    assert merged.general == {"a": pytest.approx(0.7), "b": pytest.approx(0.3)}  # mean of best 2
    assert merged.characters == {"x": 0.9, "y": 0.86}  # best frame
    assert merged.rating == {"e": 0.7}  # most explicit frame


def test_videos_are_tagged_from_frames_sampled_across_them(client, session, clip, monkeypatch):
    _path, image_id = clip
    monkeypatch.setattr(settings, "video_sample_frames", 4)
    tagger = ColourTagger()
    _run_tag_jobs(session, monkeypatch, tagger)

    assert sorted(tagger.calls) == [5]  # the picture and 4 video frames in one batch
    names = _tag_names(client, image_id)
    assert "rem_(re:zero)" in names  # seen in one scene: still in the video
    assert {"red_theme", "night"} <= names
    assert "one_frame_only" not in names  # 0.6 in one frame only: (0.6 + 0) / 2 < 0.35
    video = session.get(Image, image_id)
    session.refresh(video)
    assert video.rating == "explicit"  # the blue scene decides, for safe mode
    assert video.tag_model == "fake-tagger" and video.tagged_at is not None
    assert thumbs.thumb_path(image_id, settings.preview_size).is_file()


# ------------------------------------------------------------------- characters in frames


class ColourDetector:
    """Stands in for the person detector: red second 1 person, blue 2, yellow 1, green 0."""

    name = "fake-detector"

    def detect(self, img):
        from app.ml.detect import Box

        r, g, b = img.getpixel((5, 5))[:3]
        left, right = Box(5, 5, 75, 115, 0.9), Box(85, 5, 155, 115, 0.8)
        if r > 180 and g < 100:
            return [left]
        if b > 180:
            return [left, right]
        if r > 180 and g > 180:
            return [right]
        return []


class ColourEmbedder:
    """Stands in for CCIP: the crop's average colour, so same-scene crops match."""

    name = "fake-ccip"

    def embed(self, images):
        import numpy as np

        out = np.zeros((len(images), 768), dtype=np.float32)
        for i, img in enumerate(images):
            r, g, b = img.resize((1, 1)).getpixel((0, 0))[:3]
            out[i, :3] = (r / 255, g / 255, b / 255)
            out[i] /= max(np.linalg.norm(out[i]), 1e-6)
        return out


def _run_detect(session, monkeypatch, image_id, *, force=False):
    from app.enums import JobType
    from app.models import Job
    from app.pipeline import queue
    from app.tasks import handlers

    monkeypatch.setattr(handlers, "get_detector", lambda: ColourDetector())
    monkeypatch.setattr(handlers, "get_embedder", lambda: ColourEmbedder())
    # scans queue no detect job for videos (the tag stage detects); a re-run or backfill does
    job = session.execute(
        select(Job).where(Job.dedupe_key == f"detect:{image_id}")
    ).scalar_one_or_none()
    if job is None or job.status.value != "pending":
        job = queue.enqueue(
            session, JobType.detect, {"image_id": image_id}, dedupe_key=f"detect-test:{image_id}"
        )
        session.commit()
    if force:
        job.payload = {"image_id": image_id, "force": True}
    handlers.handle_detect(session, job)
    session.commit()


def test_people_are_found_in_video_frames(client, session, clip, monkeypatch):
    from app.models import Detection

    _path, image_id = clip
    monkeypatch.setattr(settings, "video_sample_frames", 4)
    _run_detect(session, monkeypatch, image_id)

    found = session.execute(select(Detection).where(Detection.image_id == image_id)).scalars().all()
    by_second = sorted(d.frame_ms // 1000 for d in found)
    assert by_second == [0, 2, 2, 3]  # red: 1, green: none, blue: 2, yellow: 1
    assert all(d.embedding is not None and d.embed_model == "fake-ccip" for d in found)
    assert all(d.weak_label is None for d in found)  # never weak-labelled from a video
    video = session.get(Image, image_id)
    session.refresh(video)
    assert video.person_count == 2  # most people on screen at once
    assert video.has_embedding and video.detect_model == "fake-detector"

    # a crop is cut from the frame its box was found in, even with no cached file
    blue = next(d for d in found if d.frame_ms // 1000 == 2)
    thumbs.drop_crop_cache(int(blue.id))
    r = client.get(f"/thumbs/{image_id}/crop/{blue.id}")
    assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg"
    import io

    from PIL import Image as PILImage

    crop = PILImage.open(io.BytesIO(r.content)).convert("RGB")
    red, _green, blue_channel = crop.getpixel((2, 2))
    assert blue_channel > 150 and red < 120

    # crops of the same scene embed alike, so clustering groups them
    blues = [d for d in found if d.frame_ms // 1000 == 2]
    assert (
        sum(a * b for a, b in zip(blues[0].embedding[:3], blues[1].embedding[:3], strict=True))
        > 0.99
    )


def test_redetecting_a_video_keeps_what_a_human_confirmed(session, clip, monkeypatch):
    from app.enums import DetectionStatus
    from app.models import Detection

    _path, image_id = clip
    monkeypatch.setattr(settings, "video_sample_frames", 4)
    _run_detect(session, monkeypatch, image_id)
    first = (
        session.execute(
            select(Detection).where(Detection.image_id == image_id).order_by(Detection.frame_ms)
        )
        .scalars()
        .first()
    )
    first.status = DetectionStatus.confirmed
    session.commit()

    _run_detect(session, monkeypatch, image_id, force=True)
    found = session.execute(select(Detection).where(Detection.image_id == image_id)).scalars().all()
    assert len(found) == 4  # the confirmed box was not duplicated for its frame
    assert first.id in {d.id for d in found}


def test_reembedding_a_video_decodes_each_detection_frame(session, clip, monkeypatch):
    from app.enums import JobType
    from app.models import Detection
    from app.pipeline import queue
    from app.tasks import handlers

    _path, image_id = clip
    monkeypatch.setattr(settings, "video_sample_frames", 4)
    _run_detect(session, monkeypatch, image_id)
    for d in session.execute(select(Detection).where(Detection.image_id == image_id)).scalars():
        d.embedding = None
    session.commit()
    job = queue.enqueue(session, JobType.embed, {"image_id": image_id}, dedupe_key="embed:test")
    session.commit()
    handlers.handle_embed(session, job)
    session.commit()
    session.expire_all()
    embedded = (
        session.execute(select(Detection.embedding).where(Detection.image_id == image_id))
        .scalars()
        .all()
    )
    assert len(embedded) == 4 and all(e is not None for e in embedded)


# ------------------------------------------------------------------- deleting videos


@pytest.fixture
def deletable(monkeypatch):
    monkeypatch.setattr(settings, "allow_delete", True)


def test_deleting_a_video_takes_its_subtitles_into_the_video_trash(
    client, session, clip, videos, deletable, finish_delete
):
    path, image_id = clip
    folder = path.parent
    (folder / "ep01.en.ass").write_text("[Script Info]")
    (folder / "ep01.nfo").write_text("<episodedetails/>")
    (folder / "ep02.en.ass").write_text("another episode's subtitles")

    r = client.post("/api/images/delete", json={"image_ids": [image_id]})
    assert finish_delete(r)["result"]["trashed_files"] == 1
    trash = videos / settings.trash_dir / "season 1"
    assert sorted(p.name for p in trash.iterdir()) == ["ep01.en.ass", "ep01.mp4", "ep01.nfo"]
    assert sorted(p.name for p in folder.iterdir()) == ["ep02.en.ass"]  # not ep01's
    assert not (settings.library_path / settings.trash_dir).exists()  # stays on its own share

    stats = scan_mod.scan(session)  # the trash folder is never indexed
    session.commit()
    assert stats.new_images == 0

    assert client.post(f"/api/trash/{image_id}/restore").status_code == 200
    assert sorted(p.name for p in folder.iterdir()) == [
        "ep01.en.ass",
        "ep01.mp4",
        "ep01.nfo",
        "ep02.en.ass",
    ]


def test_deleting_a_video_permanently(client, session, clip, videos, deletable, finish_delete):
    path, image_id = clip
    (path.parent / "ep01.srt").write_text("1")
    r = client.post(
        "/api/images/delete", json={"image_ids": [image_id], "permanent": True, "confirm": True}
    )
    result = finish_delete(r)["result"]
    assert result["deleted_files"] == 1 and result["removed_images"] == 1
    assert not path.exists() and not (path.parent / "ep01.srt").exists()
    assert not (videos / settings.trash_dir / "season 1").exists()  # emptied folders pruned
    assert session.get(Image, image_id) is None


def test_a_read_only_video_share_explains_itself(
    client, clip, deletable, monkeypatch, finish_delete
):
    import os

    from app.pipeline import trash

    path, image_id = clip
    real = os.access
    video_root = settings.video_path.resolve()
    monkeypatch.setattr(
        trash.os, "access", lambda p, mode: False if Path(p) == video_root else real(p, mode)
    )
    r = client.post("/api/images/delete", json={"image_ids": [image_id]})
    report = finish_delete(r)
    assert "VIDEO_MODE=rw" in report["result"]["errors"][0]
    assert path.is_file()
    # it could not be deleted, so it is back in the library
    assert client.get(f"/api/images/{image_id}").json()["trashed"] is False


def test_videos_show_their_path_on_my_pc(client, clip, monkeypatch):
    _path, image_id = clip
    monkeypatch.setattr(settings, "nas_host", "192.168.1.20")
    monkeypatch.setattr(settings, "smb_video_share", "media/anime")
    detail = client.get(f"/api/images/{image_id}").json()
    assert detail["paths"][0]["client_path"] == r"\\192.168.1.20\media\anime\season 1\ep01.mp4"
    client.put("/api/settings", json={"values": {"video_client_path": r"V:\anime"}})
    detail = client.get(f"/api/images/{image_id}").json()
    assert detail["paths"][0]["client_path"] == r"V:\anime\season 1\ep01.mp4"
    videos = client.get("/api/library/location").json()["videos"]
    assert videos["client_root"] == r"V:\anime" and videos["client_root_is_default"] is False
    assert videos["enabled"] and videos["count"] == 1


def test_the_tag_stage_also_finds_people_in_videos(client, session, clip, monkeypatch):
    """One decode of the sampled frames serves tagging and people detection."""
    from app.models import Detection, Job
    from app.tasks import handlers

    _path, image_id = clip
    assert (
        session.execute(
            select(Job).where(Job.dedupe_key == f"detect:{image_id}")
        ).scalar_one_or_none()
        is None
    )  # no separate detect job for a new video
    monkeypatch.setattr(settings, "video_sample_frames", 4)
    monkeypatch.setattr(handlers, "get_detector", lambda: ColourDetector())
    monkeypatch.setattr(handlers, "get_embedder", lambda: ColourEmbedder())
    decoded = []
    real = handlers.open_video_frames
    monkeypatch.setattr(
        handlers, "open_video_frames", lambda image: decoded.append(image.id) or real(image)
    )
    _run_tag_jobs(session, monkeypatch, ColourTagger())

    found = session.execute(select(Detection).where(Detection.image_id == image_id)).scalars().all()
    assert sorted(d.frame_ms // 1000 for d in found) == [0, 2, 2, 3]
    video = session.get(Image, image_id)
    session.refresh(video)
    assert video.detect_model == "fake-detector" and video.tag_model == "fake-tagger"
    assert decoded == [image_id]  # the frames were decoded once

    _run_detect(session, monkeypatch, image_id)  # a later detect job has nothing to do
    assert decoded == [image_id]
    assert len(session.execute(select(Detection).where(Detection.image_id == image_id)).all()) == 4
