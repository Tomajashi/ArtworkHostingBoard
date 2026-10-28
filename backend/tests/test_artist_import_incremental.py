"""After a scan the artist import opens only new images, not the whole library again."""

from __future__ import annotations

from app.pipeline import artist_rules
from app.pipeline import scan as scan_mod


def _opened(monkeypatch) -> list[int]:
    seen: list[int] = []
    real = artist_rules.import_image

    def spy(session, image, rules, result, listings=None):
        seen.append(image.id)
        return real(session, image, rules, result, listings)

    monkeypatch.setattr(artist_rules, "import_image", spy)
    return seen


def test_post_scan_import_only_opens_new_images(session, library, make_image, monkeypatch):
    make_image("a/one.png", seed=1)
    make_image("a/two.png", seed=2)
    scan_mod.scan(session)
    session.commit()

    seen = _opened(monkeypatch)
    first = artist_rules.apply_rules(session, new_only=True)  # no mark yet: everything once
    assert first["images"] == 2 and len(seen) == 2

    make_image("b/three.png", seed=3)
    scan_mod.scan(session)
    session.commit()
    seen.clear()
    second = artist_rules.apply_rules(session, new_only=True)
    assert second["images"] == 1 and len(seen) == 1  # only the new one

    seen.clear()
    assert artist_rules.apply_rules(session, new_only=True)["images"] == 0  # nothing new

    seen.clear()
    manual = artist_rules.apply_rules(session)  # "Run import" / rule change: all again
    assert manual["images"] == 3 and len(seen) == 3


def test_a_capped_run_does_not_move_the_mark(session, library, make_image, monkeypatch):
    for i in range(3):
        make_image(f"c/{i}.png", seed=10 + i)
    scan_mod.scan(session)
    session.commit()
    artist_rules.apply_rules(session, limit=1)
    assert artist_rules._watermark(session) == 0  # it did not look at everything
    assert artist_rules.apply_rules(session, new_only=True)["images"] == 3


def test_sidecars_come_from_one_folder_listing(session, library, make_image, monkeypatch):
    """No per-file "does foo.png.json exist?" probes: those scan whole folders on Samba."""
    import json
    import pathlib

    for i in range(3):
        make_image(f"g/pic{i}.png", seed=20 + i)
    (library / "g" / "pic1.png.json").write_text(json.dumps({"user": {"name": "some_artist"}}))
    scan_mod.scan(session)
    session.commit()

    probes = []
    real_is_file = pathlib.Path.is_file
    monkeypatch.setattr(
        pathlib.Path, "is_file", lambda self: probes.append(self.name) or real_is_file(self)
    )
    listed = []
    real_listdir = artist_rules.os.listdir
    monkeypatch.setattr(artist_rules.os, "listdir", lambda d: listed.append(d) or real_listdir(d))
    result = artist_rules.apply_rules(session)
    assert result["sidecars"] == 1
    assert not [p for p in probes if p.endswith(".json")]  # answered from the listing
    assert len(listed) == 1  # one folder, listed once for three images


def test_an_interrupted_import_resumes_where_it_stopped(session, library, make_image, monkeypatch):
    for i in range(5):
        make_image(f"r/{i}.png", seed=40 + i)
    scan_mod.scan(session)
    session.commit()
    ids = sorted(artist_rules.images_without_artists(session))
    calls = 0

    def crash_after_two(session_, image, rules, result, listings=None):
        nonlocal calls
        calls += 1
        if calls > 2:
            raise KeyboardInterrupt  # the worker restarting mid-run
        return None

    monkeypatch.setattr(artist_rules, "import_image", crash_after_two)
    try:
        artist_rules.apply_rules(session, new_only=True, commit_every=2)
    except KeyboardInterrupt:
        session.rollback()
    assert artist_rules._watermark(session) == ids[1]  # progress was saved every 2 images
    monkeypatch.undo()
    assert artist_rules.apply_rules(session, new_only=True)["images"] == 3  # only the rest
