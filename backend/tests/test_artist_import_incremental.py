"""After a scan the artist import opens only new images, not the whole library again."""

from __future__ import annotations

from app.pipeline import artist_rules
from app.pipeline import scan as scan_mod


def _opened(monkeypatch) -> list[int]:
    seen: list[int] = []
    real = artist_rules.import_image

    def spy(session, image, rules, result):
        seen.append(image.id)
        return real(session, image, rules, result)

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
