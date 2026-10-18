"""Booru query grammar: tokenizer, parser, and the SQL it compiles to."""

from __future__ import annotations

import pytest

from app.enums import TagCategory, TagSource, TagStatus
from app.models import Image, ImagePath, ImageTag, PathFlag, Tag, TagAlias
from app.search.query import (
    OrGroup,
    QueryError,
    decode_cursor,
    encode_cursor,
    library_prefix,
    parse_query,
    rating_ceiling,
    search_statement,
    tokenize,
)


def test_tokenize_keeps_parens_separate():
    assert tokenize("a -(b or c)") == ["a", "-", "(", "b", "or", "c", ")"]
    assert tokenize("") == []


def test_plain_terms_are_tags():
    parsed = parse_query("1girl scenery")
    assert [t.value for t in parsed.terms] == ["1girl", "scenery"]
    assert all(t.field is None and not t.negated for t in parsed.terms)


def test_negation_two_spellings():
    parsed = parse_query("-blush not:hat")
    assert [t.negated for t in parsed.terms] == [True, True]
    assert parsed.terms[1].value == "hat"


def test_or_group():
    parsed = parse_query("a or b c")
    assert len(parsed.terms) == 2
    group = parsed.terms[0]
    assert [t.value for t in group.terms] == ["a", "b"]
    assert parsed.terms[1].value == "c"


def test_negated_group_negates_the_whole_group():
    parsed = parse_query("-(a or b)")
    group = parsed.terms[0]
    assert isinstance(group, OrGroup)
    assert group.negated
    assert not any(t.negated for t in group.terms)


def test_negated_group_excludes_either_member(session):
    a = _image(session, "a.png")
    b = _image(session, "b.png")
    c = _image(session, "c.png")
    one, two = _tag(session, "one"), _tag(session, "two")
    _link(session, a, one)
    _link(session, b, two)

    ids = {
        row.id
        for row in session.execute(
            search_statement(session, parse_query("-(one or two)"))
        ).scalars()
    }
    assert ids == {c.id}


def test_unbalanced_parens_rejected():
    with pytest.raises(QueryError):
        parse_query("(a or b")
    with pytest.raises(QueryError):
        parse_query("a or b)")
    with pytest.raises(QueryError):
        parse_query("()")
    with pytest.raises(QueryError):
        parse_query("a -")


def test_unknown_field_becomes_a_literal_tag():
    parsed = parse_query("foo:bar")
    assert parsed.terms[0].field is None
    assert parsed.terms[0].value == "foo_bar"
    assert parsed.warnings


def test_sort_and_seed_are_extracted():
    parsed = parse_query("sort:random seed:42 cat")
    assert parsed.sort == "random"
    assert parsed.seed == 42
    assert len(parsed.terms) == 1


def test_bad_seed_rejected():
    with pytest.raises(QueryError):
        parse_query("seed:abc")


def test_comparators_parsed_for_numeric_fields():
    parsed = parse_query("width:>1000 size:>=500x500 date:<2024-01-01")
    ops = {t.field: t.op for t in parsed.terms}
    assert ops == {"width": ">", "size": ">=", "date": "<"}


def test_rating_ceiling_is_cumulative():
    assert rating_ceiling("general") == ("general",)
    assert rating_ceiling("sensitive") == ("general", "sensitive")
    assert len(rating_ceiling("explicit")) == 4


# --------------------------------------------------------------------------- compiled SQL


def _image(
    session,
    path: str,
    *,
    phash_int: int = 7,
    width: int = 800,
    height: int = 600,
    mtime: float = 1.0,
) -> Image:
    img = Image(
        sha256=f"{path}-sha",
        phash_int=phash_int,
        width=width,
        height=height,
        format="PNG",
        size_bytes=1024,
        file_mtime=mtime,
    )
    session.add(img)
    session.flush()
    session.add(
        ImagePath(image_id=img.id, path=library_prefix(path), mtime=mtime, flag=PathFlag.ok)
    )
    session.flush()
    return img


def _tag(session, name: str, category: TagCategory = TagCategory.general) -> Tag:
    tag = Tag(name=name, category=category)
    session.add(tag)
    session.flush()
    return tag


def _link(session, image: Image, tag: Tag, status: TagStatus = TagStatus.confirmed):
    session.add(
        ImageTag(
            image_id=image.id,
            tag_id=tag.id,
            source=TagSource.manual,
            status=status,
            confidence=1.0,
        )
    )
    session.flush()


def test_tag_filter_matches_only_linked_images(session):
    a = _image(session, "a.png")
    b = _image(session, "b.png")
    tag = _tag(session, "1girl")
    _link(session, a, tag)

    ids = [
        row.id for row in session.execute(search_statement(session, parse_query("1girl"))).scalars()
    ]
    assert ids == [a.id]
    assert b.id not in ids


def test_negated_tag_excludes(session):
    a = _image(session, "a.png")
    b = _image(session, "b.png")
    tag = _tag(session, "blush")
    _link(session, a, tag)

    ids = [
        row.id
        for row in session.execute(search_statement(session, parse_query("-blush"))).scalars()
    ]
    assert ids == [b.id]


def test_or_group_is_a_union(session):
    a = _image(session, "a.png")
    b = _image(session, "b.png")
    one, two = _tag(session, "one"), _tag(session, "two")
    _link(session, a, one)
    _link(session, b, two)

    ids = {
        row.id
        for row in session.execute(search_statement(session, parse_query("one or two"))).scalars()
    }
    assert ids == {a.id, b.id}


def test_unknown_tag_matches_nothing_and_warns(session):
    _image(session, "a.png")
    parsed = parse_query("nope")
    assert not list(session.execute(search_statement(session, parsed)).scalars())
    assert parsed.warnings


def test_alias_resolves_to_the_canonical_tag(session):
    img = _image(session, "a.png")
    tag = _tag(session, "long_hair")
    session.add(TagAlias(tag_id=tag.id, alias="longhair"))
    session.flush()
    _link(session, img, tag)

    ids = [
        row.id
        for row in session.execute(search_statement(session, parse_query("longhair"))).scalars()
    ]
    assert ids == [img.id]


def test_numeric_and_path_filters(session):
    small = _image(session, "small.png", width=500)
    big = _image(session, "folder/big.png", width=2000)

    ids = {
        row.id
        for row in session.execute(search_statement(session, parse_query("width:>1000"))).scalars()
    }
    assert ids == {big.id}

    ids = {
        row.id
        for row in session.execute(
            search_statement(session, parse_query("folder:folder/"))
        ).scalars()
    }
    assert ids == {big.id}
    assert small.id not in ids


def test_cursor_roundtrip():
    img = Image(id=12)
    parsed = parse_query("sort:id cat")
    cursor = encode_cursor(img, 12, parsed)
    state = decode_cursor(cursor)
    assert state and state["id"] == 12 and state["v"] == 12 and state["s"] == "id"


def test_cursor_pages_the_id_sort(session):
    first = _image(session, "a.png")
    second = _image(session, "b.png")
    parsed = parse_query("sort:id")
    page1 = session.execute(search_statement(session, parsed)).all()
    last_image, last_key = page1[-1]
    page2 = list(
        session.execute(
            search_statement(session, parsed, encode_cursor(last_image, last_key, parsed))
        ).scalars()
    )
    assert [row[0].id for row in page1] == [first.id, second.id]
    assert page2 == []


@pytest.mark.parametrize("sort", ["newest", "oldest", "size", "added", "name", "random"])
def test_keyset_pages_never_repeat_or_skip(session, sort):
    """Every sort pages by (value, id); equal sort values must not lose rows."""
    made = [_image(session, f"p/{n:02d}.png", mtime=float(n // 3)) for n in range(25)]
    parsed = parse_query(f"sort:{sort}")
    seen: list[int] = []
    cursor = None
    for _page in range(10):
        stmt = search_statement(session, parsed, cursor).limit(7)
        rows = session.execute(stmt).all()
        if not rows:
            break
        seen += [row[0].id for row in rows]
        cursor = encode_cursor(rows[-1][0], rows[-1][1], parsed)
    assert sorted(seen) == sorted(img.id for img in made)
    assert len(seen) == len(set(seen))


def test_rating_safe_alias_and_date_filter(session):
    old = _image(session, "old.png", mtime=1_500_000_000)  # 2017
    new = _image(session, "new.png", mtime=1_700_000_000)  # 2023
    new.rating = "explicit"
    session.flush()
    ids = {
        r.id
        for r in session.execute(search_statement(session, parse_query("rating:safe"))).scalars()
    }
    assert ids == {old.id}
    ids = {
        r.id
        for r in session.execute(
            search_statement(session, parse_query("date:>2020-01-01"))
        ).scalars()
    }
    assert ids == {new.id}
    ids = {
        r.id for r in session.execute(search_statement(session, parse_query("date:2017"))).scalars()
    }
    assert ids == {old.id}


def test_implications_follow_booru_direction(session):
    from app.models import TagImplication

    rem_img = _image(session, "rem.png")
    other = _image(session, "other.png")
    rem = _tag(session, "rem", TagCategory.character)
    maid = _tag(session, "maid")
    session.add(TagImplication(tag_id=rem.id, implied_tag_id=maid.id))
    _link(session, rem_img, rem)
    _link(session, other, maid)
    session.flush()
    # rem -> maid: searching "maid" finds rem images too; searching "rem" does not find maids
    maid_ids = {
        r.id for r in session.execute(search_statement(session, parse_query("maid"))).scalars()
    }
    rem_ids = {
        r.id for r in session.execute(search_statement(session, parse_query("rem"))).scalars()
    }
    assert maid_ids == {rem_img.id, other.id}
    assert rem_ids == {rem_img.id}


def test_suggested_and_rejected_links_do_not_match(session):
    a = _image(session, "a.png")
    b = _image(session, "b.png")
    tag = _tag(session, "smile")
    _link(session, a, tag, TagStatus.suggested)
    _link(session, b, tag, TagStatus.rejected)
    assert not list(session.execute(search_statement(session, parse_query("smile"))).scalars())


def test_same_name_in_two_categories_does_not_crash(session):
    img = _image(session, "a.png")
    general = _tag(session, "dual")
    _tag(session, "dual", TagCategory.custom)
    _link(session, img, general)
    ids = [r.id for r in session.execute(search_statement(session, parse_query("dual"))).scalars()]
    assert ids == [img.id]
