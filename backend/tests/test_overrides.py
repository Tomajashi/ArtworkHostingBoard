"""Runtime settings overrides: validation, persistence and reset."""

from __future__ import annotations

import pytest

from app import overrides
from app.db import SessionLocal
from app.models import SettingKV
from app.settings import settings


def test_defaults_are_captured_before_any_override():
    assert set(overrides.DEFAULTS) == set(overrides.RUNTIME_KEYS)
    assert overrides.DEFAULTS["general_threshold"] == pytest.approx(settings.general_threshold)


def test_coerce_numeric_bounds_and_rounding():
    assert overrides.coerce("general_threshold", "0.4") == pytest.approx(0.4)
    assert overrides.coerce("detector_max_crops", 12.6) == 13
    with pytest.raises(ValueError):
        overrides.coerce("general_threshold", 5)
    with pytest.raises(ValueError):
        overrides.coerce("general_threshold", -0.1)
    with pytest.raises(ValueError):
        overrides.coerce("general_threshold", "abc")
    with pytest.raises(ValueError):
        overrides.coerce("not_a_setting", 1)


def test_coerce_choices_are_case_insensitive():
    assert overrides.coerce("cluster_method", "DBSCAN") == "dbscan"
    with pytest.raises(ValueError):
        overrides.coerce("cluster_method", "kmeans")


def test_coerce_booleans():
    assert overrides.coerce("safe_mode_default", "true") is True
    assert overrides.coerce("safe_mode_default", "off") is False
    assert overrides.coerce("safe_mode_default", True) is True
    with pytest.raises(ValueError):
        overrides.coerce("safe_mode_default", "maybe")


def test_set_overrides_persists_and_applies(session):
    applied, rejected = overrides.set_overrides(
        session, {"general_threshold": 0.42, "safe_mode_default": True, "bogus": 1}
    )
    assert applied == {"general_threshold": 0.42, "safe_mode_default": True}
    assert "bogus" in rejected
    assert settings.general_threshold == pytest.approx(0.42)
    assert settings.safe_mode_default is True

    assert session.get(SettingKV, "general_threshold").value == "0.42"
    assert session.get(SettingKV, "safe_mode_default").value == "true"


def test_overrides_survive_a_new_session(session):
    overrides.set_overrides(session, {"cluster_min_size": 7})

    other = SessionLocal()
    try:
        assert overrides.load_overrides(other) == {"cluster_min_size": 7}
    finally:
        other.close()


def test_bad_stored_values_are_ignored(session):
    session.add(SettingKV(key="general_threshold", value="nope"))
    session.add(SettingKV(key="inbox_min_size", value="9999"))
    session.commit()

    assert overrides.load_overrides(session) == {}
    assert overrides.apply_overrides(session) == {}


def test_clear_override(session):
    overrides.set_overrides(session, {"general_threshold": 0.9})
    assert overrides.clear_override(session, "general_threshold") is True
    assert overrides.clear_override(session, "general_threshold") is False
    assert overrides.load_overrides(session) == {}


def test_current_values_exposes_every_runtime_key():
    values = overrides.current_values()
    assert set(values) == set(overrides.RUNTIME_KEYS)
    assert all(isinstance(key, str) for key in values)


def test_coerce_rejects_nan_and_inf():
    for bad in ("nan", "NaN", "inf", "-inf", float("nan"), float("inf")):
        with pytest.raises(ValueError):
            overrides.coerce("general_threshold", bad)
        with pytest.raises(ValueError):
            overrides.coerce("detector_max_crops", bad)


def test_apply_overrides_restores_default_after_clear(session):
    default = overrides.DEFAULTS["general_threshold"]
    overrides.set_overrides(session, {"general_threshold": 0.77})
    assert settings.general_threshold == pytest.approx(0.77)
    assert overrides.clear_override(session, "general_threshold") is True
    # Simulate a second process whose settings object only sees DB deletion via apply_overrides.
    settings.general_threshold = 0.77
    overrides.apply_overrides(session)
    assert settings.general_threshold == pytest.approx(default)
