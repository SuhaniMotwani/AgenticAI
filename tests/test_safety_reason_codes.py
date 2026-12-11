"""Unit tests for src/vaani/safety/reason_codes.py with SYNTHETIC deviations.

HUMAN-OWNED TEST FILE. Do not weaken. Feature names and labels below are test fixtures,
not the real eGeMAPS mapping (that is decided in configs/safety.yaml).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pytest
import yaml

from vaani.safety.reason_codes import (
    NO_NOTABLE_CHANGE,
    ReasonCode,
    ReasonCodeConfig,
    ReasonCodeConfigError,
    format_reasons,
    top_reasons,
)

SAFETY_YAML: Path = Path(__file__).resolve().parents[1] / "configs" / "safety.yaml"

FEATURES: dict[str, str] = {
    "f0_std": "pitch variance",
    "f0_mean": "pitch",
    "rate": "speech rate",
    "pause_len": "pauses",
    "jitter": "jitter",
    "loud": "loudness",
}


def make_cfg(**overrides: Any) -> ReasonCodeConfig:
    return ReasonCodeConfig(**{"features": FEATURES, "top_k": 3, "min_abs_z": 1.0, **overrides})


def test_example_from_the_guide() -> None:
    devs = {"f0_std": 2.5, "rate": -2.0, "pause_len": 1.8, "jitter": 0.4, "loud": -0.2}
    reasons = top_reasons(devs, make_cfg())
    assert format_reasons(reasons) == "pitch variance up, speech rate down, pauses up"


def test_ordered_by_absolute_deviation_and_limited_to_top_k() -> None:
    devs = {"f0_std": 1.5, "rate": -4.0, "pause_len": 2.0, "jitter": 3.0}
    reasons = top_reasons(devs, make_cfg(top_k=2))
    assert [r.label for r in reasons] == ["speech rate", "jitter"]
    assert [r.direction for r in reasons] == ["down", "up"]


def test_min_abs_z_filters_small_deviations() -> None:
    reasons = top_reasons({"f0_std": 0.99, "rate": -1.0}, make_cfg())
    assert [r.text for r in reasons] == ["speech rate down"]


def test_nothing_notable_gives_fixed_phrase() -> None:
    assert top_reasons({"f0_std": 0.1}, make_cfg()) == ()
    assert format_reasons(()) == NO_NOTABLE_CHANGE


def test_unknown_features_are_never_reported() -> None:
    assert top_reasons({"some_other_feature": 9.0}, make_cfg()) == ()


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf, None, "3.0", True, 10**400, [2.0]])
def test_invalid_values_are_skipped_not_raised(bad: Any) -> None:
    reasons = top_reasons({"f0_std": bad, "rate": -2.0}, make_cfg())
    assert [r.text for r in reasons] == ["speech rate down"]


@pytest.mark.parametrize("bad", [None, 3, "f0_std", [("f0_std", 2.0)]])
def test_non_mapping_input_gives_no_reasons(bad: Any) -> None:
    assert top_reasons(bad, make_cfg()) == ()


def test_shared_label_reported_once_with_larger_deviation() -> None:
    cfg = make_cfg(features={"a": "pitch", "b": "pitch", "c": "pauses"})
    reasons = top_reasons({"a": 1.5, "b": -3.0, "c": 2.0}, cfg)
    assert [r.text for r in reasons] == ["pitch down", "pauses up"]
    assert reasons[0].feature == "b"


def test_ties_are_deterministic() -> None:
    devs = {"f0_std": 2.0, "rate": -2.0, "pause_len": 2.0}
    first = top_reasons(devs, make_cfg(top_k=2))
    assert first == top_reasons(dict(reversed(list(devs.items()))), make_cfg(top_k=2))
    assert [r.label for r in first] == ["pauses", "pitch variance"]  # alphabetical on ties


# --- config validation (fail closed) -----------------------------------------------------


@pytest.mark.parametrize(
    "overrides",
    [
        {"features": {}},
        {"features": {"f0": "Pitch"}},  # uppercase
        {"features": {"f0": "caller 9876543210"}},  # digits (identifier-like)
        {"features": {"f0": ""}},
        {"features": {"": "pitch"}},
        {"top_k": 0},
        {"top_k": True},
        {"top_k": 2.5},
        {"min_abs_z": -1.0},
        {"min_abs_z": math.nan},
    ],
)
def test_invalid_config_refuses(overrides: dict[str, Any]) -> None:
    with pytest.raises(ReasonCodeConfigError):
        make_cfg(**overrides)


def test_reason_code_rejects_unsafe_label() -> None:
    with pytest.raises(ReasonCodeConfigError):
        ReasonCode("f0", "phone 555", "up", 2.0)


def test_from_dict_valid_and_null() -> None:
    cfg = ReasonCodeConfig.from_dict({"reason_codes": {"features": FEATURES, "top_k": 3, "min_abs_z": 1}})
    assert cfg.top_k == 3
    with pytest.raises(ReasonCodeConfigError, match="null"):
        ReasonCodeConfig.from_dict({"reason_codes": {"features": FEATURES, "top_k": None, "min_abs_z": 1}})


def test_live_skeleton_config_refuses_while_null() -> None:
    raw = yaml.safe_load(SAFETY_YAML.read_text(encoding="utf-8"))
    if raw["reason_codes"]["features"] is not None:
        pytest.skip("reason codes have been configured")
    with pytest.raises(ReasonCodeConfigError, match="null"):
        ReasonCodeConfig.from_dict(raw)
