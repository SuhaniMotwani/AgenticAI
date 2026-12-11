"""Structural checks for configs/*.yaml.

These tests only check that each config file exists, parses as YAML, and contains the
top-level sections other modules will rely on. They do NOT check values: the configs are
skeletons whose values are filled in by humans (see PROJECT_GUIDE.md Section 3.7).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

CONFIG_DIR: Path = Path(__file__).resolve().parents[1] / "configs"

# config file name -> top-level keys it must contain
REQUIRED_KEYS: dict[str, set[str]] = {
    "data.yaml": {"seed", "paths", "audio", "datasets", "languages", "splits", "subgroups"},
    "model.yaml": {
        "seed",
        "window",
        "wavlm",
        "egemaps",
        "baselining",
        "fusion",
        "heads",
        "adversaries",
        "distillation",
        "export",
    },
    "train.yaml": {
        "seeds",
        "optim",
        "early_stopping",
        "loss_weights",
        "grl_schedule",
        "contrastive",
        "augmentation",
        "ablation",
        "tiny",
        "checkpoint",
        "calibration",
    },
    "telephony.yaml": {"seed", "sample_rates", "bandpass", "codec", "noise", "apply"},
    "eval.yaml": {"seed", "bootstrap"},
    "safety.yaml": {
        "allowed_actions",
        "operating_point",
        "thresholds",
        "threshold_provenance",
        "caution_relax",
        "handoff",
        "action_policy",
        "smoothing",
        "audio_quality",
        "reason_codes",
        "audit_log",
    },
    "states_mapping.yaml": {
        "target_states",
        "merges",
        "dropped",
        "source_labels",
        "derived_av",
        "distress_proxy",
        "unmapped_policy",
    },
}

SAFETY_STATES: set[str] = {"NORMAL", "CAUTION", "DISTRESS_LATCH", "HANDOFF"}


def load_config(name: str) -> dict[str, Any]:
    """Load one YAML config from ``configs/`` and return it as a dict.

    Args:
        name: File name inside ``configs/``, e.g. ``"data.yaml"``.

    Returns:
        The parsed mapping.

    Raises:
        AssertionError: If the file does not parse to a mapping.
    """
    with (CONFIG_DIR / name).open("r", encoding="utf-8") as fh:
        loaded = yaml.safe_load(fh)
    assert isinstance(loaded, dict), f"{name} must parse to a mapping, got {type(loaded)}"
    return loaded


@pytest.mark.parametrize("name", sorted(REQUIRED_KEYS))
def test_config_exists_and_parses(name: str) -> None:
    """Each config file exists and is valid YAML mapping."""
    assert (CONFIG_DIR / name).is_file(), f"missing configs/{name}"
    load_config(name)


@pytest.mark.parametrize("name", sorted(REQUIRED_KEYS))
def test_config_has_required_sections(name: str) -> None:
    """Each config contains the top-level sections the code will read."""
    missing = REQUIRED_KEYS[name] - set(load_config(name))
    assert not missing, f"configs/{name} is missing top-level keys: {sorted(missing)}"


def test_safety_config_lists_exactly_the_four_states() -> None:
    """allowed_actions is keyed by exactly the four FSM states (no extra, none missing)."""
    allowed = load_config("safety.yaml")["allowed_actions"]
    assert isinstance(allowed, dict)
    assert set(allowed) == SAFETY_STATES
