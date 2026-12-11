"""Plain-language reason codes from eGeMAPS deviations (PROJECT_GUIDE.md Section 3.6).

HUMAN-OWNED MODULE. Every line is reviewed by the safety owner.

Input: standardised deviations (z-scores) of named eGeMAPS features from the CALLER'S OWN
baseline (features/baseline.py), e.g. {"<pitch-variability feature>": +2.4, ...}.
Output: the top-k largest deviations as short phrases such as
"pitch variance up, speech rate down, pauses up".

What a reason code is and is not: it describes the INPUTS (which interpretable acoustic
features moved most relative to this caller's baseline). It is NOT an explanation of the
network's full internal reasoning. Say this in the report and the demo.

Design choices:
- Only features listed in config (`reason_codes.features`: feature name -> plain label) can
  ever appear, so the wording shown to agents is fixed and reviewed in advance.
- Labels are restricted to lowercase letters, spaces and ()/- (no digits), so nothing like
  an identifier or phone number can travel through a label into the UI or audit log.
- Never raises on bad deviations: non-numeric, bool, NaN/Inf values are skipped.
- Deterministic: ties are broken by label, then feature name.
- One phrase per label: if two features share a label, only the larger deviation is kept.
"""

from __future__ import annotations

import math
import numbers
import re
from dataclasses import dataclass
from typing import Any, Literal, Mapping, Sequence

LABEL_PATTERN: re.Pattern[str] = re.compile(r"^[a-z][a-z ()/\-]{0,39}$")
NO_NOTABLE_CHANGE: str = "no notable change from caller baseline"


class ReasonCodeConfigError(ValueError):
    """configs/safety.yaml `reason_codes` is incomplete or invalid."""


def _check_label(label: Any) -> str:
    """Return ``label`` if it is a safe plain-language label, else raise."""
    if not isinstance(label, str) or not LABEL_PATTERN.match(label):
        raise ReasonCodeConfigError(
            f"reason label {label!r} must be 1-40 chars of lowercase letters, spaces or ()/- (no digits)"
        )
    return label


@dataclass(frozen=True)
class ReasonCode:
    """One reason: a feature that moved, its plain label, direction and deviation.

    Attributes:
        feature: eGeMAPS feature name (machine name; not shown to the agent).
        label: Plain-language label, e.g. "pitch variance".
        direction: "up" if the deviation is positive, else "down".
        z: Standardised deviation from the caller's own baseline.
    """

    feature: str
    label: str
    direction: Literal["up", "down"]
    z: float

    def __post_init__(self) -> None:
        """Validate the label and direction."""
        _check_label(self.label)
        if self.direction not in ("up", "down"):
            raise ValueError("direction must be 'up' or 'down'")

    @property
    def text(self) -> str:
        """Phrase shown to the agent, e.g. 'pitch variance up'."""
        return f"{self.label} {self.direction}"


@dataclass(frozen=True)
class ReasonCodeConfig:
    """Validated reason-code settings.

    Attributes:
        features: eGeMAPS feature name -> plain-language label.
        top_k: Maximum number of reasons returned.
        min_abs_z: Only deviations with |z| >= this are reported.
    """

    features: Mapping[str, str]
    top_k: int
    min_abs_z: float

    def __post_init__(self) -> None:
        """Validate all fields; raise ReasonCodeConfigError on the first problem."""
        if not isinstance(self.features, Mapping) or not self.features:
            raise ReasonCodeConfigError("features must be a non-empty mapping of feature -> label")
        for feature, label in self.features.items():
            if not isinstance(feature, str) or not feature:
                raise ReasonCodeConfigError("feature names must be non-empty strings")
            _check_label(label)
        if isinstance(self.top_k, bool) or not isinstance(self.top_k, int) or self.top_k < 1:
            raise ReasonCodeConfigError("top_k must be an integer >= 1")
        z = _finite(self.min_abs_z)
        if z is None or z < 0:
            raise ReasonCodeConfigError("min_abs_z must be a finite number >= 0")

    @classmethod
    def from_dict(cls, cfg: Mapping[str, Any]) -> ReasonCodeConfig:
        """Build from the parsed configs/safety.yaml (its `reason_codes` block)."""
        section = cfg.get("reason_codes") or {}
        if not isinstance(section, Mapping):
            raise ReasonCodeConfigError("safety.yaml: 'reason_codes' must be a mapping")
        values = {}
        for key in ("features", "top_k", "min_abs_z"):
            if section.get(key) is None:
                raise ReasonCodeConfigError(
                    f"safety.yaml: reason_codes.{key} is null. The safety owner must set it."
                )
            values[key] = section[key]
        return cls(features=dict(values["features"]), top_k=values["top_k"], min_abs_z=values["min_abs_z"])


def _finite(x: Any) -> float | None:
    """Return ``x`` as a finite float, or None (bools, non-numbers, NaN, Inf, overflow)."""
    if isinstance(x, bool) or not isinstance(x, numbers.Real):
        return None
    try:
        value = float(x)
    except (OverflowError, ValueError, TypeError):
        return None
    return value if math.isfinite(value) else None


def top_reasons(deviations: Any, cfg: ReasonCodeConfig) -> tuple[ReasonCode, ...]:
    """Return up to ``cfg.top_k`` reasons, largest |deviation| first. Never raises.

    Args:
        deviations: feature name -> standardised deviation from the caller's baseline.
            Unknown features and invalid values are ignored; a non-mapping gives no reasons.
        cfg: Validated reason-code settings.
    """
    if not isinstance(deviations, Mapping):
        return ()
    candidates: list[ReasonCode] = []
    for feature, label in cfg.features.items():
        z = _finite(deviations.get(feature))
        if z is None or abs(z) < cfg.min_abs_z or z == 0.0:
            continue
        candidates.append(ReasonCode(feature, label, "up" if z > 0 else "down", z))
    candidates.sort(key=lambda r: (-abs(r.z), r.label, r.feature))
    chosen: list[ReasonCode] = []
    seen_labels: set[str] = set()
    for reason in candidates:
        if reason.label in seen_labels:
            continue
        seen_labels.add(reason.label)
        chosen.append(reason)
        if len(chosen) == cfg.top_k:
            break
    return tuple(chosen)


def format_reasons(reasons: Sequence[ReasonCode]) -> str:
    """Join reasons into one line, e.g. 'pitch variance up, speech rate down, pauses up'."""
    return ", ".join(r.text for r in reasons) if reasons else NO_NOTABLE_CHANGE
