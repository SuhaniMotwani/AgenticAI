"""Source label -> state, derived arousal/valence and proxy distress (P1.3). TRAINING ONLY.

The mapping is DATA, read from configs/states_mapping.yaml (which mirrors docs/DATA.md Section 3);
nothing here chooses a mapping. No inference module imports this file (fresh-process test).

Per row, :func:`apply_mapping` adds (names match src/vaani/models/losses.py ``TARGETS`` and its
``available[target]`` flags, spelled ``<target>_available`` as the contrastive loss's
``state_available``):

- ``state`` (a name from ``target_states``, or EMPTY when the source label is masked);
- ``arousal``, ``valence`` (in [-1, 1]); ``distress`` (0 / 1, or EMPTY when masked);
- ``label_type_state`` = ``"mapped"`` where the row has a state, EMPTY where the state is masked;
- ``label_type_arousal`` = ``label_type_valence`` = ``"derived"``; ``label_type_distress`` = ``"proxy"``;
- ``state_available``, ``arousal_available``, ``valence_available``, ``distress_available`` (bool).

Label honesty: the ``state`` label is a MAPPED ACTED-EMOTION CATEGORY. It is the corpus's acted
emotion (e.g. CREMA-D "FEA", RAVDESS "06") mapped to one of our states by the table in
docs/DATA.md Section 3. It is NOT a human-rated state: no annotator judged these clips as
"stressed", "distressed" and so on. Reports must say so. Arousal/valence are likewise derived
from the category (not rated), and distress is a proxy.

A source label with no mapping entry raises :class:`UnmappedLabelError` naming the label.
No row is dropped or filtered, the ``flags`` column and every other input column are left
unchanged, and intensity is not used. Rows are sorted by ``clip_id``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Mapping

import pandas as pd

TARGETS: tuple[str, ...] = ("arousal", "valence", "state", "distress")  # == vaani.models.losses.TARGETS (tested)
LABEL_TYPES: dict[str, str] = {"arousal": "derived", "valence": "derived", "distress": "proxy"}
# The state is a mapped acted-emotion category, not a human-rated state (see the module docstring).
LABEL_TYPE_STATE = "mapped"
LABEL_TYPE_COLUMNS: tuple[str, ...] = ("label_type_state",) + tuple(f"label_type_{t}" for t in LABEL_TYPES)
AVAILABLE_COLUMNS: tuple[str, ...] = tuple(f"{t}_available" for t in ("state", "arousal", "valence", "distress"))
VALUE_COLUMNS: tuple[str, ...] = ("state", "arousal", "valence", "distress")
LABEL_COLUMNS: tuple[str, ...] = VALUE_COLUMNS + LABEL_TYPE_COLUMNS + AVAILABLE_COLUMNS
DATASET_PREFIX: dict[str, str] = {"crema_d": "cremad", "ravdess": "ravdess"}
ENTRY_KEYS = frozenset({"state", "arousal", "valence", "distress"})
NO_STATE = "no state"


class LabelError(ValueError):
    """The mapping config or the input table violates a rule."""


class UnmappedLabelError(LabelError):
    """A source label in the table has no mapping entry (its name is in the message)."""


@dataclass(frozen=True)
class LabelEntry:
    """One mapping row. ``state`` None = masked state; ``distress`` None = masked distress."""

    state: str | None
    arousal: float
    valence: float
    distress: int | None


@dataclass(frozen=True)
class LabelMapping:
    target_states: tuple[str, ...]
    entries: Mapping[str, LabelEntry]
    uncovered_states: Mapping[str, str]

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any]) -> LabelMapping:
        """Parse and validate a loaded configs/states_mapping.yaml."""
        states = cfg.get("target_states")
        if not isinstance(states, list) or not states or not all(isinstance(s, str) and s for s in states):
            raise LabelError("states_mapping.yaml: target_states must be a non-empty list of names")
        if len(set(states)) != len(states):
            raise LabelError("states_mapping.yaml: target_states has duplicates")
        uncovered = cfg.get("uncovered_states") or {}
        if not isinstance(uncovered, dict):
            raise LabelError("states_mapping.yaml: uncovered_states must be a mapping state -> reason")
        bad_unc = sorted(set(uncovered) - set(states))
        if bad_unc:
            raise LabelError(f"uncovered_states not in target_states: {bad_unc}")
        entries: dict[str, LabelEntry] = {}
        for dataset, block in (cfg.get("source_labels") or {}).items():
            if block is None:
                continue
            prefix = DATASET_PREFIX.get(dataset)
            if prefix is None:
                raise LabelError(f"source_labels.{dataset}: no known id prefix for this dataset")
            for label, raw in block.items():
                if not isinstance(label, str) or not label.startswith(prefix + ":"):
                    raise LabelError(f"source_labels.{dataset}: key {label!r} lacks the prefix '{prefix}:'")
                if label in entries:
                    raise LabelError(f"source label {label!r} is mapped twice")
                entries[label] = _entry(label, raw, states)
        if not entries:
            raise LabelError("states_mapping.yaml: source_labels has no entries")
        targeted = {e.state for e in entries.values() if e.state is not None}
        both = sorted(targeted & set(uncovered))
        if both:
            raise LabelError(f"states listed as uncovered but mapped: {both}")
        neither = [s for s in states if s not in targeted and s not in uncovered]
        if neither:
            raise LabelError(f"target states with no mapping entry that are not listed in uncovered_states: {neither}")
        return cls(tuple(states), MappingProxyType(entries), MappingProxyType(dict(uncovered)))


def _number(label: str, key: str, v: Any) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise LabelError(f"{label}: {key} must be a finite number (got {v!r})")
    if not -1.0 <= v <= 1.0:
        raise LabelError(f"{label}: {key} must lie in [-1, 1] (got {v!r})")
    return float(v)


def _entry(label: str, raw: Any, states: list[str]) -> LabelEntry:
    if not isinstance(raw, dict) or set(raw) != ENTRY_KEYS:
        raise LabelError(f"{label}: entry must have exactly the keys {sorted(ENTRY_KEYS)}")
    state = raw["state"]
    if state is not None and state not in states:
        raise LabelError(f"{label}: state {state!r} is not in target_states")
    distress = raw["distress"]
    if distress is not None and (isinstance(distress, bool) or distress not in (0, 1)):
        raise LabelError(f"{label}: distress must be 0, 1 or null (masked) (got {distress!r})")
    return LabelEntry(state, _number(label, "arousal", raw["arousal"]), _number(label, "valence", raw["valence"]),
                      None if distress is None else int(distress))


def _missing(v: Any) -> bool:
    if v is None:
        return True
    try:
        if pd.isna(v):
            return True
    except (TypeError, ValueError):
        pass
    return isinstance(v, str) and not v.strip()


def apply_mapping(table: pd.DataFrame, mapping: LabelMapping) -> pd.DataFrame:
    """A labelled copy of ``table`` (same rows, sorted by clip_id). Raises on any unmapped label."""
    for col in ("clip_id", "source_label"):
        if col not in table.columns:
            raise LabelError(f"input table has no {col!r} column")
    present = [c for c in LABEL_COLUMNS if c != "state" and c in table.columns]
    if present:
        raise LabelError(f"input table already has label columns {present}; labels are applied once")
    if "state" in table.columns and not table["state"].map(_missing).all():
        raise LabelError("input table already has state values; the state column must be empty (P1.2 output)")
    dup = sorted(set(table["clip_id"][table["clip_id"].duplicated()]))
    if dup:
        raise LabelError(f"clip ids are not unique: {dup[:5]}")
    no_label = [str(c) for c, s in zip(table["clip_id"], table["source_label"]) if _missing(s)]
    if no_label:
        raise UnmappedLabelError(f"{len(no_label)} rows have no source_label (e.g. clip {no_label[0]!r})")
    unmapped = sorted(set(table["source_label"]) - set(mapping.entries))
    if unmapped:
        raise UnmappedLabelError(f"source labels with no mapping entry: {unmapped}")

    out = table.copy()
    entry = [mapping.entries[s] for s in out["source_label"]]
    out["state"] = pd.Series([e.state for e in entry], index=out.index, dtype=object)
    out["arousal"] = pd.Series([e.arousal for e in entry], index=out.index, dtype="float64")
    out["valence"] = pd.Series([e.valence for e in entry], index=out.index, dtype="float64")
    out["distress"] = pd.Series([e.distress for e in entry], index=out.index, dtype="Int64")
    out["label_type_state"] = pd.Series([None if s is None else LABEL_TYPE_STATE for s in out["state"]],
                                        index=out.index, dtype=object)
    for target, kind in LABEL_TYPES.items():
        out[f"label_type_{target}"] = kind
    for target in ("state", "arousal", "valence", "distress"):
        out[f"{target}_available"] = out[target].notna().astype(bool)
    if len(out) != len(table):  # pragma: no cover - guard: no row is ever dropped here
        raise LabelError("row count changed while labelling")
    return out.sort_values("clip_id", kind="mergesort").reset_index(drop=True)


def to_csv_text(labelled: pd.DataFrame) -> str:
    """Deterministic CSV: empty cells for missing values, ``\\n`` line ends."""
    return labelled.to_csv(index=False, na_rep="", lineterminator="\n")


def summary_lines(labelled: pd.DataFrame, mapping: LabelMapping) -> list[str]:
    """Clip counts per state (incl. no state), distress 1/0/masked, uncovered states. No paths."""
    lines = ["clips per state:"]
    counts = labelled["state"].value_counts()
    for s in mapping.target_states:
        lines.append(f"  {s:<12} {int(counts.get(s, 0))}")
    lines.append(f"  {NO_STATE:<12} {int(labelled['state'].isna().sum())}")
    d = labelled["distress"]
    lines.append(f"distress (proxy): 1: {int((d == 1).sum())}, 0: {int((d == 0).sum())}, masked: {int(d.isna().sum())}")
    lines.append("uncovered states (no source data, not mapped): " + ", ".join(mapping.uncovered_states))
    return lines
