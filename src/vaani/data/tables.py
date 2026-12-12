"""Unified metadata table (P1.2). OFFLINE ONLY; never imported by safety/ or streaming/.

One row per clip from the dataset loaders (src/vaani/data/loaders.py), with every loader
column unchanged, plus the ADAPTER columns the matched-text sampler expects
(src/vaani/training/datasets.py: clip_id, speaker, sentence_id, state, split):
- ``speaker``  = copy of ``speaker_id`` (the loader's name is kept; nothing is renamed);
- ``sentence_id`` is the loader's column (already present);
- ``state`` stays EMPTY until the label mapping (P1.3); ``split`` stays EMPTY until the
  speaker-independent splits (P1.4). Neither is guessed here.

Validation (any failure raises :class:`TableError`; nothing is written):
missing/empty ``speaker_id``; duplicate ``clip_id`` across the whole table; a clip, speaker or
sentence id without its dataset prefix; a path that is not relative to the dataset root; a
Race/Ethnicity column. Flagged clips stay in the table with their flags (excluded later by a
documented rule, never silently here).

CSV format (reproducible): rows sorted by ``clip_id``; columns in :data:`TABLE_COLUMNS` order;
missing values are explicit EMPTY cells; ``flags`` joined with ``" | "``; UTF-8, ``\\n`` line ends.
The same data always gives a byte-identical file.
"""

from __future__ import annotations

import math
import re
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Mapping, Sequence

import pandas as pd

from vaani.data.loaders import COLUMNS, CREMAD_KEY, CREMAD_PREFIX, RAVDESS_KEY, RAVDESS_PREFIX, LoadResult

ADAPTER_COLUMNS: tuple[str, ...] = ("speaker", "state", "split")  # sentence_id is already a loader column
TABLE_COLUMNS: tuple[str, ...] = COLUMNS + ADAPTER_COLUMNS
DATASET_PREFIX: dict[str, str] = {CREMAD_KEY: CREMAD_PREFIX, RAVDESS_KEY: RAVDESS_PREFIX}
SUPPORTED: tuple[str, ...] = tuple(DATASET_PREFIX)
FLAG_SEPARATOR = " | "
_FORBIDDEN_COLUMN = re.compile(r"race|ethnic", re.I)


class TableError(ValueError):
    """The table violates a rule; it is not written."""


class TableConfigError(ValueError):
    """configs/data.yaml is not ready (null keys, or an enabled dataset without a loader)."""


# ============================================================================ config
def enabled_datasets(cfg: Mapping[str, Any]) -> list[str]:
    """Dataset keys with ``enabled: true``. An enabled dataset without a loader raises."""
    blocks = cfg.get("datasets") or {}
    on = [k for k, b in blocks.items() if (b or {}).get("enabled") is True]
    unsupported = [k for k in on if k not in SUPPORTED]
    if unsupported:
        raise TableConfigError(f"enabled datasets without a loader: {unsupported} (loaders exist for {list(SUPPORTED)})")
    return [k for k in SUPPORTED if k in on]


def null_keys(cfg: Mapping[str, Any]) -> list[str]:
    """data.yaml keys that must be set before the table can be built (empty list = ready)."""
    blocks = cfg.get("datasets") or {}
    on = [k for k in SUPPORTED if (blocks.get(k) or {}).get("enabled") is True]
    if not on:
        return [f"datasets.{k}.enabled" for k in SUPPORTED if (blocks.get(k) or {}).get("enabled") is None] or [
            "datasets.<key>.enabled (no dataset is enabled)"]
    keys: dict[str, Any] = {"paths.raw_dir": (cfg.get("paths") or {}).get("raw_dir")}
    for d in on:
        b = blocks.get(d) or {}
        keys[f"datasets.{d}.root"] = b.get("root")
        if d == CREMAD_KEY:
            keys[f"datasets.{d}.audio_dir"] = b.get("audio_dir")
            keys[f"datasets.{d}.demographics_csv"] = b.get("demographics_csv")
    return [k for k, v in keys.items() if v is None]


# ============================================================================ adapter + validation
def add_sampler_columns(rows: pd.DataFrame) -> pd.DataFrame:
    """Copy of ``rows`` plus ``speaker`` (= speaker_id) and EMPTY ``state`` / ``split`` (P1.3 / P1.4)."""
    out = rows.copy()
    out["speaker"] = out["speaker_id"]
    out["state"] = pd.Series([None] * len(out), index=out.index, dtype=object)
    out["split"] = pd.Series([None] * len(out), index=out.index, dtype=object)
    return out


def _missing(v: Any) -> bool:
    if v is None:
        return True
    if isinstance(v, float) and math.isnan(v):
        return True
    try:
        if pd.isna(v):
            return True
    except (TypeError, ValueError):
        pass
    return isinstance(v, str) and not v.strip()


def _is_relative(p: Any) -> bool:
    if not isinstance(p, str) or not p:
        return False
    for cls in (PurePosixPath, PureWindowsPath):
        q = cls(p)
        if q.is_absolute() or q.drive or q.root or ".." in q.parts:
            return False
    return True


def validate_table(df: pd.DataFrame) -> None:
    """Raise TableError on the first rule violation (messages hold ids or counts, never paths)."""
    bad_cols = [c for c in df.columns if _FORBIDDEN_COLUMN.search(str(c))]
    if bad_cols:
        raise TableError(f"forbidden columns (data minimisation): {bad_cols}")
    missing_cols = [c for c in TABLE_COLUMNS if c not in df.columns]
    if missing_cols:
        raise TableError(f"missing columns: {missing_cols}")
    no_speaker = [str(c) for c, s in zip(df["clip_id"], df["speaker_id"]) if _missing(s)]
    if no_speaker:
        raise TableError(f"{len(no_speaker)} rows have a missing or empty speaker_id (e.g. {no_speaker[:3]})")
    dup = sorted(set(df["clip_id"][df["clip_id"].duplicated()]))
    if dup:
        raise TableError(f"clip ids are not unique: {dup[:5]}")
    for col, required in (("clip_id", True), ("speaker_id", True), ("sentence_id", False)):
        for cid, ds, v in zip(df["clip_id"], df["dataset"], df[col]):
            if not required and _missing(v):
                continue
            prefix = DATASET_PREFIX.get(ds)
            if prefix is None:
                raise TableError(f"unknown dataset {ds!r} for clip {cid!r}")
            if not isinstance(v, str) or not v.startswith(prefix + ":"):
                raise TableError(f"{col} of clip {cid!r} lacks the dataset prefix '{prefix}:'")
    bad_path = [str(c) for c, p in zip(df["clip_id"], df["path"]) if not _is_relative(p)]
    if bad_path:
        raise TableError(f"{len(bad_path)} rows have a path that is not relative to the dataset root "
                         f"(e.g. clip {bad_path[0]!r})")
    if list(df["speaker"]) != list(df["speaker_id"]):
        raise TableError("adapter column 'speaker' must equal speaker_id")


def build_table(results: Sequence[LoadResult]) -> pd.DataFrame:
    """Combine loader outputs, add the sampler columns, sort by clip_id and validate."""
    if not results:
        raise TableError("no dataset results to combine")
    rows = pd.concat([r.rows for r in results], ignore_index=True)
    table = add_sampler_columns(rows)
    table = table.sort_values("clip_id", kind="mergesort").reset_index(drop=True)
    table = table[list(TABLE_COLUMNS)]
    validate_table(table)
    return table


def to_csv_text(table: pd.DataFrame) -> str:
    """Deterministic CSV text: explicit empty cells for missing values, flags joined."""
    out = table.copy()
    out["flags"] = out["flags"].map(lambda f: FLAG_SEPARATOR.join(f) if isinstance(f, (tuple, list)) else f)
    return out.to_csv(index=False, na_rep="", lineterminator="\n")


# ============================================================================ output
def check_output_path(path: str | Path, processed_dir: str | Path, overwrite: bool) -> Path:
    """Only a .csv file directly in ``processed_dir``; no overwrite unless asked."""
    p = Path(path).resolve()
    root = Path(processed_dir).resolve()
    if p.parent != root or p.suffix != ".csv":
        raise TableError("the table may only be written as a .csv file directly in data/processed/")
    if p.exists() and not overwrite:
        raise TableError(f"{p.name} already exists; pass --overwrite to replace it")
    return p


def write_table(table: pd.DataFrame, path: str | Path, processed_dir: str | Path, overwrite: bool = False) -> Path:
    """Validate again and write the CSV (creates ``processed_dir`` if missing). Returns the path."""
    validate_table(table)
    p = check_output_path(path, processed_dir, overwrite)
    text = to_csv_text(table)
    p.parent.mkdir(parents=True, exist_ok=True)
    try:
        with p.open("w" if overwrite else "x", encoding="utf-8", newline="") as fh:
            fh.write(text)
    except FileExistsError as exc:
        raise TableError(f"{p.name} already exists; pass --overwrite to replace it") from exc
    return p


# ============================================================================ summary
def summary_lines(table: pd.DataFrame) -> list[str]:
    """Human-readable summary: no file paths, no user names."""
    lines: list[str] = []
    for ds in sorted(table["dataset"].unique()):
        t = table[table["dataset"] == ds]
        per_speaker = t.drop_duplicates("speaker_id")
        lines.append(f"=== {ds} ===")
        lines.append(f"clips: {len(t)}   speakers: {len(per_speaker)}")
        g = per_speaker["gender"].map(lambda v: "missing" if _missing(v) else str(v)).value_counts().sort_index()
        lines.append("gender (speakers): " + ", ".join(f"{k} {v}" for k, v in g.items()))
        ages = per_speaker["age"]
        known = ages[~ages.map(_missing)].astype(int)
        if known.empty:
            lines.append("age: age not available")
        else:
            lines.append(f"age (speakers): min {known.min()}, max {known.max()}, mean {known.mean():.1f}, "
                         f"distinct ages {known.nunique()}, speakers missing an age {int(ages.map(_missing).sum())}")
        lines.append("clips per source_label:")
        for label, n in t["source_label"].value_counts().sort_index().items():
            lines.append(f"  {label:<16} {n}")
        flagged = int(t["flags"].map(lambda f: isinstance(f, (tuple, list)) and len(f) > 0).sum())
        lines.append(f"flagged clips (kept, with flags): {flagged}")
    return lines
