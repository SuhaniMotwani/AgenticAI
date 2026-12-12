"""CREMA-D and RAVDESS (speech) loaders. OFFLINE ONLY; never imported by safety/ or streaming/.

Every code below is copied from the official documentation pasted into prompt P1.1
(CREMA-D README; RAVDESS Zenodo record 1188976). Nothing undocumented is inferred: a field
the documentation does not give is null.

Output: one row per clip (pandas DataFrame, columns :data:`COLUMNS`):
- ``clip_id`` = ``cremad:<file stem>`` / ``ravdess:<file stem>``; ``speaker_id`` =
  ``cremad:<ActorID>`` / ``ravdess:<actor>``; ``sentence_id`` = ``cremad:<three-letter code>`` /
  ``ravdess:kids`` | ``ravdess:dogs``. The sentence TEXT is never stored.
- ``source_label`` = ``<prefix>:<documented emotion code>`` (the key the P1.3 state mapping
  uses); ``source_label_code`` / ``source_label_text`` exactly as documented.
- ``path`` is RELATIVE to the dataset root (POSIX separators); absolute paths are never stored.
- ``gender``: CREMA-D from VideoDemographics.csv field "Sex" (lower-cased); RAVDESS only from
  the documented actor parity (odd = male, even = female). ``age``: CREMA-D field "Age";
  RAVDESS null. Race and Ethnicity are never read (the CSV is read with ``usecols``).
- ``duration_s`` / ``sample_rate_hz`` / ``num_channels`` come from the file HEADER only
  (``soundfile.info``); audio is not decoded and NOT resampled here.
- ``language``: from configs/data.yaml (null unless a human sets it; not in the doc excerpts).
- ``flags``: tuple of strings. ``readme_note:...`` for the four CREMA-D files the README lists
  as faulty or unusual (kept, not fixed); ``duration_below_min`` / ``duration_above_max``.

Problems are never silently dropped:
- ``errors``: unreadable header, undocumented code or a combination the documentation says
  cannot exist (RAVDESS neutral + strong intensity), a bad demographics value, and (when
  ``strict=False``) file names that do not match the documented pattern.
- ``rejected``: documented files outside scope (RAVDESS video modality or song; non-WAV files).
- With ``strict=True`` (default) an undocumented file NAME raises :class:`LoaderError`.
- Duplicate clip ids always raise.
Nothing is written to disk. Output column names follow configs/data.yaml (``speaker_id``); the
matched-text sampler expects ``speaker``/``state``/``split``, which later steps produce (P1.2-P1.4).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import soundfile

# ============================================================================ documented codes
CREMAD_KEY, RAVDESS_KEY = "crema_d", "ravdess"  # configs/data.yaml dataset keys
CREMAD_PREFIX, RAVDESS_PREFIX = "cremad", "ravdess"  # id prefixes

CREMAD_SENTENCES: tuple[str, ...] = ("IEO", "TIE", "IOM", "IWW", "TAI", "MTI", "IWL", "ITH", "DFA", "ITS", "TSI", "WSI")
CREMAD_EMOTIONS: dict[str, str] = {
    "ANG": "Anger", "DIS": "Disgust", "FEA": "Fear", "HAP": "Happy/Joy", "NEU": "Neutral", "SAD": "Sad",
}
CREMAD_LEVELS: dict[str, str] = {"LO": "Low", "MD": "Medium", "HI": "High", "XX": "Unspecified"}
CREMAD_NAME = re.compile(r"^(\d{4})_([A-Z]{3})_([A-Z]{3})_([A-Z]{2})$")
# README "Audio Files": listed by name; the note says which format is affected.
CREMAD_README_NOTES: dict[str, str] = {
    "1076_MTI_NEU_XX": "mp3 very short, no audio (README: WAV file is fine)",
    "1076_MTI_SAD_XX": "mp3/wav no audio, very short",
    "1064_TIE_SAD_XX": "mp3 has no duration",
    "1064_IEO_DIS_MD": "mp3 is 1 minute long with all emotional displays for It's Eleven O'clock",
}
CREMAD_DEMOGRAPHICS_COLUMNS: tuple[str, ...] = ("ActorID", "Age", "Sex")  # Race/Ethnicity never read

RAVDESS_MODALITY: dict[str, str] = {"01": "full-AV", "02": "video-only", "03": "audio-only"}
RAVDESS_VOCAL: dict[str, str] = {"01": "speech", "02": "song"}
RAVDESS_EMOTIONS: dict[str, str] = {
    "01": "neutral", "02": "calm", "03": "happy", "04": "sad", "05": "angry", "06": "fearful", "07": "disgust",
    "08": "surprised",
}
RAVDESS_INTENSITY: dict[str, str] = {"01": "normal", "02": "strong"}
RAVDESS_STATEMENTS: dict[str, str] = {"01": "kids", "02": "dogs"}  # ids only; the sentence text is not stored
RAVDESS_REPETITION: dict[str, int] = {"01": 1, "02": 2}
RAVDESS_NAME = re.compile(r"^(\d{2})-(\d{2})-(\d{2})-(\d{2})-(\d{2})-(\d{2})-(\d{2})$")
RAVDESS_ACTORS = range(1, 25)  # documented: 01 to 24

MEDIA_SUFFIXES = frozenset({".wav", ".mp3", ".mp4", ".flv"})  # other files (readme, csv, ...) are ignored

COLUMNS: tuple[str, ...] = (
    "clip_id", "path", "dataset", "speaker_id", "gender", "age", "language", "sentence_id", "source_label",
    "duration_s", "sample_rate_hz", "num_channels", "intensity", "repetition", "source_label_code",
    "source_label_text", "modality", "vocal_channel", "flags",
)


class LoaderError(ValueError):
    """A file name is undocumented (strict mode), an id is duplicated, or the config is incomplete."""


class NameFormatError(LoaderError):
    """A file name does not match the documented pattern or uses an undocumented code."""


@dataclass(frozen=True)
class Issue:
    """One problem file. ``file`` is relative to the dataset root; ``reason`` never holds a path."""

    dataset: str
    file: str
    reason: str


@dataclass(frozen=True)
class LoadResult:
    """Rows plus everything that was not loaded, and a summary. Nothing is written to disk."""

    rows: pd.DataFrame
    errors: tuple[Issue, ...]
    rejected: tuple[Issue, ...]
    summary: Mapping[str, Any] = field(default_factory=dict)


# ============================================================================ name parsing
def parse_cremad_name(stem: str) -> dict[str, Any]:
    """Documented fields of a CREMA-D file stem, e.g. ``1001_DFA_ANG_XX``."""
    m = CREMAD_NAME.match(stem)
    if not m:
        raise NameFormatError(f"not a documented CREMA-D name: {stem!r}")
    actor, sentence, emotion, level = m.groups()
    if sentence not in CREMAD_SENTENCES:
        raise NameFormatError(f"undocumented CREMA-D sentence code {sentence!r} in {stem!r}")
    if emotion not in CREMAD_EMOTIONS:
        raise NameFormatError(f"undocumented CREMA-D emotion code {emotion!r} in {stem!r}")
    if level not in CREMAD_LEVELS:
        raise NameFormatError(f"undocumented CREMA-D level code {level!r} in {stem!r}")
    return {
        "clip_id": f"{CREMAD_PREFIX}:{stem}",
        "speaker_id": f"{CREMAD_PREFIX}:{actor}",
        "actor": actor,
        "sentence_id": f"{CREMAD_PREFIX}:{sentence}",
        "source_label": f"{CREMAD_PREFIX}:{emotion}",
        "source_label_code": emotion,
        "source_label_text": CREMAD_EMOTIONS[emotion],
        "intensity": CREMAD_LEVELS[level],
        "repetition": None,
        "modality": None,
        "vocal_channel": None,
    }


def parse_ravdess_name(stem: str) -> dict[str, Any]:
    """Documented fields of a RAVDESS file stem, e.g. ``03-01-06-01-02-01-12``.

    Raises NameFormatError for an undocumented pattern or code. Scope (audio-only speech) and
    the neutral/strong contradiction are checked by the loader, not here.
    """
    m = RAVDESS_NAME.match(stem)
    if not m:
        raise NameFormatError(f"not a documented RAVDESS name: {stem!r}")
    modality, vocal, emotion, intensity, statement, repetition, actor = m.groups()
    for value, table, what in ((modality, RAVDESS_MODALITY, "modality"), (vocal, RAVDESS_VOCAL, "vocal channel"),
                               (emotion, RAVDESS_EMOTIONS, "emotion"), (intensity, RAVDESS_INTENSITY, "intensity"),
                               (statement, RAVDESS_STATEMENTS, "statement"),
                               (repetition, RAVDESS_REPETITION, "repetition")):
        if value not in table:
            raise NameFormatError(f"undocumented RAVDESS {what} code {value!r} in {stem!r}")
    if int(actor) not in RAVDESS_ACTORS:
        raise NameFormatError(f"undocumented RAVDESS actor {actor!r} in {stem!r}")
    return {
        "clip_id": f"{RAVDESS_PREFIX}:{stem}",
        "speaker_id": f"{RAVDESS_PREFIX}:{actor}",
        "actor": actor,
        "gender": "male" if int(actor) % 2 == 1 else "female",  # documented parity rule only
        "sentence_id": f"{RAVDESS_PREFIX}:{RAVDESS_STATEMENTS[statement]}",
        "source_label": f"{RAVDESS_PREFIX}:{emotion}",
        "source_label_code": emotion,
        "source_label_text": RAVDESS_EMOTIONS[emotion],
        "intensity": RAVDESS_INTENSITY[intensity],
        "intensity_code": intensity,
        "repetition": RAVDESS_REPETITION[repetition],
        "modality": RAVDESS_MODALITY[modality],
        "modality_code": modality,
        "vocal_channel": RAVDESS_VOCAL[vocal],
        "vocal_channel_code": vocal,
    }


# ============================================================================ helpers
def _rel(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix()


def _media_files(folder: Path, recursive: bool) -> list[Path]:
    it = folder.rglob("*") if recursive else folder.iterdir()
    return sorted(p for p in it if p.is_file() and p.suffix.lower() in MEDIA_SUFFIXES)


def _header(path: Path) -> tuple[float, int, int]:
    """(duration_s, sample_rate_hz, num_channels) from the header only. No decoding."""
    info = soundfile.info(str(path))
    if info.samplerate <= 0 or info.frames < 0:
        raise ValueError("invalid header values")
    return float(info.frames) / info.samplerate, int(info.samplerate), int(info.channels)


def _duration_flags(duration: float, bounds: tuple[float | None, float | None]) -> list[str]:
    lo, hi = bounds
    flags = []
    if lo is not None and duration < lo:
        flags.append("duration_below_min")
    if hi is not None and duration > hi:
        flags.append("duration_above_max")
    return flags


def _check_bounds(bounds: tuple[float | None, float | None]) -> tuple[float | None, float | None]:
    lo, hi = bounds
    for v in (lo, hi):
        if v is not None and (isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0):
            raise LoaderError("duration bounds must be null or finite numbers >= 0")
    if lo is not None and hi is not None and lo > hi:
        raise LoaderError("min_duration_s must be <= max_duration_s")
    return lo, hi


def _finish(dataset: str, rows: list[dict[str, Any]], errors: list[Issue], rejected: list[Issue],
            documented: Mapping[str, Any] | None, extra: Mapping[str, Any]) -> LoadResult:
    df = pd.DataFrame(rows, columns=list(COLUMNS))
    for col in ("age", "repetition"):  # nullable integers: a missing value stays <NA>, never NaN or 0
        df[col] = df[col].astype("Int64")
    dup = df["clip_id"][df["clip_id"].duplicated()].tolist()
    if dup:
        raise LoaderError(f"duplicate clip ids: {sorted(set(dup))}")
    observed = {"clips": len(df), "actors": int(df["speaker_id"].nunique()),
                "sentences": int(df["sentence_id"].nunique())}
    doc = dict(documented or {})
    flagged = [
        {"clip_id": r["clip_id"], "flags": list(r["flags"]), "duration_s": r["duration_s"]}
        for r in rows if r["flags"]
    ]
    summary = {
        "dataset": dataset,
        "observed": observed,
        "documented": doc,
        "count_mismatches": {k: {"observed": observed[k], "documented": v}
                             for k, v in doc.items() if k in observed and observed[k] != v},
        "labels": {str(k): int(v) for k, v in df["source_label"].value_counts().sort_index().items()},
        "sample_rates_hz": {int(k): int(v) for k, v in df["sample_rate_hz"].value_counts().sort_index().items()},
        "num_channels": {int(k): int(v) for k, v in df["num_channels"].value_counts().sort_index().items()},
        "flagged": flagged,
        "n_errors": len(errors),
        "n_rejected": len(rejected),
        **extra,
    }
    return LoadResult(df, tuple(errors), tuple(rejected), summary)


def _name_error(dataset: str, rel: str, exc: NameFormatError, strict: bool, errors: list[Issue]) -> None:
    if strict:
        raise exc
    errors.append(Issue(dataset, rel, str(exc)))


# ============================================================================ CREMA-D
def _read_demographics(path: Path) -> pd.DataFrame:
    """ActorID, Age, Sex only (Race and Ethnicity are never read: data minimisation)."""
    df = pd.read_csv(path, usecols=list(CREMAD_DEMOGRAPHICS_COLUMNS), dtype=str, keep_default_na=False)
    if df["ActorID"].duplicated().any():
        raise LoaderError("VideoDemographics: duplicate ActorID rows")
    return df.set_index("ActorID")


def load_cremad(
    root: str | Path,
    audio_dir: str,
    demographics_csv: str,
    *,
    language: str | None = None,
    strict: bool = True,
    duration_bounds: tuple[float | None, float | None] = (None, None),
    documented: Mapping[str, Any] | None = None,
) -> LoadResult:
    """Load CREMA-D WAV metadata from ``root/audio_dir`` (non-recursive) and ``root/demographics_csv``."""
    root = Path(root)
    bounds = _check_bounds(duration_bounds)
    demo = _read_demographics(root / demographics_csv)
    rows: list[dict[str, Any]] = []
    errors: list[Issue] = []
    rejected: list[Issue] = []
    missing_demo: set[str] = set()
    for f in _media_files(root / audio_dir, recursive=False):
        rel = _rel(f, root)
        if f.suffix.lower() != ".wav":
            rejected.append(Issue(CREMAD_KEY, rel, f"not a WAV file ({f.suffix.lower()})"))
            continue
        try:
            meta = parse_cremad_name(f.stem)
        except NameFormatError as exc:
            _name_error(CREMAD_KEY, rel, exc, strict, errors)
            continue
        try:
            duration, sr, ch = _header(f)
        except Exception as exc:  # header unreadable -> reported, never dropped silently
            errors.append(Issue(CREMAD_KEY, rel, f"unreadable header ({type(exc).__name__})"))
            continue
        gender = age = None
        actor = meta.pop("actor")
        if actor in demo.index:
            sex, age_txt = demo.at[actor, "Sex"], demo.at[actor, "Age"]
            if sex in ("Male", "Female"):  # documented: binary sex the actor identified
                gender = sex.lower()
            else:
                errors.append(Issue(CREMAD_KEY, rel, f"undocumented Sex value for actor {actor}"))
            if age_txt.isdigit():
                age = int(age_txt)
            else:
                errors.append(Issue(CREMAD_KEY, rel, f"non-integer Age for actor {actor}"))
        else:
            missing_demo.add(actor)
        flags = []
        if f.stem in CREMAD_README_NOTES:
            flags.append(f"readme_note: {CREMAD_README_NOTES[f.stem]}")
        flags += _duration_flags(duration, bounds)
        rows.append({**meta, "path": rel, "dataset": CREMAD_KEY, "gender": gender, "age": age, "language": language,
                     "duration_s": duration, "sample_rate_hz": sr, "num_channels": ch, "flags": tuple(flags)})
    return _finish(CREMAD_KEY, rows, errors, rejected, documented, {
        "actors_missing_demographics": sorted(f"{CREMAD_PREFIX}:{a}" for a in missing_demo),
        "duration_bounds_set": bounds != (None, None),
    })


# ============================================================================ RAVDESS
def load_ravdess(
    root: str | Path,
    *,
    language: str | None = None,
    strict: bool = True,
    duration_bounds: tuple[float | None, float | None] = (None, None),
    documented: Mapping[str, Any] | None = None,
) -> LoadResult:
    """Load RAVDESS audio-only SPEECH metadata (modality 03, vocal channel 01) from ``root`` (recursive)."""
    root = Path(root)
    bounds = _check_bounds(duration_bounds)
    rows: list[dict[str, Any]] = []
    errors: list[Issue] = []
    rejected: list[Issue] = []
    for f in _media_files(root, recursive=True):
        rel = _rel(f, root)
        try:
            meta = parse_ravdess_name(f.stem)
        except NameFormatError as exc:
            _name_error(RAVDESS_KEY, rel, exc, strict, errors)
            continue
        if meta["modality_code"] != "03":
            rejected.append(Issue(RAVDESS_KEY, rel, f"modality {meta['modality']} (only audio-only is loaded)"))
            continue
        if meta["vocal_channel_code"] != "01":
            rejected.append(Issue(RAVDESS_KEY, rel, f"vocal channel {meta['vocal_channel']} (only speech is loaded)"))
            continue
        if f.suffix.lower() != ".wav":
            rejected.append(Issue(RAVDESS_KEY, rel, f"not a WAV file ({f.suffix.lower()})"))
            continue
        if meta["source_label_code"] == "01" and meta["intensity_code"] == "02":
            errors.append(Issue(RAVDESS_KEY, rel, "neutral with strong intensity: documented as non-existent"))
            continue
        try:
            duration, sr, ch = _header(f)
        except Exception as exc:
            errors.append(Issue(RAVDESS_KEY, rel, f"unreadable header ({type(exc).__name__})"))
            continue
        for k in ("actor", "intensity_code", "modality_code", "vocal_channel_code"):
            meta.pop(k)
        rows.append({**meta, "path": rel, "dataset": RAVDESS_KEY, "age": None, "language": language,
                     "duration_s": duration, "sample_rate_hz": sr, "num_channels": ch,
                     "flags": tuple(_duration_flags(duration, bounds))})
    return _finish(RAVDESS_KEY, rows, errors, rejected, documented, {"duration_bounds_set": bounds != (None, None)})


# ============================================================================ config + combine
def load_from_config(data_cfg: Mapping[str, Any], dataset: str, *, strict: bool = True) -> LoadResult:
    """Load one dataset using configs/data.yaml (``paths.raw_dir`` + ``datasets.<key>``). Nulls raise."""
    raw = (data_cfg.get("paths") or {}).get("raw_dir")
    block = (data_cfg.get("datasets") or {}).get(dataset) or {}
    checks = data_cfg.get("clip_checks") or {}
    bounds = (checks.get("min_duration_s"), checks.get("max_duration_s"))
    need = {"paths.raw_dir": raw, f"datasets.{dataset}.root": block.get("root")}
    if dataset == CREMAD_KEY:
        need |= {f"datasets.{dataset}.audio_dir": block.get("audio_dir"),
                 f"datasets.{dataset}.demographics_csv": block.get("demographics_csv")}
    elif dataset != RAVDESS_KEY:
        raise LoaderError(f"no loader for dataset {dataset!r}")
    missing = [k for k, v in need.items() if v is None]
    if missing:
        raise LoaderError(f"data.yaml: {', '.join(missing)} must be set (currently null)")
    root = Path(raw) / block["root"]
    common = dict(language=block.get("language"), strict=strict, duration_bounds=bounds,
                  documented=block.get("documented"))
    if dataset == CREMAD_KEY:
        return load_cremad(root, block["audio_dir"], block["demographics_csv"], **common)  # type: ignore[arg-type]
    return load_ravdess(root, **common)  # type: ignore[arg-type]


def combine(results: Sequence[LoadResult]) -> pd.DataFrame:
    """Concatenate loader outputs; clip ids (and speaker ids per dataset) must be globally unique."""
    df = pd.concat([r.rows for r in results], ignore_index=True)
    dup = df["clip_id"][df["clip_id"].duplicated()].tolist()
    if dup:
        raise LoaderError(f"duplicate clip ids across datasets: {sorted(set(dup))}")
    shared = df.groupby("speaker_id")["dataset"].nunique()
    if (shared > 1).any():
        raise LoaderError(f"speaker ids shared across datasets: {sorted(shared[shared > 1].index)}")
    return df


# ============================================================================ audio for feature code
def target_sample_rate(data_cfg: Mapping[str, Any]) -> int:
    """data.yaml ``audio.sample_rate_hz`` (spec: 16 kHz); null raises."""
    sr = (data_cfg.get("audio") or {}).get("sample_rate_hz")
    if sr is None:
        raise LoaderError("data.yaml: audio.sample_rate_hz must be set (currently null)")
    if isinstance(sr, bool) or not isinstance(sr, int) or sr <= 0:
        raise LoaderError("audio.sample_rate_hz must be a positive integer")
    return sr


def load_mono_resampled(root: str | Path, rel_path: str, target_sr: int) -> np.ndarray:
    """Decode one clip (``rel_path`` relative to the dataset root), average channels to mono, resample.

    Resampling: ``scipy.signal.resample_poly`` with up/down = target/source reduced by their gcd
    (polyphase FIR, Kaiser window; scipy defaults). Returns finite float32 audio; raises otherwise.
    """
    from math import gcd

    from scipy.signal import resample_poly

    rel = Path(rel_path)
    if rel.is_absolute() or ".." in rel.parts:
        raise LoaderError("rel_path must be relative to the dataset root")
    if isinstance(target_sr, bool) or not isinstance(target_sr, int) or target_sr <= 0:
        raise LoaderError("target_sr must be a positive integer")
    x, sr = soundfile.read(str(Path(root) / rel), dtype="float32", always_2d=True)
    mono = x.mean(axis=1, dtype=np.float64)
    if sr != target_sr:
        g = gcd(int(sr), target_sr)
        mono = resample_poly(mono, target_sr // g, int(sr) // g)
    out = np.asarray(mono, dtype=np.float32)
    if not np.all(np.isfinite(out)):
        raise ValueError("decoded audio contains NaN or inf")
    return out
