"""Speaker-independent train/val/test splits (P1.4). OFFLINE ONLY; never imported by inference code.

Input: the labelled metadata table (data/processed/metadata_labelled.csv, read as strings).
Settings: configs/data.yaml only (``seed``, ``splits.*``, ``subgroups.age_band_edges``,
``subgroups.min_group_n``, ``datasets.<key>.enabled``).

Hard rules (not configurable; each is checked by :func:`plan_problems` before anything is written):
- the split is decided per SPEAKER within each dataset: all of a speaker's clips go to one partition;
- no speaker appears in more than one partition, and no clip appears twice;
- every non-excluded clip of an enabled dataset appears exactly once;
- excluded clips appear in no partition; a held-out corpus appears in no train/val partition.

Exclusions: every clip with a non-empty ``flags`` cell (README notes and duration-bound flags) is
excluded from every partition and listed in ``excluded.csv`` (clip_id, reason = the flags cell).
Speakers are assigned using their NON-excluded clips; a speaker whose clips are all excluded is
in no partition. Datasets disabled in data.yaml are skipped (their clips are counted, not written).

Assignment, per dataset (in sorted dataset-key order), for datasets NOT in
``splits.cross_corpus_holdout``:
1. One speaker row per speaker (sorted by speaker_id); its gender / age band must be the same on
   all its clips. A missing value is its own stratum value ``"missing"``.
2. Strata = the tuple of the ``splits.stratify_by`` attributes (``gender``, ``age_band``); with
   ``stratify_by: []`` there is one stratum. Strata are processed in sorted order.
3. One generator per dataset, ``numpy.random.default_rng(seed)``; per stratum the sorted speaker
   ids are permuted with it.
4. Per stratum, speaker counts per partition by the LARGEST-REMAINDER (Hamilton) rule:
   quota_p = n * fraction_p computed EXACTLY (fractions are read as decimal strings, so
   0.15 = 3/20); each partition first gets floor(quota_p); the n - sum(floors) speakers left over
   go one each to the partitions with the largest remainders quota_p - floor(quota_p), ties
   broken in the order train, val, test. The counts therefore add up exactly to n.
   Worked examples at 0.70/0.15/0.15: n = 91 -> quotas 63.7, 13.65, 13.65 -> floors 63, 13, 13
   (89), 2 left over -> train (0.7), then val (0.65, tie with test, val first) -> 64, 14, 13.
   n = 24 -> 16.8, 3.6, 3.6 -> 16, 3, 3 (22), 2 left -> train (0.8), val (0.6) -> 17, 4, 3.
   With stratification the rule is applied PER STRATUM and the partition totals are the sums
   (e.g. 12 + 12 speakers by gender -> 8, 2, 2 each -> 16, 4, 4 in total).
5. The first count_train permuted speakers go to train, the next count_val to val, the rest to test.
6. If the dataset has speakers of two or more genders, every partition must contain at least one
   speaker of each; if the allocation above cannot give that, :class:`SplitError` is raised and
   nothing is written. Every partition must contain at least one speaker.

A held-out dataset gets ONE partition, ``crosscorpus``, with all its non-excluded clips.
Output files contain only ``clip_id, speaker_id``, sorted by clip_id; the same input and
settings always give byte-identical files.
"""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

PARTITIONS: tuple[str, ...] = ("train", "val", "test")
CROSS = "crosscorpus"
EXCLUDED_NAME = "excluded.csv"
STRATIFIABLE = ("gender", "age_band")
REQUIRED_INPUT = ("clip_id", "speaker_id", "dataset", "gender", "age", "flags", "state", "distress")
SPLIT_FILE = re.compile(r"^(?:(?:train|val|test|crosscorpus)_[a-z0-9_]+|excluded)\.csv$")
MISSING = "missing"
FLAG_SEPARATOR = " | "


class SplitConfigError(ValueError):
    """configs/data.yaml is missing a needed value or holds an invalid one."""


class SplitFrozenError(RuntimeError):
    """splits.frozen is true: the splits may not be (re)written."""


class SplitError(ValueError):
    """The table or the assignment violates a rule; nothing is written."""


class SplitOutputError(ValueError):
    """Writing would replace or sit beside existing split files, or targets a forbidden name."""


# ============================================================================ settings
@dataclass(frozen=True)
class SplitSettings:
    seed: int
    fractions: tuple[Fraction, Fraction, Fraction]  # train, val, test
    stratify_by: tuple[str, ...]
    holdout: tuple[str, ...]
    frozen: bool
    age_band_edges: tuple[int, ...]
    min_group_n: int
    enabled: tuple[str, ...]

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any]) -> SplitSettings:
        """Parse data.yaml; a null needed key raises SplitConfigError naming it."""
        splits = cfg.get("splits") or {}
        fr = splits.get("fractions") or {}
        sub = cfg.get("subgroups") or {}
        needed = {
            "seed": cfg.get("seed"),
            **{f"splits.fractions.{p}": fr.get(p) for p in PARTITIONS},
            "splits.stratify_by": splits.get("stratify_by"),
            "subgroups.age_band_edges": sub.get("age_band_edges"),
            "subgroups.min_group_n": sub.get("min_group_n"),
        }
        nulls = [k for k, v in needed.items() if v is None]
        if nulls:
            raise SplitConfigError(f"configs/data.yaml: {', '.join(nulls)} must be set (currently null)")
        seed = cfg["seed"]
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise SplitConfigError("seed must be a non-negative integer")
        fractions = tuple(_fraction(f"splits.fractions.{p}", fr[p]) for p in PARTITIONS)
        if sum(fractions) != 1:
            raise SplitConfigError(f"splits.fractions must sum to 1 (got {float(sum(fractions))})")
        strat = splits["stratify_by"]
        if not isinstance(strat, list) or any(a not in STRATIFIABLE for a in strat) or len(set(strat)) != len(strat):
            raise SplitConfigError(f"splits.stratify_by must be a list of distinct names from {list(STRATIFIABLE)}")
        datasets = cfg.get("datasets") or {}
        holdout = splits.get("cross_corpus_holdout") or []  # null = none
        if not isinstance(holdout, list) or any(h not in datasets for h in holdout):
            raise SplitConfigError("splits.cross_corpus_holdout must be null or a list of dataset keys in data.yaml")
        frozen = splits.get("frozen")
        if frozen not in (None, True, False):
            raise SplitConfigError("splits.frozen must be null, true or false")
        edges = sub["age_band_edges"]
        if (not isinstance(edges, list) or not edges or any(isinstance(e, bool) or not isinstance(e, int) for e in edges)
                or any(b <= a for a, b in zip(edges, edges[1:])) or edges[0] <= 0):
            raise SplitConfigError("subgroups.age_band_edges must be a non-empty list of increasing positive integers")
        n_min = sub["min_group_n"]
        if isinstance(n_min, bool) or not isinstance(n_min, int) or n_min < 1:
            raise SplitConfigError("subgroups.min_group_n must be an integer >= 1")
        enabled = tuple(sorted(k for k, b in datasets.items() if (b or {}).get("enabled") is True))
        if not enabled:
            raise SplitConfigError("configs/data.yaml: no dataset has enabled: true")
        return cls(seed, fractions, tuple(strat), tuple(sorted(holdout)), frozen is True, tuple(edges), n_min,
                   enabled)


def _fraction(key: str, v: Any) -> Fraction:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0:
        raise SplitConfigError(f"{key} must be a number > 0 (got {v!r})")
    return Fraction(str(v))  # exact decimal: 0.15 -> 3/20


def ensure_not_frozen(settings: SplitSettings) -> None:
    """Refuse when splits.frozen is true (even with --force)."""
    if settings.frozen:
        raise SplitFrozenError("splits.frozen is true in configs/data.yaml: the splits are frozen and are not "
                               "rewritten (a human must unfreeze them first)")


# ============================================================================ counts
def largest_remainder(n: int, fractions: Sequence[Fraction]) -> tuple[int, ...]:
    """Speaker counts per partition (see the module docstring). Sums exactly to ``n``."""
    if n < 0:
        raise ValueError("n must be >= 0")
    quotas = [Fraction(n) * Fraction(f) for f in fractions]
    floors = [math.floor(q) for q in quotas]
    left = n - sum(floors)
    order = sorted(range(len(quotas)), key=lambda i: (-(quotas[i] - floors[i]), i))
    for i in order[:left]:
        floors[i] += 1
    return tuple(floors)


def age_band(age: int | None, edges: Sequence[int]) -> str:
    """Band label for an integer age: edges [30, 50] -> "<30", "30-49", ">=50"; None -> "missing"."""
    if age is None:
        return MISSING
    if age < edges[0]:
        return f"<{edges[0]}"
    for lo, hi in zip(edges, edges[1:]):
        if lo <= age < hi:
            return f"{lo}-{hi - 1}"
    return f">={edges[-1]}"


def band_labels(edges: Sequence[int]) -> list[str]:
    return [f"<{edges[0]}", *(f"{lo}-{hi - 1}" for lo, hi in zip(edges, edges[1:])), f">={edges[-1]}"]


# ============================================================================ plan
@dataclass(frozen=True)
class SplitPlan:
    """Everything to write, plus the per-clip table used for checks and the summary."""

    files: Mapping[str, pd.DataFrame]  # file name -> (clip_id, speaker_id), sorted by clip_id
    excluded: pd.DataFrame  # clip_id, reason (sorted by clip_id)
    clips: pd.DataFrame  # every non-excluded clip of an enabled dataset, with its partition
    skipped_disabled: Mapping[str, int]  # dataset -> clips skipped because it is disabled


def _blank(v: Any) -> bool:
    return v is None or (isinstance(v, float) and math.isnan(v)) or (isinstance(v, str) and not v.strip())


def _prepare(table: pd.DataFrame, settings: SplitSettings) -> pd.DataFrame:
    missing = [c for c in REQUIRED_INPUT if c not in table.columns]
    if missing:
        raise SplitError(f"input table lacks columns {missing}")
    t = table[list(REQUIRED_INPUT)].copy()
    if t["clip_id"].map(_blank).any():
        raise SplitError("some rows have an empty clip_id")
    dup = sorted(set(t["clip_id"][t["clip_id"].duplicated()]))
    if dup:
        raise SplitError(f"clip ids are not unique: {dup[:5]}")
    no_spk = [str(c) for c, s in zip(t["clip_id"], t["speaker_id"]) if _blank(s)]
    if no_spk:
        raise SplitError(f"{len(no_spk)} rows have an empty speaker_id (e.g. clip {no_spk[0]!r})")
    shared = t.groupby("speaker_id")["dataset"].nunique()
    if (shared > 1).any():
        raise SplitError(f"speaker ids in more than one dataset: {sorted(shared[shared > 1].index)[:5]}")

    def parse_age(v: Any) -> int | None:
        if _blank(v):
            return None
        s = str(v).strip()
        if not s.isdigit():
            raise SplitError(f"non-integer age value {s!r}")
        return int(s)

    t["gender"] = t["gender"].map(lambda v: MISSING if _blank(v) else str(v))
    t["age_band"] = [age_band(parse_age(a), settings.age_band_edges) for a in t["age"]]
    t["flags"] = t["flags"].map(lambda v: "" if _blank(v) else str(v))
    return t


def _speakers(clips: pd.DataFrame) -> pd.DataFrame:
    per = clips.groupby("speaker_id")[["gender", "age_band"]].nunique()
    bad = sorted(per.index[(per > 1).any(axis=1)])
    if bad:
        raise SplitError(f"speakers with more than one gender or age band across clips: {bad[:5]}")
    return clips.drop_duplicates("speaker_id")[["speaker_id", "gender", "age_band"]].sort_values(
        "speaker_id", kind="mergesort").reset_index(drop=True)


def assign_speakers(speakers: pd.DataFrame, settings: SplitSettings, dataset: str) -> dict[str, str]:
    """speaker_id -> partition for one dataset (see the module docstring, steps 2-6)."""
    rng = np.random.default_rng(settings.seed)
    if settings.stratify_by:
        keys = [tuple(r) for r in speakers[list(settings.stratify_by)].itertuples(index=False)]
    else:
        keys = [()] * len(speakers)
    strata: dict[tuple, list[str]] = {}
    for spk, key in zip(speakers["speaker_id"], keys):
        strata.setdefault(key, []).append(spk)
    out: dict[str, str] = {}
    for key in sorted(strata):
        ids = sorted(strata[key])
        perm = [ids[i] for i in rng.permutation(len(ids))]
        start = 0
        for part, n in zip(PARTITIONS, largest_remainder(len(ids), settings.fractions)):
            for spk in perm[start:start + n]:
                out[spk] = part
            start += n
    gender = dict(zip(speakers["speaker_id"], speakers["gender"]))
    known = sorted({g for g in gender.values() if g != MISSING})
    for part in PARTITIONS:
        in_part = [s for s, p in out.items() if p == part]
        if not in_part:
            raise SplitError(f"{dataset}: partition {part} would have no speaker")
        if len(known) >= 2:
            lacking = [g for g in known if not any(gender[s] == g for s in in_part)]
            if lacking:
                raise SplitError(f"{dataset}: partition {part} would have no {', '.join(lacking)} speaker; "
                                 "the speakers per gender are too few for splits.fractions")
    return out


def make_plan(table: pd.DataFrame, settings: SplitSettings) -> SplitPlan:
    """Exclusions, per-speaker assignment and the files to write. Raises SplitError; writes nothing."""
    t = _prepare(table, settings)
    skipped = {d: int(n) for d, n in t["dataset"].value_counts().sort_index().items() if d not in settings.enabled}
    t = t[t["dataset"].isin(settings.enabled)]
    flagged = t["flags"] != ""
    excluded = (t[flagged][["clip_id", "flags"]].rename(columns={"flags": "reason"})
                .sort_values("clip_id", kind="mergesort").reset_index(drop=True))
    clips = t[~flagged].copy()
    clips["partition"] = ""
    files: dict[str, pd.DataFrame] = {}
    for dataset in sorted(clips["dataset"].unique()):
        mask = clips["dataset"] == dataset
        if dataset in settings.holdout:
            clips.loc[mask, "partition"] = CROSS
            parts: tuple[str, ...] = (CROSS,)
        else:
            assignment = assign_speakers(_speakers(clips[mask]), settings, dataset)
            clips.loc[mask, "partition"] = clips.loc[mask, "speaker_id"].map(assignment)
            parts = PARTITIONS
        for part in parts:
            sel = clips[mask & (clips["partition"] == part)]
            files[f"{part}_{dataset}.csv"] = (sel[["clip_id", "speaker_id"]]
                                               .sort_values("clip_id", kind="mergesort").reset_index(drop=True))
    clips = clips.sort_values("clip_id", kind="mergesort").reset_index(drop=True)
    plan = SplitPlan(files, excluded, clips, skipped)
    problems = plan_problems(plan, table, settings)
    if problems:
        raise SplitError("split rules violated: " + "; ".join(problems))
    return plan


def plan_problems(plan: SplitPlan, table: pd.DataFrame, settings: SplitSettings) -> list[str]:
    """Every hard-rule violation in ``plan`` (empty list = all rules hold)."""
    problems: list[str] = []
    rows = [(name, c, s) for name, df in plan.files.items() for c, s in zip(df["clip_id"], df["speaker_id"])]
    listed = pd.DataFrame(rows, columns=["file", "clip_id", "speaker_id"])
    dup = sorted(set(listed["clip_id"][listed["clip_id"].duplicated()]))
    if dup:
        problems.append(f"clips in more than one file or twice: {dup[:5]}")
    spk_files = listed.groupby("speaker_id")["file"].nunique()
    if (spk_files > 1).any():
        problems.append(f"speakers in more than one partition: {sorted(spk_files[spk_files > 1].index)[:5]}")
    excl = set(plan.excluded["clip_id"])
    leaked = sorted(excl & set(listed["clip_id"]))
    if leaked:
        problems.append(f"excluded clips in a partition: {leaked[:5]}")
    enabled = table[table["dataset"].isin(settings.enabled)]
    expected = set(enabled["clip_id"]) - excl
    absent = sorted(expected - set(listed["clip_id"]))
    if absent:
        problems.append(f"non-excluded clips in no partition: {absent[:5]}")
    extra = sorted(set(listed["clip_id"]) - expected)
    if extra:
        problems.append(f"clips that should not be in any partition: {extra[:5]}")
    ds_of = dict(zip(table["clip_id"], table["dataset"]))
    for name, df in plan.files.items():
        part = name.split("_", 1)[0]
        if part in ("train", "val"):
            bad = sorted({ds_of.get(c) for c in df["clip_id"]} & set(settings.holdout))
            if bad:
                problems.append(f"held-out corpus {bad} in {part}")
        if list(df.columns) != ["clip_id", "speaker_id"]:
            problems.append(f"{name} must have exactly the columns clip_id, speaker_id")
    return problems


# ============================================================================ output
def csv_text(df: pd.DataFrame) -> str:
    return df.to_csv(index=False, lineterminator="\n")


def plan_texts(plan: SplitPlan) -> dict[str, str]:
    """File name -> CSV text (split files plus excluded.csv), in sorted name order."""
    texts = {name: csv_text(df) for name, df in plan.files.items()}
    texts[EXCLUDED_NAME] = csv_text(plan.excluded)
    return dict(sorted(texts.items()))


def write_files(texts: Mapping[str, str], splits_dir: Path, force: bool, settings: SplitSettings) -> dict[str, str]:
    """All-or-nothing write into ``splits_dir``. Returns file name -> SHA-256 of the bytes written.

    Refuses (writing nothing) when splits are frozen; when a name is not a split file name; when
    any target exists and ``force`` is False; or when ``splits_dir`` holds split files this run
    would not replace (stale files from an earlier run could leak into training).
    """
    ensure_not_frozen(settings)
    bad = [n for n in texts if not SPLIT_FILE.match(n)]
    if bad:
        raise SplitOutputError(f"not split file names: {bad}")
    splits_dir = Path(splits_dir)
    existing = sorted(n for n in texts if (splits_dir / n).exists())
    if existing and not force:
        raise SplitOutputError(f"existing split files would be replaced: {existing}; pass --force to replace them")
    stale = sorted(p.name for p in splits_dir.glob("*.csv") if SPLIT_FILE.match(p.name) and p.name not in texts) \
        if splits_dir.is_dir() else []
    if stale:
        raise SplitOutputError(f"data/splits/ holds split files this run would not replace: {stale}; "
                               "move or remove them by hand first")
    splits_dir.mkdir(parents=True, exist_ok=True)
    hashes: dict[str, str] = {}
    for name, text in texts.items():
        data = text.encode("utf-8")
        with (splits_dir / name).open("wb" if force else "xb") as fh:
            fh.write(data)
        hashes[name] = hashlib.sha256(data).hexdigest()
    return hashes


# ============================================================================ summary
def _counts(series: pd.Series) -> str:
    vc = series.value_counts().sort_index()
    return ", ".join(f"{k} {int(v)}" for k, v in vc.items()) or "-"


def summary_lines(plan: SplitPlan, table: pd.DataFrame, settings: SplitSettings) -> list[str]:
    """Counts per partition and dataset, exclusions and the subgroup report. No paths."""
    lab = plan.clips
    lines: list[str] = []
    present = set(table["dataset"])
    for d in settings.enabled:
        if d not in present:
            lines.append(f"enabled dataset {d} has no rows in the input table: no split files for it")
    for dataset in sorted(lab["dataset"].unique()):
        d = lab[lab["dataset"] == dataset]
        parts = (CROSS,) if dataset in settings.holdout else PARTITIONS
        lines.append(f"=== {dataset} ===" + ("  (cross-corpus hold-out)" if dataset in settings.holdout else ""))
        for part in parts:
            p = d[d["partition"] == part]
            spk = p.drop_duplicates("speaker_id")
            dist = p["distress"].map(lambda v: "masked" if _blank(v) else str(v))
            lines.append(f"{part}: speakers {len(spk)}, clips {len(p)}")
            lines.append(f"  gender (speakers): {_counts(spk['gender'])}")
            lines.append(f"  clips per state: {_counts(p['state'].map(lambda v: 'no state' if _blank(v) else v))}")
            lines.append(f"  distress (proxy) clips: positive {int((dist == '1').sum())}, "
                         f"negative {int((dist == '0').sum())}, masked {int((dist == 'masked').sum())}")
            if (spk["age_band"] == MISSING).all():
                lines.append("  age bands (speakers): age not available")
            else:
                vc = spk["age_band"].value_counts()
                cells = [(b, int(vc.get(b, 0))) for b in band_labels(settings.age_band_edges)]
                if vc.get(MISSING, 0):
                    cells.append((MISSING, int(vc[MISSING])))
                lines.append("  age bands (speakers): " + ", ".join(f"{b} {n}" for b, n in cells))
                small = [b for b, n in cells if n < settings.min_group_n and b != MISSING]
                if small:
                    lines.append(f"  FLAG: age bands below min_group_n ({settings.min_group_n}): {', '.join(small)}")
    reasons: dict[str, int] = {}
    for r in plan.excluded["reason"]:
        for part in str(r).split(FLAG_SEPARATOR):
            cat = "readme_note" if part.startswith("readme_note") else part
            reasons[cat] = reasons.get(cat, 0) + 1
    lines.append(f"excluded clips: {len(plan.excluded)}"
                 + (" (by reason: " + ", ".join(f"{k} {v}" for k, v in sorted(reasons.items())) + ")" if reasons else ""))
    for d, n in plan.skipped_disabled.items():
        lines.append(f"skipped (dataset disabled in data.yaml): {d}: {n} clips")
    for h in settings.holdout:
        if h not in settings.enabled:
            lines.append(f"hold-out dataset {h} is disabled in data.yaml: skipped")
    return lines
