"""PROVISIONAL safety-threshold proposal from VALIDATION predictions (P4.8). Offline tool.

It reads a ``predictions_val.csv`` written by training, applies the streaming engine's own
distress smoothing per clip, and reports distress recall at fixed false-alarm rates with
speaker-level bootstrap confidence intervals. It PROPOSES values for configs/safety.yaml;
it never writes that file (a human sets it by hand).

What the FSM compares (src/vaani/safety/fsm.py, read only)
----------------------------------------------------------
- ``thresholds.distress_latch``: NORMAL/CAUTION -> DISTRESS_LATCH when the SMOOTHED distress
  probability (FSMInput.distress_prob, sent by the engine after smoothing) is >= the value.
- ``thresholds.caution_enter``: NORMAL -> CAUTION when the same smoothed value is >= the value.
- ``thresholds.min_confidence``: confidence (configs/streaming.yaml model.confidence =
  max_state_prob, the largest softmax state probability) below it puts the update on the
  safe branch. Rising is still allowed on the safe branch, so it does not change latching.
- ``caution_relax.below_prob`` / ``hold_s``, ``handoff.delay_s``, ``action_policy.*``,
  ``smoothing.*``, ``audio_quality.*``, ``reason_codes.*``, ``audit_log.*``: not threshold
  decisions that validation predictions can settle (reported as such, never invented).

Definitions used here
---------------------
- Window score: sigmoid(distress_logit), the engine's ``distress_prob`` (heads.py).
- Smoothing: ``vaani.streaming.aggregation.smooth_step`` itself (the engine's code), threaded
  from a fresh ``SmoothingState`` at every clip start, over the clip's windows in ``window``
  order at t = window * hop_s. Rows without a finite score are skipped, as the engine skips
  unscored updates.
- Clip score: the MAXIMUM smoothed value over the clip. False alarm is defined PER CLIP: a
  distress-0 clip whose clip score is >= the threshold. Reason: the FSM is a one-way ratchet,
  so a single smoothed value over ``distress_latch`` latches the whole call.
- Threshold at a target rate a: with n_neg distress-0 clips, k = floor(a * n_neg) false alarms
  are allowed; the threshold is the smallest multiple of 1e-4 strictly above the (k+1)-th
  highest distress-0 clip score, so at most k distress-0 clips reach it (ties included).
  Recall and false-alarm rate are computed AT that printed value.
- Bootstrap: speakers are resampled with replacement (all their clips move together); the
  threshold is re-chosen in every resample; percentile 95% intervals.

Imports nothing training-only (no adversaries, probes, losses, labels, data loaders, pipeline,
feature_provider, train).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from vaani.streaming.aggregation import SmoothingConfig, SmoothingState, smooth_step

HEADER_LINE = "PROVISIONAL: acted speech, few speakers, per-clip windows, not real calls."
REQUIRED_COLUMNS: tuple[str, ...] = ("clip_id", "speaker_id", "window", "distress_logit",
                                     "true_distress", "distress_available")
STATE_LOGIT_PREFIX = "logit_"
FA_RATES: tuple[float, ...] = (0.01, 0.05, 0.10)
MIN_SPEAKERS = 5
STEP = 1e-4  # printed threshold resolution
FORBIDDEN_OUTPUT_DIRS: tuple[str, ...] = ("configs", "src/vaani/safety")
OUTPUT_DIR = "outputs"


class CalibrationError(ValueError):
    """The input is missing, malformed or too small to support a proposal."""


# ============================================================================ output guard
def check_output_path(path: str | Path, root: str | Path) -> Path:
    """Resolve ``path``; refuse configs/, src/vaani/safety/ and anything outside outputs/."""
    p = Path(path)
    p = (Path(root) / p if not p.is_absolute() else p).resolve()
    r = Path(root).resolve()
    for d in FORBIDDEN_OUTPUT_DIRS:
        bad = (r / d).resolve()
        if p == bad or p.is_relative_to(bad):
            raise CalibrationError(f"refusing to write into {d}/ (a human edits it by hand)")
    out = (r / OUTPUT_DIR).resolve()
    if p == out or not p.is_relative_to(out):
        raise CalibrationError(f"output must be a file inside {OUTPUT_DIR}/ (git-ignored)")
    return p


# ============================================================================ loading
@dataclass(frozen=True)
class Loaded:
    """Validated rows (distress defined, finite score) plus the counts printed before computing."""

    rows: pd.DataFrame  # clip_id, speaker_id, window, p, label, confidence
    columns: tuple[str, ...]
    n_rows: int
    n_defined: int
    n_masked: int
    n_nonfinite: int
    state_columns: tuple[str, ...]


def _as_bool(col: pd.Series, name: str) -> pd.Series:
    if col.dtype == bool:
        return col
    mapped = col.astype(str).str.strip().str.lower().map({"true": True, "false": False, "1": True, "0": False})
    if mapped.isna().any():
        raise CalibrationError(f"column {name} has values other than true/false")
    return mapped.astype(bool)


def sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically stable logistic function (the engine's distress_prob = sigmoid(distress_logit))."""
    x = np.asarray(x, dtype=np.float64)
    out = np.empty_like(x)
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    e = np.exp(x[~pos])
    out[~pos] = e / (1.0 + e)
    return out


def max_softmax(logits: np.ndarray) -> np.ndarray:
    """Largest softmax probability per row (configs/streaming.yaml confidence: max_state_prob)."""
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return (e / e.sum(axis=1, keepdims=True)).max(axis=1)


def validate(df: pd.DataFrame) -> Loaded:
    """Check the columns and rows; stop with a clear message on anything unexpected."""
    columns = tuple(str(c) for c in df.columns)
    missing = [c for c in REQUIRED_COLUMNS if c not in columns]
    if missing:
        raise CalibrationError(f"missing column(s): {', '.join(missing)}")
    state_cols = tuple(c for c in columns if c.startswith(STATE_LOGIT_PREFIX))
    if len(state_cols) < 2:
        raise CalibrationError(f"need at least two {STATE_LOGIT_PREFIX}* state columns (found {len(state_cols)})")
    n_rows = len(df)
    if n_rows == 0:
        raise CalibrationError("the file has no rows")
    avail = _as_bool(df["distress_available"], "distress_available")
    d = df.loc[avail].copy()
    n_defined, n_masked = len(d), int((~avail).sum())
    if n_defined == 0:
        raise CalibrationError("zero rows with the distress label defined")
    if d["clip_id"].isna().any() or d["speaker_id"].isna().any():
        raise CalibrationError("empty clip_id or speaker_id")
    label = pd.to_numeric(d["true_distress"], errors="coerce")
    if not label.isin([0, 1]).all():
        raise CalibrationError("true_distress must be 0 or 1 where distress_available is true")
    win = pd.to_numeric(d["window"], errors="coerce")
    if win.isna().any() or (win != np.floor(win)).any() or (win < 0).any():
        raise CalibrationError("window must be a non-negative integer index")
    d = d.assign(label=label.astype(int), window=win.astype(int))
    if d.duplicated(["clip_id", "window"]).any():
        raise CalibrationError("duplicate (clip_id, window) rows: window order within a clip is ambiguous")
    per_clip = d.groupby("clip_id").agg(n_spk=("speaker_id", "nunique"), n_lab=("label", "nunique"))
    if (per_clip["n_spk"] > 1).any():
        raise CalibrationError("a clip has more than one speaker_id")
    if (per_clip["n_lab"] > 1).any():
        raise CalibrationError("a clip has more than one distress label (expected one label per clip)")
    logit = pd.to_numeric(d["distress_logit"], errors="coerce").to_numpy(dtype=np.float64)
    finite = np.isfinite(logit)
    n_nonfinite = int((~finite).sum())
    d = d.loc[finite]
    if len(d) == 0:
        raise CalibrationError("zero rows left after dropping non-finite distress_logit")
    s_logits = d[list(state_cols)].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    conf = np.full(len(d), np.nan)
    ok = np.isfinite(s_logits).all(axis=1)
    if ok.any():
        conf[ok] = max_softmax(s_logits[ok])
    rows = pd.DataFrame({"clip_id": d["clip_id"].astype(str).to_numpy(), "speaker_id": d["speaker_id"].astype(str).to_numpy(),
                         "window": d["window"].to_numpy(), "p": sigmoid(logit[finite]),
                         "label": d["label"].to_numpy(), "confidence": conf})
    n_spk = rows["speaker_id"].nunique()
    if n_spk < MIN_SPEAKERS:
        raise CalibrationError(f"only {n_spk} speaker(s) after filtering; need at least {MIN_SPEAKERS}")
    return Loaded(rows, columns, n_rows, n_defined, n_masked, n_nonfinite, state_cols)


def read_predictions(path: str | Path) -> Loaded:
    """Read the CSV (column names from its header) and validate it."""
    p = Path(path)
    if not p.is_file():
        raise CalibrationError(f"predictions file not found: {p.name}")
    return validate(pd.read_csv(p))


# ============================================================================ smoothing
def smoothing_from_safety(safety_cfg: Mapping[str, Any]) -> SmoothingConfig | None:
    """The configured smoothing, or None while configs/safety.yaml smoothing.method is null."""
    s = safety_cfg.get("smoothing") or {}
    if s.get("method") is None:
        return None
    return SmoothingConfig.from_safety_yaml(safety_cfg)


def smooth_clip(t_s: Sequence[float], p: Sequence[float], cfg: SmoothingConfig) -> list[float]:
    """Smooth ONE clip with the engine's smooth_step, from a fresh state (no carry-over)."""
    state = SmoothingState()
    out: list[float] = []
    for t, v in zip(t_s, p):
        state, s = smooth_step(state, float(t), float(v), cfg)
        out.append(s)
    return out


@dataclass(frozen=True)
class Clips:
    """One row per clip: speaker, label, window count, clip score (max smoothed)."""

    clip_id: np.ndarray
    speaker: np.ndarray
    label: np.ndarray
    n_windows: np.ndarray
    score: np.ndarray


def clip_scores(rows: pd.DataFrame, cfg: SmoothingConfig, hop_s: float) -> Clips:
    """Smooth each clip separately (state reset at every clip start) and take the max."""
    if not (isinstance(hop_s, (int, float)) and math.isfinite(hop_s) and hop_s > 0):
        raise CalibrationError("hop_s must be a positive number (configs/model.yaml window.hop_s)")
    ids, spk, lab, n, sc = [], [], [], [], []
    for cid, g in rows.sort_values(["clip_id", "window"], kind="mergesort").groupby("clip_id", sort=True):
        sm = smooth_clip((g["window"] * float(hop_s)).tolist(), g["p"].tolist(), cfg)
        ids.append(cid), spk.append(g["speaker_id"].iloc[0]), lab.append(int(g["label"].iloc[0]))
        n.append(len(g)), sc.append(max(sm))
    return Clips(np.array(ids, dtype=object), np.array(spk, dtype=object), np.array(lab, dtype=int),
                 np.array(n, dtype=int), np.array(sc, dtype=np.float64))


# ============================================================================ operating points
@dataclass(frozen=True)
class OperatingPoint:
    target_fa: float
    threshold: float | None  # None: no threshold in [0, 1] keeps false alarms at or below target
    recall: float
    fa: float
    n_tp: int
    n_pos: int
    n_fp: int
    n_neg: int


def operating_point(scores: np.ndarray, labels: np.ndarray, target_fa: float) -> OperatingPoint:
    """Recall at the lowest printable threshold whose per-clip false-alarm rate is <= target_fa."""
    scores, labels = np.asarray(scores, dtype=np.float64), np.asarray(labels, dtype=int)
    pos, neg = scores[labels == 1], scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        raise CalibrationError("need clips of both classes to compute an operating point")
    if not 0 <= target_fa < 1:
        raise CalibrationError("target false-alarm rate must be in [0, 1)")
    k = int(math.floor(target_fa * len(neg) + 1e-9))
    v = float(np.sort(neg)[::-1][k])  # (k+1)-th highest negative clip score
    # smallest multiple of 1e-4 strictly above v: only negatives ranked above v (at most k) reach it
    t = round((math.floor(v / STEP) + 1) * STEP, 4)
    if t <= v:  # float rounding at the grid
        t = round(t + STEP, 4)
    if t > 1.0:
        return OperatingPoint(target_fa, None, 0.0, 0.0, 0, len(pos), 0, len(neg))
    tp, fp = int((pos >= t).sum()), int((neg >= t).sum())
    return OperatingPoint(target_fa, t, tp / len(pos), fp / len(neg), tp, len(pos), fp, len(neg))


# ============================================================================ bootstrap
def speaker_groups(speaker: np.ndarray) -> dict[str, np.ndarray]:
    """speaker -> indices of its clips (sorted speakers, stable order)."""
    return {s: np.flatnonzero(speaker == s) for s in sorted(set(speaker.tolist()))}


def resample_indices(groups: Mapping[str, np.ndarray], drawn: Sequence[str]) -> np.ndarray:
    """All clip indices of every drawn speaker (a speaker drawn twice contributes all its clips twice)."""
    return np.concatenate([groups[s] for s in drawn]) if len(drawn) else np.array([], dtype=int)


@dataclass(frozen=True)
class Bootstrap:
    n_resamples: int
    seed: int
    n_skipped: int  # resamples with clips of only one class
    recall_ci: dict[float, tuple[float, float]]
    threshold_ci: dict[float, tuple[float, float] | None]
    n_no_threshold: dict[float, int]  # resamples where no threshold in [0, 1] met the target


def bootstrap(clips: Clips, rates: Sequence[float], n_resamples: int, seed: int) -> Bootstrap:
    """Speaker-level bootstrap of recall (and threshold) at each target false-alarm rate."""
    groups = speaker_groups(clips.speaker)
    names = list(groups)
    rng = np.random.default_rng(seed)
    rec: dict[float, list[float]] = {a: [] for a in rates}
    thr: dict[float, list[float]] = {a: [] for a in rates}
    none: dict[float, int] = {a: 0 for a in rates}
    skipped = 0
    for _ in range(n_resamples):
        drawn = [names[i] for i in rng.integers(0, len(names), size=len(names))]
        idx = resample_indices(groups, drawn)
        lab = clips.label[idx]
        if lab.min() == lab.max():
            skipped += 1
            continue
        for a in rates:
            op = operating_point(clips.score[idx], lab, a)
            rec[a].append(op.recall)
            if op.threshold is None:
                none[a] += 1
            else:
                thr[a].append(op.threshold)

    def ci(v: list[float]) -> tuple[float, float] | None:
        return (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) if v else None

    rci = {a: ci(rec[a]) or (math.nan, math.nan) for a in rates}
    return Bootstrap(n_resamples, seed, skipped, rci, {a: ci(thr[a]) for a in rates}, none)


# ============================================================================ report
def _f(x: float | None, nd: int = 4) -> str:
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{nd}f}"


def _pct(a: float) -> str:
    return f"{a * 100:g}%"


def build_report(*, source: str, loaded: Loaded, clips: Clips, smoothing_note: str, hop_s: float,
                 target_fa: float | None, rates: Sequence[float], ops: Mapping[float, OperatingPoint],
                 boot: Bootstrap) -> str:
    """The plain-text proposal. Every number comes from the arguments (computed from the file)."""
    L = [HEADER_LINE]
    L.append(f"input: {source} ({loaded.n_rows} rows)")
    L.append("columns: " + ", ".join(loaded.columns))
    L.append(f"rows: {loaded.n_rows} | distress defined: {loaded.n_defined} | masked (excluded): {loaded.n_masked}"
             f" | non-finite distress_logit (dropped): {loaded.n_nonfinite} | used: {len(loaded.rows)}")
    single = sum(1 for g in speaker_groups(clips.speaker).values() if len(set(clips.label[g].tolist())) == 1)
    n_pos, n_neg = int((clips.label == 1).sum()), int((clips.label == 0).sum())
    L.append(f"speakers: {len(set(clips.speaker.tolist()))} (with only one distress class: {single})"
             f" | clips: {len(clips.label)} (distress 1: {n_pos}, distress 0: {n_neg})")
    nw = clips.n_windows
    L.append(f"windows per clip: min {int(nw.min())}, median {_f(float(np.median(nw)), 1)}, max {int(nw.max())}"
             f" (hop {hop_s:g} s)")
    L.append(f"smoothing: {smoothing_note}")
    L.append("score: sigmoid(distress_logit) per window, smoothed per clip (state reset at each clip start);"
             " clip score = max smoothed value in the clip")
    L.append("false alarm: PER CLIP = share of distress-0 clips whose clip score >= threshold. Why: the FSM"
             " latches on the first smoothed value >= distress_latch and never steps back, so one window"
             " over the threshold is a latched call.")
    L.append(f"bootstrap: {boot.n_resamples} speaker resamples, seed {boot.seed}, threshold re-chosen per resample;"
             f" skipped (one class only): {boot.n_skipped}")
    L.append("")
    L.append("target FA | threshold | FA achieved     | recall          | recall 95% CI   | threshold 95% CI")
    for a in rates:
        op = ops[a]
        lo, hi = boot.recall_ci[a]
        tci = boot.threshold_ci[a]
        fa_s, rec_s = f"{_f(op.fa, 3)} ({op.n_fp}/{op.n_neg})", f"{_f(op.recall, 3)} ({op.n_tp}/{op.n_pos})"
        L.append(f"{_pct(a):>9} | {_f(op.threshold):>9} | {fa_s:<15} | {rec_s:<15} | {_f(lo, 3) + '-' + _f(hi, 3):<15}"
                 f" | {'n/a' if tci is None else _f(tci[0]) + '-' + _f(tci[1])}"
                 + (f" (no threshold in {boot.n_no_threshold[a]} resamples)" if boot.n_no_threshold[a] else ""))
    L.append("")
    L.append("PROPOSAL by configs/safety.yaml key (a human copies values by hand; this tool never writes it)")

    def alts(skip: float | None) -> str:
        return ", ".join(f"{_pct(a)}: {_f(ops[a].threshold)}" for a in rates if a != skip)

    if target_fa is None or target_fa not in ops:
        L.append("thresholds.distress_latch | smoothed distress >= value -> DISTRESS_LATCH | NOT PROPOSED:"
                 " operating_point.target_false_alarm_rate is not set | alternatives " + alts(None))
        latch = None
    else:
        op = ops[target_fa]
        latch = op.threshold
        L.append(f"thresholds.distress_latch | smoothed distress >= value -> DISTRESS_LATCH | "
                 + ("NOT PROPOSED: no threshold in [0, 1] meets the target" if latch is None else f"{_f(latch)}")
                 + f" | evidence: {_pct(target_fa)} row (operating_point.target_false_alarm_rate), recall"
                   f" {_f(op.recall, 3)} CI {_f(boot.recall_ci[target_fa][0], 3)}-{_f(boot.recall_ci[target_fa][1], 3)}"
                 + f" | alternatives {alts(target_fa)}")
    hi_rate = max(rates)
    cop = ops[hi_rate]
    if latch is None or cop.threshold is None or target_fa is None or hi_rate <= target_fa:
        L.append("thresholds.caution_enter | smoothed distress >= value -> CAUTION | NOT PROPOSED: needs a"
                 " distress_latch candidate and a more sensitive row than the target | alternatives " + alts(None))
    else:
        L.append(f"thresholds.caution_enter | smoothed distress >= value -> CAUTION | {_f(cop.threshold)}"
                 f" | evidence: the most sensitive row ({_pct(hi_rate)} per-clip FA, recall {_f(cop.recall, 3)});"
                 f" policy choice, must be <= distress_latch | alternatives {alts(hi_rate)}")
    conf = loaded.rows["confidence"].to_numpy()
    conf = conf[np.isfinite(conf)]
    q = " ".join(f"p{p}={_f(float(np.percentile(conf, p)), 3)}" for p in (5, 10, 25, 50)) if len(conf) else "n/a"
    L.append("thresholds.min_confidence | max state prob < value -> safe branch (does not block latching)"
             f" | NOT PROPOSED: no validation label says when confidence is too low | context only,"
             f" window confidence quantiles: {q}")
    L.append("not settable from validation predictions (left out): caution_relax.*, handoff.delay_s,"
             " action_policy.*, smoothing.*, audio_quality.*, reason_codes.*, audit_log.*, allowed_actions.*,"
             " threshold_provenance.* (filled by the human who copies the value)")
    return "\n".join(L) + "\n"
