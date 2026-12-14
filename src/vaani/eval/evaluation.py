"""Held-out evaluation at CLIP level (P8.1, task A2). Offline tool; numpy only for the numbers.

Used by scripts/evaluate.py, which builds the window predictions (the training pipeline's own
window assembly) and passes plain arrays here. This module imports nothing training-only (no
adversaries, probes, losses, labels, data loaders, pipeline, feature_provider, train) and no ASR.

Definitions (printed in every report)
-------------------------------------
- WINDOW: one 3 s model input (1 s hop), assembled exactly as in training: isolated clip, a
  zero-padded tail window, Branch B from a FRESH baseline per window (population input). Only
  usable windows count (voiced, with enough real samples for WavLM), as in training validation.
- CLIP: the clip's usable windows aggregated:
    state      = argmax of the MEAN softmax state probabilities over the clip's windows;
    arousal / valence = MEAN over the clip's windows;
    distress   = MAXIMUM over the clip's windows of sigmoid(distress_logit) (no smoothing), or,
                 for the smoothed variant, the maximum of the engine's EMA smoothing
                 (vaani.streaming.aggregation.smooth_step via vaani.eval.calibration.clip_scores).
- State metrics use the four TRAINED classes. The model has seven state heads; its prediction is
  the argmax over all seven (as training validation and the engine do), so a prediction on an
  untrained head is a miss and is counted in the confusion matrix's extra column.
- Distress threshold: chosen on VALIDATION clips only (vaani.eval.calibration.operating_point:
  at most floor(a * n_neg) validation false alarms, a = 5%), then applied UNCHANGED to the
  evaluated partition. :func:`distress_threshold` takes validation arrays only.
- CIs: speaker-level percentile bootstrap (speakers drawn with replacement; all of a speaker's
  items move together), the threshold held FIXED inside the resamples.
"""

from __future__ import annotations

import datetime as _dt
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Mapping, Sequence

import numpy as np
from scipy.stats import rankdata

from vaani.eval.calibration import CalibrationError, operating_point
from vaani.eval.metrics import ccc

HEADER = "PROVISIONAL: acted speech, few speakers, clip level"
TEST_HEADER = "TEST, run once"
STATES4: tuple[str, ...] = ("calm", "stressed", "angry", "distressed")
TARGET_FA = 0.05  # Round 1 abstract Section 8: distress recall at a fixed 5% false-alarm rate
N_BOOT = 1000
BOOT_SEED = 1234
CONFIDENCE = 0.95
LOCK_NAME = "test_used.json"
OUTPUT_DIR = "outputs"
FORBIDDEN_OUTPUT_DIRS: tuple[str, ...] = ("configs", "docs", "src/vaani/safety")
NOT_ATTEMPTED: tuple[str, ...] = ("seed 43", "seed 44", "cross-corpus test", "self-recorded set", "real calls")


class EvalError(ValueError):
    """Refused: a bad output path, the test lock, or input that cannot be evaluated."""


# ============================================================================ output guard
def check_output_path(path: str | Path, root: str | Path) -> Path:
    """Resolve ``path``; refuse configs/, docs/, src/vaani/safety/ and anything outside outputs/."""
    r = Path(root).resolve()
    p = Path(path)
    p = (r / p if not p.is_absolute() else p).resolve()
    for d in FORBIDDEN_OUTPUT_DIRS:
        bad = (r / d).resolve()
        if p == bad or p.is_relative_to(bad):
            raise EvalError(f"refusing to write into {d}/ (this tool never writes there)")
    out = (r / OUTPUT_DIR).resolve()
    if p == out or not p.is_relative_to(out):
        raise EvalError(f"output must be a file inside {OUTPUT_DIR}/ (git-ignored)")
    return p


# ============================================================================ test lock
def lock_path(root: str | Path) -> Path:
    return Path(root) / OUTPUT_DIR / LOCK_NAME


def check_test_lock(root: str | Path, *, partition: str, final: bool, allow_repeat: bool) -> str | None:
    """Refuse TEST without ``final``; refuse a repeat without ``allow_repeat``.

    Returns a warning line for an allowed repeat, else None. Never reads any data.
    """
    if partition != "test":
        return None
    if not final:
        raise EvalError("refusing to score the TEST split without --final (phase 2 only, run once)")
    lock = lock_path(root)
    if lock.exists():
        try:
            runs = json.loads(lock.read_text(encoding="utf-8")).get("runs", [])
        except (OSError, json.JSONDecodeError, AttributeError):
            runs = []
        when = ", ".join(str(r.get("utc", "?")) for r in runs) or "unknown time"
        if not allow_repeat:
            raise EvalError(f"the TEST split was already used ({when}); {LOCK_NAME} records it. "
                            "Refusing to run again; pass --allow-repeat only if a human decided to")
        return (f"WARNING: the TEST split was ALREADY USED ({when}). This is a REPEAT run (--allow-repeat); "
                "its numbers are not a first look at held-out data")
    return None


def record_test_use(root: str | Path, entry: Mapping[str, object]) -> Path:
    """Append one run to outputs/test_used.json (written BEFORE any test data is read)."""
    lock = lock_path(root)
    runs: list[object] = []
    if lock.exists():
        try:
            runs = list(json.loads(lock.read_text(encoding="utf-8")).get("runs", []))
        except (OSError, json.JSONDecodeError, AttributeError):
            runs = []
    stamp = _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    runs.append({"utc": stamp, **dict(entry)})
    lock.parent.mkdir(parents=True, exist_ok=True)
    lock.write_text(json.dumps({"format": "vaani-test-used-v1", "runs": runs}, indent=1), encoding="utf-8")
    return lock


# ============================================================================ vectorised metrics
def confusion(true_idx: np.ndarray, pred_idx: np.ndarray, n_true: int, n_pred: int) -> np.ndarray:
    """(n_true, n_pred) counts; rows = true class, columns = predicted (column n_true.. = other)."""
    t, p = np.asarray(true_idx, dtype=np.int64), np.asarray(pred_idx, dtype=np.int64)
    if t.shape != p.shape or t.ndim != 1:
        raise EvalError("true and predicted labels must be aligned 1-D arrays")
    if t.size and (t.min() < 0 or t.max() >= n_true or p.min() < 0 or p.max() >= n_pred):
        raise EvalError("label index out of range")
    return np.bincount(t * n_pred + p, minlength=n_true * n_pred).reshape(n_true, n_pred)


def recalls(cm: np.ndarray) -> np.ndarray:
    """Per true class: diagonal / row sum (NaN for a class with no support)."""
    cm = np.asarray(cm, dtype=np.float64)
    k = cm.shape[0]
    sup = cm.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(sup > 0, np.diag(cm[:, :k]) / sup, np.nan)


def uar(cm: np.ndarray) -> float:
    """Mean recall over the true classes; NaN unless every class has support."""
    r = recalls(cm)
    return float(r.mean()) if np.all(np.isfinite(r)) else math.nan


def macro_f1(cm: np.ndarray) -> float:
    """Mean F1 over the true classes (a prediction in an extra column is a miss, never a hit)."""
    cm = np.asarray(cm, dtype=np.float64)
    k = cm.shape[0]
    tp = np.diag(cm[:, :k])
    sup, pred = cm.sum(axis=1), cm[:, :k].sum(axis=0)
    if np.any(sup == 0):
        return math.nan
    denom = sup + pred  # F1 = 2 tp / (support + predicted)
    return float(np.mean(np.where(denom > 0, 2 * tp / np.where(denom > 0, denom, 1), 0.0)))


def auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Area under the ROC curve (Mann-Whitney, ties count one half); NaN without both classes."""
    s, y = np.asarray(scores, dtype=np.float64), np.asarray(labels).astype(bool)
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        return math.nan
    r = rankdata(s)
    return float((r[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def safe_ccc(t: np.ndarray, p: np.ndarray) -> float:
    try:
        return ccc(t, p)
    except ValueError:
        return math.nan


def rates_at(scores: np.ndarray, labels: np.ndarray, threshold: float | None) -> tuple[float, float]:
    """(recall, false-alarm rate) of the rule score >= threshold (no threshold: nothing fires)."""
    s, y = np.asarray(scores, dtype=np.float64), np.asarray(labels).astype(bool)
    fire = np.zeros_like(y) if threshold is None else s >= threshold
    rec = float(fire[y].mean()) if y.any() else math.nan
    fa = float(fire[~y].mean()) if (~y).any() else math.nan
    return rec, fa


# ============================================================================ bootstrap
@dataclass(frozen=True)
class Interval:
    point: float
    low: float
    high: float
    n_valid: int

    def fmt(self, nd: int = 3) -> str:
        if not math.isfinite(self.point):
            return "n/a"
        ci = "n/a" if not math.isfinite(self.low) else f"{self.low:.{nd}f}-{self.high:.{nd}f}"
        return f"{self.point:.{nd}f} [{ci}]"


def speaker_groups(speakers: Sequence[object]) -> list[np.ndarray]:
    """Indices of each speaker's items, speakers in sorted order (stable, reproducible)."""
    sp = np.asarray([str(s) for s in speakers], dtype=object)
    return [np.flatnonzero(sp == s) for s in sorted(set(sp.tolist()))]


def resample_draws(n_groups: int, n_boot: int, seed: int) -> np.ndarray:
    """(n_boot, n_groups) speaker draws with replacement from one seeded generator."""
    return np.random.default_rng(seed).integers(0, n_groups, size=(n_boot, n_groups))


def speaker_bootstrap(stat: Callable[[np.ndarray], Mapping[str, float]], speakers: Sequence[object], *,
                      n_boot: int = N_BOOT, seed: int = BOOT_SEED, confidence: float = CONFIDENCE
                      ) -> dict[str, Interval]:
    """Point estimates and percentile CIs of every value ``stat(indices)`` returns.

    A resample draws speakers with replacement and takes ALL items of each drawn speaker (a
    speaker drawn twice contributes all its items twice). A non-finite value in a resample is
    skipped for that key only (e.g. a class with no support); ``n_valid`` counts the rest.
    """
    groups = speaker_groups(speakers)
    if not groups:
        raise EvalError("no items to evaluate")
    point = dict(stat(np.concatenate(groups)))
    vals: dict[str, list[float]] = {k: [] for k in point}
    for row in resample_draws(len(groups), n_boot, seed):
        res = stat(np.concatenate([groups[g] for g in row]))
        for k in vals:
            v = float(res.get(k, math.nan))
            if math.isfinite(v):
                vals[k].append(v)
    a = (1.0 - confidence) / 2.0
    out = {}
    for k, p in point.items():
        v = vals[k]
        lo, hi = (float(np.quantile(v, a)), float(np.quantile(v, 1 - a))) if v else (math.nan, math.nan)
        out[k] = Interval(float(p), lo, hi, len(v))
    return out


# ============================================================================ items (windows or clips)
@dataclass(frozen=True)
class Items:
    """Aligned per-item arrays for one model, condition and level (window or clip).

    state_prob: (n, S) probabilities over the model's S state heads (None for a baseline with
    no state head is not allowed; baselines give probabilities over the four trained states
    padded to S). true_state: index into ``state_names`` or -1 when masked. distress: (n,)
    score in [0, 1] or NaN for no distress head; true_distress NaN when masked.
    """

    speaker: np.ndarray
    corpus: np.ndarray
    state_prob: np.ndarray
    state_names: tuple[str, ...]
    true_state: np.ndarray
    arousal: np.ndarray
    valence: np.ndarray
    true_arousal: np.ndarray
    true_valence: np.ndarray
    distress: np.ndarray
    distress_smoothed: np.ndarray
    true_distress: np.ndarray

    def subset(self, idx: np.ndarray) -> Items:
        return Items(*(getattr(self, f)[idx] if f != "state_names" else self.state_names
                       for f in self.__dataclass_fields__))


def state_targets(items: Items) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(mask of items with a trained-state label, true index 0..3, predicted column 0..4).

    Column 4 = "a state head that was not trained" (argmax outside the four trained states).
    """
    pos = {n: i for i, n in enumerate(items.state_names)}
    four = [pos[s] for s in STATES4]
    to4 = np.full(len(items.state_names), 4, dtype=np.int64)
    to4[four] = np.arange(4)
    ts = items.true_state.astype(np.int64)
    mask = (ts >= 0) & np.isin(ts, four)
    true4 = to4[np.where(mask, ts, four[0])]
    pred4 = to4[np.argmax(items.state_prob, axis=1)]
    return mask, true4, pred4


def state_stat(items: Items) -> Callable[[np.ndarray], dict[str, float]]:
    mask, true4, pred4 = state_targets(items)

    def stat(idx: np.ndarray) -> dict[str, float]:
        i = idx[mask[idx]]
        cm = confusion(true4[i], pred4[i], 4, 5)
        r = recalls(cm)
        return {"uar": uar(cm), "macro_f1": macro_f1(cm), **{f"recall_{s}": float(r[k]) for k, s in enumerate(STATES4)}}
    return stat


def state_confusion(items: Items) -> np.ndarray:
    mask, true4, pred4 = state_targets(items)
    return confusion(true4[mask], pred4[mask], 4, 5)


def av_stat(items: Items) -> Callable[[np.ndarray], dict[str, float]]:
    ma = np.isfinite(items.true_arousal) & np.isfinite(items.arousal)
    mv = np.isfinite(items.true_valence) & np.isfinite(items.valence)

    def stat(idx: np.ndarray) -> dict[str, float]:
        a, v = idx[ma[idx]], idx[mv[idx]]
        return {"ccc_arousal": safe_ccc(items.true_arousal[a], items.arousal[a]) if len(a) >= 2 else math.nan,
                "ccc_valence": safe_ccc(items.true_valence[v], items.valence[v]) if len(v) >= 2 else math.nan}
    return stat


def distress_stat(scores: np.ndarray, labels: np.ndarray, threshold: float | None
                  ) -> Callable[[np.ndarray], dict[str, float]]:
    """Recall and false-alarm rate at a FIXED threshold, and AUROC (labels: 0/1, NaN = masked)."""
    defined = np.isfinite(labels) & np.isfinite(scores)

    def stat(idx: np.ndarray) -> dict[str, float]:
        i = idx[defined[idx]]
        rec, fa = rates_at(scores[i], labels[i], threshold)
        return {"recall": rec, "fa": fa, "auroc": auroc(scores[i], labels[i])}
    return stat


# ============================================================================ distress threshold
def distress_threshold(val_scores: np.ndarray, val_labels: np.ndarray, target_fa: float = TARGET_FA) -> float | None:
    """Threshold from VALIDATION clip scores only (calibration.operating_point). Masked (NaN)
    labels are excluded. None: no threshold in [0, 1] meets the target."""
    s, y = np.asarray(val_scores, dtype=np.float64), np.asarray(val_labels, dtype=np.float64)
    keep = np.isfinite(s) & np.isfinite(y)
    try:
        return operating_point(s[keep], y[keep].astype(int), target_fa).threshold
    except CalibrationError as exc:
        raise EvalError(f"validation distress threshold: {exc}") from exc


# ============================================================================ clip aggregation
def aggregate_clips(clip_id: np.ndarray, window: np.ndarray, speaker: np.ndarray, corpus: np.ndarray,
                    state_prob: np.ndarray, state_names: Sequence[str], true_state: np.ndarray,
                    arousal: np.ndarray, valence: np.ndarray, true_arousal: np.ndarray, true_valence: np.ndarray,
                    distress: np.ndarray, true_distress: np.ndarray, *,
                    smooth: Callable[[Sequence[float]], Sequence[float]] | None = None) -> tuple[Items, np.ndarray]:
    """Window arrays -> (clip Items, clip ids in sorted order). See the module docstring.

    ``smooth`` maps one clip's window distress values (in window order) to smoothed values;
    the clip's smoothed score is their maximum. None: the smoothed column equals the raw max.
    """
    cid = np.asarray(clip_id, dtype=object)
    order = np.lexsort((np.asarray(window), cid))
    cid_sorted = cid[order]
    uniq, start = np.unique(cid_sorted, return_index=True)
    bounds = list(start) + [len(order)]
    n = len(uniq)
    s = state_prob.shape[1]
    out = {k: np.full(n, np.nan) for k in ("a", "v", "ta", "tv", "d", "ds", "td")}
    probs = np.zeros((n, s))
    ts = np.full(n, -1, dtype=np.int64)
    spk = np.empty(n, dtype=object)
    cor = np.empty(n, dtype=object)
    for c in range(n):
        w = order[bounds[c]:bounds[c + 1]]
        if len({str(x) for x in speaker[w]}) != 1 or len(set(np.asarray(true_state)[w].tolist())) != 1:
            raise EvalError("a clip has more than one speaker or state label")
        spk[c], cor[c], ts[c] = speaker[w[0]], corpus[w[0]], int(true_state[w[0]])
        probs[c] = state_prob[w].mean(axis=0)
        out["a"][c], out["v"][c] = float(np.mean(arousal[w])), float(np.mean(valence[w]))
        out["ta"][c], out["tv"][c], out["td"][c] = true_arousal[w[0]], true_valence[w[0]], true_distress[w[0]]
        d = np.asarray(distress[w], dtype=np.float64)
        if np.all(np.isfinite(d)):
            out["d"][c] = float(d.max())
            out["ds"][c] = float(max(smooth(d.tolist()))) if smooth is not None else float(d.max())
    items = Items(spk, cor, probs, tuple(state_names), ts, out["a"], out["v"], out["ta"], out["tv"],
                  out["d"], out["ds"], out["td"])
    return items, uniq


# ============================================================================ evaluation of one block
@dataclass
class Block:
    """Results for one model x condition x corpus x level."""

    n_items: int
    n_speakers: int
    n_state: int
    n_arousal: int
    n_valence: int
    n_distress: int
    n_distress_masked: int
    state: dict[str, Interval] = field(default_factory=dict)
    av: dict[str, Interval] = field(default_factory=dict)
    distress: dict[str, dict[str, Interval]] = field(default_factory=dict)  # "raw" / "ema0.3"
    confusion: np.ndarray | None = None


def evaluate_block(items: Items, thresholds: Mapping[str, float | None], *, has_av: bool, has_distress: bool,
                   n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> Block:
    """All metrics for one set of items. ``thresholds``: {"raw": t, "ema0.3": t} from VALIDATION."""
    mask, _, _ = state_targets(items)
    td = items.true_distress
    blk = Block(len(items.speaker), len(set(map(str, items.speaker))), int(mask.sum()),
                int(np.isfinite(items.true_arousal).sum()), int(np.isfinite(items.true_valence).sum()),
                int(np.isfinite(td).sum()), int((~np.isfinite(td)).sum()))
    blk.state = speaker_bootstrap(state_stat(items), items.speaker, n_boot=n_boot, seed=seed)
    blk.confusion = state_confusion(items)
    if has_av:
        blk.av = speaker_bootstrap(av_stat(items), items.speaker, n_boot=n_boot, seed=seed)
    if has_distress:
        for key, scores in (("raw", items.distress), ("ema0.3", items.distress_smoothed)):
            if key in thresholds:
                blk.distress[key] = speaker_bootstrap(distress_stat(scores, td, thresholds[key]), items.speaker,
                                                      n_boot=n_boot, seed=seed)
    return blk


# ============================================================================ paired clean vs telephony
PAIRED_METRICS: tuple[str, ...] = ("uar", "macro_f1", "ccc_arousal", "ccc_valence", "recall", "fa", "auroc")


def paired_stat(clean: Items, tel: Items, threshold: float | None, *, has_av: bool, has_distress: bool
                ) -> Callable[[np.ndarray], dict[str, float]]:
    """Metrics on the SAME clips in both conditions (row i of ``clean`` and ``tel`` is one clip)
    and their difference telephony - clean. Distress uses ONE threshold for both conditions."""
    if len(clean.speaker) != len(tel.speaker) or not np.array_equal(clean.speaker.astype(str), tel.speaker.astype(str)):
        raise EvalError("paired items must be the same clips in the same order")
    fns = {}
    for cond, it in (("clean", clean), ("telephony", tel)):
        fs = [state_stat(it)]
        if has_av:
            fs.append(av_stat(it))
        if has_distress:
            fs.append(distress_stat(it.distress, it.true_distress, threshold))
        fns[cond] = fs

    def stat(idx: np.ndarray) -> dict[str, float]:
        res: dict[str, float] = {}
        vals = {c: {k: v for f in fs for k, v in f(idx).items()} for c, fs in fns.items()}
        for k in PAIRED_METRICS:
            if k in vals["clean"]:
                res[f"{k}_clean"], res[f"{k}_telephony"] = vals["clean"][k], vals["telephony"][k]
                res[f"{k}_diff"] = vals["telephony"][k] - vals["clean"][k]
        return res
    return stat


def pair_indices(clean_ids: np.ndarray, tel_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Positions of the clips usable in BOTH conditions, aligned (sorted clip order)."""
    common = np.intersect1d(np.asarray(clean_ids, dtype=str), np.asarray(tel_ids, dtype=str))
    ci = {c: i for i, c in enumerate(np.asarray(clean_ids, dtype=str))}
    ti = {c: i for i, c in enumerate(np.asarray(tel_ids, dtype=str))}
    return np.array([ci[c] for c in common], dtype=int), np.array([ti[c] for c in common], dtype=int)


# ============================================================================ prediction cache (fairness, later analyses)
CACHE_KEYS: tuple[str, ...] = ("partition", "condition", "level", "model", "clip_id", "window", "speaker", "corpus",
                               "gender", "age_band", "true_state", "true_arousal", "true_valence", "true_distress",
                               "arousal", "valence", "distress", "distress_ema")
PROB_PREFIX = "prob_"


def prediction_frame(items: Items, *, partition: str, condition: str, level: str, model: str,
                     clip_id: np.ndarray, window: np.ndarray | None,
                     gender: np.ndarray, age_band: np.ndarray) -> "pd.DataFrame":
    """One row per item: labels (true_state as a name, empty when masked), outputs, groups."""
    import pandas as pd

    n = len(items.speaker)
    names = np.array(list(items.state_names) + [""], dtype=object)
    df = pd.DataFrame({
        "partition": partition, "condition": condition, "level": level, "model": model,
        "clip_id": np.asarray(clip_id, dtype=object), "window": np.full(n, -1) if window is None else np.asarray(window),
        "speaker": items.speaker, "corpus": items.corpus, "gender": np.asarray(gender, dtype=object),
        "age_band": np.asarray(age_band, dtype=object), "true_state": names[items.true_state],
        "true_arousal": items.true_arousal, "true_valence": items.true_valence, "true_distress": items.true_distress,
        "arousal": items.arousal, "valence": items.valence, "distress": items.distress,
        "distress_ema": items.distress_smoothed})
    for j, s in enumerate(items.state_names):
        df[f"{PROB_PREFIX}{s}"] = items.state_prob[:, j]
    return df


def read_prediction_cache(path: str | Path) -> "pd.DataFrame":
    """Read a cache written by scripts/evaluate.py; refuse a file without the expected columns."""
    import pandas as pd

    p = Path(path)
    if not p.is_file():
        raise EvalError(f"prediction cache not found: {p.name}")
    df = pd.read_csv(p, keep_default_na=False, na_values=[""], dtype={"clip_id": str, "speaker": str,
                     "corpus": str, "gender": str, "age_band": str, "true_state": str, "model": str})
    missing = [c for c in CACHE_KEYS if c not in df.columns]
    if missing or not any(c.startswith(PROB_PREFIX) for c in df.columns):
        raise EvalError(f"not a prediction cache (missing {missing or 'prob_* columns'})")
    return df


def items_from_cache(df: "pd.DataFrame", *, model: str, condition: str, level: str) -> tuple[Items, "pd.DataFrame"]:
    """Rows of one model, condition and level -> (Items, the selected rows for group columns)."""
    sel = df[(df["model"] == model) & (df["condition"] == condition) & (df["level"] == level)].reset_index(drop=True)
    if sel.empty:
        raise EvalError(f"no cached rows for {model} / {condition} / {level}")
    names = tuple(c[len(PROB_PREFIX):] for c in sel.columns if c.startswith(PROB_PREFIX))
    pos = {s: i for i, s in enumerate(names)}
    ts = np.array([pos[s] if isinstance(s, str) and s in pos else -1 for s in sel["true_state"]], dtype=np.int64)
    f = lambda c: sel[c].to_numpy(dtype=np.float64)  # noqa: E731
    items = Items(sel["speaker"].to_numpy(dtype=object), sel["corpus"].to_numpy(dtype=object),
                  sel[[f"{PROB_PREFIX}{s}" for s in names]].to_numpy(dtype=np.float64), names, ts,
                  f("arousal"), f("valence"), f("true_arousal"), f("true_valence"), f("distress"),
                  f("distress_ema"), f("true_distress"))
    return items, sel


# ============================================================================ report helpers
def fmt_threshold(t: float | None) -> str:
    return "none in [0, 1]" if t is None else f"{t:.4f}"


def confusion_lines(cm: np.ndarray) -> list[str]:
    head = "true \\ predicted | " + " | ".join(f"{s:>10}" for s in STATES4) + " | untrained head"
    lines = [head]
    for k, s in enumerate(STATES4):
        lines.append(f"{s:>16} | " + " | ".join(f"{int(v):>10}" for v in cm[k, :4]) + f" | {int(cm[k, 4]):>14}")
    return lines


def definitions_lines(hop_s: float) -> list[str]:
    return [
        "DEFINITIONS",
        f"- window: one 3 s model input every {hop_s:g} s, assembled as in training (isolated clip, zero-padded tail,"
        " Branch B from a fresh baseline per window = population input); only usable windows (voiced, enough real"
        " samples) count, as in training validation.",
        "- clip: state = argmax of the MEAN state probabilities over the clip's windows; arousal/valence = MEAN;"
        " distress = MAXIMUM over windows of sigmoid(distress_logit) ('raw'), or the maximum of the engine's EMA"
        " (alpha 0.3, state reset per clip) ('ema0.3').",
        "- state: UAR, per-class recall and macro-F1 over the four TRAINED classes (calm, stressed, angry, distressed);"
        " chance UAR 0.25. The model's prediction is the argmax over all seven heads (as in training validation and"
        " the engine): a prediction on an untrained head is a miss (last confusion column).",
        "- distress (labels are a PROXY): ONE threshold per model at a 5% per-clip false-alarm rate, chosen on CLEAN"
        " VALIDATION clips only (vaani.eval.calibration.operating_point), applied unchanged to clean AND telephony;"
        " masked rows excluded. A threshold re-chosen on telephony validation is shown only as a secondary row"
        " (re-calibrated per condition, not deployable).",
        "- telephony coverage: each condition is scored on its OWN usable clips (counts stated); a PAIRED comparison"
        " uses only the clips usable in both conditions.",
        f"- CIs: speaker-level percentile bootstrap, {N_BOOT} resamples, seed {BOOT_SEED}, 95%; speakers drawn with"
        " replacement, all of a speaker's items move together; the distress threshold is held fixed in resamples.",
        "- every table says whether its numbers are per CLIP or per WINDOW.",
    ]


def what_not_shown_lines() -> list[str]:
    return [
        "WHAT THESE NUMBERS DO NOT SHOW",
        "Acted speech from two corpora (CREMA-D, RAVDESS), few speakers, short isolated clips: not real collection"
        " calls, not spontaneous speech, not Indian English or Hindi. State labels are mapped from acted emotion"
        " categories, arousal/valence are DERIVED from those categories, and distress is a PROXY label, so"
        " 'recall' means agreement with a proxy, not detection of real distress. Telephony is simulated (G.711,"
        " band-limit, synthetic noise), not a real phone line. Clip-level numbers say nothing about a live call,"
        " where the engine uses smoothing, a caller baseline and the safety FSM. With few speakers per corpus the"
        " intervals are wide; RAVDESS rows rest on very few speakers. One training seed only.",
    ]
