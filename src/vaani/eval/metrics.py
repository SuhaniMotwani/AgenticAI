"""Evaluation metrics (PROJECT_GUIDE.md Section 3.5, prompt P3.3).

All functions are plain numpy, deterministic given their inputs (bootstrap: given a seed),
and validate their inputs: bad shapes, NaN/Inf or impossible arguments raise ValueError
instead of silently producing a number. Settings that affect reported results (number of
bins, bootstrap resamples, confidence level, seed, minimum group size) are REQUIRED
arguments with no defaults; callers read them from configs/*.yaml.

Contents
--------
- ccc: Lin's concordance correlation coefficient (arousal/valence, M1/M2).
- uar, per_class_recall, confusion_matrix, uar_from_confusion: unweighted average recall (M3).
- threshold_at_far, recall_at_far: distress recall at a stated false-alarm rate (M5). The
  threshold is chosen on VALIDATION arrays only and then applied unchanged to TEST arrays.
- calibration_bins, ece: binary expected calibration error + reliability-diagram data.
- bootstrap_ci: percentile bootstrap CI, optionally resampling whole clusters (speakers).
- per_group: metric per subgroup, flags small groups, max-min gap (M6 fairness).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Hashable, Mapping, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

# ---------------------------------------------------------------------------
# Input helpers
# ---------------------------------------------------------------------------


def _float_1d(x: ArrayLike, name: str, min_len: int = 1) -> NDArray[np.float64]:
    """Return ``x`` as a finite 1-D float array of length >= min_len, else raise."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1-D, got shape {arr.shape}")
    if arr.size < min_len:
        raise ValueError(f"{name} needs at least {min_len} value(s), got {arr.size}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains NaN or Inf")
    return arr


def _binary_1d(y: ArrayLike, name: str) -> NDArray[np.bool_]:
    """Return binary labels (0/1 or bool) as a bool array, else raise."""
    arr = np.asarray(y)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"{name} must be a non-empty 1-D array")
    if arr.dtype == np.bool_:
        return arr
    values = set(np.unique(arr).tolist())
    if not values <= {0, 1}:
        raise ValueError(f"{name} must contain only 0/1 or booleans, got {sorted(values)}")
    return arr.astype(bool)


def _same_length(*pairs: tuple[str, np.ndarray]) -> None:
    lengths = {name: len(a) for name, a in pairs}
    if len(set(lengths.values())) != 1:
        raise ValueError(f"length mismatch: {lengths}")


# ---------------------------------------------------------------------------
# CCC
# ---------------------------------------------------------------------------


def ccc(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Lin's concordance correlation coefficient.

    CCC = 2 cov(t, p) / (var(t) + var(p) + (mean(t) - mean(p))^2), with population
    (ddof=0) moments. 1 = perfect agreement, 0 = none, -1 = perfect inverse agreement.

    Returns NaN if undefined (both arrays constant and equal: the denominator is 0).
    """
    t = _float_1d(y_true, "y_true", min_len=2)
    p = _float_1d(y_pred, "y_pred", min_len=2)
    _same_length(("y_true", t), ("y_pred", p))
    mt, mp = t.mean(), p.mean()
    cov = float(np.mean((t - mt) * (p - mp)))
    denom = float(t.var() + p.var() + (mt - mp) ** 2)
    return math.nan if denom == 0.0 else 2.0 * cov / denom


# ---------------------------------------------------------------------------
# UAR
# ---------------------------------------------------------------------------


def _labels_1d(y: ArrayLike, name: str) -> np.ndarray:
    arr = np.asarray(y)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"{name} must be a non-empty 1-D array")
    return arr


def confusion_matrix(y_true: ArrayLike, y_pred: ArrayLike, labels: Sequence[Hashable]) -> NDArray[np.int64]:
    """Counts with rows = true class, columns = predicted class, in ``labels`` order.

    Every true AND predicted label must be in ``labels`` (otherwise ValueError), so row
    sums always equal class support.
    """
    t, p = _labels_1d(y_true, "y_true"), _labels_1d(y_pred, "y_pred")
    _same_length(("y_true", t), ("y_pred", p))
    index = {lab: i for i, lab in enumerate(labels)}
    if len(index) != len(labels):
        raise ValueError("labels must be unique")
    unknown = (set(t.tolist()) | set(p.tolist())) - set(index)
    if unknown:
        raise ValueError(f"labels not in `labels`: {sorted(map(str, unknown))}")
    cm = np.zeros((len(labels), len(labels)), dtype=np.int64)
    for ti, pi in zip(t.tolist(), p.tolist()):
        cm[index[ti], index[pi]] += 1
    return cm


def uar_from_confusion(cm: ArrayLike) -> float:
    """Mean of per-class recall (diagonal / row sum) over classes with support > 0."""
    m = np.asarray(cm, dtype=np.float64)
    if m.ndim != 2 or m.shape[0] != m.shape[1] or m.shape[0] == 0:
        raise ValueError("confusion matrix must be square and non-empty")
    if np.any(m < 0) or not np.all(np.isfinite(m)):
        raise ValueError("confusion matrix must contain finite non-negative counts")
    support = m.sum(axis=1)
    if not np.any(support > 0):
        raise ValueError("confusion matrix has no samples")
    recalls = np.diag(m)[support > 0] / support[support > 0]
    return float(recalls.mean())


def per_class_recall(
    y_true: ArrayLike, y_pred: ArrayLike, labels: Sequence[Hashable] | None = None
) -> dict[Hashable, float]:
    """Recall per class. ``labels`` defaults to the classes present in y_true.

    Support is counted from y_true; a prediction of any other value (including one outside
    ``labels``) counts as a miss. Raises ValueError if a given label has no true samples.
    """
    t, p = _labels_1d(y_true, "y_true"), _labels_1d(y_pred, "y_pred")
    _same_length(("y_true", t), ("y_pred", p))
    labs = list(np.unique(t).tolist()) if labels is None else list(labels)
    if len(set(labs)) != len(labs):
        raise ValueError("labels must be unique")
    recalls: dict[Hashable, float] = {}
    for lab in labs:
        mask = t == lab
        support = int(mask.sum())
        if support == 0:
            raise ValueError(f"no true samples for label {lab!r}: recall undefined")
        recalls[lab] = float((p[mask] == lab).sum() / support)
    return recalls


def uar(y_true: ArrayLike, y_pred: ArrayLike, labels: Sequence[Hashable] | None = None) -> float:
    """Unweighted average recall (= macro recall = balanced accuracy)."""
    return float(np.mean(list(per_class_recall(y_true, y_pred, labels).values())))


# ---------------------------------------------------------------------------
# Recall at a fixed false-alarm rate
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OperatingPoint:
    """Distress operating point. Decision rule: positive if score >= threshold.

    The threshold was chosen on validation data only; test values are what it achieves
    on test data (test FAR may exceed the target: report it, do not re-tune).
    """

    threshold: float
    target_far: float
    val_far: float
    val_recall: float
    test_far: float
    test_recall: float
    n_test_pos: int
    n_test_neg: int


def threshold_at_far(scores: ArrayLike, labels: ArrayLike, target_far: float) -> float:
    """Lowest threshold whose false-alarm rate on THESE (validation) arrays is <= target_far.

    FAR = fraction of negatives with score >= threshold. Lowest threshold = highest recall
    subject to the FAR constraint. With k = floor(target_far * n_neg) allowed false
    alarms, the threshold is the smallest float strictly above the (k+1)-th highest
    negative score (so tied negative scores are never split).

    Args:
        scores: Validation scores (higher = more likely distress).
        labels: Validation binary labels (1 = distress).
        target_far: Allowed false-alarm rate in [0, 1).
    """
    s = _float_1d(scores, "scores")
    y = _binary_1d(labels, "labels")
    _same_length(("scores", s), ("labels", y))
    if not (isinstance(target_far, (int, float)) and 0.0 <= target_far < 1.0):
        raise ValueError("target_far must be in [0, 1)")
    neg = np.sort(s[~y])[::-1]
    if neg.size == 0 or y.sum() == 0:
        raise ValueError("validation data needs both positive and negative samples")
    k = math.floor(target_far * neg.size + 1e-12)  # tolerance for float products like 0.1*10
    return float(np.nextafter(neg[k], np.inf)) if k < neg.size else -math.inf


def _far_recall(s: np.ndarray, y: np.ndarray, threshold: float) -> tuple[float, float]:
    pred = s >= threshold
    n_neg, n_pos = int((~y).sum()), int(y.sum())
    far = float(pred[~y].sum() / n_neg) if n_neg else math.nan
    rec = float(pred[y].sum() / n_pos) if n_pos else math.nan
    return far, rec


def recall_at_far(
    val_scores: ArrayLike,
    val_labels: ArrayLike,
    test_scores: ArrayLike,
    test_labels: ArrayLike,
    target_far: float,
) -> OperatingPoint:
    """Choose the threshold on validation at ``target_far``, apply it once to test.

    Test FAR or recall is NaN if the test set has no negatives or no positives.
    """
    threshold = threshold_at_far(val_scores, val_labels, target_far)
    vs, vy = _float_1d(val_scores, "val_scores"), _binary_1d(val_labels, "val_labels")
    ts, ty = _float_1d(test_scores, "test_scores"), _binary_1d(test_labels, "test_labels")
    _same_length(("test_scores", ts), ("test_labels", ty))
    val_far, val_recall = _far_recall(vs, vy, threshold)
    test_far, test_recall = _far_recall(ts, ty, threshold)
    return OperatingPoint(
        threshold=threshold,
        target_far=float(target_far),
        val_far=val_far,
        val_recall=val_recall,
        test_far=test_far,
        test_recall=test_recall,
        n_test_pos=int(ty.sum()),
        n_test_neg=int((~ty).sum()),
    )


# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CalibrationBins:
    """Reliability-diagram data: equal-width bins over [0, 1]; empty bins have NaN means."""

    edges: NDArray[np.float64]
    counts: NDArray[np.int64]
    mean_confidence: NDArray[np.float64]
    observed_rate: NDArray[np.float64]


def calibration_bins(probs: ArrayLike, labels: ArrayLike, n_bins: int) -> CalibrationBins:
    """Bin predicted probabilities of the POSITIVE class into ``n_bins`` equal-width bins.

    Bin i covers [i/n, (i+1)/n); the last bin also includes 1.0.
    """
    p = _float_1d(probs, "probs")
    y = _binary_1d(labels, "labels")
    _same_length(("probs", p), ("labels", y))
    if np.any((p < 0) | (p > 1)):
        raise ValueError("probs must be in [0, 1]")
    if isinstance(n_bins, bool) or not isinstance(n_bins, int) or n_bins < 1:
        raise ValueError("n_bins must be an integer >= 1")
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.minimum((p * n_bins).astype(np.int64), n_bins - 1)
    counts = np.bincount(idx, minlength=n_bins).astype(np.int64)
    sum_p = np.bincount(idx, weights=p, minlength=n_bins)
    sum_y = np.bincount(idx, weights=y.astype(np.float64), minlength=n_bins)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean_conf = np.where(counts > 0, sum_p / counts, np.nan)
        rate = np.where(counts > 0, sum_y / counts, np.nan)
    return CalibrationBins(edges=edges, counts=counts, mean_confidence=mean_conf, observed_rate=rate)


def ece(probs: ArrayLike, labels: ArrayLike, n_bins: int) -> float:
    """Binary expected calibration error: sum over bins of (n_b / n) * |rate_b - conf_b|."""
    bins = calibration_bins(probs, labels, n_bins)
    used = bins.counts > 0
    weights = bins.counts[used] / bins.counts.sum()
    return float(np.sum(weights * np.abs(bins.observed_rate[used] - bins.mean_confidence[used])))


# ---------------------------------------------------------------------------
# Bootstrap
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BootstrapResult:
    """Point estimate on the full data + percentile bootstrap CI.

    n_valid counts resamples where the metric was defined (e.g. a resample missing a class
    makes UAR undefined; such resamples are skipped and NOT counted as valid).
    """

    point: float
    low: float
    high: float
    confidence: float
    n_resamples: int
    n_valid: int


def bootstrap_ci(
    metric: Callable[..., float],
    arrays: Sequence[ArrayLike],
    *,
    n_resamples: int,
    confidence: float,
    seed: int,
    clusters: ArrayLike | None = None,
) -> BootstrapResult:
    """Percentile bootstrap CI for ``metric(*arrays)``.

    Args:
        metric: Function of the arrays (same length, aligned), e.g. ``ccc``.
        arrays: Aligned arrays resampled with the SAME indices.
        n_resamples: Number of bootstrap resamples (from config).
        confidence: e.g. 0.95 (from config).
        seed: RNG seed (from config) for reproducibility.
        clusters: Optional cluster id per sample (e.g. speaker_id). If given, whole
            clusters are resampled with replacement, which respects within-speaker
            correlation (wider, more honest CIs for speaker-independent evaluation).
    """
    if isinstance(n_resamples, bool) or not isinstance(n_resamples, int) or n_resamples < 1:
        raise ValueError("n_resamples must be an integer >= 1")
    if not (isinstance(confidence, float) and 0.0 < confidence < 1.0):
        raise ValueError("confidence must be a float in (0, 1)")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    arrs = [np.asarray(a) for a in arrays]
    if not arrs or any(a.ndim != 1 for a in arrs) or len({len(a) for a in arrs}) != 1:
        raise ValueError("arrays must be one or more aligned 1-D arrays of equal length")
    n = len(arrs[0])
    if n == 0:
        raise ValueError("arrays are empty")
    point = float(metric(*arrs))

    if clusters is None:
        groups = [np.array([i]) for i in range(n)]
    else:
        c = np.asarray(clusters)
        if c.ndim != 1 or len(c) != n:
            raise ValueError("clusters must be 1-D and aligned with arrays")
        groups = [np.flatnonzero(c == u) for u in np.unique(c)]

    rng = np.random.default_rng(seed)
    stats: list[float] = []
    for _ in range(n_resamples):
        picks = rng.integers(0, len(groups), size=len(groups))
        idx = np.concatenate([groups[g] for g in picks])
        try:
            value = float(metric(*(a[idx] for a in arrs)))
        except ValueError:
            continue
        if math.isfinite(value):
            stats.append(value)
    if not stats:
        return BootstrapResult(point, math.nan, math.nan, confidence, n_resamples, 0)
    alpha = (1.0 - confidence) / 2.0
    low, high = np.quantile(np.asarray(stats), [alpha, 1.0 - alpha])
    return BootstrapResult(point, float(low), float(high), confidence, n_resamples, len(stats))


# ---------------------------------------------------------------------------
# Per-group breakdown (fairness)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GroupResult:
    """Metric for one subgroup. ``too_small`` groups are reported but excluded from the gap."""

    n: int
    value: float
    too_small: bool


@dataclass(frozen=True)
class GroupBreakdown:
    """Per-group results and the max-min gap over groups that are large enough."""

    groups: Mapping[Hashable, GroupResult]
    gap: float
    best_group: Hashable | None
    worst_group: Hashable | None


def per_group(
    metric: Callable[..., float],
    arrays: Sequence[ArrayLike],
    groups: ArrayLike,
    *,
    min_n: int,
    higher_is_better: bool = True,
) -> GroupBreakdown:
    """Compute ``metric`` per subgroup (e.g. gender, age band, language).

    Args:
        metric: Function of the aligned arrays, e.g. ``uar``.
        arrays: Aligned arrays (e.g. y_true, y_pred).
        groups: Group label per sample. Used for REPORTING only, never as a model input.
        min_n: Groups with fewer samples are flagged ``too_small`` and excluded from the gap
            (from config, data.yaml subgroups.min_group_n).
        higher_is_better: Defines best/worst group (True for CCC/UAR/recall).

    A metric that is undefined for a group (raises ValueError or returns NaN) gives NaN for
    that group, which is also excluded from the gap.
    """
    if isinstance(min_n, bool) or not isinstance(min_n, int) or min_n < 1:
        raise ValueError("min_n must be an integer >= 1")
    arrs = [np.asarray(a) for a in arrays]
    g = np.asarray(groups)
    if g.ndim != 1 or not arrs or any(a.ndim != 1 or len(a) != len(g) for a in arrs):
        raise ValueError("groups and arrays must be aligned 1-D arrays")
    results: dict[Hashable, GroupResult] = {}
    for label in np.unique(g).tolist():
        mask = g == label
        n = int(mask.sum())
        try:
            value = float(metric(*(a[mask] for a in arrs)))
        except ValueError:
            value = math.nan
        results[label] = GroupResult(n=n, value=value, too_small=n < min_n)
    eligible = {k: r.value for k, r in results.items() if not r.too_small and math.isfinite(r.value)}
    if len(eligible) < 2:
        return GroupBreakdown(results, math.nan, None, None)
    best = (max if higher_is_better else min)(eligible, key=lambda k: eligible[k])
    worst = (min if higher_is_better else max)(eligible, key=lambda k: eligible[k])
    return GroupBreakdown(results, abs(eligible[best] - eligible[worst]), best, worst)


__all__: list[str] = [
    "BootstrapResult", "CalibrationBins", "GroupBreakdown", "GroupResult", "OperatingPoint",
    "bootstrap_ci", "calibration_bins", "ccc", "confusion_matrix", "ece", "per_class_recall",
    "per_group", "recall_at_far", "threshold_at_far", "uar", "uar_from_confusion",
]
