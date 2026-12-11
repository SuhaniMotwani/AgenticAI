"""Tests for src/vaani/eval/metrics.py with HAND-COMPUTED expected values.

Every expected number below is worked out in the comment next to it.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from vaani.eval.metrics import (
    bootstrap_ci,
    calibration_bins,
    ccc,
    confusion_matrix,
    ece,
    per_class_recall,
    per_group,
    recall_at_far,
    threshold_at_far,
    uar,
    uar_from_confusion,
)

# --- CCC -------------------------------------------------------------------------------


def test_ccc_identical_is_one() -> None:
    assert ccc([0.1, -0.5, 0.9, 0.3], [0.1, -0.5, 0.9, 0.3]) == pytest.approx(1.0)


def test_ccc_perfect_inverse_is_minus_one() -> None:
    # t=[1,2,3], p=[3,2,1]: means 2,2; var 2/3 each; cov=-2/3 -> 2(-2/3)/(4/3) = -1
    assert ccc([1, 2, 3], [3, 2, 1]) == pytest.approx(-1.0)


def test_ccc_penalises_offset() -> None:
    # t=[1,2,3], p=[2,3,4]: cov=2/3, var 2/3 each, (mean diff)^2=1 -> (4/3)/(4/3+1) = 4/7
    # (Pearson r would be 1.0 here)
    assert ccc([1, 2, 3], [2, 3, 4]) == pytest.approx(4 / 7)


def test_ccc_penalises_scale() -> None:
    # t=[1,2,3], p=[2,4,6]: means 2,4; var_t=2/3, var_p=8/3, cov=4/3, diff^2=4
    # -> (8/3) / (2/3 + 8/3 + 4) = (8/3)/(22/3) = 4/11
    assert ccc([1, 2, 3], [2, 4, 6]) == pytest.approx(4 / 11)


def test_ccc_constant_prediction_is_zero() -> None:
    # p constant at mean(t): cov=0 -> 0
    assert ccc([1, 2, 3], [2, 2, 2]) == pytest.approx(0.0)


def test_ccc_undefined_when_both_constant_and_equal() -> None:
    assert math.isnan(ccc([0.5, 0.5], [0.5, 0.5]))


@pytest.mark.parametrize(
    ("t", "p"),
    [([1, 2, 3], [1, 2]), ([1, np.nan], [1, 2]), ([1, np.inf], [1, 2]), ([1], [1]), ([[1, 2]], [[1, 2]])],
)
def test_ccc_rejects_bad_input(t: list, p: list) -> None:
    with pytest.raises(ValueError):
        ccc(t, p)


# --- UAR -------------------------------------------------------------------------------

Y_TRUE = ["a", "a", "a", "a", "b", "b", "c", "c", "c", "c"]
Y_PRED = ["a", "a", "a", "b", "b", "a", "c", "c", "c", "c"]
# recall a = 3/4, b = 1/2, c = 4/4 -> UAR = (0.75 + 0.5 + 1) / 3 = 0.75 (accuracy = 8/10 = 0.8)


def test_uar_known_case() -> None:
    assert uar(Y_TRUE, Y_PRED) == pytest.approx(0.75)
    assert per_class_recall(Y_TRUE, Y_PRED) == {"a": 0.75, "b": 0.5, "c": 1.0}


def test_confusion_matrix_and_uar_from_confusion() -> None:
    cm = confusion_matrix(Y_TRUE, Y_PRED, ["a", "b", "c"])
    np.testing.assert_array_equal(cm, [[3, 1, 0], [1, 1, 0], [0, 0, 4]])
    assert uar_from_confusion(cm) == pytest.approx(0.75)


def test_uar_ignores_class_imbalance() -> None:
    # 9 x "a" all right, 1 x "b" wrong: accuracy 0.9, UAR = (1 + 0) / 2 = 0.5
    assert uar(["a"] * 9 + ["b"], ["a"] * 10) == pytest.approx(0.5)


def test_uar_prediction_outside_labels_counts_as_wrong() -> None:
    assert uar(["a", "b"], ["a", "zzz"]) == pytest.approx(0.5)


def test_uar_explicit_label_without_support_raises() -> None:
    with pytest.raises(ValueError):
        uar(["a", "b"], ["a", "b"], labels=["a", "b", "c"])


# --- recall at a fixed false-alarm rate ------------------------------------------------

# Validation: 10 negatives, 4 positives.
VAL_NEG = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
VAL_POS = [0.85, 0.92, 0.97, 0.99]
VAL_S = VAL_NEG + VAL_POS
VAL_Y = [0] * 10 + [1] * 4


def test_threshold_at_far_ten_percent() -> None:
    # k = floor(0.1 * 10) = 1 false alarm allowed -> threshold just above the 2nd highest
    # negative (0.9). Only 0.95 is a false alarm -> FAR 0.1. Positives >= t: 0.92, 0.97, 0.99.
    t = threshold_at_far(VAL_S, VAL_Y, 0.1)
    assert 0.9 < t <= np.nextafter(0.9, 1.0)


def test_threshold_at_far_zero() -> None:
    t = threshold_at_far(VAL_S, VAL_Y, 0.0)
    assert 0.95 < t <= np.nextafter(0.95, 1.0)


def test_recall_at_far_chooses_on_validation_and_applies_to_test() -> None:
    test_s = [0.5, 0.91, 0.93, 0.89, 0.96]
    test_y = [0, 0, 0, 1, 1]
    op = recall_at_far(VAL_S, VAL_Y, test_s, test_y, 0.1)
    assert op.val_far == pytest.approx(0.1)  # 1/10
    assert op.val_recall == pytest.approx(0.75)  # 3/4
    # test: negatives >= t (just above 0.9): 0.91, 0.93 -> FAR 2/3 (exceeds target: reported, not re-tuned)
    assert op.test_far == pytest.approx(2 / 3)
    # positives >= t: 0.96 only -> recall 1/2
    assert op.test_recall == pytest.approx(0.5)
    assert (op.n_test_pos, op.n_test_neg) == (2, 3)


def test_threshold_does_not_depend_on_test_data() -> None:
    a = recall_at_far(VAL_S, VAL_Y, [0.0, 1.0], [0, 1], 0.1)
    b = recall_at_far(VAL_S, VAL_Y, [0.99, 0.01, 0.5], [0, 1, 1], 0.1)
    assert a.threshold == b.threshold == threshold_at_far(VAL_S, VAL_Y, 0.1)


def test_tied_negative_scores_are_not_split() -> None:
    # 4 negatives all at 0.5, target 25% -> 1 allowed, but the tie means 0 or 4 alarms:
    # threshold must go above 0.5 (FAR 0), never at 0.5 (FAR 1).
    op = recall_at_far([0.5, 0.5, 0.5, 0.5, 0.7], [0, 0, 0, 0, 1], [0.5], [0], 0.25)
    assert op.val_far == 0.0 and op.val_recall == 1.0


def test_float_rounding_of_allowed_alarms() -> None:
    # 0.29 * 100 = 28.999999999999996 in floating point; 29 false alarms must be allowed.
    neg = list(np.linspace(0.0, 0.5, 100))
    op = recall_at_far(neg + [0.9], [0] * 100 + [1], [0.1], [0], 0.29)
    assert op.val_far == pytest.approx(0.29)


@pytest.mark.parametrize("far", [-0.1, 1.0, math.nan])
def test_threshold_rejects_bad_far(far: float) -> None:
    with pytest.raises(ValueError):
        threshold_at_far(VAL_S, VAL_Y, far)


def test_threshold_needs_both_classes() -> None:
    with pytest.raises(ValueError):
        threshold_at_far([0.1, 0.2], [0, 0], 0.1)
    with pytest.raises(ValueError):
        threshold_at_far([0.1, 0.2], [0, 2], 0.1)  # non-binary label


def test_test_set_without_negatives_gives_nan_far() -> None:
    op = recall_at_far(VAL_S, VAL_Y, [0.99], [1], 0.1)
    assert math.isnan(op.test_far) and op.test_recall == 1.0


# --- ECE -------------------------------------------------------------------------------


def test_ece_hand_computed() -> None:
    # bin [0.1,0.2): conf 0.1, rate 0 -> 0.1 ; bin [0.9,1.0]: conf 0.9, rate 1 -> 0.1
    # weights 1/2 each -> ECE = 0.1
    assert ece([0.1, 0.1, 0.9, 0.9], [0, 0, 1, 1], n_bins=10) == pytest.approx(0.1)


def test_ece_perfectly_calibrated_is_zero() -> None:
    # all 0.8, 4 of 5 positive -> rate 0.8 = conf 0.8
    assert ece([0.8] * 5, [1, 1, 1, 1, 0], n_bins=10) == pytest.approx(0.0)


def test_ece_mixed_bins() -> None:
    # n_bins=2. bin [0,0.5): p=0.2,0.4 labels 0,1 -> conf 0.3, rate 0.5 -> 0.2
    # bin [0.5,1]: p=0.6,1.0 labels 1,1 -> conf 0.8, rate 1.0 -> 0.2 ; ECE = 0.5*0.2+0.5*0.2 = 0.2
    assert ece([0.2, 0.4, 0.6, 1.0], [0, 1, 1, 1], n_bins=2) == pytest.approx(0.2)


def test_calibration_bins_edges_and_empty_bins() -> None:
    bins = calibration_bins([0.0, 1.0], [0, 1], n_bins=4)
    np.testing.assert_allclose(bins.edges, [0, 0.25, 0.5, 0.75, 1.0])
    np.testing.assert_array_equal(bins.counts, [1, 0, 0, 1])  # 1.0 falls in the last bin
    assert math.isnan(bins.mean_confidence[1])


@pytest.mark.parametrize(
    ("p", "y", "n"), [([1.2], [1], 10), ([0.5], [1], 0), ([0.5], [3], 10), ([np.nan], [1], 10), ([0.5], [1], True)]
)
def test_ece_rejects_bad_input(p: list, y: list, n: int) -> None:
    with pytest.raises(ValueError):
        ece(p, y, n_bins=n)


# --- bootstrap -------------------------------------------------------------------------


def test_bootstrap_constant_metric_has_zero_width() -> None:
    res = bootstrap_ci(lambda a: float(np.mean(a)), [[1.0, 1.0, 1.0]], n_resamples=50, confidence=0.95, seed=0)
    assert (res.point, res.low, res.high, res.n_valid) == (1.0, 1.0, 1.0, 50)


def test_bootstrap_is_reproducible_and_brackets_point() -> None:
    rng = np.random.default_rng(1)
    t = rng.normal(size=60)
    p = t + rng.normal(scale=0.5, size=60)
    a = bootstrap_ci(ccc, [t, p], n_resamples=200, confidence=0.95, seed=7)
    b = bootstrap_ci(ccc, [t, p], n_resamples=200, confidence=0.95, seed=7)
    assert a == b
    assert a.point == pytest.approx(ccc(t, p))
    assert a.low <= a.point <= a.high


def test_bootstrap_skips_undefined_resamples() -> None:
    # 2 samples of different classes: many resamples contain one class only, so UAR is
    # still defined (uses classes present), but a metric that needs both classes is not.
    def needs_two_classes(y: np.ndarray) -> float:
        if len(set(y.tolist())) < 2:
            raise ValueError("undefined")
        return 1.0

    res = bootstrap_ci(needs_two_classes, [[0, 1]], n_resamples=100, confidence=0.9, seed=3)
    assert 0 < res.n_valid < 100


def test_cluster_bootstrap_resamples_whole_clusters() -> None:
    # Two speakers: values identical within speaker. Every resample is all-A, all-B or mixed
    # in whole-speaker blocks, so the mean is always one of 0, 0.5 (equal clip counts), 1.
    values = [0.0, 0.0, 1.0, 1.0]
    speakers = ["A", "A", "B", "B"]
    res = bootstrap_ci(lambda v: float(np.mean(v)), [values], n_resamples=100, confidence=0.95,
                       seed=0, clusters=speakers)
    assert res.low in (0.0, 0.5) and res.high in (0.5, 1.0)


@pytest.mark.parametrize(
    "kwargs",
    [{"n_resamples": 0, "confidence": 0.95, "seed": 0}, {"n_resamples": 10, "confidence": 1.0, "seed": 0},
     {"n_resamples": 10, "confidence": 95, "seed": 0}, {"n_resamples": 10, "confidence": 0.95, "seed": 1.5}],
)
def test_bootstrap_rejects_bad_settings(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        bootstrap_ci(lambda a: 0.0, [[1.0, 2.0]], **kwargs)


# --- per-group ------------------------------------------------------------------------


def test_per_group_values_gap_and_small_groups() -> None:
    y_true = ["a", "b", "a", "b", "a", "b", "a"]
    y_pred = ["a", "b", "a", "a", "b", "b", "a"]
    groups = ["f", "f", "m", "m", "x", "x", "y"]
    # f: a right, b right -> UAR 1.0 ; m: a right, b wrong -> 0.5 ; x: a wrong, b right -> 0.5
    # y: n=1 < min_n=2 -> too small, excluded from gap
    res = per_group(uar, [y_true, y_pred], groups, min_n=2)
    assert res.groups["f"].value == pytest.approx(1.0)
    assert res.groups["m"].value == pytest.approx(0.5)
    assert res.groups["y"].too_small and res.groups["y"].n == 1
    assert res.gap == pytest.approx(0.5)
    assert res.best_group == "f" and res.worst_group in ("m", "x")


def test_per_group_undefined_metric_is_nan_and_excluded() -> None:
    # g: t=p=[1,2,3] -> CCC 1
    # h: t=[1,2], p=[2,3]: cov 0.25, var 0.25 each, diff^2 1 -> 0.5/1.5 = 1/3
    # s: 1 sample -> ccc undefined -> NaN, excluded from the gap (not a crash)
    res = per_group(ccc, [[1, 2, 3, 1, 2, 5], [1, 2, 3, 2, 3, 5]], ["g", "g", "g", "h", "h", "s"], min_n=1)
    assert math.isnan(res.groups["s"].value)
    assert res.groups["h"].value == pytest.approx(1 / 3)
    assert (res.best_group, res.worst_group) == ("g", "h")
    assert res.gap == pytest.approx(2 / 3)


def test_confusion_matrix_rejects_unknown_prediction() -> None:
    with pytest.raises(ValueError):
        confusion_matrix(["a", "b"], ["a", "zzz"], ["a", "b"])


def test_per_group_lower_is_better() -> None:
    res = per_group(lambda v: float(np.mean(v)), [[0.1, 0.1, 0.4, 0.4]], ["a", "a", "b", "b"],
                    min_n=1, higher_is_better=False)
    assert res.best_group == "a" and res.worst_group == "b" and res.gap == pytest.approx(0.3)


def test_per_group_single_eligible_group_has_no_gap() -> None:
    res = per_group(lambda v: 1.0, [[1, 2, 3]], ["a", "a", "b"], min_n=2)
    assert math.isnan(res.gap) and res.best_group is None
