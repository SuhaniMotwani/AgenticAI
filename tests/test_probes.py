"""Tests for src/vaani/eval/probes.py (leakage probes on frozen features).

Fake labels and small random features with fixed seeds. Settings below are TEST VALUES ONLY
(configs/eval.yaml probes.* are null until a human sets them).
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
import yaml
from pathlib import Path

from vaani.eval import probes as P
from vaani.eval.probes import (
    ProbeConfig,
    ProbeConfigError,
    leakage_probe,
    multilabel_leakage_probe,
    speaker_leakage_probe,
    within_speaker_split,
)

REPO = Path(__file__).resolve().parents[1]
CFG = ProbeConfig(seed=0, C=1.0, max_iter=500, speaker_eval_fraction=0.25)


def informative(n_per_class: int = 30, k: int = 3, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Features = one-hot of the label * 3 + small noise -> the label is linearly readable."""
    rng = np.random.default_rng(seed)
    y = np.repeat(np.arange(k), n_per_class)
    x = 3.0 * np.eye(k)[y] + rng.normal(0, 0.1, (y.size, k))
    return x, y


def split(n: int, n_eval: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    perm = np.random.default_rng(seed).permutation(n)
    return np.sort(perm[n_eval:]), np.sort(perm[:n_eval])


# ======================================================================== scores vs chance
def test_label_in_features_scores_near_one() -> None:
    x, y = informative()
    tr, ev = split(len(y), 30)
    r = leakage_probe(x, y, tr, ev, CFG, label_name="gender")
    assert r.score_uar >= 0.95
    assert r.chance == pytest.approx(1 / 3)  # 3 classes present in the evaluation labels
    assert (r.n_train, r.n_eval) == (60, 30)


def test_random_features_score_near_chance() -> None:
    rng = np.random.default_rng(42)
    x = rng.normal(0, 1, (800, 5))
    y = rng.integers(0, 2, 800)  # independent of x
    tr, ev = split(800, 400, seed=1)
    r = leakage_probe(x, y, tr, ev, CFG)
    assert r.chance == 0.5
    assert abs(r.score_uar - r.chance) <= 0.08  # ~2.7 standard errors at n = 400


def test_chance_counts_classes_present_in_eval() -> None:
    x, y = informative(n_per_class=20, k=4)
    tr, ev = split(len(y), 40)
    assert leakage_probe(x, y, tr, ev, CFG).chance == pytest.approx(0.25)


# ======================================================================== no evaluation data in fitting
def test_fit_never_reads_evaluation_labels() -> None:
    # Scrambling the evaluation labels (even to an unseen class) must not change what the
    # fitted classifier predicts: only the score may change.
    x, y = informative()
    tr, ev = split(len(y), 30)
    a = leakage_probe(x, y, tr, ev, CFG)
    y2 = y.copy()
    y2[ev] = np.random.default_rng(5).permutation(y2[ev])
    y2[ev[0]] = 99
    b = leakage_probe(x, y2, tr, ev, CFG)
    assert np.array_equal(a.eval_predictions, b.eval_predictions)


def test_standardisation_uses_training_rows_only() -> None:
    # Changing ONE evaluation row must not change predictions for the other evaluation rows.
    x, y = informative()
    tr, ev = split(len(y), 30)
    a = leakage_probe(x, y, tr, ev, CFG)
    x2 = x.copy()
    x2[ev[0]] = 1e3
    b = leakage_probe(x2, y, tr, ev, CFG)
    assert np.array_equal(a.eval_predictions[1:], b.eval_predictions[1:])


def test_frozen_tensor_features_send_no_gradient_to_model() -> None:
    lin = torch.nn.Linear(3, 3)
    x, y = informative()
    feats = lin(torch.tensor(x, dtype=torch.float32))  # requires grad
    tr, ev = split(len(y), 30)
    r = leakage_probe(feats, y, tr, ev, CFG)
    assert 0.0 <= r.score_uar <= 1.0
    assert lin.weight.grad is None


@pytest.mark.parametrize("tr,ev,match", [
    ([0, 1, 2], [2, 3], "overlap"),
    ([], [1], "non-empty"),
    ([0, 1], [500], "unique indices"),
    ([0, 0, 1], [3], "unique indices"),
])
def test_index_validation(tr, ev, match) -> None:
    x, y = informative()
    with pytest.raises(ValueError, match=match):
        leakage_probe(x, y, np.array(tr, dtype=np.int64), np.array(ev, dtype=np.int64), CFG)


def test_bad_inputs_rejected() -> None:
    x, y = informative()
    tr, ev = split(len(y), 30)
    xb = x.copy()
    xb[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        leakage_probe(xb, y, tr, ev, CFG)
    with pytest.raises(ValueError, match="2 classes"):
        leakage_probe(x, np.zeros_like(y), tr, ev, CFG)


# ======================================================================== speaker probe
def test_within_speaker_split_hand_case() -> None:
    # a: 4 utterances -> floor(4*0.25) = 1 held out; b: 2 -> floor(0.5) = 0 -> at least 1;
    # c: 1 utterance -> training only. Held out: 2, train: 5.
    ids = ["a", "a", "a", "a", "b", "b", "c"]
    tr, ev = within_speaker_split(ids, 0.25, seed=0)
    assert (len(tr), len(ev)) == (5, 2)
    assert not set(tr) & set(ev)
    ev_spk = {ids[i] for i in ev}
    assert ev_spk == {"a", "b"} and ev_spk <= {ids[i] for i in tr}
    tr2, ev2 = within_speaker_split(ids, 0.25, seed=0)
    assert np.array_equal(tr, tr2) and np.array_equal(ev, ev2)


def test_within_speaker_split_impossible() -> None:
    with pytest.raises(ValueError, match="within-speaker"):
        within_speaker_split(["a", "b", "c"], 0.5, seed=0)


def test_speaker_probe_on_speaker_features() -> None:
    rng = np.random.default_rng(3)
    spk = np.repeat([f"spk{i}" for i in range(5)], 8)
    x = 3.0 * np.eye(5)[np.repeat(np.arange(5), 8)] + rng.normal(0, 0.1, (40, 5))
    r = speaker_leakage_probe(x, spk, CFG)
    assert "within-speaker" in r.label_name
    assert r.score_uar >= 0.95 and r.chance == pytest.approx(0.2)
    assert "WITHIN-speaker" in P.__doc__


# ======================================================================== word bag
def test_multilabel_probe_skips_constant_tokens() -> None:
    x, y = informative(n_per_class=30, k=2)
    bags = np.column_stack([y, np.zeros_like(y)])  # token 0 readable, token 1 never present
    tr, ev = split(len(y), 20)
    r = multilabel_leakage_probe(x, bags, tr, ev, CFG)
    assert (r.n_tokens_probed, r.n_tokens_skipped) == (1, 1)
    assert r.score_uar >= 0.95 and r.chance == 0.5


# ======================================================================== config
def test_probe_config() -> None:
    cfg = yaml.safe_load((REPO / "configs" / "eval.yaml").read_text(encoding="utf-8"))
    assert set(cfg["probes"]) == {"seed", "C", "max_iter", "speaker_eval_fraction"}
    with pytest.raises(ProbeConfigError, match="must be set"):
        ProbeConfig.from_eval_yaml(cfg)
    ok = ProbeConfig.from_eval_yaml({"probes": {"seed": 1, "C": 0.5, "max_iter": 100}})
    assert ok.speaker_eval_fraction is None
    with pytest.raises(ProbeConfigError, match="speaker_eval_fraction"):
        speaker_leakage_probe(np.zeros((4, 1)), ["a", "a", "b", "b"], ok)
    for bad in (dict(seed=1.5, C=1.0, max_iter=10), dict(seed=0, C=0.0, max_iter=10),
                dict(seed=0, C=1.0, max_iter=0), dict(seed=0, C=1.0, max_iter=10, speaker_eval_fraction=1.0)):
        with pytest.raises(ProbeConfigError):
            ProbeConfig(**bad)
