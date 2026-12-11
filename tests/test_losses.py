"""Tests for src/vaani/models/losses.py. Tiny tensors; expected values worked out by hand.

Useful constants: ln2 = 0.693147, ln3 = 1.098612, ln5 = 1.609438.
CCC uses population moments: CCC = 2 cov / (var_p + var_t + (mean_p - mean_t)^2), loss = 1 - CCC.
"""

from __future__ import annotations

import ast
import json
import math
from pathlib import Path
from typing import Any

import pytest
import torch
import yaml

from vaani.models import losses as L
from vaani.models.fusion import FusionConfig, FusionModel
from vaani.models.heads import HeadOutputs
from vaani.models.losses import (
    TARGETS,
    Labels,
    LossConfigError,
    MultiTaskLoss,
    TrainingWeights,
    ccc_loss,
    masked_bce_with_logits,
    masked_cross_entropy,
)

REPO = Path(__file__).resolve().parents[1]
NAN = float("nan")
T, F = True, False
LN2, LN3, LN5 = math.log(2), math.log(3), math.log(5)


def bools(*v: bool) -> torch.Tensor:
    return torch.tensor(v, dtype=torch.bool)


def labels(arousal, valence, state, distress, available, non_real=None) -> Labels:
    b = len(arousal)
    return Labels(
        arousal=torch.tensor(arousal, dtype=torch.float32),
        valence=torch.tensor(valence, dtype=torch.float32),
        state=torch.tensor(state, dtype=torch.long),
        distress=torch.tensor(distress, dtype=torch.float32),
        available={k: bools(*available[k]) for k in TARGETS},
        non_real=non_real or {k: torch.zeros(b, dtype=torch.bool) for k in TARGETS},
    )


def leaf(values) -> torch.Tensor:
    return torch.tensor(values, dtype=torch.float32, requires_grad=True)


# ======================================================================== CCC
def test_ccc_hand_value() -> None:
    # p = [0, 0.5], t = [0, 1]: mean_p 0.25, mean_t 0.5, var_p 0.0625, var_t 0.25
    # cov = ((-0.25)(-0.5) + (0.25)(0.5)) / 2 = 0.125
    # CCC = 0.25 / (0.0625 + 0.25 + 0.0625) = 0.25 / 0.375 = 2/3  -> loss 1/3
    r = ccc_loss(leaf([0.0, 0.5]), torch.tensor([0.0, 1.0]), bools(T, T))
    assert r.defined and r.n == 2
    assert r.loss.item() == pytest.approx(1 / 3, abs=1e-6)


def test_ccc_masked_sample_zero_loss_and_gradient() -> None:
    # Third sample masked (label NaN, prediction far away): same 1/3 as above, zero gradient for it.
    p = leaf([0.0, 0.5, 0.9])
    r = ccc_loss(p, torch.tensor([0.0, 1.0, NAN]), bools(T, T, F))
    assert r.loss.item() == pytest.approx(1 / 3, abs=1e-6)
    r.loss.backward()
    assert p.grad[2].item() == 0.0
    assert p.grad[:2].abs().sum() > 0


def test_ccc_perfect_agreement_is_zero_loss() -> None:
    r = ccc_loss(leaf([-0.5, 0.5]), torch.tensor([-0.5, 0.5]), bools(T, T))
    assert r.defined and r.loss.item() == pytest.approx(0.0, abs=1e-6)


@pytest.mark.filterwarnings("error")  # no internal NaN detour (e.g. variance of an empty tensor)
@pytest.mark.parametrize("t,avail,n", [
    ([0.3, NAN, NAN], (T, F, F), 1),       # one valid sample
    ([NAN, NAN, NAN], (F, F, F), 0),       # none
    ([0.5, 0.5, 0.5], (T, T, T), 3),       # constant labels -> var_t = 0
])
def test_ccc_undefined_is_skipped_finite_zero(t, avail, n) -> None:
    p = leaf([0.1, 0.2, 0.3])
    r = ccc_loss(p, torch.tensor(t), bools(*avail))
    assert not r.defined and r.n == n
    assert r.loss.item() == 0.0 and torch.isfinite(r.loss)
    r.loss.backward()  # graph is valid
    assert torch.all(p.grad == 0)


# ======================================================================== cross-entropy
def test_weighted_ce_hand_value_and_masking() -> None:
    # 3 classes, class weights [2, 1, 1]
    # row 0: logits [0,0,0], label 0 -> p = 1/3 -> ce = ln3
    # row 1: logits [ln3,0,0], label 1 -> softmax denom 3+1+1 = 5, p = 1/5 -> ce = ln5
    # row 2: MASKED (label -1 would be invalid, logits extreme) -> contributes nothing
    # weighted mean = (2*ln3 + 1*ln5) / (2 + 1) = (2.197225 + 1.609438)/3 = 1.268888
    logits = torch.tensor([[0.0, 0.0, 0.0], [LN3, 0.0, 0.0], [100.0, -100.0, 0.0]], requires_grad=True)
    r = masked_cross_entropy(logits, torch.tensor([0, 1, -1]), bools(T, T, F), torch.tensor([2.0, 1.0, 1.0]))
    assert r.defined and r.n == 2
    assert r.loss.item() == pytest.approx((2 * LN3 + LN5) / 3, abs=1e-6)
    r.loss.backward()
    assert torch.all(logits.grad[2] == 0)


def test_ce_all_masked_finite_zero_with_graph() -> None:
    logits = torch.randn(3, 4, requires_grad=True)
    r = masked_cross_entropy(logits, torch.tensor([-5, 99, 7]), bools(F, F, F), torch.ones(4))
    assert not r.defined and r.loss.item() == 0.0
    r.loss.backward()
    assert torch.all(logits.grad == 0)


def test_ce_extreme_logits_finite() -> None:
    logits = torch.tensor([[1e4, -1e4, 0.0], [-1e4, 1e4, 0.0]])
    r = masked_cross_entropy(logits, torch.tensor([1, 0]), bools(T, T), torch.ones(3))
    assert torch.isfinite(r.loss)  # log-softmax: ce = 2e4 each, finite


# ======================================================================== BCE
def test_bce_hand_value_with_pos_weight_and_masking() -> None:
    # logits 0 -> p = 0.5. pos_weight 3.
    # sample 0: target 1 -> 3 * ln2;  sample 1: target 0 -> ln2;  sample 2: masked
    # mean = (3 ln2 + ln2) / 2 = 2 ln2 = 1.386294
    lg = leaf([0.0, 0.0, 7.0])
    r = masked_bce_with_logits(lg, torch.tensor([1.0, 0.0, NAN]), bools(T, T, F), torch.tensor([3.0]))
    assert r.loss.item() == pytest.approx(2 * LN2, abs=1e-6)
    r.loss.backward()
    assert lg.grad[2].item() == 0.0


def test_bce_extreme_logits_finite() -> None:
    r = masked_bce_with_logits(torch.tensor([1e4, -1e4]), torch.tensor([0.0, 1.0]), bools(T, T), torch.tensor([1.0]))
    assert torch.isfinite(r.loss)  # = 1e4 each (BCE-with-logits is stable)


# ======================================================================== combined loss
TERM_W = {"arousal_ccc": 1.0, "valence_ccc": 0.5, "state_ce": 2.0, "distress_bce": 1.0}


def hand_batch() -> tuple[HeadOutputs, Labels]:
    out = HeadOutputs(
        arousal=leaf([0.0, 0.5, 0.9]),
        valence=leaf([0.2, -0.2, 0.9]),
        state_logits=torch.tensor([[0.0, 0.0, 0.0], [LN3, 0.0, 0.0], [5.0, 5.0, -5.0]], requires_grad=True),
        distress_logit=leaf([0.0, 0.0, 7.0]),
    )
    lab = labels(
        arousal=[0.0, 1.0, NAN], valence=[-1.0, 1.0, NAN], state=[0, 1, -1], distress=[1.0, 0.0, NAN],
        available={"arousal": (T, T, F), "valence": (T, T, F), "state": (T, T, F), "distress": (T, T, F)},
        non_real={"arousal": bools(T, T, F), "valence": bools(T, T, F),
                  "state": bools(F, F, F), "distress": bools(T, T, T)},
    )
    return out, lab


def test_multitask_total_hand_value() -> None:
    # arousal: p [0, 0.5], t [0, 1] -> loss 1/3 (see test_ccc_hand_value)
    # valence: p [0.2, -0.2], t [-1, 1]: means 0, 0; var_p 0.04, var_t 1
    #          cov = (0.2*-1 + -0.2*1)/2 = -0.2; CCC = -0.4/1.04 = -0.384615 -> loss 1.384615
    # state:   (2 ln3 + ln5)/3 = 1.268888 (see test_weighted_ce_hand_value_and_masking)
    # distress: 2 ln2 = 1.386294 (see test_bce_hand_value_with_pos_weight_and_masking)
    # total = 1*(1/3) + 0.5*1.384615 + 2*1.268888 + 1*1.386294 = 4.949710
    out, lab = hand_batch()
    loss = MultiTaskLoss(TERM_W, [2.0, 1.0, 1.0], 3.0)
    res = loss(out, lab)
    v = 1 + 0.4 / 1.04
    expected = 1 / 3 + 0.5 * v + 2 * (2 * LN3 + LN5) / 3 + 2 * LN2
    assert res.total.item() == pytest.approx(expected, abs=1e-5)
    assert expected == pytest.approx(4.949710, abs=1e-5)
    assert res.undefined_terms == ()
    res.total.backward()
    # sample 2 is masked for every target -> exactly zero gradient everywhere
    for t in (out.arousal, out.valence, out.distress_logit):
        assert t.grad[2].item() == 0.0
    assert torch.all(out.state_logits.grad[2] == 0)


def test_whole_batch_masked_total_is_finite_zero_with_graph() -> None:
    out, _ = hand_batch()
    lab = labels([NAN] * 3, [NAN] * 3, [-1, 50, 3], [NAN] * 3, {k: (F, F, F) for k in TARGETS})
    res = MultiTaskLoss(TERM_W, [2.0, 1.0, 1.0], 3.0)(out, lab)
    assert res.total.item() == 0.0 and torch.isfinite(res.total)
    assert set(res.undefined_terms) == set(L.TERM_NAMES)
    res.total.backward()
    for t in (out.arousal, out.valence, out.state_logits, out.distress_logit):
        assert torch.all(t.grad == 0)


def test_undefined_ccc_reported_and_other_terms_kept() -> None:
    # Only one arousal label -> arousal term skipped; the rest still counted.
    out, lab = hand_batch()
    av = dict(lab.available)
    av["arousal"] = bools(T, F, F)
    lab2 = Labels(lab.arousal, lab.valence, lab.state, lab.distress, av, dict(lab.non_real))
    res = MultiTaskLoss(TERM_W, [2.0, 1.0, 1.0], 3.0)(out, lab2)
    assert res.undefined_terms == ("arousal_ccc",)
    expected = 0.5 * (1 + 0.4 / 1.04) + 2 * (2 * LN3 + LN5) / 3 + 2 * LN2
    assert res.total.item() == pytest.approx(expected, abs=1e-5)


def test_proxy_and_derived_flags_preserved() -> None:
    out, lab = hand_batch()
    before = {k: v.clone() for k, v in lab.non_real.items()}
    MultiTaskLoss(TERM_W, [2.0, 1.0, 1.0], 3.0)(out, lab)
    for k in TARGETS:
        assert torch.equal(lab.non_real[k], before[k])
    assert lab.non_real["distress"].tolist() == [True, True, True]  # distress is a proxy label
    with pytest.raises(TypeError):
        lab.non_real["distress"] = bools(F, F, F)  # read-only mapping


def test_labels_copy_flags_from_caller() -> None:
    flags = {k: bools(T, F) for k in TARGETS}
    lab = labels([0.0, 0.0], [0.0, 0.0], [0, 0], [0.0, 0.0], {k: (T, T) for k in TARGETS}, non_real=flags)
    flags["distress"][0] = False  # caller mutates its own tensor afterwards
    assert lab.non_real["distress"].tolist() == [True, False]


def test_weights_are_fixed_not_from_batch() -> None:
    # Same weights must be used whatever the batch's class mix; the buffers never change.
    loss = MultiTaskLoss(TERM_W, [2.0, 1.0, 1.0], 3.0)
    out, lab = hand_batch()
    loss(out, lab)
    assert loss.class_weights.tolist() == [2.0, 1.0, 1.0] and loss.pos_weight.tolist() == [3.0]
    # All-class-0 batch: weighted mean with a single class = plain mean = ln3 (uniform logits)
    r = masked_cross_entropy(torch.zeros(4, 3), torch.zeros(4, dtype=torch.long), bools(T, T, T, T),
                             loss.class_weights)
    assert r.loss.item() == pytest.approx(LN3, abs=1e-6)


# ======================================================================== label validation
@pytest.mark.parametrize("field,value,match", [
    ("arousal", 1.5, "arousal"), ("valence", NAN, "valence"),
    ("state", 3, "state"), ("state", -1, "state"), ("distress", 2.0, "distress"),
])
def test_invalid_available_labels_rejected(field: str, value: float, match: str) -> None:
    out, lab = hand_batch()
    vals = {k: getattr(lab, k).clone() for k in TARGETS}
    vals[field][0] = value
    bad = Labels(**vals, available=dict(lab.available), non_real=dict(lab.non_real))
    with pytest.raises(ValueError, match=match):
        MultiTaskLoss(TERM_W, [2.0, 1.0, 1.0], 3.0)(out, bad)


def test_labels_structure_validation() -> None:
    with pytest.raises(ValueError, match="int64"):
        Labels(torch.zeros(2), torch.zeros(2), torch.zeros(2), torch.zeros(2),
               {k: bools(T, T) for k in TARGETS}, {k: bools(T, T) for k in TARGETS})
    wrong_keys = {k: bools(T) for k in TARGETS[:3]} | {"other": bools(T)}
    with pytest.raises(ValueError, match="keys"):
        Labels(torch.zeros(1), torch.zeros(1), torch.zeros(1, dtype=torch.long), torch.zeros(1),
               wrong_keys, {k: bools(T) for k in TARGETS})


# ======================================================================== weight validation
@pytest.mark.parametrize("cw", [[1.0, 0.0, 1.0], [1.0, -1.0, 1.0], [1.0, NAN, 1.0], [1.0, math.inf, 1.0]])
def test_class_weights_refused(cw: list[float]) -> None:
    with pytest.raises(LossConfigError, match="finite and > 0"):
        MultiTaskLoss(TERM_W, cw, 1.0)


@pytest.mark.parametrize("pw", [0.0, -1.0, NAN, math.inf, True, "3"])
def test_pos_weight_refused(pw: Any) -> None:
    with pytest.raises(LossConfigError, match="distress_pos_weight"):
        MultiTaskLoss(TERM_W, [1.0, 1.0], pw)


@pytest.mark.parametrize("tw", [
    {**TERM_W, "state_ce": -1.0}, {**TERM_W, "state_ce": NAN},
    {k: v for k, v in TERM_W.items() if k != "state_ce"},
])
def test_term_weights_refused(tw: dict[str, float]) -> None:
    with pytest.raises(LossConfigError):
        MultiTaskLoss(tw, [1.0, 1.0], 1.0)


def test_class_weight_count_must_match_outputs() -> None:
    out, lab = hand_batch()  # 3 states
    with pytest.raises(ValueError, match="number of states"):
        MultiTaskLoss(TERM_W, [1.0, 1.0, 1.0, 1.0], 1.0)(out, lab)


# ======================================================================== weights file / config
def test_training_weights_round_trip(tmp_path: Path) -> None:
    p = TrainingWeights((2.0, 1.0, 1.0), 3.0).save(tmp_path / "w.json")
    w = TrainingWeights.load(p)
    assert w.state_class_weights == (2.0, 1.0, 1.0) and w.distress_pos_weight == 3.0
    loss = MultiTaskLoss.from_train_yaml(
        {"loss_weights": TERM_W, "class_weights_path": str(p)}, num_states=3)
    assert loss.class_weights.tolist() == [2.0, 1.0, 1.0]


@pytest.mark.parametrize("split", ["val", "test", "validation", ""])
def test_weights_file_must_be_from_train_split(split: str, tmp_path: Path) -> None:
    p = tmp_path / "w.json"
    p.write_text(json.dumps({"format": L.WEIGHTS_FORMAT, "split": split,
                             "state_class_weights": [1.0, 1.0], "distress_pos_weight": 1.0}), encoding="utf-8")
    with pytest.raises(LossConfigError, match="train"):
        TrainingWeights.load(p)


def test_weights_file_with_bad_values_refused(tmp_path: Path) -> None:
    p = tmp_path / "w.json"
    p.write_text(json.dumps({"format": L.WEIGHTS_FORMAT, "split": "train",
                             "state_class_weights": [1.0, 0.0], "distress_pos_weight": 1.0}), encoding="utf-8")
    with pytest.raises(LossConfigError, match="> 0"):
        TrainingWeights.load(p)


def test_inline_weights_and_source_rules(tmp_path: Path) -> None:
    w = TrainingWeights.from_train_yaml({"state_class_weights": [1.0, 2.0], "distress_pos_weight": 4.0})
    assert w.state_class_weights == (1.0, 2.0)
    with pytest.raises(LossConfigError, match="not both"):
        TrainingWeights.from_train_yaml({"class_weights_path": "x.json", "distress_pos_weight": 4.0})
    with pytest.raises(LossConfigError, match="must be set"):
        TrainingWeights.from_train_yaml({"state_class_weights": [1.0, 2.0]})
    with pytest.raises(LossConfigError, match="num_states"):
        MultiTaskLoss.from_train_yaml(
            {"loss_weights": TERM_W, "state_class_weights": [1.0, 2.0], "distress_pos_weight": 1.0}, num_states=3)


def test_current_train_yaml_needs_human_values() -> None:
    cfg = yaml.safe_load((REPO / "configs" / "train.yaml").read_text(encoding="utf-8"))
    for k in ("class_weights_path", "state_class_weights", "distress_pos_weight"):
        assert k in cfg
    with pytest.raises(LossConfigError, match="must be set"):
        MultiTaskLoss.from_train_yaml(cfg, num_states=7)


# ======================================================================== end to end
def test_model_plus_loss_masked_sample_gets_no_gradient() -> None:
    # Sample 1 has no label for any target: its input embedding must receive zero gradient.
    cfg = FusionConfig(input_dim_a=6, input_dim_b=4, proj_dim_a=5, proj_dim_b=3, hidden_dim=7,
                       dropout=0.0, num_states=3, seed=0)
    m = FusionModel(cfg)
    g = torch.Generator().manual_seed(1)
    emb = torch.randn(3, 6, generator=g).requires_grad_(True)
    out = m(emb, torch.randn(3, 4, generator=g), torch.zeros(3, 4, dtype=torch.bool), torch.ones(3, dtype=torch.bool))
    lab = labels([0.5, NAN, -0.5], [0.2, NAN, -0.2], [0, -1, 2], [1.0, NAN, 0.0],
                 {k: (T, F, T) for k in TARGETS})
    res = MultiTaskLoss(TERM_W, [1.0, 1.0, 1.0], 1.0)(out, lab)
    res.total.backward()
    assert torch.all(emb.grad[1] == 0)
    assert emb.grad[0].abs().sum() > 0 and emb.grad[2].abs().sum() > 0


def test_losses_module_imports() -> None:
    tree = ast.parse(Path(L.__file__).read_text(encoding="utf-8"))
    mods = {n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    mods |= {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    allowed = {"__future__", "json", "math", "dataclasses", "pathlib", "types", "typing",
               "torch", "torch.nn", "torch.nn.functional", "vaani.models.heads"}
    assert mods <= allowed, mods - allowed
