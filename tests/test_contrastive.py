"""Tests for the supervised-contrastive loss (models/losses.py), the matched-text sampler
(training/datasets.py) and the training objective (training/objective.py).

Synthetic embeddings and a fake metadata table only. Hand-worked values use T = 1 and
e = 2.718282, 1/e = 0.367879.

Base batch (state, sentence, speaker, embedding); cosine similarities follow directly:
    0: A, s0, spk0, [ 1, 0]
    1: A, s1, spk1, [ 1, 0]     s01 = 1
    2: B, s0, spk1, [ 0, 1]     s02 = 0, s12 = 0
    3: B, s1, spk0, [-1, 0]     s03 = -1, s13 = -1, s23 = 0
Positives: 0<->1 (same state A, different sentence), 2<->3 (state B, different sentence).
Hard negatives (different state, SAME sentence): 0-2 (s0), 1-3 (s1).
"""

from __future__ import annotations

import copy
import math
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from pathlib import Path

from vaani.models.fusion import FusionConfig, FusionModel
from vaani.models.losses import (
    TARGETS,
    ContrastiveLoss,
    Labels,
    LossConfigError,
    MultiTaskLoss,
    supervised_contrastive_loss,
)
from vaani.training.datasets import (
    MatchedTextBatchSampler,
    SamplerConfig,
    SamplerConfigError,
    contrastive_ids,
    encode_group_ids,
)
from vaani.training.objective import contrastive_weight_from_train_yaml, training_objective

REPO = Path(__file__).resolve().parents[1]
E = math.e


def L(x: list[int]) -> torch.Tensor:
    return torch.tensor(x, dtype=torch.long)


def base(extra: list[tuple[int, int, int, list[float], bool]] | None = None):
    rows = [(0, 0, 0, [1.0, 0.0], True), (0, 1, 1, [1.0, 0.0], True),
            (1, 0, 1, [0.0, 1.0], True), (1, 1, 0, [-1.0, 0.0], True)] + (extra or [])
    state, sent, spk, emb, avail = zip(*rows)
    return (torch.tensor(emb, requires_grad=True), L(list(state)), torch.tensor(avail),
            L(list(sent)), L(list(spk)))


def scl(emb, state, avail, sent, spk, t: float = 1.0, w: float = 1.0):
    return supervised_contrastive_loss(emb, state, avail, sent, spk, t, w)


# ======================================================================== hand values
def test_known_batch_hand_values() -> None:
    # anchor 0: P{1} s=1; N{2 (hard) s=0, 3 s=-1}: L0 = ln(e + 1 + 1/e) - 1 = 1.407606 - 1 = 0.407606
    # anchor 1: P{0} s=1; N{2 s=0, 3 (hard) s=-1}:  L1 = 0.407606 (same numbers)
    # anchor 2: P{3} s=0; N{0 (hard) s=0, 1 s=0}:   L2 = ln(1 + 1 + 1) - 0 = ln3 = 1.098612
    # anchor 3: P{2} s=0; N{0 s=-1, 1 (hard) s=-1}: L3 = ln(1 + 2/e) = 0.551444
    # mean = (2*0.407606 + 1.098612 + 0.551444)/4 = 0.616317
    r = scl(*base())
    l01 = math.log(E + 1 + 1 / E) - 1
    expected = [l01, l01, math.log(3), math.log(1 + 2 / E)]
    assert r.defined and r.n_anchors == 4
    assert r.per_anchor.tolist() == pytest.approx(expected, abs=1e-6)
    assert r.loss.item() == pytest.approx(0.616317, abs=1e-6)


def test_hard_negative_weight_two_hand_values() -> None:
    # w = 2 multiplies the hard negative's term in the denominator:
    # L0 = ln(e + 2*1 + 1/e) - 1 = ln(5.086161) - 1 = 0.626523
    # L1 = ln(e + 1 + 2/e) - 1   = ln(4.454040) - 1 = 0.493812
    # L2 = ln(1 + 2*1 + 1) = ln4 = 1.386294
    # L3 = ln(1 + 1/e + 2/e)     = ln(2.103638)     = 0.743668
    # mean = 3.250297 / 4 = 0.812574
    r = scl(*base(), w=2.0)
    expected = [math.log(E + 2 + 1 / E) - 1, math.log(E + 1 + 2 / E) - 1, math.log(4), math.log(1 + 3 / E)]
    assert r.per_anchor.tolist() == pytest.approx(expected, abs=1e-6)
    assert r.loss.item() == pytest.approx(0.812574, abs=1e-6)


def test_hard_weight_one_equals_plain_loss() -> None:
    # "Plain" = no sentence information (no hard negatives). Speakers differ for both
    # positive pairs, so the positives are unchanged and the loss must be identical.
    emb, state, avail, sent, spk = base()
    with_sent = scl(emb, state, avail, sent, spk, w=1.0)
    plain = scl(emb, state, avail, L([-1, -1, -1, -1]), spk, w=5.0)  # w irrelevant: no hard negatives
    assert with_sent.loss.item() == pytest.approx(plain.loss.item(), abs=1e-7)


def test_same_sentence_same_speaker_is_not_a_positive() -> None:
    # Add 4: A, s0, spk0, [0, 1] = a repeat of clip 0's speaker AND sentence.
    # For anchor 0, clip 4 is neither positive nor negative: L0 stays 0.407606.
    # Anchor 4: P{1} (0 excluded) s41 = 0; N{2 (hard, s0) s=1, 3 s=0}: L4 = ln(1 + e + 1) = 1.551445
    # Anchor 1: P{0, 4} (s=1, 0); N{2 s=0, 3 (hard) s=-1}: lse = ln(e + 1 + 1 + 1/e) = 1.626523
    #           L1 = -((1 - lse) + (0 - lse))/2 = lse - 0.5 = 1.126523
    r = scl(*base([(0, 0, 0, [0.0, 1.0], True)]))
    assert r.per_anchor[0].item() == pytest.approx(math.log(E + 1 + 1 / E) - 1, abs=1e-6)
    assert r.per_anchor[4].item() == pytest.approx(math.log(2 + E), abs=1e-6)
    assert r.per_anchor[1].item() == pytest.approx(math.log(E + 2 + 1 / E) - 0.5, abs=1e-6)


def test_unlabelled_sample_is_ignored_everywhere() -> None:
    # Add clip 4 with no state label, any state value and a far-away embedding: nothing changes.
    ref = scl(*base())
    emb, state, avail, sent, spk = base([(0, 0, 1, [-3.0, 7.0], False)])
    r = scl(emb, state, avail, sent, spk)
    assert r.loss.item() == pytest.approx(ref.loss.item(), abs=1e-7)
    assert r.per_anchor[:4].tolist() == pytest.approx(ref.per_anchor.tolist(), abs=1e-7)
    assert not r.anchor_valid[4]
    r.loss.backward()
    assert torch.all(emb.grad[4] == 0)


def test_anchor_is_never_its_own_positive_or_negative() -> None:
    # Two clips, same state, different sentences, orthogonal: P(0) = {1}, no negatives.
    # L0 = -(s01 - ln e^{s01}) = 0 exactly. If the anchor were in its own denominator,
    # L0 = ln(e^1 + e^0) - 0 = 1.313262.
    emb = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    r = scl(emb, L([0, 0]), torch.tensor([True, True]), L([0, 1]), L([0, 1]))
    assert r.loss.item() == pytest.approx(0.0, abs=1e-7)
    # A single labelled clip has no positive (itself does not count) -> skipped.
    one = scl(torch.tensor([[1.0, 0.0]]), L([0]), torch.tensor([True]), L([0]), L([0]))
    assert not one.defined and one.n_anchors == 0


# ======================================================================== missing positives
def test_some_anchors_without_positive_are_skipped() -> None:
    # 0: A s0 spk0 [1,0]; 1: A s1 spk1 [1,0]; 2: B s0 spk1 [0,1] (no other B -> skipped)
    # L0: P{1} s=1, N{2 hard} s=0 -> ln(e + 1) - 1 = 0.313262; L1 the same (2 not hard for 1)
    emb = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    r = scl(emb, L([0, 0, 1]), torch.tensor([True] * 3), L([0, 1, 0]), L([0, 1, 1]))
    assert r.n_anchors == 2 and r.anchor_valid.tolist() == [True, True, False]
    assert r.loss.item() == pytest.approx(math.log(E + 1) - 1, abs=1e-6)


def test_no_valid_anchor_returns_finite_zero_with_graph() -> None:
    emb = torch.tensor([[1.0, 0.0], [0.0, 1.0]], requires_grad=True)
    r = scl(emb, L([0, 1]), torch.tensor([True, True]), L([0, 0]), L([0, 1]))  # different states only
    assert not r.defined and r.n_anchors == 0
    assert r.loss.item() == 0.0 and torch.isfinite(r.loss)
    r.loss.backward()
    assert torch.all(emb.grad == 0)


# ======================================================================== numerics
@pytest.mark.parametrize("t", [1e-6, 1e-30, 1.0, 50.0])
@pytest.mark.parametrize("kind", ["identical", "zeros", "random"])
def test_always_finite(t: float, kind: str) -> None:
    g = torch.Generator().manual_seed(0)
    emb = {"identical": torch.ones(6, 3), "zeros": torch.zeros(6, 3),
           "random": torch.randn(6, 3, generator=g)}[kind].clone().requires_grad_(True)
    r = scl(emb, L([0, 0, 1, 1, 2, 2]), torch.ones(6, dtype=torch.bool), L([0, 1, 0, 1, 0, 1]),
            L([0, 1, 1, 0, 2, 2]), t=t, w=3.0)
    assert r.defined and torch.isfinite(r.loss)
    r.loss.backward()
    assert torch.isfinite(emb.grad).all()


@pytest.mark.parametrize("t", [0.0, -1.0, math.inf, math.nan, True, 1e-320])
def test_bad_temperature_refused(t: Any) -> None:
    with pytest.raises(LossConfigError, match="temperature"):
        scl(*base(), t=t)


@pytest.mark.parametrize("w", [0.0, -1.0, math.nan, math.inf])
def test_bad_hard_weight_refused(w: float) -> None:
    with pytest.raises(LossConfigError, match="hard_negative_weight"):
        scl(*base(), w=w)


def test_input_validation() -> None:
    emb, state, avail, sent, spk = base()
    with pytest.raises(ValueError, match="int64"):
        scl(emb, state.float(), avail, sent, spk)
    bad = emb.detach().clone()
    bad[0, 0] = math.nan
    with pytest.raises(ValueError, match="NaN"):
        scl(bad, state, avail, sent, spk)


def real_train_yaml() -> dict[str, Any]:
    return yaml.safe_load((REPO / "configs" / "train.yaml").read_text(encoding="utf-8"))


def nulled_train_yaml(block: str, key: str) -> dict[str, Any]:
    """IN-MEMORY copy of the real train.yaml with one key set to null (the file is not touched)."""
    cfg = copy.deepcopy(real_train_yaml())
    assert key in cfg[block]
    cfg[block][key] = None
    return cfg


def test_contrastive_config() -> None:
    cfg = real_train_yaml()
    assert {"temperature", "hard_negative_weight", "clips_per_affect"} <= set(cfg["contrastive"])
    c = ContrastiveLoss.from_train_yaml({"contrastive": {"temperature": 0.1, "hard_negative_weight": 2.0}})
    assert (c.temperature, c.hard_negative_weight) == (0.1, 2.0)


@pytest.mark.parametrize("key", ["temperature", "hard_negative_weight"])
def test_real_contrastive_config_refuses_when_a_value_is_nulled(key: str) -> None:
    with pytest.raises(LossConfigError, match=rf"contrastive\.{key} must be set"):
        ContrastiveLoss.from_train_yaml(nulled_train_yaml("contrastive", key))


def test_real_contrastive_weight_refuses_when_nulled() -> None:
    with pytest.raises(LossConfigError, match="loss_weights.contrastive"):
        contrastive_weight_from_train_yaml(nulled_train_yaml("loss_weights", "contrastive"))


def test_real_contrastive_config_loads_and_equals_the_file() -> None:
    cfg = real_train_yaml()
    c = cfg["contrastive"]  # currently temperature 0.1, hard_negative_weight 2.0
    loss = ContrastiveLoss.from_train_yaml(cfg)
    assert (loss.temperature, loss.hard_negative_weight) == (c["temperature"], c["hard_negative_weight"])
    assert contrastive_weight_from_train_yaml(cfg) == cfg["loss_weights"]["contrastive"]


# ======================================================================== objective wiring
def _objective_setup():
    cfg = FusionConfig(input_dim_a=6, input_dim_b=4, proj_dim_a=5, proj_dim_b=3, hidden_dim=7,
                       dropout=0.0, num_states=3, seed=0)
    model = FusionModel(cfg)
    main = MultiTaskLoss({"arousal_ccc": 1.0, "valence_ccc": 1.0, "state_ce": 1.0, "distress_bce": 1.0},
                         [1.0, 1.0, 1.0], 1.0)
    g = torch.Generator().manual_seed(3)
    inputs = (torch.randn(4, 6, generator=g), torch.randn(4, 4, generator=g),
              torch.zeros(4, 4, dtype=torch.bool), torch.ones(4, dtype=torch.bool))
    labels = Labels(torch.tensor([0.5, -0.5, 0.2, 0.0]), torch.tensor([0.1, 0.3, -0.4, 0.0]),
                    L([0, 0, 1, 1]), torch.tensor([1.0, 0.0, 1.0, 0.0]),
                    {k: torch.ones(4, dtype=torch.bool) for k in TARGETS},
                    {k: torch.zeros(4, dtype=torch.bool) for k in TARGETS})
    return model, main, inputs, labels


def _grads(model) -> list[torch.Tensor]:
    return [p.grad.clone() for p in model.parameters()]


def test_contrastive_weight_zero_leaves_main_losses_and_gradients_unchanged() -> None:
    model, main, inputs, labels = _objective_setup()
    ref_out = model(*inputs)
    ref_total = main(ref_out, labels).total
    ref_total.backward()
    ref_grads = _grads(model)
    model.zero_grad()
    res = training_objective(model, main, inputs, labels, contrastive=ContrastiveLoss(0.5, 2.0),
                             contrastive_weight=0.0, sentence_id=L([0, 1, 0, 1]), speaker_id=L([0, 1, 1, 0]))
    assert res.contrastive is not None and res.contrastive.defined and res.contrastive.loss.item() > 0
    assert torch.equal(res.outputs.state_logits, ref_out.state_logits)
    assert res.total.item() == ref_total.item() == res.main.total.item()
    res.total.backward()
    for p, g in zip(model.parameters(), ref_grads):
        assert torch.equal(p.grad, g)


def test_contrastive_weight_positive_changes_gradients() -> None:
    model, main, inputs, labels = _objective_setup()
    main(model(*inputs), labels).total.backward()
    ref = _grads(model)
    model.zero_grad()
    res = training_objective(model, main, inputs, labels, contrastive=ContrastiveLoss(0.5, 2.0),
                             contrastive_weight=0.7, sentence_id=L([0, 1, 0, 1]), speaker_id=L([0, 1, 1, 0]))
    assert res.total.item() == pytest.approx(res.main.total.item() + 0.7 * res.contrastive.loss.item(), abs=1e-5)
    res.total.backward()
    assert not torch.equal(model.proj_a[0].weight.grad, ref[0])


def test_objective_rejects_bad_weight_and_missing_ids() -> None:
    model, main, inputs, labels = _objective_setup()
    with pytest.raises(LossConfigError):
        training_objective(model, main, inputs, labels, contrastive_weight=-1.0)
    with pytest.raises(ValueError, match="sentence_id"):
        training_objective(model, main, inputs, labels, contrastive=ContrastiveLoss(1.0, 1.0), contrastive_weight=1.0)


# ======================================================================== sampler
STATES = ("angry", "calm", "sad")


def fake_metadata() -> pd.DataFrame:
    """Sentences 0-4: 3 states x 3 train speakers each. Sentence 5: one state only (ineligible).
    Plus validation rows (speaker 'val_spk'), unlabelled train rows, and test rows."""
    rows = []
    for s in range(5):
        for st in STATES:
            for spk in ("spk1", "spk2", "spk3"):
                rows.append(dict(clip_id=f"c{s}{st}{spk}", speaker=spk, sentence_id=s, state=st, split="train"))
            rows.append(dict(clip_id=f"v{s}{st}", speaker="val_spk", sentence_id=s, state=st, split="val"))
    rows += [dict(clip_id=f"s5_{spk}", speaker=spk, sentence_id=5, state="calm", split="train")
             for spk in ("spk1", "spk2")]
    rows += [dict(clip_id="nolab", speaker="spk1", sentence_id=0, state=None, split="train"),
             dict(clip_id="t1", speaker="test_spk", sentence_id=1, state="calm", split="test")]
    return pd.DataFrame(rows)


SCFG = SamplerConfig(sentences_per_batch=2, affects_per_sentence=2, clips_per_affect=2)  # TEST VALUES


def test_batches_obey_group_structure() -> None:
    md = fake_metadata()
    batches = MatchedTextBatchSampler(md, SCFG, seed=0).epoch_batches(0)
    assert len(batches) == 2  # 5 eligible sentences // 2 per batch (incomplete last group dropped)
    for b in batches:
        assert b.matched_text and len(b.indices) == len(set(b.indices)) == 8
        sents = {g[0] for g in b.groups}
        assert len(sents) == 2
        for s in sents:
            cells = [g for g in b.groups if g[0] == s]
            assert len(cells) == 2 and len({g[1] for g in cells}) == 2  # 2 distinct states per sentence
        for sent, st, pos in b.groups:
            rows = md.iloc[list(pos)]
            assert (rows.sentence_id == sent).all() and (rows.state == st).all()
            assert len(pos) == 2 and rows.speaker.nunique() == 2  # distinct speakers where available
        assert tuple(p for g in b.groups for p in g[2]) == b.indices


def test_distinct_speakers_first_in_skewed_cells() -> None:
    # Every (sentence, state) cell: spk1 has 4 clips, spk2 has 1. With 2 clips per cell the
    # sampler must always take one of each, in every batch of every epoch.
    rows = [dict(clip_id=f"{s}{st}{spk}{k}", speaker=spk, sentence_id=s, state=st, split="train")
            for s in range(4) for st in ("calm", "angry")
            for spk, n in (("spk1", 4), ("spk2", 1)) for k in range(n)]
    md = pd.DataFrame(rows)
    s = MatchedTextBatchSampler(md, SCFG, seed=0)
    for epoch in range(10):
        for b in s.epoch_batches(epoch):
            for _, _, pos in b.groups:
                assert set(md.iloc[list(pos)].speaker) == {"spk1", "spk2"}


def test_only_training_rows_and_labelled_rows_are_sampled() -> None:
    md = fake_metadata()
    s = MatchedTextBatchSampler(md, SCFG, seed=1)
    for epoch in range(5):
        for b in s.epoch_batches(epoch):
            rows = md.iloc[list(b.indices)]
            assert (rows.split == "train").all()
            assert rows.state.notna().all()
            assert set(rows.speaker) <= {"spk1", "spk2", "spk3"}
            assert 5 not in set(rows.sentence_id)  # sentence 5 has a single state


def test_reproducible_for_seed_and_epoch() -> None:
    md = fake_metadata()
    a = MatchedTextBatchSampler(md, SCFG, seed=7).epoch_batches(3)
    b = MatchedTextBatchSampler(md, SCFG, seed=7).epoch_batches(3)
    assert a == b
    assert MatchedTextBatchSampler(md, SCFG, seed=7).epoch_batches(4) != a
    assert MatchedTextBatchSampler(md, SCFG, seed=8).epoch_batches(3) != a


def test_refuses_non_training_split() -> None:
    for split in ("val", "test", "validation"):
        with pytest.raises(SamplerConfigError, match="train"):
            MatchedTextBatchSampler(fake_metadata(), SCFG, seed=0, split=split)


def test_fallback_without_sentence_ids() -> None:
    md = fake_metadata()
    md["sentence_id"] = None
    s = MatchedTextBatchSampler(md, SCFG, seed=0)
    assert not s.matched_text
    batches = s.epoch_batches(0)
    assert all(not b.matched_text and b.groups == () and len(b.indices) <= 8 for b in batches)
    eligible = set(np.flatnonzero((md.split == "train") & md.state.notna()))
    seen = [i for b in batches for i in b.indices]
    assert sorted(seen) == sorted(eligible)  # every eligible row once per epoch, nothing else
    assert s.epoch_batches(0) == batches


@pytest.mark.parametrize("key", ["sentences_per_batch", "affects_per_sentence", "clips_per_affect"])
def test_real_sampler_config_refuses_when_a_value_is_nulled(key: str) -> None:
    with pytest.raises(SamplerConfigError, match=rf"contrastive\.{key} must be set"):
        SamplerConfig.from_train_yaml(nulled_train_yaml("contrastive", key))


def test_real_sampler_config_loads_and_equals_the_file() -> None:
    c = real_train_yaml()["contrastive"]  # currently 4 sentences x 4 affects x 2 clips = 32 clips per batch
    s = SamplerConfig.from_train_yaml(real_train_yaml())
    assert s == SamplerConfig(c["sentences_per_batch"], c["affects_per_sentence"], c["clips_per_affect"])
    assert s.batch_size == c["sentences_per_batch"] * c["affects_per_sentence"] * c["clips_per_affect"]


def test_sampler_config() -> None:
    with pytest.raises(SamplerConfigError, match=">= 2"):
        SamplerConfig(sentences_per_batch=2, affects_per_sentence=1, clips_per_affect=2)
    with pytest.raises(SamplerConfigError, match="columns"):
        MatchedTextBatchSampler(fake_metadata().drop(columns=["split"]), SCFG, seed=0)


def test_group_id_encoding_and_sampler_to_loss() -> None:
    assert encode_group_ids(["a", None, "b", "a", float("nan")]).tolist() == [0, -1, 1, 0, -1]
    md = fake_metadata()
    b = MatchedTextBatchSampler(md, SCFG, seed=0).epoch_batches(0)[0]
    sent, spk = contrastive_ids(md, b.indices)
    state = encode_group_ids(md.iloc[list(b.indices)].state.tolist())
    emb = torch.randn(len(b.indices), 4, generator=torch.Generator().manual_seed(0))
    r = scl(emb, state, torch.ones(len(b.indices), dtype=torch.bool), sent, spk, t=0.5, w=2.0)
    assert r.defined and r.n_anchors == len(b.indices)  # every clip has a positive in a matched batch
