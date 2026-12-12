"""Tests for src/vaani/models/fusion.py and heads.py on tiny tensors (no data, no downloads).

Tiny config (TEST VALUES ONLY; the real sizes in configs/model.yaml are checked separately):
    D_a = 6 (Branch A), F = 4 (Branch B features) -> Branch B vector 2*4 + 1 = 9
    P_a = 5, P_b = 3, concat = 8, H = 7, S = 7 states, dropout 0.0, seed 0
"""

from __future__ import annotations

import ast
import copy
from pathlib import Path
from typing import Any

import pytest
import torch
import yaml

from vaani.models import fusion as fusion_mod
from vaani.models import heads as heads_mod
from vaani.models.fusion import FusionConfig, FusionConfigError, FusionModel, branch_b_vector
from vaani.models.heads import HeadOutputs, Heads

REPO = Path(__file__).resolve().parents[1]


def tiny_cfg(**overrides: Any) -> FusionConfig:
    kw: dict[str, Any] = dict(input_dim_a=6, input_dim_b=4, proj_dim_a=5, proj_dim_b=3,
                              hidden_dim=7, dropout=0.0, num_states=7, seed=0)
    kw.update(overrides)
    return FusionConfig(**kw)


def inputs(b: int, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    emb = torch.randn(b, 6, generator=g)
    z = torch.randn(b, 4, generator=g)
    missing = torch.rand(b, 4, generator=g) < 0.3
    voiced = torch.rand(b, generator=g) < 0.8
    return emb, z, missing, voiced


def model(**overrides: Any) -> FusionModel:
    return FusionModel(tiny_cfg(**overrides)).eval()


def assert_valid(out: HeadOutputs, b: int, s: int = 7) -> None:
    assert out.arousal.shape == out.valence.shape == out.distress_logit.shape == (b,)
    assert out.state_logits.shape == out.state_probs.shape == (b, s)
    assert out.all_finite()
    for t in (out.arousal, out.valence):
        assert bool(((t >= -1) & (t <= 1)).all())
    assert torch.allclose(out.state_probs.sum(-1), torch.ones(b), atol=1e-6)
    assert bool(((out.state_probs >= 0) & (out.state_probs <= 1)).all())
    p = out.distress_prob
    assert torch.isfinite(p).all() and bool(((p >= 0) & (p <= 1)).all())


# ======================================================================== dimensions
def test_layer_dimensions() -> None:
    m = model()
    assert tiny_cfg().branch_b_in_dim == 9  # 2*4 + 1
    assert m.proj_a[0].weight.shape == (5, 6)  # D_a 6 -> P_a 5
    assert m.proj_b[0].weight.shape == (3, 9)  # 2F+1 = 9 -> P_b 3
    assert m.trunk[0].weight.shape == (7, 8)  # P_a + P_b = 8 -> H 7
    assert m.heads.state.weight.shape == (7, 7)  # H 7 -> S 7
    for head in (m.heads.arousal, m.heads.valence, m.heads.distress):
        assert head.weight.shape == (1, 7)


@pytest.mark.parametrize("b", [1, 5])
@pytest.mark.parametrize("s", [7, 6])  # 6 = e.g. two states merged (decision D4)
def test_output_shapes_and_ranges(b: int, s: int) -> None:
    out = model(num_states=s)(*inputs(b))
    assert_valid(out, b, s)


def test_branch_b_vector_hand_values() -> None:
    # z = [1.5, NaN, -2, 0.3], feature 2 missing, voiced
    # -> [1.5, 0, -2, 0.3 | 0, 1, 0, 0 | 1]  (the NaN is replaced by exactly 0)
    z = torch.tensor([[1.5, float("nan"), -2.0, 0.3]])
    missing = torch.tensor([[False, True, False, False]])
    v = branch_b_vector(z, missing, torch.tensor([True]))
    assert v[0].tolist() == pytest.approx([1.5, 0.0, -2.0, 0.3, 0.0, 1.0, 0.0, 0.0, 1.0])


# ======================================================================== missing values
@pytest.mark.parametrize("fill", [0.0, 123.0, -1e6, float("nan"), float("inf")])
def test_value_flagged_missing_does_not_change_output(fill: float) -> None:
    m = model()
    emb, z, missing, voiced = inputs(4, seed=3)
    missing[0, 1] = True
    missing[2, 3] = True
    base = m(emb, z, missing, voiced)
    z2 = z.clone()
    z2[missing] = fill
    other = m(emb, z2, missing, voiced)
    for a, b in ((base.arousal, other.arousal), (base.valence, other.valence),
                 (base.state_logits, other.state_logits), (base.distress_logit, other.distress_logit)):
        assert torch.equal(a, b)


def test_missing_positions_get_zero_gradient() -> None:
    m = model()
    emb, z, missing, voiced = inputs(3, seed=4)
    missing[1, 0] = True
    z = z.clone().requires_grad_(True)
    out = m(emb, z, missing, voiced)
    (out.arousal.sum() + out.state_logits.sum() + out.distress_logit.sum()).backward()
    assert torch.all(z.grad[missing] == 0)
    assert z.grad[~missing].abs().sum() > 0


def test_flags_are_real_inputs() -> None:
    # The model must see the flags: flipping a missing flag or the voiced flag changes the output.
    m = model()
    emb, z, missing, voiced = inputs(2, seed=5)
    missing[:] = False
    base = m(emb, z, missing, voiced).distress_logit
    flipped = missing.clone()
    flipped[0, 0] = True
    assert not torch.equal(base, m(emb, z, flipped, voiced).distress_logit)
    assert not torch.equal(base, m(emb, z, missing, ~voiced).distress_logit)


# ======================================================================== ranges / guards
@pytest.mark.parametrize("scale", [1.0, 1e3, 1e6])
def test_extreme_inputs_finite_and_in_range(scale: float) -> None:
    m = model()
    g = torch.Generator().manual_seed(9)
    emb = scale * torch.randn(4, 6, generator=g)
    z = scale * torch.randn(4, 4, generator=g)
    for missing, voiced in (
        (torch.zeros(4, 4, dtype=torch.bool), torch.ones(4, dtype=torch.bool)),
        (torch.ones(4, 4, dtype=torch.bool), torch.zeros(4, dtype=torch.bool)),
    ):
        assert_valid(m(emb, z, missing, voiced), 4)


def test_saturated_heads_stay_in_range() -> None:
    # Force huge head pre-activations: tanh -> +-1, softmax/sigmoid still valid.
    h = torch.full((2, 3), 1e4)
    heads = Heads(3, 7)
    with torch.no_grad():
        for lin in (heads.arousal, heads.valence, heads.state, heads.distress):
            lin.weight.fill_(10.0)
    out = heads(h)
    assert_valid(out, 2)
    assert out.arousal.tolist() == [1.0, 1.0]


def test_non_finite_score_raises_instead_of_returning() -> None:
    m = model()
    with torch.no_grad():
        m.heads.state.bias.fill_(float("nan"))
    with pytest.raises(FloatingPointError):
        m(*inputs(2))


def test_input_validation() -> None:
    m = model()
    emb, z, missing, voiced = inputs(2)
    bad = emb.clone()
    bad[0, 0] = float("nan")
    with pytest.raises(ValueError, match="emb_a"):
        m(bad, z, missing, voiced)
    zb = z.clone()
    zb[0, 0] = float("nan")
    with pytest.raises(ValueError, match="not flagged missing"):
        m(emb, zb, torch.zeros_like(missing), voiced)
    with pytest.raises(ValueError, match="missing"):
        m(emb, z, missing.float(), voiced)
    with pytest.raises(ValueError, match="voiced"):
        m(emb, z, missing, voiced.long())
    with pytest.raises(ValueError, match="z must"):
        m(emb, z[:, :3], missing[:, :3], voiced)
    with pytest.raises(ValueError, match="emb_a"):
        m(emb[:, :5], z, missing, voiced)


# ======================================================================== determinism / config
def test_seeded_init_is_deterministic_and_leaves_global_rng_alone() -> None:
    torch.manual_seed(123)
    expected_next = torch.rand(3)
    torch.manual_seed(123)
    a, b = model(seed=7), model(seed=7)
    assert torch.equal(torch.rand(3), expected_next)  # global RNG untouched by construction
    for pa, pb in zip(a.parameters(), b.parameters()):
        assert torch.equal(pa, pb)
    c = model(seed=8)
    assert not torch.equal(a.proj_a[0].weight, c.proj_a[0].weight)


def real_yaml(name: str) -> dict[str, Any]:
    return yaml.safe_load((REPO / "configs" / name).read_text(encoding="utf-8"))


@pytest.mark.parametrize("path", [
    ("fusion", "input_dim_b"), ("fusion", "proj_dim_a"), ("fusion", "proj_dim_b"), ("fusion", "hidden_dim"),
    ("fusion", "dropout"), ("wavlm", "embedding_dim"), ("heads", "num_states"),
])
def test_model_yaml_copy_with_null_value_is_refused(path: tuple[str, str]) -> None:
    """Null-refusal tested on an IN-MEMORY copy of the real model.yaml (the file is not touched)."""
    cfg = copy.deepcopy(real_yaml("model.yaml"))
    block, key = path
    assert key in cfg[block]
    cfg[block][key] = None
    with pytest.raises(FusionConfigError, match=rf"{block}\.{key} must be set"):
        FusionConfig.from_model_yaml(cfg)


def test_real_model_yaml_fusion_block_is_filled_and_consistent() -> None:
    cfg = real_yaml("model.yaml")
    for key in ("input_dim_b", "proj_dim_a", "proj_dim_b", "hidden_dim", "dropout"):
        assert cfg["fusion"][key] is not None, f"fusion.{key} is null"
    c = FusionConfig.from_model_yaml(cfg)
    # Branch A input = wavlm.embedding_dim; Branch B input = 2F + 1
    assert c.input_dim_a == cfg["wavlm"]["embedding_dim"]
    assert c.input_dim_b == cfg["fusion"]["input_dim_b"]
    assert c.branch_b_in_dim == 2 * cfg["fusion"]["input_dim_b"] + 1
    # heads.num_states must equal len(target_states) in states_mapping.yaml
    assert c.num_states == cfg["heads"]["num_states"] == len(real_yaml("states_mapping.yaml")["target_states"])
    # mean_std pooling concatenates mean and std, so the embedding size must be even
    assert cfg["wavlm"]["pooling"] == "mean_std" and c.input_dim_a % 2 == 0
    # the real sizes build a model whose outputs have the configured shapes (random weights, no data)
    m = FusionModel(c).eval()
    g = torch.Generator().manual_seed(0)
    emb = torch.randn(2, c.input_dim_a, generator=g)
    z = torch.randn(2, c.input_dim_b, generator=g)
    out = m(emb, z, torch.zeros(2, c.input_dim_b, dtype=torch.bool), torch.ones(2, dtype=torch.bool))
    assert_valid(out, 2, s=c.num_states)


def test_from_model_yaml_dict() -> None:
    c = FusionConfig.from_model_yaml({
        "seed": 1, "wavlm": {"embedding_dim": 1536},
        "fusion": {"input_dim_b": 90, "proj_dim_a": 64, "proj_dim_b": 32, "hidden_dim": 48, "dropout": 0.1},
        "heads": {"num_states": 7},
    })
    assert (c.input_dim_a, c.input_dim_b, c.branch_b_in_dim, c.num_states) == (1536, 90, 181, 7)


@pytest.mark.parametrize("overrides,match", [
    ({"input_dim_a": 0}, "input_dim_a"), ({"input_dim_b": -1}, "input_dim_b"),
    ({"hidden_dim": 2.5}, "hidden_dim"), ({"proj_dim_a": True}, "proj_dim_a"),
    ({"dropout": 1.0}, "dropout"), ({"dropout": -0.1}, "dropout"),
    ({"num_states": 1}, "num_states"), ({"seed": 1.5}, "seed"),
])
def test_invalid_config(overrides: dict[str, Any], match: str) -> None:
    with pytest.raises(FusionConfigError, match=match):
        tiny_cfg(**overrides)


# ======================================================================== scores only, no ASR / training parts
def test_outputs_are_scores_only() -> None:
    fields = set(HeadOutputs.__dataclass_fields__)
    assert fields == {"arousal", "valence", "state_logits", "distress_logit"}


ALLOWED_IMPORTS = {"__future__", "dataclasses", "typing", "torch", "torch.nn", "vaani.models.heads"}


@pytest.mark.parametrize("module", [fusion_mod, heads_mod])
def test_no_asr_text_training_or_safety_imports(module: Any) -> None:
    tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
    mods = {n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    mods |= {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    assert mods <= ALLOWED_IMPORTS, mods - ALLOWED_IMPORTS
