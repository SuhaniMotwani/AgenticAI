"""Tests for src/vaani/models/adversaries.py (TRAINING ONLY) and inference isolation.

Fake labels and tiny random tensors only. Expected values are worked out by hand in comments.
ln2 = 0.693147, ln3 = 1.098612.
"""

from __future__ import annotations

import ast
import copy
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import torch
import yaml

from vaani.models import adversaries as A
from vaani.models.adversaries import (
    AdversaryConfigError,
    AdversaryLabels,
    AdversaryLoss,
    Adversaries,
    GRLSchedule,
    HeadSpec,
    LabelSpace,
    adversary_specs,
    adversary_weights,
    encode_bags,
    encode_classes,
    grad_reverse,
    training_loss,
)
from vaani.models.fusion import FusionConfig, FusionModel
from vaani.models.losses import TARGETS, Labels, MultiTaskLoss

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "src"
LN2, LN3 = math.log(2), math.log(3)
T, F = True, False


def bools(*v: bool) -> torch.Tensor:
    return torch.tensor(v, dtype=torch.bool)


# ======================================================================== gradient reversal
def test_grl_forward_identity_backward_minus_lambda_hand_values() -> None:
    # y = GRL(x, 0.5) = x;  L = sum(w * y) with w = [1, -2, 4] -> dL/dy = w
    # dL/dx = -0.5 * w = [-0.5, 1.0, -2.0]
    x = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
    y = grad_reverse(x, 0.5)
    assert torch.equal(y, x)
    (torch.tensor([1.0, -2.0, 4.0]) * y).sum().backward()
    assert x.grad.tolist() == [-0.5, 1.0, -2.0]


def test_grl_through_a_head_hand_values() -> None:
    # h = [1, 2]; head out = 3*h0 - 1*h1 = 1;  L = out
    # without GRL dL/dh = [3, -1]; with lambda 2: dL/dh = -2 * [3, -1] = [-6, 2]
    # the head's own weight gradient is NOT reversed: dL/dW = h = [1, 2]
    h = torch.tensor([[1.0, 2.0]], requires_grad=True)
    lin = torch.nn.Linear(2, 1)
    with torch.no_grad():
        lin.weight.copy_(torch.tensor([[3.0, -1.0]]))
        lin.bias.zero_()
    out = lin(grad_reverse(h, 2.0))
    assert out.item() == 1.0
    out.sum().backward()
    assert h.grad.tolist() == [[-6.0, 2.0]]
    assert lin.weight.grad.tolist() == [[1.0, 2.0]]


def test_lambda_zero_gives_exactly_zero_gradient_even_for_inf() -> None:
    x = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
    (grad_reverse(x, 0.0) * torch.tensor([math.inf, 1.0, -5.0])).sum().backward()
    assert x.grad.tolist() == [0.0, 0.0, 0.0]


@pytest.mark.parametrize("lam", [-0.1, math.nan, math.inf, True, "1"])
def test_invalid_lambda_rejected(lam: Any) -> None:
    with pytest.raises(ValueError, match="lambda"):
        grad_reverse(torch.zeros(2, requires_grad=True), lam)


def test_adversaries_module_reverses_gradient_into_h() -> None:
    # Gradient into h from the adversary loss == -lambda * gradient without the GRL.
    adv = Adversaries(4, {"speaker": HeadSpec(3, 5), "lexical": HeadSpec(2, 5)}, seed=0)
    h0 = torch.randn(3, 4, generator=torch.Generator().manual_seed(1))

    def loss_of(logits: dict[str, torch.Tensor]) -> torch.Tensor:
        return logits["speaker"].pow(2).sum() + logits["lexical"].sum()

    h = h0.clone().requires_grad_(True)
    loss_of(adv(h, 1.5)).backward()
    ref = h0.clone().requires_grad_(True)
    loss_of({k: head(ref) for k, head in adv._heads.items()}).backward()
    assert torch.allclose(h.grad, -1.5 * ref.grad, atol=1e-6)


# ======================================================================== schedule
def test_linear_schedule_hand_values() -> None:
    # 0 -> 1 over 4 steps: 0, 0.25, 0.5, 0.75, 1, then stays 1
    s = GRLSchedule("linear", lambda_end=1.0, lambda_start=0.0, ramp_steps=4)
    assert [s.value(i) for i in range(7)] == [0.0, 0.25, 0.5, 0.75, 1.0, 1.0, 1.0]
    # decreasing ramp 1 -> 0.2 over 2 steps: 1, 0.6, 0.2, 0.2
    d = GRLSchedule("linear", lambda_end=0.2, lambda_start=1.0, ramp_steps=2)
    assert [d.value(i) for i in range(4)] == pytest.approx([1.0, 0.6, 0.2, 0.2])


def test_schedule_never_negative() -> None:
    s = GRLSchedule("linear", lambda_end=0.0, lambda_start=0.3, ramp_steps=7)
    assert all(s.value(i) >= 0 for i in range(50))
    assert GRLSchedule("constant", lambda_end=0.3).value(10_000) == 0.3


@pytest.mark.parametrize("kw", [
    dict(shape="cosine", lambda_end=1.0),
    dict(shape="constant", lambda_end=-1.0),
    dict(shape="linear", lambda_end=1.0, lambda_start=-0.5, ramp_steps=3),
    dict(shape="linear", lambda_end=1.0, lambda_start=0.0, ramp_steps=0),
    dict(shape="linear", lambda_end=1.0, lambda_start=None, ramp_steps=3),
])
def test_invalid_schedule(kw: dict[str, Any]) -> None:
    with pytest.raises(AdversaryConfigError):
        GRLSchedule(**kw)


def test_schedule_step_validation_and_yaml() -> None:
    with pytest.raises(ValueError):
        GRLSchedule("constant", lambda_end=1.0).value(-1)
    s = GRLSchedule.from_train_yaml({"grl_schedule": {"shape": "linear", "lambda_start": 0.0,
                                                      "lambda_end": 1.0, "ramp_steps": 10}})
    assert s.value(5) == 0.5
    cfg = yaml.safe_load((REPO / "configs" / "train.yaml").read_text(encoding="utf-8"))
    assert set(cfg["grl_schedule"]) == {"shape", "lambda_start", "lambda_end", "ramp_steps"}


@pytest.mark.parametrize("key", ["shape", "lambda_start", "lambda_end", "ramp_steps"])
def test_real_grl_schedule_refuses_when_a_value_is_nulled(key: str) -> None:
    """Null-refusal tested on an IN-MEMORY copy of the real grl_schedule block (the file is not touched)."""
    cfg = copy.deepcopy(yaml.safe_load((REPO / "configs" / "train.yaml").read_text(encoding="utf-8")))
    assert cfg["grl_schedule"]["shape"] == "linear"  # linear needs all four keys
    cfg["grl_schedule"][key] = None
    with pytest.raises(AdversaryConfigError, match=rf"grl_schedule\.{key} must be set"):
        GRLSchedule.from_train_yaml(cfg)


def test_real_grl_schedule_loads_and_equals_the_file() -> None:
    cfg = yaml.safe_load((REPO / "configs" / "train.yaml").read_text(encoding="utf-8"))
    g = cfg["grl_schedule"]  # currently linear, 0.0 -> 1.0 over 3000 steps
    s = GRLSchedule.from_train_yaml(cfg)
    assert s == GRLSchedule(g["shape"], lambda_end=g["lambda_end"], lambda_start=g["lambda_start"],
                            ramp_steps=g["ramp_steps"])
    assert s.value(0) == g["lambda_start"] and s.value(g["ramp_steps"]) == g["lambda_end"]


# ======================================================================== labels from TRAIN only
def test_vocab_top_k_by_document_frequency() -> None:
    # document frequency: a in 3 bags, b in 2, c in 1 (the repeated "a" in bag 2 counts once)
    ls = LabelSpace.build(split="train", lexical_bags=[["a", "b"], ["a", "a"], ["c", "b"], ["a"], None],
                          vocab_top_k=2)
    assert ls.classes["lexical"] == ("a", "b")
    # tie (x, y both df 1) broken alphabetically
    assert LabelSpace.build(split="train", lexical_bags=[["y"], ["x"]], vocab_top_k=1).classes["lexical"] == ("x",)


def test_unseen_speaker_masked_never_new_class() -> None:
    ls = LabelSpace.build(split="train", speaker=["s2", "s1", "s1", None])
    assert ls.classes["speaker"] == ("s1", "s2")
    idx, avail = encode_classes(["s1", "s9", None, "s2"], ls.classes["speaker"])
    assert avail.tolist() == [True, False, False, True]
    assert idx[avail].tolist() == [0, 1]
    assert ls.size("speaker") == 2  # s9 did not add a class


def test_encode_bags_multi_hot() -> None:
    # vocab (a, b): ["a", "zz"] -> [1, 0] (zz out of vocab); None -> masked; [] -> valid all-zero
    y, avail = encode_bags([["a", "zz"], None, []], ("a", "b"))
    assert y.tolist() == [[1.0, 0.0], [0.0, 0.0], [0.0, 0.0]]
    assert avail.tolist() == [True, False, True]


@pytest.mark.parametrize("split", ["val", "test", "validation", ""])
def test_label_space_refuses_non_train(split: str, tmp_path: Path) -> None:
    with pytest.raises(AdversaryConfigError, match="split"):
        LabelSpace.build(split=split, speaker=["s1"])
    p = tmp_path / "ls.json"
    p.write_text(f'{{"format": "{A.LABEL_SPACE_FORMAT}", "split": "{split}", "classes": {{}}}}', encoding="utf-8")
    with pytest.raises(AdversaryConfigError, match="train"):
        LabelSpace.load(p)


def test_label_space_round_trip_and_specs(tmp_path: Path) -> None:
    ls = LabelSpace.build(split="train", speaker=["s1", "s2", "s3"], codec=["g711", "amr"])
    p = ls.save(tmp_path / "ls.json")
    assert LabelSpace.load(p).classes == ls.classes
    cfg = {"adversaries": {
        "label_space_path": str(p),
        "lexical": {"enabled": False}, "gender": {"enabled": False}, "age": {"enabled": False},
        "speaker": {"enabled": True, "hidden_dim": 4},
        "codec": {"enabled": True, "hidden_dim": 4},
    }}
    specs = adversary_specs(cfg)
    assert specs == {"speaker": HeadSpec(3, 4), "codec": HeadSpec(2, 4)}


def test_specs_rules() -> None:
    base = {k: {"enabled": False} for k in A.ADV_HEADS}
    with pytest.raises(AdversaryConfigError, match="enabled"):
        adversary_specs({"adversaries": {**base, "age": {"enabled": None}}})
    with pytest.raises(AdversaryConfigError, match="target"):
        adversary_specs({"adversaries": {**base, "lexical": {"enabled": True, "target": "words",
                                                              "vocab_top_k": 5, "hidden_dim": 2}}})
    with pytest.raises(AdversaryConfigError, match="not both"):
        adversary_specs({"adversaries": {**base, "label_space_path": "x.json",
                                         "gender": {"enabled": True, "num_classes": 2, "hidden_dim": 2}}})
    ok = adversary_specs({"adversaries": {**base, "gender": {"enabled": True, "num_classes": 2, "hidden_dim": 3}}})
    assert ok == {"gender": HeadSpec(2, 3)}
    with pytest.raises(AdversaryConfigError, match="adv_gender"):
        adversary_weights({"loss_weights": {"adv_gender": None}}, ["gender"])


def real_model_yaml() -> dict[str, Any]:
    return yaml.safe_load((REPO / "configs" / "model.yaml").read_text(encoding="utf-8"))


@pytest.mark.parametrize("head,key,match", [
    (head, "enabled", "enabled must be true or false") for head in A.ADV_HEADS
] + [
    (head, "num_classes", "num_classes or label_space_path must be set") for head in ("speaker", "gender", "age", "codec")
] + [
    (head, "hidden_dim", "hidden_dim must be set") for head in ("speaker", "gender", "age", "codec")
])
def test_real_adversaries_block_refuses_when_a_value_is_nulled(head: str, key: str, match: str) -> None:
    """Null-refusal tested on an IN-MEMORY copy of the real adversaries block (the file is not touched)."""
    cfg = copy.deepcopy(real_model_yaml())
    cfg["adversaries"][head][key] = None
    with pytest.raises(AdversaryConfigError, match=match):
        adversary_specs(cfg)


def test_real_adversaries_block_loads_with_expected_heads() -> None:
    """The filled configs/model.yaml: speaker, gender, age, codec enabled; lexical disabled."""
    cfg = real_model_yaml()
    adv = cfg["adversaries"]
    assert adv["label_space_path"] is None  # inline sizes are used; the file keeps this null on purpose
    specs = adversary_specs(cfg)
    assert set(specs) == {"speaker", "gender", "age", "codec"}
    assert adv["lexical"]["enabled"] is False and "lexical" not in specs
    for name, spec in specs.items():  # sizes come from the file itself, not from this test
        assert spec == HeadSpec(adv[name]["num_classes"], adv[name]["hidden_dim"])


# ======================================================================== masked adversary losses
def test_masked_ce_and_multilabel_bce_hand_values() -> None:
    # speaker: 3 classes, zero logits -> ce = ln3 for each available row; row 1 masked
    # lexical: zero logits, 2 tokens -> every element BCE = ln2; mean = ln2; row 2 masked
    # total = 2*ln3 + 0.5*ln2
    sp = torch.zeros(3, 3, requires_grad=True)
    lx = torch.zeros(3, 2, requires_grad=True)
    labels = AdversaryLabels(
        values={"speaker": torch.tensor([0, 0, 2]), "lexical": torch.tensor([[1.0, 0.0], [0.0, 1.0], [math.nan] * 2])},
        available={"speaker": bools(T, F, T), "lexical": bools(T, T, F)},
    )
    res = AdversaryLoss({"speaker": 2.0, "lexical": 0.5})({"speaker": sp, "lexical": lx}, labels)
    assert res.terms["speaker"].loss.item() == pytest.approx(LN3, abs=1e-6)
    assert res.terms["lexical"].loss.item() == pytest.approx(LN2, abs=1e-6)
    assert res.total.item() == pytest.approx(2 * LN3 + 0.5 * LN2, abs=1e-6)
    res.total.backward()
    assert torch.all(sp.grad[1] == 0) and torch.all(lx.grad[2] == 0)


def test_all_masked_adversary_is_finite_zero_with_graph() -> None:
    sp = torch.randn(2, 3, requires_grad=True)
    labels = AdversaryLabels(values={"speaker": torch.tensor([7, -1])}, available={"speaker": bools(F, F)})
    res = AdversaryLoss({"speaker": 1.0})({"speaker": sp}, labels)
    assert res.total.item() == 0.0 and not res.terms["speaker"].defined
    res.total.backward()
    assert torch.all(sp.grad == 0)


def test_invalid_available_adversary_labels() -> None:
    with pytest.raises(ValueError, match="class labels"):
        AdversaryLoss({"gender": 1.0})({"gender": torch.zeros(2, 2)},
                                       AdversaryLabels({"gender": torch.tensor([0, 2])}, {"gender": bools(T, T)}))
    with pytest.raises(AdversaryConfigError):
        AdversaryLoss({"gender": -1.0})
    with pytest.raises(AdversaryConfigError):
        Adversaries(4, {"gender": HeadSpec(1, 2)})  # classification needs >= 2 classes


# ======================================================================== training wiring
def _setup(adv_weight: float):
    cfg = FusionConfig(input_dim_a=6, input_dim_b=4, proj_dim_a=5, proj_dim_b=3, hidden_dim=7,
                       dropout=0.0, num_states=3, seed=0)
    model = FusionModel(cfg)
    main = MultiTaskLoss({"arousal_ccc": 1.0, "valence_ccc": 1.0, "state_ce": 1.0, "distress_bce": 1.0},
                         [1.0, 1.0, 1.0], 1.0)
    adv = Adversaries(7, {"speaker": HeadSpec(3, 4), "lexical": HeadSpec(2, 4)}, seed=1)
    adv_loss = AdversaryLoss({"speaker": adv_weight, "lexical": adv_weight})
    g = torch.Generator().manual_seed(2)
    inputs = (torch.randn(4, 6, generator=g), torch.randn(4, 4, generator=g),
              torch.zeros(4, 4, dtype=torch.bool), torch.ones(4, dtype=torch.bool))
    labels = Labels(torch.tensor([0.5, -0.5, 0.2, 0.0]), torch.tensor([0.1, 0.3, -0.4, 0.0]),
                    torch.tensor([0, 1, 2, 0]), torch.tensor([1.0, 0.0, 1.0, 0.0]),
                    {k: torch.ones(4, dtype=torch.bool) for k in TARGETS},
                    {k: torch.zeros(4, dtype=torch.bool) for k in TARGETS})
    adv_labels = AdversaryLabels(
        values={"speaker": torch.tensor([0, 1, 2, 0]), "lexical": torch.tensor([[1.0, 0], [0, 1.0], [1.0, 1.0], [0, 0]])},
        available={"speaker": torch.ones(4, dtype=torch.bool), "lexical": torch.ones(4, dtype=torch.bool)},
    )
    return model, main, adv, adv_loss, inputs, labels, adv_labels


def _main_only_grads(model, main, inputs, labels) -> list[torch.Tensor]:
    model.zero_grad()
    main(model(*inputs), labels).total.backward()
    return [p.grad.clone() for p in model.parameters()]


def test_adversary_weight_zero_leaves_main_outputs_loss_and_gradients_unchanged() -> None:
    model, main, adv, adv_loss, inputs, labels, adv_labels = _setup(adv_weight=0.0)
    ref_out = model(*inputs)
    ref_loss = main(ref_out, labels).total.item()
    ref_grads = _main_only_grads(model, main, inputs, labels)
    model.zero_grad()
    res = training_loss(model, main, adv, adv_loss, inputs, labels, adv_labels, lam=1.0)
    for a, b in ((res.outputs.arousal, ref_out.arousal), (res.outputs.state_logits, ref_out.state_logits),
                 (res.outputs.distress_logit, ref_out.distress_logit)):
        assert torch.equal(a, b)
    assert res.main.total.item() == ref_loss
    assert res.total.item() == ref_loss  # 0 * adversary terms
    res.total.backward()
    for p, g in zip(model.parameters(), ref_grads):
        assert torch.equal(p.grad, g)


def test_lambda_zero_encoder_gets_no_adversary_gradient_but_heads_learn() -> None:
    model, main, adv, adv_loss, inputs, labels, adv_labels = _setup(adv_weight=1.0)
    ref_grads = _main_only_grads(model, main, inputs, labels)
    model.zero_grad()
    res = training_loss(model, main, adv, adv_loss, inputs, labels, adv_labels, lam=0.0)
    assert res.adversary.total.item() > 0
    res.total.backward()
    for p, g in zip(model.parameters(), ref_grads):
        assert torch.equal(p.grad, g)  # exactly the main-only gradient
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in adv.parameters() if p.dim() == 2)


def test_positive_lambda_changes_encoder_gradient() -> None:
    model, main, adv, adv_loss, inputs, labels, adv_labels = _setup(adv_weight=1.0)
    ref_grads = _main_only_grads(model, main, inputs, labels)
    model.zero_grad()
    training_loss(model, main, adv, adv_loss, inputs, labels, adv_labels, lam=0.5).total.backward()
    assert not torch.equal(model.proj_a[0].weight.grad, ref_grads[0])


# ======================================================================== inference isolation
INFERENCE_FILES = [
    SRC / "vaani" / "models" / "fusion.py",
    SRC / "vaani" / "models" / "heads.py",
    SRC / "vaani" / "models" / "wavlm_branch.py",
    SRC / "vaani" / "features" / "baseline.py",
    SRC / "vaani" / "features" / "egemaps.py",
    *sorted((SRC / "vaani" / "safety").glob("*.py")),
    *sorted((SRC / "vaani" / "streaming").glob("*.py")),
    *sorted((SRC / "vaani" / "audio").glob("*.py")),
    *sorted((SRC / "vaani" / "demo").glob("*.py")),  # demo backend (D1): inference side
    *sorted((SRC / "vaani").glob("__init__.py")),
    *sorted((SRC / "vaani" / "models").glob("__init__.py")),
]


# Training-only code: adversaries, probes, losses (incl. the contrastive loss), the
# matched-text sampler and the training objective. Name fragments matched against imports.
# Offline-only data tooling (dataset loaders P1.1, metadata table P1.2) is forbidden in the
# inference path too ("vaani.data" also covers vaani.data.tables in the source scan; "training"
# covers the label mapping vaani.training.labels, P1.3).
TRAINING_ONLY_NAMES = ("adversaries", "probes", "losses", "training", "datasets", "objective",
                       "vaani.data", "loaders")
TRAINING_ONLY_MODULES = ("vaani.models.adversaries", "vaani.eval.probes", "vaani.models.losses",
                         "vaani.training.datasets", "vaani.training.objective", "vaani.training.labels",
                         "vaani.training.pipeline", "vaani.training.feature_provider", "vaani.training.train",
                         "vaani.data", "vaani.data.loaders", "vaani.data.tables", "vaani.data.splits")


def test_training_only_module_names_are_real() -> None:
    """Every forbidden module name exists, so the fresh-process check cannot pass on a typo."""
    import importlib.util
    missing = [m for m in TRAINING_ONLY_MODULES if importlib.util.find_spec(m) is None]
    assert not missing, missing


@pytest.mark.parametrize("path", INFERENCE_FILES, ids=lambda p: str(p.relative_to(SRC)))
def test_inference_sources_do_not_import_training_only_modules(path: Path) -> None:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            names.append(node.module or "")
            names += [f"{node.module}.{a.name}" for a in node.names]
        elif isinstance(node, ast.Import):
            names += [a.name for a in node.names]
    bad = [n for n in names if any(t in n for t in TRAINING_ONLY_NAMES)]
    assert not bad, f"{path.name} imports {bad}"


def test_inference_modules_do_not_load_adversaries_in_fresh_process() -> None:
    code = r"""
import importlib, pkgutil, sys
sys.path.insert(0, sys.argv[1])
mods = ["vaani.models.fusion", "vaani.models.heads", "vaani.models.wavlm_branch",
        "vaani.features.baseline", "vaani.features.egemaps"]
import vaani.safety, vaani.streaming, vaani.audio
for pkg in (vaani.safety, vaani.streaming, vaani.audio):
    mods += [m.name for m in pkgutil.walk_packages(pkg.__path__, pkg.__name__ + ".")]
for m in mods:
    importlib.import_module(m)
bad = [m for m in sys.argv[2].split(",") if m in sys.modules]
# No ASR in the inference path (AGENTS.md rule 3); sounddevice is imported lazily by mic_runner.
bad += [m for m in sys.modules if "whisper" in m.lower() or m == "sounddevice"]
print("IMPORTED", sorted(m for m in mods if m.startswith("vaani.streaming.")), "BAD", bad)
sys.exit(1 if bad else 0)
"""
    r = subprocess.run([sys.executable, "-c", code, str(SRC), ",".join(TRAINING_ONLY_MODULES)],
                       capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "BAD []" in r.stdout
    # The walk really reached the streaming engine (the test cannot pass vacuously).
    for name in ("engine", "file_runner", "mic_runner", "sources", "scoring", "aggregation", "torch_adapter"):
        assert f"'vaani.streaming.{name}'" in r.stdout, r.stdout


def test_fusion_state_dict_loads_and_runs_without_adversaries(tmp_path: Path) -> None:
    model, main, adv, adv_loss, inputs, labels, adv_labels = _setup(adv_weight=1.0)
    opt = torch.optim.SGD(list(model.parameters()) + list(adv.parameters()), lr=0.1)
    training_loss(model, main, adv, adv_loss, inputs, labels, adv_labels, lam=0.5).total.backward()
    opt.step()
    path = tmp_path / "fusion.pt"
    torch.save(model.state_dict(), path)
    state = torch.load(path, weights_only=True)
    assert not any("adv" in k or "_heads" in k for k in state)
    fresh = FusionModel(model.config)
    fresh.load_state_dict(state, strict=True)
    with torch.no_grad():
        assert torch.equal(fresh(*inputs).distress_logit, model(*inputs).distress_logit)
