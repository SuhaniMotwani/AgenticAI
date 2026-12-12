"""Tests for src/vaani/models/wavlm_branch.py (Branch A).

All tests except the last use a TINY randomly initialised WavLM built locally
(10 transformer layers, hidden size 16), so they run offline with no downloads.
The real-weights test skips unless microsoft/wavlm-base-plus is already in the local
Hugging Face cache (it never downloads).
"""

from __future__ import annotations

import ast
import copy
from pathlib import Path
from typing import Any

import pytest
import torch
import yaml
from transformers import WavLMConfig, WavLMForCTC, WavLMModel

from vaani.models import wavlm_branch as wb
from vaani.models.wavlm_branch import (
    WavLMBranch,
    WavLMBranchConfig,
    WavLMBranchConfigError,
    mean_std_pool,
)

REPO = Path(__file__).resolve().parents[1]
MODEL_YAML = REPO / "configs" / "model.yaml"
TINY_LAYERS = 10  # > 8 so we can prove layers 9 and 10 are dropped
SR = 16_000


# ---------------------------------------------------------------- helpers
def tiny_wavlm(seed: int = 0, **overrides: Any) -> WavLMModel:
    """Small random WavLM. Default conv kernels/strides are kept (320x downsampling)."""
    torch.manual_seed(seed)
    kw: dict[str, Any] = dict(
        hidden_size=16,
        num_hidden_layers=TINY_LAYERS,
        num_attention_heads=2,
        intermediate_size=32,
        conv_dim=(8,) * 7,
        num_conv_pos_embeddings=16,
        num_conv_pos_embedding_groups=2,
    )
    kw.update(overrides)
    return WavLMModel(WavLMConfig(**kw)).eval()


def yaml_wavlm_block() -> dict[str, Any]:
    return yaml.safe_load(MODEL_YAML.read_text(encoding="utf-8"))["wavlm"]


def make_config(**overrides: Any) -> WavLMBranchConfig:
    """Config with the spec layers from model.yaml and fixed test values for the other keys."""
    block = yaml_wavlm_block()
    d: dict[str, Any] = {
        "checkpoint": block["checkpoint"],
        "run_up_to_layer": block["run_up_to_layer"],
        "use_layers": block["use_layers"],
        # TEST VALUES ONLY (fixed here so these tests do not depend on the human-set values in model.yaml).
        "layer_weighting": "softmax",
        "pooling": "mean_std",
        "freeze_encoder": False,
        "embedding_dim": None,
    }
    d.update(overrides)
    return WavLMBranchConfig.from_dict(d)


def make_branch(seed: int = 0, **cfg_overrides: Any) -> WavLMBranch:
    return WavLMBranch(make_config(**cfg_overrides), tiny_wavlm(seed)).eval()


def audio(batch: int = 2, seconds: float = 1.0, seed: int = 1) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return 0.1 * torch.randn(batch, int(seconds * SR), generator=g)


# ---------------------------------------------------------------- layer indices
def test_model_yaml_layer_spec() -> None:
    block = yaml_wavlm_block()
    assert block["use_layers"] == [3, 4, 5, 6, 7, 8]
    assert block["run_up_to_layer"] == 8
    assert block["checkpoint"] == "microsoft/wavlm-base-plus"


def test_hidden_state_indices_come_from_model_yaml() -> None:
    branch = make_branch()
    assert branch.config.hidden_state_indices == (3, 4, 5, 6, 7, 8)
    assert branch.config.hidden_state_indices == tuple(yaml_wavlm_block()["use_layers"])


@pytest.mark.parametrize("stable_layer_norm", [False, True])
def test_one_hot_weight_selects_exact_hidden_state(stable_layer_norm: bool) -> None:
    """With all weight on layer k, the output equals mean+std of the FULL model's hidden_states[k].

    Proves (a) the 1-indexed convention hidden_states[k] = output of transformer layer k,
    and (b) truncation does not change layers 1..8.
    """
    full = tiny_wavlm(seed=3, do_stable_layer_norm=stable_layer_norm)
    branch = WavLMBranch(make_config(), copy.deepcopy(full)).eval()
    x = audio(2, 1.0)
    with torch.no_grad():
        ref = full(x, output_hidden_states=True).hidden_states
    assert len(ref) == TINY_LAYERS + 1
    for pos, k in enumerate((3, 4, 5, 6, 7, 8)):
        with torch.no_grad():
            branch.layer_logits.fill_(-1e4)
            branch.layer_logits[pos] = 0.0
            got = branch(x)
        assert torch.allclose(got, mean_std_pool(ref[k]), atol=1e-5), f"layer {k}"
        # and it is NOT the neighbouring layer (guards against an off-by-one)
        assert not torch.allclose(got, mean_std_pool(ref[k - 1]), atol=1e-3)


def test_only_first_8_layers_exist_and_run() -> None:
    branch = make_branch()
    assert branch.num_transformer_layers == 8
    assert branch.encoder.config.num_hidden_layers == 8
    names = {n for n, _ in branch.named_parameters()}
    assert any(".layers.7." in n for n in names)
    assert not any(".layers.8." in n or ".layers.9." in n for n in names)

    calls: list[int] = []
    hooks = [
        layer.register_forward_hook(lambda m, i, o, k=k: calls.append(k))
        for k, layer in enumerate(branch.encoder.encoder.layers)
    ]
    with torch.no_grad():
        branch(audio(1, 0.5))
    for h in hooks:
        h.remove()
    assert calls == list(range(8))


def test_layerdrop_disabled_so_indices_stay_fixed() -> None:
    enc = tiny_wavlm(seed=4, layerdrop=0.9)
    branch = WavLMBranch(make_config(freeze_encoder=False), enc).train()
    assert branch.encoder.config.layerdrop == 0.0
    for _ in range(5):  # would raise RuntimeError on a hidden-state count mismatch
        branch(audio(1, 0.5))


# ---------------------------------------------------------------- shape and weights
@pytest.mark.parametrize("batch,seconds", [(1, 1.0), (3, 3.0)])
def test_output_shape_on_random_audio(batch: int, seconds: float) -> None:
    branch = make_branch()
    with torch.no_grad():
        emb = branch(audio(batch, seconds))
    assert emb.shape == (batch, 2 * 16) == (batch, branch.embedding_dim)
    assert torch.isfinite(emb).all()


def test_embedding_dim_cross_check() -> None:
    WavLMBranch(make_config(embedding_dim=32), tiny_wavlm())
    with pytest.raises(WavLMBranchConfigError, match="embedding_dim"):
        WavLMBranch(make_config(embedding_dim=16), tiny_wavlm())


def test_layer_weights_uniform_softmax_and_learnable() -> None:
    branch = make_branch().train()
    w = branch.layer_weights()
    assert w.shape == (6,)
    assert torch.allclose(w, torch.full((6,), 1 / 6))
    branch(audio(2, 0.5)).pow(2).sum().backward()
    assert branch.layer_logits.grad is not None
    assert torch.isfinite(branch.layer_logits.grad).all()
    assert branch.layer_logits.grad.abs().sum() > 0


def test_weighted_sum_matches_manual() -> None:
    branch = make_branch()
    with torch.no_grad():
        branch.layer_logits.copy_(torch.tensor([0.5, -1.0, 2.0, 0.0, 1.0, -0.5]))
        x = audio(2, 1.0)
        mixed, fmask = branch.weighted_hidden(x)
        hs = branch.encoder(x, output_hidden_states=True).hidden_states
        w = torch.softmax(branch.layer_logits, 0)
        manual = sum(w[j] * hs[k] for j, k in enumerate((3, 4, 5, 6, 7, 8)))
    assert fmask is None
    assert torch.allclose(mixed, manual, atol=1e-6)


# ---------------------------------------------------------------- pooling
def test_mean_std_pool_hand_computed() -> None:
    h = torch.tensor([[[1.0, 0.0], [3.0, 0.0], [100.0, 7.0]]])  # (1, 3 frames, 2 dims)
    mask = torch.tensor([[True, True, False]])  # last frame is padding
    out = mean_std_pool(h, mask)
    # dim0: frames 1, 3 -> mean 2, pop std 1; dim1: 0, 0 -> mean 0, std floored at sqrt(eps)
    expected = torch.tensor([[2.0, 0.0, 1.0, wb._VAR_EPS**0.5]])
    assert torch.allclose(out, expected, atol=1e-6)
    unmasked = mean_std_pool(h[:, :2])
    assert torch.allclose(out, unmasked, atol=1e-6)


def test_attention_mask_excludes_padding_frames() -> None:
    branch = make_branch()
    x = audio(2, 1.0)
    mask = torch.ones_like(x, dtype=torch.long)
    mask[1, SR // 2 :] = 0  # second item is half padding
    with torch.no_grad():
        mixed, fmask = branch.weighted_hidden(x, mask)
        emb = branch(x, mask)
    assert fmask is not None and fmask.shape == mixed.shape[:2]
    assert fmask[0].all() and not fmask[1].all()
    n1 = int(fmask[1].sum())
    assert torch.allclose(emb[1], mean_std_pool(mixed[1:2, :n1])[0], atol=1e-5)


# ---------------------------------------------------------------- freezing
def test_freeze_encoder_true() -> None:
    branch = make_branch(freeze_encoder=True).train()
    assert all(not p.requires_grad for p in branch.encoder.parameters())
    assert branch.layer_logits.requires_grad
    assert not branch.encoder.training  # stays in eval mode
    branch(audio(1, 0.5)).sum().backward()
    assert branch.layer_logits.grad is not None


def test_freeze_encoder_false() -> None:
    branch = make_branch(freeze_encoder=False).train()
    assert all(p.requires_grad for p in branch.encoder.parameters())
    assert branch.encoder.training


# ---------------------------------------------------------------- config validation
@pytest.mark.parametrize("key", ["run_up_to_layer", "use_layers", "layer_weighting", "pooling", "freeze_encoder"])
def test_required_null_keys_rejected(key: str) -> None:
    d = {"checkpoint": None, "run_up_to_layer": 8, "use_layers": [3, 4, 5, 6, 7, 8],
         "layer_weighting": "softmax", "pooling": "mean_std", "freeze_encoder": False}
    d[key] = None
    with pytest.raises(WavLMBranchConfigError, match=key):
        WavLMBranchConfig.from_dict(d)


def test_current_model_yaml_loads_filled_values() -> None:
    """The filled configs/model.yaml wavlm block loads (config only; nothing is downloaded)."""
    cfg = yaml.safe_load(MODEL_YAML.read_text(encoding="utf-8"))
    w = cfg["wavlm"]
    c = WavLMBranchConfig.from_model_yaml(cfg)
    assert c.use_layers == tuple(w["use_layers"]) and c.run_up_to_layer == max(w["use_layers"])
    assert (c.layer_weighting, c.pooling, c.freeze_encoder) == (w["layer_weighting"], w["pooling"], w["freeze_encoder"])
    assert c.embedding_dim == w["embedding_dim"] is not None


@pytest.mark.parametrize("key", ["run_up_to_layer", "use_layers", "layer_weighting", "pooling", "freeze_encoder"])
def test_current_model_yaml_copy_refuses_null(key: str) -> None:
    """Null-refusal tested on an IN-MEMORY copy of the real model.yaml (the file is not touched)."""
    cfg = copy.deepcopy(yaml.safe_load(MODEL_YAML.read_text(encoding="utf-8")))
    cfg["wavlm"][key] = None
    with pytest.raises(WavLMBranchConfigError, match=key):
        WavLMBranchConfig.from_model_yaml(cfg)


@pytest.mark.parametrize(
    "overrides,match",
    [
        ({"use_layers": [3, 4, 9], "run_up_to_layer": 8}, "run_up_to_layer"),
        ({"use_layers": [3, 4, 5], "run_up_to_layer": 8}, "run_up_to_layer"),
        ({"use_layers": [0, 1, 2], "run_up_to_layer": 2}, "1-indexed"),
        ({"use_layers": [4, 3, 8]}, "increasing"),
        ({"use_layers": [3, 3, 8]}, "increasing"),
        ({"use_layers": []}, "non-empty"),
        ({"use_layers": [3, True, 8]}, "integers"),
        ({"run_up_to_layer": 0, "use_layers": [0]}, "positive"),
        ({"layer_weighting": "mean"}, "layer_weighting"),
        ({"pooling": "attentive"}, "pooling"),
        ({"freeze_encoder": "yes"}, "freeze_encoder"),
        ({"embedding_dim": 0}, "embedding_dim"),
        ({"checkpoint": ""}, "checkpoint"),
    ],
)
def test_invalid_config_rejected(overrides: dict[str, Any], match: str) -> None:
    with pytest.raises(WavLMBranchConfigError, match=match):
        make_config(**overrides)


def test_encoder_too_shallow_rejected() -> None:
    with pytest.raises(WavLMBranchConfigError, match="transformer layers"):
        WavLMBranch(make_config(), tiny_wavlm(num_hidden_layers=6))


def test_from_pretrained_requires_checkpoint() -> None:
    with pytest.raises(WavLMBranchConfigError, match="checkpoint"):
        WavLMBranch.from_pretrained(make_config(checkpoint=None), local_files_only=True)


# ---------------------------------------------------------------- input validation
def test_input_validation() -> None:
    branch = make_branch()
    with pytest.raises(ValueError, match="2-D"):
        branch(torch.zeros(SR))
    with pytest.raises(ValueError, match="floating"):
        branch(torch.zeros(1, SR, dtype=torch.long))
    bad = audio(1, 0.5)
    bad[0, 10] = float("nan")
    with pytest.raises(ValueError, match="NaN"):
        branch(bad)
    n = branch.min_samples()
    assert n == 400  # default WavLM conv stack: receptive field of one frame
    with pytest.raises(ValueError, match="at least"):
        branch(torch.zeros(1, n - 1))
    branch(0.1 * torch.randn(1, n))  # exactly one frame is fine
    mask = torch.ones(1, SR, dtype=torch.long)
    mask[0, 100:] = 0
    with pytest.raises(ValueError, match="unmasked"):
        branch(audio(1, 1.0), mask)


# ---------------------------------------------------------------- export of used layers only
def test_save_load_used_layers_round_trip(tmp_path: Path) -> None:
    branch = make_branch()
    with torch.no_grad():
        branch.layer_logits.copy_(torch.linspace(-1, 1, 6))
    path = branch.save_used_layers(tmp_path / "wavlm_used.pt")

    blob = torch.load(path, map_location="cpu", weights_only=True)
    keys = list(blob["state_dict"])
    assert blob["wavlm_config"]["num_hidden_layers"] == 8
    assert blob["branch_config"]["use_layers"] == [3, 4, 5, 6, 7, 8]
    layer_ids = {int(k.split(".layers.")[1].split(".")[0]) for k in keys if ".layers." in k}
    assert layer_ids == set(range(8))  # python 0..7 = transformer layers 1..8
    assert "layer_logits" in keys

    loaded = WavLMBranch.load_used_layers(path).eval()
    assert loaded.num_transformer_layers == 8
    x = audio(2, 1.0)
    with torch.no_grad():
        assert torch.allclose(branch(x), loaded(x), atol=1e-6)


def test_used_state_dict_smaller_than_full() -> None:
    full = tiny_wavlm()
    full_n = sum(v.numel() for v in full.state_dict().values())
    branch = WavLMBranch(make_config(), copy.deepcopy(full))
    used_n = sum(v.numel() for k, v in branch.used_state_dict().items() if k != "layer_logits")
    assert used_n < full_n


def test_save_refuses_repo_paths_outside_models() -> None:
    branch = make_branch()
    refused = (
        REPO / "x.pt",
        REPO / "data" / "processed" / "x.pt",
        REPO / "src" / "vaani" / "models" / "x.pt",  # a "models" folder, but not <repo>/models/
        REPO / "models_extra" / "x.pt",  # look-alike prefix
        REPO / "models" / ".." / "configs" / "x.pt",  # escapes models/ via ..
        REPO / "models",  # the folder itself, not a file below it
    )
    for p in refused:
        with pytest.raises(ValueError, match="outside <repo>/models/"):
            branch.save_used_layers(p)
        assert not p.is_file()


def test_real_repo_models_dir_passes_guard() -> None:
    """Guard only (no file written): paths below the real <repo>/models/ are accepted."""
    for p in (REPO / "models" / "x.pt", REPO / "models" / "wavlm" / "v1" / "x.pt"):
        wb._refuse_repo_path(p, allow_models_dir=True)
    # The models/ exception is opt-in: the default guard (used for cache_dir) still refuses.
    with pytest.raises(ValueError, match="inside the repository"):
        wb._refuse_repo_path(REPO / "models" / "x.pt")


def test_save_under_models_dir_writes_and_loads(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Full save in a FAKE repo root, so the test never writes into the real repository."""
    fake_repo = tmp_path / "repo"
    fake_repo.mkdir()
    monkeypatch.setattr(wb, "_REPO_ROOT", fake_repo.resolve())
    branch = make_branch()

    ok = branch.save_used_layers(fake_repo / "models" / "wavlm" / "used.pt")
    assert ok.is_file()
    x = audio(1, 0.5)
    with torch.no_grad():
        assert torch.allclose(branch(x), WavLMBranch.load_used_layers(ok).eval()(x), atol=1e-6)

    for p in (fake_repo / "x.pt", fake_repo / "data" / "x.pt", fake_repo / "models" / ".." / "x.pt"):
        with pytest.raises(ValueError, match="outside <repo>/models/"):
            branch.save_used_layers(p)
        assert not p.exists()
    assert not (fake_repo / "data").exists()  # refused before any folder was created


def test_load_rejects_foreign_file(tmp_path: Path) -> None:
    p = tmp_path / "other.pt"
    torch.save({"format": "something-else"}, p)
    with pytest.raises(ValueError, match="not a"):
        WavLMBranch.load_used_layers(p)


# ---------------------------------------------------------------- no ASR / text
FORBIDDEN = ("whisper", "ctc", "tokeniz", "processor", "speech_recognition", "asr", "lm_head", "generate", "text")


def test_module_imports_and_names_contain_no_asr_or_text() -> None:
    src = Path(wb.__file__).read_text(encoding="utf-8")
    tree = ast.parse(src)
    names: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            names += [node.module or ""] + [a.name for a in node.names]
        elif isinstance(node, ast.Attribute):
            names.append(node.attr)
        elif isinstance(node, ast.Name):
            names.append(node.id)
    bad = sorted({n for n in names for f in FORBIDDEN if f in n.lower()})
    assert bad == [], f"ASR/text-related identifiers in wavlm_branch.py: {bad}"


def test_ctc_model_rejected() -> None:
    torch.manual_seed(0)
    cfg = tiny_wavlm().config
    ctc = WavLMForCTC(WavLMConfig(**{**cfg.to_dict(), "vocab_size": 8}))
    with pytest.raises(WavLMBranchConfigError, match="WavLMModel"):
        WavLMBranch(make_config(), ctc)  # type: ignore[arg-type]
    with pytest.raises(WavLMBranchConfigError, match="WavLMModel"):
        WavLMBranch(make_config(), torch.nn.Linear(2, 2))  # type: ignore[arg-type]


def test_branch_has_no_head_modules() -> None:
    branch = make_branch()
    for name, mod in branch.named_modules():
        assert "lm_head" not in name and "ctc" not in name.lower()
        assert not isinstance(mod, WavLMForCTC)


# ---------------------------------------------------------------- real weights (skips offline)
def _block_network(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """Make every outgoing socket connection fail, and record that it was attempted."""
    import socket

    attempts: list[Any] = []

    def refuse(self: socket.socket, address: Any, *a: Any, **k: Any) -> None:
        attempts.append(address)
        raise OSError("network blocked by test")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket.socket, "connect_ex", refuse)
    return attempts


def _join_conversion_threads() -> None:
    import threading

    for t in threading.enumerate():
        if t.name == "Thread-auto_conversion":
            t.join(timeout=30)


@pytest.mark.parametrize("before", [None, "keep"])
def test_from_pretrained_restores_conversion_env(before: str | None, monkeypatch: pytest.MonkeyPatch) -> None:
    """The temporary DISABLE_SAFETENSORS_CONVERSION setting is undone, even on failure."""
    import os

    _block_network(monkeypatch)
    if before is None:
        monkeypatch.delenv(wb._NO_CONVERSION_ENV, raising=False)
    else:
        monkeypatch.setenv(wb._NO_CONVERSION_ENV, before)
    with pytest.raises(OSError):  # a repo id that is certainly not cached
        WavLMBranch.from_pretrained(make_config(checkpoint="vaani-test/not-a-real-model"), local_files_only=True)
    assert os.environ.get(wb._NO_CONVERSION_ENV) == before


def test_real_weights_if_cached(monkeypatch: pytest.MonkeyPatch) -> None:
    """Uses microsoft/wavlm-base-plus ONLY if already cached locally.

    Never downloads and never even opens a network connection (including transformers'
    background safetensors auto-conversion thread): all sockets are blocked and recorded.
    """
    cfg = make_config()
    attempts = _block_network(monkeypatch)
    try:
        branch = WavLMBranch.from_pretrained(cfg, local_files_only=True).eval()
    except OSError as exc:  # not cached (huggingface raises an OSError subclass)
        _join_conversion_threads()
        assert attempts == [], f"network connection attempted: {attempts}"
        pytest.skip(f"{cfg.checkpoint} weights not in the local Hugging Face cache ({type(exc).__name__}); "
                    "this test never downloads")
    _join_conversion_threads()
    assert attempts == [], f"network connection attempted while loading cached weights: {attempts}"
    assert branch.hidden_size == 768
    assert branch.num_transformer_layers == 8
    with torch.no_grad():
        emb = branch(audio(1, 3.0))
    assert emb.shape == (1, 1536)
    assert torch.isfinite(emb).all()
