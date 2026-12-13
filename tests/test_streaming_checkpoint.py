"""Shared inference checkpoint loader (src/vaani/streaming/checkpoint.py, D1b).

This TEST file may import the training code (to compare the format string and the best.pt
layout); the loader module itself may not, which a fresh-process check confirms. Checkpoints
here are TINY synthetic ones written with torch.save into pytest temporary folders (a tiny
random WavLM with 8 layers of width 16; never a real model, nothing downloaded).
"""

from __future__ import annotations

import ast
import hashlib
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from transformers import WavLMConfig, WavLMModel  # noqa: E402

import vaani.streaming.checkpoint as C  # noqa: E402
from vaani.models.fusion import FusionConfig, FusionModel  # noqa: E402
from vaani.models.wavlm_branch import WavLMBranch, WavLMBranchConfig  # noqa: E402
from vaani.streaming.torch_adapter import TorchFusionAdapter  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
SAFETY_DIR = SRC / "vaani" / "safety"
TRAIN_SRC = SRC / "vaani" / "training" / "train.py"
CK_SRC = SRC / "vaani" / "streaming" / "checkpoint.py"
SR = 400  # TEST sample rate
NAMES = ("calm", "sad")


def _safety_hashes() -> dict[str, str]:
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(SAFETY_DIR.glob("*.py"))}


SAFETY_BEFORE = _safety_hashes()


# ============================================================================ tiny TEST model
def model_cfg(hidden_dim: int = 8) -> dict[str, Any]:
    """A TEST model.yaml (tiny sizes; never the real configs/model.yaml)."""
    return {
        "seed": 0,
        "wavlm": {"checkpoint": "test/tiny-wavlm", "run_up_to_layer": 8, "use_layers": [3, 4, 5, 6, 7, 8],
                  "layer_weighting": "softmax", "pooling": "mean_std", "freeze_encoder": True, "embedding_dim": 32},
        "fusion": {"input_dim_b": 7, "proj_dim_a": 4, "proj_dim_b": 4, "hidden_dim": hidden_dim, "dropout": 0.1},
        "heads": {"num_states": 2},
    }


def tiny_branch(config: WavLMBranchConfig) -> WavLMBranch:
    torch.manual_seed(0)  # the same frozen "encoder" every time (stands in for the cached weights)
    enc = WavLMModel(WavLMConfig(hidden_size=16, num_hidden_layers=8, num_attention_heads=2, intermediate_size=32,
                                 conv_dim=(8,) * 7, num_conv_pos_embeddings=16, num_conv_pos_embedding_groups=2))
    return WavLMBranch(config, enc)


@pytest.fixture
def cached_wavlm(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """WavLMBranch.from_pretrained -> the tiny branch; records how it was called."""
    calls: list[dict[str, Any]] = []
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")  # restored after the test; the loader must set "1"
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "0")

    def fake(cls: Any, config: WavLMBranchConfig, *, local_files_only: bool = False, cache_dir: Any = None) -> Any:
        calls.append({"local_files_only": local_files_only, "hub_offline": os.environ.get("HF_HUB_OFFLINE"),
                      "tf_offline": os.environ.get("TRANSFORMERS_OFFLINE"), "checkpoint": config.checkpoint})
        return tiny_branch(config)

    monkeypatch.setattr(WavLMBranch, "from_pretrained", classmethod(fake))
    return calls


def trained_parts(cfg: dict[str, Any]) -> tuple[WavLMBranch, FusionModel]:
    branch = tiny_branch(WavLMBranchConfig.from_model_yaml(cfg))
    torch.manual_seed(7)
    with torch.no_grad():
        branch.layer_logits.copy_(torch.randn(branch.layer_logits.shape))
    fusion = FusionModel(FusionConfig.from_model_yaml(cfg))
    return branch, fusion


def blob_for(branch: WavLMBranch, fusion: FusionModel, **over: Any) -> dict[str, Any]:
    """The layout training writes to best.pt (see test_best_pt_layout_matches_training below)."""
    blob = {"format": C.CHECKPOINT_FORMAT, "finished": True, "run_name": "test_run", "tiny": True, "seed": 0,
            "config_hash": "x", "ablation": {"branches": "both"}, "best_epoch": 3, "restored_epoch": 3,
            "best_score": 0.5,
            "model": {"fusion": fusion.state_dict(),
                      "wavlm": {k: v for k, v in branch.state_dict().items() if k == "layer_logits"},
                      "adversaries": None}}
    blob.update(over)
    return blob


def write(tmp_path: Path, blob: Any, *, raw: bytes | None = None) -> Path:
    d = tmp_path / "checkpoints" / "test_run" / "seed_0"
    d.mkdir(parents=True)
    if raw is not None:
        (d / "best.pt").write_bytes(raw)
    else:
        torch.save(blob, d / "best.pt")
    return d


def window() -> np.ndarray:
    x = np.full(3 * SR, 0.1, dtype=np.float32)
    x[1::2] = -0.1
    return x


# ============================================================================ format and layout
def test_checkpoint_format_string_equals_the_training_one() -> None:
    from vaani.training.train import CKPT_FORMAT  # this TEST file may import training; the loader may not

    assert C.CHECKPOINT_FORMAT == CKPT_FORMAT


def test_best_pt_layout_matches_training() -> None:
    """The keys the loader reads are the keys training writes into best.pt (source check)."""
    tree = ast.parse(TRAIN_SRC.read_text(encoding="utf-8"))
    best_keys: set[str] = set()
    state_keys: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Dict):
            keys = {k.value for k in node.keys if isinstance(k, ast.Constant) and isinstance(k.value, str)}
            if {"format", "finished"} <= keys:
                best_keys |= keys
            if {"fusion", "wavlm", "adversaries"} <= keys:
                state_keys |= keys
    assert {"format", "finished", "ablation", "best_epoch", "model"} <= best_keys
    assert {"fusion", "wavlm"} <= state_keys
    assert '"branches": self.branches' in TRAIN_SRC.read_text(encoding="utf-8")  # ablation.branches


def test_loader_module_imports_nothing_training_only_in_a_fresh_process() -> None:
    code = r"""
import sys
sys.path.insert(0, sys.argv[1])
import vaani.streaming.checkpoint
bad = [m for m in sys.modules if m.startswith(("vaani.training", "vaani.data", "vaani.models.adversaries",
       "vaani.models.losses", "vaani.eval.probes")) or "whisper" in m.lower()]
print("BAD", bad)
sys.exit(1 if bad else 0)
"""
    r = subprocess.run([sys.executable, "-c", code, str(SRC)], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0 and "BAD []" in r.stdout, r.stdout + r.stderr
    tree = ast.parse(CK_SRC.read_text(encoding="utf-8"))
    mods = [n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
    mods += [a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names]
    assert not [m for m in mods if m.startswith(("vaani.training", "vaani.data", "vaani.eval"))
                or any(t in m for t in ("adversaries", "losses", "probes", "whisper"))], mods


# ============================================================================ success
def test_round_trip_loads_the_same_model_offline(tmp_path: Path, cached_wavlm: list[dict[str, Any]]) -> None:
    cfg = model_cfg()
    branch, fusion = trained_parts(cfg)
    d = write(tmp_path, blob_for(branch, fusion))
    loaded = C.load_checkpoint(d, cfg, NAMES)
    sha = hashlib.sha256((d / "best.pt").read_bytes()).hexdigest()[:12]
    assert loaded.sha256_12 == sha and loaded.best_epoch == 3
    assert loaded.checkpoint_id == f"test_run/seed_0 best epoch 3 sha256:{sha}"
    assert isinstance(loaded.model, TorchFusionAdapter)
    assert cached_wavlm == [{"local_files_only": True, "hub_offline": "1", "tf_offline": "1",
                             "checkpoint": "test/tiny-wavlm"}]
    z, miss = np.zeros(7), np.zeros(7, dtype=bool)
    want = TorchFusionAdapter(branch, fusion, list(NAMES)).score(window(), SR, z, miss, True)
    assert loaded.model.score(window(), SR, z, miss, True) == want  # the very same weights


# ============================================================================ refusals
def test_missing_folder_and_unfinished_seed_are_refused(tmp_path: Path) -> None:
    with pytest.raises(C.CheckpointError, match="checkpoint folder not found"):
        C.load_checkpoint(tmp_path / "nope", model_cfg(), NAMES)
    d = tmp_path / "run" / "seed_1"
    d.mkdir(parents=True)
    with pytest.raises(C.CheckpointError, match="no best.pt in seed_1"):
        C.load_checkpoint(d, model_cfg(), NAMES)


@pytest.mark.parametrize("case, match", [
    ("garbage", "cannot read best.pt"),
    ("not_a_dict", "not a finished vaani-train-checkpoint-v1"),
    ("other_format", "not a finished vaani-train-checkpoint-v1"),
    ("unfinished", "not a finished vaani-train-checkpoint-v1"),
    ("wavlm_only", "only 'both' can be loaded"),
    ("no_ablation", "only 'both' can be loaded"),
    ("no_fusion", "does not match configs/model.yaml"),
    ("no_layer_logits", "WavLM weights do not match"),
    ("extra_wavlm_key", "WavLM weights do not match"),
])
def test_bad_checkpoints_are_refused(tmp_path: Path, cached_wavlm: list[dict[str, Any]], case: str,
                                     match: str) -> None:
    branch, fusion = trained_parts(model_cfg())
    good = blob_for(branch, fusion)
    blobs: dict[str, Any] = {
        "not_a_dict": [1, 2, 3],
        "other_format": blob_for(branch, fusion, format="something-else"),
        "unfinished": blob_for(branch, fusion, finished=False),
        "wavlm_only": blob_for(branch, fusion, ablation={"branches": "wavlm_only"}),
        "no_ablation": {k: v for k, v in good.items() if k != "ablation"},
        "no_fusion": blob_for(branch, fusion, model={"wavlm": good["model"]["wavlm"]}),
        "no_layer_logits": blob_for(branch, fusion, model={"fusion": fusion.state_dict(), "wavlm": {}}),
        "extra_wavlm_key": blob_for(branch, fusion, model={"fusion": fusion.state_dict(), "wavlm": {
            **good["model"]["wavlm"], "not_a_param": torch.zeros(1)}}),
    }
    d = write(tmp_path, blobs.get(case), raw=b"not a torch file" if case == "garbage" else None)
    with pytest.raises(C.CheckpointError, match=match):
        C.load_checkpoint(d, model_cfg(), NAMES)


def test_architecture_or_state_mismatch_is_refused(tmp_path: Path, cached_wavlm: list[dict[str, Any]]) -> None:
    branch, fusion = trained_parts(model_cfg())
    d = write(tmp_path, blob_for(branch, fusion))
    with pytest.raises(C.CheckpointError, match="does not match configs/model.yaml"):
        C.load_checkpoint(d, model_cfg(hidden_dim=9), NAMES)  # fusion sizes differ from the weights
    with pytest.raises(C.CheckpointError, match="state names do not match"):
        C.load_checkpoint(d, model_cfg(), ("calm", "sad", "angry"))
    assert C.load_checkpoint(d, model_cfg(), NAMES).best_epoch == 3  # the same file loads with matching configs


def test_wavlm_not_in_the_local_cache_is_refused_and_never_downloaded(tmp_path: Path,
                                                                       monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "0")
    seen: list[Any] = []

    def not_cached(cls: Any, config: Any, *, local_files_only: bool = False, cache_dir: Any = None) -> Any:
        seen.append((local_files_only, os.environ.get("HF_HUB_OFFLINE")))
        raise OSError("not in the local cache")

    monkeypatch.setattr(WavLMBranch, "from_pretrained", classmethod(not_cached))
    branch, fusion = trained_parts(model_cfg())
    d = write(tmp_path, blob_for(branch, fusion))
    with pytest.raises(C.CheckpointError, match="nothing is ever downloaded"):
        C.load_checkpoint(d, model_cfg(), NAMES)
    assert seen == [(True, "1")]


# ============================================================================ the demo uses it
def test_demo_loader_is_the_shared_loader_and_refusals_become_demo_errors(tmp_path: Path) -> None:
    from vaani.demo import adapter as A

    assert A.load_checkpoint is C.load_checkpoint and A.CKPT_FORMAT == C.CHECKPOINT_FORMAT
    assert not hasattr(A, "LoadedModel") and not hasattr(A, "_sha12")  # no second copy left in the demo
    cfgs = {"model": model_cfg(), "states_mapping": {"target_states": list(NAMES)}}
    with pytest.raises(A.DemoError, match="checkpoint folder not found"):
        A.load_checkpoint_model(tmp_path / "nope", cfgs)


# ============================================================================ safety layer untouched (keep last)
def test_zz_safety_layer_files_are_unchanged_by_this_test_run() -> None:
    assert _safety_hashes() == SAFETY_BEFORE
