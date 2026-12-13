"""Load a finished training checkpoint as a scoring model for inference (demo, evaluation).

Inference side: imports nothing training-only and no ASR. The checkpoint format string below
is COPIED from the training code; that module is never imported here (a test checks that the
two strings are equal). Offline only: the Hugging Face hub is switched to offline mode and the
frozen WavLM encoder is loaded from the LOCAL cache with ``local_files_only=True``; nothing is
ever downloaded.

What ``best.pt`` must hold (written by training at the end of a finished run):
``format`` == :data:`CHECKPOINT_FORMAT`, ``finished`` True, ``ablation.branches`` (only
``"both"`` is supported here: WavLM + eGeMAPS), ``best_epoch``, and ``model.fusion`` (fusion +
heads state dict) and ``model.wavlm`` (the trainable part of the WavLM branch: its layer
weights when the encoder is frozen). The distress probability of the loaded model is
UNCALIBRATED (no calibration exists yet, P4.8).
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

CHECKPOINT_FORMAT = "vaani-train-checkpoint-v1"
BEST_FILE = "best.pt"
SUPPORTED_BRANCHES = "both"


class CheckpointError(ValueError):
    """The checkpoint is missing, unfinished, of another format or does not match the configs."""


@dataclass(frozen=True)
class LoadedCheckpoint:
    """A scoring model built from a training checkpoint."""

    model: Any  # vaani.streaming.torch_adapter.TorchFusionAdapter
    checkpoint_id: str  # "<run>/<seed folder> best epoch <n> sha256:<12 hex>"
    best_epoch: Any
    sha256_12: str


def sha256_12(path: Path) -> str:
    """First 12 hex digits of the file's sha256 (identifies the exact weights).

    Reads the whole file (``torch.load`` reads it all anyway); streaming sources make no
    ``open`` call at all (tests/test_streaming_engine.py checks the source)."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:12]


def load_checkpoint(checkpoint_dir: Path, model_cfg: Mapping[str, Any], state_names: Sequence[str]) -> LoadedCheckpoint:
    """``<checkpoints>/<run>/seed_<S>`` -> TorchFusionAdapter (WavLM branch + fusion), offline only.

    Args:
        checkpoint_dir: A seed folder holding ``best.pt``.
        model_cfg: Parsed configs/model.yaml (the architecture must match the weights).
        state_names: Discrete-state names in head order (states_mapping.yaml target_states).

    Raises:
        CheckpointError: anything missing, unfinished, unreadable or not matching the configs.
    """
    d = Path(checkpoint_dir)
    if not d.is_dir():
        raise CheckpointError(f"checkpoint folder not found: {d} (expected <checkpoints>/<run>/seed_<S>)")
    best = d / BEST_FILE
    if not best.is_file():
        raise CheckpointError(f"no {BEST_FILE} in {d.name}: that seed has not finished training")
    os.environ["HF_HUB_OFFLINE"] = "1"  # no outbound network at any point
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import torch

    from vaani.models.fusion import FusionConfig, FusionModel
    from vaani.models.wavlm_branch import WavLMBranch, WavLMBranchConfig
    from vaani.streaming.torch_adapter import TorchFusionAdapter

    try:
        blob = torch.load(best, map_location="cpu", weights_only=True)
    except Exception as exc:  # noqa: BLE001 - any unreadable file is the same refusal
        raise CheckpointError(f"cannot read {best.name}: {type(exc).__name__}") from exc
    if not isinstance(blob, dict) or blob.get("format") != CHECKPOINT_FORMAT or blob.get("finished") is not True:
        raise CheckpointError(f"{best.name} is not a finished {CHECKPOINT_FORMAT} checkpoint")
    branches = (blob.get("ablation") or {}).get("branches")
    if branches != SUPPORTED_BRANCHES:
        raise CheckpointError(f"the checkpoint was trained with ablation branches={branches!r}; "
                              f"only {SUPPORTED_BRANCHES!r} can be loaded for inference")
    weights = blob.get("model") or {}
    try:
        fusion = FusionModel(FusionConfig.from_model_yaml(model_cfg))
        fusion.load_state_dict(weights["fusion"], strict=True)
        wcfg = WavLMBranchConfig.from_model_yaml(model_cfg)
    except (KeyError, RuntimeError, ValueError) as exc:
        raise CheckpointError(f"the checkpoint does not match configs/model.yaml: {exc}") from exc
    try:
        branch = WavLMBranch.from_pretrained(wcfg, local_files_only=True)
    except Exception as exc:  # noqa: BLE001
        raise CheckpointError(f"WavLM weights {wcfg.checkpoint!r} are not in the local Hugging Face cache "
                              f"({type(exc).__name__}); nothing is ever downloaded") from exc
    missing, unexpected = branch.load_state_dict(weights.get("wavlm") or {}, strict=False)
    if unexpected or "layer_logits" in missing or (not wcfg.freeze_encoder and missing):
        raise CheckpointError("the checkpoint's WavLM weights do not match configs/model.yaml wavlm.*")
    try:
        model = TorchFusionAdapter(branch, fusion, list(state_names))
    except ValueError as exc:
        raise CheckpointError(f"state names do not match the checkpoint's heads: {exc}") from exc
    sha = sha256_12(best)
    epoch = blob.get("best_epoch")
    return LoadedCheckpoint(model, f"{d.parent.name}/{d.name} best epoch {epoch} sha256:{sha}", epoch, sha)
