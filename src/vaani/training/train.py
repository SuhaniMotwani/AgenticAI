"""Training loop (P4.7). TRAINING ONLY: no inference module imports this file (isolation tests).

Composes the existing parts and adds no new loss:
- data: src/vaani/training/pipeline.py (TRAIN and VAL partitions ONLY: the test split files are
  never opened and there is no code path that builds a test loader) with the Branch B provider of
  src/vaani/training/feature_provider.py; telephony augmentation on the fly on TRAIN only;
- model: models/wavlm_branch.py (Branch A, loaded and frozen as model.yaml says) + models/fusion.py;
- objective: training/objective.py ``training_objective`` = MultiTaskLoss (losses.py) +
  contrastive (losses.py) + adversaries through the GRL (models/adversaries.py);
- metrics: eval/metrics.py (``ccc``, ``uar``, ``threshold_at_far``).

Settings come from configs/*.yaml only; a needed null key stops the run with exit code 2 and a
message naming the key. train.yaml: seeds, device, num_workers, optim.* (optimizer adamw, scheduler
cosine), batch_size, max_epochs, early_stopping.*, loss_weights.*, class_weighting,
distress_pos_weight, grl_schedule.*, contrastive.*, epoch.* (state / no-state batches per epoch, see
pipeline.py), ablation.*, tiny.*, checkpoint.*, logging.metrics_json, and ``deterministic`` if present.

Logging: a progress line every PROGRESS_EVERY_STEPS optimizer steps lists EVERY loss term that is
ON (n/a when undefined in that batch), the batch's state-labelled windows / usable windows, and per
term the steps so far this epoch where it was defined. The epoch record keeps ``losses`` (per term:
mean over the steps where it was defined; ``total``: mean over all steps) and adds ``terms`` (per
ON term: ``mean`` and ``steps_defined``), ``state_windows`` / ``no_state_windows`` (usable windows
with / without a 7-state label) and the epoch's state / no-state batch counts. model.yaml: wavlm.*, fusion.*, heads.*,
adversaries.*, baselining.*. safety.yaml (read only): operating_point.target_false_alarm_rate.

Decisions made here (logged in docs/ASSUMPTIONS.md A18; open to review):
- Class weights: ``pipeline.class_weights`` on the TRAIN clips in use (never val/test);
  ``MultiTaskLoss`` is built from them and train.yaml distress_pos_weight / loss_weights.
- Windows: a window with voiced = 0 is excluded from the loss and the metrics (inference never
  scores one); a voiced window with fewer real samples than WavLM's minimum input is excluded too
  (counted separately). Both counts are logged per epoch. A batch with no usable window makes no
  optimizer step and is counted and printed.
- Metrics are over validation WINDOWS. UAR is over the states present in the TRAIN clips in use;
  the selection score ``val_selection_score`` = mean(val CCC arousal, val CCC valence, val UAR);
  an undefined (NaN) score never counts as an improvement.
- Scheduler: torch CosineAnnealingLR stepped once per epoch, T_max = the number of epochs of the
  run, eta_min = torch default (0).
- Seeding: Python, NumPy and torch are seeded from (seed, epoch) at the start of every epoch, so
  a resumed run repeats the uninterrupted one exactly on CPU. Model init uses model.yaml ``seed``.
- Mixed precision (CUDA only): the WavLM forward runs under fp16 autocast; fusion, heads and
  losses stay float32. A gradient-scaler overflow skips that optimizer step (normal fp16
  behaviour); every such skip is counted, printed and logged. Without mixed precision a non-finite
  gradient stops the run.
- Ablations: --no-adversaries / --no-contrastive drop the term (no renormalisation of the other
  weights; no config key asks for it). --branch a feeds Branch B as all-missing (z = 0, missing = 1),
  --branch b feeds Branch A as zeros and never loads WavLM; the model shape is unchanged.
  --no-baselining is RECORDED ONLY: every training window already uses the population fallback
  (A17), so training inputs are identical; the flag tells evaluation to use population statistics.

Outputs (a run named NAME; folders from train.yaml, relative to the repo root):
    checkpoint.dir/NAME/seed_<S>/epoch_<EEE>.pt   every checkpoint.every_n_epochs (and the best, and
                                                  the last epoch), written atomically
    checkpoint.dir/NAME/seed_<S>/best.pt          the restored best model; marks the seed finished
    checkpoint.dir/NAME/seed_<S>/predictions_val.csv   VALIDATION predictions of the best model
    <folder of logging.metrics_json>/NAME.json    metrics log, rewritten after every epoch
No test metric is ever computed or written.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import signal
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any, Callable, Iterator, Mapping, Sequence

import numpy as np
import pandas as pd
import torch
import yaml
from torch import nn

from vaani.audio.telephony import TelephonyError
from vaani.eval.metrics import ccc, threshold_at_far, uar
from vaani.features.egemaps import opensmile_backend
from vaani.models.adversaries import (
    ADV_HEADS,
    AdversaryConfigError,
    AdversaryLabels,
    AdversaryLoss,
    Adversaries,
    GRLSchedule,
    HeadSpec,
    adversary_specs,
    adversary_weights,
)
from vaani.models.fusion import FusionConfig, FusionConfigError, FusionModel
from vaani.models.losses import TARGETS, TERM_NAMES, ContrastiveLoss, Labels, LossConfigError, MultiTaskLoss
from vaani.models.wavlm_branch import WavLMBranch, WavLMBranchConfig, WavLMBranchConfigError
from vaani.training.datasets import SamplerConfigError
from vaani.training.feature_provider import (
    POPULATION_SCRIPT,
    STATS_PATH_KEY,
    BranchBProvider,
    FeatureConfigError,
    FeatureProviderError,
    PopulationStatsMissingError,
    resolve_stats_path,
)
from vaani.training.objective import contrastive_weight_from_train_yaml, training_objective
from vaani.training.pipeline import (
    TRAIN,
    BatchPlan,
    EpochCompositionError,
    PipelineConfigError,
    PipelineError,
    TrainingBatch,
    TrainingPipeline,
    class_weights,
)

VAL = "val"
USED_PARTITIONS: tuple[str, ...] = (TRAIN, VAL)  # the ONLY split files training opens
PROGRESS_EVERY_STEPS = 25  # optimizer steps between progress lines (task requirement)
OPTIMIZERS = ("adamw",)
SCHEDULERS = ("cosine",)
MONITOR = "val_selection_score"
DEVICES = ("cpu", "cuda")
BRANCHES = ("both", "a_only", "b_only")
BRANCH_FLAGS = {"both": "both", "a": "a_only", "b": "b_only"}
TINY_RUN = "tiny"
LOG_FORMAT = "vaani-train-metrics-v1"
CKPT_FORMAT = "vaani-train-checkpoint-v1"
PREDICTIONS_NAME = "predictions_val.csv"  # .gitignore ignores predictions_*.csv
INTERRUPTED = 130
CONFIG_FILES = ("train", "model", "data", "streaming", "states_mapping", "telephony", "safety")
_RUN_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
_EPOCH_FILE = re.compile(r"^epoch_(\d{3,})\.pt$")


class Refused(Exception):
    """Stop before or during set-up: a setting is null/invalid or an input is missing (exit code)."""

    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code = code


class TrainFailed(RuntimeError):
    """The run stopped (non-finite loss/gradient, inconsistent data). The last good checkpoint is kept."""


# ============================================================================ configs
def read_configs(configs_dir: Path) -> dict[str, dict[str, Any]]:
    """Every YAML file training reads (safety.yaml only for operating_point)."""
    out: dict[str, dict[str, Any]] = {}
    for name in CONFIG_FILES:
        path = Path(configs_dir) / f"{name}.yaml"
        if not path.is_file():
            raise Refused(2, f"configs/{name}.yaml not found")
        out[name] = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return out


def _get(cfg: Mapping[str, Any], path: Sequence[str]) -> Any:
    node: Any = cfg
    for k in path:
        node = node.get(k) if isinstance(node, Mapping) else None
    return node


TRAIN_KEYS: tuple[tuple[str, ...], ...] = (
    ("seeds",), ("device",), ("num_workers",),
    ("optim", "optimizer"), ("optim", "lr"), ("optim", "weight_decay"), ("optim", "scheduler"),
    ("optim", "grad_clip_norm"), ("optim", "mixed_precision"),
    ("batch_size",), ("max_epochs",),
    ("early_stopping", "monitor"), ("early_stopping", "patience"), ("early_stopping", "min_delta"),
    *(("loss_weights", t) for t in TERM_NAMES),
    ("class_weighting",), ("distress_pos_weight",),
    ("contrastive", "sentences_per_batch"), ("contrastive", "affects_per_sentence"), ("contrastive", "clips_per_affect"),
    ("ablation", "disable_adversaries"), ("ablation", "disable_contrastive"), ("ablation", "disable_baselining"),
    ("ablation", "branches"),
    ("checkpoint", "dir"), ("checkpoint", "every_n_epochs"), ("logging", "metrics_json"),
    ("epoch", "state_batches_per_epoch"), ("epoch", "no_state_batches_per_epoch"),
)
TINY_KEYS: tuple[tuple[str, ...], ...] = (("tiny", "num_clips"), ("tiny", "epochs"))
CONTRASTIVE_KEYS: tuple[tuple[str, ...], ...] = (
    ("contrastive", "temperature"), ("contrastive", "hard_negative_weight"), ("loss_weights", "contrastive"))
SAFETY_FAR_KEY = ("operating_point", "target_false_alarm_rate")


def _null(cfg: Mapping[str, Any], file: str, keys: Sequence[Sequence[str]]) -> list[str]:
    return [f"{file}.yaml {'.'.join(k)}" for k in keys if _get(cfg, k) is None]


def _need(ok: bool, message: str) -> None:
    if not ok:
        raise Refused(2, message)


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


@dataclass(frozen=True)
class Ablation:
    """Which parts are OFF. Flags only turn things off; recorded in the log and every checkpoint."""

    disable_adversaries: bool
    disable_contrastive: bool
    disable_baselining: bool
    branches: str

    def as_dict(self) -> dict[str, Any]:
        return {"disable_adversaries": self.disable_adversaries, "disable_contrastive": self.disable_contrastive,
                "disable_baselining": self.disable_baselining, "branches": self.branches,
                "weights_renormalised": False}

    @classmethod
    def from_config_and_flags(cls, train: Mapping[str, Any], args: argparse.Namespace) -> Ablation:
        a = train.get("ablation") or {}
        for k in ("disable_adversaries", "disable_contrastive", "disable_baselining"):
            _need(isinstance(a.get(k), bool), f"train.yaml ablation.{k} must be true or false")
        _need(a.get("branches") in BRANCHES, f"train.yaml ablation.branches must be one of {list(BRANCHES)}")
        branches = a["branches"]
        if args.branch is not None:
            wanted = BRANCH_FLAGS[args.branch]
            if branches != "both" and wanted != branches:
                raise Refused(2, f"--branch {args.branch} would turn a branch back on or off both: train.yaml "
                                 f"ablation.branches is {branches} (a flag only turns things OFF)")
            branches = wanted
        return cls(a["disable_adversaries"] or args.no_adversaries, a["disable_contrastive"] or args.no_contrastive,
                   a["disable_baselining"] or args.no_baselining, branches)


@dataclass(frozen=True)
class TrainSettings:
    """Validated train.yaml (+ safety.yaml operating point) values used by the loop."""

    seeds: tuple[int, ...]
    device: str
    num_workers: int
    lr: float
    weight_decay: float
    grad_clip_norm: float
    mixed_precision: bool
    max_epochs: int
    patience: int
    min_delta: float
    term_weights: Mapping[str, float]
    distress_pos_weight: float
    checkpoint_dir: str
    every_n_epochs: int
    metrics_json: str
    target_far: float
    deterministic: bool | None
    tiny_num_clips: int | None
    tiny_epochs: int | None
    state_batches_per_epoch: int
    no_state_batches_per_epoch: int

    @classmethod
    def from_configs(cls, cfgs: Mapping[str, Mapping[str, Any]], *, tiny: bool) -> TrainSettings:
        train, safety = cfgs["train"], cfgs["safety"]
        nulls = _null(train, "train", TRAIN_KEYS + (TINY_KEYS if tiny else ()))
        nulls += _null(safety, "safety", [SAFETY_FAR_KEY])
        if nulls:
            raise Refused(2, f"{', '.join(nulls)} must be set (currently null or missing)")
        seeds = train["seeds"]
        _need(isinstance(seeds, list) and bool(seeds) and all(_is_int(s) for s in seeds)
              and len(set(seeds)) == len(seeds), "train.yaml seeds must be a list of distinct integers")
        _need(train["device"] in DEVICES, f"train.yaml device must be one of {list(DEVICES)}")
        _need(_is_int(train["num_workers"]) and train["num_workers"] >= 0, "train.yaml num_workers must be an integer >= 0")
        o = train["optim"]
        _need(o["optimizer"] in OPTIMIZERS, f"train.yaml optim.optimizer must be one of {list(OPTIMIZERS)} "
                                            f"(got {o['optimizer']!r})")
        _need(o["scheduler"] in SCHEDULERS, f"train.yaml optim.scheduler must be one of {list(SCHEDULERS)} "
                                            f"(got {o['scheduler']!r})")
        _need(_is_num(o["lr"]) and o["lr"] > 0, "train.yaml optim.lr must be a finite number > 0")
        _need(_is_num(o["weight_decay"]) and o["weight_decay"] >= 0, "train.yaml optim.weight_decay must be >= 0")
        _need(_is_num(o["grad_clip_norm"]) and o["grad_clip_norm"] > 0, "train.yaml optim.grad_clip_norm must be > 0")
        _need(isinstance(o["mixed_precision"], bool), "train.yaml optim.mixed_precision must be true or false")
        _need(_is_int(train["max_epochs"]) and train["max_epochs"] >= 1, "train.yaml max_epochs must be an integer >= 1")
        es = train["early_stopping"]
        _need(es["monitor"] == MONITOR, f"train.yaml early_stopping.monitor must be {MONITOR} (got {es['monitor']!r})")
        _need(_is_int(es["patience"]) and es["patience"] >= 1, "train.yaml early_stopping.patience must be an integer >= 1")
        _need(_is_num(es["min_delta"]) and es["min_delta"] >= 0, "train.yaml early_stopping.min_delta must be >= 0")
        ck = train["checkpoint"]
        _need(isinstance(ck["dir"], str) and bool(ck["dir"].strip()), "train.yaml checkpoint.dir must be a folder name")
        _need(_is_int(ck["every_n_epochs"]) and ck["every_n_epochs"] >= 1,
              "train.yaml checkpoint.every_n_epochs must be an integer >= 1")
        mj = train["logging"]["metrics_json"]
        _need(isinstance(mj, str) and mj.endswith(".json"), "train.yaml logging.metrics_json must be a .json path")
        far = _get(safety, SAFETY_FAR_KEY)
        _need(_is_num(far) and 0 <= far < 1, "safety.yaml operating_point.target_false_alarm_rate must be in [0, 1)")
        ep = train["epoch"]
        _need(_is_int(ep["state_batches_per_epoch"]) and ep["state_batches_per_epoch"] >= 1,
              "train.yaml epoch.state_batches_per_epoch must be an integer >= 1")
        _need(_is_int(ep["no_state_batches_per_epoch"]) and ep["no_state_batches_per_epoch"] >= 0,
              "train.yaml epoch.no_state_batches_per_epoch must be an integer >= 0")
        det = train.get("deterministic")
        _need(det is None or isinstance(det, bool), "train.yaml deterministic must be true or false if present")
        tiny_n = tiny_e = None
        if tiny:
            tiny_n, tiny_e = train["tiny"]["num_clips"], train["tiny"]["epochs"]
            _need(_is_int(tiny_n) and tiny_n >= 1, "train.yaml tiny.num_clips must be an integer >= 1")
            _need(_is_int(tiny_e) and tiny_e >= 1, "train.yaml tiny.epochs must be an integer >= 1")
        lw = train["loss_weights"]
        return cls(tuple(seeds), train["device"], train["num_workers"], float(o["lr"]), float(o["weight_decay"]),
                   float(o["grad_clip_norm"]), o["mixed_precision"], train["max_epochs"], es["patience"],
                   float(es["min_delta"]), {k: lw[k] for k in TERM_NAMES}, train["distress_pos_weight"],
                   ck["dir"], ck["every_n_epochs"], mj, float(far), det, tiny_n, tiny_e,
                   ep["state_batches_per_epoch"], ep["no_state_batches_per_epoch"])


def config_hash(cfgs: Mapping[str, Mapping[str, Any]]) -> str:
    """SHA-256 of every config that shapes the result (safety.yaml: the operating point only)."""
    used = {k: v for k, v in cfgs.items() if k != "safety"}
    used["safety.operating_point"] = (cfgs.get("safety") or {}).get("operating_point")
    return hashlib.sha256(json.dumps(used, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def _inside(p: Path, folder: Path) -> bool:
    p, folder = p.resolve(), folder.resolve()
    return p == folder or folder in p.parents


def output_locations(root: Path, s: TrainSettings, run_name: str) -> tuple[Path, Path]:
    """(run folder, metrics JSON). Inside the repo only under git-ignored folders."""
    ck = Path(s.checkpoint_dir)
    ck = ck if ck.is_absolute() else root / ck
    lj = Path(s.metrics_json)
    log_dir = (lj if lj.is_absolute() else root / lj).parent
    if _inside(ck, root) and not _inside(ck, root / "models"):
        raise Refused(2, "train.yaml checkpoint.dir must be under models/ (git-ignored) or outside the repository")
    if _inside(log_dir, root) and not (_inside(log_dir, root / "logs") or _inside(log_dir, root / "results" / "raw")):
        raise Refused(2, "train.yaml logging.metrics_json must be under logs/ or results/raw/ (git-ignored) "
                         "or outside the repository")
    return ck / run_name, log_dir / f"{run_name}.json"


# ============================================================================ command line
def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="VAANI-Safe training loop (TRAINING ONLY; see the module docstring)")
    ap.add_argument("--run-name", default=None, help="name of a NEW run (required unless --tiny or --resume)")
    ap.add_argument("--resume", default=None, metavar="NAME", help="continue the run NAME from its last checkpoint")
    ap.add_argument("--amp", action="store_true", help="mixed precision (only with CUDA; never on CPU)")
    ap.add_argument("--tiny", action="store_true", help="smoke test on CPU: tiny.num_clips clips, tiny.epochs epochs")
    ap.add_argument("--config-dir", type=Path, default=None, help="configs folder (default: <repo>/configs)")
    ap.add_argument("--no-adversaries", action="store_true", help="ablation: no adversary terms")
    ap.add_argument("--no-contrastive", action="store_true", help="ablation: no contrastive term")
    ap.add_argument("--no-baselining", action="store_true", help="ablation: no within-call baselining (recorded)")
    ap.add_argument("--branch", choices=sorted(BRANCH_FLAGS), default=None,
                    help="ablation: both | a (WavLM branch only) | b (eGeMAPS branch only)")
    return ap.parse_args(argv)


def run_name_from_args(args: argparse.Namespace) -> tuple[str, bool]:
    """(run name, resuming)."""
    if args.run_name is not None and args.resume is not None:
        raise Refused(2, "use --run-name for a new run or --resume NAME to continue one, not both")
    if args.tiny:
        name = args.resume if args.resume is not None else args.run_name
        if name not in (None, TINY_RUN):
            raise Refused(2, f"--tiny always uses the run name '{TINY_RUN}'")
        return TINY_RUN, args.resume is not None
    name = args.resume if args.resume is not None else args.run_name
    if name is None:
        raise Refused(2, "--run-name NAME is required (or --resume NAME, or --tiny)")
    if not _RUN_NAME.match(name):
        raise Refused(2, "run names use letters, digits, '_', '.', '-' (no paths), up to 64 characters")
    if name == TINY_RUN:
        raise Refused(2, f"the run name '{TINY_RUN}' is reserved for --tiny")
    return name, args.resume is not None


# ============================================================================ model
class TrainModel(nn.Module):
    """Branch A (WavLM, may be None for --branch b) + FusionModel (+ training-only adversaries)."""

    def __init__(self, wavlm: WavLMBranch | None, fusion: FusionModel, adversaries: Adversaries | None,
                 branches: str) -> None:
        super().__init__()
        self.wavlm = wavlm
        self.fusion = fusion
        self.adversaries = adversaries
        self.branches = branches

    @property
    def min_samples(self) -> int:
        """Real samples a window needs for Branch A (1 when WavLM is not used)."""
        return self.wavlm.min_samples() if self.wavlm is not None else 1

    def embed(self, waveform: torch.Tensor, mask: torch.Tensor, amp: bool) -> torch.Tensor:
        """(B, D_a) float32 Branch A embedding; zeros for --branch b."""
        if self.wavlm is None or self.branches == "b_only":
            return torch.zeros(waveform.shape[0], self.fusion.config.input_dim_a, device=waveform.device)
        with torch.autocast(device_type=waveform.device.type, dtype=torch.float16, enabled=amp):
            emb = self.wavlm(waveform, mask)
        return emb.float()

    def branch_b(self, z: torch.Tensor, missing: torch.Tensor, voiced: torch.Tensor
                 ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Branch B inputs; --branch a gives all-missing (no information) inputs."""
        if self.branches == "a_only":
            return torch.zeros_like(z), torch.ones_like(missing), voiced
        return z, missing, voiced

    def trainable_state(self) -> dict[str, Any]:
        """What a checkpoint stores: fusion, adversaries, and the trainable part of WavLM."""
        wav = None
        if self.wavlm is not None:
            frozen = self.wavlm.config.freeze_encoder
            wav = {k: v for k, v in self.wavlm.state_dict().items() if not frozen or k == "layer_logits"}
        return {"fusion": self.fusion.state_dict(), "wavlm": wav,
                "adversaries": None if self.adversaries is None else self.adversaries.state_dict()}

    def load_trainable_state(self, state: Mapping[str, Any]) -> None:
        self.fusion.load_state_dict(state["fusion"])
        if self.wavlm is not None:
            missing, unexpected = self.wavlm.load_state_dict(state["wavlm"], strict=False)
            frozen = self.wavlm.config.freeze_encoder
            if unexpected or (not frozen and missing) or "layer_logits" in missing:
                raise TrainFailed("checkpoint does not match the WavLM branch")
        if self.adversaries is not None:
            self.adversaries.load_state_dict(state["adversaries"])


def parameter_counts(model: nn.Module) -> tuple[int, int]:
    """(trainable, frozen) parameter counts."""
    tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return tr, sum(p.numel() for p in model.parameters()) - tr


# ============================================================================ dependencies
def load_wavlm(config: WavLMBranchConfig) -> WavLMBranch:
    """Default Branch A loader: models/wavlm_branch.py unchanged (Hugging Face cache / download)."""
    return WavLMBranch.from_pretrained(config)


@dataclass
class Deps:
    """Replaceable parts (tests pass fakes; the defaults are the real ones)."""

    waveforms: Callable[[dict[str, Any]], np.ndarray] | None = None  # None: pipeline RawAudioProvider
    backend_factory: Callable[[], Any] = opensmile_backend
    augmenter: Callable[[np.ndarray, int, str], tuple[np.ndarray, str]] | None = None  # None: telephony.yaml chain
    codec_classes: Sequence[str] | None = None
    wavlm_factory: Callable[[WavLMBranchConfig], WavLMBranch] = load_wavlm
    cuda_available: Callable[[], bool] = torch.cuda.is_available


# ============================================================================ set-up
@dataclass
class Setup:
    """Everything that does not depend on the seed."""

    root: Path
    configs_dir: Path
    cfgs: dict[str, dict[str, Any]]
    settings: TrainSettings
    ablation: Ablation
    run_name: str
    resume: bool
    tiny: bool
    run_dir: Path
    log_path: Path
    device: torch.device
    amp: bool
    precision: str
    num_workers: int
    epochs: int
    config_hash: str
    provider: BranchBProvider
    states: tuple[str, ...]


def setup(args: argparse.Namespace, root: Path, deps: Deps) -> Setup:
    """Validate configs, flags and inputs; nothing is trained or written."""
    root = Path(root)
    run_name, resume = run_name_from_args(args)
    configs_dir = Path(args.config_dir) if args.config_dir is not None else root / "configs"
    cfgs = read_configs(configs_dir)
    s = TrainSettings.from_configs(cfgs, tiny=args.tiny)
    ablation = Ablation.from_config_and_flags(cfgs["train"], args)
    if not ablation.disable_contrastive:
        nulls = _null(cfgs["train"], "train", CONTRASTIVE_KEYS)
        if nulls:
            raise Refused(2, f"{', '.join(nulls)} must be set (currently null)")
    states = tuple(cfgs["states_mapping"].get("target_states") or ())
    n_states = _get(cfgs["model"], ("heads", "num_states"))
    _need(n_states is not None, "model.yaml heads.num_states must be set (currently null)")
    _need(bool(states), "states_mapping.yaml target_states must be set (currently null)")
    _need(n_states == len(states), f"model.yaml heads.num_states ({n_states}) must equal the number of "
                                   f"states_mapping.yaml target_states ({len(states)})")
    if args.tiny:
        device, num_workers, epochs = torch.device("cpu"), 0, int(s.tiny_epochs)  # type: ignore[arg-type]
    else:
        if s.device == "cuda" and not deps.cuda_available():
            raise Refused(2, "train.yaml device is cuda but CUDA is not available (use --tiny on CPU first)")
        device, num_workers, epochs = torch.device(s.device), s.num_workers, s.max_epochs
    amp = (s.mixed_precision or args.amp) and device.type == "cuda"
    if amp:
        precision = "mixed (fp16 autocast for WavLM, float32 fusion and losses)"
    elif s.mixed_precision or args.amp:
        precision = "float32 (mixed precision needs CUDA; not used on CPU)"
    else:
        precision = "float32"
    run_dir, log_path = output_locations(root, s, run_name)
    if not resume and (run_dir.exists() or log_path.exists()):
        what = "the tiny run folder" if args.tiny else f"run '{run_name}'"
        raise Refused(2, f"{what} already exists; pass --resume {run_name} to continue it, or delete it "
                         "(checkpoint.dir and the metrics log folder) to start again")
    if resume and not run_dir.is_dir():
        raise Refused(2, f"nothing to resume: run '{run_name}' has no run folder")
    stats_value = _get(cfgs["model"], ("baselining", "population_stats_path"))
    if stats_value is None:
        raise Refused(2, f"{STATS_PATH_KEY} must be set (currently null)")
    if not resolve_stats_path(str(stats_value), root).is_file():
        raise Refused(2, f"population statistics not found ({STATS_PATH_KEY}): run {POPULATION_SCRIPT} first")
    try:
        provider = BranchBProvider.from_configs(model=cfgs["model"], data=cfgs["data"], streaming=cfgs["streaming"],
                                                root=root, backend_factory=deps.backend_factory)
    except PopulationStatsMissingError as exc:
        raise Refused(2, str(exc)) from exc
    return Setup(root, configs_dir, cfgs, s, ablation, run_name, resume, args.tiny, run_dir, log_path, device, amp,
                 precision, num_workers, epochs, config_hash(cfgs), provider, states)


@dataclass
class SeedRun:
    """One seed: data, model, objective parts, optimiser."""

    seed: int
    pipe: TrainingPipeline
    model: TrainModel
    main_loss: MultiTaskLoss
    contrastive: ContrastiveLoss | None
    contrastive_weight: float
    adversary_loss: AdversaryLoss | None
    grl: GRLSchedule | None
    optimizer: torch.optim.Optimizer
    scheduler: Any
    scaler: Any
    device: torch.device
    amp: bool
    grad_clip_norm: float
    states: tuple[str, ...]
    covered: tuple[int, ...]  # state indices present in the TRAIN clips in use
    class_weights: tuple[float, ...]
    uncovered: tuple[str, ...]
    terms: dict[str, str]  # term -> "ON" / "OFF (reason)"
    target_far: float
    num_workers: int
    speakers: Mapping[str, str]  # clip_id -> speaker_id (for the predictions file)


def tiny_selection(clips: pd.DataFrame, n: int, states: Sequence[str]) -> list[str]:
    """First n TRAIN clips by clip_id, taken round-robin over states (target_states order, then
    no state), so more than one state appears."""
    train = clips[clips["split"] == TRAIN].sort_values("clip_id", kind="mergesort")
    groups = [list(train.loc[train["state"] == s, "clip_id"]) for s in states]
    groups.append(list(train.loc[train["state"].isna(), "clip_id"]))
    picked: list[str] = []
    while len(picked) < n and any(groups):
        for g in groups:
            if g and len(picked) < n:
                picked.append(g.pop(0))
    return sorted(picked)


def _restrict(pipe: TrainingPipeline, keep: set[str]) -> None:
    """Keep only these clips in the pipeline (positions are re-numbered; label space unchanged)."""
    pipe.clips = pipe.clips[pipe.clips["clip_id"].isin(keep)].reset_index(drop=True)


def build_seed(st: Setup, seed: int, deps: Deps, out: Callable[[str], None]) -> SeedRun:
    """Pipeline, model and objective for one seed; prints the start-of-run summary (no paths)."""
    cfgs, s, ab = st.cfgs, st.settings, st.ablation
    pipe = TrainingPipeline.from_root(st.root, seed, features=st.provider, waveforms=deps.waveforms,
                                      augmenter=deps.augmenter, codec_classes=deps.codec_classes,
                                      configs_dir=st.configs_dir, partitions=USED_PARTITIONS)
    if st.tiny:
        n = int(s.tiny_num_clips)  # type: ignore[arg-type]
        val = sorted(pipe.clips.loc[pipe.clips["split"] == VAL, "clip_id"])[:n]
        _restrict(pipe, set(tiny_selection(pipe.clips, n, st.states)) | set(val))
    n_train, n_val = len(pipe.positions(TRAIN)), len(pipe.positions(VAL))
    if n_train == 0 or n_val == 0:
        raise TrainFailed(f"need train and val clips (train {n_train}, val {n_val})")
    cw = class_weights(pipe.clips, pipe.settings)  # TRAIN clips in use only
    covered = tuple(i for i, name in enumerate(st.states) if cw.train_counts[name] > 0)

    # ---- terms and adversaries
    model_cfg = cfgs["model"]
    adv_cfg = model_cfg.get("adversaries") or {}
    terms: dict[str, str] = {k: f"ON (weight {s.term_weights[k]:g})" for k in TERM_NAMES}
    notes: list[str] = []
    if ab.disable_contrastive:
        terms["contrastive"] = "OFF (ablation)"
    else:
        terms["contrastive"] = f"ON (weight {contrastive_weight_from_train_yaml(cfgs['train']):g})"
    lexical_enabled = (adv_cfg.get("lexical") or {}).get("enabled")
    specs: dict[str, HeadSpec] = {}
    if lexical_enabled is True and not ab.disable_adversaries:
        raise Refused(2, "model.yaml adversaries.lexical.enabled is true but no lexical targets exist yet "
                         "(Whisper pseudo-labels, P4.0); set it to false")
    if not ab.disable_adversaries:
        specs = adversary_specs(model_cfg)
    derived = {h: len(pipe.label_space.classes[h]) for h in ("speaker", "gender", "age", "codec")
               if h in pipe.label_space.classes}
    for head in ADV_HEADS:
        key = f"adv_{head}"
        if head == "lexical":
            terms[key] = "OFF (no targets)"
            notes.append("lexical adversary: OFF (no targets)")
        elif ab.disable_adversaries:
            terms[key] = "OFF (ablation)"
        elif head not in specs:
            terms[key] = "OFF (adversaries." + head + ".enabled is false)"
        elif head not in derived:
            terms[key] = "OFF (no targets)"
            notes.append(f"{head} adversary: OFF (no targets)")
            specs.pop(head)
        else:
            terms[key] = "ON"
    terms["baselining"] = ("OFF (recorded for evaluation; training Branch B is unchanged: every training window "
                           "already uses the population fallback, A17)") if ab.disable_baselining else "ON"
    terms["branches"] = ab.branches
    yaml_sizes = {h: (adv_cfg.get(h) or {}).get("num_classes") for h in ("speaker", "gender", "age", "codec")}
    counts = ", ".join(f"{h} {derived.get(h, 'none')}/{yaml_sizes[h]}" for h in yaml_sizes)
    on_heads = [h for h in specs if h != "lexical"]
    differ = [h for h in on_heads if derived[h] != specs[h].num_outputs]

    # ---- start-of-run summary (no paths, no ids); class counts are checked before any model is loaded
    out(f"run {st.run_name}{' (tiny)' if st.tiny else ''} | seed {seed} | config {st.config_hash[:12]}")
    out(f"device {st.device.type} | precision {st.precision} | data workers {st.num_workers}")
    det = st.settings.deterministic
    out("deterministic: " + ("not set in train.yaml (CPU runs repeat exactly; CUDA may not be bit-exact)"
                             if det is None else str(det).lower()))
    out("loss terms: " + "; ".join(f"{k} {v}" for k, v in terms.items() if k not in ("baselining", "branches")))
    for line in notes:
        out(line)
    out(f"baselining: {terms['baselining']} | branches: {ab.branches}")
    out(f"clips used: train {n_train}, val {n_val} (the test split is not loaded)")
    out(f"adversary classes (train split / model.yaml num_classes): {counts}")
    if differ:
        raise Refused(2, "adversary class counts differ from model.yaml: " + ", ".join(
            f"{h} {derived[h]} (train split) vs {specs[h].num_outputs} (model.yaml adversaries.{h}.num_classes)"
            for h in differ))
    plans0 = train_plans(pipe, 0, st.tiny, out)  # epoch composition is checked before any model is loaded

    # ---- model
    fusion = FusionModel(FusionConfig.from_model_yaml(model_cfg))
    wavlm = None
    if ab.branches != "b_only":
        wavlm = st_wavlm(model_cfg, deps)
        if wavlm.embedding_dim != fusion.config.input_dim_a:
            raise Refused(2, f"model.yaml wavlm.embedding_dim ({fusion.config.input_dim_a}) does not match the "
                             f"loaded encoder ({wavlm.embedding_dim})")
    adversaries = None
    if specs:
        adversaries = Adversaries(fusion.config.hidden_dim, specs, seed=model_cfg.get("seed"))
    model = TrainModel(wavlm, fusion, adversaries, ab.branches).to(st.device)
    main_loss = MultiTaskLoss(dict(s.term_weights), cw.weights, s.distress_pos_weight).to(st.device)
    contrastive, cweight = None, 0.0
    if not ab.disable_contrastive:
        contrastive = ContrastiveLoss.from_train_yaml(cfgs["train"])
        cweight = contrastive_weight_from_train_yaml(cfgs["train"])
    adv_loss, grl = None, None
    if adversaries is not None:
        adv_loss = AdversaryLoss(adversary_weights(cfgs["train"], list(specs)))
        grl = GRLSchedule.from_train_yaml(cfgs["train"])
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=s.lr, weight_decay=s.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=st.epochs)
    scaler = torch.amp.GradScaler("cuda") if st.amp else None
    tr, fr = parameter_counts(model)
    out(f"parameters: trainable {tr:,}, frozen {fr:,}")
    comp = composition(plans0)
    planned = len(plans0) * st.epochs
    linear = grl is not None and grl.shape == "linear"
    out(f"epoch composition: {comp['state_batches']} state (matched-text) batches + {comp['no_state_batches']} "
        f"no-state batches = {len(plans0)} train batches per epoch | state clips per epoch {comp['state_clip_draws']} "
        f"({comp['distinct_state_clips']} distinct) | optimizer steps planned (at most): {planned} | GRL ramp_steps "
        f"{grl.ramp_steps if linear else 'n/a'}")  # type: ignore[union-attr]
    if linear and planned < int(grl.ramp_steps):  # type: ignore[union-attr, arg-type]
        out("note: the GRL lambda will not reach grl_schedule.lambda_end in this run (planned steps < ramp_steps)")
    elif linear:
        out("note: the GRL lambda reaches grl_schedule.lambda_end within the planned steps")
    out("progress lines: every ON loss term as value [steps where it was defined / steps so far this epoch]; "
        "n/a = undefined in that batch")
    out("class weights (train only): " + ", ".join(f"{n} {w:.4f}" for n, w in zip(st.states, cw.weights)))
    out("uncovered states (weight 1.0, not in UAR): " + (", ".join(cw.uncovered) or "none"))
    speakers = dict(zip(pipe.clips["clip_id"], pipe.clips["speaker_id"]))
    return SeedRun(seed, pipe, model, main_loss, contrastive, cweight, adv_loss, grl, optimizer, scheduler, scaler,
                   st.device, st.amp, s.grad_clip_norm, st.states, covered, cw.weights, cw.uncovered, terms,
                   s.target_far, st.num_workers, speakers)


def st_wavlm(model_cfg: Mapping[str, Any], deps: Deps) -> WavLMBranch:
    """Branch A from model.yaml (``freeze_encoder`` etc. applied by WavLMBranch itself)."""
    return deps.wavlm_factory(WavLMBranchConfig.from_model_yaml(model_cfg))


# ============================================================================ batches (in-process or spawn workers)
def to_payload(b: TrainingBatch) -> dict[str, Any]:
    """Plain-dict form of a batch (MappingProxyType does not pickle across worker processes)."""
    lab = b.labels
    return {
        "partition": b.partition, "inputs": dict(b.inputs),
        "labels": {"arousal": lab.arousal, "valence": lab.valence, "state": lab.state, "distress": lab.distress,
                   "available": dict(lab.available), "non_real": dict(lab.non_real)},
        "label_types": dict(b.label_types),
        "adversary": {"values": dict(b.adversary.values), "available": dict(b.adversary.available)},
        "sentence_id": b.sentence_id, "speaker_id": b.speaker_id, "clip_ids": b.clip_ids,
        "window_clip": b.window_clip, "clips": b.clips, "augmented": b.augmented, "matched_text": b.matched_text,
    }


def from_payload(p: Mapping[str, Any]) -> TrainingBatch:
    lab = p["labels"]
    return TrainingBatch(
        partition=p["partition"], inputs=MappingProxyType(dict(p["inputs"])),
        labels=Labels(arousal=lab["arousal"], valence=lab["valence"], state=lab["state"], distress=lab["distress"],
                      available=lab["available"], non_real=lab["non_real"]),
        label_types=MappingProxyType(dict(p["label_types"])),
        adversary=AdversaryLabels(values=p["adversary"]["values"], available=p["adversary"]["available"]),
        sentence_id=p["sentence_id"], speaker_id=p["speaker_id"], clip_ids=tuple(p["clip_ids"]),
        window_clip=p["window_clip"], clips=tuple(p["clips"]), augmented=tuple(p["augmented"]),
        matched_text=p["matched_text"],
    )


class PlanDataset(torch.utils.data.Dataset):
    """One item = one planned batch, loaded by the pipeline (in a worker process when num_workers > 0)."""

    def __init__(self, pipe: TrainingPipeline, plans: Sequence[BatchPlan], epoch: int) -> None:
        self.pipe, self.plans, self.epoch = pipe, list(plans), epoch

    def __getstate__(self) -> dict[str, Any]:
        # The pipeline's LabelSpace holds a MappingProxyType, which does not pickle: send plain data.
        state = dict(self.pipe.__dict__)
        space = state.pop("label_space")
        return {"pipe": state, "label_space": (dict(space.classes), space.split), "plans": self.plans,
                "epoch": self.epoch}

    def __setstate__(self, s: dict[str, Any]) -> None:
        from vaani.models.adversaries import LabelSpace

        pipe = TrainingPipeline.__new__(TrainingPipeline)
        pipe.__dict__.update(s["pipe"])
        classes, split = s["label_space"]
        pipe.label_space = LabelSpace(classes, split)
        self.pipe, self.plans, self.epoch = pipe, s["plans"], s["epoch"]

    def __len__(self) -> int:
        return len(self.plans)

    def __getitem__(self, i: int) -> dict[str, Any]:
        return to_payload(self.pipe.load(self.plans[i], self.epoch))


def _identity(x: Any) -> Any:
    return x


def _worker_init(_: int) -> None:
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # the main process handles Ctrl+C


def iterate(pipe: TrainingPipeline, plans: Sequence[BatchPlan], epoch: int, num_workers: int) -> Iterator[TrainingBatch]:
    """Batches in plan order. num_workers > 0: "spawn" DataLoader workers (Windows-safe)."""
    if num_workers == 0 or len(plans) <= 1:
        for plan in plans:
            yield pipe.load(plan, epoch)
        return
    loader = torch.utils.data.DataLoader(
        PlanDataset(pipe, plans, epoch), batch_size=None, shuffle=False, num_workers=min(num_workers, len(plans)),
        multiprocessing_context="spawn", worker_init_fn=_worker_init, collate_fn=_identity,
        generator=torch.Generator().manual_seed(0), persistent_workers=False)
    for payload in loader:
        yield from_payload(payload)


def train_plans(pipe: TrainingPipeline, epoch0: int, tiny: bool, out: Callable[[str], None]) -> list[BatchPlan]:
    """The pipeline's TRAIN plans (train.yaml ``epoch`` composition). A real run that cannot fill
    the configured epoch stops (exit 2). --tiny instead falls back to plain batches of its few
    clips (printed, never silent)."""
    try:
        return pipe.plans(TRAIN, epoch0)
    except EpochCompositionError as exc:
        if not tiny:
            raise
        reason = str(exc)
    pos = pipe.positions(TRAIN)
    size = pipe.settings.need_batch_size()
    out(f"tiny: the configured epoch cannot be filled from {len(pos)} clips ({reason}); using plain batches of "
        f"{size} clips in clip_id order")
    return [BatchPlan(TRAIN, tuple(pos[i:i + size]), False) for i in range(0, len(pos), size)]


def loss_terms_on(run: SeedRun) -> list[str]:
    """The loss terms that are ON in this run (progress lines and the log always list all of them)."""
    return [k for k, v in run.terms.items() if k not in ("baselining", "branches") and v.startswith("ON")]


def composition(plans: Sequence[BatchPlan]) -> dict[str, int]:
    """Counts of one epoch's TRAIN plans: matched-text (state) batches, no-state batches, clip draws."""
    state = [p for p in plans if p.matched_text]
    return {"state_batches": len(state), "no_state_batches": len(plans) - len(state),
            "state_clip_draws": sum(len(p.positions) for p in state),
            "distinct_state_clips": len({c for p in state for c in p.positions})}


def val_plans(pipe: TrainingPipeline) -> list[BatchPlan]:
    return pipe.plans(VAL)


# ============================================================================ one step
@dataclass
class Picked:
    """The usable windows of a batch, on the device."""

    waveform: torch.Tensor
    mask: torch.Tensor
    z: torch.Tensor
    missing: torch.Tensor
    voiced: torch.Tensor
    labels: Labels
    adversary: AdversaryLabels
    sentence_id: torch.Tensor
    speaker_id: torch.Tensor


def usable_windows(b: TrainingBatch, min_samples: int) -> tuple[torch.Tensor, int, int]:
    """(keep mask, unvoiced count, too-short count). voiced = 0 windows are never used."""
    voiced = b.inputs["voiced"].bool()
    real = b.inputs["waveform_mask"].sum(dim=1)
    short = voiced & (real < min_samples)
    return voiced & ~short, int((~voiced).sum()), int(short.sum())


def pick(b: TrainingBatch, keep: torch.Tensor, device: torch.device) -> Picked:
    lab = b.labels

    def k(t: torch.Tensor) -> torch.Tensor:
        return t[keep].to(device)

    labels = Labels(arousal=k(lab.arousal), valence=k(lab.valence), state=k(lab.state), distress=k(lab.distress),
                    available={t: k(lab.available[t]) for t in TARGETS},
                    non_real={t: k(lab.non_real[t]) for t in TARGETS})
    adv = AdversaryLabels(values={h: k(v) for h, v in b.adversary.values.items()},
                          available={h: k(v) for h, v in b.adversary.available.items()})
    i = b.inputs
    return Picked(k(i["waveform"]), k(i["waveform_mask"]), k(i["z"]), k(i["missing"]), k(i["voiced"]), labels, adv,
                  k(b.sentence_id), k(b.speaker_id))


@dataclass
class StepResult:
    total: float | None  # None: no usable window, no optimizer step
    terms: dict[str, float]
    used: int
    unvoiced: int
    short: int
    overflow: bool = False
    state_windows: int = 0  # usable windows with a 7-state label


def grad_norm(params: Sequence[torch.Tensor], max_norm: float) -> float:
    """Clip in place and return the total norm before clipping (inf/NaN if any gradient is non-finite)."""
    return float(torch.nn.utils.clip_grad_norm_(params, max_norm, error_if_nonfinite=False))


def objective(run: SeedRun, x: Picked, lam: float) -> Any:
    """The existing training objective on the usable windows."""
    m = run.model
    emb = m.embed(x.waveform, x.mask, run.amp)
    z, missing, voiced = m.branch_b(x.z, x.missing, x.voiced)
    return training_objective(
        m.fusion, run.main_loss, (emb, z, missing, voiced), x.labels,
        contrastive=run.contrastive, contrastive_weight=run.contrastive_weight,
        sentence_id=x.sentence_id, speaker_id=x.speaker_id,
        adversaries=m.adversaries, adversary_loss=run.adversary_loss,
        adversary_labels=x.adversary if m.adversaries is not None else None, lam=lam)


def train_step(run: SeedRun, b: TrainingBatch, lam: float) -> StepResult:
    """One optimizer step on the usable (voiced) windows of ``b``."""
    keep, unvoiced, short = usable_windows(b, run.model.min_samples)
    if not bool(keep.any()):
        return StepResult(None, {}, 0, unvoiced, short)
    x = pick(b, keep, run.device)
    run.optimizer.zero_grad(set_to_none=True)
    try:
        obj = objective(run, x, lam)
    except FloatingPointError as exc:
        raise TrainFailed(f"non-finite loss ({exc})") from exc
    params = [p for g in run.optimizer.param_groups for p in g["params"]]
    overflow = False
    if run.scaler is not None:
        run.scaler.scale(obj.total).backward()
        run.scaler.unscale_(run.optimizer)
        norm = grad_norm(params, run.grad_clip_norm)
        overflow = not math.isfinite(norm)  # the scaler skips this step and lowers its scale (counted)
        run.scaler.step(run.optimizer)
        run.scaler.update()
    else:
        obj.total.backward()
        norm = grad_norm(params, run.grad_clip_norm)
        if not math.isfinite(norm):
            raise TrainFailed("non-finite gradient")
        run.optimizer.step()
    terms = {k: float(t.loss.detach()) for k, t in obj.main.terms.items() if t.defined}
    if obj.contrastive is not None and obj.contrastive.defined:
        terms["contrastive"] = float(obj.contrastive.loss.detach())
    if obj.adversary is not None:
        terms.update({f"adv_{k}": float(t.loss.detach()) for k, t in obj.adversary.terms.items() if t.defined})
    return StepResult(float(obj.total.detach()), terms, int(keep.sum()), unvoiced, short, overflow,
                      int(x.labels.available["state"].sum()))


# ============================================================================ validation
@dataclass
class EvalResult:
    metrics: dict[str, Any]
    windows_used: int
    unvoiced: int
    short: int
    rows: list[dict[str, Any]] = field(default_factory=list)


def _nan_to_none(v: Any) -> Any:
    if isinstance(v, float) and not math.isfinite(v):
        return None
    return v


def selection_score(m: Mapping[str, Any]) -> float:
    """Mean of val CCC arousal, val CCC valence and val UAR; NaN if any is undefined."""
    vals = [m.get("ccc_arousal"), m.get("ccc_valence"), m.get("uar")]
    if any(v is None or not math.isfinite(v) for v in vals):
        return math.nan
    return float(np.mean(vals))


def window_index(window_clip: torch.Tensor) -> list[int]:
    """Index of each window within its clip (a clip's windows are contiguous and in order)."""
    seen: dict[int, int] = {}
    out = []
    for c in window_clip.tolist():
        out.append(seen.get(c, 0))
        seen[c] = seen.get(c, 0) + 1
    return out


@torch.no_grad()
def evaluate(run: SeedRun, plans: Sequence[BatchPlan], num_workers: int) -> EvalResult:
    """Validation metrics over the usable (voiced) windows of ``plans``; nothing is trained."""
    m = run.model
    was_training = m.training
    m.eval()
    cols: dict[str, list[Any]] = {k: [] for k in ("a", "v", "logits", "d", "ta", "tv", "ts", "td", "aa", "av",
                                                  "as", "ad")}
    rows: list[dict[str, Any]] = []
    used = unvoiced = short = 0
    try:
        for b in iterate(run.pipe, plans, 0, num_workers):
            keep, u, sh = usable_windows(b, m.min_samples)
            unvoiced += u
            short += sh
            if not bool(keep.any()):
                continue
            x = pick(b, keep, run.device)
            emb = m.embed(x.waveform, x.mask, run.amp)
            z, missing, voiced = m.branch_b(x.z, x.missing, x.voiced)
            out = m.fusion(emb, z, missing, voiced)
            n = int(keep.sum())
            used += n
            lab = x.labels
            a, v = out.arousal.float().cpu(), out.valence.float().cpu()
            logits, d = out.state_logits.float().cpu(), out.distress_logit.float().cpu()
            cols["a"].append(a), cols["v"].append(v), cols["logits"].append(logits), cols["d"].append(d)
            cols["ta"].append(lab.arousal.cpu()), cols["tv"].append(lab.valence.cpu())
            cols["ts"].append(lab.state.cpu()), cols["td"].append(lab.distress.cpu())
            for key, t in (("aa", "arousal"), ("av", "valence"), ("as", "state"), ("ad", "distress")):
                cols[key].append(lab.available[t].cpu())
            idx = [i for i, k in enumerate(keep.tolist()) if k]
            widx = window_index(b.window_clip)
            for r, i in enumerate(idx):
                clip = b.clip_ids[i]
                row = {"clip_id": clip, "speaker_id": run.speakers[clip], "window": widx[i]}
                row.update({f"logit_{s}": float(logits[r, j]) for j, s in enumerate(run.states)})
                row.update(arousal=float(a[r]), valence=float(v[r]), distress_logit=float(d[r]))
                avail = {t: bool(lab.available[t][r]) for t in TARGETS}
                st = int(lab.state[r])
                row.update(true_arousal=float(lab.arousal[r]) if avail["arousal"] else None,
                           arousal_available=avail["arousal"],
                           true_valence=float(lab.valence[r]) if avail["valence"] else None,
                           valence_available=avail["valence"],
                           true_state=run.states[st] if avail["state"] else None, state_available=avail["state"],
                           true_distress=float(lab.distress[r]) if avail["distress"] else None,
                           distress_available=avail["distress"])
                row.update({f"label_type_{t}": b.label_types[t][i] for t in TARGETS})
                rows.append(row)
    finally:
        m.train(was_training)
    return EvalResult(metrics_from(cols, run), used, unvoiced, short, rows)


def metrics_from(cols: Mapping[str, list[torch.Tensor]], run: SeedRun) -> dict[str, Any]:
    """CCC (arousal, valence), UAR over train-covered states, distress recall at the target FAR."""
    def cat(k: str) -> np.ndarray:
        return torch.cat(cols[k]).numpy() if cols[k] else np.zeros(0)

    out: dict[str, Any] = {}
    for name, p, t, a in (("ccc_arousal", "a", "ta", "aa"), ("ccc_valence", "v", "tv", "av")):
        mask = cat(a).astype(bool)
        out[name] = ccc(cat(t)[mask], cat(p)[mask]) if mask.sum() >= 2 else math.nan
    logits = torch.cat(cols["logits"]).numpy() if cols["logits"] else np.zeros((0, len(run.states)))
    ts, sa = cat("ts").astype(np.int64), cat("as").astype(bool)
    sel = sa & np.isin(ts, run.covered)
    present = sorted(set(ts[sel].tolist()))
    if present:
        out["uar"] = uar(ts[sel], logits[sel].argmax(axis=1), labels=present)
    else:
        out["uar"] = math.nan
    out["uar_states"] = [run.states[i] for i in present]
    dm = cat("ad").astype(bool)
    probs = 1.0 / (1.0 + np.exp(-cat("d").astype(np.float64)))
    y = cat("td")[dm].astype(np.int64)
    out["distress_target_far"] = run.target_far
    try:
        thr = threshold_at_far(probs[dm], y, run.target_far)
        out["distress_threshold"] = thr
        out["distress_recall_at_far"] = float(np.mean(probs[dm][y == 1] >= thr))
    except ValueError:  # validation needs both distress classes
        out["distress_threshold"] = math.nan
        out["distress_recall_at_far"] = math.nan
    out[MONITOR] = selection_score(out)
    return out


# ============================================================================ checkpoints and log
def _atomic_write_bytes(path: Path, data: bytes) -> None:
    tmp = path.with_name(path.name + ".partial")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def save_checkpoint(path: Path, blob: dict[str, Any]) -> None:
    """torch.save to a temporary file, then rename (never a half-written checkpoint)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".partial")
    torch.save(blob, tmp)
    os.replace(tmp, path)


def load_checkpoint(path: Path, device: torch.device) -> dict[str, Any]:
    return torch.load(path, map_location=device, weights_only=True)


def epoch_files(seed_dir: Path) -> dict[int, Path]:
    if not seed_dir.is_dir():
        return {}
    return {int(m.group(1)): p for p in seed_dir.iterdir() if (m := _EPOCH_FILE.match(p.name))}


def _json_ready(v: Any) -> Any:
    if isinstance(v, dict):
        return {str(k): _json_ready(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_json_ready(x) for x in v]
    if isinstance(v, float):
        return _nan_to_none(v)
    return v


def write_log(path: Path, log: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    _atomic_write_bytes(path, json.dumps(_json_ready(log), indent=1, allow_nan=False).encode("utf-8"))


def read_log(path: Path) -> dict[str, Any] | None:
    try:
        blob = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return blob if isinstance(blob, dict) and blob.get("format") == LOG_FORMAT else None


def label_types_in_use(pipe: TrainingPipeline) -> dict[str, list[str]]:
    return {t: sorted({str(v) for v in pipe.clips[f"label_type_{t}"] if str(v).strip()}) for t in TARGETS}


def write_predictions(path: Path, rows: Sequence[Mapping[str, Any]], states: Sequence[str]) -> None:
    """VALIDATION predictions (the file name starts with "predictions_", git-ignored)."""
    columns = (["clip_id", "speaker_id", "window", *(f"logit_{s}" for s in states), "arousal", "valence",
                "distress_logit", "true_arousal", "arousal_available", "true_valence", "valence_available",
                "true_state", "state_available", "true_distress", "distress_available",
                *(f"label_type_{t}" for t in TARGETS)])
    df = pd.DataFrame(list(rows), columns=columns)
    _atomic_write_bytes(path, df.to_csv(index=False).encode("utf-8"))


# ============================================================================ the loop
def _reseed(seed: int, epoch: int) -> None:
    """Python, NumPy and torch from (seed, epoch): an epoch repeats exactly after --resume."""
    s = int(np.random.SeedSequence([seed, epoch]).generate_state(1)[0])
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)


def _fmt(seconds: float) -> str:
    s = int(round(seconds))
    if s >= 3600:
        return f"{s // 3600}h{(s % 3600) // 60:02d}m"
    return f"{s // 60}m{s % 60:02d}s" if s >= 60 else f"{s}s"


def _f(v: Any) -> str:
    return "n/a" if v is None or (isinstance(v, float) and not math.isfinite(v)) else f"{v:.4f}"


@dataclass
class LoopState:
    epoch: int = 0  # completed epochs
    global_step: int = 0  # optimizer steps so far (GRL schedule)
    best_score: float | None = None
    best_epoch: int | None = None
    since_best: int = 0
    last_saved: int | None = None
    history: list[dict[str, Any]] = field(default_factory=list)


def _checkpoint_blob(st: Setup, run: SeedRun, state: LoopState) -> dict[str, Any]:
    return {
        "format": CKPT_FORMAT, "run_name": st.run_name, "tiny": st.tiny, "seed": run.seed,
        "config_hash": st.config_hash, "ablation": st.ablation.as_dict(),
        "epoch": state.epoch, "global_step": state.global_step,
        "best_score": state.best_score, "best_epoch": state.best_epoch, "epochs_without_improvement": state.since_best,
        "model": run.model.trainable_state(), "optimizer": run.optimizer.state_dict(),
        "scheduler": run.scheduler.state_dict(), "scaler": None if run.scaler is None else run.scaler.state_dict(),
        "history": state.history,
    }


def _check_blob(st: Setup, blob: Mapping[str, Any], seed: int) -> None:
    if blob.get("format") != CKPT_FORMAT:
        raise Refused(2, "not a training checkpoint of this format")
    if blob.get("tiny") != st.tiny:
        raise Refused(2, "a tiny run and a real run are never mixed: resume a tiny run with --tiny only")
    if blob.get("config_hash") != st.config_hash:
        raise Refused(2, "the configs changed since this run started; resume needs the same configs")
    if blob.get("ablation") != st.ablation.as_dict():
        raise Refused(2, f"ablation flags differ from the run's recorded flags {blob.get('ablation')}")
    if blob.get("seed") != seed:
        raise Refused(2, "checkpoint seed does not match its folder")


def run_seed(st: Setup, seed: int, deps: Deps, log: dict[str, Any], out: Callable[[str], None],
             err: Callable[[str], None]) -> None:
    """Train one seed (resuming if a checkpoint exists), then restore the best epoch and write
    validation predictions."""
    seed_dir = st.run_dir / f"seed_{seed}"
    key = str(seed)
    if (seed_dir / "best.pt").is_file():
        out(f"seed {seed}: already finished")
        return
    _reseed(seed, 0)
    run = build_seed(st, seed, deps, out)
    state = LoopState()
    files = epoch_files(seed_dir)
    if files:
        if not st.resume:
            raise Refused(2, "checkpoints exist for this run; pass --resume")
        blob = load_checkpoint(files[max(files)], st.device)
        _check_blob(st, blob, seed)
        run.model.load_trainable_state(blob["model"])
        run.optimizer.load_state_dict(blob["optimizer"])
        run.scheduler.load_state_dict(blob["scheduler"])
        if run.scaler is not None and blob.get("scaler") is not None:
            run.scaler.load_state_dict(blob["scaler"])
        state = LoopState(blob["epoch"], blob["global_step"], blob["best_score"], blob["best_epoch"],
                          blob["epochs_without_improvement"], blob["epoch"], list(blob["history"]))
        out(f"seed {seed}: resuming after epoch {state.epoch}")
    entry = log["seeds"].setdefault(key, {})
    entry.update(seed=seed, status="running", terms=run.terms, class_weights=dict(zip(run.states, run.class_weights)),
                 uncovered_states=list(run.uncovered), uar_states_from_train=[run.states[i] for i in run.covered],
                 label_types=label_types_in_use(run.pipe),
                 clips={"train": len(run.pipe.positions(TRAIN)), "val": len(run.pipe.positions(VAL))},
                 epochs=state.history, best_epoch=state.best_epoch, best_score=state.best_score)
    write_log(st.log_path, log)
    t_seed = time.perf_counter()
    steps_done_here = 0
    try:
        while state.epoch < st.epochs and state.since_best < st.settings.patience:
            epoch = state.epoch + 1
            _reseed(seed, epoch)
            plans = train_plans(run.pipe, epoch - 1, st.tiny, lambda _line: None)  # a fallback was printed at start
            record, steps = run_epoch(st, run, state, plans, epoch, t_seed, steps_done_here, err)
            steps_done_here += steps
            state.epoch = epoch
            state.history.append(record)
            improved = record["improved"]
            if improved or epoch % st.settings.every_n_epochs == 0 or epoch == st.epochs \
                    or state.since_best >= st.settings.patience:
                save_checkpoint(seed_dir / f"epoch_{epoch:03d}.pt", _checkpoint_blob(st, run, state))
                state.last_saved = epoch
            entry.update(epochs=state.history, best_epoch=state.best_epoch, best_score=state.best_score)
            write_log(st.log_path, log)
            v = record["val"]
            err(f"epoch {epoch}/{st.epochs} done | val CCC arousal {_f(v['ccc_arousal'])} valence "
                f"{_f(v['ccc_valence'])} | UAR {_f(v['uar'])} | selection {_f(record[MONITOR])} | best "
                f"{_f(state.best_score)} (epoch {state.best_epoch}) | epochs without improvement {state.since_best} | "
                f"excluded windows: train {record['train']['excluded_unvoiced'] + record['train']['excluded_too_short']}"
                f", val {v['excluded_unvoiced'] + v['excluded_too_short']} | {_fmt(record['seconds'])}")
    except KeyboardInterrupt:
        entry["status"] = "interrupted"
        write_log(st.log_path, log)
        raise
    except TrainFailed as exc:
        entry["status"] = "failed"
        entry["error"] = str(exc)
        write_log(st.log_path, log)
        last = "none" if state.last_saved is None else f"epoch {state.last_saved}"
        raise TrainFailed(f"{exc} at epoch {state.epoch + 1}; last good checkpoint: {last}") from exc
    entry["stopped_early"] = state.epoch < st.epochs
    finish(st, run, state, seed_dir, entry, log, out)


def run_epoch(st: Setup, run: SeedRun, state: LoopState, plans: Sequence[BatchPlan], epoch: int, t_seed: float,
              steps_before: int, err: Callable[[str], None]) -> tuple[dict[str, Any], int]:
    """Train one epoch, validate, update early stopping; returns the epoch record."""
    t0 = time.perf_counter()
    run.model.train()
    lr = [float(g["lr"]) for g in run.optimizer.param_groups]
    sums: dict[str, float] = {}
    counts: dict[str, int] = {}
    totals: list[float] = []
    used = unvoiced = short = empty = overflow = steps = state_windows = 0
    lam_first = lam_last = None
    epochs_left = st.epochs - epoch
    on = loss_terms_on(run)
    for i, b in enumerate(iterate(run.pipe, plans, epoch - 1, run.num_workers)):
        lam = run.grl.value(state.global_step) if run.grl is not None else 0.0
        res = train_step(run, b, lam)
        unvoiced += res.unvoiced
        short += res.short
        if res.total is None:
            empty += 1
            continue
        lam_first = lam if lam_first is None else lam_first
        lam_last = lam
        steps += 1
        state.global_step += 1
        overflow += res.overflow
        used += res.used
        state_windows += res.state_windows
        totals.append(res.total)
        for k, v in res.terms.items():
            sums[k] = sums.get(k, 0.0) + v
            counts[k] = counts.get(k, 0) + 1
        if steps % PROGRESS_EVERY_STEPS == 0:
            el = time.perf_counter() - t_seed
            done = steps_before + steps
            left = (len(plans) - (i + 1)) + epochs_left * len(plans)
            names = on + [k for k in res.terms if k not in on]  # every ON term, defined here or not
            terms = " ".join(f"{k} {res.terms[k]:.4f}" if k in res.terms else f"{k} n/a" for k in names)
            defined = " ".join(f"{k} {counts.get(k, 0)}/{steps}" for k in names)
            lam_txt = f"{lam:.3f}" if run.grl is not None else "off"
            err(f"epoch {epoch}/{st.epochs} | step {state.global_step} | loss {res.total:.4f} | {terms} | "
                f"state windows {res.state_windows}/{res.used} | steps defined {defined} | "
                f"grl lambda {lam_txt} | elapsed {_fmt(el)} | ETA {_fmt(el / max(done, 1) * left)}")
    if empty:
        err(f"epoch {epoch}: {empty} batch(es) had no usable (voiced) window and made no optimizer step")
    if overflow:
        err(f"epoch {epoch}: mixed precision: {overflow} optimizer step(s) skipped by the gradient scaler "
            "(fp16 overflow)")
    ev = evaluate(run, val_plans(run.pipe), run.num_workers)
    score = selection_score(ev.metrics)
    improved = math.isfinite(score) and (state.best_score is None or score > state.best_score + st.settings.min_delta)
    if improved:
        state.best_score, state.best_epoch, state.since_best = score, epoch, 0
    else:
        state.since_best += 1
        if not math.isfinite(score):
            err(f"epoch {epoch}: the validation selection score is undefined (a CCC or the UAR is n/a); "
                "it does not count as an improvement")
    run.scheduler.step()
    losses = {k: sums[k] / counts[k] for k in sums}
    losses["total"] = float(np.mean(totals)) if totals else math.nan
    names = on + [k for k in sums if k not in on]
    per_term = {k: {"mean": sums[k] / counts[k] if counts.get(k) else None, "steps_defined": counts.get(k, 0)}
                for k in names}
    comp = composition(plans)
    record = {
        "epoch": epoch,
        "train": {"losses": losses, "optimizer_steps": steps, "batches": len(plans),
                  "batches_without_usable_window": empty, "windows_used": used, "excluded_unvoiced": unvoiced,
                  "excluded_too_short": short, "amp_overflow_skips": overflow,
                  "terms": per_term, "state_windows": state_windows, "no_state_windows": used - state_windows,
                  "state_batches": comp["state_batches"], "no_state_batches": comp["no_state_batches"]},
        "val": {**{k: v for k, v in ev.metrics.items() if k != MONITOR}, "windows_used": ev.windows_used,
                "excluded_unvoiced": ev.unvoiced, "excluded_too_short": ev.short},
        MONITOR: score, "improved": improved, "best_score_so_far": state.best_score,
        "best_epoch_so_far": state.best_epoch, "epochs_without_improvement": state.since_best,
        "learning_rates": lr, "grl_lambda": None if run.grl is None else {"first_step": lam_first, "last_step": lam_last},
        "seconds": time.perf_counter() - t0,
    }
    return record, steps


def finish(st: Setup, run: SeedRun, state: LoopState, seed_dir: Path, entry: dict[str, Any], log: dict[str, Any],
           out: Callable[[str], None]) -> None:
    """Restore the best epoch, write validation predictions, mark the seed finished."""
    files = epoch_files(seed_dir)
    chosen = state.best_epoch
    if chosen is None:
        chosen = max(files)
        out("warning: no epoch had a defined validation selection score; the LAST epoch is kept")
    blob = load_checkpoint(files[chosen], st.device)
    run.model.load_trainable_state(blob["model"])
    ev = evaluate(run, val_plans(run.pipe), run.num_workers)
    write_predictions(seed_dir / PREDICTIONS_NAME, ev.rows, run.states)
    save_checkpoint(seed_dir / "best.pt", {
        "format": CKPT_FORMAT, "finished": True, "run_name": st.run_name, "tiny": st.tiny, "seed": run.seed,
        "config_hash": st.config_hash, "ablation": st.ablation.as_dict(), "best_epoch": state.best_epoch,
        "restored_epoch": chosen, "best_score": state.best_score, "model": run.model.trainable_state()})
    entry.update(status="finished", restored_epoch=chosen, best_epoch=state.best_epoch, best_score=state.best_score,
                 final_val={k: v for k, v in ev.metrics.items()}, predictions_windows=len(ev.rows))
    write_log(st.log_path, log)
    m = ev.metrics
    out(f"seed {run.seed} finished: {state.epoch} epoch(s), best epoch {state.best_epoch} restored | val CCC arousal "
        f"{_f(m['ccc_arousal'])}, valence {_f(m['ccc_valence'])}, UAR {_f(m['uar'])}, distress recall at FAR "
        f"{run.target_far:g} {_f(m['distress_recall_at_far'])} | validation predictions written to the run folder "
        f"({len(ev.rows)} windows)")


# ============================================================================ entry point
def _stderr_line(line: str) -> None:
    print(line, file=sys.stderr, flush=True)


def main(argv: Sequence[str] | None = None, *, root: Path | None = None, deps: Deps | None = None,
         out: Callable[[str], None] = print, err: Callable[[str], None] = _stderr_line) -> int:
    """Train. Exit codes: 0 done; 1 the run failed (last good checkpoint kept); 2 a setting is null
    or invalid, or an input is missing; 130 interrupted (Ctrl+C; last good checkpoint kept)."""
    args = parse_args(argv)
    root = Path(root) if root is not None else Path(__file__).resolve().parents[3]
    deps = deps or Deps()
    t0 = time.perf_counter()
    try:
        st = setup(args, root, deps)
        if st.settings.deterministic:
            torch.use_deterministic_algorithms(True)
            torch.backends.cudnn.benchmark = False
        log = read_log(st.log_path) if st.resume else None
        if log is None:
            log = {"format": LOG_FORMAT, "run_name": st.run_name, "tiny": st.tiny, "config_hash": st.config_hash,
                   "ablation": st.ablation.as_dict(), "device": st.device.type, "precision": st.precision,
                   "monitor": MONITOR, "seeds": {}}
        for seed in st.settings.seeds:
            run_seed(st, seed, deps, log, out, err)
        out(f"done in {_fmt(time.perf_counter() - t0)}" + (" (tiny run: a smoke test, not a result)" if st.tiny else ""))
        return 0
    except KeyboardInterrupt:
        out("interrupted: stopped after the last saved checkpoint; continue with --resume")
        return INTERRUPTED
    except Refused as exc:
        out(f"refused: {exc}")
        return exc.code
    except (PipelineConfigError, FeatureConfigError, LossConfigError, AdversaryConfigError, FusionConfigError,
            WavLMBranchConfigError, SamplerConfigError) as exc:
        out(f"refused: {exc}")
        return 2
    except TelephonyError as exc:  # e.g. ffmpeg missing from PATH (needed for on-the-fly augmentation)
        out(f"refused: telephony augmentation: {exc}")
        return 2
    except (TrainFailed, PipelineError, FeatureProviderError) as exc:
        out(f"stopped: {exc}")
        return 1
