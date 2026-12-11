"""TRAINING ONLY: gradient-reversal adversaries that remove words, speaker, gender/age and codec.

Nothing used at inference may import this module (a subprocess test checks
``sys.modules``). A trained ``FusionModel`` state dict contains no adversary weights and
loads without this module.

Wiring (see :func:`training_loss`):

    h = FusionModel shared representation  --> main heads --> MultiTaskLoss
      \\-> GRL(lambda) --> adversary heads --> AdversaryLoss (weights from train.yaml)

The adversaries see ``h`` ONLY through the gradient-reversal layer (GRL): forward is the
identity, backward multiplies the gradient by ``-lambda``. Minimising the adversary loss
trains the adversary heads to predict the nuisance labels, while the encoder receives the
reversed gradient and learns to remove that information. lambda follows a schedule from
configs/train.yaml (``grl_schedule``) and is always >= 0; lambda = 0 sends exactly zero
gradient to the encoder.

Label families (each with a per-sample ``available`` flag; unavailable -> zero loss and zero
gradient, as in models/losses.py):
    lexical  word or phoneme bag, MULTI-LABEL (BCE). Pseudo-labels come from Whisper run
             OFFLINE (P4.0); Whisper is never part of this module or of inference.
    speaker  classification; speakers not in the TRAINING split are masked, never a new class.
    gender, age   classification (the "gender/age" family).
    codec    classification (codec / channel condition).
Vocabulary, speaker list and class lists come from the TRAINING split only (:class:`LabelSpace`),
or sizes are given inline in configs/model.yaml.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Hashable, Mapping, Sequence

import torch
import torch.nn.functional as F
from torch import nn

from vaani.models.fusion import FusionModel
from vaani.models.heads import HeadOutputs
from vaani.models.losses import Labels, LossOutput, MultiTaskLoss, TermResult

ADV_HEADS = ("lexical", "speaker", "gender", "age", "codec")
MULTILABEL_HEADS = frozenset({"lexical"})
FAMILY = MappingProxyType({
    "lexical": "word_or_phoneme_bag", "speaker": "speaker",
    "gender": "gender_age", "age": "gender_age", "codec": "codec",
})
LEXICAL_TARGETS = ("word_bag", "phoneme_bag")
SCHEDULE_SHAPES = ("constant", "linear")
LABEL_SPACE_FORMAT = "vaani-adversary-label-space-v1"
TRAIN_SPLIT = "train"


class AdversaryConfigError(ValueError):
    """Adversary / GRL configuration is missing or invalid, or not from the training split."""


# ============================================================================ gradient reversal
def _check_lambda(lam: Any) -> float:
    if isinstance(lam, bool) or not isinstance(lam, (int, float)) or not math.isfinite(lam) or lam < 0:
        raise ValueError(f"GRL lambda must be a finite number >= 0 (got {lam!r})")
    return float(lam)


class _GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, lam: float) -> torch.Tensor:  # type: ignore[override]
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx: Any, grad: torch.Tensor) -> tuple[torch.Tensor, None]:  # type: ignore[override]
        if ctx.lam == 0.0:
            return torch.zeros_like(grad), None  # exactly zero, even if grad holds inf/NaN
        return -ctx.lam * grad, None


def grad_reverse(x: torch.Tensor, lam: float) -> torch.Tensor:
    """Identity in the forward pass; gradient multiplied by ``-lam`` in the backward pass."""
    return _GradReverse.apply(x, _check_lambda(lam))


@dataclass(frozen=True)
class GRLSchedule:
    """lambda as a function of the optimizer step (always >= 0).

    constant: lambda_end at every step.
    linear:   lambda_start + (lambda_end - lambda_start) * min(step, ramp_steps) / ramp_steps.
    """

    shape: str
    lambda_end: float
    lambda_start: float | None = None
    ramp_steps: int | None = None

    def __post_init__(self) -> None:
        if self.shape not in SCHEDULE_SHAPES:
            raise AdversaryConfigError(f"grl_schedule.shape must be one of {SCHEDULE_SHAPES} (got {self.shape!r})")
        try:
            _check_lambda(self.lambda_end)
            if self.shape == "linear":
                _check_lambda(self.lambda_start)
        except ValueError as exc:
            raise AdversaryConfigError(f"grl_schedule: {exc}") from exc
        if self.shape == "linear":
            r = self.ramp_steps
            if isinstance(r, bool) or not isinstance(r, int) or r < 1:
                raise AdversaryConfigError("grl_schedule.ramp_steps must be a positive integer for shape linear")

    def value(self, step: int) -> float:
        """lambda at optimizer step ``step`` (0-based)."""
        if isinstance(step, bool) or not isinstance(step, int) or step < 0:
            raise ValueError("step must be an integer >= 0")
        if self.shape == "constant":
            return float(self.lambda_end)
        frac = min(step, self.ramp_steps) / self.ramp_steps  # type: ignore[operator]
        return float(self.lambda_start + (self.lambda_end - self.lambda_start) * frac)  # type: ignore[operator]

    @classmethod
    def from_train_yaml(cls, cfg: Mapping[str, Any]) -> GRLSchedule:
        g = cfg.get("grl_schedule") or {}
        shape = g.get("shape")
        need = ["shape", "lambda_end"] + (["lambda_start", "ramp_steps"] if shape == "linear" else [])
        missing = [f"grl_schedule.{k}" for k in need if g.get(k) is None]
        if missing:
            raise AdversaryConfigError(f"train.yaml: {', '.join(missing)} must be set (currently null)")
        return cls(shape=shape, lambda_end=g["lambda_end"], lambda_start=g.get("lambda_start"),
                   ramp_steps=g.get("ramp_steps"))


# ============================================================================ label space (TRAIN only)
@dataclass(frozen=True)
class LabelSpace:
    """Class lists per adversary head, built from the TRAINING split only.

    ``classes["lexical"]`` is the word/phoneme vocabulary; ``classes["speaker"]`` the
    training speaker IDs (pseudonymous dataset IDs, never real names).
    """

    classes: Mapping[str, tuple[str, ...]]
    split: str = TRAIN_SPLIT

    def __post_init__(self) -> None:
        if self.split != TRAIN_SPLIT:
            raise AdversaryConfigError(f"label space must come from the '{TRAIN_SPLIT}' split (got {self.split!r})")
        unknown = set(self.classes) - set(ADV_HEADS)
        if unknown:
            raise AdversaryConfigError(f"unknown adversary heads in label space: {sorted(unknown)}")
        clean: dict[str, tuple[str, ...]] = {}
        for k, v in self.classes.items():
            vals = tuple(str(x) for x in v)
            if len(set(vals)) != len(vals):
                raise AdversaryConfigError(f"label space '{k}' has duplicate entries")
            clean[k] = vals
        object.__setattr__(self, "classes", MappingProxyType(clean))

    def size(self, head: str) -> int:
        if head not in self.classes:
            raise AdversaryConfigError(f"label space has no classes for '{head}'")
        return len(self.classes[head])

    @classmethod
    def build(
        cls,
        *,
        split: str,
        lexical_bags: Sequence[Sequence[str] | None] | None = None,
        vocab_top_k: int | None = None,
        speaker: Sequence[Hashable | None] | None = None,
        gender: Sequence[Hashable | None] | None = None,
        age: Sequence[Hashable | None] | None = None,
        codec: Sequence[Hashable | None] | None = None,
    ) -> LabelSpace:
        """Build from TRAINING labels (``split`` must be ``"train"``). ``None`` entries are unknown.

        Vocabulary: the ``vocab_top_k`` tokens with the highest document frequency (number of
        training samples whose bag contains the token); ties broken alphabetically.
        Classification heads: sorted unique values.
        """
        if split != TRAIN_SPLIT:
            raise AdversaryConfigError(f"refusing to build the label space from split {split!r}")
        classes: dict[str, tuple[str, ...]] = {}
        if lexical_bags is not None:
            if isinstance(vocab_top_k, bool) or not isinstance(vocab_top_k, int) or vocab_top_k < 1:
                raise AdversaryConfigError("vocab_top_k must be a positive integer")
            df = Counter(tok for bag in lexical_bags if bag is not None for tok in set(map(str, bag)))
            ranked = sorted(df.items(), key=lambda kv: (-kv[1], kv[0]))
            classes["lexical"] = tuple(tok for tok, _ in ranked[:vocab_top_k])
        for name, values in (("speaker", speaker), ("gender", gender), ("age", age), ("codec", codec)):
            if values is not None:
                classes[name] = tuple(sorted({str(v) for v in values if v is not None}))
        return cls(classes)

    def save(self, path: str | Path) -> Path:
        """Write JSON (keep it under data/, which is git-ignored)."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"format": LABEL_SPACE_FORMAT, "split": self.split,
                                 "classes": {k: list(v) for k, v in self.classes.items()}}, indent=1),
                     encoding="utf-8")
        return p

    @classmethod
    def load(cls, path: str | Path) -> LabelSpace:
        try:
            blob = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise AdversaryConfigError(f"cannot read label space from {path}: {exc}") from exc
        if not isinstance(blob, dict) or blob.get("format") != LABEL_SPACE_FORMAT:
            raise AdversaryConfigError(f"{path} is not a {LABEL_SPACE_FORMAT} file")
        if not isinstance(blob.get("classes"), dict):
            raise AdversaryConfigError("label space 'classes' must be a mapping")
        return cls({k: tuple(v) for k, v in blob["classes"].items()}, blob.get("split"))


def encode_classes(values: Sequence[Hashable | None], classes: Sequence[str]) -> tuple[torch.Tensor, torch.Tensor]:
    """Class indices + available flags. Unknown or unseen values (e.g. a speaker not in the
    training split) are MASKED (available=False, index 0 placeholder), never a new class."""
    index = {c: i for i, c in enumerate(classes)}
    idx, avail = [], []
    for v in values:
        i = None if v is None else index.get(str(v))
        idx.append(0 if i is None else i)
        avail.append(i is not None)
    return torch.tensor(idx, dtype=torch.long), torch.tensor(avail, dtype=torch.bool)


def encode_bags(bags: Sequence[Sequence[str] | None], vocab: Sequence[str]) -> tuple[torch.Tensor, torch.Tensor]:
    """Multi-hot (B, V) + available flags. ``None`` bag = no pseudo-label (masked).
    Tokens outside the training vocabulary are ignored; an available bag with no
    in-vocabulary token is a valid all-zero target."""
    index = {c: i for i, c in enumerate(vocab)}
    out = torch.zeros(len(bags), len(vocab))
    avail = torch.zeros(len(bags), dtype=torch.bool)
    for r, bag in enumerate(bags):
        if bag is None:
            continue
        avail[r] = True
        for tok in bag:
            j = index.get(str(tok))
            if j is not None:
                out[r, j] = 1.0
    return out, avail


# ============================================================================ heads and loss
@dataclass(frozen=True)
class HeadSpec:
    """One adversary head: output size and hidden width."""

    num_outputs: int
    hidden_dim: int

    def __post_init__(self) -> None:
        for n in ("num_outputs", "hidden_dim"):
            v = getattr(self, n)
            if isinstance(v, bool) or not isinstance(v, int) or v < 1:
                raise AdversaryConfigError(f"{n} must be a positive integer (got {v!r})")


class Adversaries(nn.Module):
    """Adversary heads that see the shared representation ONLY through the GRL."""

    def __init__(self, in_dim: int, specs: Mapping[str, HeadSpec], seed: int | None = None) -> None:
        super().__init__()
        unknown = set(specs) - set(ADV_HEADS)
        if unknown or not specs:
            raise AdversaryConfigError(f"specs must be a non-empty subset of {ADV_HEADS} (unknown: {sorted(unknown)})")
        for name, s in specs.items():
            if name not in MULTILABEL_HEADS and s.num_outputs < 2:
                raise AdversaryConfigError(f"classification head '{name}' needs >= 2 classes")
        self.specs = MappingProxyType(dict(specs))
        with torch.random.fork_rng(devices=[]):
            if seed is not None:
                torch.manual_seed(seed)
            self._heads = nn.ModuleDict({
                name: nn.Sequential(nn.Linear(in_dim, s.hidden_dim), nn.GELU(), nn.Linear(s.hidden_dim, s.num_outputs))
                for name, s in specs.items()
            })

    def forward(self, h: torch.Tensor, lam: float) -> dict[str, torch.Tensor]:
        """Logits per head, computed from ``grad_reverse(h, lam)``."""
        r = grad_reverse(h, lam)
        return {name: head(r) for name, head in self._heads.items()}


@dataclass(frozen=True)
class AdversaryLabels:
    """Per-head targets and per-sample availability (lexical: (B, V) multi-hot; others (B,) int64)."""

    values: Mapping[str, torch.Tensor]
    available: Mapping[str, torch.Tensor]

    def __post_init__(self) -> None:
        if set(self.values) != set(self.available) or not set(self.values) <= set(ADV_HEADS):
            raise ValueError(f"values and available must have the same keys, a subset of {ADV_HEADS}")
        for k, a in self.available.items():
            if a.dtype != torch.bool or a.dim() != 1 or self.values[k].shape[0] != a.shape[0]:
                raise ValueError(f"available['{k}'] must be a (B,) bool tensor matching values")
        object.__setattr__(self, "values", MappingProxyType(dict(self.values)))
        object.__setattr__(self, "available", MappingProxyType(dict(self.available)))


def _zero(t: torch.Tensor) -> torch.Tensor:
    return torch.where(torch.zeros_like(t, dtype=torch.bool), t, torch.zeros_like(t)).sum()


def _masked_ce(logits: torch.Tensor, target: torch.Tensor, available: torch.Tensor) -> TermResult:
    n = int(available.sum())
    if n == 0:
        return TermResult(_zero(logits), False, 0)
    t = target[available]
    if t.dtype != torch.long or not bool(((t >= 0) & (t < logits.shape[-1])).all()):
        raise ValueError(f"available class labels must be int64 in [0, {logits.shape[-1]})")
    return TermResult(F.cross_entropy(logits[available], t, reduction="mean"), True, n)


def _masked_multilabel_bce(logits: torch.Tensor, target: torch.Tensor, available: torch.Tensor) -> TermResult:
    """Mean BCE-with-logits over all (sample, token) pairs of the available samples."""
    n = int(available.sum())
    if n == 0:
        return TermResult(_zero(logits), False, 0)
    t = target[available].to(logits.dtype)
    if t.shape != logits[available].shape or not bool(((t >= 0) & (t <= 1)).all()):
        raise ValueError("available bag targets must be (B, V) values in [0, 1]")
    return TermResult(F.binary_cross_entropy_with_logits(logits[available], t, reduction="mean"), True, n)


@dataclass(frozen=True)
class AdversaryLossOutput:
    total: torch.Tensor
    terms: Mapping[str, TermResult]


class AdversaryLoss(nn.Module):
    """Weighted sum of the masked adversary terms (weights from train.yaml loss_weights.adv_*)."""

    def __init__(self, weights: Mapping[str, float]) -> None:
        super().__init__()
        if not weights or not set(weights) <= set(ADV_HEADS):
            raise AdversaryConfigError(f"weights must be a non-empty subset of {ADV_HEADS}")
        for k, v in weights.items():
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0:
                raise AdversaryConfigError(f"adversary loss weight {k} must be a finite number >= 0 (got {v!r})")
        self.weights = MappingProxyType({k: float(v) for k, v in weights.items()})

    def forward(self, logits: Mapping[str, torch.Tensor], labels: AdversaryLabels) -> AdversaryLossOutput:
        missing = [k for k in self.weights if k not in logits or k not in labels.values]
        if missing:
            raise ValueError(f"no logits/labels for adversary heads {missing}")
        terms: dict[str, TermResult] = {}
        for k in self.weights:
            fn = _masked_multilabel_bce if k in MULTILABEL_HEADS else _masked_ce
            terms[k] = fn(logits[k], labels.values[k], labels.available[k])
        anchor = next(iter(logits.values()))
        total = sum((self.weights[k] * terms[k].loss for k in self.weights), _zero(anchor))
        if not bool(torch.isfinite(total)):
            raise FloatingPointError("adversary loss is not finite")
        return AdversaryLossOutput(total=total, terms=MappingProxyType(terms))


# ============================================================================ config
def adversary_specs(model_cfg: Mapping[str, Any]) -> dict[str, HeadSpec]:
    """Enabled heads and their sizes from configs/model.yaml (``adversaries`` block)."""
    adv = model_cfg.get("adversaries") or {}
    path = adv.get("label_space_path")
    if path is not None:
        both = [n for n in ADV_HEADS
                if (adv.get(n) or {}).get("vocab_top_k" if n == "lexical" else "num_classes") is not None]
        if both:
            raise AdversaryConfigError(f"adversaries {both}: set label_space_path OR inline sizes, not both")
    space = LabelSpace.load(path) if path is not None else None
    specs: dict[str, HeadSpec] = {}
    for name in ADV_HEADS:
        block = adv.get(name) or {}
        enabled = block.get("enabled")
        if not isinstance(enabled, bool):
            raise AdversaryConfigError(f"model.yaml: adversaries.{name}.enabled must be true or false")
        if not enabled:
            continue
        size_key = "vocab_top_k" if name == "lexical" else "num_classes"
        inline = block.get(size_key)
        if name == "lexical" and block.get("target") not in LEXICAL_TARGETS:
            raise AdversaryConfigError(f"adversaries.lexical.target must be one of {LEXICAL_TARGETS}")
        if space is not None and inline is not None:
            raise AdversaryConfigError(f"adversaries.{name}.{size_key}: set label_space_path OR inline sizes, not both")
        if space is None and inline is None:
            raise AdversaryConfigError(f"model.yaml: adversaries.{name}.{size_key} or label_space_path must be set")
        if block.get("hidden_dim") is None:
            raise AdversaryConfigError(f"model.yaml: adversaries.{name}.hidden_dim must be set")
        size = space.size(name) if space is not None else inline
        specs[name] = HeadSpec(num_outputs=size, hidden_dim=block["hidden_dim"])
    return specs


def adversary_weights(train_cfg: Mapping[str, Any], heads: Sequence[str]) -> dict[str, float]:
    """Loss weights ``loss_weights.adv_<head>`` from configs/train.yaml for the enabled heads."""
    lw = train_cfg.get("loss_weights") or {}
    missing = [f"loss_weights.adv_{h}" for h in heads if lw.get(f"adv_{h}") is None]
    if missing:
        raise AdversaryConfigError(f"train.yaml: {', '.join(missing)} must be set (currently null)")
    return {h: lw[f"adv_{h}"] for h in heads}


# ============================================================================ training wiring
@dataclass(frozen=True)
class TrainingLossOutput:
    total: torch.Tensor
    main: LossOutput
    adversary: AdversaryLossOutput
    outputs: HeadOutputs
    lam: float


def training_loss(
    model: FusionModel,
    main_loss: MultiTaskLoss,
    adversaries: Adversaries,
    adversary_loss: AdversaryLoss,
    inputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    labels: Labels,
    adversary_labels: AdversaryLabels,
    lam: float,
) -> TrainingLossOutput:
    """Main multi-task loss + adversary loss through the GRL. TRAINING ONLY.

    ``inputs`` = (emb_a, z, missing, voiced) as for ``FusionModel.forward``. The main heads'
    outputs are exactly those of ``model(*inputs)``; the adversaries only add to the loss.
    """
    h, out = model.fuse_and_score(*inputs)
    main = main_loss(out, labels)
    adv = adversary_loss(adversaries(h, lam), adversary_labels)
    return TrainingLossOutput(total=main.total + adv.total, main=main, adversary=adv, outputs=out, lam=lam)
