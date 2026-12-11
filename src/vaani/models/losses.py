"""Masked multi-task losses: CCC (arousal, valence), class-weighted CE (states), BCE (distress).

Masking. Every sample carries, per target (arousal, valence, state, distress):
    available[target]  bool  - label exists for this sample
    non_real[target]   bool  - label is derived (e.g. A/V mapped from a category) or a proxy
                               (distress). Losses do NOT use it; it is kept, unchanged, so the
                               evaluation code can report real vs derived/proxy separately.
A sample whose label is unavailable is removed by boolean selection before the loss, so it
contributes exactly zero loss and exactly zero gradient, whatever its label value (NaN is
fine). A fully masked target returns a finite zero that is still connected to the graph.

Numerics. State and distress losses take LOGITS (log-softmax / BCE-with-logits).
CCC needs >= 2 valid samples and non-constant labels; otherwise the term is skipped and
reported as undefined (zero loss, ``defined=False``). Nothing here returns NaN or inf.

Weights. State class weights and the distress positive weight are given from outside
(config, or a JSON file computed on the TRAINING split only). They are never computed from
the batch being scored, and non-finite or non-positive weights are refused.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F
from torch import nn

from vaani.models.heads import HeadOutputs

TARGETS = ("arousal", "valence", "state", "distress")
TERM_NAMES = ("arousal_ccc", "valence_ccc", "state_ce", "distress_bce")
WEIGHTS_FORMAT = "vaani-loss-weights-v1"
TRAIN_SPLIT = "train"


class LossConfigError(ValueError):
    """Loss weights / class weights are missing, invalid, or not from the training split."""


# ============================================================================ labels
@dataclass(frozen=True)
class Labels:
    """Targets for a batch of B samples, with per-target availability and derived/proxy flags.

    Label values at unavailable positions are ignored (may be NaN / any integer).
    """

    arousal: torch.Tensor  # (B,) float, in [-1, 1] where available
    valence: torch.Tensor  # (B,) float, in [-1, 1] where available
    state: torch.Tensor  # (B,) int64 class index where available
    distress: torch.Tensor  # (B,) float in [0, 1] where available (a PROXY label)
    available: Mapping[str, torch.Tensor]
    non_real: Mapping[str, torch.Tensor]

    def __post_init__(self) -> None:
        b = self.arousal.shape[0] if self.arousal.dim() == 1 else -1
        for name in TARGETS:
            t = getattr(self, name)
            if t.shape != (b,):
                raise ValueError(f"labels.{name} must have shape (B,), all targets the same B")
        if self.state.dtype != torch.long:
            raise ValueError("labels.state must be int64 (torch.long)")
        for flags_name in ("available", "non_real"):
            flags = getattr(self, flags_name)
            if set(flags) != set(TARGETS):
                raise ValueError(f"labels.{flags_name} must have exactly the keys {TARGETS}")
            for k, v in flags.items():
                if v.shape != (b,) or v.dtype != torch.bool:
                    raise ValueError(f"labels.{flags_name}[{k!r}] must be a bool tensor of shape ({b},)")
            # Read-only view over copies: the caller's flags are never modified or dropped.
            object.__setattr__(self, flags_name, MappingProxyType({k: flags[k].clone() for k in TARGETS}))

    @property
    def batch_size(self) -> int:
        return int(self.arousal.shape[0])


# ============================================================================ terms
@dataclass(frozen=True)
class TermResult:
    """One loss term. ``defined=False`` means the term was skipped (loss is a graph-connected 0)."""

    loss: torch.Tensor
    defined: bool
    n: int


def _graph_zero(t: torch.Tensor) -> torch.Tensor:
    """A scalar 0 connected to ``t``'s graph, finite even if ``t`` holds NaN/inf."""
    return torch.where(torch.zeros_like(t, dtype=torch.bool), t, torch.zeros_like(t)).sum()


def ccc_loss(pred: torch.Tensor, target: torch.Tensor, available: torch.Tensor) -> TermResult:
    """1 - CCC over available samples (population moments, as in vaani.eval.metrics.ccc).

    Undefined (skipped) when fewer than 2 samples are available or the labels are constant.
    """
    n = int(available.sum())
    if n < 2:
        return TermResult(_graph_zero(pred), False, n)
    p = pred[available]
    t = target[available]
    var_t = t.var(unbiased=False)
    if not bool(var_t > 0):
        return TermResult(_graph_zero(pred), False, n)
    mp, mt = p.mean(), t.mean()
    cov = ((p - mp) * (t - mt)).mean()
    denom = p.var(unbiased=False) + var_t + (mp - mt) ** 2
    loss = 1.0 - 2.0 * cov / denom
    if not bool(torch.isfinite(loss)):
        return TermResult(_graph_zero(pred), False, n)
    return TermResult(loss, True, n)


def masked_cross_entropy(
    logits: torch.Tensor, target: torch.Tensor, available: torch.Tensor, class_weights: torch.Tensor
) -> TermResult:
    """Class-weighted CE over available samples: sum(w[y_i] * ce_i) / sum(w[y_i])."""
    n = int(available.sum())
    if n == 0:
        return TermResult(_graph_zero(logits), False, 0)
    loss = F.cross_entropy(logits[available], target[available], weight=class_weights, reduction="mean")
    return TermResult(loss, True, n)


def masked_bce_with_logits(
    logit: torch.Tensor, target: torch.Tensor, available: torch.Tensor, pos_weight: torch.Tensor
) -> TermResult:
    """Mean BCE-with-logits (positive class weighted by ``pos_weight``) over available samples."""
    n = int(available.sum())
    if n == 0:
        return TermResult(_graph_zero(logit), False, 0)
    loss = F.binary_cross_entropy_with_logits(
        logit[available], target[available], pos_weight=pos_weight, reduction="mean"
    )
    return TermResult(loss, True, n)


# ============================================================================ weights
def validate_class_weights(weights: Any, num_states: int) -> torch.Tensor:
    """Float tensor of ``num_states`` finite, strictly positive weights; else LossConfigError."""
    try:
        w = torch.as_tensor(weights, dtype=torch.float32)
    except (TypeError, ValueError) as exc:
        raise LossConfigError(f"class weights are not numeric: {exc}") from exc
    if w.shape != (num_states,):
        raise LossConfigError(f"need {num_states} class weights, got shape {tuple(w.shape)}")
    if not bool(torch.isfinite(w).all()) or not bool((w > 0).all()):
        raise LossConfigError("class weights must be finite and > 0")
    return w


def validate_pos_weight(value: Any) -> torch.Tensor:
    """Finite, strictly positive scalar distress positive weight; else LossConfigError."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise LossConfigError(f"distress_pos_weight must be a finite number > 0 (got {value!r})")
    return torch.tensor([float(value)])


@dataclass(frozen=True)
class TrainingWeights:
    """Class weights + distress positive weight, computed on the TRAINING split (outside the loss)."""

    state_class_weights: tuple[float, ...]
    distress_pos_weight: float
    split: str = TRAIN_SPLIT

    def __post_init__(self) -> None:
        if self.split != TRAIN_SPLIT:
            raise LossConfigError(f"loss weights must come from the '{TRAIN_SPLIT}' split (got {self.split!r})")
        validate_class_weights(list(self.state_class_weights), len(self.state_class_weights))
        validate_pos_weight(self.distress_pos_weight)

    def save(self, path: str | Path) -> Path:
        """Write JSON (put it under data/ or models/, both git-ignored)."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({
            "format": WEIGHTS_FORMAT,
            "split": self.split,
            "state_class_weights": list(self.state_class_weights),
            "distress_pos_weight": self.distress_pos_weight,
        }, indent=1), encoding="utf-8")
        return p

    @classmethod
    def load(cls, path: str | Path) -> TrainingWeights:
        try:
            blob = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise LossConfigError(f"cannot read loss weights from {path}: {exc}") from exc
        if not isinstance(blob, dict) or blob.get("format") != WEIGHTS_FORMAT:
            raise LossConfigError(f"{path} is not a {WEIGHTS_FORMAT} file")
        cw = blob.get("state_class_weights")
        if not isinstance(cw, list) or not cw:
            raise LossConfigError("state_class_weights must be a non-empty list")
        return cls(tuple(cw), blob.get("distress_pos_weight"), blob.get("split"))

    @classmethod
    def from_train_yaml(cls, cfg: Mapping[str, Any]) -> TrainingWeights:
        """From configs/train.yaml: EITHER class_weights_path OR the two inline values."""
        path = cfg.get("class_weights_path")
        inline = (cfg.get("state_class_weights"), cfg.get("distress_pos_weight"))
        if path is not None and any(v is not None for v in inline):
            raise LossConfigError("train.yaml: set class_weights_path OR inline weights, not both")
        if path is not None:
            return cls.load(path)
        if any(v is None for v in inline):
            raise LossConfigError(
                "train.yaml: class_weights_path, or both state_class_weights and distress_pos_weight, must be set"
            )
        if not isinstance(inline[0], (list, tuple)) or not inline[0]:
            raise LossConfigError("state_class_weights must be a non-empty list")
        return cls(tuple(inline[0]), inline[1])


# ============================================================================ combined loss
@dataclass(frozen=True)
class LossOutput:
    """Weighted total plus every term (for logging which terms were skipped)."""

    total: torch.Tensor
    terms: Mapping[str, TermResult]

    @property
    def undefined_terms(self) -> tuple[str, ...]:
        return tuple(k for k in TERM_NAMES if not self.terms[k].defined)


class MultiTaskLoss(nn.Module):
    """Weighted sum of the four masked terms. Weights are fixed at construction."""

    def __init__(
        self,
        term_weights: Mapping[str, float],
        class_weights: Sequence[float] | torch.Tensor,
        distress_pos_weight: float,
    ) -> None:
        super().__init__()
        if set(term_weights) != set(TERM_NAMES):
            raise LossConfigError(f"term_weights must have exactly the keys {TERM_NAMES}")
        for k, v in term_weights.items():
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0:
                raise LossConfigError(f"loss weight {k} must be a finite number >= 0 (got {v!r})")
        self.term_weights = MappingProxyType({k: float(term_weights[k]) for k in TERM_NAMES})
        cw = torch.as_tensor(class_weights, dtype=torch.float32)
        self.num_states = int(cw.shape[0]) if cw.dim() == 1 else -1
        self.register_buffer("class_weights", validate_class_weights(cw, self.num_states))
        self.register_buffer("pos_weight", validate_pos_weight(distress_pos_weight))

    @classmethod
    def from_train_yaml(cls, cfg: Mapping[str, Any], num_states: int) -> MultiTaskLoss:
        """Build from parsed configs/train.yaml (loss_weights + class/pos weights)."""
        lw = cfg.get("loss_weights") or {}
        missing = [f"loss_weights.{k}" for k in TERM_NAMES if lw.get(k) is None]
        if missing:
            raise LossConfigError(f"train.yaml: {', '.join(missing)} must be set (currently null)")
        tw = TrainingWeights.from_train_yaml(cfg)
        if len(tw.state_class_weights) != num_states:
            raise LossConfigError(
                f"{len(tw.state_class_weights)} class weights but heads.num_states = {num_states}"
            )
        return cls({k: lw[k] for k in TERM_NAMES}, tw.state_class_weights, tw.distress_pos_weight)

    def forward(self, out: HeadOutputs, labels: Labels) -> LossOutput:
        b = labels.batch_size
        if out.arousal.shape != (b,) or out.state_logits.shape != (b, self.num_states):
            raise ValueError("model outputs and labels disagree on batch size or number of states")
        _check_labels(labels, self.num_states)
        av = labels.available
        terms = {
            "arousal_ccc": ccc_loss(out.arousal, labels.arousal, av["arousal"]),
            "valence_ccc": ccc_loss(out.valence, labels.valence, av["valence"]),
            "state_ce": masked_cross_entropy(out.state_logits, labels.state, av["state"], self.class_weights),
            "distress_bce": masked_bce_with_logits(
                out.distress_logit, labels.distress.to(out.distress_logit.dtype), av["distress"], self.pos_weight
            ),
        }
        # Every term is added, so every head stays in the graph (gradients are zero tensors,
        # not None, for fully masked targets). Skipped terms are an exact 0 and add nothing.
        total = sum((self.term_weights[k] * terms[k].loss for k in TERM_NAMES), _graph_zero(out.distress_logit))
        if not bool(torch.isfinite(total)):
            raise FloatingPointError("loss is not finite")
        return LossOutput(total=total, terms=MappingProxyType(terms))


def _check_labels(labels: Labels, num_states: int) -> None:
    """Available labels must be valid; unavailable ones are never inspected."""
    av = labels.available
    for name in ("arousal", "valence"):
        v = getattr(labels, name)[av[name]]
        if not bool(torch.isfinite(v).all()) or not bool((v.abs() <= 1).all()):
            raise ValueError(f"available {name} labels must be finite and in [-1, 1]")
    s = labels.state[av["state"]]
    if not bool(((s >= 0) & (s < num_states)).all()):
        raise ValueError(f"available state labels must be in [0, {num_states})")
    d = labels.distress[av["distress"]]
    if not bool(torch.isfinite(d).all()) or not bool(((d >= 0) & (d <= 1)).all()):
        raise ValueError("available distress labels must be finite and in [0, 1]")
