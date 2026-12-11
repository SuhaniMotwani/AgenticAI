"""Total training objective (TRAINING ONLY): main heads + optional contrastive + optional adversaries.

    total = MultiTaskLoss
          + loss_weights.contrastive * supervised-contrastive loss on the shared representation h
          + AdversaryLoss (through the gradient-reversal layer, weights inside AdversaryLoss)

The contrastive loss uses the STATE label only (``labels.state`` where
``labels.available["state"]``) plus batch-local sentence/speaker codes from the matched-text
sampler (training/datasets.py). Each optional part can be left out (ablations: no
contrastive / no adversary). No inference module imports this file.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping

import torch

from vaani.models.adversaries import AdversaryLabels, AdversaryLoss, AdversaryLossOutput, Adversaries
from vaani.models.fusion import FusionModel
from vaani.models.heads import HeadOutputs
from vaani.models.losses import ContrastiveLoss, ContrastiveResult, Labels, LossConfigError, LossOutput, MultiTaskLoss


def contrastive_weight_from_train_yaml(cfg: Mapping[str, Any]) -> float:
    """``loss_weights.contrastive`` from configs/train.yaml (finite, >= 0; null -> error)."""
    w = (cfg.get("loss_weights") or {}).get("contrastive")
    if w is None:
        raise LossConfigError("train.yaml: loss_weights.contrastive must be set (currently null)")
    return _check_weight(w)


def _check_weight(w: Any) -> float:
    if isinstance(w, bool) or not isinstance(w, (int, float)) or not math.isfinite(w) or w < 0:
        raise LossConfigError(f"contrastive loss weight must be a finite number >= 0 (got {w!r})")
    return float(w)


@dataclass(frozen=True)
class ObjectiveOutput:
    total: torch.Tensor
    main: LossOutput
    outputs: HeadOutputs
    contrastive: ContrastiveResult | None
    adversary: AdversaryLossOutput | None


def training_objective(
    model: FusionModel,
    main_loss: MultiTaskLoss,
    inputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    labels: Labels,
    *,
    contrastive: ContrastiveLoss | None = None,
    contrastive_weight: float = 0.0,
    sentence_id: torch.Tensor | None = None,
    speaker_id: torch.Tensor | None = None,
    adversaries: Adversaries | None = None,
    adversary_loss: AdversaryLoss | None = None,
    adversary_labels: AdversaryLabels | None = None,
    lam: float = 0.0,
) -> ObjectiveOutput:
    """One forward pass; main outputs are exactly ``model(*inputs)``."""
    weight = _check_weight(contrastive_weight)
    h, out = model.fuse_and_score(*inputs)
    main = main_loss(out, labels)
    total = main.total

    con = None
    if contrastive is not None:
        if sentence_id is None or speaker_id is None:
            raise ValueError("sentence_id and speaker_id are required for the contrastive loss")
        con = contrastive(h, labels.state, labels.available["state"], sentence_id, speaker_id)
        total = total + weight * con.loss

    adv = None
    if adversaries is not None:
        if adversary_loss is None or adversary_labels is None:
            raise ValueError("adversary_loss and adversary_labels are required with adversaries")
        adv = adversary_loss(adversaries(h, lam), adversary_labels)
        total = total + adv.total

    if not bool(torch.isfinite(total)):
        raise FloatingPointError("training objective is not finite")
    return ObjectiveOutput(total=total, main=main, outputs=out, contrastive=con, adversary=adv)
