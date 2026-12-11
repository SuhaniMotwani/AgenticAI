"""Output heads: arousal, valence, discrete states, distress. Scores only, no decisions.

The heads return LOGITS for the softmax and sigmoid parts so that the losses can use
numerically stable log-softmax / BCE-with-logits; probabilities are derived properties.
Mapping scores to safety-FSM inputs happens elsewhere (P5.3); nothing here chooses an action.

Output ranges (tested):
    arousal, valence  in [-1, 1]  (tanh)
    state_probs       rows sum to 1 (softmax of state_logits)
    distress_prob     in [0, 1]   (sigmoid of distress_logit)

Design choices NOT stated in the Round 1 abstract (made in P4.4; open to review):
    - Each head is a single Linear layer on the shared hidden layer of models/fusion.py,
      which sits after LayerNorm + GELU + dropout on each branch projection.
    - Heads return logits for the states and distress; probabilities are computed on request.
    - The heads themselves do not validate input. ``FusionModel.forward`` raises on
      non-finite input or a non-finite score; the CALLER must map that error to the safety
      FSM's safe branch (P5.3).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class HeadOutputs:
    """Per-sample scores for a batch of B windows (S = number of states)."""

    arousal: torch.Tensor  # (B,) in [-1, 1]
    valence: torch.Tensor  # (B,) in [-1, 1]
    state_logits: torch.Tensor  # (B, S)
    distress_logit: torch.Tensor  # (B,)

    @property
    def state_probs(self) -> torch.Tensor:
        """(B, S) softmax probabilities; each row sums to 1."""
        return torch.softmax(self.state_logits, dim=-1)

    @property
    def distress_prob(self) -> torch.Tensor:
        """(B,) sigmoid probability in [0, 1] (uncalibrated; calibration is P4.8)."""
        return torch.sigmoid(self.distress_logit)

    def all_finite(self) -> bool:
        """True if every returned tensor is finite."""
        return all(
            bool(torch.isfinite(t).all())
            for t in (self.arousal, self.valence, self.state_logits, self.distress_logit)
        )


class Heads(nn.Module):
    """Four linear heads on the shared fused representation."""

    def __init__(self, in_dim: int, num_states: int) -> None:
        super().__init__()
        if not _pos_int(in_dim):
            raise ValueError("in_dim must be a positive integer")
        if not _pos_int(num_states) or num_states < 2:
            raise ValueError("num_states must be an integer >= 2")
        self.num_states = num_states
        self.arousal = nn.Linear(in_dim, 1)
        self.valence = nn.Linear(in_dim, 1)
        self.state = nn.Linear(in_dim, num_states)
        self.distress = nn.Linear(in_dim, 1)

    def forward(self, h: torch.Tensor) -> HeadOutputs:
        """``h``: (B, in_dim) fused features -> :class:`HeadOutputs`."""
        return HeadOutputs(
            arousal=torch.tanh(self.arousal(h)).squeeze(-1),
            valence=torch.tanh(self.valence(h)).squeeze(-1),
            state_logits=self.state(h),
            distress_logit=self.distress(h).squeeze(-1),
        )


def _pos_int(x: object) -> bool:
    return isinstance(x, int) and not isinstance(x, bool) and x > 0
