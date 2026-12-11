"""Fusion of Branch A (WavLM embedding) and Branch B (baselined eGeMAPS), plus output heads.

Dimensions (B = batch, all from configs/model.yaml):
    Branch A input   emb_a    (B, D_a)       D_a = wavlm.embedding_dim (2 x hidden for mean+std)
    Branch B inputs  z        (B, F)         baseline-standardised deviations (features/baseline.py)
                     missing  (B, F) bool    True = value not measured (its 0.0 is NOT a measurement)
                     voiced   (B,)   bool    VAD flag of the window
    Branch B vector  [z with missing entries forced to 0 | missing as 0/1 | voiced as 0/1]
                     -> (B, 2F + 1)           F = fusion.input_dim_b
    proj_a  Linear(D_a -> P_a) + LayerNorm + GELU + Dropout      P_a = fusion.proj_dim_a
    proj_b  Linear(2F+1 -> P_b) + LayerNorm + GELU + Dropout     P_b = fusion.proj_dim_b
    concat  (B, P_a + P_b)
    trunk   Linear(P_a + P_b -> H) + GELU + Dropout               H = fusion.hidden_dim
    heads   arousal (B,), valence (B,), state_logits (B, S), distress_logit (B,)   S = heads.num_states

Design choices NOT stated in the Round 1 abstract (made in P4.4; open to review):
    - LayerNorm then GELU after each branch projection (LayerNorm keeps the representation
      bounded for very large finite inputs).
    - Dropout after each projection and after the shared layer (rate = fusion.dropout).
    - One shared hidden layer (the trunk) between the concatenation and the heads.
    - Branch B also receives the missing flags and the voiced flag as 0/1 inputs.
    - Non-finite input (NaN/inf in emb_a, or in z where not flagged missing) raises
      ValueError, and a non-finite score raises FloatingPointError: the model never returns
      NaN/inf. The CALLER must map such an error to the safety FSM's safe branch (P5.3).

Missing values are replaced with exactly 0 by ``torch.where`` BEFORE any arithmetic, so the
value stored at a missing position (0.0, NaN, anything) cannot change the output. The model
returns scores only and does not choose actions.
Content-blind: no ASR, no text; training-only parts (adversaries, contrastive) are not here.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import torch
from torch import nn

from vaani.models.heads import HeadOutputs, Heads


class FusionConfigError(ValueError):
    """configs/model.yaml is incomplete or invalid for the fusion model."""


@dataclass(frozen=True)
class FusionConfig:
    """Sizes and init seed for :class:`FusionModel` (see module docstring for the layout)."""

    input_dim_a: int
    input_dim_b: int
    proj_dim_a: int
    proj_dim_b: int
    hidden_dim: int
    dropout: float
    num_states: int
    seed: int | None = None

    def __post_init__(self) -> None:
        for name in ("input_dim_a", "input_dim_b", "proj_dim_a", "proj_dim_b", "hidden_dim"):
            v = getattr(self, name)
            if not _pos_int(v):
                raise FusionConfigError(f"{name} must be a positive integer (got {v!r})")
        if not _pos_int(self.num_states) or self.num_states < 2:
            raise FusionConfigError(f"num_states must be an integer >= 2 (got {self.num_states!r})")
        d = self.dropout
        if isinstance(d, bool) or not isinstance(d, (int, float)) or not 0.0 <= d < 1.0:
            raise FusionConfigError(f"dropout must be a number in [0, 1) (got {d!r})")
        if self.seed is not None and (isinstance(self.seed, bool) or not isinstance(self.seed, int)):
            raise FusionConfigError("seed must be an integer or null")

    @property
    def branch_b_in_dim(self) -> int:
        """Width of the Branch B vector: deviations + missing flags + voiced flag."""
        return 2 * self.input_dim_b + 1

    @classmethod
    def from_model_yaml(cls, cfg: Mapping[str, Any]) -> FusionConfig:
        """Build from parsed configs/model.yaml. Null required values raise an error."""
        fusion = cfg.get("fusion") or {}
        heads = cfg.get("heads") or {}
        wavlm = cfg.get("wavlm") or {}
        values = {
            "seed": cfg.get("seed"),
            "wavlm.embedding_dim": wavlm.get("embedding_dim"),
            "fusion.input_dim_b": fusion.get("input_dim_b"),
            "fusion.proj_dim_a": fusion.get("proj_dim_a"),
            "fusion.proj_dim_b": fusion.get("proj_dim_b"),
            "fusion.hidden_dim": fusion.get("hidden_dim"),
            "fusion.dropout": fusion.get("dropout"),
            "heads.num_states": heads.get("num_states"),
        }
        missing = [k for k, v in values.items() if v is None]
        if missing:
            raise FusionConfigError(f"model.yaml: {', '.join(missing)} must be set (currently null)")
        return cls(
            input_dim_a=values["wavlm.embedding_dim"],
            input_dim_b=values["fusion.input_dim_b"],
            proj_dim_a=values["fusion.proj_dim_a"],
            proj_dim_b=values["fusion.proj_dim_b"],
            hidden_dim=values["fusion.hidden_dim"],
            dropout=values["fusion.dropout"],
            num_states=values["heads.num_states"],
            seed=values["seed"],
        )


def _pos_int(x: Any) -> bool:
    return isinstance(x, int) and not isinstance(x, bool) and x > 0


def branch_b_vector(z: torch.Tensor, missing: torch.Tensor, voiced: torch.Tensor) -> torch.Tensor:
    """[z with missing entries set to exactly 0 | missing (0/1) | voiced (0/1)] -> (B, 2F+1)."""
    z_clean = torch.where(missing, torch.zeros_like(z), z)
    return torch.cat([z_clean, missing.to(z.dtype), voiced.to(z.dtype).unsqueeze(-1)], dim=-1)


class FusionModel(nn.Module):
    """Project Branch A and Branch B separately, concatenate, shared trunk, four heads."""

    def __init__(self, config: FusionConfig) -> None:
        super().__init__()
        self.config = config
        # Deterministic init from config.seed without disturbing the global RNG.
        with torch.random.fork_rng(devices=[]):
            if config.seed is not None:
                torch.manual_seed(config.seed)
            self.proj_a = nn.Sequential(
                nn.Linear(config.input_dim_a, config.proj_dim_a),
                nn.LayerNorm(config.proj_dim_a),
                nn.GELU(),
                nn.Dropout(config.dropout),
            )
            self.proj_b = nn.Sequential(
                nn.Linear(config.branch_b_in_dim, config.proj_dim_b),
                nn.LayerNorm(config.proj_dim_b),
                nn.GELU(),
                nn.Dropout(config.dropout),
            )
            self.trunk = nn.Sequential(
                nn.Linear(config.proj_dim_a + config.proj_dim_b, config.hidden_dim),
                nn.GELU(),
                nn.Dropout(config.dropout),
            )
            self.heads = Heads(config.hidden_dim, config.num_states)

    def fuse(self, emb_a: torch.Tensor, z: torch.Tensor, missing: torch.Tensor, voiced: torch.Tensor) -> torch.Tensor:
        """Shared representation (B, hidden_dim) before the heads."""
        self._check(emb_a, z, missing, voiced)
        a = self.proj_a(emb_a)
        b = self.proj_b(branch_b_vector(z, missing, voiced))
        return self.trunk(torch.cat([a, b], dim=-1))

    def fuse_and_score(
        self, emb_a: torch.Tensor, z: torch.Tensor, missing: torch.Tensor, voiced: torch.Tensor
    ) -> tuple[torch.Tensor, HeadOutputs]:
        """Shared representation AND scores from one pass (training uses ``h`` for adversaries)."""
        h = self.fuse(emb_a, z, missing, voiced)
        out = self.heads(h)
        if not out.all_finite():
            raise FloatingPointError("model produced a non-finite score")
        return h, out

    def forward(
        self, emb_a: torch.Tensor, z: torch.Tensor, missing: torch.Tensor, voiced: torch.Tensor
    ) -> HeadOutputs:
        """Scores for a batch of windows. Raises instead of returning non-finite values."""
        return self.fuse_and_score(emb_a, z, missing, voiced)[1]

    def _check(self, emb_a: torch.Tensor, z: torch.Tensor, missing: torch.Tensor, voiced: torch.Tensor) -> None:
        c = self.config
        if emb_a.dim() != 2 or emb_a.shape[1] != c.input_dim_a or emb_a.shape[0] < 1:
            raise ValueError(f"emb_a must have shape (B, {c.input_dim_a}) with B >= 1, got {tuple(emb_a.shape)}")
        b = emb_a.shape[0]
        if z.shape != (b, c.input_dim_b):
            raise ValueError(f"z must have shape ({b}, {c.input_dim_b}), got {tuple(z.shape)}")
        if missing.shape != z.shape or missing.dtype != torch.bool:
            raise ValueError("missing must be a bool tensor with the same shape as z")
        if voiced.shape != (b,) or voiced.dtype != torch.bool:
            raise ValueError(f"voiced must be a bool tensor of shape ({b},)")
        if not emb_a.is_floating_point() or not z.is_floating_point():
            raise ValueError("emb_a and z must be floating-point tensors")
        if not bool(torch.isfinite(emb_a).all()):
            raise ValueError("emb_a contains NaN or inf")
        if not bool((torch.isfinite(z) | missing).all()):
            raise ValueError("z contains NaN or inf at a position not flagged missing")
