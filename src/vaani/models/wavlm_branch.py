"""Branch A: truncated WavLM encoder -> softmax-weighted layers -> mean+std pooled embedding.

Pipeline (PROJECT_GUIDE.md Section 3, Round 1 abstract "Perception"):

    16 kHz waveform (batch, samples)
      -> WavLM conv feature encoder + feature projection + positional conv
      -> transformer layers 1..run_up_to_layer ONLY (layers above it are deleted, never run)
      -> softmax-weighted sum of hidden_states[i] for i in use_layers
      -> mean and std over time (padding frames excluded)
      -> embedding (batch, 2 * hidden_size)

Layer convention (checked by tests/test_wavlm_branch.py):
    Transformer layers are counted from 1. In Hugging Face ``output_hidden_states``,
    ``hidden_states[0]`` is the embedding output (input to layer 1) and
    ``hidden_states[i]`` is the output of transformer layer ``i``. So ``use_layers: [3..8]``
    means ``hidden_states[3]`` .. ``hidden_states[8]``.

Content-blind by construction: this module only imports the bare ``WavLMModel`` encoder.
There is no tokenizer, processor, CTC/LM head, ASR model or text of any kind here
(AGENTS.md rule 3). ``WavLMBranch`` rejects any encoder that is not a plain ``WavLMModel``.

Weights are never written to tracked repo locations: inside the repository,
``save_used_layers`` writes only below the git-ignored ``models/`` folder.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping

import torch
from torch import nn
from transformers import WavLMConfig, WavLMModel

# Values accepted for the string-valued config keys. Anything else (including null) fails.
LAYER_WEIGHTING = "softmax"
POOLING = "mean_std"

# Floor on the per-dimension variance before the square root. Keeps the std (and its
# gradient) finite on constant input. A numerical guard, not a modelling choice.
_VAR_EPS = 1e-6

EXPORT_FORMAT = "vaani-wavlm-branch-v1"
_NO_CONVERSION_ENV = "DISABLE_SAFETENSORS_CONVERSION"
_REPO_ROOT = Path(__file__).resolve().parents[3]


class WavLMBranchConfigError(ValueError):
    """configs/model.yaml ``wavlm`` block is incomplete or invalid."""


@dataclass(frozen=True)
class WavLMBranchConfig:
    """Settings for Branch A, read from the ``wavlm`` block of configs/model.yaml.

    Attributes:
        checkpoint: Hugging Face model id. Needed only by :meth:`WavLMBranch.from_pretrained`.
        run_up_to_layer: last transformer layer that is kept and run (1-indexed).
        use_layers: 1-indexed transformer layers mixed by the learnable softmax weights.
        layer_weighting: must be ``"softmax"`` (the only implemented option).
        pooling: must be ``"mean_std"`` (``"attentive"`` is listed in the yaml but not built).
        freeze_encoder: True -> WavLM weights get no gradient and the encoder stays in eval mode.
        embedding_dim: optional cross-check; if set it must equal ``2 * hidden_size``.
    """

    checkpoint: str | None
    run_up_to_layer: int
    use_layers: tuple[int, ...]
    layer_weighting: str
    pooling: str
    freeze_encoder: bool
    embedding_dim: int | None = None

    def __post_init__(self) -> None:
        if self.checkpoint is not None and (not isinstance(self.checkpoint, str) or not self.checkpoint):
            raise WavLMBranchConfigError("wavlm.checkpoint must be a non-empty string or null")
        if not _is_int(self.run_up_to_layer) or self.run_up_to_layer < 1:
            raise WavLMBranchConfigError("wavlm.run_up_to_layer must be a positive integer")
        layers = self.use_layers
        if not isinstance(layers, tuple) or not layers or not all(_is_int(x) for x in layers):
            raise WavLMBranchConfigError("wavlm.use_layers must be a non-empty list of integers")
        if list(layers) != sorted(set(layers)):
            raise WavLMBranchConfigError("wavlm.use_layers must be strictly increasing (no duplicates)")
        if layers[0] < 1:
            raise WavLMBranchConfigError(
                "wavlm.use_layers are 1-indexed transformer layers; 0 (the embedding output) is not allowed"
            )
        if layers[-1] != self.run_up_to_layer:
            # Running layers above the last used one would waste compute (and, if the
            # last used layer were above run_up_to_layer, it would not exist).
            raise WavLMBranchConfigError(
                f"wavlm.run_up_to_layer ({self.run_up_to_layer}) must equal max(use_layers) ({layers[-1]})"
            )
        if self.layer_weighting != LAYER_WEIGHTING:
            raise WavLMBranchConfigError(
                f"wavlm.layer_weighting must be '{LAYER_WEIGHTING}' (got {self.layer_weighting!r})"
            )
        if self.pooling != POOLING:
            raise WavLMBranchConfigError(
                f"wavlm.pooling must be '{POOLING}' (got {self.pooling!r}); other poolings are not implemented"
            )
        if not isinstance(self.freeze_encoder, bool):
            raise WavLMBranchConfigError("wavlm.freeze_encoder must be true or false")
        if self.embedding_dim is not None and (not _is_int(self.embedding_dim) or self.embedding_dim < 1):
            raise WavLMBranchConfigError("wavlm.embedding_dim must be a positive integer or null")

    @property
    def hidden_state_indices(self) -> tuple[int, ...]:
        """Indices into HF ``hidden_states`` that are mixed (equal to ``use_layers``)."""
        return self.use_layers

    @classmethod
    def from_dict(cls, wavlm: Mapping[str, Any]) -> WavLMBranchConfig:
        """Build from the ``wavlm`` block. Required keys that are null raise an error."""
        required = ("run_up_to_layer", "use_layers", "layer_weighting", "pooling", "freeze_encoder")
        missing = [k for k in required if wavlm.get(k) is None]
        if missing:
            raise WavLMBranchConfigError(f"model.yaml: wavlm.{', wavlm.'.join(missing)} must be set (currently null)")
        use_layers = wavlm["use_layers"]
        if not isinstance(use_layers, (list, tuple)):
            raise WavLMBranchConfigError("wavlm.use_layers must be a list of integers")
        return cls(
            checkpoint=wavlm.get("checkpoint"),
            run_up_to_layer=wavlm["run_up_to_layer"],
            use_layers=tuple(use_layers),
            layer_weighting=wavlm["layer_weighting"],
            pooling=wavlm["pooling"],
            freeze_encoder=wavlm["freeze_encoder"],
            embedding_dim=wavlm.get("embedding_dim"),
        )

    @classmethod
    def from_model_yaml(cls, cfg: Mapping[str, Any]) -> WavLMBranchConfig:
        """Build from parsed configs/model.yaml."""
        return cls.from_dict(cfg.get("wavlm") or {})


def _is_int(x: Any) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def mean_std_pool(hidden: torch.Tensor, frame_mask: torch.Tensor | None = None) -> torch.Tensor:
    """Concatenate the time-mean and time-std of ``hidden`` (batch, frames, dim).

    ``frame_mask`` (batch, frames), True = real frame, excludes padding. The std is the
    population std (divide by n), so a single valid frame gives std ~ sqrt(_VAR_EPS), not NaN.
    """
    if frame_mask is None:
        mean = hidden.mean(dim=1)
        var = hidden.var(dim=1, unbiased=False)
    else:
        m = frame_mask.to(hidden.dtype).unsqueeze(-1)
        n = m.sum(dim=1).clamp_min(1.0)
        mean = (hidden * m).sum(dim=1) / n
        var = (((hidden - mean.unsqueeze(1)) ** 2) * m).sum(dim=1) / n
    return torch.cat([mean, torch.sqrt(var.clamp_min(_VAR_EPS))], dim=-1)


class WavLMBranch(nn.Module):
    """Truncated WavLM encoder with learnable softmax layer weights and mean+std pooling.

    Build with :meth:`from_pretrained` (real weights) or pass any ``WavLMModel`` (tests use
    a tiny randomly initialised one). The encoder is truncated in place to
    ``run_up_to_layer`` transformer layers; the removed layers are deleted, so they are
    never run and never exported.
    """

    def __init__(self, config: WavLMBranchConfig, encoder: WavLMModel) -> None:
        super().__init__()
        if type(encoder) is not WavLMModel:
            # Excludes WavLMForCTC and every other head: no ASR component may get in here.
            raise WavLMBranchConfigError(
                f"encoder must be a plain transformers.WavLMModel (got {type(encoder).__name__})"
            )
        n_layers = len(encoder.encoder.layers)
        if n_layers < config.run_up_to_layer:
            raise WavLMBranchConfigError(
                f"encoder has {n_layers} transformer layers; run_up_to_layer={config.run_up_to_layer}"
            )
        hidden = encoder.config.hidden_size
        if config.embedding_dim is not None and config.embedding_dim != 2 * hidden:
            raise WavLMBranchConfigError(
                f"wavlm.embedding_dim={config.embedding_dim} but mean+std pooling of hidden size "
                f"{hidden} gives {2 * hidden}"
            )

        # Truncate: keep transformer layers 1..run_up_to_layer (python indices 0..k-1).
        encoder.encoder.layers = encoder.encoder.layers[: config.run_up_to_layer]
        encoder.config.num_hidden_layers = config.run_up_to_layer
        # LayerDrop randomly skips layers in training mode; a skipped layer records no
        # hidden state, which would shift hidden_states[i] onto the wrong layer. Disabled.
        encoder.config.layerdrop = 0.0

        self.config = config
        self.encoder = encoder
        # Zero logits -> uniform softmax weights at init (deterministic, no seed needed).
        self.layer_logits = nn.Parameter(torch.zeros(len(config.use_layers)))
        self._min_samples: int | None = None

        if config.freeze_encoder:
            for p in self.encoder.parameters():
                p.requires_grad_(False)
            self.encoder.eval()

    # ----------------------------------------------------------------- construction
    @classmethod
    def from_pretrained(
        cls, config: WavLMBranchConfig, *, local_files_only: bool = False, cache_dir: str | Path | None = None
    ) -> WavLMBranch:
        """Load ``config.checkpoint`` with Hugging Face and truncate it.

        Downloads unless ``local_files_only`` is True. ``cache_dir`` must not be inside the
        repository (weights never go in the repo). Always loads float32.
        """
        if config.checkpoint is None:
            raise WavLMBranchConfigError("model.yaml: wavlm.checkpoint must be set to load real weights")
        if cache_dir is not None:
            _refuse_repo_path(Path(cache_dir))
        kwargs: dict[str, Any] = dict(
            local_files_only=local_files_only,
            cache_dir=None if cache_dir is None else str(cache_dir),
            dtype=torch.float32,
        )
        if not local_files_only:
            return cls(config, WavLMModel.from_pretrained(config.checkpoint, **kwargs))
        # transformers starts a background "safetensors auto-conversion" thread that
        # contacts the Hugging Face Hub when it loads a cached pytorch_model.bin, even with
        # local_files_only=True. Its only per-call off switch is this environment variable
        # (read when from_pretrained decides whether to start the thread); restored after.
        old = os.environ.get(_NO_CONVERSION_ENV)
        os.environ[_NO_CONVERSION_ENV] = "1"
        try:
            encoder = WavLMModel.from_pretrained(config.checkpoint, **kwargs)
        finally:
            if old is None:
                os.environ.pop(_NO_CONVERSION_ENV, None)
            else:
                os.environ[_NO_CONVERSION_ENV] = old
        return cls(config, encoder)

    # ----------------------------------------------------------------- properties
    @property
    def hidden_size(self) -> int:
        return int(self.encoder.config.hidden_size)

    @property
    def embedding_dim(self) -> int:
        """Output size: mean and std of the hidden size."""
        return 2 * self.hidden_size

    @property
    def num_transformer_layers(self) -> int:
        """Transformer layers actually present (and run)."""
        return len(self.encoder.encoder.layers)

    def layer_weights(self) -> torch.Tensor:
        """Softmax weights over ``use_layers`` (sum to 1)."""
        return torch.softmax(self.layer_logits, dim=0)

    def train(self, mode: bool = True) -> WavLMBranch:
        """Like ``nn.Module.train`` but a frozen encoder always stays in eval mode (no dropout)."""
        super().train(mode)
        if self.config.freeze_encoder:
            self.encoder.eval()
        return self

    # ----------------------------------------------------------------- forward
    def min_samples(self) -> int:
        """Shortest input (in samples) that gives at least one encoder frame."""
        if self._min_samples is None:
            n = 1
            while int(self.encoder._get_feat_extract_output_lengths(torch.tensor(n))) < 1:
                n += 1
            self._min_samples = n
        return self._min_samples

    def frame_mask(self, n_frames: int, attention_mask: torch.Tensor) -> torch.Tensor:
        """Sample-level attention mask (batch, samples) -> frame-level bool mask (batch, frames)."""
        return self.encoder._get_feature_vector_attention_mask(n_frames, attention_mask.long(), add_adapter=False)

    def weighted_hidden(
        self, waveform: torch.Tensor, attention_mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Softmax-weighted sum of the selected hidden states, before pooling.

        Returns ``(hidden (batch, frames, hidden_size), frame_mask or None)``.
        """
        self._check_input(waveform, attention_mask)
        out = self.encoder(
            waveform,
            attention_mask=None if attention_mask is None else attention_mask.long(),
            output_hidden_states=True,
            return_dict=True,
        )
        hs = out.hidden_states
        expected = self.num_transformer_layers + 1
        if hs is None or len(hs) != expected:
            raise RuntimeError(
                f"expected {expected} hidden states (embedding + {self.num_transformer_layers} layers), "
                f"got {None if hs is None else len(hs)}"
            )
        stacked = torch.stack([hs[i] for i in self.config.hidden_state_indices], dim=0)
        w = self.layer_weights().to(stacked.dtype).view(-1, 1, 1, 1)
        mixed = (w * stacked).sum(dim=0)
        fmask = None if attention_mask is None else self.frame_mask(mixed.shape[1], attention_mask)
        return mixed, fmask

    def forward(self, waveform: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        """Embed a batch of 16 kHz mono waveforms.

        Args:
            waveform: float tensor (batch, samples), 16 kHz, finite. No normalisation is
                applied here; the caller prepares input as the checkpoint expects.
            attention_mask: optional (batch, samples), 1 = real sample, 0 = right padding.

        Returns:
            (batch, 2 * hidden_size): time-mean then time-std of the weighted hidden states.
        """
        mixed, fmask = self.weighted_hidden(waveform, attention_mask)
        return mean_std_pool(mixed, fmask)

    def _check_input(self, waveform: torch.Tensor, attention_mask: torch.Tensor | None) -> None:
        if not isinstance(waveform, torch.Tensor) or waveform.dim() != 2:
            raise ValueError("waveform must be a 2-D tensor (batch, samples)")
        if not waveform.is_floating_point():
            raise ValueError("waveform must be a floating-point tensor")
        if waveform.shape[0] < 1:
            raise ValueError("waveform batch is empty")
        if not bool(torch.isfinite(waveform).all()):
            raise ValueError("waveform contains NaN or inf")
        min_n = self.min_samples()
        if waveform.shape[1] < min_n:
            raise ValueError(f"waveform has {waveform.shape[1]} samples; need at least {min_n}")
        if attention_mask is not None:
            if attention_mask.shape != waveform.shape:
                raise ValueError("attention_mask must have the same shape as waveform")
            lengths = attention_mask.long().sum(dim=1)
            if bool((lengths < min_n).any()):
                raise ValueError(f"every item needs at least {min_n} unmasked samples")

    # ----------------------------------------------------------------- export
    def used_state_dict(self) -> dict[str, torch.Tensor]:
        """State dict of everything the forward pass uses (and nothing else).

        Contains the conv feature encoder, feature projection, positional conv, encoder
        layer norm, transformer layers 1..run_up_to_layer and the layer-weight logits.
        Layers 1..min(use_layers)-1 are included because the used layers depend on them.
        """
        return {k: v.detach().clone() for k, v in self.state_dict().items()}

    def save_used_layers(self, path: str | Path) -> Path:
        """Write only the used layers (plus configs) to ``path`` with ``torch.save``.

        Inside the repository, only paths below ``<repo>/models/`` (git-ignored) are
        allowed; every other repo path is refused so weights cannot be committed.
        """
        p = Path(path)
        _refuse_repo_path(p, allow_models_dir=True)
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "format": EXPORT_FORMAT,
                "branch_config": {**asdict(self.config), "use_layers": list(self.config.use_layers)},
                "wavlm_config": self.encoder.config.to_dict(),
                "state_dict": self.used_state_dict(),
            },
            p,
        )
        return p

    @classmethod
    def load_used_layers(cls, path: str | Path) -> WavLMBranch:
        """Rebuild a branch written by :meth:`save_used_layers` (strict key match, CPU)."""
        blob = torch.load(Path(path), map_location="cpu", weights_only=True)
        if not isinstance(blob, dict) or blob.get("format") != EXPORT_FORMAT:
            raise ValueError(f"{path} is not a {EXPORT_FORMAT} file")
        config = WavLMBranchConfig.from_dict(blob["branch_config"])
        wcfg = WavLMConfig.from_dict(blob["wavlm_config"])
        if wcfg.num_hidden_layers != config.run_up_to_layer:
            raise ValueError("exported encoder depth does not match run_up_to_layer")
        branch = cls(config, WavLMModel(wcfg))
        branch.load_state_dict(blob["state_dict"], strict=True)
        return branch


def _refuse_repo_path(path: Path, *, allow_models_dir: bool = False) -> None:
    """Raise if ``path`` resolves to a location inside the repository.

    With ``allow_models_dir``, a path strictly below ``<repo>/models/`` is accepted
    (that folder is git-ignored by ``models/**``). The path is resolved first, so
    ``models/../src/x.pt``, symlinks and look-alike folders such as ``models_x/`` are
    still refused, as is the ``models`` folder itself.
    """
    resolved = path.resolve()
    if resolved != _REPO_ROOT and _REPO_ROOT not in resolved.parents:
        return
    if allow_models_dir and (_REPO_ROOT / "models") in resolved.parents:
        return
    where = " outside <repo>/models/" if allow_models_dir else ""
    raise ValueError(f"refusing to write model weights inside the repository{where}: {resolved}")
