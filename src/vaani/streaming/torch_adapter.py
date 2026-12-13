"""PyTorch adapter: WavLM branch + FusionModel behind the engine's ScoringModel interface.

Inference only. Imports nothing training-only (no adversaries, losses, probes, Whisper/ASR).

Notes / limits (human decisions, see the P5.3 report):
- The waveform goes to the WavLM branch exactly as received (float32, no extra
  normalisation). It must match whatever preprocessing training used.
- ``distress_prob`` is the sigmoid of the distress head. Calibration (P4.8) is applied only
  if a ``distress_calibration`` callable is given; otherwise the value is UNCALIBRATED.
- The modules are put in eval mode and run under ``torch.inference_mode``.
- Timing (measurement only): each ``score`` call records the wall time of the WavLM branch and
  of fusion + heads; :meth:`TorchFusionAdapter.stage_timings_ms` returns them for the latest
  call made in the CALLING thread (one adapter may serve several engines in several threads).
  The engine reads them only when its diagnostics are on. CPU timings; on a GPU they would need
  a device synchronize to be exact.
"""

from __future__ import annotations

import threading
import time
from typing import Callable, Mapping, Sequence

import numpy as np
import torch
from numpy.typing import NDArray

from vaani.models.fusion import FusionModel
from vaani.models.wavlm_branch import WavLMBranch
from vaani.streaming.scoring import Scores


class TorchFusionAdapter:
    """Score one window with ``WavLMBranch`` (Branch A) and ``FusionModel`` (fusion + heads).

    Final partial windows (engine ``flush``): the window arrives zero-padded with a real-sample
    ``mask``, which goes to WavLM as its attention mask, exactly as training does
    (``wavlm(waveform, mask)``), so the padding is excluded the same way.
    """

    supports_partial_windows = True

    def __init__(
        self,
        wavlm: WavLMBranch,
        fusion: FusionModel,
        state_names: Sequence[str],
        distress_calibration: Callable[[float], float] | None = None,
    ) -> None:
        """Args:
            wavlm: Branch A (truncated WavLM + layer weights + pooling).
            fusion: Fusion model with the four heads.
            state_names: Discrete-state names in head order (length = num_states).
            distress_calibration: Optional map raw probability -> calibrated probability (P4.8).
        """
        names = tuple(state_names)
        if len(names) != fusion.config.num_states or len(set(names)) != len(names):
            raise ValueError("state_names must be unique and match fusion.config.num_states")
        self.wavlm = wavlm.eval()
        self.fusion = fusion.eval()
        self.state_names: tuple[str, ...] = names
        self._calibrate = distress_calibration
        self._timing = threading.local()

    def stage_timings_ms(self) -> Mapping[str, float]:
        """``{"wavlm": ms, "fusion_heads": ms}`` of the latest completed ``score`` call in this
        thread ({} if none). Measurement only."""
        return dict(getattr(self._timing, "last", {}))

    @property
    def min_samples(self) -> int:
        """Fewest real samples a window needs (WavLM gives at least one frame); training drops shorter."""
        return int(self.wavlm.min_samples())

    def score(
        self,
        audio: NDArray[np.float32],
        sample_rate: int,
        z: NDArray[np.float64],
        missing: NDArray[np.bool_],
        voiced: bool,
        *,
        mask: NDArray[np.bool_] | None = None,
    ) -> Scores:
        """One window -> Scores. Raises on bad input or non-finite output (engine -> safe branch).

        ``mask`` (final partial window only): bool, same shape as ``audio``, True on real samples
        followed by False on the zero padding; passed to WavLM as the attention mask.
        """
        self._timing.last = {}
        x = np.asarray(audio, dtype=np.float32)
        if x.ndim != 1 or not np.all(np.isfinite(x)):
            raise ValueError("audio must be a finite 1-D window")
        att = None
        if mask is not None:
            m = np.asarray(mask)
            if m.shape != x.shape or m.dtype != np.bool_ or not m.any():
                raise ValueError("mask must be a non-empty bool array shaped like the window")
            n = int(m.sum())
            if not m[:n].all():
                raise ValueError("mask must be real samples first, then padding")
            att = torch.from_numpy(m.copy()).unsqueeze(0)
        with torch.inference_mode():
            t0 = time.perf_counter()
            emb = self.wavlm(torch.from_numpy(x.copy()).unsqueeze(0), att)
            t1 = time.perf_counter()
            out = self.fusion(
                emb,
                torch.as_tensor(np.asarray(z, dtype=np.float32)).unsqueeze(0),
                torch.as_tensor(np.asarray(missing, dtype=bool)).unsqueeze(0),
                torch.tensor([bool(voiced)]),
            )
            probs = out.state_probs[0].tolist()
            distress = float(out.distress_prob[0])
            arousal, valence = float(out.arousal[0]), float(out.valence[0])
            t2 = time.perf_counter()
        if self._calibrate is not None:
            distress = float(self._calibrate(distress))
        self._timing.last = {"wavlm": (t1 - t0) * 1000.0, "fusion_heads": (t2 - t1) * 1000.0}
        return Scores(
            arousal=arousal,
            valence=valence,
            state_probs=dict(zip(self.state_names, probs)),
            distress_prob=distress,
        )
