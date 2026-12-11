"""Voice-activity detection (PROJECT_GUIDE.md Section 3.2 row 2).

PLACEHOLDER. PROJECT_GUIDE names Silero VAD or webrtcvad; neither is chosen or installed
yet (human decision). Until then this module offers a plain energy-threshold VAD so the
streaming engine can run end to end. Its threshold is a config value (null until a human
sets it); nothing here is tuned or validated.

A VAD is any callable ``(audio float32 1-D, sample_rate) -> bool mask`` with one entry
per input sample (see :data:`Vad`). The streaming engine applies it to the window held in
its ring buffer, so the result does not depend on how audio arrived in chunks.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Mapping

import numpy as np
from numpy.typing import NDArray

Vad = Callable[[NDArray[np.float32], int], NDArray[np.bool_]]

VAD_METHODS: tuple[str, ...] = ("energy",)
_RMS_EPS = 1e-12  # keeps log10 finite for digital silence (-240 dBFS)


class VadConfigError(ValueError):
    """configs/streaming.yaml `vad` is incomplete or invalid."""


@dataclass(frozen=True)
class EnergyVadConfig:
    """Energy VAD settings.

    Attributes:
        frame_s: Frame length in seconds. Frames start at sample 0 of the input; a final
            shorter frame is scored on its own samples.
        threshold_dbfs: A frame is speech when 20*log10(RMS) >= this (full scale = 1.0).
    """

    frame_s: float
    threshold_dbfs: float

    def __post_init__(self) -> None:
        """Validate fields."""
        if not _is_real(self.frame_s) or self.frame_s <= 0:
            raise VadConfigError(f"vad.frame_s must be a positive number (got {self.frame_s!r})")
        if not _is_real(self.threshold_dbfs):
            raise VadConfigError(f"vad.threshold_dbfs must be a finite number (got {self.threshold_dbfs!r})")

    @classmethod
    def from_streaming_yaml(cls, cfg: Mapping[str, Any]) -> EnergyVadConfig:
        """Build from parsed configs/streaming.yaml. Null values raise an error."""
        vad = cfg.get("vad") or {}
        if vad.get("method") != "energy":
            raise VadConfigError(f"streaming.yaml: vad.method must be one of {VAD_METHODS} (got {vad.get('method')!r})")
        missing = [f"vad.{k}" for k in ("frame_s", "threshold_dbfs") if vad.get(k) is None]
        if missing:
            raise VadConfigError(f"streaming.yaml: {', '.join(missing)} must be set (currently null)")
        return cls(frame_s=vad["frame_s"], threshold_dbfs=vad["threshold_dbfs"])


def _is_real(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


class EnergyVad:
    """Frame-energy VAD. Pure: the output depends only on the input samples."""

    def __init__(self, config: EnergyVadConfig) -> None:
        self.config = config

    def __call__(self, audio: NDArray[np.float32], sample_rate: int) -> NDArray[np.bool_]:
        """Per-sample speech mask.

        Raises:
            ValueError: audio is not 1-D finite, or sample_rate is not a positive int.
        """
        x = np.asarray(audio, dtype=np.float64)
        if x.ndim != 1:
            raise ValueError("audio must be 1-D")
        if not np.all(np.isfinite(x)):
            raise ValueError("audio contains NaN or inf")
        if isinstance(sample_rate, bool) or not isinstance(sample_rate, int) or sample_rate <= 0:
            raise ValueError("sample_rate must be a positive integer")
        frame = max(1, int(round(self.config.frame_s * sample_rate)))
        mask = np.zeros(x.size, dtype=bool)
        for start in range(0, x.size, frame):
            seg = x[start:start + frame]
            rms = math.sqrt(float(np.mean(seg * seg)))
            mask[start:start + frame] = 20.0 * math.log10(rms + _RMS_EPS) >= self.config.threshold_dbfs
        return mask
