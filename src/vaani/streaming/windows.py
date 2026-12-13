"""End-of-stream window assembly: the final partial window, padded exactly as in training.

Inference only (imports nothing training-only). It re-implements the tail rule of the training
window code, src/vaani/training/pipeline.py ``window_specs`` + ``frame`` (which inference may not
import); tests/test_streaming_flush.py proves both give identical output on synthetic input.

The rule (training, for a clip of ``n`` samples, window ``W``, hop ``H``):
- full windows start at 0, H, 2H, ... while start + W <= n (features/egemaps.py ``window_bounds``);
- if samples remain after the last full window, ONE more window starts H after the last full
  window's start and runs to the end of the clip; a clip shorter than W is one window [0, n);
- such a window is zero-padded at the END to W samples, with a mask that is True on real samples.
Which windows training keeps: voiced (VAD over the REAL samples >= vad.min_voiced_fraction) and
at least ``min_samples`` real samples for WavLM; the others are not used.

The streaming engine already emits the full windows (updates at sample counts W, W + H, ...);
:func:`final_partial_window` returns the one window training adds when the stream ends.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def final_partial_window(n_samples: int, window: int, hop: int) -> tuple[int, int] | None:
    """Samples [start, end) of the padded tail window training adds, or None if there is none."""
    for name, v in (("n_samples", n_samples), ("window", window), ("hop", hop)):
        if isinstance(v, bool) or not isinstance(v, (int, np.integer)):
            raise TypeError(f"{name} must be an integer")
    if window <= 0 or hop <= 0:
        raise ValueError("window and hop must be positive")
    if n_samples <= 0:
        return None
    if n_samples < window:
        return (0, int(n_samples))
    last_start = ((n_samples - window) // hop) * hop
    if last_start + window >= n_samples:
        return None
    return (int(last_start + hop), int(n_samples))


def pad_window(real: NDArray[np.floating], window: int) -> tuple[NDArray[np.float32], NDArray[np.bool_]]:
    """Zero-pad ``real`` at the end to ``window`` samples; mask True on the real samples."""
    x = np.asarray(real, dtype=np.float32).reshape(-1)
    if x.size > window:
        raise ValueError("more real samples than the window holds")
    out = np.zeros(window, dtype=np.float32)
    mask = np.zeros(window, dtype=bool)
    out[:x.size] = x
    mask[:x.size] = True
    return out, mask
