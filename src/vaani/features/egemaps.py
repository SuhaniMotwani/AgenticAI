"""eGeMAPS v02 functionals per window (PROJECT_GUIDE.md Section 3.2 row 4B, prompt P3.1).

Branch B of the model: 88 interpretable openSMILE eGeMAPS v02 functionals computed on each
analysis window (3 s length, 1 s hop from configs/model.yaml). Also used for reason codes.

Windowing: windows of exactly ``window_s`` start every ``hop_s`` while they fit in the clip;
a trailing remainder shorter than a full hop is not covered. A clip SHORTER than one window
yields a single window over the whole clip, flagged ``partial=True``.

Named access (for reason codes and baselining): ``named_features(row)`` returns
f0_mean, f0_variability, jitter, shimmer, loudness, speech_rate_proxy, pause_ratio_proxy.
- The eGeMAPS column names below are UNVERIFIED against a live opensmile install in this
  repo; ``EgemapsExtractor`` checks them on every call and raises with the list of
  available names if any is missing, so a wrong name fails loudly, never silently.
- eGeMAPS has no speech-rate or pause-ratio feature. Two DERIVED PROXIES are added:
    derived_speech_rate_proxy = VoicedSegmentsPerSec (voiced segments per second)
    derived_pause_ratio_proxy = 1 - clip(VoicedSegmentsPerSec * MeanVoicedSegmentLengthSec, 0, 1)
  i.e. the unvoiced fraction of the window. "Unvoiced" includes unvoiced consonants, not
  only pauses, so these are proxies; label them as such and a human confirms the choice.

The opensmile package is imported lazily, so this module (and its tests with a fake
backend) work without it. Audio is processed in memory only.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Mapping

import numpy as np
import pandas as pd
from numpy.typing import NDArray

N_FEATURES: int = 88
FEATURE_SET: str = "eGeMAPSv02"
FEATURE_LEVEL: str = "functionals"

# name -> eGeMAPS v02 functional column (UNVERIFIED: checked at runtime, see module docstring)
EGEMAPS_COLUMNS: dict[str, str] = {
    "f0_mean": "F0semitoneFrom27.5Hz_sma3nz_amean",
    "f0_variability": "F0semitoneFrom27.5Hz_sma3nz_stddevNorm",
    "jitter": "jitterLocal_sma3nz_amean",
    "shimmer": "shimmerLocaldB_sma3nz_amean",
    "loudness": "loudness_sma3_amean",
    "voiced_segments_per_sec": "VoicedSegmentsPerSec",
    "mean_voiced_segment_s": "MeanVoicedSegmentLengthSec",
}
SPEECH_RATE_PROXY: str = "derived_speech_rate_proxy"
PAUSE_RATIO_PROXY: str = "derived_pause_ratio_proxy"
NAMED_OUTPUTS: tuple[str, ...] = (
    "f0_mean", "f0_variability", "jitter", "shimmer", "loudness", "speech_rate_proxy", "pause_ratio_proxy",
)
WINDOW_COLUMNS: tuple[str, ...] = ("window_index", "start_s", "end_s", "partial")

Backend = Callable[[NDArray[np.float32], int], Mapping[str, float]]


class EgemapsError(RuntimeError):
    """Invalid input audio, or the backend's output does not match eGeMAPS v02."""


class EgemapsConfigError(ValueError):
    """configs/model.yaml is incomplete or invalid for eGeMAPS extraction."""


@dataclass(frozen=True)
class EgemapsConfig:
    """Window settings + feature-set confirmation from configs/model.yaml."""

    window_s: float
    hop_s: float

    def __post_init__(self) -> None:
        """Validate window length and hop."""
        for name in ("window_s", "hop_s"):
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0:
                raise EgemapsConfigError(f"{name} must be a positive number")

    @classmethod
    def from_model_yaml(cls, cfg: Mapping[str, Any]) -> EgemapsConfig:
        """Build from parsed configs/model.yaml (``window`` and ``egemaps`` blocks)."""
        window = cfg.get("window") or {}
        eg = cfg.get("egemaps") or {}
        if eg.get("feature_set") != FEATURE_SET:
            raise EgemapsConfigError(
                f"model.yaml: egemaps.feature_set must be '{FEATURE_SET}' (got {eg.get('feature_set')!r})"
            )
        if eg.get("feature_level") != FEATURE_LEVEL:
            raise EgemapsConfigError(
                f"model.yaml: egemaps.feature_level must be '{FEATURE_LEVEL}' (got {eg.get('feature_level')!r})"
            )
        if window.get("length_s") is None or window.get("hop_s") is None:
            raise EgemapsConfigError("model.yaml: window.length_s and window.hop_s must be set")
        return cls(window_s=window["length_s"], hop_s=window["hop_s"])


def window_bounds(n_samples: int, sample_rate: int, window_s: float, hop_s: float) -> list[tuple[int, int, bool]]:
    """Sample ranges [start, end) of each analysis window, with a ``partial`` flag.

    Full windows start at 0, hop, 2*hop, ... while start + window <= n_samples. If the clip
    is shorter than one window, a single partial window covers the whole clip.
    """
    if n_samples <= 0 or sample_rate <= 0 or window_s <= 0 or hop_s <= 0:
        raise EgemapsError("n_samples, sample_rate, window_s and hop_s must be positive")
    win = int(round(window_s * sample_rate))
    hop = int(round(hop_s * sample_rate))
    if n_samples < win:
        return [(0, n_samples, True)]
    return [(s, s + win, False) for s in range(0, n_samples - win + 1, hop)]


def opensmile_backend() -> tuple[Backend, list[str]]:
    """Create the real opensmile eGeMAPS v02 functionals backend (imports opensmile lazily)."""
    import opensmile  # requirements.txt

    smile = opensmile.Smile(
        feature_set=opensmile.FeatureSet.eGeMAPSv02,
        feature_level=opensmile.FeatureLevel.Functionals,
    )

    def run(x: NDArray[np.float32], sr: int) -> Mapping[str, float]:
        df = smile.process_signal(x, sr)
        return dict(zip(df.columns, df.iloc[0].to_numpy(dtype=np.float64)))

    return run, list(smile.feature_names)


def add_derived(row: Mapping[str, float]) -> dict[str, float]:
    """The two derived proxies (see module docstring) for one window's functionals."""
    rate = float(row[EGEMAPS_COLUMNS["voiced_segments_per_sec"]])
    mean_len = float(row[EGEMAPS_COLUMNS["mean_voiced_segment_s"]])
    voiced_fraction = min(max(rate * mean_len, 0.0), 1.0) if math.isfinite(rate * mean_len) else math.nan
    return {SPEECH_RATE_PROXY: rate, PAUSE_RATIO_PROXY: 1.0 - voiced_fraction}


def named_features(row: Mapping[str, Any]) -> dict[str, float]:
    """Named access for one window row (functionals + derived columns)."""
    out = {name: float(row[col]) for name, col in EGEMAPS_COLUMNS.items()
           if name not in ("voiced_segments_per_sec", "mean_voiced_segment_s")}
    out["speech_rate_proxy"] = float(row[SPEECH_RATE_PROXY])
    out["pause_ratio_proxy"] = float(row[PAUSE_RATIO_PROXY])
    return out


class EgemapsExtractor:
    """Computes eGeMAPS v02 functionals for every window of a mono clip."""

    def __init__(self, config: EgemapsConfig, backend: Backend | None = None) -> None:
        """Args:
            config: Window settings.
            backend: Callable (signal, sample_rate) -> {feature: value}. Defaults to opensmile.
        """
        self.config = config
        if backend is None:
            backend, _ = opensmile_backend()
        self._backend = backend
        self._columns: tuple[str, ...] | None = None

    def _check(self, feats: Mapping[str, float]) -> None:
        names = tuple(feats)
        if self._columns is None:
            missing = sorted(set(EGEMAPS_COLUMNS.values()) - set(names))
            if len(names) != N_FEATURES or missing:
                raise EgemapsError(
                    f"backend returned {len(names)} features (expected {N_FEATURES}); "
                    f"missing named columns {missing}. Available: {sorted(names)}"
                )
            self._columns = names
        elif names != self._columns:
            raise EgemapsError("backend returned a different feature list than on the first call")

    def extract(self, audio: Any, sample_rate: int) -> pd.DataFrame:
        """One row per window: window columns, 88 functionals, then the derived proxies.

        Args:
            audio: Mono float samples (1-D, finite).
            sample_rate: Sample rate in Hz.
        """
        x = np.asarray(audio, dtype=np.float32)
        if x.ndim != 1 or x.size == 0 or not np.all(np.isfinite(x)):
            raise EgemapsError("audio must be a non-empty, finite, 1-D (mono) array")
        if isinstance(sample_rate, bool) or not isinstance(sample_rate, int) or sample_rate <= 0:
            raise EgemapsError("sample_rate must be a positive integer")
        rows: list[dict[str, Any]] = []
        for i, (start, end, partial) in enumerate(
            window_bounds(x.size, sample_rate, self.config.window_s, self.config.hop_s)
        ):
            feats = self._backend(x[start:end], sample_rate)
            self._check(feats)
            rows.append({
                "window_index": i, "start_s": start / sample_rate, "end_s": end / sample_rate,
                "partial": partial, **{k: float(v) for k, v in feats.items()}, **add_derived(feats),
            })
        return pd.DataFrame(rows)
