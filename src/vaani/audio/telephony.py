"""Telephony simulation (PROJECT_GUIDE.md Section 3.2 row 3b, prompt P1.5).

Pipeline for one mono clip (float samples in [-1, 1]):
  1. resample to telephony_hz (8 kHz) with a polyphase filter (anti-aliased);
  2. band-limit to [low_hz, high_hz] (300-3,400 Hz) with a zero-phase Butterworth band-pass;
  3. narrowband codec round trip through ffmpeg via subprocess: G.711 mu-law / A-law, or
     AMR-NB (libopencore_amrnb). If AMR-NB is requested but this ffmpeg build lacks the
     encoder, the configured G.711 fallback is used and a warning is logged; the result
     records both the requested and the used codec;
  4. add background noise at an SNR drawn uniformly from [snr_db_min, snr_db_max]. The noise
     is band-limited with the same filter, so the output stays inside the telephone band;
  5. resample to output_hz (16 kHz) for WavLM, clip to [-1, 1] (clipped fraction reported).

Determinism: each clip gets its own RNG seeded from (config seed, SHA-256 of clip_id), so
the result for a clip does not depend on processing order or on other clips.

Audio is processed in memory only; this module never writes files (the script does).
Only ffmpeg is implemented as the codec tool; `sox` is rejected with a clear error.
"""

from __future__ import annotations

import hashlib
import logging
import math
import shutil
import subprocess
from dataclasses import dataclass
from functools import lru_cache
from math import gcd
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import yaml
from numpy.typing import NDArray
from scipy import signal

LOGGER = logging.getLogger(__name__)

CODECS: tuple[str, ...] = ("g711_mulaw", "g711_alaw", "amr_nb")
G711_CODECS: tuple[str, ...] = ("g711_mulaw", "g711_alaw")
AMR_NB_BITRATES: tuple[int, ...] = (4750, 5150, 5900, 6700, 7400, 7950, 10200, 12200)  # the 8 AMR-NB modes
NOISE_SOURCES: tuple[str, ...] = ("white", "pink")
FILTER_TYPES: tuple[str, ...] = ("butterworth",)
FFMPEG_ENCODER: dict[str, str] = {
    "g711_mulaw": "pcm_mulaw",
    "g711_alaw": "pcm_alaw",
    "amr_nb": "libopencore_amrnb",
}
_FFMPEG_FORMAT: dict[str, str] = {"g711_mulaw": "mulaw", "g711_alaw": "alaw", "amr_nb": "amr"}
SUBPROCESS_TIMEOUT_S: float = 120.0


class TelephonyConfigError(ValueError):
    """configs/telephony.yaml is incomplete or invalid."""


class TelephonyError(RuntimeError):
    """The codec subprocess failed or the input audio is invalid."""


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


def _req(section: Mapping[str, Any], key: str, where: str) -> Any:
    value = section.get(key)
    if value is None:
        raise TelephonyConfigError(f"telephony.yaml: {where}.{key} is null; a human must set it")
    return value


def _section(cfg: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    value = cfg.get(name) or {}
    if not isinstance(value, Mapping):
        raise TelephonyConfigError(f"telephony.yaml: '{name}' must be a mapping")
    return value


def _pos_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise TelephonyConfigError(f"{name} must be a positive integer")
    return value


@dataclass(frozen=True)
class TelephonyConfig:
    """Validated telephony settings (see configs/telephony.yaml)."""

    seed: int
    input_hz: int
    telephony_hz: int
    output_hz: int
    low_hz: float
    high_hz: float
    filter_type: str
    filter_order: int
    tool: str
    codec_choices: tuple[str, ...]
    fallback: str
    amr_nb_bitrate: int | None
    noise_enabled: bool
    snr_db_min: float | None
    snr_db_max: float | None
    noise_source: str | None

    def __post_init__(self) -> None:
        """Validate; raise TelephonyConfigError on the first problem."""
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise TelephonyConfigError("seed must be an integer")
        for name in ("input_hz", "telephony_hz", "output_hz", "filter_order"):
            _pos_int(getattr(self, name), name)
        if not (0 < self.low_hz < self.high_hz < self.telephony_hz / 2):
            raise TelephonyConfigError("need 0 < low_hz < high_hz < telephony_hz / 2")
        if self.filter_type not in FILTER_TYPES:
            raise TelephonyConfigError(f"filter_type must be one of {FILTER_TYPES}")
        if self.tool != "ffmpeg":
            raise TelephonyConfigError("codec.tool: only 'ffmpeg' is implemented")
        if not self.codec_choices or any(c not in CODECS for c in self.codec_choices):
            raise TelephonyConfigError(f"codec.choices must be a non-empty list from {CODECS}")
        if len(set(self.codec_choices)) != len(self.codec_choices):
            raise TelephonyConfigError("codec.choices must not repeat")
        if self.fallback not in G711_CODECS:
            raise TelephonyConfigError(f"codec.fallback must be one of {G711_CODECS}")
        if "amr_nb" in self.codec_choices and self.amr_nb_bitrate not in AMR_NB_BITRATES:
            raise TelephonyConfigError(f"codec.amr_nb_bitrate must be one of {AMR_NB_BITRATES}")
        if not isinstance(self.noise_enabled, bool):
            raise TelephonyConfigError("noise.enabled must be true/false")
        if self.noise_enabled:
            lo, hi = self.snr_db_min, self.snr_db_max
            if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
                       for v in (lo, hi)) or lo > hi:  # type: ignore[operator]
                raise TelephonyConfigError("noise.snr_db_min/max must be finite numbers with min <= max")
            if self.noise_source not in NOISE_SOURCES:
                raise TelephonyConfigError(f"noise.source must be one of {NOISE_SOURCES}")

    @classmethod
    def from_dict(cls, cfg: Mapping[str, Any]) -> TelephonyConfig:
        """Build from parsed configs/telephony.yaml. Null required values raise."""
        rates, band = _section(cfg, "sample_rates"), _section(cfg, "bandpass")
        codec, noise = _section(cfg, "codec"), _section(cfg, "noise")
        if cfg.get("seed") is None:
            raise TelephonyConfigError("telephony.yaml: seed is null; a human must set it")
        choices = _req(codec, "choices", "codec")
        if isinstance(choices, str):
            choices = [choices]
        noise_enabled = _req(noise, "enabled", "noise")
        return cls(
            seed=cfg["seed"],
            input_hz=_req(rates, "input_hz", "sample_rates"),
            telephony_hz=_req(rates, "telephony_hz", "sample_rates"),
            output_hz=_req(rates, "output_hz", "sample_rates"),
            low_hz=_req(band, "low_hz", "bandpass"),
            high_hz=_req(band, "high_hz", "bandpass"),
            filter_type=_req(band, "filter_type", "bandpass"),
            filter_order=_req(band, "filter_order", "bandpass"),
            tool=_req(codec, "tool", "codec"),
            codec_choices=tuple(choices),
            fallback=_req(codec, "fallback", "codec"),
            amr_nb_bitrate=codec.get("amr_nb_bitrate"),
            noise_enabled=noise_enabled,
            snr_db_min=noise.get("snr_db_min"),
            snr_db_max=noise.get("snr_db_max"),
            noise_source=noise.get("source"),
        )

    @classmethod
    def from_yaml(cls, path: str | Path) -> TelephonyConfig:
        """Load and validate configs/telephony.yaml."""
        with Path(path).open("r", encoding="utf-8") as fh:
            loaded = yaml.safe_load(fh)
        if not isinstance(loaded, Mapping):
            raise TelephonyConfigError(f"{path} must contain a mapping")
        return cls.from_dict(loaded)


# ---------------------------------------------------------------------------
# DSP building blocks (pure functions, no subprocess)
# ---------------------------------------------------------------------------


def as_mono_float(audio: Any) -> NDArray[np.float64]:
    """Validate a mono clip: 1-D, non-empty, finite. Returns float64."""
    x = np.asarray(audio, dtype=np.float64)
    if x.ndim != 1 or x.size == 0:
        raise TelephonyError(f"audio must be a non-empty 1-D (mono) array, got shape {x.shape}")
    if not np.all(np.isfinite(x)):
        raise TelephonyError("audio contains NaN or Inf")
    return x


def resample(x: NDArray[np.float64], from_hz: int, to_hz: int) -> NDArray[np.float64]:
    """Polyphase resampling (scipy.signal.resample_poly, built-in anti-aliasing filter)."""
    if from_hz == to_hz:
        return x.copy()
    g = gcd(int(from_hz), int(to_hz))
    return signal.resample_poly(x, int(to_hz) // g, int(from_hz) // g)


def bandpass_sos(low_hz: float, high_hz: float, fs: int, order: int) -> NDArray[np.float64]:
    """Butterworth band-pass as second-order sections."""
    return signal.butter(order, [low_hz, high_hz], btype="bandpass", fs=fs, output="sos")


def band_limit(x: NDArray[np.float64], sos: NDArray[np.float64]) -> NDArray[np.float64]:
    """Zero-phase band-pass (sosfiltfilt: no time shift, doubled attenuation)."""
    return signal.sosfiltfilt(sos, x) if x.size > 3 * (2 * len(sos) + 1) else signal.sosfilt(sos, x)


def make_noise(n: int, source: str, rng: np.random.Generator) -> NDArray[np.float64]:
    """Unit-variance synthetic noise: 'white', or 'pink' (1/f power via spectral shaping)."""
    white = rng.standard_normal(n)
    if source == "white":
        noise = white
    elif source == "pink":
        spec = np.fft.rfft(white)
        f = np.arange(spec.size, dtype=np.float64)
        f[0] = 1.0
        noise = np.fft.irfft(spec / np.sqrt(f), n=n)
    else:
        raise TelephonyError(f"unknown noise source {source!r}")
    std = noise.std()
    return noise / std if std > 0 else noise


def add_noise_at_snr(
    x: NDArray[np.float64], noise: NDArray[np.float64], snr_db: float
) -> tuple[NDArray[np.float64], bool]:
    """Scale ``noise`` so that 10*log10(P_signal / P_noise) == snr_db and add it.

    Returns (noisy, added). A silent signal (power 0) gets no noise: SNR is undefined.
    """
    p_signal = float(np.mean(x**2))
    p_noise = float(np.mean(noise**2))
    if p_signal == 0.0 or p_noise == 0.0:
        return x.copy(), False
    scale = math.sqrt(p_signal / (p_noise * 10 ** (snr_db / 10)))
    return x + scale * noise, True


def clip_rng(seed: int, clip_id: str) -> np.random.Generator:
    """Per-clip RNG from (seed, SHA-256(clip_id)): independent of processing order."""
    digest = int.from_bytes(hashlib.sha256(clip_id.encode("utf-8")).digest()[:8], "little")
    return np.random.default_rng([seed, digest])


# ---------------------------------------------------------------------------
# ffmpeg codec round trip
# ---------------------------------------------------------------------------


def parse_ffmpeg_encoders(text: str) -> set[str]:
    """Encoder names from `ffmpeg -encoders` (lines after the '------' separator)."""
    lines = text.splitlines()
    sep = next((i for i, ln in enumerate(lines) if ln.strip().startswith("------")), None)
    names: set[str] = set()
    for line in lines[sep + 1 :] if sep is not None else lines:
        parts = line.split()
        if len(parts) >= 2 and len(parts[0]) == 6 and parts[1] != "=":
            names.add(parts[1])
    return names


@lru_cache(maxsize=4)
def available_encoders(ffmpeg: str) -> frozenset[str]:
    """Encoders of this ffmpeg binary (cached)."""
    out = subprocess.run(
        [ffmpeg, "-hide_banner", "-encoders"], capture_output=True, check=True, timeout=SUBPROCESS_TIMEOUT_S
    )
    return frozenset(parse_ffmpeg_encoders(out.stdout.decode("utf-8", errors="replace")))


def _run_ffmpeg(cmd: Sequence[str], data: bytes) -> bytes:
    try:
        proc = subprocess.run(list(cmd), input=data, capture_output=True, check=True, timeout=SUBPROCESS_TIMEOUT_S)
    except subprocess.CalledProcessError as exc:
        msg = exc.stderr.decode("utf-8", errors="replace").strip()[-500:]
        raise TelephonyError(f"ffmpeg failed ({' '.join(cmd[:6])} ...): {msg}") from exc
    except subprocess.TimeoutExpired as exc:
        raise TelephonyError("ffmpeg timed out") from exc
    return proc.stdout


def codec_roundtrip(
    x: NDArray[np.float64], codec: str, fs: int, ffmpeg: str, amr_nb_bitrate: int | None = None
) -> NDArray[np.float64]:
    """Encode + decode ``x`` (at ``fs`` Hz) with ffmpeg; output has the same length as input.

    Codec framing can add or drop a few samples (e.g. AMR-NB 20 ms frames); the result is
    trimmed or zero-padded at the end to the input length.
    """
    if codec not in CODECS:
        raise TelephonyError(f"unknown codec {codec!r}")
    pcm = (np.clip(x, -1.0, 1.0) * 32767.0).round().astype("<i2").tobytes()
    raw_in = ["-f", "s16le", "-ar", str(fs), "-ac", "1", "-i", "pipe:0"]
    enc_opts = ["-c:a", FFMPEG_ENCODER[codec]]
    if codec == "amr_nb":
        if amr_nb_bitrate not in AMR_NB_BITRATES:
            raise TelephonyError(f"invalid AMR-NB bitrate {amr_nb_bitrate}")
        enc_opts += ["-b:a", str(amr_nb_bitrate)]
    base = [ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin"]
    encoded = _run_ffmpeg([*base, *raw_in, *enc_opts, "-f", _FFMPEG_FORMAT[codec], "pipe:1"], pcm)
    dec_in = ["-f", _FFMPEG_FORMAT[codec]]
    if codec in G711_CODECS:  # raw G.711 has no header: rate and channels must be given
        dec_in += ["-ar", str(fs), "-ac", "1"]
    decoded = _run_ffmpeg(
        [*base, *dec_in, "-i", "pipe:0", "-f", "s16le", "-ar", str(fs), "-ac", "1", "pipe:1"], encoded
    )
    y = np.frombuffer(decoded, dtype="<i2").astype(np.float64) / 32768.0
    if y.size >= x.size:
        return y[: x.size]
    return np.concatenate([y, np.zeros(x.size - y.size)])


# ---------------------------------------------------------------------------
# Simulator
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TelephonyResult:
    """One simulated clip plus what was applied (for the manifest)."""

    audio: NDArray[np.float64]
    sample_rate: int
    codec_requested: str
    codec_used: str
    snr_db: float | None
    clipped_fraction: float


class TelephonySimulator:
    """Applies the telephony chain from a validated TelephonyConfig."""

    def __init__(self, config: TelephonyConfig, ffmpeg: str | None = None) -> None:
        """Prepare the filter and locate ffmpeg.

        Args:
            config: Validated settings.
            ffmpeg: Path to the ffmpeg binary; defaults to the one on PATH.
        """
        self.config = config
        path = ffmpeg or shutil.which("ffmpeg")
        if path is None:
            raise TelephonyError("ffmpeg not found on PATH (system install; see requirements.txt)")
        self.ffmpeg = path
        self._sos = bandpass_sos(config.low_hz, config.high_hz, config.telephony_hz, config.filter_order)
        self._fallback_warned = False

    def _encoders(self) -> frozenset[str]:
        return available_encoders(self.ffmpeg)

    def resolve_codec(self, requested: str) -> str:
        """Return the codec to use; AMR-NB falls back to G.711 if the encoder is missing."""
        if FFMPEG_ENCODER[requested] in self._encoders():
            return requested
        if requested == "amr_nb":
            if not self._fallback_warned:
                LOGGER.warning(
                    "ffmpeg encoder %s not available; using fallback %s (document this in the report)",
                    FFMPEG_ENCODER[requested], self.config.fallback,
                )
                self._fallback_warned = True
            requested = self.config.fallback
        if FFMPEG_ENCODER[requested] not in self._encoders():
            raise TelephonyError(f"ffmpeg has no {FFMPEG_ENCODER[requested]} encoder")
        return requested

    def simulate(self, audio: Any, sample_rate: int, clip_id: str) -> TelephonyResult:
        """Run the full chain on one mono clip.

        Args:
            audio: Mono float samples in [-1, 1].
            sample_rate: Sample rate of ``audio`` in Hz.
            clip_id: Stable identifier (e.g. relative path); seeds this clip's randomness.
        """
        cfg = self.config
        x = as_mono_float(audio)
        if isinstance(sample_rate, bool) or not isinstance(sample_rate, int) or sample_rate <= 0:
            raise TelephonyError("sample_rate must be a positive integer")
        rng = clip_rng(cfg.seed, clip_id)
        requested = cfg.codec_choices[int(rng.integers(len(cfg.codec_choices)))]
        snr_db = float(rng.uniform(cfg.snr_db_min, cfg.snr_db_max)) if cfg.noise_enabled else None

        narrow = band_limit(resample(x, sample_rate, cfg.telephony_hz), self._sos)
        used = self.resolve_codec(requested)
        coded = codec_roundtrip(narrow, used, cfg.telephony_hz, self.ffmpeg, cfg.amr_nb_bitrate)
        if snr_db is not None:
            noise = band_limit(make_noise(coded.size, cfg.noise_source or "white", rng), self._sos)
            coded, added = add_noise_at_snr(coded, noise, snr_db)
            if not added:
                snr_db = None  # silent clip: no noise added, SNR undefined
        out = resample(coded, cfg.telephony_hz, cfg.output_hz)
        clipped = float(np.mean(np.abs(out) > 1.0))
        return TelephonyResult(np.clip(out, -1.0, 1.0), cfg.output_hz, requested, used, snr_db, clipped)
