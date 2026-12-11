"""Within-call baselining: features -> standardised deviation from the caller's own baseline.

Round 1 abstract: "features are expressed as deviation from the caller's own running
baseline (first ~10 s of calm speech), removing absolute pitch and gender cues."
PROJECT_GUIDE.md Section 3 row 5: running mean/std from the first ~10 s of voiced speech,
then a slow EMA update; population fallback if the baseline is unreliable.

Per frame (one frame = one analysis window; frames arrive every ``frame_period_s``):

1. DEVIATE using only the statistics built from EARLIER frames (strictly causal):
       z = clip((x - mean) / max(std, _STD_EPS), -clip_z, clip_z)
   Per feature, the call baseline is used only if it is reliable:
       n_updates * frame_period_s >= min_voiced_s   (enough voiced speech) AND
       call_std >= min_std_ratio * population_std     (variance not collapsed)
   otherwise that feature uses the population (TRAINING-split) mean/std.
2. UPDATE the call statistics with this frame, per feature, only if the frame is voiced,
   the baseline is not frozen and the value is finite:
       - while n_updates * frame_period_s < warmup_voiced_s: exact running mean/variance
         (Welford, population variance);
       - afterwards: slow EMA with weight ``ema_alpha`` per voiced frame.

NaN policy (stated in the report): a non-finite input value (NaN/inf, e.g. jitter on an
unvoiced window) never updates the statistics, and its output deviation is 0.0 (imputed
at the baseline) with ``missing=True`` for that frame and feature, so downstream code can
use the flag as an extra input. Output deviations are always finite.

The batch variant (:func:`baseline_batch`) runs exactly the same per-frame step function,
so training sees what live inference sees. Nothing here imports the safety layer; the
caller decides when to :meth:`CallBaseline.freeze` (e.g. while the safety state is
CAUTION or higher, so distress is not learned as "normal").
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

SOURCE_CALL = "call"
SOURCE_POPULATION = "population"
SOURCE_MIXED = "mixed"  # some features from the call baseline, some from population

# Absolute floor on the standard deviation used as a divisor. Purely a numerical guard
# (division by zero is impossible); the configurable clip bounds the result anyway.
_STD_EPS = 1e-8
# Tolerance when converting seconds to whole frames (10.0 / 1.0 must give exactly 10).
_FRAME_TOL = 1e-9

POPULATION_FORMAT = "vaani-population-stats-v1"
TRAIN_SPLIT = "train"


class BaselineConfigError(ValueError):
    """configs/model.yaml ``baselining`` block (or ``window.hop_s``) is incomplete or invalid."""


class PopulationStatsError(ValueError):
    """Population statistics are missing, invalid or not from the training split."""


# ============================================================================ config
@dataclass(frozen=True)
class BaselineConfig:
    """Thresholds for within-call baselining (all from configs/model.yaml).

    Attributes:
        frame_period_s: seconds between frames (``window.hop_s``); one voiced frame counts
            as this much voiced speech.
        warmup_voiced_s: voiced seconds of exact running statistics before EMA starts.
        min_voiced_s: below this many voiced seconds the population stats are used.
        ema_alpha: EMA weight of each new voiced frame after warm-up, in (0, 1].
        min_std_ratio: call std below ``min_std_ratio * population std`` is unreliable.
        clip_z: deviations are clipped to [-clip_z, clip_z].
        population_stats_path: JSON file written by :meth:`PopulationStats.save`.
    """

    frame_period_s: float
    warmup_voiced_s: float
    min_voiced_s: float
    ema_alpha: float
    min_std_ratio: float
    clip_z: float
    population_stats_path: str | None = None

    def __post_init__(self) -> None:
        for name in ("frame_period_s", "warmup_voiced_s", "min_voiced_s", "clip_z"):
            v = getattr(self, name)
            if not _is_real(v) or not v > 0:
                raise BaselineConfigError(f"{name} must be a positive number (got {v!r})")
        if not _is_real(self.ema_alpha) or not 0 < self.ema_alpha <= 1:
            raise BaselineConfigError(f"ema_alpha must be in (0, 1] (got {self.ema_alpha!r})")
        if not _is_real(self.min_std_ratio) or not self.min_std_ratio >= 0:
            raise BaselineConfigError(f"min_std_ratio must be a number >= 0 (got {self.min_std_ratio!r})")
        if self.population_stats_path is not None and (
            not isinstance(self.population_stats_path, str) or not self.population_stats_path
        ):
            raise BaselineConfigError("population_stats_path must be a non-empty string")

    @property
    def warmup_frames(self) -> int:
        """Voiced updates (per feature) before switching from running stats to EMA."""
        return _seconds_to_frames(self.warmup_voiced_s, self.frame_period_s)

    @property
    def min_frames(self) -> int:
        """Voiced updates (per feature) needed before the call baseline can be used."""
        return _seconds_to_frames(self.min_voiced_s, self.frame_period_s)

    @classmethod
    def from_model_yaml(cls, cfg: Mapping[str, Any]) -> BaselineConfig:
        """Build from parsed configs/model.yaml. Null required values raise an error."""
        b = cfg.get("baselining") or {}
        w = cfg.get("window") or {}
        required = {
            "window.hop_s": w.get("hop_s"),
            **{
                f"baselining.{k}": b.get(k)
                for k in ("warmup_voiced_s", "min_voiced_s", "ema_alpha", "min_std_ratio", "clip_z",
                          "population_stats_path")
            },
        }
        missing = [k for k, v in required.items() if v is None]
        if missing:
            raise BaselineConfigError(f"model.yaml: {', '.join(missing)} must be set (currently null)")
        return cls(
            frame_period_s=w["hop_s"],
            warmup_voiced_s=b["warmup_voiced_s"],
            min_voiced_s=b["min_voiced_s"],
            ema_alpha=b["ema_alpha"],
            min_std_ratio=b["min_std_ratio"],
            clip_z=b["clip_z"],
            population_stats_path=b["population_stats_path"],
        )


def _is_real(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _seconds_to_frames(seconds: float, period: float) -> int:
    return max(1, math.ceil(seconds / period - _FRAME_TOL))


# ============================================================================ population stats
@dataclass(frozen=True)
class PopulationStats:
    """Per-feature mean/std computed on the TRAINING split only (the fallback baseline)."""

    feature_names: tuple[str, ...]
    mean: np.ndarray
    std: np.ndarray
    n_frames: int
    split: str = TRAIN_SPLIT

    def __post_init__(self) -> None:
        if self.split != TRAIN_SPLIT:
            raise PopulationStatsError(
                f"population statistics must come from the '{TRAIN_SPLIT}' split only (got {self.split!r})"
            )
        names = self.feature_names
        if not names or len(set(names)) != len(names) or not all(isinstance(n, str) and n for n in names):
            raise PopulationStatsError("feature_names must be unique non-empty strings")
        mean = np.asarray(self.mean, dtype=np.float64)
        std = np.asarray(self.std, dtype=np.float64)
        if mean.shape != (len(names),) or std.shape != (len(names),):
            raise PopulationStatsError("mean and std must have one value per feature name")
        if not (np.isfinite(mean).all() and np.isfinite(std).all()) or (std < 0).any():
            raise PopulationStatsError("mean/std must be finite and std >= 0")
        if isinstance(self.n_frames, bool) or not isinstance(self.n_frames, int) or self.n_frames < 1:
            raise PopulationStatsError("n_frames must be a positive integer")
        mean.setflags(write=False)
        std.setflags(write=False)
        object.__setattr__(self, "mean", mean)
        object.__setattr__(self, "std", std)

    @property
    def n_features(self) -> int:
        return len(self.feature_names)

    @classmethod
    def compute(cls, features: Any, feature_names: Sequence[str], *, split: str) -> PopulationStats:
        """NaN-aware per-feature mean and population std of TRAINING frames (rows).

        ``split`` must be ``"train"``: validation/test data must never shape the baseline.
        """
        if split != TRAIN_SPLIT:
            raise PopulationStatsError(f"refusing to compute population statistics from split {split!r}")
        x = np.asarray(features, dtype=np.float64)
        if x.ndim != 2 or x.shape[0] < 1 or x.shape[1] != len(feature_names):
            raise PopulationStatsError("features must be (frames, n_features) matching feature_names")
        finite = np.isfinite(x)
        empty = [feature_names[i] for i in np.flatnonzero(~finite.any(axis=0))]
        if empty:
            raise PopulationStatsError(f"no finite training values for features: {empty}")
        xz = np.where(finite, x, 0.0)
        n = finite.sum(axis=0)
        mean = xz.sum(axis=0) / n
        var = (np.where(finite, x - mean, 0.0) ** 2).sum(axis=0) / n
        return cls(tuple(feature_names), mean, np.sqrt(var), n_frames=int(x.shape[0]))

    def save(self, path: str | Path) -> Path:
        """Write JSON (put it under data/, which is git-ignored)."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        blob = {
            "format": POPULATION_FORMAT,
            "split": self.split,
            "n_frames": self.n_frames,
            "feature_names": list(self.feature_names),
            "mean": self.mean.tolist(),
            "std": self.std.tolist(),
        }
        p.write_text(json.dumps(blob, indent=1), encoding="utf-8")
        return p

    @classmethod
    def load(cls, path: str | Path) -> PopulationStats:
        """Read a file written by :meth:`save`; refuses anything not from the training split."""
        try:
            blob = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise PopulationStatsError(f"cannot read population statistics from {path}: {exc}") from exc
        if not isinstance(blob, dict) or blob.get("format") != POPULATION_FORMAT:
            raise PopulationStatsError(f"{path} is not a {POPULATION_FORMAT} file")
        return cls(
            feature_names=tuple(blob.get("feature_names") or ()),
            mean=np.asarray(blob.get("mean"), dtype=np.float64),
            std=np.asarray(blob.get("std"), dtype=np.float64),
            n_frames=blob.get("n_frames"),
            split=blob.get("split"),
        )


# ============================================================================ per-frame step
@dataclass
class _State:
    """Call statistics per feature. ``n`` counts accepted (voiced, finite, unfrozen) updates."""

    n: np.ndarray
    mean: np.ndarray
    var: np.ndarray

    @classmethod
    def empty(cls, d: int) -> _State:
        return cls(np.zeros(d, dtype=np.int64), np.zeros(d), np.zeros(d))

    def copy(self) -> _State:
        return _State(self.n.copy(), self.mean.copy(), self.var.copy())


@dataclass(frozen=True)
class FrameResult:
    """Output for one frame. ``fallback[d]`` True = feature d used population stats."""

    z: np.ndarray
    fallback: np.ndarray
    missing: np.ndarray
    updated: np.ndarray
    source: str
    voiced: bool
    frozen: bool


def _check_frame(x: Any, voiced: Any, d: int) -> np.ndarray:
    if not isinstance(voiced, (bool, np.bool_)):
        raise TypeError(f"voiced must be a bool (got {type(voiced).__name__})")
    arr = np.asarray(x, dtype=np.float64)
    if arr.shape != (d,):
        raise ValueError(f"features must have shape ({d},), got {arr.shape}")
    return arr


def _step(
    state: _State, x: np.ndarray, voiced: bool, frozen: bool, cfg: BaselineConfig, pop: PopulationStats
) -> tuple[_State, FrameResult]:
    """Pure function: deviation of ``x`` from the PRIOR state, then the updated state."""
    # ---- 1. deviation from statistics of earlier frames only
    call_std = np.sqrt(state.var)
    reliable = (state.n >= cfg.min_frames) & (call_std >= cfg.min_std_ratio * pop.std)
    mean_used = np.where(reliable, state.mean, pop.mean)
    std_used = np.maximum(np.where(reliable, call_std, pop.std), _STD_EPS)
    finite = np.isfinite(x)
    with np.errstate(over="ignore", invalid="ignore"):
        z = np.clip((x - mean_used) / std_used, -cfg.clip_z, cfg.clip_z)
    z = np.where(finite & np.isfinite(z), z, 0.0)

    if reliable.all():
        source = SOURCE_CALL
    elif not reliable.any():
        source = SOURCE_POPULATION
    else:
        source = SOURCE_MIXED

    # ---- 2. update (voiced, not frozen, finite values only)
    new = state.copy()
    upd = finite & bool(voiced) & (not frozen)
    if upd.any():
        with np.errstate(over="ignore", invalid="ignore"):
            xs = np.where(upd, x, 0.0)
            delta = xs - state.mean
            # Welford (exact running mean / population variance) during warm-up
            n1 = state.n + 1
            w_mean = state.mean + delta / n1
            w_var = state.var + (delta * (xs - w_mean) - state.var) / n1
            # slow EMA afterwards
            a = cfg.ema_alpha
            e_mean = state.mean + a * delta
            e_var = (1.0 - a) * (state.var + a * delta * delta)
        warm = state.n < cfg.warmup_frames
        cand_mean = np.where(warm, w_mean, e_mean)
        cand_var = np.where(warm, w_var, e_var)
        # Overflow guard: an update that would make the state non-finite is dropped.
        upd = upd & np.isfinite(cand_mean) & np.isfinite(cand_var)
        new.mean = np.where(upd, cand_mean, state.mean)
        new.var = np.where(upd, np.maximum(cand_var, 0.0), state.var)
        new.n = state.n + upd.astype(np.int64)

    return new, FrameResult(
        z=z,
        fallback=~reliable,
        missing=~finite,
        updated=upd,
        source=source,
        voiced=bool(voiced),
        frozen=bool(frozen),
    )


# ============================================================================ streaming
class CallBaseline:
    """Streaming baseline for ONE call. Create a new object per call; there is no reset.

    All state lives on the instance (no class-level or module-level mutable state), so
    concurrent calls cannot affect each other.
    """

    def __init__(
        self, config: BaselineConfig, population: PopulationStats, feature_names: Sequence[str] | None = None
    ) -> None:
        if feature_names is not None and tuple(feature_names) != population.feature_names:
            raise PopulationStatsError("feature_names do not match the population statistics (names/order)")
        self.config = config
        self.population = population
        self._stats = _State.empty(population.n_features)
        self._frozen = False

    @classmethod
    def from_config(cls, config: BaselineConfig, feature_names: Sequence[str] | None = None) -> CallBaseline:
        """Load the population file named in the config and start a new call."""
        if config.population_stats_path is None:
            raise BaselineConfigError("baselining.population_stats_path must be set")
        return cls(config, PopulationStats.load(config.population_stats_path), feature_names)

    # ---- freeze control (the caller decides when; this module never reads safety state)
    def freeze(self) -> None:
        """Stop all updates; deviations are still produced from the current statistics."""
        self._frozen = True

    def unfreeze(self) -> None:
        """Resume updates on voiced frames."""
        self._frozen = False

    @property
    def frozen(self) -> bool:
        return self._frozen

    # ---- read-only views (copies)
    @property
    def mean(self) -> np.ndarray:
        return self._stats.mean.copy()

    @property
    def std(self) -> np.ndarray:
        return np.sqrt(self._stats.var)

    @property
    def voiced_seconds(self) -> np.ndarray:
        """Per feature: seconds of voiced, finite, unfrozen speech absorbed so far."""
        return self._stats.n * self.config.frame_period_s

    def update(self, features: Any, voiced: bool) -> FrameResult:
        """Deviation of this frame from the baseline of EARLIER frames; then absorb it."""
        x = _check_frame(features, voiced, self.population.n_features)
        self._stats, result = _step(self._stats, x, bool(voiced), self._frozen, self.config, self.population)
        return result


# ============================================================================ batch (training)
@dataclass(frozen=True)
class BatchResult:
    """Stacked :class:`FrameResult` fields for a whole call (T frames, D features)."""

    z: np.ndarray
    fallback: np.ndarray
    missing: np.ndarray
    updated: np.ndarray
    source: np.ndarray
    voiced: np.ndarray
    frozen: np.ndarray = field(repr=False)


def baseline_batch(
    features: Any,
    voiced: Any,
    config: BaselineConfig,
    population: PopulationStats,
    frozen: Any | None = None,
) -> BatchResult:
    """Stateless training variant: identical, causal per-frame logic over one call.

    Args:
        features: (T, D) array for ONE call, frames in time order.
        voiced: (T,) bool VAD mask.
        frozen: optional (T,) bool; True frames behave as if ``freeze()`` was active
            (lets training mimic live freezing). Default: never frozen.
    """
    x = np.asarray(features, dtype=np.float64)
    d = population.n_features
    if x.ndim != 2 or x.shape[1] != d:
        raise ValueError(f"features must have shape (T, {d}), got {x.shape}")
    t = x.shape[0]
    v = np.asarray(voiced)
    if v.shape != (t,) or v.dtype != np.bool_:
        raise TypeError("voiced must be a bool array of shape (T,)")
    f = np.zeros(t, dtype=bool) if frozen is None else np.asarray(frozen)
    if f.shape != (t,) or f.dtype != np.bool_:
        raise TypeError("frozen must be a bool array of shape (T,)")

    state = _State.empty(d)
    z = np.zeros((t, d))
    fb = np.zeros((t, d), dtype=bool)
    miss = np.zeros((t, d), dtype=bool)
    upd = np.zeros((t, d), dtype=bool)
    src = np.empty(t, dtype=object)
    for i in range(t):
        state, r = _step(state, x[i], bool(v[i]), bool(f[i]), config, population)
        z[i], fb[i], miss[i], upd[i], src[i] = r.z, r.fallback, r.missing, r.updated, r.source
    return BatchResult(z=z, fallback=fb, missing=miss, updated=upd, source=src, voiced=v.copy(), frozen=f.copy())
