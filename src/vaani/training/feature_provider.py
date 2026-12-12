"""Branch B features computed on the fly from window audio, for training. TRAINING ONLY.

No inference module imports this file (isolation tests). It plugs into the ``needs_audio``
feature-provider interface of src/vaani/training/pipeline.py, so Branch B is computed from
exactly the audio Branch A sees: the clean window, or the telephony-augmented one. It never
reads a feature cache and never calls scripts/extract_features.py.

What the model receives at inference (src/vaani/streaming/engine.py, one scored window):
    feats = egemaps_feature_fn(backend)(window, sr)     # 88 eGeMAPS v02 functionals + 2 derived proxies
    vec   = [feats[n] for n in population.feature_names] # order = the population-statistics file
    frame = CallBaseline(...).update(vec, True)          # within-call baselining (features/baseline.py)
    model.score(window, sr, frame.z, frame.missing, voiced=True)
and the fusion model's Branch B input is ``fusion.branch_b_vector(z, missing, voiced)`` =
[z (F) | missing flags (F) | voiced flag (1)], i.e. 2F + 1 columns. F is the number of feature
names in the population statistics; scripts/compute_population_stats.py writes all 88 functionals
plus the two derived proxies, so F = 90 and the vector has 181 columns (:meth:`BranchBProvider.n_columns`).

Same functions, no second implementation: ``egemaps_feature_fn`` (streaming/engine.py, itself
features/egemaps.py ``add_derived`` over the openSMILE backend), ``CallBaseline`` (features/baseline.py),
the VAD callable (audio/vad.py), ``branch_b_vector`` (models/fusion.py). Two one-line expressions are
repeated because the engine keeps them inline / in a private method (see the P4.6c report):
    the name-ordered vector  ``np.array([float(feats[n]) for n in names])``  (engine ``_update``)
    the voiced decision      ``vad_mask.mean() >= vad.min_voiced_fraction``  (engine ``_speech``)

One window, one fresh baseline. Training windows are independent examples, so a single window
cannot finish the within-call warm-up. Each window gets a FRESH ``CallBaseline``; with no earlier
frames no feature is reliable, and the baselining module's documented behaviour applies: population
(TRAINING-split) mean/std, deviation clipped to [-clip_z, clip_z], a NaN/inf value -> 0.0 with
missing=True. This equals what the engine computes for the FIRST scored window of a call. Later
windows of a live call use the caller's own baseline, which one training window cannot reproduce.

Windows with no voiced speech or no usable audio: z = 0 and missing = True for every feature,
voiced = False; openSMILE is not called. (Inference never scores such a window: the engine takes
the safe branch. Whether training should use them is a loss/pipeline decision.)

Padded windows (the pipeline's tail window, or a clip shorter than one window): the VAD and
openSMILE get the REAL samples only (``mask`` True); the zero padding is never analysed, because
zeros would be read as pauses and lower the loudness means. A window with no real sample is "no
usable audio". A partly padded window is otherwise processed like any other window.

Not applied here: the engine's audio-quality gate (clipping / dropout / level; configs/safety.yaml
values are human-owned and null). See the report.

DataLoader workers: :class:`ProviderFactory` and the providers are picklable. The openSMILE
backend is created lazily, once per process (checked with ``os.getpid``), and never pickled.
openSMILE and the energy VAD are deterministic: the same window gives the same output.

Settings (configs/*.yaml; a null key raises :class:`FeatureConfigError` naming it):
    data.yaml       audio.sample_rate_hz
    model.yaml      window.length_s, window.hop_s, egemaps.feature_set, egemaps.feature_level,
                    baselining.* (for the baselined provider only), fusion.input_dim_b (checked if set)
    streaming.yaml  vad.method, vad.frame_s, vad.threshold_dbfs, vad.min_voiced_fraction
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch
import yaml

from vaani.audio.vad import EnergyVad, EnergyVadConfig, Vad, VadConfigError
from vaani.features.baseline import BaselineConfig, BaselineConfigError, CallBaseline, PopulationStats
from vaani.features.egemaps import (
    EGEMAPS_COLUMNS,
    N_FEATURES,
    PAUSE_RATIO_PROXY,
    SPEECH_RATE_PROXY,
    Backend,
    EgemapsConfig,
    EgemapsConfigError,
    opensmile_backend,
)
from vaani.models.fusion import branch_b_vector
from vaani.streaming.engine import egemaps_feature_fn
from vaani.training.pipeline import BranchB, PipelineConfigError, WindowSpec, _exact_samples

DERIVED: tuple[str, ...] = (SPEECH_RATE_PROXY, PAUSE_RATIO_PROXY)
N_BRANCH_B_FEATURES: int = N_FEATURES + len(DERIVED)  # F = 90
POPULATION_SCRIPT = "scripts/compute_population_stats.py"

BackendFactory = Callable[[], "tuple[Backend, Sequence[str]]"]

# key -> (config file, path inside it)
FEATURE_KEYS: dict[str, tuple[str, tuple[str, ...]]] = {
    "data.yaml audio.sample_rate_hz": ("data", ("audio", "sample_rate_hz")),
    "model.yaml window.length_s": ("model", ("window", "length_s")),
    "model.yaml window.hop_s": ("model", ("window", "hop_s")),
    "model.yaml egemaps.feature_set": ("model", ("egemaps", "feature_set")),
    "model.yaml egemaps.feature_level": ("model", ("egemaps", "feature_level")),
    "streaming.yaml vad.method": ("streaming", ("vad", "method")),
    "streaming.yaml vad.frame_s": ("streaming", ("vad", "frame_s")),
    "streaming.yaml vad.threshold_dbfs": ("streaming", ("vad", "threshold_dbfs")),
    "streaming.yaml vad.min_voiced_fraction": ("streaming", ("vad", "min_voiced_fraction")),
}
BASELINE_KEYS: dict[str, tuple[str, tuple[str, ...]]] = {
    f"model.yaml baselining.{k}": ("model", ("baselining", k))
    for k in ("enabled", "warmup_voiced_s", "min_voiced_s", "ema_alpha", "min_std_ratio", "clip_z",
              "population_stats_path")
}
STATS_PATH_KEY = "model.yaml baselining.population_stats_path"


class FeatureConfigError(ValueError):
    """A needed config value is null or invalid (the message names the key)."""


class FeatureProviderError(RuntimeError):
    """Invalid input window, or a backend / statistics file that does not match Branch B."""


class PopulationStatsMissingError(FeatureProviderError):
    """The population statistics file does not exist yet."""


# ============================================================================ configs
def read_configs(configs_dir: str | Path) -> dict[str, dict[str, Any]]:
    """Parsed model.yaml, data.yaml and streaming.yaml (telephony.yaml is not needed here)."""
    return {name: yaml.safe_load((Path(configs_dir) / f"{name}.yaml").read_text(encoding="utf-8")) or {}
            for name in ("model", "data", "streaming")}


def _get(cfgs: Mapping[str, Mapping[str, Any]], file: str, path: tuple[str, ...]) -> Any:
    node: Any = cfgs.get(file) or {}
    for k in path:
        node = (node or {}).get(k) if isinstance(node, Mapping) else None
    return node


def null_keys(cfgs: Mapping[str, Mapping[str, Any]], *keys: Mapping[str, tuple[str, tuple[str, ...]]]) -> list[str]:
    """The keys (from the given key tables) that are null, in table order."""
    return [k for table in keys for k, (f, p) in table.items() if _get(cfgs, f, p) is None]


@dataclass(frozen=True)
class FeatureSettings:
    """Window, eGeMAPS and VAD settings of the raw stage (no baselining)."""

    sample_rate_hz: int
    window_samples: int
    hop_samples: int
    egemaps: EgemapsConfig
    vad: EnergyVadConfig
    min_voiced_fraction: float

    @classmethod
    def from_configs(cls, *, model: Mapping[str, Any], data: Mapping[str, Any],
                     streaming: Mapping[str, Any]) -> FeatureSettings:
        cfgs = {"model": model, "data": data, "streaming": streaming}
        nulls = null_keys(cfgs, FEATURE_KEYS)
        if nulls:
            raise FeatureConfigError(f"{', '.join(nulls)} must be set (currently null)")
        sr = _get(cfgs, "data", ("audio", "sample_rate_hz"))
        if isinstance(sr, bool) or not isinstance(sr, int) or sr <= 0:
            raise FeatureConfigError("data.yaml audio.sample_rate_hz must be a positive integer")
        try:
            eg = EgemapsConfig.from_model_yaml(model)
            vad = EnergyVadConfig.from_streaming_yaml(streaming)
            win = _exact_samples(eg.window_s, sr, "model.yaml window.length_s")
            hop = _exact_samples(eg.hop_s, sr, "model.yaml window.hop_s")
        except (EgemapsConfigError, VadConfigError, PipelineConfigError) as exc:
            raise FeatureConfigError(str(exc)) from exc
        mvf = _get(cfgs, "streaming", ("vad", "min_voiced_fraction"))
        if isinstance(mvf, bool) or not isinstance(mvf, (int, float)) or not math.isfinite(mvf) or not 0 < mvf <= 1:
            raise FeatureConfigError("streaming.yaml vad.min_voiced_fraction must be in (0, 1]")
        return cls(sr, win, hop, eg, vad, float(mvf))


def baseline_config(model: Mapping[str, Any]) -> BaselineConfig:
    """``BaselineConfig`` from model.yaml; refuses a null key and ``baselining.enabled`` other than true."""
    nulls = null_keys({"model": model}, BASELINE_KEYS)
    if nulls:
        raise FeatureConfigError(f"{', '.join(nulls)} must be set (currently null)")
    if (model.get("baselining") or {}).get("enabled") is not True:
        raise FeatureConfigError("model.yaml baselining.enabled must be true: the inference engine always "
                                 "baselines Branch B, so training must too")
    try:
        return BaselineConfig.from_model_yaml(model)
    except BaselineConfigError as exc:
        raise FeatureConfigError(str(exc)) from exc


def check_feature_names(names: Sequence[str]) -> None:
    """88 eGeMAPS v02 functionals (named columns present) followed by the two derived proxies."""
    names = tuple(names)
    absent = sorted(set(EGEMAPS_COLUMNS.values()) - set(names))
    if (len(names) != N_BRANCH_B_FEATURES or len(set(names)) != len(names) or names[-len(DERIVED):] != DERIVED
            or absent):
        raise FeatureProviderError(
            f"Branch B features must be the {N_FEATURES} eGeMAPS v02 functionals followed by {list(DERIVED)} "
            f"({N_BRANCH_B_FEATURES} names); got {len(names)} names, named columns absent: {absent}"
        )


def resolve_stats_path(value: str, root: str | Path) -> Path:
    """``baselining.population_stats_path`` relative to the repo root (absolute paths kept)."""
    p = Path(value)
    return p if p.is_absolute() else Path(root) / p


# ============================================================================ raw stage
class WindowFeatures:
    """One window -> (named eGeMAPS functionals + derived proxies, voiced flag). No baselining.

    Used by the baselined provider and by scripts/compute_population_stats.py (which must work
    before the population statistics exist).
    """

    def __init__(self, settings: FeatureSettings, *, backend_factory: BackendFactory = opensmile_backend,
                 vad: Vad | None = None) -> None:
        """Args:
            settings: Raw-stage settings.
            backend_factory: Picklable callable returning (backend, feature names), like
                ``features.egemaps.opensmile_backend``. Called once per process.
            vad: Any VAD callable (audio/vad.py ``Vad``). Default: the energy VAD from streaming.yaml,
                as ``engine_from_configs`` builds it.
        """
        self.settings = settings
        self._backend_factory = backend_factory
        self._vad: Vad = vad if vad is not None else EnergyVad(settings.vad)
        self._fn: Callable[[np.ndarray, int], Mapping[str, float]] | None = None
        self._pid: int | None = None

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_fn"] = None  # the openSMILE object is never pickled: each worker builds its own
        state["_pid"] = None
        return state

    def _feature_fn(self) -> Callable[[np.ndarray, int], Mapping[str, float]]:
        pid = os.getpid()
        if self._fn is None or self._pid != pid:
            backend, _ = self._backend_factory()
            self._fn = egemaps_feature_fn(backend)
            self._pid = pid
        return self._fn

    def real_samples(self, window: Any, mask: Any | None = None) -> np.ndarray:
        """The window's real samples (``mask`` True); the zero padding is dropped."""
        w = self.settings.window_samples
        x = np.asarray(window, dtype=np.float32)
        if x.shape != (w,):
            raise FeatureProviderError(f"window must have shape ({w},), got {x.shape}")
        if mask is None:
            return x
        m = np.asarray(mask)
        if m.shape != (w,) or m.dtype != np.bool_:
            raise FeatureProviderError(f"mask must be a bool array of shape ({w},)")
        return x[m]

    def voiced(self, x: np.ndarray) -> bool:
        """VAD over the real samples ``x`` (finite, non-empty), at vad.min_voiced_fraction."""
        vm = np.asarray(self._vad(x.copy(), self.settings.sample_rate_hz))
        if vm.shape != x.shape or vm.dtype != np.bool_:
            raise FeatureProviderError("VAD must return a bool mask with one entry per sample")
        return bool(vm.mean() >= self.settings.min_voiced_fraction)

    def named(self, window: Any, mask: Any | None = None) -> tuple[dict[str, float] | None, bool]:
        """(features by name, True) for a voiced window; (None, False) for silence or no usable audio."""
        x = self.real_samples(window, mask)
        if x.size == 0 or not np.all(np.isfinite(x)):
            return None, False
        if not self.voiced(x):
            return None, False
        feats = dict(self._feature_fn()(x.copy(), self.settings.sample_rate_hz))
        check_feature_names(tuple(feats))
        return feats, True


# ============================================================================ baselined provider
class BranchBProvider:
    """Window audio -> Branch B (z, missing, voiced), as the model receives it at inference."""

    needs_audio = True  # pipeline.py: pass the framed window audio and mask

    def __init__(self, features: WindowFeatures, baseline: BaselineConfig, population: PopulationStats) -> None:
        check_feature_names(population.feature_names)
        self.features = features
        self.baseline = baseline
        self.population = population

    @property
    def n_features(self) -> int:
        """F: baselined Branch B features (= model.yaml fusion.input_dim_b)."""
        return self.population.n_features

    @property
    def n_columns(self) -> int:
        """Width of the fusion model's Branch B vector: F deviations + F missing flags + 1 voiced flag."""
        return 2 * self.n_features + 1

    @classmethod
    def from_configs(cls, *, model: Mapping[str, Any], data: Mapping[str, Any], streaming: Mapping[str, Any],
                     root: str | Path = ".", backend_factory: BackendFactory = opensmile_backend,
                     vad: Vad | None = None) -> BranchBProvider:
        """Build from parsed configs; reads the population statistics under ``root``."""
        cfgs = {"model": model, "data": data, "streaming": streaming}
        nulls = null_keys(cfgs, FEATURE_KEYS, BASELINE_KEYS)
        if nulls:
            raise FeatureConfigError(f"{', '.join(nulls)} must be set (currently null)")
        settings = FeatureSettings.from_configs(model=model, data=data, streaming=streaming)
        bcfg = baseline_config(model)
        if abs(bcfg.frame_period_s * settings.sample_rate_hz - settings.hop_samples) > 1e-9:
            raise FeatureConfigError("baselining frame period must equal model.yaml window.hop_s")
        path = resolve_stats_path(str(bcfg.population_stats_path), root)
        if not path.is_file():
            raise PopulationStatsMissingError(
                f"population statistics not found ({STATS_PATH_KEY}): run {POPULATION_SCRIPT} first"
            )
        population = PopulationStats.load(path)
        check_feature_names(population.feature_names)
        dim = (model.get("fusion") or {}).get("input_dim_b")
        if dim is not None and dim != population.n_features:
            raise FeatureConfigError(f"model.yaml fusion.input_dim_b ({dim}) must equal the number of features in "
                                     f"the population statistics ({population.n_features})")
        return cls(WindowFeatures(settings, backend_factory=backend_factory, vad=vad), bcfg, population)

    def window(self, window: Any, mask: Any | None = None) -> tuple[np.ndarray, np.ndarray, bool]:
        """(z (F,), missing (F,), voiced) for ONE window of ``window_samples`` samples."""
        feats, voiced = self.features.named(window, mask)
        f = self.n_features
        if feats is None:
            return np.zeros(f), np.ones(f, dtype=bool), False
        names = self.population.feature_names
        absent = [n for n in names if n not in feats]
        if absent:
            raise FeatureProviderError(f"backend did not return population features {absent[:5]}")
        vec = np.array([float(feats[n]) for n in names], dtype=np.float64)  # as engine._update
        frame = CallBaseline(self.baseline, self.population).update(vec, True)  # fresh baseline per window
        return frame.z, frame.missing, voiced

    def vector(self, window: Any, mask: Any | None = None) -> np.ndarray:
        """The fusion model's Branch B input for one window: (2F + 1,) via ``fusion.branch_b_vector``."""
        z, missing, voiced = self.window(window, mask)
        v = branch_b_vector(torch.as_tensor(z, dtype=torch.float32).unsqueeze(0),
                            torch.as_tensor(missing).unsqueeze(0), torch.tensor([voiced]))
        return v[0].numpy()

    def __call__(self, clip: Mapping[str, Any], windows: Sequence[WindowSpec], *,
                 audio: np.ndarray, mask: np.ndarray) -> BranchB:
        """pipeline.py interface: framed windows (W, window) and their real-sample mask."""
        a, m = np.asarray(audio), np.asarray(mask)
        n, f = len(windows), self.n_features
        if a.shape != (n, self.features.settings.window_samples) or m.shape != a.shape:
            raise FeatureProviderError(f"audio and mask must have shape ({n}, {self.features.settings.window_samples})")
        z = np.zeros((n, f))
        missing = np.ones((n, f), dtype=bool)
        voiced = np.zeros(n, dtype=bool)
        for i in range(n):
            z[i], missing[i], voiced[i] = self.window(a[i], m[i])
        return BranchB(z=z, missing=missing, voiced=voiced)


@dataclass(frozen=True)
class ProviderFactory:
    """Picklable recipe for a :class:`BranchBProvider` (build one per DataLoader worker)."""

    model: dict[str, Any]
    data: dict[str, Any]
    streaming: dict[str, Any]
    root: str = "."
    backend_factory: BackendFactory = field(default=opensmile_backend)

    @classmethod
    def from_root(cls, root: str | Path, configs_dir: str | Path | None = None,
                  backend_factory: BackendFactory = opensmile_backend) -> ProviderFactory:
        cfgs = read_configs(configs_dir or Path(root) / "configs")
        return cls(cfgs["model"], cfgs["data"], cfgs["streaming"], str(root), backend_factory)

    def __call__(self) -> BranchBProvider:
        return BranchBProvider.from_configs(model=self.model, data=self.data, streaming=self.streaming,
                                            root=self.root, backend_factory=self.backend_factory)
