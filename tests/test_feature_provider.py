"""Training Branch B feature provider and the population-statistics script, on SYNTHETIC audio.

Fake configs (TEST VALUES ONLY; never the human's values), fake split CSVs and a fake metadata
table in temporary folders. Nothing under data/ is read. A fake openSMILE backend keeps the tests
fast and hand-checkable; a few tests use the real openSMILE package on synthetic tones.

Fake backend (per call, x = the samples it receives):
    loudness_sma3_amean            = RMS(x)
    jitterLocal_sma3nz_amean       = RMS(x) if RMS(x) < 0.12 else NaN   (a feature that can be missing)
    VoicedSegmentsPerSec = 2.0, MeanVoicedSegmentLengthSec = 0.25    -> speech-rate proxy 2.0, pause proxy 0.5
    fake_functional_00             = 1.0 (constant -> std 0)
    fake_functional_01             = len(x) / SR  (shows how many samples were analysed)
    every other functional i       = RMS(x) * (i + 1)
"""

from __future__ import annotations

import builtins
import io
import json
import math
import os
import pickle
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import pytest
import yaml

from vaani.audio.vad import EnergyVad, EnergyVadConfig
from vaani.features.baseline import BaselineConfig, PopulationStats
from vaani.features.egemaps import EGEMAPS_COLUMNS, N_FEATURES, PAUSE_RATIO_PROXY, SPEECH_RATE_PROXY
from vaani.models.fusion import FusionConfig
from vaani.streaming.aggregation import TurnConfig
from vaani.streaming.engine import StreamingConfig, StreamingEngine, egemaps_feature_fn
from vaani.streaming.scoring import Scores
from vaani.training.feature_provider import (
    BranchBProvider,
    FeatureConfigError,
    FeatureProviderError,
    FeatureSettings,
    PopulationStatsMissingError,
    ProviderFactory,
    WindowFeatures,
)
from vaani.training.pipeline import frame, window_specs

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
SCRIPT = ROOT / "scripts" / "compute_population_stats.py"
SR = 16000
W = 3 * SR

LOUD = EGEMAPS_COLUMNS["loudness"]
JITTER = EGEMAPS_COLUMNS["jitter"]
FILLER = tuple(f"fake_functional_{i:02d}" for i in range(N_FEATURES - len(EGEMAPS_COLUMNS)))
NAMES88 = tuple(EGEMAPS_COLUMNS.values()) + FILLER
NAMES90 = NAMES88 + (SPEECH_RATE_PROXY, PAUSE_RATIO_PROXY)
F = len(NAMES90)

BUILDS: list[int] = []  # pid of every fake backend construction
SEEN: list[int] = []  # number of samples each fake backend call received


def fake_backend_factory() -> tuple[Callable[[np.ndarray, int], dict[str, float]], list[str]]:
    BUILDS.append(os.getpid())

    def run(x: np.ndarray, sr: int) -> dict[str, float]:
        x64 = np.asarray(x, dtype=np.float64)
        SEEN.append(x64.size)
        rms = math.sqrt(float(np.mean(x64 * x64)))
        out = {n: rms * (i + 1) for i, n in enumerate(NAMES88)}
        out[LOUD] = rms
        out[JITTER] = rms if rms < 0.12 else math.nan
        out[EGEMAPS_COLUMNS["voiced_segments_per_sec"]] = 2.0
        out[EGEMAPS_COLUMNS["mean_voiced_segment_s"]] = 0.25
        out["fake_functional_00"] = 1.0
        out["fake_functional_01"] = x64.size / sr
        return out

    return run, list(NAMES88)


@pytest.fixture(autouse=True)
def _reset() -> None:
    BUILDS.clear()
    SEEN.clear()


# ============================================================================ signals and configs
def tone(seconds: float = 3.0, amp: float = 0.1, hz: float = 200.0) -> np.ndarray:
    return (amp * np.sin(2 * np.pi * hz * np.arange(int(seconds * SR)) / SR)).astype(np.float32)


def noise(seconds: float = 3.0, amp: float = 0.1, seed: int = 0) -> np.ndarray:
    return (amp * np.random.default_rng(seed).standard_normal(int(seconds * SR))).astype(np.float32)


def configs(**overrides: Any) -> dict[str, dict[str, Any]]:
    """TEST VALUES ONLY (not the human's values). Override with file__block__key=value."""
    cfg: dict[str, dict[str, Any]] = {
        "model": {
            "window": {"length_s": 3, "hop_s": 1},
            "egemaps": {"feature_set": "eGeMAPSv02", "feature_level": "functionals"},
            "baselining": {"enabled": True, "warmup_voiced_s": 4, "min_voiced_s": 2, "ema_alpha": 0.5,
                           "min_std_ratio": 0.5, "clip_z": 3, "apply_to": "egemaps_only",
                           "population_stats_path": "data/processed/pop_test.json"},
            "fusion": {"input_dim_b": F},
        },
        "data": {"audio": {"sample_rate_hz": SR}, "paths": {"raw_dir": "data/raw"},
                 "datasets": {"crema_d": {"enabled": True, "root": "CREMA-D"}, "ravdess": {"enabled": None}}},
        "streaming": {"vad": {"method": "energy", "frame_s": 0.02, "threshold_dbfs": -40.0,
                              "min_voiced_fraction": 0.5}},
    }
    for k, v in overrides.items():
        *parents, last = k.split("__")
        node: Any = cfg
        for p in parents:
            node = node[p]
        node[last] = v
    return cfg


def population(names: tuple[str, ...] = NAMES90) -> PopulationStats:
    d = len(names)
    return PopulationStats(names, mean=np.full(d, 0.05), std=np.full(d, 0.02), n_frames=10)


def raw_features(**overrides: Any) -> WindowFeatures:
    return WindowFeatures(FeatureSettings.from_configs(**configs(**overrides)), backend_factory=fake_backend_factory)


def provider(pop: PopulationStats | None = None, factory: Callable[[], Any] = fake_backend_factory) -> BranchBProvider:
    c = configs()
    return BranchBProvider(WindowFeatures(FeatureSettings.from_configs(**c), backend_factory=factory),
                           BaselineConfig.from_model_yaml(c["model"]), pop or population())


# ============================================================================ the vector
@pytest.mark.parametrize("signal", ["tone", "noise", "silence"])
def test_vector_length_and_finite(signal: str) -> None:
    x = {"tone": tone(), "noise": noise(), "silence": np.zeros(W, np.float32)}[signal]
    p = provider()
    v = p.vector(x)
    # F = 88 functionals + 2 derived proxies = 90; vector = 90 z + 90 missing + 1 voiced = 181
    assert p.n_features == F == 90
    assert p.n_columns == 181 == FusionConfig(input_dim_a=4, input_dim_b=F, proj_dim_a=2, proj_dim_b=2,
                                              hidden_dim=2, dropout=0.0, num_states=7, seed=0).branch_b_in_dim
    assert v.shape == (181,) and np.all(np.isfinite(v))


def test_vector_layout_is_z_then_missing_then_voiced() -> None:
    p = provider()
    x = noise(amp=0.5)  # RMS 0.5 >= 0.12 -> jitter NaN -> missing for that feature only
    z, missing, voiced = p.window(x)
    v = p.vector(x)
    j = NAMES90.index(JITTER)
    assert voiced and missing.tolist() == [n == JITTER for n in NAMES90]
    assert v[j] == 0.0 and v[F + j] == 1.0 and v[-1] == 1.0
    assert np.allclose(v[:F], z.astype(np.float32)) and np.array_equal(v[F:2 * F], missing.astype(np.float32))


def test_single_window_uses_population_fallback_hand_values() -> None:
    # tone amp 0.1 -> RMS 0.1/sqrt(2) = 0.0707107; population mean 0.05, std 0.02, clip_z 3
    # loudness z = (0.0707107 - 0.05) / 0.02 = 1.035534 ; speech-rate proxy 2.0 -> (2 - 0.05)/0.02 = 97.5 -> clip 3
    z, missing, voiced = provider().window(tone())
    assert voiced and not missing.any()
    assert z[NAMES90.index(LOUD)] == pytest.approx((0.1 / math.sqrt(2) - 0.05) / 0.02, abs=1e-5)
    assert z[NAMES90.index(SPEECH_RATE_PROXY)] == 3.0


# ============================================================================ silence, padding, no usable audio
@pytest.mark.parametrize("signal", ["zeros", "quiet_noise"])
def test_silence_gives_missing_and_zeros(signal: str) -> None:
    x = np.zeros(W, np.float32) if signal == "zeros" else noise(amp=0.001)  # -60 dBFS < -40 dBFS threshold
    z, missing, voiced = provider().window(x)
    assert not voiced and missing.all() and np.all(z == 0.0)
    assert SEEN == []  # openSMILE never called on silence


def test_fully_padded_window_gives_missing() -> None:
    z, missing, voiced = provider().window(np.zeros(W, np.float32), np.zeros(W, dtype=bool))
    assert not voiced and missing.all() and np.all(z == 0.0) and SEEN == []


def test_non_finite_window_gives_missing_not_an_error() -> None:
    x = tone()
    x[100] = np.nan
    z, missing, voiced = provider().window(x)
    assert not voiced and missing.all() and np.all(z == 0.0)


def test_partly_padded_window_analyses_real_samples_only() -> None:
    # 1 s of tone + 2 s of zero padding: openSMILE must see 16000 samples, not 48000,
    # so loudness = RMS of the tone (0.0707), not diluted by the padding (0.0408).
    x = np.zeros(W, np.float32)
    x[:SR] = tone(1.0)
    m = np.zeros(W, dtype=bool)
    m[:SR] = True
    p = provider()
    z, missing, voiced = p.window(x, m)
    assert voiced and SEEN == [SR]
    assert z[NAMES90.index("fake_functional_01")] == pytest.approx(3.0)  # (1.0 - 0.05)/0.02 = 47.5 -> clip 3
    assert z[NAMES90.index(LOUD)] == pytest.approx((0.1 / math.sqrt(2) - 0.05) / 0.02, abs=1e-5)


def test_pipeline_interface_with_padded_tail() -> None:
    # 4.5 s clip -> windows [0,3), [1,4), [2,4.5) padded (2.5 s real), as the pipeline frames it
    audio = tone(4.5)
    specs = window_specs(audio.size, W, SR, SR)
    w, m = frame(audio, specs, W)
    out = provider()({"clip_id": "fake:1"}, specs, audio=w, mask=m)
    assert out.z.shape == out.missing.shape == (3, F) and out.voiced.tolist() == [True] * 3
    assert SEEN == [W, W, int(2.5 * SR)]
    assert BranchBProvider.needs_audio is True


def test_bad_window_shapes_are_refused() -> None:
    p = provider()
    with pytest.raises(FeatureProviderError, match="shape"):
        p.window(tone(2.0))
    with pytest.raises(FeatureProviderError, match="mask"):
        p.window(tone(), np.ones(W, dtype=np.int8))


# ============================================================================ determinism, workers
def test_repeated_calls_and_fresh_provider_give_identical_output() -> None:
    x = noise(seed=3)
    p = provider()
    a, b = p.vector(x), p.vector(x)
    c = provider().vector(x)
    assert np.array_equal(a, b) and np.array_equal(a, c)


def test_one_backend_per_process_and_pickling() -> None:
    p = provider()
    for _ in range(3):
        p.vector(tone())
    assert BUILDS == [os.getpid()]  # built once, lazily
    q = pickle.loads(pickle.dumps(p))  # what a DataLoader worker receives
    assert q.features._fn is None  # the backend is never pickled
    assert np.array_equal(q.vector(tone()), p.vector(tone()))
    assert len(BUILDS) == 2  # the copy built its own


def test_factory_is_picklable_and_builds_from_config(tmp_path: Path) -> None:
    c = configs()
    population().save(tmp_path / "data" / "processed" / "pop_test.json")
    f = ProviderFactory(c["model"], c["data"], c["streaming"], str(tmp_path), fake_backend_factory)
    g = pickle.loads(pickle.dumps(f))
    assert np.array_equal(f().vector(tone()), g().vector(tone()))


# ============================================================================ same as inference
class RecordingModel:
    state_names = ("calm", "sad")

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def score(self, audio: np.ndarray, sr: int, z: np.ndarray, missing: np.ndarray, voiced: bool) -> Scores:
        self.calls.append({"z": z.copy(), "missing": missing.copy(), "voiced": voiced})
        return Scores(arousal=0.0, valence=0.0, state_probs={"calm": 0.9, "sad": 0.1}, distress_prob=0.1)


def safety_test_cfg() -> dict[str, Any]:
    """TEST safety config (test values only; the real file is human-owned)."""
    return {
        "allowed_actions": {"NORMAL": None, "CAUTION": None, "DISTRESS_LATCH": None, "HANDOFF": None},
        "thresholds": {"caution_enter": 0.5, "distress_latch": 0.8, "min_confidence": 0.3},
        "handoff": {"delay_s": 2},
        "caution_relax": {"enabled": True, "below_prob": 0.3, "hold_s": 0},
        "action_policy": {"restructure_states": ["sad"], "restructure_min_prob": 0.6},
        "smoothing": {"method": "none", "window_s": None, "ema_alpha": None},
        "audio_quality": {"clipping_ratio_max": 0.01, "dropout_max_s": 0.5, "min_rms": 0.01},
        "reason_codes": {"top_k": 2, "min_abs_z": 1.0, "features": {LOUD: "loudness"}},
        "audit_log": {"enabled": False, "dir": None},
    }


def inference_first_window(x: np.ndarray, pop: PopulationStats, backend: Callable[..., Any]) -> dict[str, Any]:
    c = configs()
    model = RecordingModel()
    engine = StreamingEngine(
        StreamingConfig(sample_rate_hz=SR, window_s=3, hop_s=1, min_voiced_fraction=0.5, clip_level=0.99,
                        confidence="max_state_prob", turns=TurnConfig(gap_s=2, aggregation="mean")),
        safety_test_cfg(), BaselineConfig.from_model_yaml(c["model"]), pop, egemaps_feature_fn(backend),
        model, EnergyVad(EnergyVadConfig.from_streaming_yaml(c["streaming"])),
    )
    updates = engine.push(x)
    assert len(updates) == 1 and updates[0].scored, updates[0].failure_detail
    return model.calls[0]


@pytest.mark.parametrize("signal", ["tone", "loud_noise"])
def test_provider_equals_inference_path_fake_backend(signal: str) -> None:
    x = tone() if signal == "tone" else noise(amp=0.3, seed=5)  # loud noise -> a missing (NaN) feature
    pop = PopulationStats(NAMES90, mean=np.linspace(0.0, 1.0, F), std=np.linspace(0.01, 0.5, F), n_frames=7)
    ref = inference_first_window(x.copy(), pop, fake_backend_factory()[0])
    z, missing, voiced = provider(pop).window(x)
    assert voiced is ref["voiced"] is True
    assert np.array_equal(missing, ref["missing"]) and np.array_equal(z, ref["z"])


def test_provider_equals_inference_path_real_opensmile() -> None:
    pytest.importorskip("opensmile")
    from vaani.features.egemaps import opensmile_backend

    backend, names = opensmile_backend()
    full = tuple(names) + (SPEECH_RATE_PROXY, PAUSE_RATIO_PROXY)
    pop = PopulationStats(full, mean=np.zeros(len(full)), std=np.ones(len(full)), n_frames=3)
    x = tone(amp=0.3) + noise(amp=0.01, seed=1)
    ref = inference_first_window(x.copy(), pop, backend)
    z, missing, voiced = provider(pop, factory=opensmile_backend).window(x)
    assert voiced and np.array_equal(missing, ref["missing"]) and np.array_equal(z, ref["z"])


@pytest.mark.parametrize("signal", ["tone", "noise", "silence"])
def test_real_opensmile_vector_is_finite_with_181_columns(signal: str) -> None:
    pytest.importorskip("opensmile")
    from vaani.features.egemaps import opensmile_backend

    _, names = opensmile_backend()
    full = tuple(names) + (SPEECH_RATE_PROXY, PAUSE_RATIO_PROXY)
    pop = PopulationStats(full, mean=np.zeros(len(full)), std=np.ones(len(full)), n_frames=3)
    x = {"tone": tone(amp=0.3), "noise": noise(), "silence": np.zeros(W, np.float32)}[signal]
    v = provider(pop, factory=opensmile_backend).vector(x)
    assert v.shape == (181,) and np.all(np.isfinite(v))


# ============================================================================ config and statistics file
@pytest.mark.parametrize("key", ["streaming__vad__threshold_dbfs", "streaming__vad__min_voiced_fraction",
                                 "streaming__vad__method", "data__audio__sample_rate_hz", "model__window__hop_s",
                                 "model__baselining__clip_z", "model__baselining__population_stats_path"])
def test_null_config_key_is_named(key: str, tmp_path: Path) -> None:
    file, *rest = key.split("__")
    with pytest.raises(FeatureConfigError, match=rf"{file}\.yaml {'.'.join(rest)} must be set"):
        BranchBProvider.from_configs(**configs(**{key: None}), root=tmp_path, backend_factory=fake_backend_factory)


def test_missing_statistics_file_names_the_script(tmp_path: Path) -> None:
    with pytest.raises(PopulationStatsMissingError, match=r"run scripts/compute_population_stats\.py first"):
        BranchBProvider.from_configs(**configs(), root=tmp_path, backend_factory=fake_backend_factory)


def test_statistics_must_match_branch_b_and_input_dim(tmp_path: Path) -> None:
    PopulationStats(("a", "b"), np.zeros(2), np.ones(2), 1).save(tmp_path / "data" / "processed" / "pop_test.json")
    with pytest.raises(FeatureProviderError, match="eGeMAPS"):
        BranchBProvider.from_configs(**configs(), root=tmp_path, backend_factory=fake_backend_factory)
    population().save(tmp_path / "data" / "processed" / "pop_test.json")
    with pytest.raises(FeatureConfigError, match="fusion.input_dim_b"):
        BranchBProvider.from_configs(**configs(model__fusion__input_dim_b=88), root=tmp_path,
                                     backend_factory=fake_backend_factory)
    with pytest.raises(FeatureConfigError, match="baselining.enabled"):
        BranchBProvider.from_configs(**configs(model__baselining__enabled=False), root=tmp_path,
                                     backend_factory=fake_backend_factory)
    ok = BranchBProvider.from_configs(**configs(), root=tmp_path, backend_factory=fake_backend_factory)
    assert ok.n_columns == 181


# ============================================================================ population statistics script
def load_script() -> Any:
    """The script as a regular module (registered in sys.modules, so worker processes can import it)."""
    import importlib

    if str(SCRIPT.parent) not in sys.path:
        sys.path.insert(0, str(SCRIPT.parent))
    return importlib.import_module("compute_population_stats")


# clip -> (speaker, partition, amplitude, seconds); amplitude 0 = digital silence
CLIPS = {
    "cremad:1001_a": ("cremad:1001", "train", 0.1, 3.0),
    "cremad:1001_b": ("cremad:1001", "train", 0.2, 4.5),  # 3 windows, last one padded (2.5 s real)
    "cremad:1002_a": ("cremad:1002", "train", 0.0, 3.0),  # silence: not voiced
    "cremad:1002_b": ("cremad:1002", "train", 0.1, 3.0),
    "cremad:1003_a": ("cremad:1003", "val", 0.5, 3.0),
    "cremad:1004_a": ("cremad:1004", "test", 0.7, 3.0),
}


def fake_repo(tmp_path: Path, **overrides: Any) -> Path:
    root = tmp_path / "repo"
    (root / "configs").mkdir(parents=True)
    for name, cfg in configs(**overrides).items():
        (root / "configs" / f"{name}.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    # TEST VALUE: one worker (in-process) for these script tests; parallel runs: test_population_stats_script.py
    (root / "configs" / "train.yaml").write_text(yaml.safe_dump({"num_workers": 1}), encoding="utf-8")
    splits = root / "data" / "splits"
    splits.mkdir(parents=True)
    for part in ("train", "val", "test"):
        rows = [(c, s) for c, (s, p, _, _) in CLIPS.items() if p == part]
        pd.DataFrame(rows, columns=["clip_id", "speaker_id"]).to_csv(splits / f"{part}_crema_d.csv", index=False)
    pd.DataFrame({"clip_id": ["cremad:9999_x"], "reason": ["fake"]}).to_csv(splits / "excluded.csv", index=False)
    (root / "data" / "processed").mkdir(parents=True)
    pd.DataFrame([{"clip_id": c, "path": f"AudioWAV/{c.split(':')[1]}.wav", "dataset": "crema_d", "speaker_id": s}
                  for c, (s, _, _, _) in CLIPS.items()]).to_csv(root / "data" / "processed" / "metadata_labelled.csv",
                                                                index=False)
    return root


class Waves:
    def __init__(self) -> None:
        self.clips: list[str] = []

    def __call__(self, row: dict[str, Any]) -> np.ndarray:
        self.clips.append(row["clip_id"])
        _, _, amp, sec = CLIPS[row["clip_id"]]
        return tone(sec, amp) if amp else np.zeros(int(sec * SR), np.float32)


def run(root: Path, *args: str, waves: Waves | None = None) -> tuple[int, list[str]]:
    lines: list[str] = []
    code = load_script().main(list(args), out=lines.append, root=root, waveforms=waves or Waves(),
                              backend_factory=fake_backend_factory)
    return code, lines


@pytest.fixture
def opened(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Every file path opened through Python's open (pandas and pathlib use it)."""
    seen: list[str] = []
    real_open = builtins.open

    def spy(file: Any, *a: Any, **k: Any) -> Any:
        seen.append(str(file))
        return real_open(file, *a, **k)

    monkeypatch.setattr(builtins, "open", spy)
    monkeypatch.setattr(io, "open", spy)
    return seen


def test_population_stats_use_train_rows_only(tmp_path: Path, opened: list[str]) -> None:
    root = fake_repo(tmp_path)
    opened.clear()  # fake_repo itself wrote the val/test files
    waves = Waves()
    code, lines = run(root, waves=waves)
    assert code == 0, lines
    names = [Path(p).name for p in opened]
    assert "train_crema_d.csv" in names  # the spy really sees pandas' file opens
    assert not [n for n in names if n.startswith(("val_", "test_", "crosscorpus_", "excluded"))], names
    assert sorted(set(waves.clips)) == sorted(c for c, v in CLIPS.items() if v[1] == "train")
    stats = PopulationStats.load(root / "data" / "processed" / "pop_test.json")
    # voiced train windows: 1001_a (RMS .1/sqrt2), 1001_b x3 (RMS .2/sqrt2, last one on its 2.5 s of real samples),
    # 1002_b (RMS .1/sqrt2); the silent clip 1002_a is not voiced. 6 windows read, 5 used.
    loud = np.array([0.1, 0.2, 0.2, 0.2, 0.1]) / math.sqrt(2)
    i = stats.feature_names.index(LOUD)
    assert stats.n_frames == 5 and stats.feature_names == NAMES90
    assert stats.mean[i] == pytest.approx(loud.mean(), abs=1e-6)  # 0.16/sqrt2 = 0.113137
    assert stats.std[i] == pytest.approx(loud.std(), abs=1e-6)
    j = stats.feature_names.index(JITTER)  # NaN on the 0.1414-RMS windows -> mean over the two finite ones
    assert stats.mean[j] == pytest.approx(0.1 / math.sqrt(2), abs=1e-6)
    assert "windows read: 6; voiced windows used: 5; not voiced or no usable audio: 1" in lines
    # constant over the voiced windows: fake_functional_00, the two voiced-segment columns and both derived
    # proxies (fake values 2.0 / 0.25 / 0.5), and jitter (its two finite values are equal)
    low = [ln for ln in lines if ln.startswith("features with std below the baselining divisor floor (1e-08): ")]
    assert len(low) == 1 and set(low[0].split(": ", 1)[1].split(", ")) == {
        "fake_functional_00", JITTER, EGEMAPS_COLUMNS["voiced_segments_per_sec"],
        EGEMAPS_COLUMNS["mean_voiced_segment_s"], SPEECH_RATE_PROXY, PAUSE_RATIO_PROXY}
    sha = [ln for ln in lines if "sha256" in ln][0].split()[-1]
    import hashlib
    assert sha == hashlib.sha256((root / "data" / "processed" / "pop_test.json").read_bytes()).hexdigest()


def test_summary_has_no_paths(tmp_path: Path) -> None:
    root = fake_repo(tmp_path)
    code, lines = run(root)
    text = "\n".join(lines)
    assert code == 0
    assert str(tmp_path) not in text and "\\" not in text and "/" not in text and ".json" not in text


@pytest.mark.parametrize("key,name", [
    ("streaming__vad__threshold_dbfs", "streaming.yaml vad.threshold_dbfs"),
    ("streaming__vad__min_voiced_fraction", "streaming.yaml vad.min_voiced_fraction"),
    ("model__baselining__population_stats_path", "model.yaml baselining.population_stats_path"),
    ("data__audio__sample_rate_hz", "data.yaml audio.sample_rate_hz"),
    ("model__window__hop_s", "model.yaml window.hop_s"),
])
def test_null_config_key_exits_2_naming_it(tmp_path: Path, key: str, name: str) -> None:
    root = fake_repo(tmp_path, **{key: None})
    code, lines = run(root)
    assert code == 2 and name in lines[-1] and "must be set" in lines[-1]
    assert not (root / "data" / "processed" / "pop_test.json").exists()


def test_refuses_to_overwrite_without_force(tmp_path: Path) -> None:
    root = fake_repo(tmp_path)
    target = root / "data" / "processed" / "pop_test.json"
    target.write_text("old", encoding="utf-8")
    waves = Waves()
    code, lines = run(root, waves=waves)
    assert code == 2 and "--force" in lines[-1] and target.read_text(encoding="utf-8") == "old"
    assert waves.clips == []  # refused before any audio is read
    code, lines = run(root, "--force")
    assert code == 0 and json.loads(target.read_text(encoding="utf-8"))["split"] == "train"


@pytest.mark.parametrize("value", ["data/other/pop.json", "results/pop.json", "data/processed/sub/pop.json",
                                   "data/processed/pop.txt", "data/processed/../pop.json", "pop.json"])
def test_refuses_any_output_other_than_data_processed_json(tmp_path: Path, value: str) -> None:
    root = fake_repo(tmp_path, model__baselining__population_stats_path=value)
    before = sorted(p for p in root.rglob("*") if p.is_file())
    code, lines = run(root)
    assert code == 2 and "data/processed/" in lines[-1]
    assert sorted(p for p in root.rglob("*") if p.is_file()) == before


def test_refuses_an_absolute_path_outside_the_repo(tmp_path: Path) -> None:
    outside = tmp_path / "elsewhere" / "pop.json"
    root = fake_repo(tmp_path, model__baselining__population_stats_path=str(outside))
    code, _ = run(root)
    assert code == 2 and not outside.exists()


def test_benchmark_needs_no_statistics_and_writes_nothing(tmp_path: Path, opened: list[str]) -> None:
    # population_stats_path null and no telephony.yaml at all: --benchmark still runs
    root = fake_repo(tmp_path, model__baselining__population_stats_path=None)
    opened.clear()
    before = sorted(p for p in root.rglob("*") if p.is_file())
    code, lines = run(root, "--benchmark", "4")
    assert code == 0, lines
    assert any(ln.startswith("ms per window: median ") and ", p95 " in ln for ln in lines)
    assert "benchmark: 4 clean train windows (4 voiced)" in lines[-2]  # 1001_a, then 1001_b x3
    assert sorted(p for p in root.rglob("*") if p.is_file()) == before
    assert not [p for p in opened if Path(p).name.startswith(("val_", "test_", "telephony"))]
    code, lines = run(root, "--benchmark", "50")
    assert code == 0 and "only 6 train windows available (asked for 50)" in lines


def test_benchmark_needs_a_positive_n(tmp_path: Path) -> None:
    code, lines = run(fake_repo(tmp_path), "--benchmark", "0")
    assert code == 2 and "positive" in lines[-1]


def test_missing_split_file_and_inconsistent_rows(tmp_path: Path) -> None:
    root = fake_repo(tmp_path)
    (root / "data" / "splits" / "train_crema_d.csv").unlink()
    code, lines = run(root)
    assert code == 2 and "make_splits" in lines[-1]
    root2 = fake_repo(tmp_path / "b")
    pd.DataFrame([("cremad:1001_a", "cremad:7777")], columns=["clip_id", "speaker_id"]).to_csv(
        root2 / "data" / "splits" / "train_crema_d.csv", index=False)
    code, lines = run(root2)
    assert code == 1 and "speaker_id differs" in lines[-1]


def test_no_voiced_window_writes_nothing(tmp_path: Path) -> None:
    root = fake_repo(tmp_path, streaming__vad__threshold_dbfs=0.0)  # nothing reaches 0 dBFS
    code, lines = run(root)
    assert code == 1 and "no voiced window" in lines[-1]
    assert not (root / "data" / "processed" / "pop_test.json").exists()


# ============================================================================ isolation
def test_no_inference_module_imports_the_training_provider() -> None:
    code = r"""
import importlib, pkgutil, sys
sys.path.insert(0, sys.argv[1])
import vaani.safety, vaani.streaming, vaani.audio
mods = ["vaani.models.fusion", "vaani.models.heads", "vaani.models.wavlm_branch",
        "vaani.features.baseline", "vaani.features.egemaps"]
for pkg in (vaani.safety, vaani.streaming, vaani.audio):
    mods += [m.name for m in pkgutil.walk_packages(pkg.__path__, pkg.__name__ + ".")]
for m in mods:
    importlib.import_module(m)
print("ENGINE", "vaani.streaming.engine" in sys.modules, "BAD", [m for m in sys.modules if "feature_provider" in m])
"""
    r = subprocess.run([sys.executable, "-c", code, str(SRC)], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "ENGINE True BAD []" in r.stdout
    for d in ("streaming", "safety", "audio", "features", "models"):
        for path in (SRC / "vaani" / d).glob("*.py"):
            assert "feature_provider" not in path.read_text(encoding="utf-8"), path.name
