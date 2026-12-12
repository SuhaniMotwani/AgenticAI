"""Tests for src/vaani/features/egemaps.py and scripts/extract_features.py.

Most tests use a FAKE backend (88 synthetic feature columns) so they run without opensmile.
The real-opensmile test on a synthetic signal is skipped if opensmile is not installed.
"""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path
from types import ModuleType
from typing import Any, Mapping

import numpy as np
import pandas as pd
import pytest
import yaml

from vaani.features.egemaps import (
    EGEMAPS_COLUMNS,
    N_FEATURES,
    NAMED_OUTPUTS,
    PAUSE_RATIO_PROXY,
    SPEECH_RATE_PROXY,
    EgemapsConfig,
    EgemapsConfigError,
    EgemapsError,
    EgemapsExtractor,
    named_features,
    window_bounds,
)

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
CFG = EgemapsConfig(window_s=3, hop_s=1)
FILLER: list[str] = [f"fake_feature_{i}" for i in range(N_FEATURES - len(EGEMAPS_COLUMNS))]


def fake_backend(rate: float = 2.0, mean_len: float = 0.3) -> Any:
    """88 columns: the named eGeMAPS columns + fillers; f0_mean encodes the window length."""

    def run(x: np.ndarray, sr: int) -> Mapping[str, float]:
        feats = {name: 0.0 for name in FILLER}
        feats.update({col: 1.0 for col in EGEMAPS_COLUMNS.values()})
        feats[EGEMAPS_COLUMNS["f0_mean"]] = x.size / sr
        feats[EGEMAPS_COLUMNS["voiced_segments_per_sec"]] = rate
        feats[EGEMAPS_COLUMNS["mean_voiced_segment_s"]] = mean_len
        return feats

    return run


# --- windowing ------------------------------------------------------------------------


def test_windows_3s_hop_1s() -> None:
    assert window_bounds(5 * 16000, 16000, 3, 1) == [(0, 48000, False), (16000, 64000, False), (32000, 80000, False)]


def test_exact_window_and_short_clip() -> None:
    assert window_bounds(48000, 16000, 3, 1) == [(0, 48000, False)]
    assert window_bounds(32000, 16000, 3, 1) == [(0, 32000, True)]  # 2 s clip -> one partial window


def test_trailing_remainder_not_covered() -> None:
    # 4.5 s: full windows start at 0 and 1 s; 2 s would end at 5 s > 4.5 s
    assert [s for s, _, _ in window_bounds(72000, 16000, 3, 1)] == [0, 16000]


@pytest.mark.parametrize("args", [(0, 16000, 3, 1), (100, 0, 3, 1), (100, 16000, 0, 1), (100, 16000, 3, 0)])
def test_window_bounds_rejects_bad_args(args: tuple) -> None:
    with pytest.raises(EgemapsError):
        window_bounds(*args)


# --- extraction with a fake backend ---------------------------------------------------


def test_extract_table_shape_and_columns() -> None:
    df = EgemapsExtractor(CFG, fake_backend()).extract(np.zeros(5 * 16000), 16000)
    assert len(df) == 3
    assert list(df.columns[:4]) == ["window_index", "start_s", "end_s", "partial"]
    assert len(df.columns) == 4 + N_FEATURES + 2
    assert df["start_s"].tolist() == [0.0, 1.0, 2.0] and df["end_s"].tolist() == [3.0, 4.0, 5.0]
    assert df[EGEMAPS_COLUMNS["f0_mean"]].tolist() == [3.0, 3.0, 3.0]  # each window is 3 s long


def test_short_clip_is_one_partial_window() -> None:
    df = EgemapsExtractor(CFG, fake_backend()).extract(np.zeros(16000), 16000)
    assert len(df) == 1 and bool(df["partial"].iloc[0]) and df["end_s"].iloc[0] == 1.0


@pytest.mark.parametrize(
    ("rate", "mean_len", "pause"),
    [(2.0, 0.3, 0.4),  # voiced fraction 0.6 -> pause ratio 0.4
     (4.0, 0.5, 0.0),  # 2.0 clipped to 1 -> 0
     (0.0, 0.0, 1.0)],  # no voiced segments -> all pause
)
def test_derived_proxies(rate: float, mean_len: float, pause: float) -> None:
    row = EgemapsExtractor(CFG, fake_backend(rate, mean_len)).extract(np.zeros(48000), 16000).iloc[0]
    assert row[PAUSE_RATIO_PROXY] == pytest.approx(pause)
    assert row[SPEECH_RATE_PROXY] == pytest.approx(rate)


def test_named_access() -> None:
    row = EgemapsExtractor(CFG, fake_backend()).extract(np.zeros(48000), 16000).iloc[0]
    named = named_features(row)
    assert tuple(named) == NAMED_OUTPUTS
    assert named["f0_mean"] == 3.0 and named["pause_ratio_proxy"] == pytest.approx(0.4)


def test_backend_missing_named_column_fails_loudly() -> None:
    def bad(x: np.ndarray, sr: int) -> Mapping[str, float]:
        return {f"x{i}": 0.0 for i in range(N_FEATURES)}

    with pytest.raises(EgemapsError, match="missing named columns"):
        EgemapsExtractor(CFG, bad).extract(np.zeros(48000), 16000)


def test_backend_wrong_feature_count_fails() -> None:
    def short(x: np.ndarray, sr: int) -> Mapping[str, float]:
        return {col: 0.0 for col in EGEMAPS_COLUMNS.values()}

    with pytest.raises(EgemapsError, match="expected 88"):
        EgemapsExtractor(CFG, short).extract(np.zeros(48000), 16000)


@pytest.mark.parametrize("bad", [np.zeros((2, 48000)), np.array([]), np.array([0.0, np.nan])])
def test_invalid_audio_raises(bad: np.ndarray) -> None:
    with pytest.raises(EgemapsError):
        EgemapsExtractor(CFG, fake_backend()).extract(bad, 16000)


# --- config -----------------------------------------------------------------------------


def test_config_from_model_yaml() -> None:
    cfg = EgemapsConfig.from_model_yaml(
        {"window": {"length_s": 3, "hop_s": 1}, "egemaps": {"feature_set": "eGeMAPSv02", "feature_level": "functionals"}}
    )
    assert (cfg.window_s, cfg.hop_s) == (3, 1)


@pytest.mark.parametrize(
    "raw",
    [
        {"window": {"length_s": 3, "hop_s": 1}, "egemaps": {"feature_set": None, "feature_level": "functionals"}},
        {"window": {"length_s": 3, "hop_s": 1}, "egemaps": {"feature_set": "ComParE_2016", "feature_level": "functionals"}},
        {"window": {"length_s": 3, "hop_s": 1}, "egemaps": {"feature_set": "eGeMAPSv02", "feature_level": "lld"}},
        {"window": {"length_s": None, "hop_s": 1}, "egemaps": {"feature_set": "eGeMAPSv02", "feature_level": "functionals"}},
        {"window": {"length_s": -3, "hop_s": 1}, "egemaps": {"feature_set": "eGeMAPSv02", "feature_level": "functionals"}},
    ],
)
def test_config_refuses_bad_values(raw: dict) -> None:
    with pytest.raises(EgemapsConfigError):
        EgemapsConfig.from_model_yaml(raw)


def test_live_model_config_loads_filled_values() -> None:
    """The filled configs/model.yaml loads, with the window taken from its `window` block."""
    raw = yaml.safe_load((REPO_ROOT / "configs" / "model.yaml").read_text(encoding="utf-8"))
    cfg = EgemapsConfig.from_model_yaml(raw)
    assert (cfg.window_s, cfg.hop_s) == (raw["window"]["length_s"], raw["window"]["hop_s"])


@pytest.mark.parametrize("block,key", [("egemaps", "feature_set"), ("egemaps", "feature_level"),
                                       ("window", "length_s"), ("window", "hop_s")])
def test_live_model_config_copy_refuses_null(block: str, key: str) -> None:
    """Null-refusal tested on an IN-MEMORY copy of the real model.yaml (the file is not touched)."""
    raw = yaml.safe_load((REPO_ROOT / "configs" / "model.yaml").read_text(encoding="utf-8"))
    raw[block][key] = None
    with pytest.raises(EgemapsConfigError, match=key):
        EgemapsConfig.from_model_yaml(raw)


# --- real opensmile on a synthetic signal (skipped if opensmile is missing) ---------------


def test_real_opensmile_on_synthetic_voice_like_signal() -> None:
    pytest.importorskip("opensmile")
    sr = 16000
    t = np.arange(4 * sr) / sr
    f0 = 200.0 * (1 + 0.02 * np.sin(2 * np.pi * 5 * t))  # 200 Hz with 5 Hz vibrato
    phase = 2 * np.pi * np.cumsum(f0) / sr
    voice = sum(np.sin(k * phase) / k for k in range(1, 15))  # harmonic-rich, voice-like
    x = 0.3 * voice / np.max(np.abs(voice)) + 0.001 * np.random.default_rng(0).standard_normal(t.size)
    df = EgemapsExtractor(CFG).extract(x, sr)
    assert len(df) == 2  # 4 s -> windows at 0 s and 1 s
    named = named_features(df.iloc[0])
    assert all(math.isfinite(v) for v in named.values())
    # 200 Hz in semitones above 27.5 Hz: 12*log2(200/27.5) = 34.3
    assert named["f0_mean"] == pytest.approx(12 * math.log2(200 / 27.5), abs=3.0)


# --- script ---------------------------------------------------------------------------


def _load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("extract_features", REPO_ROOT / "scripts" / "extract_features.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["extract_features"] = module
    spec.loader.exec_module(module)
    return module


script = _load_script()


@pytest.mark.parametrize("name", ["CREMA-D", "../x", "", "a b"])
def test_script_rejects_bad_dataset_name(name: str) -> None:
    with pytest.raises(SystemExit):
        script.check_dataset_name(name)


def test_script_refuses_output_outside_data(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        script.resolve_output_dir(tmp_path, REPO_ROOT, False)
    assert script.resolve_output_dir(Path("data/processed"), REPO_ROOT, False) == (REPO_ROOT / "data/processed").resolve()


def test_script_run_and_parquet_roundtrip(tmp_path: Path) -> None:
    pytest.importorskip("pyarrow")
    in_dir = tmp_path / "in"
    for rel in ("s1/a.wav", "s1/short.wav", "s2/stereo.wav"):
        (in_dir / rel).parent.mkdir(parents=True, exist_ok=True)
        (in_dir / rel).write_bytes(b"")

    def fake_read(path: Path) -> tuple[np.ndarray, int]:
        if path.name == "stereo.wav":
            return np.zeros((48000, 2)), 16000
        return np.zeros(16000 if path.name == "short.wav" else 5 * 16000), 16000

    inputs = sorted(in_dir.rglob("*.wav"))
    table, errors = script.run(EgemapsExtractor(CFG, fake_backend()), inputs, in_dir, channel=None, read_fn=fake_read)
    assert table["clip_id"].value_counts().to_dict() == {"s1/a.wav": 3, "s1/short.wav": 1}
    assert [e["clip_id"] for e in errors] == ["s2/stereo.wav"]
    out = tmp_path / "egemaps_test.parquet"
    table.to_parquet(out, index=False)
    pd.testing.assert_frame_equal(pd.read_parquet(out), table)
