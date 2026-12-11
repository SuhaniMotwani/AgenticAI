"""Tests for src/vaani/features/baseline.py (within-call baselining).

Synthetic numbers only. Expected values are worked out by hand in the comments.

Test config (TEST VALUES ONLY; the real ones are null in configs/model.yaml):
    frame_period_s = 1  -> one voiced frame = 1 s of voiced speech
    warmup_voiced_s = 4 -> exact running mean/var for the first 4 voiced frames, then EMA
    min_voiced_s = 2    -> fewer than 2 voiced frames -> population fallback
    ema_alpha = 0.25, min_std_ratio = 0.01, clip_z = 10
Population (pretend training split): f0 mean 150, std 30; jitter mean 0.02, std 0.01.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from vaani.features import baseline as bl
from vaani.features.baseline import (
    SOURCE_CALL,
    SOURCE_MIXED,
    SOURCE_POPULATION,
    BaselineConfig,
    BaselineConfigError,
    CallBaseline,
    PopulationStats,
    PopulationStatsError,
    baseline_batch,
)

REPO = Path(__file__).resolve().parents[1]
MODEL_YAML = REPO / "configs" / "model.yaml"


def cfg(**overrides: Any) -> BaselineConfig:
    kw: dict[str, Any] = dict(
        frame_period_s=1.0, warmup_voiced_s=4.0, min_voiced_s=2.0,
        ema_alpha=0.25, min_std_ratio=0.01, clip_z=10.0,
    )
    kw.update(overrides)
    return BaselineConfig(**kw)


POP1 = PopulationStats(("f0",), np.array([150.0]), np.array([30.0]), n_frames=100)
POP2 = PopulationStats(("f0", "jitter"), np.array([150.0, 0.02]), np.array([30.0, 0.01]), n_frames=100)


def run(values: list[float], voiced: list[bool] | None = None, pop: PopulationStats = POP1, **c: Any):
    """Stream a 1-feature sequence; return (baseline, list of FrameResult)."""
    b = CallBaseline(cfg(**c), pop)
    voiced = voiced or [True] * len(values)
    return b, [b.update([v], vo) for v, vo in zip(values, voiced)]


# ======================================================================== core behaviour
def test_constant_baseline_gives_zero_deviation_with_hand_values() -> None:
    # f0 = 99, 101, 99, 101, then 100
    # frame 1: no call data (n=0 < 2)       -> population: (99-150)/30   = -1.7
    # frame 2: n=1 < 2                       -> population: (101-150)/30  = -1.633333
    # frame 3: n=2, mean 100, var ((1+1)/2)=1 -> call: (99-100)/1        = -1.0
    # frame 4: n=3, {99,101,99}: mean 299/3, pop var 8/9 -> std sqrt(8)/3 = 0.942809
    #          z = (101 - 99.666667)/0.942809 = (4/3)/(sqrt(8)/3) = 4/sqrt(8) = sqrt(2)
    # frame 5: n=4, mean 100, var 1          -> call: (100-100)/1        = 0
    b, r = run([99, 101, 99, 101, 100])
    z = [x.z[0] for x in r]
    assert z == pytest.approx([-1.7, -49 / 30, -1.0, np.sqrt(2), 0.0], abs=1e-12)
    assert [x.source for x in r] == [SOURCE_POPULATION, SOURCE_POPULATION, SOURCE_CALL, SOURCE_CALL, SOURCE_CALL]


def test_pitch_shift_gives_positive_deviation() -> None:
    # Same warm-up (mean 100, std 1), then f0 = 103 -> z = (103-100)/1 = +3
    _, r = run([99, 101, 99, 101, 103])
    assert r[-1].z[0] == pytest.approx(3.0)
    assert r[-1].source == SOURCE_CALL


def test_deviation_uses_only_earlier_frames() -> None:
    # The first frame has no earlier call data, so it can only be compared with the population.
    _, r = run([99])
    assert r[0].z[0] == pytest.approx(-1.7)  # (99-150)/30
    assert r[0].fallback.tolist() == [True]


# ======================================================================== fallback
def test_fallback_when_too_little_voiced_speech() -> None:
    # Only frame 1 is voiced -> n=1 < min 2 for every later frame -> population throughout.
    # last frame: (100-150)/30 = -5/3
    b, r = run([99, 101, 99, 101, 100], voiced=[True, False, False, False, False])
    assert all(x.source == SOURCE_POPULATION for x in r)
    assert r[-1].z[0] == pytest.approx(-5 / 3)
    assert b.voiced_seconds.tolist() == [1.0]


def test_fallback_when_call_variance_too_low() -> None:
    # Five identical frames: plenty of voiced speech, but call std 0 < 0.01 * 30 = 0.3
    # -> unreliable -> population: (100-150)/30 = -5/3 on every frame.
    b, r = run([100, 100, 100, 100, 100])
    assert b.voiced_seconds.tolist() == [5.0]
    assert all(x.source == SOURCE_POPULATION for x in r)
    assert r[-1].z[0] == pytest.approx(-5 / 3)


def test_variance_threshold_is_relative_to_population_std() -> None:
    # Values 99.9, 100.1 -> call std 0.1. Threshold 0.01*30 = 0.3 -> fallback.
    # With min_std_ratio 0.001 the threshold is 0.03 -> call baseline: (100.1-100)/0.1 = 1.
    _, r = run([99.9, 100.1, 100.1])
    assert r[-1].source == SOURCE_POPULATION
    _, r = run([99.9, 100.1, 100.1], min_std_ratio=0.001)
    assert r[-1].source == SOURCE_CALL
    assert r[-1].z[0] == pytest.approx(1.0)


def test_mixed_source_reported_per_feature() -> None:
    # f0 varies (reliable), jitter constant 0.02 (call std 0 < 0.01*0.01) -> jitter falls back.
    b = CallBaseline(cfg(), POP2)
    for f0 in (99, 101, 99):
        r = b.update([f0, 0.02], True)
    assert r.source == SOURCE_MIXED
    assert r.fallback.tolist() == [False, True]


# ======================================================================== EMA and freeze
def test_ema_is_slow_after_warmup() -> None:
    # Warm-up 99,101,99,101 -> mean 100, var 1. Then a step to 110 for 2 s:
    # frame 5: z = (110-100)/1 = 10; EMA: mean 100 + 0.25*10 = 102.5
    #          var 0.75*(1 + 0.25*10^2) = 0.75*26 = 19.5
    # frame 6: delta 110-102.5 = 7.5; mean 102.5 + 0.25*7.5 = 104.375
    #          var 0.75*(19.5 + 0.25*56.25) = 0.75*33.5625 = 25.171875
    # After 2 s the mean has moved 4.375 of the 10-unit step: only partly.
    b, r = run([99, 101, 99, 101, 110, 110])
    assert r[4].z[0] == pytest.approx(10.0)
    assert b.mean[0] == pytest.approx(104.375)
    assert b.std[0] ** 2 == pytest.approx(25.171875)
    assert 100 < b.mean[0] < 110


def test_frozen_baseline_does_not_move() -> None:
    b, _ = run([99, 101, 99, 101])  # mean 100, std 1, 4 voiced s
    b.freeze()
    rs = [b.update([110], True) for _ in range(3)]
    assert b.mean.tolist() == [100.0] and b.std.tolist() == [1.0]
    assert b.voiced_seconds.tolist() == [4.0]
    assert [r.z[0] for r in rs] == [10.0, 10.0, 10.0]  # (110-100)/1, still produced
    assert all(r.frozen and not r.updated.any() for r in rs)
    b.unfreeze()
    b.update([110], True)
    assert b.mean[0] == pytest.approx(102.5)  # EMA resumes: 100 + 0.25*10


def test_freeze_during_warmup_blocks_accumulation() -> None:
    b = CallBaseline(cfg(), POP1)
    b.freeze()
    for v in (99, 101, 99):
        assert b.update([v], True).source == SOURCE_POPULATION
    assert b.voiced_seconds.tolist() == [0.0]


# ======================================================================== VAD and NaN policy
def test_unvoiced_frames_never_update() -> None:
    # A 500 Hz outlier on an UNVOICED frame must not enter the statistics.
    b, r = run([99, 101, 500, 99, 101], voiced=[True, True, False, True, True])
    assert b.mean[0] == pytest.approx(100.0)  # mean of 99,101,99,101
    assert not r[2].updated.any()
    assert r[2].z[0] == pytest.approx(10.0)  # (500-100)/1 = 400 -> clipped to 10


def test_nan_policy_impute_zero_flag_missing_no_update() -> None:
    # jitter: 0.02, NaN, 0.04, inf -> only 0.02 and 0.04 update: mean 0.03, pop var 0.0001, std 0.01
    # NaN/inf frames: z = 0.0 (imputed at the baseline) and missing=True.
    # frame 5 jitter 0.05: n=2 >= 2, std 0.01 >= 0.01*0.01 -> call: (0.05-0.03)/0.01 = 2.0
    b = CallBaseline(cfg(), POP2)
    rows = [[99, 0.02], [101, np.nan], [99, 0.04], [101, np.inf], [100, 0.05]]
    r = [b.update(x, True) for x in rows]
    assert r[1].missing.tolist() == [False, True] and r[1].z[1] == 0.0
    assert r[3].missing.tolist() == [False, True] and r[3].z[1] == 0.0
    assert r[1].updated.tolist() == [True, False]
    assert b.voiced_seconds.tolist() == [5.0, 3.0]  # f0 every frame; jitter 0.02, 0.04, 0.05
    assert r[4].z[1] == pytest.approx(2.0)
    assert r[4].z[0] == pytest.approx(0.0)  # f0 100 vs mean 100
    assert all(np.isfinite(x.z).all() for x in r)


def test_all_nan_voiced_frame_changes_nothing() -> None:
    b = CallBaseline(cfg(), POP2)
    r = b.update([np.nan, np.nan], True)
    assert r.missing.all() and (r.z == 0).all() and not r.updated.any()
    assert b.voiced_seconds.tolist() == [0.0, 0.0]


# ======================================================================== causality / batch
def _random_call(seed: int, t: int = 60, d: int = 5) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = rng.normal(0, 1, (t, d)) * np.array([20, 0.01, 3, 1, 5]) + np.array([150, 0.02, 60, 0, 10])
    x[rng.random((t, d)) < 0.1] = np.nan
    voiced = rng.random(t) < 0.7
    frozen = np.zeros(t, dtype=bool)
    frozen[30:40] = True
    return x, voiced, frozen


POP5 = PopulationStats(tuple(f"f{i}" for i in range(5)), np.array([150, 0.02, 60, 0, 10.0]),
                       np.array([30, 0.01, 4, 1, 6.0]), n_frames=1000)


def test_batch_equals_streaming() -> None:
    x, voiced, frozen = _random_call(0)
    c = cfg(min_std_ratio=0.1)
    batch = baseline_batch(x, voiced, c, POP5, frozen=frozen)
    b = CallBaseline(c, POP5)
    for i in range(len(x)):
        b.freeze() if frozen[i] else b.unfreeze()
        r = b.update(x[i], bool(voiced[i]))
        np.testing.assert_allclose(r.z, batch.z[i], rtol=0, atol=1e-12)
        assert r.fallback.tolist() == batch.fallback[i].tolist()
        assert r.missing.tolist() == batch.missing[i].tolist()
        assert r.source == batch.source[i]
    assert set(batch.source) <= {SOURCE_CALL, SOURCE_POPULATION, SOURCE_MIXED}


@pytest.mark.parametrize("cut", [1, 10, 25, 59])
def test_future_frames_never_change_earlier_outputs(cut: int) -> None:
    x, voiced, frozen = _random_call(1)
    a = baseline_batch(x, voiced, cfg(), POP5, frozen=frozen)
    x2, v2 = x.copy(), voiced.copy()
    rng = np.random.default_rng(99)
    x2[cut:] = rng.normal(500, 300, x2[cut:].shape)  # wildly different future
    v2[cut:] = ~v2[cut:]
    b = baseline_batch(x2, v2, cfg(), POP5, frozen=frozen)
    np.testing.assert_array_equal(a.z[:cut], b.z[:cut])
    np.testing.assert_array_equal(a.fallback[:cut], b.fallback[:cut])
    assert list(a.source[:cut]) == list(b.source[:cut])


def test_interleaved_calls_are_isolated() -> None:
    xa, va, _ = _random_call(2)
    xb, vb, _ = _random_call(3)
    alone_a = baseline_batch(xa, va, cfg(), POP5)
    alone_b = baseline_batch(xb, vb, cfg(), POP5)
    call_a, call_b = CallBaseline(cfg(), POP5), CallBaseline(cfg(), POP5)
    call_b.freeze()  # freezing one call must not freeze the other
    for i in range(len(xa)):
        ra = call_a.update(xa[i], bool(va[i]))
        rb = call_b.update(xb[i], bool(vb[i]))
        np.testing.assert_array_equal(ra.z, alone_a.z[i])
        assert rb.frozen and not ra.frozen
    assert call_b.voiced_seconds.tolist() == [0.0] * 5
    assert not np.array_equal(alone_b.z, baseline_batch(xb, vb, cfg(), POP5, frozen=np.ones(60, bool)).z)


# ======================================================================== speaker offset
def test_speaker_offset_invariance_after_baseline_window() -> None:
    # Speaker B = speaker A with f0 shifted +80 Hz (e.g. a different voice). Running mean
    # and EMA mean shift by exactly +80, (co)variances are unchanged, so after the
    # baseline window z_B == z_A:  ((x+80) - (m+80)) / s = (x - m) / s.
    rng = np.random.default_rng(7)
    a = np.column_stack([120 + rng.normal(0, 8, 40), 0.02 + rng.normal(0, 0.005, 40)])
    b = a + np.array([80.0, 0.0])
    voiced = np.ones(40, dtype=bool)
    za = baseline_batch(a, voiced, cfg(), POP2)
    zb = baseline_batch(b, voiced, cfg(), POP2)
    after = np.flatnonzero((za.source == SOURCE_CALL) & (zb.source == SOURCE_CALL))
    assert after.min() == 2  # min_voiced_s = 2 frames; reliable from frame index 2
    np.testing.assert_allclose(zb.z[after], za.z[after], atol=1e-9)
    # Before the window both fall back to the population, which is NOT offset-invariant:
    # z_B - z_A = 80/30 = 2.666667 on f0 (documented limitation of the fallback).
    np.testing.assert_allclose(zb.z[:2, 0] - za.z[:2, 0], [80 / 30] * 2, atol=1e-12)


# ======================================================================== numerical guards
def test_huge_value_clipped_and_overflowing_update_dropped() -> None:
    b, _ = run([99, 101, 99, 101])
    r = b.update([1e300], True)
    # (1e300 - 100)/1 -> clipped to +10. EMA var would be 0.75*(1+0.25*1e600) = inf -> update dropped.
    assert r.z[0] == 10.0 and not r.updated.any()
    assert b.mean.tolist() == [100.0] and b.std.tolist() == [1.0]


def test_zero_population_std_cannot_divide_by_zero() -> None:
    pop = PopulationStats(("f",), np.array([1.0]), np.array([0.0]), n_frames=1)
    b = CallBaseline(cfg(), pop)
    assert b.update([1.0], True).z[0] == 0.0  # (1-1)/max(0, 1e-8) = 0
    assert b.update([2.0], True).z[0] == 10.0  # 1/1e-8 -> clipped


def test_output_always_finite_on_garbage() -> None:
    rng = np.random.default_rng(5)
    specials = np.array([np.nan, np.inf, -np.inf, 1e308, -1e308, 0.0, 1e-300])
    b = CallBaseline(cfg(clip_z=3.0), POP5)
    for _ in range(500):
        x = np.where(rng.random(5) < 0.5, rng.choice(specials, 5), rng.normal(0, 1e3, 5))
        r = b.update(x, bool(rng.random() < 0.8))
        assert np.isfinite(r.z).all() and (np.abs(r.z) <= 3.0).all()
    assert np.isfinite(b.mean).all() and np.isfinite(b.std).all()


# ======================================================================== dimensions
@pytest.mark.parametrize("d", [1, 3, 88])
def test_dimension_agnostic(d: int) -> None:
    pop = PopulationStats(tuple(f"feat_{i}" for i in range(d)), np.zeros(d), np.ones(d), n_frames=10)
    x = np.random.default_rng(d).normal(0, 1, (12, d))
    out = baseline_batch(x, np.ones(12, dtype=bool), cfg(), pop)
    assert out.z.shape == out.fallback.shape == out.missing.shape == (12, d)
    assert out.source.shape == (12,)


def test_input_validation() -> None:
    b = CallBaseline(cfg(), POP2)
    with pytest.raises(ValueError, match="shape"):
        b.update([1.0], True)
    with pytest.raises(TypeError, match="voiced"):
        b.update([1.0, 2.0], 1)
    with pytest.raises(TypeError, match="voiced"):
        baseline_batch(np.zeros((3, 2)), np.array([1, 0, 1]), cfg(), POP2)
    with pytest.raises(ValueError, match="shape"):
        baseline_batch(np.zeros((3, 3)), np.ones(3, bool), cfg(), POP2)
    with pytest.raises(PopulationStatsError, match="feature_names"):
        CallBaseline(cfg(), POP2, feature_names=["jitter", "f0"])


# ======================================================================== population stats
def test_population_compute_nan_aware_hand_values() -> None:
    # col a: 1, 3, NaN -> mean 2, pop std 1;  col b: 2, 2, 2 -> mean 2, std 0
    p = PopulationStats.compute([[1, 2], [3, 2], [np.nan, 2]], ["a", "b"], split="train")
    assert p.mean.tolist() == [2.0, 2.0] and p.std.tolist() == [1.0, 0.0]
    assert p.n_frames == 3


@pytest.mark.parametrize("split", ["val", "validation", "test", "dev", ""])
def test_population_refuses_non_training_split(split: str, tmp_path: Path) -> None:
    with pytest.raises(PopulationStatsError, match="split"):
        PopulationStats.compute([[1.0]], ["a"], split=split)
    f = tmp_path / "pop.json"
    f.write_text(json.dumps({"format": bl.POPULATION_FORMAT, "split": split, "n_frames": 1,
                             "feature_names": ["a"], "mean": [0.0], "std": [1.0]}), encoding="utf-8")
    with pytest.raises(PopulationStatsError, match="train"):
        PopulationStats.load(f)


def test_population_round_trip_and_from_config(tmp_path: Path) -> None:
    path = POP2.save(tmp_path / "pop.json")
    loaded = PopulationStats.load(path)
    assert loaded.feature_names == POP2.feature_names
    assert loaded.mean.tolist() == POP2.mean.tolist() and loaded.std.tolist() == POP2.std.tolist()
    b = CallBaseline.from_config(cfg(population_stats_path=str(path)), feature_names=["f0", "jitter"])
    assert b.update([180.0, 0.02], True).z.tolist() == pytest.approx([1.0, 0.0])  # (180-150)/30


@pytest.mark.parametrize(
    "blob,match",
    [
        ({"format": "other"}, "not a"),
        ({"feature_names": ["a"], "mean": [np.nan], "std": [1.0]}, "finite"),
        ({"feature_names": ["a"], "mean": [0.0], "std": [-1.0]}, "std >= 0"),
        ({"feature_names": ["a", "a"], "mean": [0, 0], "std": [1, 1]}, "unique"),
        ({"feature_names": ["a"], "mean": [0.0, 1.0], "std": [1.0]}, "one value"),
    ],
)
def test_population_file_validation(blob: dict[str, Any], match: str, tmp_path: Path) -> None:
    full = {"format": bl.POPULATION_FORMAT, "split": "train", "n_frames": 1, **blob}
    f = tmp_path / "p.json"
    f.write_text(json.dumps(full), encoding="utf-8")
    with pytest.raises(PopulationStatsError, match=match):
        PopulationStats.load(f)


def test_population_missing_file(tmp_path: Path) -> None:
    with pytest.raises(PopulationStatsError, match="cannot read"):
        PopulationStats.load(tmp_path / "nope.json")


# ======================================================================== config
def test_model_yaml_baselining_keys() -> None:
    m = yaml.safe_load(MODEL_YAML.read_text(encoding="utf-8"))
    b = m["baselining"]
    assert b["warmup_voiced_s"] == 10  # spec: first ~10 s
    for k in ("ema_alpha", "min_voiced_s", "min_std_ratio", "clip_z", "population_stats_path"):
        assert k in b
    if any(b[k] is None for k in ("ema_alpha", "min_voiced_s", "min_std_ratio", "clip_z", "population_stats_path")):
        with pytest.raises(BaselineConfigError, match="must be set"):
            BaselineConfig.from_model_yaml(m)


def test_config_from_yaml_dict_and_frames() -> None:
    c = BaselineConfig.from_model_yaml({
        "window": {"hop_s": 1},
        "baselining": {"warmup_voiced_s": 10, "min_voiced_s": 3, "ema_alpha": 0.1,
                       "min_std_ratio": 0.05, "clip_z": 6, "population_stats_path": "data/x.json"},
    })
    assert (c.warmup_frames, c.min_frames) == (10, 3)
    # 10 s at a 0.5 s period = 20 frames; 2.5 s at 1 s = 3 frames (rounded up)
    assert cfg(frame_period_s=0.5, warmup_voiced_s=10).warmup_frames == 20
    assert cfg(min_voiced_s=2.5).min_frames == 3


@pytest.mark.parametrize(
    "overrides,match",
    [
        ({"ema_alpha": 0.0}, "ema_alpha"),
        ({"ema_alpha": 1.5}, "ema_alpha"),
        ({"ema_alpha": True}, "ema_alpha"),
        ({"min_std_ratio": -0.1}, "min_std_ratio"),
        ({"clip_z": 0}, "clip_z"),
        ({"warmup_voiced_s": float("nan")}, "warmup_voiced_s"),
        ({"min_voiced_s": -1}, "min_voiced_s"),
        ({"frame_period_s": 0}, "frame_period_s"),
        ({"population_stats_path": ""}, "population_stats_path"),
    ],
)
def test_invalid_config(overrides: dict[str, Any], match: str) -> None:
    with pytest.raises(BaselineConfigError, match=match):
        cfg(**overrides)


# ======================================================================== isolation from safety / training / text
def test_module_imports_nothing_from_safety_training_or_text() -> None:
    tree = ast.parse(Path(bl.__file__).read_text(encoding="utf-8"))
    mods: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            mods.append(node.module or "")
    forbidden = ("safety", "training", "adversar", "contrastive", "whisper", "transformers", "torch")
    assert not [m for m in mods for f in forbidden if f in m.lower()], mods
    assert set(mods) <= {"__future__", "json", "math", "dataclasses", "pathlib", "typing", "numpy"}
