"""Pure parts of the streaming engine (P5.3): smoothing, turns, VAD, ring buffer, quality, scores.

All numbers are worked out by hand in the comments. Synthetic data only.
"""

from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from vaani.audio.vad import EnergyVad, EnergyVadConfig, VadConfigError
from vaani.streaming.aggregation import (
    AggregationConfigError,
    SmoothingConfig,
    SmoothingState,
    TurnConfig,
    TurnPoint,
    TurnState,
    aggregate_turns,
    close_turn,
    smooth_step,
    turn_step,
)
from vaani.streaming.engine import (
    AudioQualityConfig,
    RingBuffer,
    StreamingConfig,
    StreamingConfigError,
    audio_quality_problems,
)
from vaani.streaming.scoring import OnnxScoringModel, ScoreError, Scores, check_scores, confidence_of

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"


def _yaml(name: str) -> dict[str, Any]:
    return yaml.safe_load((CONFIGS / name).read_text(encoding="utf-8"))


# ============================================================================ smoothing
def _run_smoothing(cfg: SmoothingConfig, points: list[tuple[float, float]]) -> list[float]:
    state, out = SmoothingState(), []
    for t, p in points:
        state, s = smooth_step(state, t, p, cfg)
        out.append(s)
    return out


def test_smoothing_none_is_identity() -> None:
    assert _run_smoothing(SmoothingConfig("none"), [(1, 0.2), (2, 0.9)]) == [0.2, 0.9]


def test_smoothing_ema_hand_values() -> None:
    # alpha 0.5: s1 = 0.2; s2 = 0.5*0.6 + 0.5*0.2 = 0.4; s3 = 0.5*1.0 + 0.5*0.4 = 0.7
    out = _run_smoothing(SmoothingConfig("ema", ema_alpha=0.5), [(3, 0.2), (4, 0.6), (5, 1.0)])
    assert out == pytest.approx([0.2, 0.4, 0.7])


def test_smoothing_moving_average_hand_values() -> None:
    # window 2 s keeps t_i > t - 2:
    # t=3: {0.2} -> 0.2 ; t=4: {0.2, 0.6} -> 0.4 ; t=5: {0.6, 1.0} -> 0.8 ; t=7: {0.4} -> 0.4
    out = _run_smoothing(SmoothingConfig("moving_average", window_s=2),
                         [(3, 0.2), (4, 0.6), (5, 1.0), (7, 0.4)])
    assert out == pytest.approx([0.2, 0.4, 0.8, 0.4])


def test_smoothing_is_pure() -> None:
    cfg = SmoothingConfig("ema", ema_alpha=0.5)
    s0 = SmoothingState()
    s1, _ = smooth_step(s0, 1, 0.4, cfg)
    smooth_step(s1, 2, 1.0, cfg)
    assert s0 == SmoothingState() and s1.last == 0.4


@pytest.mark.parametrize("p", [math.nan, math.inf, -0.1, 1.1, None, True])
def test_smoothing_rejects_bad_probability(p: Any) -> None:
    with pytest.raises(ValueError):
        smooth_step(SmoothingState(), 1.0, p, SmoothingConfig("none"))


@pytest.mark.parametrize("kw", [
    dict(method="median"), dict(method="ema"), dict(method="ema", ema_alpha=0.0),
    dict(method="ema", ema_alpha=1.5), dict(method="moving_average"), dict(method="moving_average", window_s=-1),
])
def test_smoothing_config_validation(kw: dict[str, Any]) -> None:
    with pytest.raises(AggregationConfigError):
        SmoothingConfig(**kw)


def test_smoothing_config_from_real_safety_yaml_refuses_null() -> None:
    """Null-refusal tested on an IN-MEMORY copy of the real safety.yaml (the file is not touched)."""
    cfg = copy.deepcopy(_yaml("safety.yaml"))
    cfg["smoothing"]["method"] = None
    with pytest.raises(AggregationConfigError, match="smoothing.method"):
        SmoothingConfig.from_safety_yaml(cfg)


# ============================================================================ turns
P = TurnPoint
SP = lambda a, b: {"a": a, "b": b}  # noqa: E731

TURN_POINTS = [
    P(1, True, False, 0.2, SP(0.8, 0.2)),
    P(2, True, False, 0.4, SP(0.6, 0.4)),
    P(3, False, False),                     # borrower silent 1 s (< gap 2): turn stays open
    P(4, True, False),                      # speech, unscored
    P(5, False, True),                      # agent turn -> closes turn 0
    P(6, True, True, 0.9, SP(0.1, 0.9)),    # overlap: borrower speech opens turn 1
    P(7, False, False),                     # silent 1 s
    P(8, False, False),                     # silent 2 s >= gap -> closes turn 1
    P(9, True, False, 0.5, SP(0.5, 0.5)),   # opens turn 2; closed at end of call
]


def test_turns_mean_hand_values() -> None:
    turns = aggregate_turns(TURN_POINTS, TurnConfig(gap_s=2, aggregation="mean"))
    assert [(t.index, t.start_s, t.end_s, t.n_speech_points, t.n_scored) for t in turns] == [
        (0, 1, 4, 3, 2), (1, 6, 6, 1, 1), (2, 9, 9, 1, 1)]
    # turn 0: mean(0.2, 0.4) = 0.3 ; a: mean(0.8, 0.6) = 0.7 ; b: mean(0.2, 0.4) = 0.3
    assert turns[0].distress_prob == pytest.approx(0.3)
    assert turns[0].state_probs == pytest.approx({"a": 0.7, "b": 0.3})
    assert turns[1].distress_prob == pytest.approx(0.9)
    assert turns[2].distress_prob == pytest.approx(0.5)


def test_turns_max_hand_values() -> None:
    turns = aggregate_turns(TURN_POINTS, TurnConfig(gap_s=2, aggregation="max"))
    # turn 0: max(0.2, 0.4) = 0.4 ; a: max(0.8, 0.6) = 0.8 ; b: max(0.2, 0.4) = 0.4
    assert turns[0].distress_prob == pytest.approx(0.4)
    assert turns[0].state_probs == pytest.approx({"a": 0.8, "b": 0.4})


def test_turn_closed_by_the_point_that_ends_it() -> None:
    cfg = TurnConfig(gap_s=2, aggregation="mean")
    state, closed_at = TurnState(), []
    for p in TURN_POINTS:
        state, closed = turn_step(state, p, cfg)
        if closed is not None:
            closed_at.append((p.t_s, closed.index))
    assert closed_at == [(5, 0), (8, 1)]
    state, last = close_turn(state, cfg)
    assert last is not None and last.index == 2 and not state.open


def test_gap_shorter_than_threshold_keeps_turn_open() -> None:
    # silences of 1 s with gap 2 s never close the turn; mono (agent always False)
    pts = [P(1, True, False, 0.1, SP(1, 0)), P(2, False, False), P(3, True, False, 0.3, SP(1, 0)),
           P(4, False, False), P(5, True, False, 0.5, SP(1, 0))]
    turns = aggregate_turns(pts, TurnConfig(gap_s=2, aggregation="mean"))
    assert len(turns) == 1 and turns[0].n_speech_points == 3
    assert turns[0].distress_prob == pytest.approx(0.3)  # (0.1 + 0.3 + 0.5) / 3


def test_turn_with_no_scored_point_has_no_probabilities() -> None:
    turns = aggregate_turns([P(1, True, False), P(2, True, False)], TurnConfig(gap_s=1, aggregation="mean"))
    assert turns[0].n_scored == 0 and turns[0].distress_prob is None and turns[0].state_probs is None


def test_no_speech_no_turns() -> None:
    assert aggregate_turns([P(1, False, True), P(2, False, False)], TurnConfig(gap_s=1, aggregation="mean")) == []


@pytest.mark.parametrize("point", [
    P(1, 1, False),                                  # not a bool
    P(1, True, False, 0.5, None),                    # scored without state probs
    P(1, True, False, None, SP(0.5, 0.5)),
    P(1, True, False, math.nan, SP(0.5, 0.5)),
    P(1, True, False, 0.5, SP(1.5, 0.0)),
    P(math.inf, True, False),
])
def test_turn_step_rejects_bad_points(point: TurnPoint) -> None:
    with pytest.raises((TypeError, ValueError)):
        turn_step(TurnState(), point, TurnConfig(gap_s=1, aggregation="mean"))


def test_turn_step_rejects_time_going_back() -> None:
    cfg = TurnConfig(gap_s=1, aggregation="mean")
    state, _ = turn_step(TurnState(), P(5, True, False), cfg)
    with pytest.raises(ValueError):
        turn_step(state, P(4, True, False), cfg)


@pytest.mark.parametrize("kw", [dict(gap_s=0, aggregation="mean"), dict(gap_s=1, aggregation="median"),
                                dict(gap_s=math.nan, aggregation="mean"), dict(gap_s=True, aggregation="mean")])
def test_turn_config_validation(kw: dict[str, Any]) -> None:
    with pytest.raises(AggregationConfigError):
        TurnConfig(**kw)


def _nulled(name: str, block: str, key: str) -> dict[str, Any]:
    """IN-MEMORY copy of a real config with one key set to null (the file is not touched)."""
    cfg = copy.deepcopy(_yaml(name))
    assert key in cfg[block]
    cfg[block][key] = None
    return cfg


@pytest.mark.parametrize("key", ["gap_s", "aggregation"])
def test_turn_config_from_real_streaming_yaml_refuses_null(key: str) -> None:
    with pytest.raises(AggregationConfigError, match=rf"streaming\.yaml: turns\.{key} must be set"):
        TurnConfig.from_streaming_yaml(_nulled("streaming.yaml", "turns", key))


def test_turn_config_from_real_streaming_yaml_loads() -> None:
    t = _yaml("streaming.yaml")["turns"]
    assert TurnConfig.from_streaming_yaml(_yaml("streaming.yaml")) == TurnConfig(gap_s=t["gap_s"],
                                                                                 aggregation=t["aggregation"])


# ============================================================================ VAD
def test_energy_vad_hand_values() -> None:
    # sr 10, frame 0.5 s = 5 samples, threshold -20 dBFS.
    # frame 0: 0.2 -> 20*log10(0.2) = -13.98 dB -> speech
    # frame 1: 0.05 -> -26.02 dB -> not speech
    # frame 2 (partial, 3 samples): 0.15 -> -16.48 dB -> speech
    x = np.array([0.2] * 5 + [0.05] * 5 + [0.15] * 3, dtype=np.float32)
    mask = EnergyVad(EnergyVadConfig(frame_s=0.5, threshold_dbfs=-20))(x, 10)
    assert mask.tolist() == [True] * 5 + [False] * 5 + [True] * 3


def test_energy_vad_digital_silence_and_bad_input() -> None:
    vad = EnergyVad(EnergyVadConfig(frame_s=0.5, threshold_dbfs=-60))
    assert not vad(np.zeros(10, dtype=np.float32), 10).any()  # -240 dBFS
    with pytest.raises(ValueError):
        vad(np.array([0.1, np.nan], dtype=np.float32), 10)
    with pytest.raises(ValueError):
        vad(np.zeros((2, 2), dtype=np.float32), 10)


@pytest.mark.parametrize("key", ["method", "frame_s", "threshold_dbfs"])
def test_vad_config_from_real_streaming_yaml_refuses_null(key: str) -> None:
    with pytest.raises(VadConfigError, match=rf"vad\.{key}"):
        EnergyVadConfig.from_streaming_yaml(_nulled("streaming.yaml", "vad", key))
    with pytest.raises(VadConfigError):
        EnergyVadConfig(frame_s=0, threshold_dbfs=-40)


def test_vad_config_from_real_streaming_yaml_loads() -> None:
    v = _yaml("streaming.yaml")["vad"]
    assert EnergyVadConfig.from_streaming_yaml(_yaml("streaming.yaml")) == EnergyVadConfig(
        frame_s=v["frame_s"], threshold_dbfs=v["threshold_dbfs"])


# ============================================================================ ring buffer
def test_ring_buffer_matches_naive_concatenation() -> None:
    rng = np.random.default_rng(0)
    ring, everything = RingBuffer(7), np.zeros(0, dtype=np.float32)
    for n in [1, 3, 7, 2, 11, 5, 6, 1]:
        x = rng.standard_normal(n).astype(np.float32)
        ring.push(x)
        everything = np.concatenate([everything, x])
        k = min(7, everything.size)
        assert np.array_equal(ring.latest(k), everything[-k:])
    assert ring.total == everything.size


def test_ring_buffer_refuses_reading_more_than_it_holds() -> None:
    ring = RingBuffer(4)
    ring.push(np.ones(2, dtype=np.float32))
    with pytest.raises(ValueError):
        ring.latest(3)
    ring.push(np.ones(5, dtype=np.float32))
    with pytest.raises(ValueError):
        ring.latest(5)  # capacity 4


# ============================================================================ audio quality
AQ = AudioQualityConfig(clipping_ratio_max=0.1, dropout_max_s=0.3, min_rms=0.05)


def test_audio_quality_clean_window() -> None:
    x = np.full(20, 0.1, dtype=np.float32)
    assert audio_quality_problems(x, np.ones(20, bool), 10, AQ, clip_level=0.99) == ()


def test_audio_quality_clipping_hand_value() -> None:
    # 3 of 20 samples at |x| >= 0.99 -> ratio 0.15 > 0.1 ; 2 of 20 -> 0.1, not > 0.1
    x = np.full(20, 0.1, dtype=np.float32)
    x[:3] = [1.0, -1.0, 0.995]
    assert audio_quality_problems(x, np.ones(20, bool), 10, AQ, 0.99) == ("clipping",)
    x[2] = 0.1
    assert audio_quality_problems(x, np.ones(20, bool), 10, AQ, 0.99) == ()


def test_audio_quality_dropout_hand_value() -> None:
    # sr 10: a run of 4 exact zeros = 0.4 s > 0.3 s ; a run of 3 = 0.3 s is allowed
    x = np.full(20, 0.1, dtype=np.float32)
    x[5:9] = 0.0
    assert audio_quality_problems(x, np.ones(20, bool), 10, AQ, 0.99) == ("dropout",)
    x[8] = 0.1
    assert audio_quality_problems(x, np.ones(20, bool), 10, AQ, 0.99) == ()


def test_audio_quality_low_level_uses_voiced_samples_only() -> None:
    # voiced half at 0.1 (RMS 0.1 >= 0.05) is fine even though the other half is quiet
    x = np.concatenate([np.full(10, 0.1), np.full(10, 0.001)]).astype(np.float32)
    voiced = np.array([True] * 10 + [False] * 10)
    assert audio_quality_problems(x, voiced, 10, AQ, 0.99) == ()
    assert audio_quality_problems(x, ~voiced, 10, AQ, 0.99) == ("low_level",)
    assert audio_quality_problems(x, np.zeros(20, bool), 10, AQ, 0.99) == ("low_level",)


@pytest.mark.parametrize("key", ["clipping_ratio_max", "dropout_max_s", "min_rms"])
def test_audio_quality_config_from_real_safety_yaml_refuses_null(key: str) -> None:
    """Null-refusal tested on an IN-MEMORY copy of the real safety.yaml (the file is not touched)."""
    cfg = copy.deepcopy(_yaml("safety.yaml"))
    cfg["audio_quality"][key] = None
    with pytest.raises(StreamingConfigError, match=f"audio_quality.{key}"):
        AudioQualityConfig.from_safety_yaml(cfg)


# ============================================================================ streaming config
def _cfg(**kw: Any) -> StreamingConfig:
    d: dict[str, Any] = dict(sample_rate_hz=100, window_s=3, hop_s=1, min_voiced_fraction=0.5,
                             clip_level=0.99, confidence="max_state_prob",
                             turns=TurnConfig(gap_s=2, aggregation="mean"))
    d.update(kw)
    return StreamingConfig(**d)


def test_streaming_config_sample_counts() -> None:
    c = _cfg()
    assert (c.window_samples, c.hop_samples) == (300, 100)
    assert _cfg(sample_rate_hz=16000).window_samples == 48000  # spec: 3 s at 16 kHz


@pytest.mark.parametrize("kw", [
    dict(sample_rate_hz=0), dict(sample_rate_hz=16000.0), dict(hop_s=4),
    dict(window_s=3.005),  # 300.5 samples at 100 Hz: not a whole number of samples
    dict(min_voiced_fraction=0), dict(clip_level=1.5), dict(confidence="entropy"), dict(turns=None),
])
def test_streaming_config_validation(kw: dict[str, Any]) -> None:
    with pytest.raises(StreamingConfigError):
        _cfg(**kw)


@pytest.mark.parametrize("name,block,key", [
    ("model.yaml", "window", "length_s"), ("model.yaml", "window", "hop_s"),
    ("data.yaml", "audio", "sample_rate_hz"), ("streaming.yaml", "vad", "min_voiced_fraction"),
    ("streaming.yaml", "audio_quality", "clip_level"), ("streaming.yaml", "model", "confidence"),
])
def test_streaming_config_from_real_yamls_refuses_null(name: str, block: str, key: str) -> None:
    cfgs = {n: _yaml(n) for n in ("model.yaml", "data.yaml", "streaming.yaml")}
    cfgs[name] = _nulled(name, block, key)
    with pytest.raises(StreamingConfigError, match=rf"{name} {block}\.{key} must be set \(currently null\)"):
        StreamingConfig.from_yamls(cfgs["model.yaml"], cfgs["data.yaml"], cfgs["streaming.yaml"])


def test_streaming_config_from_real_yamls_loads() -> None:
    m, d, s = _yaml("model.yaml"), _yaml("data.yaml"), _yaml("streaming.yaml")
    c = StreamingConfig.from_yamls(m, d, s)
    assert c == StreamingConfig(
        sample_rate_hz=d["audio"]["sample_rate_hz"], window_s=m["window"]["length_s"], hop_s=m["window"]["hop_s"],
        min_voiced_fraction=s["vad"]["min_voiced_fraction"], clip_level=s["audio_quality"]["clip_level"],
        confidence=s["model"]["confidence"], turns=TurnConfig(gap_s=s["turns"]["gap_s"],
                                                              aggregation=s["turns"]["aggregation"]))


def test_real_configs_keep_spec_window() -> None:
    w = _yaml("model.yaml")["window"]
    assert (w["length_s"], w["hop_s"]) == (3, 1)  # spec: 3 s window, 1 s hop


# ============================================================================ scores
NAMES = ("calm", "sad")


def _scores(**kw: Any) -> Scores:
    d: dict[str, Any] = dict(arousal=0.1, valence=-0.2, state_probs={"calm": 0.7, "sad": 0.3}, distress_prob=0.4)
    d.update(kw)
    return Scores(**d)


def test_check_scores_accepts_valid_and_copies() -> None:
    s = _scores(distress_prob=np.float32(0.25))
    out = check_scores(s, NAMES)
    assert out.distress_prob == 0.25 and isinstance(out.distress_prob, float)
    assert confidence_of(out, "max_state_prob") == 0.7


@pytest.mark.parametrize("kw", [
    dict(distress_prob=math.nan), dict(distress_prob=1.01), dict(distress_prob=None), dict(distress_prob=True),
    dict(arousal=math.inf), dict(valence=-1.5), dict(state_probs={"calm": 0.7}),
    dict(state_probs={"sad": 0.3, "calm": 0.7}), dict(state_probs={"calm": math.nan, "sad": 0.3}),
    dict(state_probs=[0.7, 0.3]),
])
def test_check_scores_rejects(kw: dict[str, Any]) -> None:
    with pytest.raises(ScoreError):
        check_scores(_scores(**kw), NAMES)


def test_check_scores_rejects_non_scores() -> None:
    with pytest.raises(ScoreError):
        check_scores({"distress_prob": 0.1}, NAMES)


def test_onnx_adapter_is_a_marked_placeholder() -> None:
    with pytest.raises(NotImplementedError, match="P5.2"):
        OnnxScoringModel()
