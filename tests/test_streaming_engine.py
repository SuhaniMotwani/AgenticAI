"""Streaming engine (P5.3): end-to-end replay, fail-closed rules, freeze glue, timing, no disk.

Synthetic audio at a TINY sample rate (100 Hz: window 3 s = 300 samples, hop 1 s = 100
samples), fake VAD / features / models, and a TEST safety config (the real
configs/safety.yaml is all null and must make the engine refuse to start).
Expected states and actions are worked out by hand in the comments.
"""

from __future__ import annotations

import ast
import builtins
import copy
import io
import math
import os
import subprocess
import sys
import types
import wave
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pytest
import soundfile
import yaml

import vaani.streaming.engine as engine_mod
from vaani.features.baseline import BaselineConfig, PopulationStats, PopulationStatsError
from vaani.safety.actions import SafetyState, is_escalation
from vaani.safety.audit_log import AUDIT_FIELDS, AuditLogConfigError
from vaani.safety.fsm import FSMInput, SafetyConfigError, SafetyFSM
from vaani.safety.reason_codes import NO_NOTABLE_CHANGE, ReasonCodeConfigError
from vaani.streaming.aggregation import AggregationConfigError, TurnConfig
from vaani.streaming.engine import (
    EngineUpdate,
    StreamingConfig,
    StreamingConfigError,
    StreamingEngine,
    engine_from_configs,
)
from vaani.streaming.file_runner import replay_file
from vaani.streaming.mic_runner import run_microphone
from vaani.streaming.scoring import Scores
from vaani.streaming.sources import ArraySource, run_source

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
CONFIGS = ROOT / "configs"
SR = 100  # TEST sample rate: keeps windows tiny (spec is 16 kHz)
W, H = 300, 100

# ============================================================================ synthetic audio
SPEECH_AMP = 0.1
QUIET = 0.001  # "silence": below the fake VAD level, but not exact zeros (no dropout)


def speech(seconds: float, amp: float = SPEECH_AMP) -> np.ndarray:
    x = np.full(int(round(seconds * SR)), amp, dtype=np.float32)
    x[1::2] = -amp
    return x


def silence(seconds: float) -> np.ndarray:
    return np.full(int(round(seconds * SR)), QUIET, dtype=np.float32)


# ============================================================================ fakes
class Faults:
    """Which pipeline stages should fail right now (set by tests)."""

    def __init__(self) -> None:
        self.active: set[str] = set()


def make_vad(faults: Faults) -> Callable[[np.ndarray, int], np.ndarray]:
    def vad(x: np.ndarray, sr: int) -> np.ndarray:
        if "vad" in faults.active:
            raise RuntimeError("vad failed")
        if "silence" in faults.active:
            return np.zeros(x.size, dtype=bool)
        return np.abs(x) >= 0.05  # speech at 0.1, "silence" at 0.001

    return vad


FEATURES = ("feat_loud", "feat_voiced")


def make_features(faults: Faults, script: list[dict[str, float]] | None = None) -> Callable[..., dict[str, float]]:
    calls: list[int] = []

    def features(x: np.ndarray, sr: int) -> dict[str, float]:
        if "features" in faults.active:
            raise RuntimeError("features failed")
        if "features_key" in faults.active:
            return {"feat_loud": 1.0}  # a configured feature is missing
        calls.append(1)
        if script is not None and len(calls) <= len(script):
            return dict(script[len(calls) - 1])
        return {"feat_loud": float(np.sqrt(np.mean(np.square(x, dtype=np.float64))) * 100),
                "feat_voiced": float(np.mean(np.abs(x) >= 0.05))}

    return features


class FakeModel:
    """Distress / 'sad' probability set by the test (``distress``, ``sad``) or a function of the input."""

    state_names = ("calm", "sad")

    def __init__(self, faults: Faults, distress: float = 0.1, sad: float = 0.1,
                 fn: Callable[[np.ndarray, np.ndarray], float] | None = None) -> None:
        self.faults, self.distress, self.sad, self.fn = faults, distress, sad, fn
        self.calls: list[dict[str, Any]] = []

    def score(self, audio: np.ndarray, sr: int, z: np.ndarray, missing: np.ndarray, voiced: bool) -> Scores:
        self.calls.append({"n": audio.size, "z": z.copy(), "missing": missing.copy(), "voiced": voiced})
        if "model" in self.faults.active:
            raise RuntimeError("model failed")
        d = self.fn(audio, z) if self.fn is not None else self.distress
        if "scores_nan" in self.faults.active:
            d = math.nan
        if "scores_range" in self.faults.active:
            d = 1.5
        return Scores(arousal=0.0, valence=0.0, state_probs={"calm": 1 - self.sad, "sad": self.sad}, distress_prob=d)


class RecordingFSM(SafetyFSM):
    """The real FSM, recording every input it receives."""

    def __init__(self, config: Any) -> None:
        super().__init__(config)
        self.inputs: list[FSMInput] = []

    def step(self, inp: FSMInput) -> Any:
        self.inputs.append(inp)
        return super().step(inp)


# ============================================================================ test configs
def safety_cfg(**overrides: Any) -> dict[str, Any]:
    """TEST safety config (values are for tests only; the real file is human-owned and null)."""
    cfg: dict[str, Any] = {
        "allowed_actions": {"NORMAL": None, "CAUTION": None, "DISTRESS_LATCH": None, "HANDOFF": None},
        "thresholds": {"caution_enter": 0.5, "distress_latch": 0.8, "min_confidence": 0.3},
        "handoff": {"delay_s": 2},
        "caution_relax": {"enabled": True, "below_prob": 0.3, "hold_s": 0},
        "action_policy": {"restructure_states": ["sad"], "restructure_min_prob": 0.6},
        "smoothing": {"method": "none", "window_s": None, "ema_alpha": None},
        "audio_quality": {"clipping_ratio_max": 0.01, "dropout_max_s": 0.5, "min_rms": 0.01},
        "reason_codes": {"top_k": 2, "min_abs_z": 1.0, "features": {"feat_loud": "loudness", "feat_voiced": "pauses"}},
        "audit_log": {"enabled": False, "dir": None},
    }
    for path, value in overrides.items():
        sec, key = path.split(".")
        cfg[sec][key] = value
    return cfg


STREAM_CFG = StreamingConfig(sample_rate_hz=SR, window_s=3, hop_s=1, min_voiced_fraction=0.5, clip_level=0.99,
                             confidence="max_state_prob", turns=TurnConfig(gap_s=2, aggregation="mean"))
BASE_CFG = BaselineConfig(frame_period_s=1, warmup_voiced_s=2, min_voiced_s=2, ema_alpha=0.5,
                          min_std_ratio=0.5, clip_z=5)
POP = PopulationStats(FEATURES, mean=np.array([10.0, 0.5]), std=np.array([1.0, 0.1]), n_frames=10)


class Rig:
    """One engine plus its fakes."""

    def __init__(self, faults: Faults, model: FakeModel, engine: StreamingEngine) -> None:
        self.faults, self.model, self.engine = faults, model, engine

    @property
    def fsm_inputs(self) -> list[FSMInput]:
        return self.engine._fsm.inputs  # type: ignore[attr-defined]


@pytest.fixture
def make_rig(monkeypatch: pytest.MonkeyPatch) -> Callable[..., Rig]:
    monkeypatch.setattr(engine_mod, "SafetyFSM", RecordingFSM)

    def build(safety: dict[str, Any] | None = None, model: FakeModel | None = None,
              feature_script: list[dict[str, float]] | None = None, config: StreamingConfig = STREAM_CFG) -> Rig:
        faults = Faults()
        model = model or FakeModel(faults)
        model.faults = faults
        eng = StreamingEngine(config, safety or safety_cfg(), BASE_CFG, POP, make_features(faults, feature_script),
                              model, make_vad(faults))
        return Rig(faults, model, eng)

    return build


def states_actions(updates: list[EngineUpdate]) -> list[tuple[float, str, str]]:
    return [(u.t_s, u.decision.state.name, u.decision.action_name) for u in updates]


# ============================================================================ timing
def test_no_update_before_first_full_window(make_rig: Callable[..., Rig]) -> None:
    rig = make_rig()
    assert rig.engine.push(speech(2.99)) == []  # 299 samples < W = 300
    assert rig.fsm_inputs == []                  # FSM not stepped before the first window
    ups = rig.engine.push(speech(0.01))          # sample 300 completes the first window
    assert [(u.index, u.t_s, u.kind) for u in ups] == [(0, 3.0, "window")]


def test_update_times_come_from_sample_counts(make_rig: Callable[..., Rig]) -> None:
    rig = make_rig()
    ups = rig.engine.push(speech(10.5))
    # windows end at 300, 400, ..., 1000 samples -> t = 3..10 s; the last 50 samples are not scored
    assert [u.t_s for u in ups] == [3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]
    assert all(c["n"] == W for c in rig.model.calls)


def test_latency_is_measured_per_update_in_memory(make_rig: Callable[..., Rig]) -> None:
    rig = make_rig()
    ups = rig.engine.push(speech(6))
    lat = rig.engine.latencies_s
    assert len(lat) == len(ups) == 4 and all(x >= 0 for x in lat)
    p = rig.engine.latency_percentiles()
    assert p["n"] == 4 and 0 <= p["p50_s"] <= p["p95_s"]
    assert make_rig().engine.latency_percentiles() == {"n": 0, "p50_s": None, "p95_s": None}


# ============================================================================ end to end
SCRIPT = [(0.1, 0.1), (0.6, 0.1), (0.6, 0.7), (0.85, 0.1), (0.2, 0.1), (0.1, 0.1), (0.1, 0.1), (0.1, 0.1)]


def scripted_model(script: list[tuple[float, float]]) -> FakeModel:
    """distress/sad by call number (only scored windows call the model)."""
    m = FakeModel(Faults())
    calls = iter(script)

    def fn(audio: np.ndarray, z: np.ndarray) -> float:
        d, m.sad = next(calls)
        return d

    m.fn = fn
    return m


def test_end_to_end_scripted_replay(make_rig: Callable[..., Rig]) -> None:
    rig = make_rig(model=scripted_model(SCRIPT))
    result = run_source(rig.engine, ArraySource(speech(10), None, chunk_samples=37))
    # Test FSM: caution 0.5, latch 0.8, handoff 2 s, restructure if sad >= 0.6. Smoothing: none.
    # t3 p=0.1                 -> NORMAL, CONTINUE
    # t4 p=0.6 >= 0.5          -> CAUTION, SLOW_EMPATHISE (sad 0.1 < 0.6)
    # t5 p=0.6, sad=0.7 >= 0.6 -> CAUTION, OFFER_RESTRUCTURING
    # t6 p=0.85 >= 0.8         -> DISTRESS_LATCH (latched at 6), SLOW_EMPATHISE
    # t7 7-6 = 1 < 2           -> DISTRESS_LATCH, SLOW_EMPATHISE (p=0.2 cannot lower it)
    # t8 8-6 = 2 >= 2          -> HANDOFF, HAND_OFF ; t9, t10 stay HANDOFF
    assert states_actions(list(result.updates)) == [
        (3.0, "NORMAL", "CONTINUE"),
        (4.0, "CAUTION", "SLOW_EMPATHISE"),
        (5.0, "CAUTION", "OFFER_RESTRUCTURING"),
        (6.0, "DISTRESS_LATCH", "SLOW_EMPATHISE"),
        (7.0, "DISTRESS_LATCH", "SLOW_EMPATHISE"),
        (8.0, "HANDOFF", "HAND_OFF"),
        (9.0, "HANDOFF", "HAND_OFF"),
        (10.0, "HANDOFF", "HAND_OFF"),
    ]
    assert all(u.scored and not u.decision.safe_branch for u in result.updates)
    assert [u.smoothed_distress for u in result.updates] == [p for p, _ in SCRIPT]
    # confidence = max state prob: 0.9 except t5 (max(0.3, 0.7) = 0.7)
    assert [u.confidence for u in result.updates] == pytest.approx([0.9, 0.9, 0.7, 0.9, 0.9, 0.9, 0.9, 0.9])
    first_latch = next(i for i, u in enumerate(result.updates) if u.decision.state >= SafetyState.DISTRESS_LATCH)
    assert not any(is_escalation(u.decision.action) for u in result.updates[first_latch:])
    entries = rig.engine.audit_entries
    assert [e.state for e in entries] == [u.decision.state.name for u in result.updates]


def test_end_to_end_with_moving_average_smoothing(make_rig: Callable[..., Rig]) -> None:
    script = [(0.4, 0.1), (0.7, 0.1), (0.95, 0.1)]
    rig = make_rig(safety=safety_cfg(**{"smoothing.method": "moving_average", "smoothing.window_s": 2}),
                   model=scripted_model(script))
    ups = rig.engine.push(speech(5))
    # MA over t_i > t - 2: t3 0.4 ; t4 (0.4 + 0.7)/2 = 0.55 ; t5 (0.7 + 0.95)/2 = 0.825
    assert [u.smoothed_distress for u in ups] == pytest.approx([0.4, 0.55, 0.825])
    # 0.4 < 0.5 NORMAL ; 0.55 >= 0.5 CAUTION ; 0.825 >= 0.8 DISTRESS_LATCH
    assert [u.decision.state.name for u in ups] == ["NORMAL", "CAUTION", "DISTRESS_LATCH"]
    assert [i.distress_prob for i in rig.fsm_inputs] == pytest.approx([0.4, 0.55, 0.825])


def test_turns_use_agent_channel_for_boundaries(make_rig: Callable[..., Rig]) -> None:
    rig = make_rig(model=scripted_model([(0.1, 0.1), (0.2, 0.1), (0.3, 0.1), (0.4, 0.1), (0.45, 0.1),
                                         (0.1, 0.1), (0.2, 0.1), (0.3, 0.1)]))
    borrower = np.concatenate([speech(6), silence(2), speech(4)])
    agent = np.concatenate([silence(6), speech(2), silence(4)])
    result = run_source(rig.engine, ArraySource(borrower, agent, 100))
    u = {x.t_s: x for x in result.updates}
    # Hop speech (hop = [t-1, t)): borrower t3..t6, t9..t12 ; agent t7, t8.
    # Window voiced (>= 1/2 of [t-3, t)): t3..t7 (t7: 2/3), t10..t12 ; t8, t9 (1/3) -> silence.
    assert [x.failure for x in result.updates] == [None] * 5 + ["silence", "silence"] + [None] * 3
    assert [(x.borrower_speech, x.agent_speech) for x in result.updates] == (
        [(True, False)] * 4 + [(False, True)] * 2 + [(True, False)] * 4)
    # turn 0: t3..t6, closed at t7 (agent turn); mean(0.1, 0.2, 0.3, 0.4) = 0.25 (t7's 0.45 is not in it)
    # turn 1: opens at t9 (speech, unscored), scored t10..t12 -> mean(0.1, 0.2, 0.3) = 0.2, closed at finish
    assert u[7.0].closed_turn is not None and u[7.0].closed_turn.index == 0
    t0, t1 = result.turns
    assert (t0.start_s, t0.end_s, t0.n_speech_points, t0.n_scored) == (3.0, 6.0, 4, 4)
    assert t0.distress_prob == pytest.approx(0.25)
    assert (t1.start_s, t1.end_s, t1.n_speech_points, t1.n_scored) == (9.0, 12.0, 4, 3)
    assert t1.distress_prob == pytest.approx(0.2)
    assert u[12.0].current_turn is not None and u[12.0].current_turn.index == 1


def test_mono_input_is_borrower_only(make_rig: Callable[..., Rig]) -> None:
    rig = make_rig()
    result = run_source(rig.engine, ArraySource(np.concatenate([speech(5), silence(3), speech(4)]), None, 100))
    assert all(u.agent_speech is False for u in result.updates)
    # borrower silent for hops t6..t8; the turn closes at t7 (7 - 5 = 2 >= gap 2)
    assert [(t.start_s, t.end_s) for t in result.turns] == [(3.0, 5.0), (9.0, 12.0)]


# ============================================================================ chunk-size invariance
def varied_call() -> tuple[np.ndarray, np.ndarray]:
    b = np.concatenate([speech(5), silence(2), speech(1), speech(3, amp=0.2), silence(1), speech(3)])
    b[750:760] = np.nan       # non-finite burst at 7.5 s
    b[1100:1105] = 1.0        # clipping burst at 11.0 s
    a = np.concatenate([silence(5), speech(2), silence(8)])  # 15 s, same as the borrower
    return b, a


def _audit_view(engine: StreamingEngine) -> list[tuple[Any, ...]]:
    return [(e.seq, e.t_s, e.state, e.action, e.safe_branch, e.safe_branch_reasons, e.confidence, e.reason_codes)
            for e in engine.audit_entries]


@pytest.mark.parametrize("with_agent", [False, True])
def test_outputs_do_not_depend_on_chunk_size(make_rig: Callable[..., Rig], with_agent: bool) -> None:
    b, a = varied_call()

    def run(chunk: int) -> tuple[list[EngineUpdate], list[Any], SafetyState]:
        model = FakeModel(Faults(), fn=lambda x, z: float(np.clip(0.2 + 0.08 * z[0] + 2 * np.mean(np.abs(x)), 0, 1)))
        rig = make_rig(model=model)
        res = run_source(rig.engine, ArraySource(b, a if with_agent else None, chunk))
        return list(res.updates), _audit_view(rig.engine), rig.engine.state

    ref = run(b.size)
    assert len(ref[0]) == 13  # 15 s call: windows end at t = 3..15 s
    assert {u.failure for u in ref[0]} >= {None, "audio_nonfinite", "audio_quality"}
    for chunk in (1, 7, 99, 100, 101, 299, 300, 1000):
        assert run(chunk) == ref, f"chunk={chunk}"


# ============================================================================ fail closed per stage
STAGE_FAULTS = ["input_overflow", "audio_nonfinite", "vad", "silence", "audio_quality", "features",
                "features_key", "baseline", "model", "scores_nan", "scores_range", "smoothing",
                "confidence", "aggregation"]
EXPECTED_STAGE = {"features_key": "features", "scores_nan": "scores", "scores_range": "scores"}


def _install_module_faults(monkeypatch: pytest.MonkeyPatch, rig: Rig) -> None:
    """Wrap engine-internal steps so a test can make each one raise."""
    for name, stage in (("smooth_step", "smoothing"), ("confidence_of", "confidence"), ("turn_step", "aggregation")):
        real = getattr(engine_mod, name)

        def wrapper(*a: Any, _real: Any = real, _stage: str = stage, **k: Any) -> Any:
            if _stage in rig.faults.active:
                raise RuntimeError(f"{_stage} failed")
            return _real(*a, **k)

        monkeypatch.setattr(engine_mod, name, wrapper)
    real_update = rig.engine._baseline.update

    def baseline_update(*a: Any, **k: Any) -> Any:
        if "baseline" in rig.faults.active:
            raise RuntimeError("baseline failed")
        return real_update(*a, **k)

    monkeypatch.setattr(rig.engine._baseline, "update", baseline_update)


def _faulty_second(fault: str) -> np.ndarray:
    x = speech(1)
    if fault == "audio_nonfinite":
        x[50] = np.nan          # inside windows ending at t4, t5, t6 only
    if fault == "audio_quality":
        x[10:15] = 1.0          # 5/300 = 0.0167 clipped > 0.01, in windows t4..t6 only
    return x


@pytest.mark.parametrize("fault", STAGE_FAULTS)
def test_failure_in_any_stage_takes_safe_branch_and_never_lowers_state(
    make_rig: Callable[..., Rig], monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    rig = make_rig()
    _install_module_faults(monkeypatch, rig)
    eng = rig.engine
    rig.model.distress = 0.6
    assert [u.decision.state for u in eng.push(speech(3))] == [SafetyState.CAUTION]  # t3: 0.6 >= 0.5

    # From now on the model would say 0.1 (< relax 0.3, hold 0 s): ANY clean update relaxes to NORMAL.
    rig.model.distress = 0.1
    rig.faults.active = {fault}
    failed: list[EngineUpdate] = []
    for i in range(3):  # t4, t5, t6
        if fault == "input_overflow":
            eng.note_input_overflow()
        failed += eng.push(_faulty_second(fault) if i == 0 else speech(1))
    rig.faults.active = set()
    assert [u.t_s for u in failed] == [4.0, 5.0, 6.0]
    for u in failed:
        assert u.decision.state is SafetyState.CAUTION, fault       # never lowered by a failure
        assert u.decision.safe_branch and u.decision.action_name == "SLOW_EMPATHISE"
        assert not u.scored and u.scores is None and u.confidence is None and u.reasons == ()
        assert u.failure == EXPECTED_STAGE.get(fault, fault)
    for inp in rig.fsm_inputs[1:4]:  # the FSM got the safe-branch input, never a normal-looking score
        assert inp.distress_prob is None and inp.state_probs is None and inp.confidence is None
        assert inp.audio_quality_ok is False and inp.vulnerability_flag is False
    assert [e.confidence for e in eng.audit_entries[1:4]] == [None, None, None]

    # Control: the first clean update (t7) does relax, so it was the failures that held the state.
    assert [u.decision.state for u in eng.push(speech(1))] == [SafetyState.NORMAL]


@pytest.mark.parametrize("fault", ["model", "silence", "scores_nan", "audio_nonfinite"])
def test_failures_after_latch_keep_latch_and_handoff_clock(
    make_rig: Callable[..., Rig], monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    rig = make_rig()
    _install_module_faults(monkeypatch, rig)
    rig.model.distress = 0.9
    assert [u.decision.state for u in rig.engine.push(speech(3))] == [SafetyState.DISTRESS_LATCH]  # latched at t3
    rig.faults.active = {fault}
    ups = rig.engine.push(_faulty_second(fault)) + rig.engine.push(speech(2))
    # t4: 4-3 = 1 < 2 -> LATCH ; t5: 5-3 = 2 -> HANDOFF (time is still valid on the safe branch) ; t6 HANDOFF
    assert states_actions(ups) == [(4.0, "DISTRESS_LATCH", "SLOW_EMPATHISE"), (5.0, "HANDOFF", "HAND_OFF"),
                                   (6.0, "HANDOFF", "HAND_OFF")]
    assert all(u.decision.safe_branch for u in ups)


def test_failure_in_normal_does_not_raise_or_lower(make_rig: Callable[..., Rig]) -> None:
    rig = make_rig()
    rig.faults.active = {"model"}
    ups = rig.engine.push(speech(5))
    assert [(u.decision.state.name, u.decision.action_name) for u in ups] == [("NORMAL", "SLOW_EMPATHISE")] * 3


def test_model_receives_missing_flags_and_voiced_flag(make_rig: Callable[..., Rig]) -> None:
    rig = make_rig(feature_script=[{"feat_loud": math.nan, "feat_voiced": 0.5}])
    ups = rig.engine.push(speech(3))
    assert ups[0].scored  # a NaN feature is a missing flag (P4.3 policy), not a failure
    call = rig.model.calls[0]
    assert call["missing"].tolist() == [True, False] and call["z"][0] == 0.0 and call["voiced"] is True


# ============================================================================ baseline freeze glue
def test_baseline_frozen_while_caution_or_above(make_rig: Callable[..., Rig]) -> None:
    rig = make_rig()
    eng, bl = rig.engine, rig.engine._baseline
    seen: list[tuple[float, bool, float]] = []

    def step(distress: float) -> EngineUpdate:
        rig.model.distress = distress
        (u,) = eng.push(speech(1)) if eng._borrower.total >= W else eng.push(speech(3))
        seen.append((u.t_s, u.baseline_frozen, float(bl.voiced_seconds[0])))
        return u

    assert step(0.1).decision.state is SafetyState.NORMAL        # t3: absorbed -> 1 s voiced
    assert step(0.6).decision.state is SafetyState.CAUTION       # t4: processed unfrozen -> 2 s; freeze after
    assert eng.baseline_frozen
    step(0.6), step(0.6)                                         # t5, t6: frozen, no absorption
    assert step(0.1).decision.state is SafetyState.NORMAL        # t7: relax; processed frozen; unfreeze after
    assert not eng.baseline_frozen
    step(0.1)                                                    # t8: absorbed again -> 3 s
    assert step(0.9).decision.state is SafetyState.DISTRESS_LATCH  # t9: absorbed -> 4 s; freeze after
    step(0.1), step(0.1), step(0.1)                              # t10.. HANDOFF at t11: stays frozen
    assert eng.state is SafetyState.HANDOFF and eng.baseline_frozen
    assert seen == [(3.0, False, 1.0), (4.0, False, 2.0), (5.0, True, 2.0), (6.0, True, 2.0), (7.0, True, 2.0),
                    (8.0, False, 3.0), (9.0, False, 4.0), (10.0, True, 4.0), (11.0, True, 4.0), (12.0, True, 4.0)]


def test_baseline_module_does_not_import_safety() -> None:
    tree = ast.parse((SRC / "vaani" / "features" / "baseline.py").read_text(encoding="utf-8"))
    names = [n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
    names += [a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names]
    assert not [n for n in names if "safety" in n or "streaming" in n]


# ============================================================================ vulnerability flag
def test_vulnerability_flag_false_until_set_then_latches_immediately(make_rig: Callable[..., Rig]) -> None:
    rig = make_rig()
    eng = rig.engine
    ups = eng.push(speech(5.5))                                 # t3, t4, t5 in NORMAL
    assert [i.vulnerability_flag for i in rig.fsm_inputs] == [False, False, False]
    assert all(type(i.vulnerability_flag) is bool for i in rig.fsm_inputs)
    u = eng.set_vulnerability_flag()
    # immediate FSM step at t = 550 samples / 100 Hz = 5.5 s -> DISTRESS_LATCH (latched at 5.5)
    assert u is not None and (u.kind, u.t_s, u.decision.state.name, u.decision.action_name) == (
        "vulnerability_flag", 5.5, "DISTRESS_LATCH", "SLOW_EMPATHISE")
    assert eng.set_vulnerability_flag() is None                 # one way; no second step
    later = eng.push(speech(2.5))                               # t6: 0.5 s after latch ; t7: 1.5 s ; t8: 2.5 s
    assert states_actions(later) == [(6.0, "DISTRESS_LATCH", "SLOW_EMPATHISE"),
                                     (7.0, "DISTRESS_LATCH", "SLOW_EMPATHISE"), (8.0, "HANDOFF", "HAND_OFF")]
    assert all(i.vulnerability_flag is True for i in rig.fsm_inputs[3:])
    assert len(ups) == 3 and eng.baseline_frozen


def test_vulnerability_flag_before_audio_and_with_bad_audio(make_rig: Callable[..., Rig]) -> None:
    rig = make_rig()
    u = rig.engine.set_vulnerability_flag()
    assert u is not None and u.t_s == 0.0 and u.decision.state is SafetyState.DISTRESS_LATCH
    bad = speech(3)
    bad[5] = np.nan
    (w,) = rig.engine.push(bad)
    assert w.decision.state >= SafetyState.DISTRESS_LATCH and w.failure == "audio_nonfinite"


# ============================================================================ refusing to start
@pytest.mark.parametrize("override, error", [
    ({"thresholds.caution_enter": None}, SafetyConfigError),
    ({"thresholds.distress_latch": None}, SafetyConfigError),
    ({"thresholds.min_confidence": None}, SafetyConfigError),
    ({"handoff.delay_s": None}, SafetyConfigError),
    ({"allowed_actions.DISTRESS_LATCH": ["CONTINUE"]}, SafetyConfigError),  # widening is refused
    ({"reason_codes.features": None}, ReasonCodeConfigError),
    ({"audit_log.enabled": None}, AuditLogConfigError),
    ({"smoothing.method": None}, AggregationConfigError),
    ({"audio_quality.min_rms": None}, StreamingConfigError),
])
def test_engine_refuses_to_start_and_error_surfaces(override: dict[str, Any], error: type[Exception]) -> None:
    faults = Faults()
    with pytest.raises(error):
        StreamingEngine(STREAM_CFG, safety_cfg(**override), BASE_CFG, POP, make_features(faults),
                        FakeModel(faults), make_vad(faults))


FSM_REQUIRED = [("thresholds", "caution_enter"), ("thresholds", "distress_latch"),
                ("thresholds", "min_confidence"), ("handoff", "delay_s")]


def _real_safety_with_null(section: str, key: str) -> dict[str, Any]:
    """IN-MEMORY copy of the real safety.yaml with one FSM-required key nulled (file untouched)."""
    real = copy.deepcopy(yaml.safe_load((CONFIGS / "safety.yaml").read_text(encoding="utf-8")))
    real[section][key] = None
    return real


@pytest.mark.parametrize("section,key", FSM_REQUIRED)
def test_engine_refuses_real_null_safety_yaml(section: str, key: str) -> None:
    real = _real_safety_with_null(section, key)
    faults = Faults()
    with pytest.raises(SafetyConfigError):
        StreamingEngine(STREAM_CFG, real, BASE_CFG, POP, make_features(faults), FakeModel(faults), make_vad(faults))


def _real_cfgs_with_stats_path(path: Path) -> list[dict[str, Any]]:
    """The real model/data/safety/streaming configs; IN-MEMORY model copy points at ``path``.

    Never reads data/processed/: the real population_stats_path is replaced before the engine sees it.
    """
    model, data, safety, streaming = [yaml.safe_load((CONFIGS / n).read_text(encoding="utf-8"))
                                      for n in ("model.yaml", "data.yaml", "safety.yaml", "streaming.yaml")]
    model = copy.deepcopy(model)
    model["baselining"]["population_stats_path"] = str(path)
    return [model, data, safety, streaming]


@pytest.mark.parametrize("section,key", FSM_REQUIRED)
def test_engine_from_real_configs_refuses_while_safety_yaml_is_null(tmp_path: Path, section: str, key: str) -> None:
    # a small VALID statistics file from fake training frames (2 features, 4 frames; test data only)
    stats = PopulationStats.compute(np.array([[9.0, 0.4], [10.0, 0.5], [11.0, 0.6], [10.0, 0.5]]), FEATURES,
                                    split="train").save(tmp_path / "population_stats_test.json")
    model, data, _, streaming = _real_cfgs_with_stats_path(stats)
    faults = Faults()
    with pytest.raises(SafetyConfigError):  # an FSM-required safety value nulled (in memory) -> refuse to start
        engine_from_configs(model, data, _real_safety_with_null(section, key), streaming, model=FakeModel(faults),
                            features=make_features(faults))


def test_engine_from_real_configs_refuses_while_statistics_file_missing(tmp_path: Path) -> None:
    missing = tmp_path / "population_stats_absent.json"
    with pytest.raises((PopulationStatsError, StreamingConfigError), match="population statistics"):
        engine_from_configs(*_real_cfgs_with_stats_path(missing), model=FakeModel(Faults()),
                            features=make_features(Faults()))
    assert not missing.exists()


def test_baseline_hop_must_match_engine_hop() -> None:
    faults = Faults()
    bad = BaselineConfig(frame_period_s=0.5, warmup_voiced_s=2, min_voiced_s=2, ema_alpha=0.5,
                         min_std_ratio=0.5, clip_z=5)
    with pytest.raises(StreamingConfigError):
        StreamingEngine(STREAM_CFG, safety_cfg(), bad, POP, make_features(faults), FakeModel(faults),
                        make_vad(faults))


def test_one_engine_per_call_no_reset(make_rig: Callable[..., Rig]) -> None:
    a = make_rig()
    a.model.distress = 0.9
    a.engine.push(speech(3))
    b = make_rig()
    assert a.engine.state is SafetyState.DISTRESS_LATCH and b.engine.state is SafetyState.NORMAL
    assert not any("reset" in n for n in dir(a.engine))
    assert a.engine._fsm is not b.engine._fsm and a.engine._baseline is not b.engine._baseline


@pytest.mark.parametrize("bad", [np.zeros(10, dtype=np.int16), np.zeros((10, 2), dtype=np.float32)])
def test_push_rejects_malformed_chunks(make_rig: Callable[..., Rig], bad: np.ndarray) -> None:
    with pytest.raises((TypeError, ValueError)):
        make_rig().engine.push(bad)


def test_push_rejects_switching_channel_mode_and_after_finish(make_rig: Callable[..., Rig]) -> None:
    eng = make_rig().engine
    eng.push(speech(1), speech(1))
    with pytest.raises(ValueError):
        eng.push(speech(1))
    with pytest.raises(ValueError):
        eng.push(speech(1), speech(0.5))
    eng.finish()
    with pytest.raises(RuntimeError):
        eng.push(speech(1), speech(1))


# ============================================================================ reason codes + audit
def test_reason_codes_from_caller_baseline_and_audit(make_rig: Callable[..., Rig]) -> None:
    script = [{"feat_loud": 10, "feat_voiced": 0.5}, {"feat_loud": 12, "feat_voiced": 0.7},
              {"feat_loud": 14, "feat_voiced": 0.45}]
    rig = make_rig(feature_script=script)
    ups = rig.engine.push(speech(5))
    # t3, t4: fewer than min 2 voiced frames -> population fallback -> no reasons (not the caller's baseline)
    # after t3, t4 (Welford): loud mean 11, var ((10-11)^2 + (12-11)^2)/2 = 1 ; voiced mean 0.6, var 0.01
    # t5: loud z = (14 - 11)/1 = +3 ; voiced z = (0.45 - 0.6)/0.1 = -1.5 ; both |z| >= 1, top_k 2
    assert [u.reason_text for u in ups[:2]] == [NO_NOTABLE_CHANGE] * 2
    assert ups[2].reason_text == "loudness up, pauses down"
    assert [r.z for r in ups[2].reasons] == pytest.approx([3.0, -1.5])
    e = rig.engine.audit_entries[2]
    assert set(e.__dataclass_fields__) == set(AUDIT_FIELDS)
    assert e.reason_codes == ("loudness up", "pauses down") and e.confidence == pytest.approx(0.9)


# ============================================================================ no audio on disk
STREAMING_SOURCES = sorted((SRC / "vaani" / "streaming").glob("*.py")) + [SRC / "vaani" / "audio" / "vad.py"]
WRITE_CALLS = {"write", "save", "savez", "savez_compressed", "tofile", "write_bytes", "write_text", "dump",
               "mkdir", "makedirs", "touch", "NamedTemporaryFile", "TemporaryFile", "SoundFile", "open",
               "to_csv", "to_parquet", "copyfile", "copy2", "copyfileobj"}  # (ndarray.copy() is in-memory: allowed)


@pytest.mark.parametrize("path", STREAMING_SOURCES, ids=lambda p: p.name)
def test_streaming_sources_contain_no_write_calls(path: Path) -> None:
    bad = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Call):
            f = node.func
            name = f.attr if isinstance(f, ast.Attribute) else f.id if isinstance(f, ast.Name) else ""
            if name in WRITE_CALLS:
                bad.append(f"{name} (line {node.lineno})")
    assert not bad, f"{path.name}: {bad}"


@pytest.fixture
def no_writes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Make every file-writing call fail (and record it) for the rest of the test."""
    attempts: list[str] = []

    def blocked(what: str) -> Callable[..., Any]:
        def f(*a: Any, **k: Any) -> Any:
            attempts.append(what)
            raise PermissionError(f"{what} blocked by test")
        return f

    real_open, real_os_open, real_sf = builtins.open, os.open, soundfile.SoundFile

    def guarded_open(file: Any, mode: str = "r", *a: Any, **k: Any) -> Any:
        if any(c in mode for c in "wax+"):
            return blocked(f"open({mode})")()
        return real_open(file, mode, *a, **k)

    def guarded_os_open(path: Any, flags: int, *a: Any, **k: Any) -> Any:
        if flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND):
            return blocked("os.open(write)")()
        return real_os_open(path, flags, *a, **k)

    def guarded_sf(file: Any, mode: str = "r", *a: Any, **k: Any) -> Any:
        if any(c in mode for c in "wx+"):
            return blocked("SoundFile(write)")()
        return real_sf(file, mode, *a, **k)

    real_wave_open = wave.open

    def guarded_wave(f: Any, mode: str | None = None) -> Any:
        if mode and "w" in mode:
            return blocked("wave.open(w)")()
        return real_wave_open(f, mode)

    monkeypatch.setattr(builtins, "open", guarded_open)
    monkeypatch.setattr(io, "open", guarded_open)
    monkeypatch.setattr(os, "open", guarded_os_open)
    monkeypatch.setattr(soundfile, "SoundFile", guarded_sf)
    monkeypatch.setattr(soundfile, "write", blocked("soundfile.write"))
    monkeypatch.setattr(wave, "open", guarded_wave)
    for name in ("save", "savez", "savez_compressed", "savetxt"):
        monkeypatch.setattr(np, name, blocked(f"np.{name}"))
    for name in ("write_bytes", "write_text", "mkdir", "touch"):
        monkeypatch.setattr(Path, name, blocked(f"Path.{name}"))
    if "torch" in sys.modules:
        monkeypatch.setattr(sys.modules["torch"], "save", blocked("torch.save"))
    return attempts


def _write_call(path: Path, b: np.ndarray, a: np.ndarray | None) -> None:
    data = b if a is None else np.stack([a, b], axis=1)  # dual: agent = channel 0, borrower = channel 1
    soundfile.write(str(path), data, SR, subtype="FLOAT")


def test_file_and_mic_runners_never_write(make_rig: Callable[..., Rig], tmp_path: Path,
                                          monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest) -> None:
    b, a = varied_call()
    call = tmp_path / "call.wav"
    _write_call(call, b, a)                                   # test input, written BEFORE the guard
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    mtime = call.stat().st_mtime_ns
    fake_sd = _fake_sounddevice(np.stack([a, b], axis=1))
    monkeypatch.setitem(sys.modules, "sounddevice", fake_sd)
    rig_f, rig_m = make_rig(), make_rig()
    attempts = request.getfixturevalue("no_writes")

    res_f = replay_file(call, rig_f.engine, chunk_samples=64, borrower_channel=1)
    res_m = run_microphone(rig_m.engine, block_s=0.37, channels=2, borrower_channel=1,
                           max_blocks=math.ceil(b.size / 37))
    assert attempts == []
    assert len(res_f.updates) == 13 and list(res_m.updates) == list(res_f.updates)
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == before  # nothing new, input untouched
    assert call.stat().st_mtime_ns == mtime


def test_no_writes_guard_really_blocks(no_writes: list[str], tmp_path: Path) -> None:
    with pytest.raises(PermissionError):
        soundfile.write(str(tmp_path / "x.wav"), np.zeros(10, dtype=np.float32), SR)
    with pytest.raises(PermissionError):
        open(tmp_path / "x.bin", "wb")
    assert no_writes == ["soundfile.write", "open(wb)"]


def test_audit_log_file_holds_no_audio_path_or_text(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(engine_mod, "SafetyFSM", RecordingFSM)
    audit_dir, audio_dir = tmp_path / "logs", tmp_path / "secret_customer_name_9876543210"
    audio_dir.mkdir()
    call = audio_dir / "borrower_recording.wav"
    b, a = varied_call()
    _write_call(call, b, None)
    faults = Faults()
    eng = StreamingEngine(STREAM_CFG, safety_cfg(**{"audit_log.enabled": True, "audit_log.dir": str(audit_dir)}),
                          BASE_CFG, POP, make_features(faults), FakeModel(faults), make_vad(faults))
    replay_file(call, eng, chunk_samples=100)
    files = list(audit_dir.iterdir())
    assert [f.name.startswith("audit_") and f.suffix == ".jsonl" for f in files] == [True]
    text = files[0].read_text(encoding="utf-8")
    for leak in ("secret", "9876543210", "borrower_recording", ".wav", str(tmp_path)):
        assert leak not in text
    assert sorted(p.name for p in audio_dir.iterdir()) == ["borrower_recording.wav"]


# ============================================================================ runners
def test_file_replay_equals_in_memory_replay(make_rig: Callable[..., Rig], tmp_path: Path) -> None:
    b, a = varied_call()
    _write_call(tmp_path / "dual.wav", b, a)
    _write_call(tmp_path / "mono.wav", b, None)
    r1, r2, r3, r4 = make_rig(), make_rig(), make_rig(), make_rig()
    dual = replay_file(tmp_path / "dual.wav", r1.engine, chunk_samples=250, borrower_channel=1)
    mem = run_source(r2.engine, ArraySource(b, a, 100))
    assert list(dual.updates) == list(mem.updates) and dual.turns == mem.turns
    mono = replay_file(tmp_path / "mono.wav", r3.engine, chunk_samples=250)
    mem_mono = run_source(r4.engine, ArraySource(b, None, 100))
    assert list(mono.updates) == list(mem_mono.updates)
    assert all(u.agent_speech in (False, None) for u in mono.updates)


def test_file_replay_refusals(make_rig: Callable[..., Rig], tmp_path: Path) -> None:
    b, a = varied_call()
    _write_call(tmp_path / "dual.wav", b, a)
    with pytest.raises(ValueError, match="borrower_channel"):
        replay_file(tmp_path / "dual.wav", make_rig().engine, chunk_samples=100)
    soundfile.write(str(tmp_path / "sr.wav"), b, 8000, subtype="FLOAT")
    with pytest.raises(ValueError, match="sample rate"):
        replay_file(tmp_path / "sr.wav", make_rig().engine, chunk_samples=100)


class _FakeInputStream:
    def __init__(self, data: np.ndarray, overflow_blocks: set[int], **kw: Any) -> None:
        self.data, self.overflow_blocks, self.kw, self.pos, self.n = data, overflow_blocks, kw, 0, 0

    def __enter__(self) -> _FakeInputStream:
        return self

    def __exit__(self, *exc: Any) -> None:
        return None

    def read(self, frames: int) -> tuple[np.ndarray, bool]:
        block = self.data[self.pos:self.pos + frames]
        self.pos += frames
        self.n += 1
        return block, (self.n - 1) in self.overflow_blocks


def _fake_sounddevice(data: np.ndarray, overflow_blocks: set[int] | None = None) -> types.ModuleType:
    mod = types.ModuleType("sounddevice")
    mod.streams = []  # type: ignore[attr-defined]

    def InputStream(**kw: Any) -> _FakeInputStream:  # noqa: N802 (mirrors sounddevice's name)
        s = _FakeInputStream(data, overflow_blocks or set(), **kw)
        mod.streams.append(s)  # type: ignore[attr-defined]
        return s

    mod.InputStream = InputStream  # type: ignore[attr-defined]
    return mod


def test_mic_runner_same_path_and_overflow(make_rig: Callable[..., Rig], monkeypatch: pytest.MonkeyPatch) -> None:
    audio = speech(7)
    fake = _fake_sounddevice(audio[:, None], overflow_blocks={4})
    monkeypatch.setitem(sys.modules, "sounddevice", fake)
    rig = make_rig()
    res = run_microphone(rig.engine, block_s=1.0, max_blocks=7)
    kw = fake.streams[0].kw  # type: ignore[attr-defined]
    assert (kw["samplerate"], kw["channels"], kw["dtype"], kw["blocksize"]) == (SR, 1, "float32", 100)
    # block 4 = samples [400, 500) arrived after an overflow -> the window ending at 500 (t5) is not scored
    assert [(u.t_s, u.failure) for u in res.updates] == [(3.0, None), (4.0, None), (5.0, "input_overflow"),
                                                        (6.0, None), (7.0, None)]
    ref = run_source(make_rig().engine, ArraySource(audio, None, 100))
    # Same code path: identical up to the overflow. After it, the skipped window legitimately
    # changes the baseline and turn counts, so only the decisions are compared.
    assert list(res.updates[:2]) == list(ref.updates[:2])
    assert [u.decision for u in res.updates[3:]] == [u.decision for u in ref.updates[3:]]
    assert res.updates[3].current_turn.n_scored == ref.updates[3].current_turn.n_scored - 1  # type: ignore[union-attr]


def test_mic_runner_imports_sounddevice_lazily() -> None:
    code = ("import sys; sys.path.insert(0, sys.argv[1]); import vaani.streaming.mic_runner, "
            "vaani.streaming.file_runner, vaani.streaming.engine; print('sounddevice' in sys.modules)")
    r = subprocess.run([sys.executable, "-c", code, str(SRC)], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == "False"


# ============================================================================ PyTorch adapter
def test_torch_fusion_adapter_scores_and_runs_in_engine(make_rig: Callable[..., Rig]) -> None:
    torch = pytest.importorskip("torch")
    from transformers import WavLMConfig, WavLMModel

    from vaani.models.fusion import FusionConfig, FusionModel
    from vaani.models.wavlm_branch import WavLMBranch, WavLMBranchConfig
    from vaani.streaming.torch_adapter import TorchFusionAdapter

    torch.manual_seed(0)
    enc = WavLMModel(WavLMConfig(hidden_size=16, num_hidden_layers=8, num_attention_heads=2, intermediate_size=32,
                                 conv_dim=(8,) * 7, num_conv_pos_embeddings=16, num_conv_pos_embedding_groups=2))
    branch = WavLMBranch(WavLMBranchConfig(checkpoint=None, run_up_to_layer=8, use_layers=(3, 4, 5, 6, 7, 8),
                                           layer_weighting="softmax", pooling="mean_std", freeze_encoder=True), enc)
    fusion = FusionModel(FusionConfig(input_dim_a=32, input_dim_b=2, proj_dim_a=4, proj_dim_b=4, hidden_dim=8,
                                      dropout=0.1, num_states=2, seed=0))
    adapter = TorchFusionAdapter(branch, fusion, ("calm", "sad"))
    x = np.tile(speech(3), 4)  # 1200 samples: above the WavLM conv front end's 400-sample minimum
    s1 = adapter.score(x, SR, np.array([0.5, -1.0]), np.array([False, True]), True)
    s2 = adapter.score(x, SR, np.array([0.5, -1.0]), np.array([False, True]), True)
    assert s1 == s2  # eval mode: dropout off, deterministic
    assert tuple(s1.state_probs) == ("calm", "sad") and sum(s1.state_probs.values()) == pytest.approx(1.0)
    assert 0 <= s1.distress_prob <= 1 and -1 <= s1.arousal <= 1
    with pytest.raises(ValueError):
        adapter.score(np.full(1200, np.nan, dtype=np.float32), SR, np.zeros(2), np.zeros(2, bool), True)
    with pytest.raises(ValueError):
        TorchFusionAdapter(branch, fusion, ("only_one",))

    # In the engine (TEST sample rate 400 Hz so a 3 s window = 1200 samples >= the conv minimum)
    cfg = StreamingConfig(sample_rate_hz=400, window_s=3, hop_s=1, min_voiced_fraction=0.5, clip_level=0.99,
                          confidence="max_state_prob", turns=TurnConfig(gap_s=2, aggregation="mean"))
    faults = Faults()
    eng = StreamingEngine(cfg, safety_cfg(**{"thresholds.min_confidence": 0.0}), BASE_CFG, POP,
                          make_features(faults), adapter, make_vad(faults))
    loud = np.full(1600, 0.1, dtype=np.float32)
    loud[1::2] = -0.1
    ups = eng.push(loud)
    assert [u.t_s for u in ups] == [3.0, 4.0] and all(u.scored for u in ups)
