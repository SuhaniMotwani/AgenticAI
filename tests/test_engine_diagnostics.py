"""Streaming engine diagnostics (D1b): default off, bit-identical outputs, never seen by the safety layer.

Synthetic audio at a TINY TEST sample rate (100 Hz), fake VAD / features / model and a TEST
safety config (configs/safety.yaml is human-owned and null). Nothing is written to disk.
Timing values are only checked for shape (present / absent, finite, >= 0): no latency is claimed.
"""

from __future__ import annotations

import ast
import dataclasses
import hashlib
import inspect
import math
import threading
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pytest

import vaani.streaming.engine as engine_mod
from vaani.features.baseline import BaselineConfig, PopulationStats
from vaani.safety.fsm import FSMInput, SafetyFSM
from vaani.streaming.aggregation import TurnConfig
from vaani.streaming.engine import (
    DIAG_STAGES,
    Diagnostics,
    EngineUpdate,
    StreamingConfig,
    StreamingEngine,
    engine_from_configs,
)
from vaani.streaming.scoring import Scores

ROOT = Path(__file__).resolve().parents[1]
SAFETY_DIR = ROOT / "src" / "vaani" / "safety"
ENGINE_SRC = ROOT / "src" / "vaani" / "streaming" / "engine.py"
SR = 100  # TEST sample rate: window 3 s = 300 samples, hop 1 s = 100 samples


def _safety_hashes() -> dict[str, str]:
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(SAFETY_DIR.glob("*.py"))}


SAFETY_BEFORE = _safety_hashes()


# ============================================================================ synthetic rig
def tone(seconds: float, amp: float) -> np.ndarray:
    x = np.full(int(round(seconds * SR)), amp, dtype=np.float32)
    x[1::2] = -amp
    return x


def quiet(seconds: float) -> np.ndarray:
    return np.full(int(round(seconds * SR)), 0.001, dtype=np.float32)


FEATURES = tuple(f"f{i}" for i in range(7))  # 7 features, so "top 5" really truncates


def features(x: np.ndarray, sr: int) -> dict[str, float]:
    a = np.asarray(x, dtype=np.float64)
    rms = float(np.sqrt(np.mean(a * a)))
    return {"f0": rms * 100, "f1": float(np.mean(np.abs(a))) * 50, "f2": float(np.max(np.abs(a))) * 10,
            "f3": float(np.mean(np.abs(a) >= 0.05)), "f4": rms * rms * 1000, "f5": math.sin(rms * 40) * 3,
            "f6": math.nan if rms > 0.25 else rms * 50}  # f6 missing on loud windows


def vad(x: np.ndarray, sr: int) -> np.ndarray:
    return np.abs(x) >= 0.05


class Model:
    """Deterministic scores from the window level and the baselined deviations; fails on chosen calls."""

    state_names = ("calm", "sad")

    def __init__(self, fail_calls: frozenset[int] = frozenset()) -> None:
        self.calls = 0
        self.fail_calls = fail_calls

    def score(self, audio: np.ndarray, sr: int, z: np.ndarray, missing: np.ndarray, voiced: bool) -> Scores:
        self.calls += 1
        if self.calls in self.fail_calls:
            raise RuntimeError("model failed")
        rms = float(np.sqrt(np.mean(np.square(audio, dtype=np.float64))))
        d = float(np.clip(0.05 + 1.6 * rms + 0.02 * z[0] - 0.01 * z[3], 0.0, 1.0))
        sad = float(np.clip(0.2 + rms, 0.0, 0.95))
        return Scores(arousal=float(np.tanh(z[0] / 3)), valence=float(-np.tanh(z[1] / 4)),
                      state_probs={"calm": 1 - sad, "sad": sad}, distress_prob=d)


class SplitModel(Model):
    """Reports its own wavlm / fusion_heads split (as TorchFusionAdapter does)."""

    def stage_timings_ms(self) -> dict[str, float]:
        return {"wavlm": 1.25, "fusion_heads": 0.5}


class BrokenSplitModel(Model):
    def stage_timings_ms(self) -> dict[str, float]:
        raise RuntimeError("broken report")


class WrongKeySplitModel(Model):
    def stage_timings_ms(self) -> dict[str, float]:
        return {"encoder": 1.0}


class RecordingFSM(SafetyFSM):
    """The real FSM, recording every input it receives."""

    def __init__(self, config: Any) -> None:
        super().__init__(config)
        self.inputs: list[FSMInput] = []

    def step(self, inp: FSMInput) -> Any:
        self.inputs.append(inp)
        return super().step(inp)


def safety_cfg() -> dict[str, Any]:
    """TEST values only (the real configs/safety.yaml is human-owned and null)."""
    return {
        "allowed_actions": {"NORMAL": None, "CAUTION": None, "DISTRESS_LATCH": None, "HANDOFF": None},
        "thresholds": {"caution_enter": 0.5, "distress_latch": 0.8, "min_confidence": 0.3},
        "handoff": {"delay_s": 2},
        "caution_relax": {"enabled": True, "below_prob": 0.3, "hold_s": 0},
        "action_policy": {"restructure_states": ["sad"], "restructure_min_prob": 0.6},
        "smoothing": {"method": "ema", "window_s": None, "ema_alpha": 0.5},
        "audio_quality": {"clipping_ratio_max": 0.01, "dropout_max_s": 0.5, "min_rms": 0.01},
        "reason_codes": {"top_k": 3, "min_abs_z": 0.5, "features": {f: f"feature {'abcdefg'[i]}" for i, f in enumerate(FEATURES)}},
        "audit_log": {"enabled": False, "dir": None},
    }


STREAM_CFG = StreamingConfig(sample_rate_hz=SR, window_s=3, hop_s=1, min_voiced_fraction=0.5, clip_level=0.99,
                             confidence="max_state_prob", turns=TurnConfig(gap_s=2, aggregation="mean"))
BASE_CFG = BaselineConfig(frame_period_s=1, warmup_voiced_s=2, min_voiced_s=2, ema_alpha=0.5, min_std_ratio=0.01,
                          clip_z=5)
POP = PopulationStats(FEATURES, mean=np.array([10.0, 4.0, 1.0, 0.5, 10.0, 0.0, 5.0]),
                      std=np.array([2.0, 1.0, 0.5, 0.2, 5.0, 1.0, 2.0]), n_frames=10)


def make_engine(diagnostics: bool | None = None, model: Model | None = None) -> StreamingEngine:
    kw = {} if diagnostics is None else {"diagnostics": diagnostics}
    return StreamingEngine(STREAM_CFG, safety_cfg(), BASE_CFG, POP, features, model or Model(frozenset({6})), vad,
                           **kw)


# borrower: calm speech, rising level, a pause, clipping, loud speech; agent talks in two places
BORROWER = np.concatenate([tone(6, 0.1), tone(4, 0.15), quiet(3), tone(3, 0.2), tone(2, 1.0), tone(4, 0.3),
                           quiet(2), tone(4, 0.12)])
AGENT = np.concatenate([quiet(9), tone(3, 0.2), quiet(10), tone(3, 0.2), quiet(BORROWER.size / SR - 25)])
assert AGENT.size == BORROWER.size


def run_call(eng: StreamingEngine, chunk: int, flag_at_s: float | None = 15.0) -> list[EngineUpdate]:
    # the flag is set at exactly the same sample whatever the chunk size (same input stream)
    ups: list[EngineUpdate] = []
    pos = 0
    flagged = False
    flag_at = None if flag_at_s is None else int(round(flag_at_s * SR))
    while pos < BORROWER.size:
        end = pos + chunk
        if flag_at is not None and not flagged and pos < flag_at < end:
            end = flag_at
        ups += eng.push(BORROWER[pos:end], AGENT[pos:end])
        pos = end
        if flag_at is not None and not flagged and pos >= flag_at:
            flagged = True
            u = eng.set_vulnerability_flag()
            assert u is not None
            ups.append(u)
    return ups


def _audit_view(eng: StreamingEngine) -> list[tuple[Any, ...]]:
    # everything but the wall-clock timestamp and the random session id
    return [tuple(v for k, v in dataclasses.asdict(e).items() if k not in ("timestamp_utc", "session_id"))
            for e in eng.audit_entries]


# ============================================================================ default off
def test_diagnostics_are_off_by_default_and_then_add_nothing() -> None:
    assert inspect.signature(StreamingEngine).parameters["diagnostics"].default is False
    assert inspect.signature(StreamingEngine).parameters["diagnostics"].kind is inspect.Parameter.KEYWORD_ONLY
    assert inspect.signature(engine_from_configs).parameters["diagnostics"].default is False
    eng = make_engine()
    assert eng.diagnostics is False
    ups = run_call(eng, 37)
    assert ups and all(u.diagnostics is None for u in ups)
    assert all("diagnostics" not in repr(u) for u in ups)
    with pytest.raises(TypeError):
        make_engine(diagnostics="yes")  # type: ignore[arg-type]


# ============================================================================ bit-identical
@pytest.mark.parametrize("chunks", [(37, 37), (1, 100), (250, 13)], ids=["same-chunks", "1-vs-100", "250-vs-13"])
def test_outputs_and_fsm_decisions_are_bit_identical_with_diagnostics_on_and_off(
        monkeypatch: pytest.MonkeyPatch, chunks: tuple[int, int]) -> None:
    monkeypatch.setattr(engine_mod, "SafetyFSM", RecordingFSM)
    off, on = make_engine(False), make_engine(True)
    u_off, u_on = run_call(off, chunks[0]), run_call(on, chunks[1])

    # the scenario really covers every path (else the comparison could pass vacuously)
    fails = {u.failure for u in u_off}
    assert {"silence", "audio_quality", "model", None} <= fails, fails
    assert any(u.kind == "vulnerability_flag" for u in u_off)
    assert {u.decision.state.name for u in u_off} & {"CAUTION", "DISTRESS_LATCH", "HANDOFF"}
    assert any(u.reasons for u in u_off) and any(u.baseline_frozen for u in u_off)
    assert any(u.closed_turn is not None for u in u_off)

    assert len(u_off) == len(u_on)
    assert u_off == u_on                                 # every compared field (all but latency / diagnostics)
    assert [repr(u) for u in u_off] == [repr(u) for u in u_on]  # exact float reprs: bit-identical
    for a, b in zip(u_off, u_on):
        assert a.decision == b.decision and repr(a.decision) == repr(b.decision)
        assert a.scores == b.scores and a.smoothed_distress == b.smoothed_distress and a.confidence == b.confidence
        assert a.diagnostics is None and isinstance(b.diagnostics, Diagnostics)
    # the FSM received exactly the same inputs, in the same order
    fi_off, fi_on = off._fsm.inputs, on._fsm.inputs  # type: ignore[attr-defined]
    assert fi_off == fi_on and [repr(i) for i in fi_off] == [repr(i) for i in fi_on]
    assert _audit_view(off) == _audit_view(on)
    # the call state left behind is identical too
    assert np.array_equal(off._baseline.mean, on._baseline.mean) and np.array_equal(off._baseline.std, on._baseline.std)
    assert off.state == on.state and off.baseline_frozen == on.baseline_frozen
    assert len(off.latencies_s) == len(on.latencies_s) == len(u_off)


# ============================================================================ never seen by the safety layer
def test_the_safety_layer_never_receives_diagnostics(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(engine_mod, "SafetyFSM", RecordingFSM)
    seen: list[tuple[str, tuple[Any, ...]]] = []
    real_top, real_record = engine_mod.top_reasons, engine_mod.AuditLog.record

    def top(*args: Any, **kw: Any) -> Any:
        seen.append(("top_reasons", args + tuple(kw.values())))
        return real_top(*args, **kw)

    def record(self: Any, *args: Any, **kw: Any) -> Any:
        seen.append(("audit", args + tuple(kw.values())))
        return real_record(self, *args, **kw)

    monkeypatch.setattr(engine_mod, "top_reasons", top)
    monkeypatch.setattr(engine_mod.AuditLog, "record", record)
    eng = make_engine(True)
    ups = run_call(eng, 50)
    timing_dicts = [u.diagnostics.stage_timings_ms for u in ups]
    fields = {f.name for f in dataclasses.fields(FSMInput)}
    for inp in eng._fsm.inputs:  # type: ignore[attr-defined]
        assert type(inp) is FSMInput and {f.name for f in dataclasses.fields(inp)} == fields
        assert not any(isinstance(getattr(inp, f), Diagnostics) for f in fields)
    for _, args in seen:
        for a in args:
            assert not isinstance(a, Diagnostics) and all(a is not t for t in timing_dicts)
            if isinstance(a, dict):
                assert not set(a) & set(DIAG_STAGES)
    assert {n for n, _ in seen} == {"top_reasons", "audit"}


def test_engine_source_never_passes_diagnostics_to_safety_calls() -> None:
    """Source check: the FSM step, reason codes and audit record calls take no diagnostics value."""
    tree = ast.parse(ENGINE_SRC.read_text(encoding="utf-8"))
    targets = {"step", "top_reasons", "record", "_safe_input"}
    found = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            f = node.func
            name = f.attr if isinstance(f, ast.Attribute) else f.id if isinstance(f, ast.Name) else ""
            if name in targets:
                found += 1
                names = {n.id for a in [*node.args, *(k.value for k in node.keywords)] for n in ast.walk(a)
                         if isinstance(n, ast.Name)}
                assert not names & {"tm", "diag", "timings", "Diagnostics"}, (name, node.lineno, names)
    assert found >= 6


# ============================================================================ the fields
def _keys(u: EngineUpdate) -> tuple[str, ...]:
    return tuple(u.diagnostics.stage_timings_ms)


def test_stage_timings_list_only_the_stages_that_ran() -> None:
    eng = make_engine(True)
    ups = run_call(eng, 50)
    scored = ("window_assembly", "vad", "audio_quality", "egemaps", "baselining", "model", "postprocess", "safety")
    for u in ups:
        tm = u.diagnostics.stage_timings_ms
        assert all(isinstance(v, float) and math.isfinite(v) and v >= 0 for v in tm.values())
        assert list(tm) == [k for k in DIAG_STAGES if k in tm]  # pipeline order
        assert sum(tm.values()) <= u.latency_s * 1000.0 + 1e-6   # measured inside the update's own time
        if u.kind == "vulnerability_flag":
            assert _keys(u) == ("safety",)
        elif u.scored:
            assert _keys(u) == scored
        elif u.failure == "silence":
            assert _keys(u) == ("window_assembly", "vad", "safety")
        elif u.failure == "audio_quality":
            assert _keys(u) == ("window_assembly", "vad", "safety")
        elif u.failure == "model":
            assert _keys(u) == ("window_assembly", "vad", "audio_quality", "egemaps", "baselining", "safety")
    # an input overflow stops before any stage
    eng2 = make_engine(True)
    eng2.push(tone(3, 0.1))
    eng2.note_input_overflow()
    (u,) = eng2.push(tone(1, 0.1))
    assert u.failure == "input_overflow" and _keys(u) == ("safety",)


def test_model_split_is_used_when_reported_else_the_whole_model_call() -> None:
    (u,) = make_engine(True, SplitModel()).push(tone(3, 0.1))
    assert _keys(u) == ("window_assembly", "vad", "audio_quality", "egemaps", "baselining", "wavlm", "fusion_heads",
                        "postprocess", "safety")
    assert u.diagnostics.stage_timings_ms["wavlm"] == 1.25 and u.diagnostics.stage_timings_ms["fusion_heads"] == 0.5
    for bad in (BrokenSplitModel(), WrongKeySplitModel()):
        (v,) = make_engine(True, bad).push(tone(3, 0.1))
        assert v.scored and "model" in v.diagnostics.stage_timings_ms and "wavlm" not in v.diagnostics.stage_timings_ms
        (w,) = make_engine(False, type(bad)()).push(tone(3, 0.1))
        assert v == w  # a broken report changes nothing else


def test_baseline_warmup_done_counts_absorbed_voiced_frames() -> None:
    # warmup_voiced_s = 2 s, one frame per 1 s hop -> done after 2 absorbed frames
    eng = make_engine(True, Model())
    # t=3 voiced (1 frame), t=4..7 silent (do not count), t=8 voiced (2 frames -> done)
    ups = eng.push(np.concatenate([tone(2, 0.1), quiet(4), tone(4, 0.1)]))
    seq = [(u.t_s, u.failure, u.diagnostics.baseline_warmup_done) for u in ups]
    assert [s[1] for s in seq[:5]] == [None, "silence", "silence", "silence", "silence"], seq
    voiced_so_far = 0
    for u in ups:
        if u.scored:
            voiced_so_far += 1
        assert u.diagnostics.baseline_warmup_done is (voiced_so_far >= 2), seq
    assert [s[2] for s in seq[:5]] == [False] * 5 and seq[-1][2] is True

    # frames absorbed while the baseline is frozen (state >= CAUTION) do not count
    class Loud(Model):
        def score(self, *a: Any) -> Scores:
            s = super().score(*a)
            return Scores(s.arousal, s.valence, s.state_probs, 0.9)

    eng = make_engine(True, Loud())
    ups = eng.push(tone(10, 0.1))
    assert ups[0].decision.state.name != "NORMAL" and all(u.baseline_frozen for u in ups[1:])
    assert all(u.diagnostics.baseline_warmup_done is False for u in ups)


def test_top_deviations_are_the_five_largest_of_the_reason_code_set(monkeypatch: pytest.MonkeyPatch) -> None:
    given: list[dict[str, float]] = []
    real_top = engine_mod.top_reasons

    def top(deviations: Any, cfg: Any) -> Any:
        given.append(dict(deviations))
        return real_top(deviations, cfg)

    monkeypatch.setattr(engine_mod, "top_reasons", top)
    eng = make_engine(True)
    ups = run_call(eng, 50, flag_at_s=None)
    scored = [u for u in ups if u.scored]
    assert len(scored) == len(given)
    assert any(len(d) > 5 for d in given)               # truncation really happens
    assert any(len(d) == 0 for d in given)              # early windows: population fallback -> none
    assert any("f6" not in d and len(d) > 0 for d in given)  # missing feature excluded
    for u, dev in zip(scored, given):
        top5 = u.diagnostics.top_deviations
        want = tuple(sorted(dev.items(), key=lambda kv: (-abs(kv[1]), kv[0]))[:5])
        assert top5 == want and len(top5) <= 5
        assert all(isinstance(n, str) and isinstance(z, float) for n, z in top5)
    for u in ups:
        if not u.scored:
            assert u.diagnostics.top_deviations is None


def test_engine_from_configs_passes_the_flag(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    pop_path = POP.save(tmp_path / "pop.json")
    model_cfg = {"window": {"length_s": 3, "hop_s": 1},
                 "baselining": {"enabled": True, "warmup_voiced_s": 2, "ema_alpha": 0.5, "min_voiced_s": 2,
                                "min_std_ratio": 0.01, "clip_z": 5, "population_stats_path": str(pop_path),
                                "apply_to": "egemaps_only"}}
    data_cfg = {"audio": {"sample_rate_hz": SR}}
    streaming_cfg = {"vad": {"min_voiced_fraction": 0.5}, "audio_quality": {"clip_level": 0.99},
                     "model": {"confidence": "max_state_prob"}, "turns": {"gap_s": 2, "aggregation": "mean"}}
    try:
        on = engine_from_configs(model_cfg, data_cfg, safety_cfg(), streaming_cfg, Model(), features=features,
                                 vad=vad, diagnostics=True)
    except (ValueError, TypeError, KeyError) as exc:  # the TEST configs above must be complete
        pytest.fail(f"test configs rejected: {exc}")
    off = engine_from_configs(model_cfg, data_cfg, safety_cfg(), streaming_cfg, Model(), features=features, vad=vad)
    assert on.diagnostics is True and off.diagnostics is False
    (a,), (b,) = on.push(tone(3, 0.1)), off.push(tone(3, 0.1))
    assert a == b and a.diagnostics is not None and b.diagnostics is None


# ============================================================================ overhead (measured, not claimed)
def _timed_run(diagnostics: bool, audio: np.ndarray) -> float:
    eng = make_engine(diagnostics, Model())
    t0 = time.perf_counter()
    eng.push(audio)
    return time.perf_counter() - t0


def test_timing_hooks_add_negligible_overhead(capsys: pytest.CaptureFixture[str]) -> None:
    audio = np.tile(np.concatenate([tone(5, 0.1), tone(5, 0.2), quiet(2)]), 6)  # 70 updates, fast fakes
    n_updates = len(make_engine(False).push(audio))
    for d in (False, True):
        _timed_run(d, audio)  # warm-up
    off = min(_timed_run(False, audio) for _ in range(7))
    on = min(_timed_run(True, audio) for _ in range(7))
    per_update_us = (on - off) / n_updates * 1e6
    with capsys.disabled():
        print(f"\n[diagnostics overhead] {n_updates} updates with FAKE (fast) stages: off {off * 1e3:.2f} ms, "
              f"on {on * 1e3:.2f} ms, difference {per_update_us:.1f} us per update "
              f"({(on - off) / off * 100:.1f}% of this fake pipeline)")
    # generous bound so a busy machine cannot fail it; it is still tiny against a 500 ms update budget
    assert per_update_us < 1000.0


# ============================================================================ torch adapter split
def test_torch_adapter_reports_its_split_per_thread() -> None:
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
    fusion = FusionModel(FusionConfig(input_dim_a=32, input_dim_b=7, proj_dim_a=4, proj_dim_b=4, hidden_dim=8,
                                      dropout=0.1, num_states=2, seed=0))
    adapter = TorchFusionAdapter(branch, fusion, ("calm", "sad"))
    assert adapter.stage_timings_ms() == {}
    x = np.tile(tone(3, 0.1), 4)
    z, miss = np.zeros(7), np.zeros(7, dtype=bool)
    s1 = adapter.score(x, SR, z, miss, True)
    t = adapter.stage_timings_ms()
    assert set(t) == {"wavlm", "fusion_heads"} and all(v >= 0 and math.isfinite(v) for v in t.values())
    other: list[Any] = []
    th = threading.Thread(target=lambda: other.append(adapter.stage_timings_ms()))
    th.start()
    th.join()
    assert other == [{}]  # another thread sees only its own calls
    with pytest.raises(ValueError):
        adapter.score(np.full(1200, np.nan, dtype=np.float32), SR, z, miss, True)
    assert adapter.stage_timings_ms() == {}  # a failed call leaves no stale timings
    assert adapter.score(x, SR, z, miss, True) == s1  # timing does not change the scores

    # in an engine with diagnostics: the split replaces "model"
    cfg = StreamingConfig(sample_rate_hz=400, window_s=3, hop_s=1, min_voiced_fraction=0.5, clip_level=0.99,
                          confidence="max_state_prob", turns=TurnConfig(gap_s=2, aggregation="mean"))
    base = BaselineConfig(frame_period_s=1, warmup_voiced_s=2, min_voiced_s=2, ema_alpha=0.5, min_std_ratio=0.01,
                          clip_z=5)
    loud = np.full(1600, 0.1, dtype=np.float32)
    loud[1::2] = -0.1
    outs = []
    for d in (True, False):
        eng = StreamingEngine(cfg, safety_cfg(), base, POP, features, adapter, vad, diagnostics=d)
        outs.append(eng.push(loud))
    assert outs[0] == outs[1] and all(u.scored for u in outs[0])
    assert all({"wavlm", "fusion_heads"} <= set(u.diagnostics.stage_timings_ms)
               and "model" not in u.diagnostics.stage_timings_ms for u in outs[0])


# ============================================================================ safety layer untouched (keep last)
def test_zz_safety_layer_files_are_unchanged_by_this_test_run() -> None:
    assert _safety_hashes() == SAFETY_BEFORE
