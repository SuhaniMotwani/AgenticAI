"""End-of-stream flush (A1d): the final partial window, scored like training scores it.

1. streaming/windows.py re-implements the training tail rule (inference may not import training
   code). These tests import the training originals (src/vaani/training/pipeline.py
   ``window_specs`` + ``frame``) and prove both give IDENTICAL windows, padding and masks on
   synthetic input, and that the engine hands the model exactly those arrays.
2. The flushed window passes through the same smoothing and safety FSM as every other window,
   is marked ``final_partial_window``, obeys training's keep/drop rule, and is reached from every
   runner (array source, file replay, microphone stop) through ``run_source``.

Synthetic audio only, at the TINY test sample rate of tests/test_streaming_engine.py (100 Hz).
"""

from __future__ import annotations

import dataclasses
import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pytest

import test_streaming_engine as SE
from vaani.safety.actions import SafetyState, is_escalation
from vaani.streaming.aggregation import SmoothingConfig, SmoothingState, smooth_step
from vaani.streaming.engine import StreamingEngine
from vaani.streaming.scoring import Scores
from vaani.streaming.sources import ArraySource, run_source
from vaani.streaming.windows import final_partial_window, pad_window
from vaani.training.pipeline import frame, window_specs

SR, W, H = SE.SR, SE.W, SE.H


# ============================================================================ 1. same rule as training
GEOMETRIES = [(300, 100, 100), (7, 3, 1), (5, 5, 1), (6, 4, 1), (48000, 16000, 16000)]


def _lengths(window: int, hop: int) -> list[int]:
    small = list(range(1, 4 * window + 2 * hop + 2)) if window < 1000 else []
    edges = [1, hop - 1, hop, hop + 1, window - 1, window, window + 1, window + hop - 1, window + hop,
             window + hop + 1, 2 * window + 3, 7 * window + 5 * hop + 11]
    return sorted({n for n in small + edges if n >= 1})


@pytest.mark.parametrize("window,hop,sr", GEOMETRIES)
def test_tail_span_equals_training_window_specs(window: int, hop: int, sr: int) -> None:
    for n in _lengths(window, hop):
        specs = window_specs(n, window, hop, sr)
        # The engine's full windows end at window, window + hop, ... <= n.
        engine_full = [(e - window, e) for e in range(window, n + 1, hop)]
        train_full = [(s.start, s.end) for s in specs if s.end - s.start == window]
        train_tail = [(s.start, s.end) for s in specs if s.end - s.start < window]
        assert engine_full == train_full, n
        assert len(train_tail) <= 1 and (not train_tail or specs[-1].end == n), n
        assert final_partial_window(n, window, hop) == (train_tail[0] if train_tail else None), n


@pytest.mark.parametrize("window,hop,sr", GEOMETRIES[:4])
def test_padding_and_mask_equal_training_frame(window: int, hop: int, sr: int) -> None:
    rng = np.random.default_rng(1234)
    for n in _lengths(window, hop):
        audio = rng.uniform(-1, 1, n).astype(np.float32)
        specs = window_specs(n, window, hop, sr)
        t_audio, t_mask = frame(audio, specs, window)
        span = final_partial_window(n, window, hop)
        if span is None:
            assert all(s.end - s.start == window for s in specs)
            continue
        p_audio, p_mask = pad_window(audio[span[0]:span[1]], window)
        assert p_audio.dtype == t_audio.dtype and p_mask.dtype == t_mask.dtype
        assert p_audio.tobytes() == t_audio[-1].tobytes(), n
        assert np.array_equal(p_mask, t_mask[-1]), n


def test_window_helpers_refuse_bad_input() -> None:
    assert final_partial_window(0, 3, 1) is None
    for bad in [(3.0, 3, 1), (True, 3, 1), (3, 0, 1), (3, 3, 0)]:
        with pytest.raises((TypeError, ValueError)):
            final_partial_window(*bad)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        pad_window(np.zeros(4, np.float32), 3)


# ============================================================================ fakes
class PartialModel(SE.FakeModel):
    """FakeModel that declares the partial-window capability and records audio and mask."""

    supports_partial_windows = True

    def __init__(self, distress: Callable[[int], float] | float = 0.1, min_samples: int = 1) -> None:
        super().__init__(SE.Faults())
        self.min_samples = min_samples
        self.seen: list[tuple[np.ndarray, np.ndarray | None]] = []
        self._d = distress

    def score(self, audio: np.ndarray, sr: int, z: np.ndarray, missing: np.ndarray, voiced: bool,
              *, mask: np.ndarray | None = None) -> Scores:
        self.seen.append((audio.copy(), None if mask is None else mask.copy()))
        self.distress = self._d(len(self.seen) - 1) if callable(self._d) else self._d
        return super().score(audio, sr, z, missing, voiced)


def voiced_noise(n: int, seed: int = 0) -> np.ndarray:
    """Synthetic 'speech' above the fake VAD level, no exact zeros, no clipping."""
    rng = np.random.default_rng(seed)
    return (rng.choice([-1.0, 1.0], n) * rng.uniform(0.06, 0.5, n)).astype(np.float32)


@pytest.fixture
def rig(make_rig: Callable[..., SE.Rig]) -> Callable[..., SE.Rig]:
    def build(model: PartialModel | None = None, **overrides: Any) -> SE.Rig:
        return make_rig(safety=SE.safety_cfg(**overrides), model=model or PartialModel())

    return build


make_rig = SE.make_rig  # reuse the engine test fixture (real FSM that records its inputs)


# ============================================================================ 2. engine flush
@pytest.mark.parametrize("n", [1, 50, 299, 300, 301, 350, 399, 400, 450, 1049])
def test_engine_hands_the_model_exactly_the_training_windows(rig: Callable[..., SE.Rig], n: int) -> None:
    audio = voiced_noise(n, seed=n)
    r = rig()
    ups = run_source(r.engine, ArraySource(audio, None, chunk_samples=37)).updates
    specs = window_specs(n, W, H, SR)
    t_audio, t_mask = frame(audio, specs, W)
    assert len(r.model.seen) == len(specs) == len(ups)
    for i, (a, m) in enumerate(r.model.seen):
        assert a.tobytes() == t_audio[i].tobytes()
        full = specs[i].end - specs[i].start == W
        assert (m is None) if full else np.array_equal(m, t_mask[i])
        assert ups[i].final_partial_window is (not full)
    assert [u.t_s for u in ups] == [s.end / SR for s in specs]


def test_short_clip_gets_exactly_one_update_marked_final(rig: Callable[..., SE.Rig]) -> None:
    r = rig()
    seen: list[Any] = []
    res = run_source(r.engine, ArraySource(voiced_noise(180), None, chunk_samples=50), on_update=seen.append)
    assert len(res.updates) == 1 and seen == list(res.updates)
    u = res.updates[0]
    assert (u.index, u.kind, u.t_s, u.final_partial_window, u.scored) == (0, "window", 1.8, True, True)
    assert r.model.seen[0][0].size == W and int(r.model.seen[0][1].sum()) == 180
    assert len(r.fsm_inputs) == 1 and r.fsm_inputs[0].t_s == 1.8
    assert len(r.engine.audit_entries) == 1


def test_no_flush_update_when_the_stream_ends_on_a_window(rig: Callable[..., SE.Rig]) -> None:
    for n in (300, 400, 700):
        r = rig()
        ups = run_source(r.engine, ArraySource(voiced_noise(n), None, chunk_samples=100)).updates
        assert len(ups) == (n - W) // H + 1 and not any(u.final_partial_window for u in ups)
    r = rig()
    assert r.engine.flush() is None and r.fsm_inputs == []  # nothing received at all


def test_flush_goes_through_smoothing_and_the_fsm(rig: Callable[..., SE.Rig]) -> None:
    raw = [0.2, 0.4, 0.9]  # two full windows, then the final partial window
    r = rig(PartialModel(lambda i: raw[i]), **{"smoothing.method": "ema", "smoothing.ema_alpha": 0.5})
    ups = run_source(r.engine, ArraySource(voiced_noise(450), None, chunk_samples=64)).updates
    assert [u.final_partial_window for u in ups] == [False, False, True]
    cfg, st, expected = SmoothingConfig("ema", ema_alpha=0.5), SmoothingState(), []
    for t, p in zip([3.0, 4.0, 4.5], raw):
        st, s = smooth_step(st, t, p, cfg)
        expected.append(s)
    assert [u.smoothed_distress for u in ups] == pytest.approx(expected)
    tail = ups[-1]
    assert tail.scores.distress_prob == 0.9 and tail.smoothed_distress != 0.9  # type: ignore[union-attr]
    assert r.fsm_inputs[-1].distress_prob == tail.smoothed_distress  # the FSM got the SMOOTHED value
    assert r.fsm_inputs[-1].t_s == 4.5 and r.fsm_inputs[-1].audio_quality_ok is True
    # smoothed 0.2 -> 0.3 -> 0.6: CAUTION (>= 0.5) entered on the final partial window, not latched (< 0.8)
    assert [u.decision.state for u in ups] == [SafetyState.NORMAL, SafetyState.NORMAL, SafetyState.CAUTION]
    assert [e.state for e in r.engine.audit_entries] == [u.decision.state.name for u in ups]


def test_flush_can_latch_and_cannot_unlatch_or_escalate(rig: Callable[..., SE.Rig]) -> None:
    r = rig(PartialModel(lambda i: [0.1, 0.95][i]))
    ups = run_source(r.engine, ArraySource(voiced_noise(350), None, chunk_samples=350)).updates
    assert [u.decision.state for u in ups] == [SafetyState.NORMAL, SafetyState.DISTRESS_LATCH]
    assert ups[-1].final_partial_window and not is_escalation(ups[-1].decision.action)

    r = rig(PartialModel(lambda i: [0.95, 0.0][i]))
    ups = run_source(r.engine, ArraySource(voiced_noise(350), None, chunk_samples=350)).updates
    assert ups[0].decision.state == SafetyState.DISTRESS_LATCH
    assert ups[1].final_partial_window and ups[1].decision.state >= SafetyState.DISTRESS_LATCH
    assert not any(is_escalation(u.decision.action) for u in ups)


def test_silent_or_bad_tail_takes_the_safe_branch(rig: Callable[..., SE.Rig]) -> None:
    # 550 samples: full windows end 300, 400, 500; the tail [300, 550) is all silence
    audio = np.concatenate([voiced_noise(300), SE.silence(2.5)])
    r = rig()
    ups = run_source(r.engine, ArraySource(audio, None, chunk_samples=100)).updates
    tail = ups[-1]
    assert (len(ups), tail.t_s) == (4, 5.5)
    assert tail.final_partial_window and not tail.scored and tail.failure == "silence"
    assert tail.decision.safe_branch and r.fsm_inputs[-1].confidence is None
    assert len(r.model.seen) == sum(u.scored for u in ups)  # the model never saw the silent tail

    r = rig()
    r.engine.push(voiced_noise(350))
    r.engine.note_input_overflow()
    tail = r.engine.flush()
    assert tail is not None and tail.final_partial_window and tail.failure == "input_overflow"
    assert tail.decision.safe_branch

    clipped = voiced_noise(350)
    clipped[300:] = 1.0
    r = rig()
    tail = run_source(r.engine, ArraySource(clipped, None, chunk_samples=100)).updates[-1]
    assert tail.final_partial_window and tail.failure == "audio_quality" and "clipping" in tail.failure_detail


def test_tail_with_too_few_real_samples_is_dropped_like_training(rig: Callable[..., SE.Rig]) -> None:
    # training's usable_windows drops a voiced window with fewer than min_samples real samples
    # 350 samples: one full window [0, 300), tail [100, 350) = 250 real samples
    r = rig(PartialModel(min_samples=251))
    ups = run_source(r.engine, ArraySource(voiced_noise(350), None, chunk_samples=100)).updates
    assert len(ups) == 1 and not ups[0].final_partial_window and len(r.fsm_inputs) == 1
    r = rig(PartialModel(min_samples=250))
    ups = run_source(r.engine, ArraySource(voiced_noise(350), None, chunk_samples=100)).updates
    assert len(ups) == 2 and ups[-1].final_partial_window and ups[-1].scored


def test_models_without_the_capability_get_no_flush(make_rig: Callable[..., SE.Rig]) -> None:
    r = make_rig()  # the plain FakeModel: no supports_partial_windows
    assert run_source(r.engine, ArraySource(voiced_noise(350), None, chunk_samples=100)).updates[-1].t_s == 3.0
    m = PartialModel()
    m.supports_partial_windows = "yes"  # type: ignore[assignment]  # only the literal True counts
    r = make_rig(model=m)
    assert run_source(r.engine, ArraySource(voiced_noise(180), None, chunk_samples=100)).updates == ()


def test_flush_once_then_no_more_audio(rig: Callable[..., SE.Rig]) -> None:
    r = rig()
    r.engine.push(voiced_noise(350))
    assert r.engine.flush() is not None
    n_fsm = len(r.fsm_inputs)
    assert r.engine.flush() is None and len(r.fsm_inputs) == n_fsm
    with pytest.raises(RuntimeError):
        r.engine.push(voiced_noise(10))
    r.engine.finish()
    with pytest.raises(RuntimeError):
        r.engine.flush()


def test_flush_output_does_not_depend_on_chunk_size(rig: Callable[..., SE.Rig]) -> None:
    audio = voiced_noise(1234, seed=7)
    runs = [list(run_source(rig().engine, ArraySource(audio, None, chunk_samples=c)).updates) for c in (1, 37, 1234)]
    assert runs[0] == runs[1] == runs[2] and runs[0][-1].final_partial_window


def test_microphone_stop_flushes_the_partial_window(rig: Callable[..., SE.Rig], monkeypatch: pytest.MonkeyPatch) -> None:
    from vaani.streaming.mic_runner import run_microphone

    monkeypatch.setitem(sys.modules, "sounddevice", SE._fake_sounddevice(voiced_noise(700)[:, None]))
    r = rig()
    res = run_microphone(r.engine, block_s=1.0, max_blocks=2)  # stopped after 2 s, before the first full window
    assert [(u.t_s, u.final_partial_window, u.scored) for u in res.updates] == [(2.0, True, True)]


def test_file_replay_flushes_the_partial_window(rig: Callable[..., SE.Rig], tmp_path: Path) -> None:
    from vaani.streaming.file_runner import replay_file

    audio = voiced_noise(450)
    SE._write_call(tmp_path / "mono.wav", audio, None)
    res = replay_file(tmp_path / "mono.wav", rig().engine, chunk_samples=128)
    mem = run_source(rig().engine, ArraySource(audio, None, 100))
    assert list(res.updates) == list(mem.updates) and res.updates[-1].final_partial_window


def test_flush_with_agent_channel_and_diagnostics(make_rig: Callable[..., SE.Rig]) -> None:
    faults = SE.Faults()
    eng = StreamingEngine(SE.STREAM_CFG, SE.safety_cfg(), SE.BASE_CFG, SE.POP, SE.make_features(faults),
                          PartialModel(), SE.make_vad(faults), diagnostics=True)
    b = voiced_noise(350)
    ups = run_source(eng, ArraySource(b, SE.silence(3.5), chunk_samples=100)).updates
    tail = ups[-1]
    assert tail.final_partial_window and tail.scored and tail.agent_speech is False
    assert tail.diagnostics is not None and "model" in tail.diagnostics.stage_timings_ms


# ============================================================================ PyTorch adapter
def test_torch_adapter_passes_the_mask_to_wavlm_as_training_does() -> None:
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
    assert adapter.supports_partial_windows is True and adapter.min_samples == branch.min_samples() > 1

    padded, mask = pad_window(voiced_noise(900), 1200)
    z, missing = np.array([0.5, -1.0]), np.array([False, True])
    got = adapter.score(padded, 400, z, missing, True, mask=mask)
    with torch.inference_mode():  # training's call: wavlm(waveform, mask), then the fusion heads
        emb = branch(torch.from_numpy(padded).unsqueeze(0), torch.from_numpy(mask).unsqueeze(0))
        out = fusion(emb, torch.as_tensor(z, dtype=torch.float32).unsqueeze(0),
                     torch.as_tensor(missing).unsqueeze(0), torch.tensor([True]))
    assert got.distress_prob == pytest.approx(float(out.distress_prob[0]), abs=1e-7)
    assert list(got.state_probs.values()) == pytest.approx(out.state_probs[0].tolist(), abs=1e-7)

    bad_masks = [mask.astype(np.int8), mask[:-1], np.zeros_like(mask), np.concatenate([[False], mask[:-1]])]
    for bad in bad_masks:
        with pytest.raises(ValueError):
            adapter.score(padded, 400, z, missing, True, mask=bad)

    # In the engine (400 Hz: W = 1200, H = 400): 2100 samples -> full windows end 1200, 1600, 2000;
    # the tail is [1200, 2100) = 900 real samples >= the conv minimum (400).
    cfg = dataclasses.replace(SE.STREAM_CFG, sample_rate_hz=400)
    faults = SE.Faults()
    eng = StreamingEngine(cfg, SE.safety_cfg(**{"thresholds.min_confidence": 0.0}), SE.BASE_CFG, SE.POP,
                          SE.make_features(faults), adapter, SE.make_vad(faults))
    ups = run_source(eng, ArraySource(voiced_noise(2100), None, chunk_samples=500)).updates
    assert [(u.t_s, u.final_partial_window) for u in ups] == [(3.0, False), (4.0, False), (5.0, False),
                                                              (5.25, True)]
    assert all(u.scored for u in ups)
