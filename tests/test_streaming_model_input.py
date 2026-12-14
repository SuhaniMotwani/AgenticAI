"""Engine ``model_input`` option (D4c): default unchanged; "population" = training's baselining.

Reuses the synthetic rig of tests/test_streaming_engine.py (100 Hz audio, fake VAD, features and
model, TEST safety config). No audio file, dataset or checkpoint is read.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

import test_streaming_engine as E
from vaani.demo import adapter as A
from vaani.features.baseline import CallBaseline
from vaani.safety.actions import SafetyState, is_escalation
from vaani.safety.reason_codes import NO_NOTABLE_CHANGE, ReasonCodeConfig, format_reasons, top_reasons
from vaani.streaming.engine import MODEL_INPUT_CALL, MODEL_INPUT_POPULATION, MODEL_INPUTS, StreamingEngine
from vaani.streaming.sources import ArraySource, run_source


def _call() -> np.ndarray:
    # loudness changes so the caller baseline becomes reliable for feat_loud and differs from POP
    return np.concatenate([E.speech(3, 0.1), E.speech(2, 0.2), E.speech(3, 0.15), E.speech(2, 0.3),
                           E.silence(2), E.speech(3, 0.12)])


def _engine(model: E.FakeModel, *, safety: dict[str, Any] | None = None, diagnostics: bool = False,
            script: list[dict[str, float]] | None = None, **kw: Any) -> tuple[StreamingEngine, list[dict[str, float]]]:
    feats: list[dict[str, float]] = []
    inner = E.make_features(model.faults, script)

    def features(x: np.ndarray, sr: int) -> dict[str, float]:
        f = inner(x, sr)
        feats.append(dict(f))
        return f

    eng = StreamingEngine(E.STREAM_CFG, safety or E.safety_cfg(), E.BASE_CFG, E.POP, features, model,
                          E.make_vad(model.faults), diagnostics=diagnostics, **kw)
    return eng, feats


def _view(updates: list[Any]) -> list[tuple[Any, ...]]:
    return [(u.t_s, u.decision.state.name, u.decision.action_name, u.scored, u.failure, u.smoothed_distress,
             u.confidence, tuple((r.feature, r.z) for r in u.reasons) if u.reasons else (), u.reason_text,
             u.baseline_frozen,
             # diagnostics without the wall-clock timings (they differ run to run), but with their keys
             None if u.diagnostics is None else (tuple(u.diagnostics.stage_timings_ms),
                                                 u.diagnostics.baseline_warmup_done, u.diagnostics.top_deviations))
            for u in updates]


def _vec(f: dict[str, float]) -> np.ndarray:
    return np.array([f[n] for n in E.POP.feature_names], dtype=np.float64)


@pytest.mark.parametrize("diagnostics", [False, True])
def test_default_is_the_call_baseline_and_bit_identical_to_naming_it(diagnostics: bool) -> None:
    runs = []
    for kw in ({}, {"model_input": MODEL_INPUT_CALL}):
        model = E.FakeModel(E.Faults(), fn=lambda a, z: float(np.clip(0.2 + 0.05 * z[0], 0, 1)))
        eng, feats = _engine(model, diagnostics=diagnostics, **kw)
        res = run_source(eng, ArraySource(_call(), None, 37))
        runs.append((_view(list(res.updates)), [(c["z"].tobytes(), c["missing"].tobytes()) for c in model.calls],
                     E._audit_view(eng), feats))
    assert runs[0] == runs[1]
    # and the model really got the CALLER baseline: a CallBaseline fed the same features in order
    (_, zs, _, feats) = runs[0]
    ref = CallBaseline(E.BASE_CFG, E.POP)
    want = [ref.update(_vec(f), True).z.tobytes() for f in feats]  # NORMAL throughout: never frozen
    assert [z for z, _ in zs] == want
    pop_only = [CallBaseline(E.BASE_CFG, E.POP).update(_vec(f), True).z.tobytes() for f in feats]
    assert [z for z, _ in zs] != pop_only  # the caller baseline did take over for some windows


def test_population_input_is_trainings_fresh_baseline_on_every_window() -> None:
    model = E.FakeModel(E.Faults(), fn=lambda a, z: float(np.clip(0.2 + 0.05 * z[0], 0, 1)))
    eng, feats = _engine(model, diagnostics=True, model_input=MODEL_INPUT_POPULATION)
    ups = list(run_source(eng, ArraySource(_call(), None, 37)).updates)
    assert len(model.calls) == len(feats) > 5
    for c, f in zip(model.calls, feats):
        fresh = CallBaseline(E.BASE_CFG, E.POP).update(_vec(f), True)  # training's feature-provider rule
        assert c["z"].tobytes() == fresh.z.tobytes() and c["missing"].tobytes() == fresh.missing.tobytes()
        want = np.clip((_vec(f) - E.POP.mean) / E.POP.std, -E.BASE_CFG.clip_z, E.BASE_CFG.clip_z)
        np.testing.assert_allclose(c["z"], want)
    scored = [u for u in ups if u.scored]
    # D4d: reason codes come from the model's own population z-scores (every non-missing feature),
    # through the safety layer's unchanged top_reasons; top_deviations from the same values
    rcfg = ReasonCodeConfig.from_dict(E.safety_cfg())
    for u, c in zip(scored, model.calls):
        devs = {n: float(c["z"][i]) for i, n in enumerate(E.POP.feature_names) if not c["missing"][i]}
        assert u.reasons == top_reasons(devs, rcfg)
        ranked = sorted(devs.items(), key=lambda kv: (-abs(kv[1]), kv[0]))
        assert u.diagnostics.top_deviations == tuple(ranked[:5])
    assert any(u.reasons for u in scored)
    assert all(u.diagnostics.baseline_warmup_done is False for u in ups)
    assert [u.failure for u in ups] == [u.failure for u in _default_updates()]  # same gating (VAD, quality)


def test_default_reason_codes_still_use_only_caller_baseline_deviations() -> None:
    model = E.FakeModel(E.Faults(), fn=lambda a, z: 0.1)
    eng, feats = _engine(model, diagnostics=True)
    ups = [u for u in run_source(eng, ArraySource(_call(), None, 37)).updates if u.scored]
    rcfg = ReasonCodeConfig.from_dict(E.safety_cfg())
    ref = CallBaseline(E.BASE_CFG, E.POP)  # NORMAL throughout: never frozen
    saw_fallback = False
    for u, f in zip(ups, feats):
        fr = ref.update(_vec(f), True)
        saw_fallback |= bool(fr.fallback.any())
        devs = {n: float(fr.z[i]) for i, n in enumerate(E.POP.feature_names) if not fr.missing[i] and not fr.fallback[i]}
        assert u.reasons == top_reasons(devs, rcfg)
        assert u.reason_text == format_reasons(u.reasons)
    assert saw_fallback  # the rule was exercised: fallback features gave no reasons


def _adapter_updates(model_input: str, script: list[dict[str, float]] | None = None) -> tuple[list[Any], list[dict]]:
    model = E.FakeModel(E.Faults(), fn=lambda a, z: 0.1)
    eng, _ = _engine(model, model_input=model_input, script=script)
    got: list[Any] = []
    orig = eng.push

    def push(*a: Any, **k: Any) -> Any:  # keep the EngineUpdates as well as the dicts
        out = orig(*a, **k)
        got.extend(out)
        return out

    eng.push = push  # type: ignore[method-assign]
    names = model.state_names
    ctx = A.ClipContext("a", A.SOURCE_ENGINE, "test", names, names, (), 3.0, None)
    dicts: list[dict] = []
    A.run_engine_clip(eng, ArraySource(_call(), None, 37), ctx, dicts.append, realtime=False)
    return got, dicts


def test_adapter_text_is_unchanged_for_the_caller_baseline_and_labelled_for_population() -> None:
    ups, ds = _adapter_updates(MODEL_INPUT_CALL)
    assert [d["reason_text"] for d in ds[:len(ups)]] == [u.reason_text for u in ups]  # the safety layer's text
    assert any(d["reason_text"] == NO_NOTABLE_CHANGE for d in ds)
    # bit-identical: naming the default changes no update dict (latency aside, it is wall-clock)
    names = ("calm", "sad")
    ctx = A.ClipContext("a", A.SOURCE_ENGINE, "test", names, names, (), 3.0, None)
    for u in ups:
        a = A.update_to_dict(u, ctx, new_audit=[])
        b = A.update_to_dict(u, ctx, new_audit=[], model_input=MODEL_INPUT_CALL)
        assert a == b

    ups, ds = _adapter_updates(MODEL_INPUT_POPULATION)
    with_reasons = [(u, d) for u, d in zip(ups, ds) if u.reasons]
    assert with_reasons
    for u, d in with_reasons:
        assert d["fsm_reason_codes"] == [r.text for r in u.reasons]  # copied, never recomputed
        assert d["reason_text"] == ", ".join(r.text for r in u.reasons) + " (compared with typical speakers)"
    assert all(d["reason_text"] == A.POPULATION_NO_CHANGE for u, d in zip(ups, ds) if not u.reasons)


def test_population_empty_case_says_typical_speaker_not_caller_baseline() -> None:
    at_mean = [{"feat_loud": 10.0, "feat_voiced": 0.5}] * 40  # exactly the population means: z = 0
    ups, ds = _adapter_updates(MODEL_INPUT_POPULATION, at_mean)
    assert ups and all(u.reasons == () for u in ups)
    assert all(d["reason_text"] == "no notable change compared with a typical speaker" for d in ds)
    assert all(d["fsm_reason_codes"] == [] for d in ds)
    assert all("caller baseline" not in d["reason_text"] for d in ds)


def _default_updates() -> list[Any]:
    model = E.FakeModel(E.Faults(), fn=lambda a, z: float(np.clip(0.2 + 0.05 * z[0], 0, 1)))
    eng, _ = _engine(model, diagnostics=True)
    return list(run_source(eng, ArraySource(_call(), None, 37)).updates)


def test_population_input_leaves_the_safety_path_unchanged() -> None:
    # a model whose output ignores z: both settings must give the same states, actions and audit
    script = [(0.1, 0.1), (0.6, 0.1), (0.85, 0.1), (0.95, 0.7), (0.1, 0.7), (0.9, 0.9), (0.1, 0.1)] * 3
    out = []
    for mi in MODEL_INPUTS:
        eng, _ = _engine(E.scripted_model(script), model_input=mi)
        res = list(run_source(eng, ArraySource(_call(), None, 50)).updates)
        out.append(([(u.t_s, u.decision.state.name, u.decision.action_name, u.decision.safe_branch,
                      u.smoothed_distress, u.baseline_frozen) for u in res],
                    [(e.state, e.action, e.safe_branch) for e in eng.audit_entries]))
        latch = next(i for i, u in enumerate(res) if u.decision.state >= SafetyState.DISTRESS_LATCH)
        assert not any(is_escalation(u.decision.action) for u in res[latch:])
    assert out[0] == out[1]


def test_demo_option_defaults_to_population_the_engine_to_the_call_baseline_and_notes_say_so() -> None:
    from vaani.demo import adapter as A
    from vaani.demo import server as S

    # D5: the demo server (and run_demo.py, which calls it) defaults to population; the engine does not
    assert S.parse_args(["--source", "fixture"]).model_input == MODEL_INPUT_POPULATION
    call = S.parse_args(["--source", "fixture", "--model-input", "call_baseline"])
    assert call.model_input == MODEL_INPUT_CALL and S._engine_notes(call) == [S.UNCALIBRATED_NOTE]
    pop = S.parse_args(["--source", "fixture", "--model-input", "population"])
    assert S._engine_notes(pop) == [S.UNCALIBRATED_NOTE, S.POPULATION_INPUT_NOTE]
    assert S._engine_notes(S.parse_args(["--source", "fixture"])) == [S.UNCALIBRATED_NOTE, S.POPULATION_INPUT_NOTE]
    assert S.UNCALIBRATED_NOTE == ("Thresholds are provisional: chosen on validation joined calls of acted speech, "
                                   "not calibrated on real calls.")
    with pytest.raises(SystemExit):
        S.parse_args(["--source", "fixture", "--model-input", "train"])
    cfgs = A.read_configs(E.CONFIGS)
    names, _, _ = A.state_coverage(cfgs["states_mapping"])
    for mi in MODEL_INPUTS:  # passed through to the engine (stand-in model; nothing is scored)
        eng = A.new_engine(cfgs, A._PreflightModel(names), E.ROOT, features=lambda x, sr: {}, model_input=mi)
        assert eng._model_input == mi
    assert A.new_engine(cfgs, A._PreflightModel(names), E.ROOT, features=lambda x, sr: {})._model_input == \
        MODEL_INPUT_CALL


@pytest.mark.parametrize("bad", ["", "train", "POPULATION", None, 1])
def test_unknown_model_input_is_refused(bad: Any) -> None:
    with pytest.raises(ValueError, match="model_input"):
        _engine(E.FakeModel(E.Faults()), model_input=bad)
