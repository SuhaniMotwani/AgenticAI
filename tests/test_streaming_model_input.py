"""Engine ``model_input`` option (D4c): default unchanged; "population" = training's baselining.

Reuses the synthetic rig of tests/test_streaming_engine.py (100 Hz audio, fake VAD, features and
model, TEST safety config). No audio file, dataset or checkpoint is read.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

import test_streaming_engine as E
from vaani.features.baseline import CallBaseline
from vaani.safety.actions import SafetyState, is_escalation
from vaani.streaming.engine import MODEL_INPUT_CALL, MODEL_INPUT_POPULATION, MODEL_INPUTS, StreamingEngine
from vaani.streaming.sources import ArraySource, run_source


def _call() -> np.ndarray:
    # loudness changes so the caller baseline becomes reliable for feat_loud and differs from POP
    return np.concatenate([E.speech(3, 0.1), E.speech(2, 0.2), E.speech(3, 0.15), E.speech(2, 0.3),
                           E.silence(2), E.speech(3, 0.12)])


def _engine(model: E.FakeModel, *, safety: dict[str, Any] | None = None, diagnostics: bool = False,
            **kw: Any) -> tuple[StreamingEngine, list[dict[str, float]]]:
    feats: list[dict[str, float]] = []
    inner = E.make_features(model.faults)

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
    # every feature is on the population fallback: no reason codes, no deviations, no warm-up
    assert all(u.reasons == () and u.diagnostics.top_deviations == () for u in scored)
    assert all(u.diagnostics.baseline_warmup_done is False for u in ups)
    assert [u.failure for u in ups] == [u.failure for u in _default_updates()]  # same gating (VAD, quality)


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


def test_demo_option_defaults_to_the_call_baseline_and_notes_the_diagnostic_setting() -> None:
    from vaani.demo import adapter as A
    from vaani.demo import server as S

    assert S.parse_args(["--source", "fixture"]).model_input == MODEL_INPUT_CALL
    assert S._engine_notes(S.parse_args(["--source", "fixture"])) == [S.UNCALIBRATED_NOTE]
    pop = S.parse_args(["--source", "fixture", "--model-input", "population"])
    assert S._engine_notes(pop) == [S.UNCALIBRATED_NOTE, S.POPULATION_INPUT_NOTE]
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
