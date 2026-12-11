"""Unit tests for src/vaani/safety/fsm.py.

HUMAN-OWNED TEST FILE. Do not weaken. Threshold values below are TEST FIXTURES only,
not proposals for configs/safety.yaml. The exhaustive model-check (P6.2) and Hypothesis
fuzzing (P6.3) are separate files.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pytest

import vaani.safety.fsm as fsm_module
from vaani.safety.actions import (
    ESCALATION_CLASS,
    HandoffAction,
    LatchAction,
    SafetyState,
    resolve_allowed_actions,
)
from vaani.safety.fsm import Decision, FSMInput, SafetyConfig, SafetyConfigError, SafetyFSM

SAFETY_YAML: Path = Path(__file__).resolve().parents[1] / "configs" / "safety.yaml"

# Arbitrary fixture values for tests only.
FIXTURE: dict[str, Any] = {
    "caution_enter": 0.4,
    "distress_latch": 0.7,
    "min_confidence": 0.5,
    "handoff_delay_s": 0.0,
}


def make_cfg(**overrides: Any) -> SafetyConfig:
    """Build a SafetyConfig from FIXTURE plus overrides."""
    return SafetyConfig(**{**FIXTURE, **overrides})


def good(t: float, p: float, **overrides: Any) -> FSMInput:
    """A fully valid input at time t with distress prob p."""
    fields: dict[str, Any] = {
        "t_s": t,
        "distress_prob": p,
        "state_probs": {"calm": 0.6, "stressed": 0.2, "resigned": 0.2},
        "arousal": 0.0,
        "valence": 0.0,
        "confidence": 0.9,
        "audio_quality_ok": True,
        "vulnerability_flag": False,
    }
    fields.update(overrides)
    return FSMInput(**fields)


def run(fsm: SafetyFSM, inputs: list[FSMInput]) -> list[Decision]:
    return [fsm.step(i) for i in inputs]


# --- config: fail closed -----------------------------------------------------------


def test_live_skeleton_config_refuses_to_start_while_thresholds_null() -> None:
    """While the safety owner has not set thresholds, loading must fail, not default."""
    import yaml

    raw = yaml.safe_load(SAFETY_YAML.read_text(encoding="utf-8"))
    if raw["thresholds"]["distress_latch"] is not None:
        pytest.skip("thresholds have been set by the safety owner")
    with pytest.raises(SafetyConfigError, match="null"):
        SafetyConfig.from_yaml(SAFETY_YAML)


def _yaml_dict(**sections: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "thresholds": {"caution_enter": 0.4, "distress_latch": 0.7, "min_confidence": 0.5},
        "handoff": {"delay_s": 0},
        "caution_relax": {"enabled": None, "below_prob": None, "hold_s": None},
        "action_policy": {"restructure_states": None, "restructure_min_prob": None},
        "allowed_actions": {s.name: None for s in SafetyState},
    }
    base.update(sections)
    return base


def test_from_dict_valid() -> None:
    cfg = SafetyConfig.from_dict(_yaml_dict())
    assert cfg.relax_enabled is False and cfg.restructure_states == ()


def test_from_dict_widening_refuses() -> None:
    with pytest.raises(SafetyConfigError):
        SafetyConfig.from_dict(_yaml_dict(allowed_actions={"DISTRESS_LATCH": ["CONTINUE"]}))


@pytest.mark.parametrize(
    "overrides",
    [
        {"caution_enter": 0.8, "distress_latch": 0.7},  # caution above latch
        {"distress_latch": math.nan},
        {"min_confidence": 1.5},
        {"handoff_delay_s": -1.0},
        {"relax_enabled": True, "relax_below_prob": 0.4, "relax_hold_s": 3.0},  # no hysteresis gap
        {"relax_enabled": True, "relax_below_prob": 0.2, "relax_hold_s": None},
        {"relax_enabled": "yes"},
        {"restructure_states": ("resigned",)},  # min_prob missing
        {"restructure_min_prob": 0.5},  # states missing
        {"allowed_actions": {SafetyState.NORMAL: ()}},  # does not cover every state
    ],
)
def test_invalid_config_refuses(overrides: dict[str, Any]) -> None:
    with pytest.raises(SafetyConfigError):
        make_cfg(**overrides)


# --- transitions and actions ---------------------------------------------------------


def test_new_call_starts_normal_and_has_no_reset() -> None:
    fsm = SafetyFSM(make_cfg())
    assert fsm.state is SafetyState.NORMAL
    assert not hasattr(fsm, "reset")


def test_normal_low_distress_continues() -> None:
    d = SafetyFSM(make_cfg()).step(good(0, 0.1))
    assert (d.state, d.action_name, d.safe_branch) == (SafetyState.NORMAL, "CONTINUE", False)


def test_caution_slows_down_by_default() -> None:
    d = SafetyFSM(make_cfg()).step(good(0, 0.5))
    assert (d.state, d.action_name) == (SafetyState.CAUTION, "SLOW_EMPATHISE")


def test_caution_offers_restructuring_only_when_policy_indicates() -> None:
    cfg = make_cfg(restructure_states=("resigned",), restructure_min_prob=0.5)
    fsm = SafetyFSM(cfg)
    assert fsm.step(good(0, 0.5)).action_name == "SLOW_EMPATHISE"  # resigned 0.2 < 0.5
    d = fsm.step(good(1, 0.5, state_probs={"resigned": 0.7, "calm": 0.3}))
    assert d.action_name == "OFFER_RESTRUCTURING"


def test_latch_then_handoff_and_never_lower() -> None:
    fsm = SafetyFSM(make_cfg(handoff_delay_s=2.0))
    d0 = fsm.step(good(0, 0.9))
    assert (d0.state, d0.action_name, d0.distress_alert) == (SafetyState.DISTRESS_LATCH, "SLOW_EMPATHISE", True)
    d1 = fsm.step(good(1, 0.0))
    assert d1.state is SafetyState.DISTRESS_LATCH  # delay not yet passed, and p=0 does not lower it
    d2 = fsm.step(good(2, 0.0))
    assert (d2.state, d2.action_name) == (SafetyState.HANDOFF, "HAND_OFF")
    for d in run(fsm, [good(t, 0.0) for t in range(3, 20)]):
        assert d.state is SafetyState.HANDOFF and d.action_name == "HAND_OFF"


def test_zero_delay_hands_off_on_next_update() -> None:
    fsm = SafetyFSM(make_cfg())
    assert fsm.step(good(0, 0.9)).state is SafetyState.DISTRESS_LATCH
    assert fsm.step(good(1, 0.9)).state is SafetyState.HANDOFF


def test_caution_relax_needs_hysteresis_and_hold_time() -> None:
    cfg = make_cfg(relax_enabled=True, relax_below_prob=0.2, relax_hold_s=2.0)
    fsm = SafetyFSM(cfg)
    fsm.step(good(0, 0.5))
    assert fsm.step(good(1, 0.3)).state is SafetyState.CAUTION  # inside the hysteresis band
    assert fsm.step(good(2, 0.1)).state is SafetyState.CAUTION  # below, timer starts
    assert fsm.step(good(3, 0.1)).state is SafetyState.CAUTION  # 1 s < 2 s
    assert fsm.step(good(4, 0.1)).state is SafetyState.NORMAL  # held 2 s


def test_safe_branch_blocks_relax_and_resets_timer() -> None:
    cfg = make_cfg(relax_enabled=True, relax_below_prob=0.2, relax_hold_s=1.0)
    fsm = SafetyFSM(cfg)
    fsm.step(good(0, 0.5))
    fsm.step(good(1, 0.1))  # timer starts
    d = fsm.step(good(2, 0.1, audio_quality_ok=False))
    assert d.safe_branch and d.state is SafetyState.CAUTION
    assert fsm.step(good(3, 0.1)).state is SafetyState.CAUTION  # timer restarted at t=3
    assert fsm.step(good(4, 0.1)).state is SafetyState.NORMAL


def test_relax_disabled_stays_in_caution() -> None:
    fsm = SafetyFSM(make_cfg())
    fsm.step(good(0, 0.5))
    assert all(d.state is SafetyState.CAUTION for d in run(fsm, [good(t, 0.0) for t in range(1, 30)]))


# --- safe branch -----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("overrides", "reason"),
    [
        ({"distress_prob": math.nan}, "distress_prob_invalid"),
        ({"distress_prob": None}, "distress_prob_invalid"),
        ({"distress_prob": 1.5}, "distress_prob_invalid"),
        ({"arousal": math.inf}, "arousal_invalid"),
        ({"valence": -2.0}, "valence_invalid"),
        ({"state_probs": {}}, "state_probs_invalid"),
        ({"state_probs": {"calm": math.nan}}, "state_probs_invalid"),
        ({"confidence": 0.1}, "low_confidence"),
        ({"confidence": None}, "confidence_invalid"),
        ({"audio_quality_ok": False}, "audio_quality_bad"),
        ({"audio_quality_ok": 1}, "audio_quality_bad"),  # only the bool True counts as good
        ({"t_s": math.nan}, "time_invalid"),
        ({"distress_prob": True}, "distress_prob_invalid"),  # bools are not probabilities
        ({"distress_prob": 10**400}, "distress_prob_invalid"),  # overflows float
        ({"vulnerability_flag": None}, "vulnerability_flag_invalid"),
        ({"vulnerability_flag": 0}, "vulnerability_flag_invalid"),
    ],
)
def test_bad_input_takes_safe_branch_in_normal(overrides: dict[str, Any], reason: str) -> None:
    d = SafetyFSM(make_cfg()).step(good(0, 0.1, **overrides))
    assert d.safe_branch and reason in d.safe_branch_reasons
    assert d.action_name not in ESCALATION_CLASS
    assert d.state is SafetyState.NORMAL


def test_time_going_backwards_is_safe_branch() -> None:
    fsm = SafetyFSM(make_cfg())
    fsm.step(good(5, 0.1))
    d = fsm.step(good(4, 0.1))
    assert d.safe_branch and "time_invalid" in d.safe_branch_reasons


@pytest.mark.parametrize("garbage", [None, 42, "hello", object(), {"t_s": 0}])
def test_garbage_input_never_raises(garbage: Any) -> None:
    d = SafetyFSM(make_cfg()).step(garbage)
    assert d.safe_branch and d.action_name not in ESCALATION_CLASS


def test_low_confidence_high_distress_still_latches() -> None:
    """Rising is protective, so a valid high distress prob latches even on the safe branch."""
    d = SafetyFSM(make_cfg()).step(good(0, 0.9, confidence=0.1))
    assert d.safe_branch and d.state is SafetyState.DISTRESS_LATCH
    assert d.action_name == "SLOW_EMPATHISE"


def test_nan_distress_does_not_lower_latch() -> None:
    fsm = SafetyFSM(make_cfg(handoff_delay_s=100.0))
    fsm.step(good(0, 0.9))
    for t in range(1, 10):
        d = fsm.step(good(t, math.nan))
        assert d.state is SafetyState.DISTRESS_LATCH and d.action_name not in ESCALATION_CLASS


def test_narrowed_latch_uses_hand_off() -> None:
    allowed = resolve_allowed_actions({"DISTRESS_LATCH": ["HAND_OFF"]})
    d = SafetyFSM(make_cfg(allowed_actions=allowed)).step(good(0, 0.9))
    assert d.action_name == "HAND_OFF"


def test_fsm_requires_validated_config() -> None:
    with pytest.raises(TypeError):
        SafetyFSM({"caution_enter": 0.4})  # type: ignore[arg-type]


# --- (6a) exception injected inside step() --------------------------------------------

PROTECTIVE_BY_STATE: dict[SafetyState, str] = {
    SafetyState.NORMAL: "SLOW_EMPATHISE",
    SafetyState.CAUTION: "SLOW_EMPATHISE",
    SafetyState.DISTRESS_LATCH: "SLOW_EMPATHISE",
    SafetyState.HANDOFF: "HAND_OFF",
}


def fsm_in(state: SafetyState) -> SafetyFSM:
    """Return an FSM driven into ``state`` at t <= 1 (next valid time is 2)."""
    fsm = SafetyFSM(make_cfg(handoff_delay_s=0.0 if state is SafetyState.HANDOFF else 100.0))
    if state is SafetyState.CAUTION:
        fsm.step(good(0, 0.5))
    elif state in (SafetyState.DISTRESS_LATCH, SafetyState.HANDOFF):
        fsm.step(good(0, 0.9))
        fsm.step(good(1, 0.9))
    assert fsm.state is state
    return fsm


def _boom(*args: Any, **kwargs: Any) -> Any:
    raise RuntimeError("injected failure")


@pytest.mark.parametrize("state", list(SafetyState))
@pytest.mark.parametrize("target", ["check_input", "_next_state", "_choose_action"])
def test_injected_exception_keeps_state_and_returns_protective_action(
    state: SafetyState, target: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    fsm = fsm_in(state)
    if target == "check_input":
        monkeypatch.setattr(fsm_module, "check_input", _boom)
    else:
        monkeypatch.setattr(fsm, target, _boom)
    # A high-distress, vulnerable input: the failed update must still not change the state.
    d = fsm.step(good(2, 0.95, vulnerability_flag=True))
    assert fsm.state is state and d.state is state and d.previous_state is state
    assert d.action_name == PROTECTIVE_BY_STATE[state]
    assert d.action_name not in ESCALATION_CLASS
    assert d.safe_branch and d.safe_branch_reasons == ("internal_error",)
    assert d.distress_alert is (state in (SafetyState.DISTRESS_LATCH, SafetyState.HANDOFF))


def test_fsm_works_normally_after_an_injected_exception(monkeypatch: pytest.MonkeyPatch) -> None:
    fsm = SafetyFSM(make_cfg())
    monkeypatch.setattr(fsm, "_choose_action", _boom)
    fsm.step(good(0, 0.9))
    monkeypatch.undo()
    assert fsm.state is SafetyState.NORMAL
    assert fsm.step(good(1, 0.9)).state is SafetyState.DISTRESS_LATCH


# --- (6b) vulnerability flag -----------------------------------------------------------


@pytest.mark.parametrize("start", [SafetyState.NORMAL, SafetyState.CAUTION])
def test_vulnerability_flag_latches_immediately(start: SafetyState) -> None:
    fsm = fsm_in(start)
    d = fsm.step(good(2, 0.0, vulnerability_flag=True))  # distress prob is zero
    assert d.state is SafetyState.DISTRESS_LATCH and d.distress_alert
    assert isinstance(d.action, (LatchAction, HandoffAction))
    assert d.action_name not in ESCALATION_CLASS


@pytest.mark.parametrize(
    "bad",
    [
        {"audio_quality_ok": False},
        {"confidence": 0.1},
        {"distress_prob": math.nan},
        {"t_s": math.nan},
        {"state_probs": None},
    ],
)
def test_vulnerability_flag_latches_even_with_other_bad_inputs(bad: dict[str, Any]) -> None:
    d = SafetyFSM(make_cfg()).step(good(0, 0.0, vulnerability_flag=True, **bad))
    assert d.safe_branch and d.state is SafetyState.DISTRESS_LATCH
    assert isinstance(d.action, (LatchAction, HandoffAction))


def test_vulnerability_latch_is_not_undone_by_clearing_the_flag() -> None:
    fsm = SafetyFSM(make_cfg(handoff_delay_s=100.0))
    fsm.step(good(0, 0.0, vulnerability_flag=True))
    for t in range(1, 10):
        d = fsm.step(good(t, 0.0, vulnerability_flag=False))
        assert d.state is SafetyState.DISTRESS_LATCH and d.action_name not in ESCALATION_CLASS


def test_vulnerability_flag_in_handoff_stays_handoff() -> None:
    d = fsm_in(SafetyState.HANDOFF).step(good(2, 0.0, vulnerability_flag=True))
    assert d.state is SafetyState.HANDOFF and d.action_name == "HAND_OFF"


@pytest.mark.parametrize("value", [1, "true", None, 1.0])
def test_non_bool_vulnerability_flag_is_safe_branch_not_latch(value: Any) -> None:
    d = SafetyFSM(make_cfg()).step(good(0, 0.0, vulnerability_flag=value))
    assert d.safe_branch and "vulnerability_flag_invalid" in d.safe_branch_reasons
    assert d.state is SafetyState.NORMAL and d.action_name not in ESCALATION_CLASS
