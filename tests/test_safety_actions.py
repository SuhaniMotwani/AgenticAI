"""Unit tests for src/vaani/safety/actions.py (typed per-state actions, narrowing).

HUMAN-OWNED TEST FILE. Do not weaken. The exhaustive model-check (P6.2) and Hypothesis
fuzzing (P6.3) are separate files.
"""

from __future__ import annotations

import pytest

from vaani.safety.actions import (
    ACTIONS_BY_STATE,
    ESCALATION_CLASS,
    POST_LATCH_STATES,
    AllowedActionsError,
    CautionAction,
    HandoffAction,
    LatchAction,
    NormalAction,
    SafetyState,
    is_escalation,
    protective_action,
    resolve_allowed_actions,
)


def test_escalation_definition_matches_guide() -> None:
    assert ESCALATION_CLASS == {"CONTINUE", "OFFER_RESTRUCTURING"}


@pytest.mark.parametrize("state", sorted(POST_LATCH_STATES))
def test_post_latch_enums_have_no_escalation_member(state: SafetyState) -> None:
    enum_cls = ACTIONS_BY_STATE[state]
    assert not any(is_escalation(m) for m in enum_cls)
    assert not ({m.name for m in enum_cls} & ESCALATION_CLASS)


def test_escalation_actions_cannot_be_named_after_latch() -> None:
    for name in ESCALATION_CLASS:
        assert not hasattr(LatchAction, name)
        assert not hasattr(HandoffAction, name)


def test_post_latch_states_are_the_top_of_the_ratchet() -> None:
    assert POST_LATCH_STATES == {SafetyState.DISTRESS_LATCH, SafetyState.HANDOFF}
    assert SafetyState.NORMAL < SafetyState.CAUTION < SafetyState.DISTRESS_LATCH < SafetyState.HANDOFF


def test_no_narrowing_gives_full_code_sets() -> None:
    resolved = resolve_allowed_actions(None)
    assert resolved[SafetyState.NORMAL] == (NormalAction.CONTINUE, NormalAction.SLOW_EMPATHISE)
    assert resolved[SafetyState.CAUTION] == (CautionAction.SLOW_EMPATHISE, CautionAction.OFFER_RESTRUCTURING)
    assert resolved[SafetyState.DISTRESS_LATCH] == (LatchAction.SLOW_EMPATHISE, LatchAction.HAND_OFF)
    assert resolved[SafetyState.HANDOFF] == (HandoffAction.HAND_OFF,)


def test_null_entries_mean_no_narrowing() -> None:
    assert resolve_allowed_actions({s.name: None for s in SafetyState}) == resolve_allowed_actions(None)


def test_valid_narrowing_is_applied() -> None:
    resolved = resolve_allowed_actions({"CAUTION": ["SLOW_EMPATHISE"], "DISTRESS_LATCH": ["HAND_OFF"]})
    assert resolved[SafetyState.CAUTION] == (CautionAction.SLOW_EMPATHISE,)
    assert resolved[SafetyState.DISTRESS_LATCH] == (LatchAction.HAND_OFF,)


@pytest.mark.parametrize(
    "narrowing",
    [
        {"DISTRESS_LATCH": ["CONTINUE"]},  # widening with an escalation action
        {"HANDOFF": ["HAND_OFF", "OFFER_RESTRUCTURING"]},  # widening
        {"DISTRESS_LATCH": ["SLOW_EMPATHISE", "CONTINUE"]},  # partly valid is still refused
        {"NORMAL": ["HAND_OFF"]},  # action not in NORMAL's code set
        {"NORMAL": ["PAYMENT_DEMAND"]},  # unknown action
        {"LATCH": ["HAND_OFF"]},  # unknown state name
        {"CAUTION": []},  # empty
        {"CAUTION": "SLOW_EMPATHISE"},  # string instead of list
        {"NORMAL": ["CONTINUE"]},  # no protective action left for the safe branch
        {"CAUTION": ["OFFER_RESTRUCTURING"]},  # no protective action left
        ["NORMAL"],  # not a mapping
    ],
)
def test_widening_or_malformed_narrowing_refuses(narrowing: object) -> None:
    with pytest.raises(AllowedActionsError):
        resolve_allowed_actions(narrowing)  # type: ignore[arg-type]


def test_protective_action_never_escalation() -> None:
    for actions in resolve_allowed_actions(None).values():
        assert not is_escalation(protective_action(actions))
