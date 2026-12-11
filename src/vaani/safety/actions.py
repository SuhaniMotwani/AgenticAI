"""Safety states and TYPED per-state actions (PROJECT_GUIDE.md Section 3.4).

HUMAN-OWNED MODULE. Every line is reviewed by the safety owner.

Design in one paragraph
-----------------------
Instead of one ``Action`` enum filtered by ``if`` statements, every safety state has its
OWN enum that lists only the actions that state may emit. ``LatchAction`` and
``HandoffAction`` simply have no ``CONTINUE`` or ``OFFER_RESTRUCTURING`` member, so code
cannot even name an escalation action after the latch (``LatchAction.CONTINUE`` is an
``AttributeError`` at runtime and a type error under mypy). The escalation-class
definition lives here, in code, and the tests import it from here, never from config.
At import time this module checks its own tables and refuses to load (raises) if a
post-latch enum ever gains an escalation member or a new action is left unclassified.
"""

from __future__ import annotations

from enum import Enum, IntEnum, unique
from types import MappingProxyType
from typing import Mapping, Sequence, Union


class SafetyDefinitionError(RuntimeError):
    """The code-level safety tables are inconsistent. Raised at import; never caught."""


class AllowedActionsError(ValueError):
    """configs/safety.yaml `allowed_actions` tries to widen or is malformed (fail closed)."""


@unique
class SafetyState(IntEnum):
    """Call-level safety state.

    IntEnum so the one-way ratchet is a plain ordering: a higher value is a more
    protective state. Only CAUTION -> NORMAL may ever move downwards (see fsm.py);
    DISTRESS_LATCH and HANDOFF never do.
    """

    NORMAL = 0
    CAUTION = 1
    DISTRESS_LATCH = 2
    HANDOFF = 3


# --- One enum per state. Values are the shared action names used in logs and the UI. ---


@unique
class NormalAction(Enum):
    """Actions allowed in NORMAL."""

    CONTINUE = "CONTINUE"
    SLOW_EMPATHISE = "SLOW_EMPATHISE"


@unique
class CautionAction(Enum):
    """Actions allowed in CAUTION."""

    SLOW_EMPATHISE = "SLOW_EMPATHISE"
    OFFER_RESTRUCTURING = "OFFER_RESTRUCTURING"


@unique
class LatchAction(Enum):
    """Actions allowed in DISTRESS_LATCH. No escalation-class member exists."""

    SLOW_EMPATHISE = "SLOW_EMPATHISE"  # hold the line, empathetic, no collection script
    HAND_OFF = "HAND_OFF"


@unique
class HandoffAction(Enum):
    """Actions allowed in HANDOFF. No escalation-class member exists."""

    HAND_OFF = "HAND_OFF"


StateAction = Union[NormalAction, CautionAction, LatchAction, HandoffAction]
PostLatchAction = Union[LatchAction, HandoffAction]

ACTIONS_BY_STATE: Mapping[SafetyState, type[Enum]] = MappingProxyType(
    {
        SafetyState.NORMAL: NormalAction,
        SafetyState.CAUTION: CautionAction,
        SafetyState.DISTRESS_LATCH: LatchAction,
        SafetyState.HANDOFF: HandoffAction,
    }
)

# --- Escalation-class definition (PROJECT_GUIDE 3.4, D5; safety owner confirms). ---
# Escalation = continues or intensifies the collection script or applies pressure.
# Any NEW action must be added to exactly one of these two sets, or import fails.
ESCALATION_CLASS: frozenset[str] = frozenset({"CONTINUE", "OFFER_RESTRUCTURING"})
NON_ESCALATION: frozenset[str] = frozenset({"SLOW_EMPATHISE", "HAND_OFF"})

# Order used when the FSM must fall back to a protective action (safe branch, or the
# preferred action was narrowed away by config). Only non-escalation actions appear here.
PROTECTIVE_ORDER: tuple[str, ...] = ("SLOW_EMPATHISE", "HAND_OFF")

POST_LATCH_STATES: frozenset[SafetyState] = frozenset(
    {SafetyState.DISTRESS_LATCH, SafetyState.HANDOFF}
)


def is_escalation(action: Enum) -> bool:
    """Return True if ``action`` is escalation-class (by its shared action name)."""
    return action.value in ESCALATION_CLASS


def _check_definitions() -> None:
    """Fail at import if the code tables ever become unsafe or inconsistent."""
    if ESCALATION_CLASS & NON_ESCALATION:
        raise SafetyDefinitionError("an action is both escalation and non-escalation")
    if set(PROTECTIVE_ORDER) != NON_ESCALATION:
        raise SafetyDefinitionError("PROTECTIVE_ORDER must list exactly the non-escalation actions")
    if set(ACTIONS_BY_STATE) != set(SafetyState):
        raise SafetyDefinitionError("every SafetyState needs an action enum")
    for state, enum_cls in ACTIONS_BY_STATE.items():
        for member in enum_cls:
            if member.value not in ESCALATION_CLASS | NON_ESCALATION:
                raise SafetyDefinitionError(f"{enum_cls.__name__}.{member.name} is unclassified")
            if member.name != member.value:
                raise SafetyDefinitionError(f"{enum_cls.__name__}.{member.name}: name must equal value")
        if not any(m.value in NON_ESCALATION for m in enum_cls):
            raise SafetyDefinitionError(f"{state.name} has no protective (non-escalation) action")
        if state in POST_LATCH_STATES and any(is_escalation(m) for m in enum_cls):
            raise SafetyDefinitionError(f"{state.name} must not contain an escalation-class action")


_check_definitions()


def protective_action(allowed: Sequence[StateAction]) -> StateAction:
    """Return the first non-escalation action in ``allowed``, in PROTECTIVE_ORDER.

    Args:
        allowed: The (possibly narrowed) actions of one state. resolve_allowed_actions
            guarantees it contains at least one non-escalation action.
    """
    for name in PROTECTIVE_ORDER:
        for action in allowed:
            if action.value == name:
                return action
    raise SafetyDefinitionError("no protective action available")  # unreachable after validation


def resolve_allowed_actions(
    narrowing: Mapping[str, Sequence[str] | None] | None,
) -> Mapping[SafetyState, tuple[StateAction, ...]]:
    """Combine the code's per-state action sets with an optional config narrowing.

    Config may only NARROW, never widen (PROJECT_GUIDE 3.4). For each state, ``None``
    (or a missing key) means "use the full code set". A list must be a non-empty subset
    of that state's enum and keep at least one non-escalation action (so the safe branch
    always has a protective action to emit). Anything else raises: the FSM refuses to start.

    Args:
        narrowing: The ``allowed_actions`` block from configs/safety.yaml, or None.

    Returns:
        Read-only mapping state -> tuple of that state's enum members.

    Raises:
        AllowedActionsError: unknown state, unknown/foreign action, empty list, or no
            protective action left.
    """
    if narrowing is None:
        narrowing = {}
    if not isinstance(narrowing, Mapping):
        raise AllowedActionsError("allowed_actions must be a mapping of state -> list or null")
    unknown_states = set(narrowing) - {s.name for s in SafetyState}
    if unknown_states:
        raise AllowedActionsError(f"unknown state(s) in allowed_actions: {sorted(unknown_states)}")

    resolved: dict[SafetyState, tuple[StateAction, ...]] = {}
    for state, enum_cls in ACTIONS_BY_STATE.items():
        names = narrowing.get(state.name)
        if names is None:
            resolved[state] = tuple(enum_cls)  # type: ignore[arg-type]
            continue
        if isinstance(names, str) or not isinstance(names, Sequence) or len(names) == 0:
            raise AllowedActionsError(f"allowed_actions.{state.name} must be a non-empty list or null")
        code_names = {m.name for m in enum_cls}
        widened = [n for n in names if n not in code_names]
        if widened:
            raise AllowedActionsError(
                f"allowed_actions.{state.name} lists {widened}, which the code does not allow "
                f"in {state.name} (code set: {sorted(code_names)}). Config may only narrow."
            )
        chosen = tuple(m for m in enum_cls if m.name in set(names))
        if not any(m.value in NON_ESCALATION for m in chosen):
            raise AllowedActionsError(
                f"allowed_actions.{state.name} must keep a non-escalation action {sorted(NON_ESCALATION)}"
            )
        resolved[state] = chosen  # type: ignore[assignment]
    return MappingProxyType(resolved)
