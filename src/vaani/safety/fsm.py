"""Per-call safety finite-state machine (PROJECT_GUIDE.md Section 3.4).

HUMAN-OWNED MODULE. Every line is reviewed by the safety owner.

Rules implemented here
----------------------
1. One ``SafetyFSM`` object per call. It starts in NORMAL. There is no reset method:
   the state resets only when a new object is created for a new call.
2. One-way ratchet. NORMAL -> CAUTION -> DISTRESS_LATCH -> HANDOFF. The only downward
   edge in the whole machine is CAUTION -> NORMAL (hysteresis relax, if enabled in
   config). DISTRESS_LATCH and HANDOFF have no code path to a lower state.
3. Safe branch. Missing, NaN/Inf, out-of-range or wrongly typed input, non-monotonic
   time, low confidence or a bad audio-quality flag put the update on the safe branch:
   - the action is the state's protective (non-escalation) action;
   - the state is never lowered (the relax rule is skipped and its timer reset);
   - the state may still RISE if the distress probability itself is valid, because
     rising is the protective direction (safety-owner decision 1).
4. Vulnerability. ``vulnerability_flag`` is set EXTERNALLY (agent toggle or customer-record
   flag), never by the model. When it is exactly the bool True, NORMAL/CAUTION latch
   immediately to DISTRESS_LATCH, even if other inputs are bad (decision 3). It must be a
   Python bool on every update; anything else is a safe-branch reason and does not latch.
5. Actions come from the per-state enums in actions.py, so after the latch the
   action type has no escalation member. Config may only narrow those sets.
6. ``step`` never raises. Input validation is total, and any unexpected exception
   anywhere inside an update leaves the state unchanged and returns the current state's
   protective action with reason ``internal_error``.
7. Only methods of ``SafetyFSM`` write ``_state`` (enforced by a source-scan test).

Arousal and valence are validation-only: a bad value triggers the safe branch, but they do
not influence transitions or the chosen action (decision 5).

Known limitation (decision 4): prolonged bad input in NORMAL/CAUTION (e.g. long dropout)
only keeps emitting the protective action; it does not escalate toward handoff.
TODO(safety owner): revisit prolonged-bad-input handling after the finals.

Inputs (``FSMInput``): smoothed distress probability (smoothing is done upstream by the
streaming engine), per-state probabilities, arousal, valence, model confidence,
audio-quality flag (computed upstream from configs/safety.yaml `audio_quality`),
vulnerability flag, and the update time in seconds since call start.
"""

from __future__ import annotations

import math
import numbers
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import yaml

from vaani.safety.actions import (
    ACTIONS_BY_STATE,
    NON_ESCALATION,
    POST_LATCH_STATES,
    CautionAction,
    HandoffAction,
    LatchAction,
    NormalAction,
    SafetyState,
    StateAction,
    protective_action,
    resolve_allowed_actions,
)


class SafetyConfigError(ValueError):
    """configs/safety.yaml is incomplete or invalid. The FSM refuses to start."""


# ---------------------------------------------------------------------------
# Small numeric helpers (total: never raise)
# ---------------------------------------------------------------------------


def _finite(x: Any) -> float | None:
    """Return ``x`` as a finite float, or None if it is missing, non-numeric, bool, NaN or Inf."""
    if isinstance(x, bool) or not isinstance(x, numbers.Real):
        return None
    try:
        value = float(x)
    except (OverflowError, ValueError, TypeError):
        return None
    return value if math.isfinite(value) else None


def _in_range(x: Any, lo: float, hi: float) -> float | None:
    """Return ``x`` as a float if it is finite and lo <= x <= hi, else None."""
    value = _finite(x)
    return value if value is not None and lo <= value <= hi else None


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SafetyConfig:
    """Validated decision-layer parameters. Construction fails closed on any bad value.

    Attributes:
        caution_enter: Smoothed distress prob at/above which NORMAL -> CAUTION.
        distress_latch: Smoothed distress prob at/above which the call latches. Chosen on
            validation data only (P4.8).
        min_confidence: Model confidence below this puts the update on the safe branch.
        handoff_delay_s: Seconds after latching before DISTRESS_LATCH -> HANDOFF. The
            transition happens on the first update after the latch update whose time is
            at least this far past the latch time (0 = next update).
        relax_enabled: Whether CAUTION may relax back to NORMAL.
        relax_below_prob: Relax requires distress prob below this (strictly below
            caution_enter: the gap is the hysteresis band).
        relax_hold_s: ...continuously, on non-safe-branch updates, for this many seconds.
        restructure_states: Discrete-state names whose probability can trigger
            OFFER_RESTRUCTURING while in CAUTION. Empty = never offered automatically.
        restructure_min_prob: Probability threshold for the rule above.
        allowed_actions: Per-state action sets after config narrowing.
    """

    caution_enter: float
    distress_latch: float
    min_confidence: float
    handoff_delay_s: float
    relax_enabled: bool = False
    relax_below_prob: float | None = None
    relax_hold_s: float | None = None
    restructure_states: tuple[str, ...] = ()
    restructure_min_prob: float | None = None
    allowed_actions: Mapping[SafetyState, tuple[StateAction, ...]] = field(
        default_factory=lambda: resolve_allowed_actions(None)
    )

    def __post_init__(self) -> None:
        """Validate every field; raise SafetyConfigError on the first problem."""
        for name in ("caution_enter", "distress_latch", "min_confidence"):
            if _in_range(getattr(self, name), 0.0, 1.0) is None:
                raise SafetyConfigError(f"{name} must be a number in [0, 1]")
        if self.caution_enter > self.distress_latch:
            raise SafetyConfigError("caution_enter must be <= distress_latch")
        if _in_range(self.handoff_delay_s, 0.0, math.inf) is None:
            raise SafetyConfigError("handoff_delay_s must be a finite number >= 0")
        if not isinstance(self.relax_enabled, bool):
            raise SafetyConfigError("relax_enabled must be true/false")
        if self.relax_enabled:
            below = _in_range(self.relax_below_prob, 0.0, 1.0)
            if below is None or below >= self.caution_enter:
                raise SafetyConfigError("relax_below_prob must be in [0, 1) and < caution_enter")
            if _in_range(self.relax_hold_s, 0.0, math.inf) is None:
                raise SafetyConfigError("relax_hold_s must be a finite number >= 0")
        if not isinstance(self.restructure_states, tuple) or not all(
            isinstance(s, str) for s in self.restructure_states
        ):
            raise SafetyConfigError("restructure_states must be a tuple of state names")
        if bool(self.restructure_states) != (self.restructure_min_prob is not None):
            raise SafetyConfigError("set both restructure_states and restructure_min_prob, or neither")
        if self.restructure_states and _in_range(self.restructure_min_prob, 0.0, 1.0) is None:
            raise SafetyConfigError("restructure_min_prob must be in [0, 1]")
        if set(self.allowed_actions) != set(SafetyState):
            raise SafetyConfigError("allowed_actions must cover every SafetyState")
        for state, actions in self.allowed_actions.items():
            if not actions or any(not isinstance(a, ACTIONS_BY_STATE[state]) for a in actions):
                raise SafetyConfigError(f"allowed_actions[{state.name}] must use {state.name}'s enum")
            if not any(a.value in NON_ESCALATION for a in actions):
                raise SafetyConfigError(f"allowed_actions[{state.name}] needs a non-escalation action")

    @classmethod
    def from_dict(cls, cfg: Mapping[str, Any]) -> SafetyConfig:
        """Build from the parsed configs/safety.yaml structure.

        Required values that are still null make this raise: the FSM refuses to start
        until the safety owner sets them.
        """

        def section(name: str) -> Mapping[str, Any]:
            value = cfg.get(name) or {}
            if not isinstance(value, Mapping):
                raise SafetyConfigError(f"safety.yaml: '{name}' must be a mapping")
            return value

        def required(sec: str, key: str) -> Any:
            value = section(sec).get(key)
            if value is None:
                raise SafetyConfigError(
                    f"safety.yaml: {sec}.{key} is null. The safety owner must set it; "
                    "the FSM refuses to start."
                )
            return value

        relax = section("caution_relax")
        relax_enabled = relax.get("enabled")
        policy = section("action_policy")
        states = policy.get("restructure_states")
        try:
            allowed = resolve_allowed_actions(cfg.get("allowed_actions"))
        except ValueError as exc:
            raise SafetyConfigError(str(exc)) from exc
        return cls(
            caution_enter=required("thresholds", "caution_enter"),
            distress_latch=required("thresholds", "distress_latch"),
            min_confidence=required("thresholds", "min_confidence"),
            handoff_delay_s=required("handoff", "delay_s"),
            relax_enabled=False if relax_enabled is None else relax_enabled,
            relax_below_prob=relax.get("below_prob"),
            relax_hold_s=relax.get("hold_s"),
            restructure_states=tuple(states) if isinstance(states, list) else (states or ()),
            restructure_min_prob=policy.get("restructure_min_prob"),
            allowed_actions=allowed,
        )

    @classmethod
    def from_yaml(cls, path: str | Path) -> SafetyConfig:
        """Load and validate configs/safety.yaml."""
        with Path(path).open("r", encoding="utf-8") as fh:
            loaded = yaml.safe_load(fh)
        if not isinstance(loaded, Mapping):
            raise SafetyConfigError(f"{path} must contain a mapping")
        return cls.from_dict(loaded)


# ---------------------------------------------------------------------------
# Inputs and outputs
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FSMInput:
    """One per-second update from the streaming engine. Any field may be missing/bad.

    Attributes:
        t_s: Seconds since call start; must be finite, >= 0 and non-decreasing.
        distress_prob: Smoothed, calibrated distress probability in [0, 1].
        state_probs: Discrete-state name -> probability in [0, 1].
        arousal: In [-1, 1].
        valence: In [-1, 1].
        confidence: Model confidence in [0, 1]; compared with config min_confidence.
        audio_quality_ok: Must be exactly the Python bool True to count as good audio.
        vulnerability_flag: Set EXTERNALLY (agent toggle / customer-record flag), never by
            the model. Must be a Python bool on every update (pass False when not set).
            True latches immediately.
    """

    t_s: float | None = None
    distress_prob: float | None = None
    state_probs: Mapping[str, float] | None = None
    arousal: float | None = None
    valence: float | None = None
    confidence: float | None = None
    audio_quality_ok: bool | None = None
    vulnerability_flag: bool | None = None


@dataclass(frozen=True)
class Decision:
    """FSM output for one update (advisory: shown to the human agent and audit-logged)."""

    t_s: float | None
    previous_state: SafetyState
    state: SafetyState
    action: StateAction
    distress_alert: bool
    safe_branch: bool
    safe_branch_reasons: tuple[str, ...]

    @property
    def action_name(self) -> str:
        """Shared action name, e.g. 'HAND_OFF'."""
        return str(self.action.value)


@dataclass(frozen=True)
class _Checked:
    """Validated view of one FSMInput. ``None`` fields were invalid."""

    t: float | None
    p: float | None
    state_probs: Mapping[str, float] | None
    vulnerable: bool  # True only if vulnerability_flag was exactly the bool True
    reasons: tuple[str, ...]


def _check_state_probs(value: Any) -> Mapping[str, float] | None:
    """Return a clean copy of state_probs, or None if missing/empty/invalid."""
    if not isinstance(value, Mapping) or len(value) == 0:
        return None
    clean: dict[str, float] = {}
    for key, prob in value.items():
        checked = _in_range(prob, 0.0, 1.0)
        if not isinstance(key, str) or checked is None:
            return None
        clean[key] = checked
    return clean


def check_input(inp: Any, last_t: float | None, min_confidence: float) -> _Checked:
    """Validate one update. Never raises: anything unexpected becomes a safe-branch reason.

    Args:
        inp: The update (expected FSMInput; anything else is handled safely).
        last_t: Time of the previous valid update, for the monotonic-time check.
        min_confidence: Confidence threshold from config.
    """
    try:
        reasons: list[str] = []
        t = _in_range(inp.t_s, 0.0, math.inf)
        if t is None or (last_t is not None and t < last_t):
            reasons.append("time_invalid")
            t = None
        p = _in_range(inp.distress_prob, 0.0, 1.0)
        if p is None:
            reasons.append("distress_prob_invalid")
        state_probs = _check_state_probs(inp.state_probs)
        if state_probs is None:
            reasons.append("state_probs_invalid")
        if _in_range(inp.arousal, -1.0, 1.0) is None:
            reasons.append("arousal_invalid")
        if _in_range(inp.valence, -1.0, 1.0) is None:
            reasons.append("valence_invalid")
        confidence = _in_range(inp.confidence, 0.0, 1.0)
        if confidence is None:
            reasons.append("confidence_invalid")
        elif confidence < min_confidence:
            reasons.append("low_confidence")
        if inp.audio_quality_ok is not True:
            reasons.append("audio_quality_bad")
        if not isinstance(inp.vulnerability_flag, bool):  # only True/False; 1, None, "yes" are invalid
            reasons.append("vulnerability_flag_invalid")
        vulnerable = inp.vulnerability_flag is True
        return _Checked(
            t=t, p=p, state_probs=state_probs, vulnerable=vulnerable, reasons=tuple(reasons)
        )
    except Exception:  # deliberately broad: validation must never skip the safe branch
        return _Checked(
            t=None, p=None, state_probs=None, vulnerable=False, reasons=("input_validation_error",)
        )


# ---------------------------------------------------------------------------
# The machine
# ---------------------------------------------------------------------------


class SafetyFSM:
    """Safety state machine for ONE call. Create a new object for each new call."""

    def __init__(self, config: SafetyConfig) -> None:
        """Start a call in NORMAL.

        Args:
            config: A validated SafetyConfig (construction already failed closed if bad).
        """
        if not isinstance(config, SafetyConfig):
            raise TypeError("SafetyFSM needs a validated SafetyConfig")
        self._cfg = config
        # Precomputed so the exception fallback in step() is a plain dict lookup.
        self._protective: dict[SafetyState, StateAction] = {
            state: protective_action(actions) for state, actions in config.allowed_actions.items()
        }
        self._state = SafetyState.NORMAL
        self._last_t: float | None = None  # time of the last valid update
        self._below_since: float | None = None  # CAUTION relax timer start
        self._latched_at: float | None = None  # handoff timer start

    @property
    def state(self) -> SafetyState:
        """Current state (read-only)."""
        return self._state

    def step(self, inp: FSMInput) -> Decision:
        """Consume one update and return the decision. Never raises.

        The new state is computed first and committed only at the end, so an unexpected
        exception anywhere in the update leaves the state unchanged, and the fallback
        decision carries the current state's protective action.
        """
        previous = self._state
        try:
            checked = check_input(inp, self._last_t, self._cfg.min_confidence)
            new_state = self._next_state(checked)
            action = self._choose_action(new_state, checked)
            decision = Decision(
                t_s=checked.t,
                previous_state=previous,
                state=new_state,
                action=action,
                distress_alert=new_state in POST_LATCH_STATES,
                safe_branch=bool(checked.reasons),
                safe_branch_reasons=checked.reasons,
            )
        except Exception:  # deliberately broad: an update must never crash the call
            self._below_since = None  # a half-finished update never counts toward relaxing
            return Decision(
                t_s=None,
                previous_state=previous,
                state=previous,
                action=self._protective[previous],
                distress_alert=previous in POST_LATCH_STATES,
                safe_branch=True,
                safe_branch_reasons=("internal_error",),
            )
        if checked.t is not None:
            self._last_t = checked.t
        self._state = new_state
        return decision

    # --- transitions -------------------------------------------------------

    def _next_state(self, c: _Checked) -> SafetyState:
        """Compute the next state. Post-latch states have no path to a lower state."""
        state = self._state
        if state is SafetyState.HANDOFF:
            return SafetyState.HANDOFF
        if state is SafetyState.DISTRESS_LATCH:
            return SafetyState.HANDOFF if self._handoff_due(c) else SafetyState.DISTRESS_LATCH

        # NORMAL or CAUTION. Rising is allowed whenever the triggering signal itself is
        # valid, even on the safe branch, because rising is the protective direction.
        if c.vulnerable or (c.p is not None and c.p >= self._cfg.distress_latch):
            self._latched_at = c.t  # may be None; the handoff clock then starts later
            return SafetyState.DISTRESS_LATCH
        if c.p is not None and c.p >= self._cfg.caution_enter:
            self._below_since = None
            return SafetyState.CAUTION
        if state is SafetyState.CAUTION and self._relax_due(c):
            self._below_since = None
            return SafetyState.NORMAL
        return state

    def _handoff_due(self, c: _Checked) -> bool:
        """DISTRESS_LATCH -> HANDOFF once handoff_delay_s has passed since the latch."""
        if c.t is None:
            return False
        if self._latched_at is None:  # latch happened on an update with invalid time
            self._latched_at = c.t
            return False
        return c.t - self._latched_at >= self._cfg.handoff_delay_s

    def _relax_due(self, c: _Checked) -> bool:
        """CAUTION -> NORMAL only after clean, low-distress updates for relax_hold_s."""
        cfg = self._cfg
        if (
            not cfg.relax_enabled
            or cfg.relax_below_prob is None
            or cfg.relax_hold_s is None
            or c.reasons
            or c.p is None
            or c.t is None
        ):
            self._below_since = None  # safe branch resets the timer: it never lowers state
            return False
        if c.p >= cfg.relax_below_prob:
            self._below_since = None
            return False
        if self._below_since is None:
            self._below_since = c.t
        return c.t - self._below_since >= cfg.relax_hold_s

    # --- actions -----------------------------------------------------------

    def _choose_action(self, state: SafetyState, c: _Checked) -> StateAction:
        """Pick this state's action. Each branch can only name its own state's enum."""
        allowed = self._cfg.allowed_actions[state]
        if c.reasons:
            return protective_action(allowed)
        preferred: StateAction
        if state is SafetyState.NORMAL:
            preferred = NormalAction.CONTINUE
        elif state is SafetyState.CAUTION:
            preferred = (
                CautionAction.OFFER_RESTRUCTURING
                if self._restructure_indicated(c)
                else CautionAction.SLOW_EMPATHISE
            )
        elif state is SafetyState.DISTRESS_LATCH:
            preferred = LatchAction.SLOW_EMPATHISE
        else:
            preferred = HandoffAction.HAND_OFF
        return preferred if preferred in allowed else protective_action(allowed)

    def _restructure_indicated(self, c: _Checked) -> bool:
        """OFFER_RESTRUCTURING rule (CAUTION only). Off unless configured."""
        cfg = self._cfg
        if not cfg.restructure_states or cfg.restructure_min_prob is None or c.state_probs is None:
            return False
        best = max(c.state_probs.get(name, 0.0) for name in cfg.restructure_states)
        return best >= cfg.restructure_min_prob
