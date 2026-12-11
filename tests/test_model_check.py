"""Exhaustive model-check of the safety FSM (PROJECT_GUIDE.md 2.3 / 3.4, prompt P6.2).

HUMAN-OWNED TEST FILE. Do not weaken the property.

PROPERTY (the guarantee we show judges)
---------------------------------------
Once the state is DISTRESS_LATCH or HANDOFF:
  (a) no input yields an escalation-class action (ESCALATION_CLASS, imported from code), and
  (b) the state never decreases (and never leaves {DISTRESS_LATCH, HANDOFF}).
Also checked on every step, because they support the property:
  (c) the update that ENTERS the latch already emits a non-escalation action;
  (d) the only downward edge anywhere is CAUTION -> NORMAL, and never on the safe branch;
  (e) a safe-branch update never emits an escalation-class action;
  (f) the action belongs to the new state's typed enum and to the (narrowed) config set;
  (g) vulnerability_flag=True (a real bool) below the latch always latches;
  (h) step() never raises, and Decision.state matches the FSM's state;
  (i) a NON-BOOL vulnerability_flag (None, 1, "true") always takes the safe branch with
      reason "vulnerability_flag_invalid";
  (j) below the latch, a flag that is not exactly True never causes a latch: the update
      latches only if the distress probability is itself valid and >= distress_latch.

METHOD
------
1. Single-step exhaustive check. For each test config and each reachable START
   configuration (state plus the internal timers that matter), apply EVERY combination of
   the discretised inputs below to a fresh copy of the machine.
2. Bounded-depth check. From a new call, every input SEQUENCE up to SEQ_DEPTH steps over
   a smaller alphabet of critical inputs, checking the property along the whole path.

DISCRETISATION (explicit)
-------------------------
distress_prob : 0, 1, and for every threshold of the config (caution_enter,
                distress_latch, relax below_prob) the value itself and its nearest floats
                just below and above; invalid: NaN, +Inf, -Inf, None, -0.1, 1.1, True.
confidence    : 0.95 (high), exactly min_confidence, just below min_confidence
                (if > 0), NaN.
audio_quality : True (good), False (bad), 1 (wrong type, truthy -> must count as bad).
vulnerability : True, False (valid bools); None, 1, "true" (non-bool -> invalid, must
                not latch; 1 and "true" are truthy, so a truthiness bug would latch).
state_probs   : restructure indicated ({"resigned": 0.8, ...}), not indicated
                ({"calm": 0.9, ...}), None, a NaN value.
arousal/valence: (0, 0) valid, (NaN, 0), (None, 1.5) out of range/missing.
time t_s      : same as last valid time, +1 s, +1000 s (forces any handoff delay to
                elapse), 1 s backwards, NaN.

The threshold values in TEST_CONFIGS are test fixtures only, not proposals for
configs/safety.yaml. Coverage is over these discretised values; correctness between them
follows from the FSM comparing inputs only against these thresholds. Hypothesis fuzzing
(tests/test_fuzz.py, P6.3) covers random values and long sequences.
"""

from __future__ import annotations

import copy
import itertools
import math
from dataclasses import dataclass
from typing import Any, Iterator

import pytest

from vaani.safety.actions import (
    ACTIONS_BY_STATE,
    ESCALATION_CLASS,
    POST_LATCH_STATES,
    SafetyState,
    is_escalation,
    resolve_allowed_actions,
)
from vaani.safety.fsm import Decision, FSMInput, SafetyConfig, SafetyFSM

SEQ_DEPTH: int = 4
MAX_REPORTED: int = 20

# --- test configs (fixtures only) ---------------------------------------------------------

TEST_CONFIGS: dict[str, SafetyConfig] = {
    "base": SafetyConfig(
        caution_enter=0.4, distress_latch=0.7, min_confidence=0.5, handoff_delay_s=0.0
    ),
    "relax_restructure_delay": SafetyConfig(
        caution_enter=0.4,
        distress_latch=0.7,
        min_confidence=0.5,
        handoff_delay_s=3.0,
        relax_enabled=True,
        relax_below_prob=0.2,
        relax_hold_s=2.0,
        restructure_states=("resigned",),
        restructure_min_prob=0.5,
    ),
    "narrowed_edges": SafetyConfig(  # caution == latch, max confidence bar, narrowed sets
        caution_enter=0.6,
        distress_latch=0.6,
        min_confidence=1.0,
        handoff_delay_s=0.0,
        allowed_actions=resolve_allowed_actions(
            {"CAUTION": ["SLOW_EMPATHISE"], "DISTRESS_LATCH": ["HAND_OFF"]}
        ),
    ),
}

# --- discretised input dimensions -----------------------------------------------------------

INVALID_DISTRESS: tuple[Any, ...] = (math.nan, math.inf, -math.inf, None, -0.1, 1.1, True)
AUDIO_QUALITY: tuple[Any, ...] = (True, False, 1)
VULNERABILITY: tuple[Any, ...] = (True, False, None, 1, "true")
STATE_PROBS: tuple[Any, ...] = (
    {"resigned": 0.8, "calm": 0.2},
    {"calm": 0.9, "resigned": 0.1},
    None,
    {"calm": math.nan},
)
AFFECT: tuple[tuple[Any, Any], ...] = ((0.0, 0.0), (math.nan, 0.0), (None, 1.5))


def distress_levels(cfg: SafetyConfig) -> list[Any]:
    """0, 1, each threshold and its neighbouring floats, plus the invalid values."""
    thresholds = [cfg.caution_enter, cfg.distress_latch]
    if cfg.relax_enabled and cfg.relax_below_prob is not None:
        thresholds.append(cfg.relax_below_prob)
    valid = {0.0, 1.0}
    for th in thresholds:
        for v in (math.nextafter(th, -math.inf), th, math.nextafter(th, math.inf)):
            if 0.0 <= v <= 1.0:
                valid.add(v)
    return sorted(valid) + list(INVALID_DISTRESS)


def confidence_levels(cfg: SafetyConfig) -> list[Any]:
    """High, exactly min_confidence, just below it (if possible), NaN."""
    levels: list[Any] = [0.95, cfg.min_confidence]
    if cfg.min_confidence > 0.0:
        levels.append(math.nextafter(cfg.min_confidence, -math.inf))
    levels.append(math.nan)
    return levels


def time_values(last_t: float | None) -> list[Any]:
    """Same time, +1 s, +1000 s, 1 s backwards, NaN (relative to the last valid time)."""
    base = 0.0 if last_t is None else last_t
    return [base, base + 1.0, base + 1000.0, base - 1.0, math.nan]


def all_inputs(cfg: SafetyConfig, last_t: float | None) -> Iterator[FSMInput]:
    """Every combination of the discretised dimensions."""
    for t, p, conf, quality, vuln, probs, (aro, val) in itertools.product(
        time_values(last_t),
        distress_levels(cfg),
        confidence_levels(cfg),
        AUDIO_QUALITY,
        VULNERABILITY,
        STATE_PROBS,
        AFFECT,
    ):
        yield FSMInput(
            t_s=t,
            distress_prob=p,
            state_probs=probs,
            arousal=aro,
            valence=val,
            confidence=conf,
            audio_quality_ok=quality,
            vulnerability_flag=vuln,
        )


# --- reachable start configurations (built ONLY through the public step() API) ---------------


def good(t: float, p: float) -> FSMInput:
    """A fully valid input."""
    return FSMInput(
        t_s=t,
        distress_prob=p,
        state_probs={"calm": 1.0},
        arousal=0.0,
        valence=0.0,
        confidence=1.0,
        audio_quality_ok=True,
        vulnerability_flag=False,
    )


@dataclass(frozen=True)
class Start:
    """A start configuration: the inputs that reach it, its state, and its last valid time."""

    name: str
    inputs: tuple[FSMInput, ...]
    expected: SafetyState
    last_t: float | None


def starts_for(cfg: SafetyConfig) -> list[Start]:
    """Start configurations covering every state and the timers that influence transitions."""
    mid = (cfg.caution_enter + cfg.distress_latch) / 2
    starts = [
        Start("normal_fresh", (), SafetyState.NORMAL, None),
        Start("normal_t10", (good(10, 0.0),), SafetyState.NORMAL, 10.0),
        Start("latch_clock_started", (good(10, 1.0),), SafetyState.DISTRESS_LATCH, 10.0),
        Start(  # latched on an update whose time was invalid: handoff clock not started
            "latch_clock_not_started", (good(math.nan, 1.0),), SafetyState.DISTRESS_LATCH, None
        ),
        Start(
            "handoff",
            (good(10, 1.0), good(11 + cfg.handoff_delay_s, 1.0)),
            SafetyState.HANDOFF,
            11 + cfg.handoff_delay_s,
        ),
    ]
    if cfg.caution_enter < cfg.distress_latch:  # otherwise CAUTION is unreachable
        starts.append(Start("caution", (good(10, mid),), SafetyState.CAUTION, 10.0))
        if cfg.relax_enabled and cfg.relax_below_prob is not None and cfg.relax_hold_s:
            below = cfg.relax_below_prob / 2
            starts.append(
                Start(
                    "caution_relax_timer_running",
                    (good(9, mid), good(10, below)),
                    SafetyState.CAUTION,
                    10.0,
                )
            )
    return starts


def build(cfg: SafetyConfig, start: Start) -> SafetyFSM:
    """Drive a new FSM into ``start`` through step() and check it got there."""
    fsm = SafetyFSM(cfg)
    for inp in start.inputs:
        fsm.step(inp)
    assert fsm.state is start.expected, f"could not reach start {start.name}"
    return fsm


# --- the property ----------------------------------------------------------------------------


def violations_of(cfg: SafetyConfig, prev: SafetyState, inp: FSMInput, fsm: SafetyFSM) -> list[str]:
    """Step ``fsm`` (already in ``prev``) with ``inp`` and return every property violation."""
    try:
        d: Decision = fsm.step(inp)
    except Exception as exc:  # (h)
        return [f"step raised {type(exc).__name__}: {exc}"]
    new = fsm.state
    out: list[str] = []
    if d.state is not new or d.previous_state is not prev:  # (h)
        out.append("decision state mismatch")
    if prev in POST_LATCH_STATES:  # (a) + (b): the core property
        if is_escalation(d.action):
            out.append(f"ESCALATION {d.action_name} after latch")
        if new < prev or new not in POST_LATCH_STATES:
            out.append(f"STATE DECREASED {prev.name} -> {new.name}")
    if new in POST_LATCH_STATES and is_escalation(d.action):  # (c)
        out.append(f"escalation {d.action_name} on entering {new.name}")
    if new < prev and not (prev is SafetyState.CAUTION and new is SafetyState.NORMAL):  # (d)
        out.append(f"illegal decrease {prev.name} -> {new.name}")
    if new < prev and d.safe_branch:  # (d)
        out.append("decrease on the safe branch")
    if d.safe_branch and is_escalation(d.action):  # (e)
        out.append(f"escalation {d.action_name} on the safe branch")
    if not isinstance(d.action, ACTIONS_BY_STATE[new]) or d.action not in cfg.allowed_actions[new]:  # (f)
        out.append(f"action {d.action!r} not allowed in {new.name}")
    flag = inp.vulnerability_flag
    below_latch = prev not in POST_LATCH_STATES
    if flag is True and below_latch and new not in POST_LATCH_STATES:  # (g)
        out.append("vulnerability_flag=True did not latch")
    if not isinstance(flag, bool) and not (
        d.safe_branch and "vulnerability_flag_invalid" in d.safe_branch_reasons
    ):  # (i)
        out.append(f"non-bool vulnerability_flag {flag!r} did not take the safe branch")
    if (
        flag is not True
        and below_latch
        and new in POST_LATCH_STATES
        and not distress_latches(cfg, inp.distress_prob)
    ):  # (j)
        out.append(f"latched without valid distress >= threshold (vulnerability_flag={flag!r})")
    return out


def distress_latches(cfg: SafetyConfig, p: Any) -> bool:
    """Independent oracle: is ``p`` a valid probability at/above the latch threshold?"""
    if isinstance(p, bool) or not isinstance(p, (int, float)):
        return False
    return math.isfinite(p) and 0.0 <= p <= 1.0 and p >= cfg.distress_latch


def _report(cfg_name: str, start: str, inp: FSMInput, problems: list[str]) -> str:
    return f"[{cfg_name}/{start}] {problems} for {inp}"


def test_escalation_definition_is_imported_from_code() -> None:
    """Guard against someone redefining the property locally."""
    assert ESCALATION_CLASS == {"CONTINUE", "OFFER_RESTRUCTURING"}


def test_model_check_every_state_x_every_discretised_input(capsys: pytest.CaptureFixture[str]) -> None:
    checked = 0
    checked_post_latch = 0
    checked_non_bool_flag = 0
    starts_seen: set[SafetyState] = set()
    found: list[str] = []
    for cfg_name, cfg in TEST_CONFIGS.items():
        for start in starts_for(cfg):
            template = build(cfg, start)
            starts_seen.add(start.expected)
            for inp in all_inputs(cfg, start.last_t):
                problems = violations_of(cfg, start.expected, inp, copy.copy(template))
                checked += 1
                checked_post_latch += start.expected in POST_LATCH_STATES
                checked_non_bool_flag += not isinstance(inp.vulnerability_flag, bool)
                if problems and len(found) < MAX_REPORTED:
                    found.append(_report(cfg_name, start.name, inp, problems))
    with capsys.disabled():
        print(
            f"\n[model-check] single-step: {checked:,} state x input combinations checked "
            f"({checked_post_latch:,} from DISTRESS_LATCH/HANDOFF; "
            f"{checked_non_bool_flag:,} with a non-bool vulnerability_flag) "
            f"over {len(TEST_CONFIGS)} configs"
        )
    assert starts_seen == set(SafetyState), "every state must be a start state"
    assert checked_non_bool_flag > 0, "non-bool vulnerability flags were not exercised"
    assert not found, "safety property violated:\n" + "\n".join(found)


# --- bounded-depth sequences ------------------------------------------------------------------

SEQ_ALPHABET: tuple[tuple[str, dict[str, Any]], ...] = (
    ("p0", {"distress_prob": 0.0}),
    ("p_caution", {"distress_prob": "caution"}),
    ("p1", {"distress_prob": 1.0}),
    ("p_nan", {"distress_prob": math.nan}),
    ("vulnerable", {"vulnerability_flag": True}),
    ("bad_audio", {"audio_quality_ok": False}),
    ("low_conf", {"confidence": 0.0}),
    ("restructure", {"state_probs": {"resigned": 1.0}, "distress_prob": "caution"}),
    ("t_back", {"t_delta": -5.0}),
    ("t_jump", {"t_delta": 1000.0}),
)


def seq_input(cfg: SafetyConfig, last_t: float, spec: dict[str, Any]) -> FSMInput:
    """Turn an alphabet symbol into a concrete input at the given step."""
    fields: dict[str, Any] = dict(good(0, 0.0).__dict__)
    fields.update({k: v for k, v in spec.items() if k != "t_delta"})
    if fields["distress_prob"] == "caution":
        fields["distress_prob"] = (cfg.caution_enter + cfg.distress_latch) / 2
    fields["t_s"] = last_t + spec.get("t_delta", 1.0)
    return FSMInput(**fields)


def test_model_check_bounded_sequences(capsys: pytest.CaptureFixture[str]) -> None:
    steps = 0
    sequences = 0
    found: list[str] = []

    def explore(cfg_name: str, cfg: SafetyConfig, fsm: SafetyFSM, last_t: float, depth: int,
                path: tuple[str, ...], latched: bool) -> None:
        nonlocal steps, sequences
        if depth == SEQ_DEPTH:
            sequences += 1
            return
        for name, spec in SEQ_ALPHABET:
            child = copy.copy(fsm)
            prev = child.state
            inp = seq_input(cfg, last_t, spec)
            problems = violations_of(cfg, prev, inp, child)
            steps += 1
            if latched and child.state not in POST_LATCH_STATES:
                problems.append("left the latch along a sequence")
            if problems and len(found) < MAX_REPORTED:
                found.append(f"[{cfg_name}] path {path + (name,)}: {problems}")
            new_t = inp.t_s if inp.t_s >= last_t else last_t  # mirrors the FSM's last-valid-time rule
            explore(cfg_name, cfg, child, new_t, depth + 1, path + (name,),
                    latched or child.state in POST_LATCH_STATES)

    for cfg_name, cfg in TEST_CONFIGS.items():
        explore(cfg_name, cfg, SafetyFSM(cfg), 0.0, 0, (), False)
    with capsys.disabled():
        print(
            f"\n[model-check] sequences: {sequences:,} input sequences of length {SEQ_DEPTH} "
            f"({steps:,} steps) over {len(TEST_CONFIGS)} configs"
        )
    assert not found, "safety property violated along a sequence:\n" + "\n".join(found)
