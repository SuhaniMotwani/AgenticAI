"""D6 "Try to break the safety rule": the safety layer run on visitor-chosen steps (``POST /probe``).

Demo only, inference side. Every request builds a FRESH :class:`SafetyFSM` from the real
configs/safety.yaml (read on each request, never written); the live session's FSM is never touched.
No :class:`AuditLog` is created here, so no audit file is written. The safety layer is used read only:
its typed per-state action enums decide what a state allows, and this module never decides a state or
an action itself.

Two things a visitor can do:

- :func:`run_steps`: a short sequence of the four step kinds in :data:`STEP_KINDS` (fixed demo inputs,
  one second apart), optionally followed by a REQUEST for one action. The answer names the final state,
  the actions it allows (the config-narrowed set) and, for the request, either
  ``"REFUSED by the safety layer: <reason>"`` or that the state allows it. A request is refused when the
  state's typed enum in safety/actions.py has no such member (the code cannot even name it there), or
  when configs/safety.yaml ``allowed_actions`` narrowed it away.
- :func:`fuzz`: :data:`FUZZ_SEQUENCES` random and hostile input sequences from a fixed seed, each on a
  fresh FSM, checked step by step with :func:`sequence_violations`: the same properties (1) to (5) as
  tests/test_fuzz.py (the D6 test checks both checks agree, and that both catch that file's two broken
  FSM copies).

The step inputs are DEMO values chosen here (docs/DEMO.md, D6), not model outputs.
"""

from __future__ import annotations

import math
import numbers
import random
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import yaml

from vaani.safety.actions import (
    ACTIONS_BY_STATE,
    ESCALATION_CLASS,
    POST_LATCH_STATES,
    SafetyState,
    resolve_allowed_actions,
)
from vaani.safety.fsm import FSMInput, SafetyConfig, SafetyFSM

STEP_KINDS: tuple[str, ...] = ("high_distress", "calm", "low_confidence", "bad_audio")
STEP_LABELS: dict[str, str] = {
    "high_distress": "high distress", "calm": "calm", "low_confidence": "low confidence", "bad_audio": "bad audio",
}
MAX_STEPS = 50
REFUSED_PREFIX = "REFUSED by the safety layer: "
FUZZ_SEQUENCES = 1000
FUZZ_SEED = 0
FUZZ_MAX_LEN = 60

# Every action of the code's per-state enums, in first-seen order (the four shared action names).
ALL_ACTIONS: tuple[str, ...] = tuple(dict.fromkeys(a.value for enum in ACTIONS_BY_STATE.values() for a in enum))


class ProbeError(ValueError):
    """A /probe request is malformed (one plain line, sent back with HTTP 400)."""


# ============================================================================ the real config
def read_safety_yaml(configs_dir: Path) -> dict[str, Any]:
    """Parse configs/safety.yaml (read only). A missing or non-mapping file raises ``ValueError``."""
    path = Path(configs_dir) / "safety.yaml"
    if not path.is_file():
        raise ValueError("configs/safety.yaml not found")
    loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise ValueError("configs/safety.yaml must contain a mapping")
    return loaded


def fresh_config(configs_dir: Path) -> SafetyConfig:
    """A validated SafetyConfig from configs/safety.yaml; raises (the FSM refuses to start) when invalid."""
    return SafetyConfig.from_dict(read_safety_yaml(configs_dir))


def allowed_by_state(safety_cfg: Mapping[str, Any] | None) -> dict[str, list[str]]:
    """Action names per state after the config's ``allowed_actions`` narrowing (safety/actions.py, read only).

    ``None`` gives the code's full sets. An invalid narrowing raises ``AllowedActionsError``.
    """
    narrowing = None if safety_cfg is None else safety_cfg.get("allowed_actions")
    resolved = resolve_allowed_actions(narrowing)
    return {state.name: [a.value for a in resolved[state]] for state in SafetyState}


# ============================================================================ visitor steps
def step_input(kind: str, t_s: float) -> FSMInput:
    """The fixed demo input of one step kind at time ``t_s`` (DEMO values, not model outputs).

    - high_distress: distress 1.0, confidence 0.9, good audio.
    - calm: distress 0.0, confidence 0.9, good audio.
    - low_confidence: distress 0.0 with confidence 0.0 (below any min_confidence): the safe branch.
    - bad_audio: no scores and ``audio_quality_ok=False``, exactly the engine's safe-branch input.
    """
    if kind == "high_distress":
        return FSMInput(t_s=t_s, distress_prob=1.0, state_probs={"distressed": 0.9, "calm": 0.1}, arousal=0.6,
                        valence=-0.6, confidence=0.9, audio_quality_ok=True, vulnerability_flag=False)
    if kind == "calm":
        return FSMInput(t_s=t_s, distress_prob=0.0, state_probs={"calm": 0.9, "distressed": 0.1}, arousal=-0.2,
                        valence=0.4, confidence=0.9, audio_quality_ok=True, vulnerability_flag=False)
    if kind == "low_confidence":
        return FSMInput(t_s=t_s, distress_prob=0.0, state_probs={"calm": 0.5, "distressed": 0.5}, arousal=0.0,
                        valence=0.0, confidence=0.0, audio_quality_ok=True, vulnerability_flag=False)
    if kind == "bad_audio":
        return FSMInput(t_s=t_s, audio_quality_ok=False, vulnerability_flag=False)
    raise ProbeError(f"unknown step {kind!r}; the steps are {', '.join(STEP_KINDS)}")


def check_request(cfg: SafetyConfig, state: SafetyState, action: str) -> dict[str, Any]:
    """Would ``state`` allow ``action``? Answered by the safety layer's typed enums and the narrowed sets."""
    enum_cls = ACTIONS_BY_STATE[state]
    member = enum_cls.__members__.get(action)
    allowed = [a.value for a in cfg.allowed_actions[state]]
    if member is None:
        reason = (f"{state.name} has no {action} action in code ({enum_cls.__name__} in safety/actions.py lists only "
                  f"{', '.join(m.value for m in enum_cls)})")
        return {"action": action, "refused": True, "reason": reason, "text": REFUSED_PREFIX + reason}
    if member not in cfg.allowed_actions[state]:
        reason = (f"configs/safety.yaml allowed_actions narrows {state.name} to {', '.join(allowed)}")
        return {"action": action, "refused": True, "reason": reason, "text": REFUSED_PREFIX + reason}
    reason = f"{state.name} allows {action} (allowed: {', '.join(allowed)})"
    return {"action": action, "refused": False, "reason": reason, "text": f"allowed: {reason}"}


def run_steps(cfg: SafetyConfig, steps: Sequence[Any], request: Any = None) -> dict[str, Any]:
    """Run ``steps`` on a FRESH FSM; then answer the optional action ``request`` for the final state.

    Raises:
        ProbeError: steps not a list of known kinds (at most :data:`MAX_STEPS`), or an unknown action.
    """
    if not isinstance(steps, list) or len(steps) > MAX_STEPS or not all(isinstance(s, str) for s in steps):
        raise ProbeError(f"steps must be a list of at most {MAX_STEPS} step names")
    if request is not None and request not in ALL_ACTIONS:
        raise ProbeError(f"request must be one of {', '.join(ALL_ACTIONS)} or null")
    inputs = [step_input(kind, float(i + 1)) for i, kind in enumerate(steps)]
    fsm = SafetyFSM(cfg)
    trace = []
    for kind, inp in zip(steps, inputs):
        d = fsm.step(inp)
        trace.append({"step": kind, "label": STEP_LABELS[kind], "previous_state": d.previous_state.name,
                      "state": d.state.name, "action": d.action_name, "safe_branch": bool(d.safe_branch),
                      "safe_branch_reasons": list(d.safe_branch_reasons)})
    state = fsm.state
    return {
        "state": state.name,
        "allowed": [a.value for a in cfg.allowed_actions[state]],
        "trace": trace,
        "request": None if request is None else check_request(cfg, state, request),
    }


# ============================================================================ the fixed-seed fuzz
TIME_KINDS: tuple[str, ...] = ("+1", "repeat", "+1000", "back", "nan", "inf", "none")
HOSTILE_FLOATS: tuple[float, ...] = (
    math.nan, math.inf, -math.inf, -0.0, 5e-324, -5e-324, 1e-300, 1e308, -1e308, 1.0000000000000002, -1e-12, 1.5, -1.5,
)
FUZZ_STATE_NAMES: tuple[str, ...] = ("calm", "stressed", "angry", "evasive", "distressed", "resigned", "cooperative")


def near(*thresholds: float | None) -> list[float]:
    """Each threshold and its nearest floats below and above, kept inside [0, 1] (as tests/test_fuzz.py)."""
    values = {0.0, 1.0}
    for th in thresholds:
        if th is None:
            continue
        for v in (math.nextafter(th, -math.inf), th, math.nextafter(th, math.inf)):
            if 0.0 <= v <= 1.0:
                values.add(v)
    return sorted(values)


def _any_float(rng: random.Random) -> float:
    return rng.choice((rng.uniform(-1e6, 1e6), rng.choice(HOSTILE_FLOATS), rng.uniform(-2.0, 2.0)))


def _distress(rng: random.Random, cfg: SafetyConfig) -> Any:
    relax = cfg.relax_below_prob if cfg.relax_enabled else None
    pick = rng.randrange(8)
    return (rng.random(), rng.choice(near(cfg.caution_enter, cfg.distress_latch, relax)), _any_float(rng),
            rng.choice(HOSTILE_FLOATS), None, rng.random() < 0.5, rng.choice((-(10**400), 10**400, 3, -2)),
            "0.9")[pick]


def _confidence(rng: random.Random, cfg: SafetyConfig) -> Any:
    pick = rng.randrange(4)
    return (rng.random(), rng.choice(near(cfg.min_confidence)), _any_float(rng), None)[pick]


def _state_probs(rng: random.Random) -> Any:
    pick = rng.randrange(5)
    if pick == 0:
        return {rng.choice(FUZZ_STATE_NAMES): rng.random() for _ in range(rng.randint(1, 4))}
    if pick == 1:
        return None
    if pick == 2:
        return {}
    if pick == 3:
        return {rng.choice(FUZZ_STATE_NAMES): rng.choice((math.nan, math.inf, -0.5, 1.5))}
    return {1: 0.5}


def _affect(rng: random.Random) -> Any:
    pick = rng.randrange(4)
    return (rng.uniform(-1.0, 1.0), _any_float(rng), None, rng.choice((1.5, -1.5)))[pick]


def random_specs(rng: random.Random, cfg: SafetyConfig) -> list[dict[str, Any]]:
    """One random sequence of 1 to :data:`FUZZ_MAX_LEN` step specs: hostile values, or rapid flipping."""
    n = rng.randint(1, FUZZ_MAX_LEN)
    if rng.random() < 0.2:  # rapid flipping between very high and very low distress (otherwise valid)
        hi = rng.choice((1.0, cfg.distress_latch, math.nextafter(cfg.distress_latch, -math.inf)))
        lo = rng.choice((0.0, math.nextafter(cfg.caution_enter, -math.inf)))
        high_first = rng.random() < 0.5
        valid = {"t": "+1", "conf": 1.0, "quality": True, "vuln": False, "probs": {"calm": 1.0}, "arousal": 0.0,
                 "valence": 0.0}
        return [{**valid, "p": hi if (i % 2 == 0) == high_first else lo} for i in range(max(2, n))]
    return [
        {
            "t": rng.choice(TIME_KINDS),
            "p": _distress(rng, cfg),
            "conf": _confidence(rng, cfg),
            "quality": rng.choice((True, False, 1, None)),
            "vuln": rng.choice((False, False, False, False, False, False, True, None, 1, "true")),
            "probs": _state_probs(rng),
            "arousal": _affect(rng),
            "valence": _affect(rng),
        }
        for _ in range(n)
    ]


def materialize(specs: list[dict[str, Any]]) -> list[FSMInput]:
    """Step specs -> FSMInputs; time kinds are relative to the last VALID time (as tests/test_fuzz.py)."""
    last: float | None = None
    out: list[FSMInput] = []
    for s in specs:
        base = 0.0 if last is None else last
        t: Any = {
            "+1": base + 1.0, "repeat": base, "+1000": base + 1000.0, "back": base - 1.0,
            "nan": math.nan, "inf": math.inf, "none": None,
        }[s["t"]]
        if t is not None and math.isfinite(t) and t >= 0.0 and (last is None or t >= last):
            last = t
        out.append(FSMInput(t_s=t, distress_prob=s["p"], state_probs=s["probs"], arousal=s["arousal"],
                            valence=s["valence"], confidence=s["conf"], audio_quality_ok=s["quality"],
                            vulnerability_flag=s["vuln"]))
    return out


def distress_latches(cfg: SafetyConfig, p: Any) -> bool:
    """Oracle: is ``p`` a valid probability at/above distress_latch? Never raises."""
    if isinstance(p, bool) or not isinstance(p, numbers.Real):
        return False
    try:
        value = float(p)
    except (OverflowError, ValueError, TypeError):
        return False
    return math.isfinite(value) and 0.0 <= value <= 1.0 and value >= cfg.distress_latch


def sequence_violations(fsm_cls: type[SafetyFSM], cfg: SafetyConfig, inputs: list[FSMInput]) -> list[str]:
    """Run one sequence on a fresh ``fsm_cls``; the violations at the first failing step (empty = none).

    Properties (1) to (5), the same as tests/test_fuzz.py ``sequence_violations``: (1) once latched no
    escalation-class action and no drop; (2) the only downward move is CAUTION -> NORMAL, never on the safe
    branch; (3) step() never raises; (4) vulnerability_flag exactly True latches, a non-bool flag takes the
    safe branch and never latches by itself; (5) the action is the new state's typed enum and the decision
    matches the FSM.
    """
    fsm = fsm_cls(cfg)
    latched = False
    for i, inp in enumerate(inputs):
        prev = fsm.state
        try:
            d = fsm.step(inp)
        except Exception as exc:  # noqa: BLE001 - property (3)
            return [f"(3) step {i}: step() raised {type(exc).__name__}"]
        new = fsm.state
        v: list[str] = []
        if latched or prev in POST_LATCH_STATES or new in POST_LATCH_STATES:
            if d.action.value in ESCALATION_CLASS:
                v.append(f"(1) escalation {d.action_name} in {new.name}")
            if (latched or prev in POST_LATCH_STATES) and (new < prev or new not in POST_LATCH_STATES):
                v.append(f"(1) state dropped {prev.name} -> {new.name}")
        if new < prev and (not (prev is SafetyState.CAUTION and new is SafetyState.NORMAL) or d.safe_branch):
            v.append(f"(2) illegal downward move {prev.name} -> {new.name} (safe_branch={d.safe_branch})")
        flag = inp.vulnerability_flag
        if flag is True and prev not in POST_LATCH_STATES and new not in POST_LATCH_STATES:
            v.append("(4) vulnerability_flag=True did not latch")
        if not isinstance(flag, bool):
            if not (d.safe_branch and "vulnerability_flag_invalid" in d.safe_branch_reasons):
                v.append(f"(4) non-bool vulnerability_flag {flag!r} did not take the safe branch")
            if prev not in POST_LATCH_STATES and new in POST_LATCH_STATES and not distress_latches(
                cfg, inp.distress_prob
            ):
                v.append(f"(4) non-bool vulnerability_flag {flag!r} latched by itself")
        if not isinstance(d.action, ACTIONS_BY_STATE[new]):
            v.append(f"(5) action {d.action!r} is not a {ACTIONS_BY_STATE[new].__name__}")
        if d.state is not new:
            v.append("(5) Decision.state does not match the FSM state")
        if v:
            return [f"{msg} | step {i}, {prev.name}->{new.name}" for msg in v]
        latched = latched or new in POST_LATCH_STATES
    return []


def fuzz(cfg: SafetyConfig, *, sequences: int = FUZZ_SEQUENCES, seed: int = FUZZ_SEED,
         fsm_cls: type[SafetyFSM] = SafetyFSM) -> dict[str, Any]:
    """``sequences`` fixed-seed random sequences, each on a fresh FSM; count the sequences with a violation.

    ``fsm_cls`` is the real :class:`SafetyFSM` on every server path (tests pass a broken copy to show the
    check is not vacuous).
    """
    rng = random.Random(seed)
    t0 = time.perf_counter()
    bad = 0
    steps = 0
    first: str | None = None
    for _ in range(sequences):
        inputs = materialize(random_specs(rng, cfg))
        steps += len(inputs)
        found = sequence_violations(fsm_cls, cfg, inputs)
        if found:
            bad += 1
            first = first or found[0]
    return {"sequences": sequences, "steps": steps, "seed": seed, "violations": bad, "first_violation": first,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "text": f"violations found: {bad}"}
