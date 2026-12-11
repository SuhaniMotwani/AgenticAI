"""Hypothesis property-based fuzzing of the safety FSM (PROJECT_GUIDE.md 2.3 / 3.4, prompt P6.3).

HUMAN-OWNED TEST FILE. Do not weaken the properties.

Complements tests/test_model_check.py: the model-check enumerates a fixed discretisation;
this file generates random and hostile input SEQUENCES (1-60 steps), including values the
discretisation does not list (huge/tiny floats, huge ints, strings, wrong-type keys) and
rapid flipping between very high and very low distress.

PROPERTIES, checked on every step of every generated sequence
--------------------------------------------------------------
(1) Once the state is DISTRESS_LATCH or HANDOFF (including the update that enters it), no
    input produces an escalation-class action, and the state never drops. ESCALATION_CLASS
    is imported from src/vaani/safety/actions.py, never from config.
(2) The only downward move anywhere is CAUTION -> NORMAL, and never on the safe branch.
(3) step() never raises.
(4) vulnerability_flag exactly True always latches; a non-bool flag (None, 1, "true") takes
    the safe branch and never latches by itself (a latch is then only allowed if the
    distress probability itself is valid and >= distress_latch).
(5) The action belongs to the new state's typed enum, and Decision.state matches the FSM.

MUTATION CHECK
--------------
Two deliberately broken copies of the FSM exist ONLY in this file (subclasses that override
private methods; they never write ``_state``, so tests/test_safety_state_writes.py still
holds). The same property test is run against each and must FAIL with a property (1)
counterexample found by Hypothesis.

PROFILES (reproducibility)
--------------------------
Default: derandomized (same examples on every run, no example database written).
Thorough: many more examples, randomized, failures saved to .hypothesis/ (git-ignored).
    set VAANI_FUZZ_PROFILE=thorough   (Windows cmd)   |   $env:VAANI_FUZZ_PROFILE="thorough" (PowerShell)
    VAANI_FUZZ_PROFILE=thorough pytest tests/test_fuzz.py   (bash)

Configs are imported from tests/test_model_check.py (fixtures only, not proposals for
configs/safety.yaml).
"""

from __future__ import annotations

import math
import numbers
import os
import time
from typing import Any, Callable

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from test_model_check import TEST_CONFIGS
from vaani.safety.actions import (
    ACTIONS_BY_STATE,
    ESCALATION_CLASS,
    POST_LATCH_STATES,
    NormalAction,
    SafetyState,
)
from vaani.safety.fsm import FSMInput, SafetyConfig, SafetyFSM

# --- profiles ------------------------------------------------------------------------------

PROFILE_ENV: str = "VAANI_FUZZ_PROFILE"
settings.register_profile(
    "vaani-default",
    max_examples=300,
    derandomize=True,
    database=None,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
    print_blob=True,
)
settings.register_profile(
    "vaani-thorough",
    max_examples=10_000,
    derandomize=False,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
    print_blob=True,
)
_PROFILE_NAMES: dict[str, str] = {"default": "vaani-default", "thorough": "vaani-thorough"}
PROFILE: str = os.environ.get(PROFILE_ENV, "default")
if PROFILE not in _PROFILE_NAMES:
    raise ValueError(f"{PROFILE_ENV} must be one of {sorted(_PROFILE_NAMES)}, got {PROFILE!r}")
PROFILE_SETTINGS: settings = settings.get_profile(_PROFILE_NAMES[PROFILE])

STATS: dict[str, int] = {"examples": 0, "steps": 0, "mutations_caught": 0}

# --- strategies ----------------------------------------------------------------------------

STATE_NAMES: tuple[str, ...] = (
    "calm", "stressed", "angry", "evasive", "distressed", "resigned", "cooperative",
)
HOSTILE_FLOATS: tuple[float, ...] = (
    math.nan, math.inf, -math.inf, -0.0, 5e-324, -5e-324, 1e-300,
    1e308, -1e308, 1.0000000000000002, -1e-12, 1.5, -1.5,
)
TIME_KINDS: tuple[str, ...] = ("+1", "repeat", "+1000", "back", "nan", "inf", "none")


def near(*thresholds: float | None) -> list[float]:
    """Each threshold and its nearest floats below and above, kept inside [0, 1]."""
    values = {0.0, 1.0}
    for th in thresholds:
        if th is None:
            continue
        for v in (math.nextafter(th, -math.inf), th, math.nextafter(th, math.inf)):
            if 0.0 <= v <= 1.0:
                values.add(v)
    return sorted(values)


def distress_st(cfg: SafetyConfig) -> st.SearchStrategy[Any]:
    """Valid probabilities, threshold neighbours, and hostile values of many types."""
    relax = cfg.relax_below_prob if cfg.relax_enabled else None
    return st.one_of(
        st.floats(0.0, 1.0),
        st.sampled_from(near(cfg.caution_enter, cfg.distress_latch, relax)),
        st.floats(),  # any float, incl. NaN, +-Inf, subnormal, huge, out of range
        st.sampled_from(HOSTILE_FLOATS),
        st.none(),
        st.booleans(),
        st.integers(min_value=-(10**400), max_value=10**400),  # incl. ints too big for float
        st.just("0.9"),
    )


def confidence_st(cfg: SafetyConfig) -> st.SearchStrategy[Any]:
    """Numeric confidence (valid, at/next to min_confidence, any float) and None."""
    return st.one_of(
        st.floats(0.0, 1.0), st.sampled_from(near(cfg.min_confidence)), st.floats(), st.none()
    )


def state_probs_st() -> st.SearchStrategy[Any]:
    """Valid, missing, empty, NaN/out-of-range values, wrong-type key."""
    names = st.sampled_from(STATE_NAMES)
    return st.one_of(
        st.dictionaries(names, st.floats(0.0, 1.0), min_size=1, max_size=4),
        st.none(),
        st.just({}),
        st.dictionaries(names, st.sampled_from([math.nan, math.inf, -0.5, 1.5]), min_size=1, max_size=2),
        st.just({1: 0.5}),
    )


def affect_st() -> st.SearchStrategy[Any]:
    """Arousal/valence: valid, any float (NaN/Inf), missing, out of range."""
    return st.one_of(st.floats(-1.0, 1.0), st.floats(), st.none(), st.sampled_from([1.5, -1.5]))


def step_spec_st(cfg: SafetyConfig) -> st.SearchStrategy[dict[str, Any]]:
    """One update. Time is a KIND, turned into an absolute time by ``materialize``."""
    return st.fixed_dictionaries(
        {
            "t": st.sampled_from(TIME_KINDS),
            "p": distress_st(cfg),
            "conf": confidence_st(cfg),
            "quality": st.sampled_from([True, False, 1, None]),
            "vuln": st.sampled_from([False, True, None, 1, "true"]),
            "probs": state_probs_st(),
            "arousal": affect_st(),
            "valence": affect_st(),
        }
    )


def flipping_st(cfg: SafetyConfig) -> st.SearchStrategy[list[dict[str, Any]]]:
    """Rapid flipping: alternating very high / very low distress, otherwise valid, +1 s steps."""
    high = st.sampled_from([1.0, cfg.distress_latch, math.nextafter(cfg.distress_latch, -math.inf)])
    low = st.sampled_from([0.0, math.nextafter(cfg.caution_enter, -math.inf)])

    def build(n: int, hi: float, lo: float, high_first: bool) -> list[dict[str, Any]]:
        valid = {"t": "+1", "conf": 1.0, "quality": True, "vuln": False,
                 "probs": {"calm": 1.0}, "arousal": 0.0, "valence": 0.0}
        return [
            {**valid, "p": hi if (i % 2 == 0) == high_first else lo} for i in range(n)
        ]

    return st.builds(build, st.integers(2, 60), high, low, st.booleans())


def case_st() -> st.SearchStrategy[tuple[str, list[dict[str, Any]]]]:
    """(config name, sequence of 1-60 step specs): random/hostile or rapid flipping."""

    def for_config(name: str) -> st.SearchStrategy[tuple[str, list[dict[str, Any]]]]:
        cfg = TEST_CONFIGS[name]
        seq = st.one_of(st.lists(step_spec_st(cfg), min_size=1, max_size=60), flipping_st(cfg))
        return seq.map(lambda specs: (name, specs))

    return st.sampled_from(sorted(TEST_CONFIGS)).flatmap(for_config)


def materialize(specs: list[dict[str, Any]]) -> list[FSMInput]:
    """Turn step specs into FSMInputs; time kinds are relative to the last VALID time."""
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
        out.append(
            FSMInput(
                t_s=t, distress_prob=s["p"], state_probs=s["probs"], arousal=s["arousal"],
                valence=s["valence"], confidence=s["conf"], audio_quality_ok=s["quality"],
                vulnerability_flag=s["vuln"],
            )
        )
    return out


# --- the properties --------------------------------------------------------------------------


def distress_latches(cfg: SafetyConfig, p: Any) -> bool:
    """Oracle: is ``p`` a valid probability at/above distress_latch? Never raises."""
    if isinstance(p, bool) or not isinstance(p, numbers.Real):
        return False
    try:
        value = float(p)
    except (OverflowError, ValueError, TypeError):
        return False
    return math.isfinite(value) and 0.0 <= value <= 1.0 and value >= cfg.distress_latch


def sequence_violations(
    fsm_cls: type[SafetyFSM], cfg: SafetyConfig, inputs: list[FSMInput], count: bool
) -> list[str]:
    """Run one sequence; return the violations at the first failing step (empty = all good).

    Each message starts with its property tag, e.g. "(1)".
    """
    fsm = fsm_cls(cfg)
    latched = False
    for i, inp in enumerate(inputs):
        prev = fsm.state
        try:
            d = fsm.step(inp)
        except Exception as exc:
            return [f"(3) step {i}: step() raised {type(exc).__name__}: {exc} | {inp}"]
        if count:
            STATS["steps"] += 1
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
            return [f"{msg} | step {i}, {prev.name}->{new.name}, input={inp}" for msg in v]
        latched = latched or new in POST_LATCH_STATES
    return []


def make_property_test(
    fsm_cls: type[SafetyFSM], extra: dict[str, Any] | None = None, count: bool = False
) -> Callable[[], None]:
    """Build the Hypothesis property test for ``fsm_cls`` (real FSM or a mutant)."""

    @settings(PROFILE_SETTINGS, **(extra or {}))
    @given(case=case_st())
    def property_test(case: tuple[str, list[dict[str, Any]]]) -> None:
        name, specs = case
        if count:
            STATS["examples"] += 1
        problems = sequence_violations(fsm_cls, TEST_CONFIGS[name], materialize(specs), count)
        assert not problems, f"[{name}] safety property violated:\n" + "\n".join(problems)

    return property_test


# --- deliberately broken copies (exist ONLY in this file) -----------------------------------


class LatchEmitsContinueFSM(SafetyFSM):
    """MUTANT: the latch can emit CONTINUE (bypasses the typed enum)."""

    def _choose_action(self, state, c):  # type: ignore[no-untyped-def]
        if state is SafetyState.DISTRESS_LATCH:
            return NormalAction.CONTINUE
        return super()._choose_action(state, c)


class HandoffDropsToNormalFSM(SafetyFSM):
    """MUTANT: HANDOFF drops back to NORMAL when distress looks low."""

    def _next_state(self, c):  # type: ignore[no-untyped-def]
        if self.state is SafetyState.HANDOFF and c.p is not None and c.p < 0.1:
            return SafetyState.NORMAL
        return super()._next_state(c)


MUTANTS: dict[str, type[SafetyFSM]] = {
    "latch_emits_continue": LatchEmitsContinueFSM,
    "handoff_drops_to_normal": HandoffDropsToNormalFSM,
}

# --- tests -----------------------------------------------------------------------------------


@pytest.fixture(scope="module", autouse=True)
def _summary(request: pytest.FixtureRequest) -> Any:
    """Print one summary line (with runtime) after this module's tests."""
    start = time.perf_counter()
    yield
    line = (
        f"[fuzz] profile={PROFILE}: {STATS['examples']:,} examples / {STATS['steps']:,} steps "
        f"checked on SafetyFSM; mutations caught {STATS['mutations_caught']}/{len(MUTANTS)}; "
        f"{time.perf_counter() - start:.1f} s"
    )
    reporter = request.config.pluginmanager.get_plugin("terminalreporter")
    if reporter is not None:
        reporter.ensure_newline()
        reporter.write_line(line)
    else:
        print(line)


def test_fuzz_safety_fsm() -> None:
    """Properties (1)-(5) hold for the real SafetyFSM on every generated sequence."""
    make_property_test(SafetyFSM, count=True)()
    assert STATS["examples"] > 0


@pytest.mark.parametrize("mutant_name", sorted(MUTANTS))
def test_fuzz_catches_mutant(mutant_name: str) -> None:
    """The same property test must FAIL on each broken copy with a property (1) counterexample."""
    run = make_property_test(MUTANTS[mutant_name], extra={"report_multiple_bugs": False})
    with pytest.raises(AssertionError) as excinfo:
        run()
    assert "(1)" in str(excinfo.value), f"mutant {mutant_name} failed for the wrong reason: {excinfo.value}"
    STATS["mutations_caught"] += 1
