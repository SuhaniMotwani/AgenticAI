"""The LIVE configs/safety.yaml (human-owned values), checked against the safety layer (A1b).

Read only: nothing here writes configs/ or touches src/vaani/safety/. The model-check and the
fuzz properties are reused UNCHANGED from tests/test_model_check.py and tests/test_fuzz.py
(their property checkers are imported, not copied); only the config they run on is the live one.
Two inputs are added for the live config: state probabilities that sit exactly at and just below
action_policy.restructure_min_prob for the live restructure_states, so the CAUTION
OFFER_RESTRUCTURING branch is really exercised with the live values.
"""

from __future__ import annotations

import copy
import itertools
import math
from pathlib import Path
from typing import Any

import pytest
import yaml
from hypothesis import given, settings
from hypothesis import strategies as st

import test_fuzz as FZ
import test_model_check as MC
from vaani.demo.adapter import state_coverage
from vaani.safety.actions import (
    ACTIONS_BY_STATE,
    ESCALATION_CLASS,
    POST_LATCH_STATES,
    CautionAction,
    SafetyState,
    is_escalation,
)
from vaani.safety.fsm import FSMInput, SafetyConfig, SafetyFSM
from vaani.streaming.aggregation import SmoothingConfig

REPO = Path(__file__).resolve().parents[1]
LIVE = REPO / "configs" / "safety.yaml"


def live_dict() -> dict[str, Any]:
    return yaml.safe_load(LIVE.read_text(encoding="utf-8"))


def live_cfg() -> SafetyConfig:
    return SafetyConfig.from_yaml(LIVE)


def state_names() -> tuple[str, ...]:
    sm = yaml.safe_load((REPO / "configs" / "states_mapping.yaml").read_text(encoding="utf-8"))
    return tuple(state_coverage(sm)[0])


# ============================================================================ starts, keys, ranges
def test_fsm_starts_with_the_live_config() -> None:
    fsm = SafetyFSM(live_cfg())
    assert fsm.state is SafetyState.NORMAL


def test_fsm_required_keys_are_non_null() -> None:
    d = live_dict()
    missing = [f"{s}.{k}" for s, k in (("thresholds", "caution_enter"), ("thresholds", "distress_latch"),
                                        ("thresholds", "min_confidence"), ("handoff", "delay_s"))
               if (d.get(s) or {}).get(k) is None]
    assert not missing, missing


def test_engine_required_keys_are_non_null() -> None:
    """Every key the streaming engine refuses to start without (reason_codes, audio_quality,
    smoothing, audit_log), on top of the FSM's."""
    d = live_dict()
    need = [("reason_codes", "features"), ("reason_codes", "top_k"), ("reason_codes", "min_abs_z"),
            ("audio_quality", "clipping_ratio_max"), ("audio_quality", "dropout_max_s"),
            ("audio_quality", "min_rms"), ("smoothing", "method"), ("audit_log", "enabled")]
    method = (d.get("smoothing") or {}).get("method")
    need += [("smoothing", "ema_alpha")] if method == "ema" else [("smoothing", "window_s")] if method == "moving_average" else []
    need += [("audit_log", "dir")] if (d.get("audit_log") or {}).get("enabled") is True else []
    missing = [f"{s}.{k}" for s, k in need if (d.get(s) or {}).get(k) is None]
    assert not missing, f"null in configs/safety.yaml (the engine refuses to start): {missing}"


def test_live_values_are_in_sane_ranges() -> None:
    d, cfg = live_dict(), live_cfg()
    assert 0.0 < cfg.caution_enter <= cfg.distress_latch < 1.0
    assert 0.0 < cfg.min_confidence < 1.0  # 1.0 would put nearly every update on the safe branch
    assert math.isfinite(cfg.handoff_delay_s) and 0.0 <= cfg.handoff_delay_s <= 60.0
    target = d["operating_point"]["target_false_alarm_rate"]
    assert isinstance(target, float) and 0.0 < target <= 0.5
    assert d["threshold_provenance"]["chosen_on"] == "validation"
    if cfg.relax_enabled:
        assert cfg.relax_below_prob is not None and cfg.relax_below_prob < cfg.caution_enter
    if cfg.restructure_states:
        unknown = set(cfg.restructure_states) - set(state_names())
        assert not unknown, f"action_policy.restructure_states not in states_mapping: {unknown}"
        assert 0.0 < cfg.restructure_min_prob <= 1.0
    sm = SmoothingConfig.from_safety_yaml(d)  # validates method / alpha / window
    if sm.method == "ema":
        assert 0.0 < sm.ema_alpha <= 1.0
    rc = d.get("reason_codes") or {}
    if rc.get("top_k") is not None:
        assert isinstance(rc["top_k"], int) and not isinstance(rc["top_k"], bool) and 1 <= rc["top_k"] <= 10
    if rc.get("min_abs_z") is not None:
        assert isinstance(rc["min_abs_z"], (int, float)) and 0.0 <= rc["min_abs_z"] <= 10.0
    al = d.get("audit_log") or {}
    assert isinstance(al.get("enabled"), bool)
    if al["enabled"]:
        assert isinstance(al.get("dir"), str) and Path(al["dir"]).parts[:1] == ("logs",)


def test_post_latch_action_sets_have_no_escalation_member_under_the_live_config() -> None:
    cfg = live_cfg()
    for state in POST_LATCH_STATES:
        names = {a.value for a in cfg.allowed_actions[state]}
        assert names and not names & ESCALATION_CLASS, (state, names)
    for state in SafetyState:
        assert all(isinstance(a, ACTIONS_BY_STATE[state]) for a in cfg.allowed_actions[state])


# ============================================================================ model-check, live config
def restructure_probs(cfg: SafetyConfig) -> tuple[dict[str, float], ...]:
    """At and just below restructure_min_prob for the first live restructure state."""
    if not cfg.restructure_states:
        return ()
    name, m = cfg.restructure_states[0], float(cfg.restructure_min_prob)
    return ({name: m, "calm": 1.0 - m}, {name: math.nextafter(m, -math.inf), "calm": 0.0})


def live_inputs(cfg: SafetyConfig, last_t: float | None):
    """MC's discretised dimensions, unchanged, plus the live restructure probabilities."""
    for t, p, conf, quality, vuln, probs, (aro, val) in itertools.product(
        MC.time_values(last_t), MC.distress_levels(cfg), MC.confidence_levels(cfg), MC.AUDIO_QUALITY,
        MC.VULNERABILITY, MC.STATE_PROBS + restructure_probs(cfg), MC.AFFECT,
    ):
        yield FSMInput(t_s=t, distress_prob=p, state_probs=probs, arousal=aro, valence=val, confidence=conf,
                       audio_quality_ok=quality, vulnerability_flag=vuln)


def test_model_check_single_step_with_the_live_thresholds(capsys: pytest.CaptureFixture[str]) -> None:
    cfg = live_cfg()
    checked = post = 0
    starts: set[SafetyState] = set()
    actions: set[str] = set()
    found: list[str] = []
    for start in MC.starts_for(cfg):
        template = MC.build(cfg, start)
        starts.add(start.expected)
        for inp in live_inputs(cfg, start.last_t):
            fsm = copy.copy(template)
            problems = MC.violations_of(cfg, start.expected, inp, fsm)
            checked += 1
            post += start.expected in POST_LATCH_STATES
            if start.expected is SafetyState.CAUTION:  # which CAUTION actions the live policy produced
                d = copy.copy(template).step(inp)
                if d.state is SafetyState.CAUTION:
                    actions.add(d.action_name)
            if problems and len(found) < MC.MAX_REPORTED:
                found.append(MC._report("live", start.name, inp, problems))
    with capsys.disabled():
        print(f"\n[model-check live] single-step: {checked:,} combinations ({post:,} from DISTRESS_LATCH/HANDOFF)")
    assert starts == set(SafetyState), "every state must be a start state"
    if cfg.restructure_states:  # the live OFFER_RESTRUCTURING rule was really exercised
        assert CautionAction.OFFER_RESTRUCTURING.value in actions and CautionAction.SLOW_EMPATHISE.value in actions
    assert not found, "safety property violated with the live config:\n" + "\n".join(found)


def test_model_check_sequences_with_the_live_thresholds(capsys: pytest.CaptureFixture[str]) -> None:
    cfg = live_cfg()
    alphabet = MC.SEQ_ALPHABET + tuple(
        (f"restructure_live_{i}", {"state_probs": sp, "distress_prob": "caution"})
        for i, sp in enumerate(restructure_probs(cfg)))
    seqs = steps = 0
    reached: set[SafetyState] = set()
    found: list[str] = []

    def explore(fsm: SafetyFSM, last_t: float, depth: int, path: tuple[str, ...], latched: bool) -> None:
        nonlocal seqs, steps
        if depth == MC.SEQ_DEPTH:
            seqs += 1
            return
        for name, spec in alphabet:
            child = copy.copy(fsm)
            prev = child.state
            inp = MC.seq_input(cfg, last_t, spec)
            problems = MC.violations_of(cfg, prev, inp, child)
            steps += 1
            reached.add(child.state)
            if latched and child.state not in POST_LATCH_STATES:
                problems.append("left the latch along a sequence")
            if problems and len(found) < MC.MAX_REPORTED:
                found.append(f"[live] path {path + (name,)}: {problems}")
            explore(child, inp.t_s if inp.t_s >= last_t else last_t, depth + 1, path + (name,),
                    latched or child.state in POST_LATCH_STATES)

    explore(SafetyFSM(cfg), 0.0, 0, (), False)
    with capsys.disabled():
        print(f"\n[model-check live] sequences: {seqs:,} of length {MC.SEQ_DEPTH} ({steps:,} steps)")
    assert reached == set(SafetyState), reached  # HANDOFF (live delay) was reached too
    assert not found, "safety property violated along a sequence with the live config:\n" + "\n".join(found)


# ============================================================================ fuzz, live config
def live_property_test(fsm_cls: type[SafetyFSM], extra: dict[str, Any] | None = None):
    cfg = live_cfg()
    seq = st.one_of(st.lists(FZ.step_spec_st(cfg), min_size=1, max_size=60), FZ.flipping_st(cfg))

    @settings(FZ.PROFILE_SETTINGS, **(extra or {}))
    @given(specs=seq)
    def run(specs: list[dict[str, Any]]) -> None:
        problems = FZ.sequence_violations(fsm_cls, cfg, FZ.materialize(specs), False)
        assert not problems, "[live] safety property violated:\n" + "\n".join(problems)

    return run


def test_fuzz_with_the_live_thresholds() -> None:
    live_property_test(SafetyFSM)()


@pytest.mark.parametrize("mutant_name", sorted(FZ.MUTANTS))
def test_fuzz_with_the_live_thresholds_still_catches_each_mutant(mutant_name: str) -> None:
    run = live_property_test(FZ.MUTANTS[mutant_name], extra={"report_multiple_bugs": False})
    with pytest.raises(AssertionError) as excinfo:
        run()
    assert "(1)" in str(excinfo.value), f"mutant {mutant_name} failed for the wrong reason: {excinfo.value}"


# ============================================================================ after the latch, explicitly
def test_no_escalation_action_after_the_latch_for_any_alphabet_input_with_the_live_config() -> None:
    """Latch, then 8 steps of every alphabet symbol (incl. invalid, low confidence, time jumps)."""
    cfg = live_cfg()
    for first in ("p1", "vulnerable"):
        for name, spec in MC.SEQ_ALPHABET:
            fsm = SafetyFSM(cfg)
            fsm.step(MC.seq_input(cfg, 0.0, dict(MC.SEQ_ALPHABET)[first]))
            assert fsm.state is SafetyState.DISTRESS_LATCH
            t = 1.0
            for _ in range(8):
                inp = MC.seq_input(cfg, t, spec)
                d = fsm.step(inp)
                assert not is_escalation(d.action), (first, name, d.action_name)
                assert fsm.state in POST_LATCH_STATES, (first, name, fsm.state)
                t = max(t, inp.t_s) if math.isfinite(inp.t_s) else t
