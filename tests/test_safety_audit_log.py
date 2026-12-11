"""Unit tests for src/vaani/safety/audit_log.py (no audio, no personal data).

HUMAN-OWNED TEST FILE. Do not weaken. All inputs are synthetic.
"""

from __future__ import annotations

import json
import math
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from vaani.safety.actions import SafetyState
from vaani.safety.audit_log import (
    AUDIT_FIELDS,
    AuditLog,
    AuditLogConfig,
    AuditLogConfigError,
)
from vaani.safety.fsm import Decision, FSMInput, SafetyConfig, SafetyFSM
from vaani.safety.reason_codes import ReasonCode, ReasonCodeConfig, top_reasons

# Changing this set must be a reviewed decision: it is the complete audit allow-list.
EXPECTED_FIELDS: frozenset[str] = frozenset(
    {
        "session_id", "seq", "timestamp_utc", "t_s", "previous_state", "state", "action",
        "distress_alert", "safe_branch", "safe_branch_reasons", "confidence", "reason_codes",
    }
)
FIXED_TIME = datetime(2026, 12, 11, 10, 0, 0, tzinfo=timezone.utc)


def fsm_decisions() -> list[Decision]:
    """A short synthetic call: normal -> latch -> handoff (fixture thresholds)."""
    cfg = SafetyConfig(caution_enter=0.4, distress_latch=0.7, min_confidence=0.5, handoff_delay_s=0.0)
    fsm = SafetyFSM(cfg)
    base = dict(state_probs={"calm": 1.0}, arousal=0.0, valence=0.0, confidence=0.9,
                audio_quality_ok=True, vulnerability_flag=False)
    return [fsm.step(FSMInput(t_s=t, distress_prob=p, **base)) for t, p in [(0, 0.1), (1, 0.9), (2, 0.9)]]


def reasons() -> tuple[ReasonCode, ...]:
    cfg = ReasonCodeConfig(features={"f0_std": "pitch variance", "rate": "speech rate"}, top_k=3, min_abs_z=1.0)
    return top_reasons({"f0_std": 2.0, "rate": -1.5}, cfg)


def clock() -> datetime:
    return FIXED_TIME


def test_entry_fields_are_exactly_the_allow_list() -> None:
    assert AUDIT_FIELDS == EXPECTED_FIELDS
    entry = AuditLog(AuditLogConfig(enabled=False), clock).record(fsm_decisions()[0], 0.9, reasons())
    assert set(json.loads(entry.to_json())) == EXPECTED_FIELDS


def test_entry_contents() -> None:
    d = fsm_decisions()
    log = AuditLog(AuditLogConfig(enabled=False), clock)
    e0 = log.record(d[0], 0.9, ())
    e1 = log.record(d[1], 0.9, reasons())
    assert (e0.seq, e1.seq) == (0, 1)
    assert e1.previous_state == "NORMAL" and e1.state == "DISTRESS_LATCH"
    assert e1.action == "SLOW_EMPATHISE" and e1.distress_alert is True
    assert e1.reason_codes == ("pitch variance up", "speech rate down")
    assert e1.confidence == 0.9
    assert e1.timestamp_utc == "2026-12-11T10:00:00+00:00"
    assert e0.reason_codes == ()


def test_timestamp_is_converted_to_utc() -> None:
    ist = timezone(timedelta(hours=5, minutes=30))
    log = AuditLog(AuditLogConfig(enabled=False), lambda: datetime(2026, 12, 11, 15, 30, tzinfo=ist))
    assert log.record(fsm_decisions()[0], 0.9, ()).timestamp_utc == "2026-12-11T10:00:00+00:00"


def test_writes_one_json_line_per_entry(tmp_path: Path) -> None:
    log = AuditLog(AuditLogConfig(enabled=True, dir=tmp_path / "logs"), clock)
    entries = [log.record(d, 0.9, reasons()) for d in fsm_decisions()]
    assert log.path is not None and log.path.parent == tmp_path / "logs"
    lines = log.path.read_text(encoding="utf-8").splitlines()
    assert [json.loads(line) for line in lines] == [json.loads(e.to_json()) for e in entries]
    assert log.write_errors == 0


def test_disabled_writes_nothing(tmp_path: Path) -> None:
    log = AuditLog(AuditLogConfig(enabled=False, dir=tmp_path), clock)
    log.record(fsm_decisions()[0], 0.9, ())
    assert log.path is None and list(tmp_path.iterdir()) == []
    assert len(log.entries) == 1


@pytest.mark.parametrize(
    "confidence",
    [b"\x00\x01audio", [0.1, 0.2, 0.3], (0.5,), "0.9", math.nan, math.inf, -0.1, 1.5, True, None, 10**400],
)
def test_invalid_or_array_like_confidence_is_never_stored(confidence: Any) -> None:
    entry = AuditLog(AuditLogConfig(enabled=False), clock).record(fsm_decisions()[0], confidence, ())
    assert entry.confidence is None
    json.loads(entry.to_json())  # still strict, serialisable JSON


def test_values_are_only_plain_scalars_or_string_lists() -> None:
    entry = AuditLog(AuditLogConfig(enabled=False), clock).record(fsm_decisions()[1], 0.9, reasons())
    for key, value in json.loads(entry.to_json()).items():
        if isinstance(value, list):
            assert all(isinstance(v, str) for v in value), key
        else:
            assert value is None or isinstance(value, (str, int, float, bool)), key


def test_session_id_is_random_and_not_caller_supplied() -> None:
    a = AuditLog(AuditLogConfig(enabled=False))
    b = AuditLog(AuditLogConfig(enabled=False))
    assert a.session_id != b.session_id
    assert re.fullmatch(r"[0-9a-f]{32}", a.session_id)
    with pytest.raises(TypeError):
        AuditLog(AuditLogConfig(enabled=False), clock, "9876543210")  # type: ignore[call-arg]


def test_record_rejects_non_decisions_and_raw_reason_text() -> None:
    log = AuditLog(AuditLogConfig(enabled=False), clock)
    with pytest.raises(TypeError):
        log.record({"state": "NORMAL"}, 0.9, ())  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        log.record(fsm_decisions()[0], 0.9, ["caller said their name"])  # type: ignore[list-item]


def test_write_failure_does_not_raise(tmp_path: Path) -> None:
    blocker = tmp_path / "not_a_dir"
    blocker.write_text("x", encoding="utf-8")  # a FILE where the log directory should be
    log = AuditLog(AuditLogConfig(enabled=True, dir=blocker), clock)
    entry = log.record(fsm_decisions()[0], 0.9, ())
    assert log.write_errors == 1 and log.entries == [entry]


def test_config_validation() -> None:
    with pytest.raises(AuditLogConfigError):
        AuditLogConfig(enabled=True, dir=None)
    with pytest.raises(AuditLogConfigError):
        AuditLogConfig(enabled="yes")  # type: ignore[arg-type]
    with pytest.raises(AuditLogConfigError, match="null"):
        AuditLogConfig.from_dict({"audit_log": {"enabled": None, "dir": None}})
    cfg = AuditLogConfig.from_dict({"audit_log": {"enabled": True, "dir": "logs/audit"}})
    assert cfg.dir == Path("logs/audit")


def test_handoff_state_logged_by_name() -> None:
    entry = AuditLog(AuditLogConfig(enabled=False), clock).record(fsm_decisions()[2], 0.9, ())
    assert entry.state == SafetyState.HANDOFF.name and entry.action == "HAND_OFF"
