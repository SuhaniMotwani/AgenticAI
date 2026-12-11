"""Per-call audit log of safety decisions (PROJECT_GUIDE.md Sections 2.2 and 3.2 row 9).

HUMAN-OWNED MODULE. Every line is reviewed by the safety owner.

DPDP-motivated design (no audio, no personal data):
- The API takes only a Decision (fsm.py), a confidence number and ReasonCodes. There is
  no parameter for audio, transcripts, names, phone numbers or free text, so they cannot
  be logged through this module.
- Entries have a FIXED allow-list of fields (AuditEntry). Values are only strings from
  fixed vocabularies (state/action names, safe-branch reason codes, validated reason
  labels), numbers, booleans or None.
- The session id is a random UUID generated here; callers cannot supply one, so it cannot
  be a phone number or customer id. No mapping from session id to a person is kept.
- Confidence that is not a finite number in [0, 1] (e.g. an array, bytes) is stored as
  None, never serialised as-is.
- Entries are kept in memory and, if enabled, appended as JSON Lines to
  <dir>/audit_<session_id>.jsonl (dir under logs/, git-ignored).
- A failed write never stops the call: it is counted in ``write_errors`` and logged as a
  warning; the entry stays in memory.
"""

from __future__ import annotations

import json
import logging
import math
import numbers
import uuid
from dataclasses import asdict, dataclass, fields
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from vaani.safety.fsm import Decision
from vaani.safety.reason_codes import ReasonCode

LOGGER = logging.getLogger(__name__)


class AuditLogConfigError(ValueError):
    """configs/safety.yaml `audit_log` is incomplete or invalid."""


@dataclass(frozen=True)
class AuditLogConfig:
    """Validated audit-log settings.

    Attributes:
        enabled: Whether entries are written to disk (they are always kept in memory).
        dir: Directory for JSONL files; required when enabled.
    """

    enabled: bool
    dir: Path | None = None

    def __post_init__(self) -> None:
        """Validate fields."""
        if not isinstance(self.enabled, bool):
            raise AuditLogConfigError("audit_log.enabled must be true or false")
        if self.enabled and self.dir is None:
            raise AuditLogConfigError("audit_log.dir is required when the audit log is enabled")

    @classmethod
    def from_dict(cls, cfg: Mapping[str, Any]) -> AuditLogConfig:
        """Build from the parsed configs/safety.yaml (its `audit_log` block)."""
        section = cfg.get("audit_log") or {}
        if not isinstance(section, Mapping):
            raise AuditLogConfigError("safety.yaml: 'audit_log' must be a mapping")
        enabled = section.get("enabled")
        if enabled is None:
            raise AuditLogConfigError("safety.yaml: audit_log.enabled is null. A human must set it.")
        directory = section.get("dir")
        return cls(enabled=enabled, dir=Path(directory) if directory is not None else None)


@dataclass(frozen=True)
class AuditEntry:
    """One logged decision. These fields are the complete allow-list.

    Attributes:
        session_id: Random per-call id (uuid4 hex), not linked to any person.
        seq: Entry number within the call, from 0.
        timestamp_utc: Wall-clock time of logging, ISO 8601 in UTC.
        t_s: Seconds since call start (None if the update's time was invalid).
        previous_state: State before the update.
        state: State after the update.
        action: Recommended action name.
        distress_alert: True in DISTRESS_LATCH / HANDOFF.
        safe_branch: Whether the update took the safe branch.
        safe_branch_reasons: Fixed reason codes, e.g. "low_confidence".
        confidence: Model confidence in [0, 1], or None if missing/invalid.
        reason_codes: Plain-language reasons, e.g. "pitch variance up".
    """

    session_id: str
    seq: int
    timestamp_utc: str
    t_s: float | None
    previous_state: str
    state: str
    action: str
    distress_alert: bool
    safe_branch: bool
    safe_branch_reasons: tuple[str, ...]
    confidence: float | None
    reason_codes: tuple[str, ...]

    def to_json(self) -> str:
        """One JSON line (strict JSON: no NaN/Infinity)."""
        return json.dumps(asdict(self), ensure_ascii=True, allow_nan=False, sort_keys=True)


AUDIT_FIELDS: frozenset[str] = frozenset(f.name for f in fields(AuditEntry))


def _clean_confidence(x: Any) -> float | None:
    """Finite float in [0, 1], else None (arrays, bytes, bools, NaN, out of range)."""
    if isinstance(x, bool) or not isinstance(x, numbers.Real):
        return None
    try:
        value = float(x)
    except (OverflowError, ValueError, TypeError):
        return None
    return value if math.isfinite(value) and 0.0 <= value <= 1.0 else None


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


class AuditLog:
    """Audit log for ONE call. Create a new object for each call (new random session id)."""

    def __init__(self, config: AuditLogConfig, clock: Callable[[], datetime] = _utc_now) -> None:
        """Start a call's log.

        Args:
            config: Validated audit-log settings.
            clock: Returns the current time (injectable for tests); must be timezone-aware.
        """
        if not isinstance(config, AuditLogConfig):
            raise TypeError("AuditLog needs an AuditLogConfig")
        self._config = config
        self._clock = clock
        self.session_id: str = uuid.uuid4().hex
        self.entries: list[AuditEntry] = []
        self.write_errors: int = 0

    @property
    def path(self) -> Path | None:
        """JSONL file for this call, or None when writing is disabled."""
        if not self._config.enabled or self._config.dir is None:
            return None
        return self._config.dir / f"audit_{self.session_id}.jsonl"

    def record(
        self, decision: Decision, confidence: Any, reasons: Sequence[ReasonCode]
    ) -> AuditEntry:
        """Log one decision and return the entry.

        Args:
            decision: The FSM decision for this update.
            confidence: Model confidence for this update (stored only if valid).
            reasons: Reason codes from reason_codes.top_reasons.
        """
        if not isinstance(decision, Decision):
            raise TypeError("record() needs a Decision")
        if not all(isinstance(r, ReasonCode) for r in reasons):
            raise TypeError("reasons must be ReasonCode objects (validated labels only)")
        stamp = self._clock().astimezone(timezone.utc).isoformat()
        entry = AuditEntry(
            session_id=self.session_id,
            seq=len(self.entries),
            timestamp_utc=stamp,
            t_s=decision.t_s,
            previous_state=decision.previous_state.name,
            state=decision.state.name,
            action=decision.action_name,
            distress_alert=bool(decision.distress_alert),
            safe_branch=bool(decision.safe_branch),
            safe_branch_reasons=tuple(str(r) for r in decision.safe_branch_reasons),
            confidence=_clean_confidence(confidence),
            reason_codes=tuple(r.text for r in reasons),
        )
        self.entries.append(entry)
        self._write(entry)
        return entry

    def _write(self, entry: AuditEntry) -> None:
        """Append one JSON line; on failure count it and warn, never raise."""
        path = self.path
        if path is None:
            return
        try:
            line = entry.to_json()
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
        except (OSError, ValueError) as exc:
            self.write_errors += 1
            LOGGER.warning("audit log write failed (%s); entry kept in memory", type(exc).__name__)
