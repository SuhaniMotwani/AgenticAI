"""Demo adapter: streaming-engine updates -> one JSON-safe dict per update (docs/DEMO.md).

Inference side only. Uses the PUBLIC API of the streaming engine (``engine_from_configs``,
``StreamingEngine.push`` through ``sources.run_source``, ``EngineUpdate``,
``StreamingEngine.audit_entries``) and of the safety layer. It imports nothing training-only,
no ASR and no transcript code, and it never computes a safety state, action or reason code:
``fsm_state``, ``action``, ``safe_branch*``, ``fsm_reason_codes`` and ``audit_entries`` are
copied from the safety layer's own outputs (``Decision``, ``ReasonCode``, ``AuditEntry``).

Three producers feed the server (each calls ``emit(update_dict)`` once per update):
- :func:`run_engine_clip`: the REAL engine on a borrower audio file or the microphone, with a
  trained checkpoint (:func:`load_checkpoint_model`, which uses the shared inference loader
  ``vaani.streaming.checkpoint``). ``source="engine"``. It always uses configs/safety.yaml;
  :func:`new_engine` refuses the fixture's SAMPLE config.
- :func:`replay_session`: a session file written by :class:`SessionRecorder`; no model loaded.
- :func:`fixture_updates`: deterministic SYNTHETIC updates for building the UI. Every update
  has ``source="sample"`` and the server shows "SAMPLE DATA". Its FSM states, actions, reason
  codes and audit entries still come from the REAL safety-layer code (SafetyFSM, top_reasons,
  AuditLog), run on synthetic scores with :data:`SAMPLE_SAFETY_CONFIG`, a SAMPLE-ONLY config
  that is NOT the safety owner's configs/safety.yaml.

``stage_timings_ms``, ``baseline_warmup_done`` and ``top_deviations`` come from the engine's
optional diagnostics (``EngineUpdate.diagnostics``, engine built with ``diagnostics=True``).
Without diagnostics they are ``None`` (shown as n/a). They are measurement / display only and
never reach the safety layer.
"""

from __future__ import annotations

import csv
import json
import math
import re
import threading
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Mapping, Sequence

import numpy as np
import yaml

from vaani.safety.actions import ACTIONS_BY_STATE, SafetyState
from vaani.safety.audit_log import AuditEntry, AuditLog, AuditLogConfig
from vaani.safety.fsm import FSMInput, SafetyConfig, SafetyFSM
from vaani.safety.reason_codes import ReasonCodeConfig, format_reasons, top_reasons
from vaani.streaming.aggregation import (
    SmoothingConfig,
    SmoothingState,
    TurnConfig,
    TurnPoint,
    TurnState,
    TurnSummary,
    smooth_step,
    summarise,
    turn_step,
)
from vaani.streaming.checkpoint import CHECKPOINT_FORMAT, CheckpointError, LoadedCheckpoint, load_checkpoint
from vaani.streaming.engine import (
    KIND_WINDOW,
    MODEL_INPUT_CALL,
    MODEL_INPUT_POPULATION,
    MODEL_INPUTS,
    EngineUpdate,
    StreamingEngine,
    engine_from_configs,
)
from vaani.streaming.scoring import Scores
from vaani.streaming.sources import ArraySource, AudioSource, Chunk, run_source, split_channels
from vaani.streaming.windows import final_partial_window

SCHEMA = "vaani-demo-update-v1"
SESSION_FORMAT = "vaani-demo-session-v1"
SOURCE_ENGINE = "engine"
SOURCE_SAMPLE = "sample"
SAMPLE_BANNER = "SAMPLE DATA"
ENVELOPE_POINTS = 20
TOP_DEVIATIONS = 5
CONFIG_FILES = ("model", "data", "safety", "streaming", "states_mapping")
CKPT_FORMAT = CHECKPOINT_FORMAT  # the shared inference loader's copy (vaani.streaming.checkpoint)
CHUNK_S = 0.1  # audio pushed to the engine per read (outputs do not depend on it)
SESSIONS_DIR = Path("logs") / "demo_sessions"  # git-ignored (logs/**, *.jsonl)
_SENTENCE_ID = re.compile(r"^[A-Za-z0-9_.:-]{1,40}$")  # an id code, never words
# failure stages that happen before the VAD decision: "voiced" is unknown for them
_BEFORE_VAD = frozenset({"input_overflow", "audio_nonfinite", "vad"})

UPDATE_KEYS: tuple[str, ...] = (
    "schema", "source", "checkpoint_id", "clip", "sentence_id", "index", "kind", "t_s", "window_start_s",
    "window_end_s", "voiced", "scored", "failure", "failure_detail", "baseline_warmup_done", "baseline_frozen",
    "state_names", "state_probs", "top_state", "covered_states", "uncovered_states", "arousal", "valence",
    "distress_prob", "confidence", "smoothed", "turn", "fsm_state", "fsm_previous_state", "action",
    "distress_alert", "safe_branch", "safe_branch_reasons", "fsm_reason_codes", "reason_text", "audit_entries",
    "stage_timings_ms", "latency_ms", "envelope_peaks", "top_deviations", "final_partial_window",
)
# Session files written before ``final_partial_window`` existed: read with that key set to None
# (unknown), never to a guessed True / False.
_OLD_UPDATE_KEYS = UPDATE_KEYS[:-1]
FINAL_PARTIAL_TEXT = "final partial window (padded to 3 s)"

LIMITS: tuple[str, ...] = (
    "Voice only: no ASR, no transcript, no words are used or shown.",
    "Only the states with training data are covered; the uncovered states are flagged on screen.",
    "Only the borrower channel is analysed; the agent channel is used for turn boundaries only.",
    "The distress probability is uncalibrated until the validation calibration (P4.8) is applied.",
    "The safety state and action come only from the safety layer; the page never recomputes them.",
)


class DemoError(Exception):
    """A demo input or setting is missing or invalid (the run script exits with code 2)."""


# ============================================================================ configs
def read_configs(configs_dir: Path) -> dict[str, dict[str, Any]]:
    """Parse the yaml files the demo reads (never writes)."""
    out: dict[str, dict[str, Any]] = {}
    for name in CONFIG_FILES:
        path = Path(configs_dir) / f"{name}.yaml"
        if not path.is_file():
            raise DemoError(f"configs/{name}.yaml not found")
        out[name] = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return out


def state_coverage(states_mapping: Mapping[str, Any]) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    """(state names in model order, covered, uncovered) from states_mapping.yaml.

    Uncovered = the file's ``uncovered_states`` (target states with no source label mapped to
    them, i.e. no training data); covered = the other target states.
    """
    names = states_mapping.get("target_states")
    if not isinstance(names, list) or not names:
        raise DemoError("states_mapping.yaml target_states must be set (currently null)")
    unc = states_mapping.get("uncovered_states") or {}
    uncovered = tuple(n for n in names if n in unc)
    return tuple(names), tuple(n for n in names if n not in unc), uncovered


# ============================================================================ one update -> dict
@dataclass(frozen=True)
class ClipContext:
    """What every update of one clip carries besides the engine output."""

    clip: str  # "a", or "b" for the second clip of a matched-text pair
    source: str  # SOURCE_ENGINE or SOURCE_SAMPLE
    checkpoint_id: str | None
    state_names: tuple[str, ...]
    covered_states: tuple[str, ...]
    uncovered_states: tuple[str, ...]
    window_s: float
    sentence_id: str | None = None


def envelope_peaks(audio: Any, n: int = ENVELOPE_POINTS) -> list[float]:
    """Peak |x| in ``n`` equal parts of ``audio`` (for drawing only); [] when there is none."""
    if audio is None:
        return []
    x = np.abs(np.asarray(audio, dtype=np.float64).reshape(-1))
    if x.size == 0:
        return []
    x = np.where(np.isfinite(x), x, 0.0)
    parts = np.array_split(x, min(n, x.size))
    return [round(float(p.max()), 4) for p in parts]


def _num(v: Any) -> float | None:
    if v is None or isinstance(v, bool):
        return None
    f = float(v)
    return f if math.isfinite(f) else None


def _voiced(upd: EngineUpdate) -> bool | None:
    """True / False from the engine's VAD gate; None when the update stopped before it."""
    if upd.kind != KIND_WINDOW or upd.failure in _BEFORE_VAD:
        return None
    return upd.failure != "silence"


def _probs(mapping: Mapping[str, float] | None, names: Sequence[str]) -> list[float] | None:
    if mapping is None:
        return None
    return [float(mapping[n]) for n in names]


def _turn(t: TurnSummary | None, names: Sequence[str]) -> dict[str, Any] | None:
    if t is None:
        return None
    return {"index": t.index, "start_s": t.start_s, "end_s": t.end_s, "n_speech_points": t.n_speech_points,
            "n_scored": t.n_scored, "distress_prob": _num(t.distress_prob),
            "state_probs": None if t.state_probs is None else [_num(t.state_probs.get(n, 0.0)) for n in names]}


def _audit(e: AuditEntry) -> dict[str, Any]:
    d = asdict(e)
    return {k: list(v) if isinstance(v, tuple) else v for k, v in d.items()}


POPULATION_NO_CHANGE = "no notable change compared with a typical speaker"
POPULATION_REASON_LABEL = "compared with typical speakers"


def reason_text_for(upd: EngineUpdate, model_input: str = MODEL_INPUT_CALL) -> str:
    """The update's reason line. Default (caller baseline): the safety layer's own text, unchanged.
    With the engine's ``model_input="population"`` the reason codes are deviations from TRAIN
    population statistics, not from this caller, so the line says so: the same reason codes
    (copied, never recomputed) labelled "compared with typical speakers", or
    "no notable change compared with a typical speaker" when there is none."""
    if model_input != MODEL_INPUT_POPULATION:
        return upd.reason_text
    if not upd.reasons:
        return POPULATION_NO_CHANGE
    return f"{', '.join(r.text for r in upd.reasons)} ({POPULATION_REASON_LABEL})"


def update_to_dict(upd: EngineUpdate, ctx: ClipContext, *, new_audit: Sequence[AuditEntry],
                   window_audio: Any = None, deviations: Sequence[tuple[str, float]] | None = None,
                   warmup_done: bool | None = None, window_start_s: float | None = None,
                   model_input: str = MODEL_INPUT_CALL) -> dict[str, Any]:
    """One engine update -> one JSON-safe dict with exactly :data:`UPDATE_KEYS`.

    The safety fields are copied from ``upd.decision`` / ``upd.reasons`` / the audit entries.
    ``stage_timings_ms``, ``baseline_warmup_done`` and ``top_deviations`` come from the engine's
    diagnostics when the engine was built with them (``upd.diagnostics``); otherwise from
    ``deviations`` / ``warmup_done`` (given only by the fixture, SAMPLE values); otherwise None.
    ``final_partial_window`` is copied from the engine update (the end-of-stream window, scored
    padded to 3 s). ``window_start_s`` (given by :func:`run_engine_clip` for that window) is where
    its REAL samples start; otherwise the window start is ``t_s`` minus the window length.
    ``model_input`` is the engine's setting (:func:`reason_text_for`); it changes ``reason_text``
    only, and only for ``"population"``.
    """
    diag = getattr(upd, "diagnostics", None)
    timings = None
    if diag is not None:
        timings = {k: round(float(v), 3) for k, v in diag.stage_timings_ms.items()}
        warmup_done = bool(diag.baseline_warmup_done)
        deviations = None if diag.top_deviations is None else list(diag.top_deviations)
    s = upd.scores
    names = ctx.state_names
    probs = _probs(s.state_probs, names) if s is not None else None
    d = upd.decision
    window = upd.kind == KIND_WINDOW
    out = {
        "schema": SCHEMA,
        "source": ctx.source,
        "checkpoint_id": ctx.checkpoint_id,
        "clip": ctx.clip,
        "sentence_id": ctx.sentence_id,
        "index": upd.index,
        "kind": upd.kind,
        "t_s": float(upd.t_s),
        "window_start_s": (float(window_start_s) if window_start_s is not None
                           else max(0.0, float(upd.t_s) - ctx.window_s)) if window else None,
        "window_end_s": float(upd.t_s) if window else None,
        "voiced": _voiced(upd),
        "scored": bool(upd.scored),
        "failure": upd.failure,
        "failure_detail": upd.failure_detail,
        "baseline_warmup_done": warmup_done,
        "baseline_frozen": bool(upd.baseline_frozen),
        "state_names": list(names),
        "state_probs": probs,
        "top_state": names[int(np.argmax(probs))] if probs else None,
        "covered_states": list(ctx.covered_states),
        "uncovered_states": list(ctx.uncovered_states),
        "arousal": _num(s.arousal) if s is not None else None,
        "valence": _num(s.valence) if s is not None else None,
        "distress_prob": _num(s.distress_prob) if s is not None else None,
        "confidence": _num(upd.confidence),
        "smoothed": {"distress_prob": _num(upd.smoothed_distress)},
        "turn": {"current": _turn(upd.current_turn, names), "closed": _turn(upd.closed_turn, names)},
        # ---- safety layer output, copied as is
        "fsm_state": d.state.name,
        "fsm_previous_state": d.previous_state.name,
        "action": d.action_name,
        "distress_alert": bool(d.distress_alert),
        "safe_branch": bool(d.safe_branch),
        "safe_branch_reasons": list(d.safe_branch_reasons),
        "fsm_reason_codes": [r.text for r in upd.reasons],
        "reason_text": reason_text_for(upd, model_input),
        "audit_entries": [_audit(e) for e in new_audit],
        # ---- measurement / drawing
        "stage_timings_ms": timings,  # engine diagnostics only (measured stages only); else None
        "latency_ms": round(upd.latency_s * 1000.0, 3) if ctx.source == SOURCE_ENGINE else None,
        "envelope_peaks": envelope_peaks(window_audio) if window else [],
        "top_deviations": None if deviations is None else [
            {"feature": f, "z": round(float(z), 4)} for f, z in deviations[:TOP_DEVIATIONS]],
        "final_partial_window": getattr(upd, "final_partial_window", False) is True,
    }
    assert tuple(out) == UPDATE_KEYS
    return out


def dumps(update: Mapping[str, Any]) -> str:
    """Strict one-line JSON (no NaN / Infinity)."""
    return json.dumps(update, ensure_ascii=True, allow_nan=False, separators=(",", ":"))


def banner_for(updates: Iterable[Mapping[str, Any]], mode: str) -> str | None:
    """"SAMPLE DATA" for the fixture and for any session holding a sample update."""
    if mode == "fixture" or any(u.get("source") != SOURCE_ENGINE for u in updates):
        return SAMPLE_BANNER
    return None


# ============================================================================ session files
def session_path(value: str | None, root: Path) -> Path:
    """``--record`` value -> file. A bare name (or nothing) goes under logs/demo_sessions/."""
    if not value:
        value = "session_" + datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S") + ".jsonl"
    p = Path(value)
    if p.suffix != ".jsonl":
        raise DemoError("--record needs a .jsonl file name")
    if len(p.parts) == 1:
        p = root / SESSIONS_DIR / p
    if p.exists():
        raise DemoError(f"refusing to overwrite an existing session file: {p.name}")
    return p


class SessionRecorder:
    """Writes a session (.jsonl): one header line, then one line per update. Thread-safe."""

    def __init__(self, path: Path, header: Mapping[str, Any]) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._fh = self.path.open("x", encoding="utf-8", newline="\n")
        self._fh.write(dumps({"format": SESSION_FORMAT, "schema": SCHEMA, **header}) + "\n")
        self._fh.flush()
        self.count = 0

    def write(self, update: Mapping[str, Any]) -> None:
        line = dumps(update)
        with self._lock:
            self._fh.write(line + "\n")
            self._fh.flush()
            self.count += 1

    def close(self) -> None:
        with self._lock:
            if not self._fh.closed:
                self._fh.close()


REPLAY_ACTION_REFUSED = ("the recorded action is not one that its recorded safety state allows; the session file "
                         "was changed or is damaged, so it is not replayed")


def action_allowed_in_state(state: Any, action: Any) -> bool:
    """D6: True only if ``state`` names a SafetyState and ``action`` names a member of THAT state's typed
    action enum (safety/actions.py ``ACTIONS_BY_STATE``, read only). Anything else is False."""
    if not isinstance(state, str) or not isinstance(action, str) or state not in SafetyState.__members__:
        return False
    return action in ACTIONS_BY_STATE[SafetyState[state]].__members__


def read_session(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """(header, updates) of a session file; refuses anything that is not one."""
    p = Path(path)
    if not p.is_file():
        raise DemoError(f"session file not found: {p.name}")
    lines = [ln for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not lines:
        raise DemoError("the session file is empty")
    try:
        header = json.loads(lines[0])
        updates = [json.loads(ln) for ln in lines[1:]]
    except json.JSONDecodeError as exc:
        raise DemoError(f"the session file is not valid JSON lines (line {exc.lineno})") from exc
    if not isinstance(header, dict) or header.get("format") != SESSION_FORMAT:
        raise DemoError(f"not a {SESSION_FORMAT} file")
    for i, u in enumerate(updates, start=2):
        if not isinstance(u, dict) or tuple(u) not in (UPDATE_KEYS, _OLD_UPDATE_KEYS) or u.get("schema") != SCHEMA:
            raise DemoError(f"line {i} is not a {SCHEMA} update")
        if tuple(u) == _OLD_UPDATE_KEYS:
            u["final_partial_window"] = None  # recorded before the key existed: unknown, not False
        elif u["final_partial_window"] not in (True, False):
            raise DemoError(f"line {i}: final_partial_window must be true or false")
        if not action_allowed_in_state(u.get("fsm_state"), u.get("action")):  # D6: never replay a forbidden action
            raise DemoError(f"line {i}: {REPLAY_ACTION_REFUSED}")
    return header, updates


def _pace(t0: float, t_s: float, should_stop: Callable[[], bool]) -> None:
    """Sleep until ``t0 + t_s`` on the wall clock, waking up early when asked to stop."""
    while not should_stop():
        left = t0 + t_s - time.monotonic()
        if left <= 0:
            return
        time.sleep(min(left, 0.05))


def replay_updates(updates: Sequence[Mapping[str, Any]], emit: Callable[[dict[str, Any]], None], *,
                   realtime: bool, should_stop: Callable[[], bool] = lambda: False) -> None:
    """Emit recorded updates unchanged, in recorded order (paced by ``t_s`` when realtime)."""
    t0 = time.monotonic()
    first = min((u["t_s"] for u in updates), default=0.0)
    for u in updates:
        if should_stop():
            return
        if realtime:
            _pace(t0, float(u["t_s"]) - first, should_stop)
        emit(dict(u))


def replay_session(path: Path, emit: Callable[[dict[str, Any]], None], *, realtime: bool,
                   should_stop: Callable[[], bool] = lambda: False) -> None:
    replay_updates(read_session(path)[1], emit, realtime=realtime, should_stop=should_stop)


# ============================================================================ matched-text pair ids
def lookup_sentence_id(metadata: Path, audio: Path) -> str | None:
    """Sentence id CODE of ``audio`` from the metadata table (matched by file name), or None.

    Reads only the ``path`` and ``sentence_id`` columns with the csv module. A value that does
    not look like an id code (letters, digits, ``_ . : -``; at most 40 characters, no spaces)
    is never returned, so no sentence text can reach the page.
    """
    meta = Path(metadata)
    if not meta.is_file():
        return None
    name = Path(audio).name
    found: set[str] = set()
    with meta.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames or "path" not in reader.fieldnames or "sentence_id" not in reader.fieldnames:
            raise DemoError("the metadata table needs 'path' and 'sentence_id' columns")
        for row in reader:
            if Path((row.get("path") or "").replace("\\", "/")).name == name:
                found.add((row.get("sentence_id") or "").strip())
    if len(found) != 1:
        return None
    sid = found.pop()
    return sid if _SENTENCE_ID.match(sid) else None


# ============================================================================ the real engine
def resolve_population_path(model_cfg: Mapping[str, Any], root: Path) -> dict[str, Any]:
    """A COPY of model.yaml with a relative baselining.population_stats_path made absolute (root)."""
    cfg = json.loads(json.dumps(model_cfg))
    base = cfg.get("baselining") or {}
    p = base.get("population_stats_path")
    if isinstance(p, str) and not Path(p).is_absolute():
        base["population_stats_path"] = str(Path(root) / p)
    return cfg


def load_checkpoint_model(checkpoint_dir: Path, cfgs: Mapping[str, Mapping[str, Any]]) -> LoadedCheckpoint:
    """The shared inference loader (:func:`vaani.streaming.checkpoint.load_checkpoint`); a refusal
    becomes a :class:`DemoError` (one line, exit code 2)."""
    names, _, _ = state_coverage(cfgs["states_mapping"])
    try:
        return load_checkpoint(checkpoint_dir, cfgs["model"], names)
    except CheckpointError as exc:
        raise DemoError(str(exc)) from exc


class _PreflightModel:
    """Stands in for the model while checking that the engine would start (never scores)."""

    def __init__(self, names: Sequence[str]) -> None:
        self.state_names = tuple(names)

    def score(self, *args: Any) -> Scores:  # pragma: no cover - never called
        raise RuntimeError("preflight model")


def is_sample_safety_config(safety_cfg: Any) -> bool:
    """True if ``safety_cfg`` is (or equals) the fixture's SAMPLE-ONLY config."""
    return safety_cfg is SAMPLE_SAFETY_CONFIG or safety_cfg == SAMPLE_SAFETY_CONFIG


def new_engine(cfgs: Mapping[str, Mapping[str, Any]], model: Any, root: Path, *,
               features: Any = None, vad: Any = None, diagnostics: bool = False,
               model_input: str = MODEL_INPUT_CALL) -> StreamingEngine:
    """A NEW per-call engine (``engine_from_configs``) with configs/safety.yaml (``cfgs["safety"]``);
    a refusal becomes a :class:`DemoError`. The fixture's SAMPLE config is refused here, so the
    engine source can never run on it. ``diagnostics`` turns on the engine's measurement-only
    extras (stage timings, warm-up, top deviations); they never reach the safety layer.
    ``model_input`` (default ``"call_baseline"``): the engine's diagnostic setting that holds the
    model input on TRAIN population statistics (``"population"``; streaming/engine.py)."""
    if is_sample_safety_config(cfgs["safety"]):
        raise DemoError("the engine source must use configs/safety.yaml, never the fixture's SAMPLE safety config")
    try:
        return engine_from_configs(resolve_population_path(cfgs["model"], root), cfgs["data"], cfgs["safety"],
                                   cfgs["streaming"], model, features=features, vad=vad, diagnostics=diagnostics,
                                   model_input=model_input)
    except (ValueError, TypeError, OSError) as exc:
        raise DemoError(f"the streaming engine refused to start: {exc}") from exc


def preflight_engine(cfgs: Mapping[str, Mapping[str, Any]], root: Path) -> StreamingEngine:
    """Build (and drop) an engine with a stand-in model, so a null config stops the demo BEFORE
    any model is loaded. Features are never computed by it."""
    names, _, _ = state_coverage(cfgs["states_mapping"])
    return new_engine(cfgs, _PreflightModel(names), root, features=lambda x, sr: {})


def read_borrower_audio(path: Path, sample_rate: int, borrower_channel: Any) -> tuple[np.ndarray, np.ndarray | None]:
    """Decode a call file in memory -> (borrower, agent or None). No resampling (as file_runner)."""
    import soundfile

    p = Path(path)
    if not p.is_file():
        raise DemoError(f"audio file not found: {p}")
    try:
        data, sr = soundfile.read(str(p), dtype="float32", always_2d=True)
    except Exception as exc:  # noqa: BLE001
        raise DemoError(f"cannot decode {p.name}: {type(exc).__name__}") from exc
    if sr != sample_rate:
        raise DemoError(f"{p.name} is {sr} Hz; the engine needs {sample_rate} Hz (no resampling here)")
    try:
        return split_channels(data, borrower_channel)
    except ValueError as exc:
        raise DemoError(f"{p.name}: {exc}") from exc


class TappedSource:
    """Wraps an AudioSource: optional real-time pacing, and keeps the recent borrower samples
    so each update's window can be drawn (envelope only; the engine gets the chunks unchanged)."""

    def __init__(self, inner: AudioSource, window_samples: int, sample_rate: int, *, realtime: bool,
                 should_stop: Callable[[], bool] = lambda: False) -> None:
        self._inner, self._w, self._sr = inner, window_samples, sample_rate
        self._realtime, self._stop = realtime, should_stop
        self._buf = np.zeros(0, dtype=np.float32)
        self._start = 0  # absolute sample index of _buf[0]
        self.total = 0
        self._t0: float | None = None

    def read(self) -> Chunk | None:
        chunk = self._inner.read()
        if chunk is None:
            return None
        n = int(np.asarray(chunk.borrower).size)
        if self._realtime:  # the chunk has "arrived" once its last sample's time has passed
            if self._t0 is None:
                self._t0 = time.monotonic()
            _pace(self._t0, (self.total + n) / self._sr, self._stop)
        keep = self._w + n
        buf = np.concatenate([self._buf, np.asarray(chunk.borrower, dtype=np.float32)])
        drop = max(0, buf.size - keep)
        self._buf, self._start = buf[drop:], self._start + drop
        self.total += n
        return chunk

    def window(self, end_sample: int, n: int | None = None) -> np.ndarray | None:
        """The ``n`` samples (default: one window) ending at ``end_sample``, or None if not kept."""
        n = self._w if n is None else int(n)
        if not 0 < n <= self._w:
            return None
        a, b = end_sample - n - self._start, end_sample - self._start
        if a < 0 or b > self._buf.size:
            return None
        return self._buf[a:b].copy()


def run_engine_clip(engine: StreamingEngine, source: AudioSource, ctx: ClipContext,
                    emit: Callable[[dict[str, Any]], None], *, realtime: bool,
                    should_stop: Callable[[], bool] = lambda: False) -> int:
    """Feed one clip through the REAL engine (``sources.run_source``); emit every update. Returns
    the number of updates."""
    sr = engine.config.sample_rate_hz
    tap = TappedSource(source, engine.config.window_samples, sr, realtime=realtime, should_stop=should_stop)
    seen = len(engine.audit_entries)
    count = 0

    def on_update(upd: EngineUpdate) -> None:
        nonlocal seen, count
        entries = engine.audit_entries
        new, seen = entries[seen:], len(entries)
        end = int(round(upd.t_s * sr))
        start_s = None
        win = None
        if upd.kind == KIND_WINDOW and upd.final_partial_window:
            # the end-of-stream window: draw (and time-stamp) its REAL samples, not the padding
            span = final_partial_window(end, engine.config.window_samples, engine.config.hop_samples)
            if span is not None:
                start_s = span[0] / sr
                win = tap.window(end, span[1] - span[0])
        elif upd.kind == KIND_WINDOW:
            win = tap.window(end)
        emit(update_to_dict(upd, ctx, new_audit=new, window_audio=win, window_start_s=start_s,
                            model_input=getattr(engine, "model_input", MODEL_INPUT_CALL)))
        count += 1

    run_source(engine, tap, on_update, should_stop=should_stop)
    return count


def file_source(borrower: np.ndarray, agent: np.ndarray | None, sample_rate: int) -> ArraySource:
    return ArraySource(borrower, agent, max(1, int(round(CHUNK_S * sample_rate))))


# ============================================================================ fixture (SAMPLE DATA)
# SAMPLE ONLY. These are NOT the safety owner's values (configs/safety.yaml is human-owned and
# still null); they exist only so the fixture's states, actions, reason codes and audit entries
# are produced by the real safety-layer code. Every update made with them is source "sample".
SAMPLE_SAFETY_CONFIG: dict[str, Any] = {
    "allowed_actions": {"NORMAL": None, "CAUTION": None, "DISTRESS_LATCH": None, "HANDOFF": None},
    "thresholds": {"caution_enter": 0.45, "distress_latch": 0.7, "min_confidence": 0.2},
    "handoff": {"delay_s": 8},  # SAMPLE: long enough to point at DISTRESS_LATCH before HANDOFF
    "caution_relax": {"enabled": False},
    "action_policy": {"restructure_states": None, "restructure_min_prob": None},
    "smoothing": {"method": "ema", "ema_alpha": 0.4},
    "reason_codes": {"top_k": 3, "min_abs_z": 1.0, "features": {
        "sample_pitch_variability": "pitch variance", "sample_loudness": "loudness",
        "sample_speech_rate": "speech rate", "sample_pause_ratio": "pauses", "sample_jitter": "jitter"}},
    "audit_log": {"enabled": False},
}
SAMPLE_WARMUP_VOICED_S = 10.0  # SAMPLE: "baseline warm-up done" after this much voiced sample speech
_SAMPLE_EPOCH = datetime(2026, 1, 1, tzinfo=timezone.utc)  # fixed audit clock (no wall clock in samples)
_SAMPLE_FEATURES = tuple(SAMPLE_SAFETY_CONFIG["reason_codes"]["features"])


# SAMPLE scenario for clip "a": plateaus of the ramp value r, so the real FSM (on the sample
# config) holds each station for several seconds and a presenter can point at each one:
# NORMAL until 25 % of the call, then a level that sits between caution_enter and
# distress_latch (CAUTION), then a high level from 50 % (DISTRESS_LATCH, then HANDOFF after the
# sample handoff delay). Fractions of the call, so a longer --fixture-seconds keeps the shape.
SAMPLE_PLATEAUS: tuple[tuple[float, float], ...] = ((0.0, 0.1), (0.25, 0.55), (0.5, 0.9))  # (from fraction, r)


def _sample_scenario(clip: str, t: float, duration_s: float) -> float:
    """SAMPLE ramp value in [0, 1]: clip "a" steps up through :data:`SAMPLE_PLATEAUS`; clip "b"
    stays low."""
    if clip != "a":
        return 0.1
    r = SAMPLE_PLATEAUS[0][1]
    for start, level in SAMPLE_PLATEAUS:
        if t >= start * duration_s:
            r = level
    return float(r)


def _sample_scores(names: Sequence[str], covered: Sequence[str], r: float, rng: np.random.Generator) -> Scores:
    """SAMPLE scores for ramp ``r``: probability moves from calm to stressed / distressed."""
    base = {"calm": 2.5 - 3.0 * r, "stressed": 0.5 + 2.0 * r, "distressed": -1.0 + 4.0 * r, "angry": 0.2 + 0.5 * r}
    logits = np.array([base.get(n, 0.0 if n in covered else -2.5) for n in names]) + rng.normal(0, 0.15, len(names))
    p = np.exp(logits - logits.max())
    p /= p.sum()
    return Scores(arousal=float(np.clip(-0.1 + 0.8 * r + rng.normal(0, 0.03), -1, 1)),
                  valence=float(np.clip(0.2 - 0.9 * r + rng.normal(0, 0.03), -1, 1)),
                  state_probs={n: float(v) for n, v in zip(names, p)},
                  distress_prob=float(np.clip(0.08 + 0.85 * r + rng.normal(0, 0.03), 0, 1)))


def _sample_audio(r: float, voiced: bool, n: int, rng: np.random.Generator) -> np.ndarray:
    if not voiced:
        return rng.normal(0, 0.002, n)
    env = (0.15 + 0.5 * r) * (0.6 + 0.4 * np.abs(np.sin(np.linspace(0, 9, n))))
    return env * rng.uniform(-1, 1, n)


def fixture_updates(states_mapping: Mapping[str, Any], *, seed: int = 0, duration_s: float = 45.0,
                    clips: Sequence[str] = ("a",), sentence_id: str | None = None,
                    window_s: float = 3.0, hop_s: float = 1.0) -> Iterator[dict[str, Any]]:
    """Deterministic SYNTHETIC updates (source "sample"), one per hop per clip, in time order.

    Scores, audio envelopes, deviations and warm-up are synthetic; smoothing, turns, FSM
    decisions, reason codes and audit entries are computed by the real streaming/safety code
    on them (with :data:`SAMPLE_SAFETY_CONFIG`). Same arguments -> identical updates.
    """
    names, covered, uncovered = state_coverage(states_mapping)
    smooth_cfg = SmoothingConfig.from_safety_yaml(SAMPLE_SAFETY_CONFIG)
    reason_cfg = ReasonCodeConfig.from_dict(SAMPLE_SAFETY_CONFIG)
    turn_cfg = TurnConfig(gap_s=1.5, aggregation="mean")
    silent = {round(duration_s * f) for f in (0.22, 0.24, 0.55)}  # SAMPLE pauses (unvoiced windows)
    state: dict[str, dict[str, Any]] = {}
    for k, clip in enumerate(clips):
        now = {"t": 0.0}
        state[clip] = {
            "fsm": SafetyFSM(SafetyConfig.from_dict(SAMPLE_SAFETY_CONFIG)),
            "audit": AuditLog(AuditLogConfig.from_dict(SAMPLE_SAFETY_CONFIG),
                              clock=lambda now=now: _SAMPLE_EPOCH + timedelta(seconds=now["t"])),
            "now": now, "smooth": SmoothingState(), "turns": TurnState(), "voiced_s": 0.0, "index": 0,
            "rng": np.random.default_rng([seed, k]),
            "ctx": ClipContext(clip, SOURCE_SAMPLE, "SAMPLE fixture (no model)", names, covered, uncovered,
                               window_s, sentence_id),
        }
    steps = int(math.floor((duration_s - window_s) / hop_s)) + 1
    for i in range(steps):
        t = window_s + i * hop_s
        for clip in clips:
            c = state[clip]
            rng: np.random.Generator = c["rng"]
            c["now"]["t"] = t
            r = _sample_scenario(clip, t, duration_s)
            voiced = int(round(t)) not in silent
            prev = c["fsm"].state
            audio = _sample_audio(r, voiced, 300, rng)
            if voiced:
                scores = _sample_scores(names, covered, r, rng)
                c["smooth"], smoothed = smooth_step(c["smooth"], t, scores.distress_prob, smooth_cfg)
                conf = max(scores.state_probs.values())
                c["turns"], closed = turn_step(c["turns"], TurnPoint(t, True, False, scores.distress_prob,
                                                                     dict(scores.state_probs)), turn_cfg)
                dev = {f: float(z) for f, z in zip(_SAMPLE_FEATURES, rng.normal(0, 0.4, 5) + r * np.array(
                    [2.6, 1.8, -1.5, 1.2, 0.9]))}
                decision = c["fsm"].step(FSMInput(t_s=t, distress_prob=smoothed, state_probs=dict(scores.state_probs),
                                                  arousal=scores.arousal, valence=scores.valence, confidence=conf,
                                                  audio_quality_ok=True, vulnerability_flag=False))
                reasons = top_reasons(dev, reason_cfg)
                c["voiced_s"] += hop_s
                failure = None
            else:
                scores = smoothed = conf = None
                c["turns"], closed = turn_step(c["turns"], TurnPoint(t, False, False), turn_cfg)
                dev = None
                decision = c["fsm"].step(FSMInput(t_s=t, audio_quality_ok=False, vulnerability_flag=False))
                reasons = ()
                failure = "silence"
            new = (c["audit"].record(decision, conf, reasons),)
            upd = EngineUpdate(
                index=c["index"], kind=KIND_WINDOW, t_s=t, decision=decision, scored=scores is not None,
                failure=failure, failure_detail=failure, scores=scores, smoothed_distress=smoothed, confidence=conf,
                reasons=reasons, reason_text=format_reasons(reasons), borrower_speech=voiced, agent_speech=False,
                current_turn=summarise(c["turns"], turn_cfg), closed_turn=closed,
                baseline_frozen=prev >= SafetyState.CAUTION, latency_s=0.0)
            c["index"] += 1
            devs = None if dev is None else sorted(dev.items(), key=lambda kv: (-abs(kv[1]), kv[0]))
            out = update_to_dict(upd, c["ctx"], new_audit=new, window_audio=audio, deviations=devs,
                                 warmup_done=c["voiced_s"] >= SAMPLE_WARMUP_VOICED_S)
            for e in out["audit_entries"]:
                e["session_id"] = f"sample-{clip}"  # the AuditLog's random id is replaced in SAMPLE output only
            yield out


def emit_fixture(states_mapping: Mapping[str, Any], emit: Callable[[dict[str, Any]], None], *, realtime: bool,
                 should_stop: Callable[[], bool] = lambda: False, **kw: Any) -> None:
    updates = list(fixture_updates(states_mapping, **kw))
    replay_updates(updates, emit, realtime=realtime, should_stop=should_stop)
