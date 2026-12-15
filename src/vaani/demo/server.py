"""Local demo server: stdlib HTTP on 127.0.0.1 only, server-sent events of engine updates.

Routes:
    GET  /            demo/web/index.html (a built-in placeholder page if the frontend is not built)
    GET  /<file>      static files from demo/web/ (nothing outside that folder is ever served)
    GET  /events      text/event-stream: "meta", then every "update" of the session so far and
                      as it arrives, then "end" (or "error"). Starts the session on first connect.
    GET  /status      JSON: mode, banner ("SAMPLE DATA" for sample data), counts, limits
    GET  /scenes      the presenter's scene list from demo/scenes.json (checked; no paths are
                      sent), each with "playable" and the reason when it is not; {"scenes": []}
                      when the file is absent
    GET  /scope       demo/scope.json (human-edited scope list) as written; {"items": null} when absent
    POST /restart     start the session again (new engine instances; not for --live)
    GET  /guidance    demo/agent_guidance.json (checked) and the safety layer's action set per state
    GET  /live/info   browser input limits, or {"available": false} without --browser-input
    POST /live/start, /live/chunk, /live/stop, /live/upload
                      --browser-input only: the page's microphone (16 kHz mono int16 chunks) or a
                      WAV upload, fed to the real engine in memory (browser_input.py). Refused
                      unless Host and Origin are this server and the X-Vaani-Token header carries
                      the per-run token embedded in the served page. ``?source=browser`` on
                      /events and /status follows that session.

D6 (additive):
    GET  /probe/info  the four step kinds, every action name, the config-narrowed action set per state, and
                      whether POST /probe is enabled (no token in it)
    POST /probe       --safety-probe only: "try to break the safety rule" on a FRESH SafetyFSM built from
                      configs/safety.yaml (never the live session's), or the fixed-seed fuzz
                      (rule_breaker.py). Same-origin + the per-run token, as /live/*. Writes nothing.
    GET  /storage     read only: what is stored (demo/what_is_stored.json) and the audit log's folder and
                      on/off, read from configs/safety.yaml
    GET  /evidence    read only: demo/evidence.json (demo/evidence.example.json, all pending, when absent)
    GET  /ethics      read only (D7): demo/ethics_note.json, the fixed ethics and fairness note of section 6
    Final guard (every source): an update whose action its fsm_state does not allow is never sent; the
    session ends with an error instead (Session._emit).
    /guidance ``allowed`` is the config-narrowed set (the code's sets when the config cannot be read).

``?source=fixture`` on /events, /status and /restart selects a SAMPLE DATA fixture session
instead of the server's own session (``&pair=1`` for the two-clip fixture), whatever --source
the server was started with, so the page can be built without a checkpoint. It is created on
first use; when the server itself runs --source fixture with the same pair setting, that session
is used.

``?scene=<id>`` on /events, /status and /restart selects a scene of demo/scenes.json, created
on first use: a "fixture" scene is the SAMPLE fixture (one clip or the pair); a "replay" scene
replays a recorded session file; an "engine" scene runs the real engine on its audio files and
needs a server started with --source engine (the checkpoint it loaded; never --live). Scene
files are named relative to the file's "audio_root" folder, which stays empty in the committed
file (a presenter sets it locally); absolute paths and ".." are refused.

When the git-ignored demo/scenes.local.json exists (scripts/make_demo_call.py writes it), it is
read instead of demo/scenes.json, which stays unchanged.

``--error-page``: when the source cannot start (missing or corrupt audio, missing checkpoint,
WavLM not in the local cache, no microphone, ...), the server still serves the page, whose
session (mode "error") has no update at all and reports the one-line reason, with every path
replaced by its file name. The exit code is then 2 when the server is stopped.

Bound to 127.0.0.1 only (there is no host option). The server makes no outbound network call.
Run it with scripts/run_demo.py (``main`` below).
"""

from __future__ import annotations

import argparse
import errno
import hmac
import json
import math
import re
import secrets
import socket
import sys
import threading
import time
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Mapping, Sequence
from urllib.parse import parse_qs, unquote, urlsplit

from vaani.demo import adapter as A
from vaani.demo import rule_breaker as R
from vaani.demo.default_start import apply_default_start  # UI2: the no-flag start

HOST = "127.0.0.1"
DEFAULT_PORT = 8765
KEEPALIVE_S = 15.0
PORT_SCAN = 50
_TYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8",
          ".css": "text/css; charset=utf-8", ".json": "application/json", ".svg": "image/svg+xml",
          ".png": "image/png", ".ico": "image/x-icon", ".woff2": "font/woff2"}

Emit = Callable[[dict[str, Any]], None]
Producer = Callable[[Emit, Callable[[], bool]], None]


# ============================================================================ session state
@dataclass
class SessionInfo:
    """What /status reports about the session (no paths, no audio, no words)."""

    mode: str  # "engine" | "replay" | "fixture" | "error" | "idle" (browser input not started)
    banner: str | None
    clips: list[dict[str, Any]] = field(default_factory=list)  # [{"clip", "sentence_id", "checkpoint_id"}]
    live: bool = False
    restartable: bool = True
    notes: list[str] = field(default_factory=list)
    # voiced seconds of the within-call baseline warm-up (model.yaml baselining.warmup_voiced_s;
    # the fixture's SAMPLE value); None when not known (replay). Display text only.
    warmup_voiced_s: float | None = None
    scene: dict[str, Any] | None = None  # {"id", "title"} for a ?scene= session, else None
    # UI2: the no-flag start fell back to the fixture: the line naming the missing file (sent only when set)
    start_note: str | None = None


class Session:
    """Runs one producer in a thread and keeps every update for late subscribers (thread-safe)."""

    def __init__(self, info: SessionInfo, producer: Producer, recorder_factory: Callable[[], Any] | None = None) -> None:
        self.info = info
        # --source engine (not --live) sets this: builds an engine session on other audio files with
        # the checkpoint already loaded (for "engine" scenes). None for every other session.
        self.engine_factory: Callable[[Sequence[Path], bool], Session] | None = None
        # --browser-input sets this: the browser microphone / WAV upload hub (browser_input.BrowserInput)
        self.browser_input: Any = None
        self._producer = producer
        self._recorder_factory = recorder_factory
        self._cond = threading.Condition()
        self._updates: list[dict[str, Any]] = []
        self._generation = 0
        self._started = False
        self._finished = False
        self._error: str | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._refused: str | None = None  # D6: set once the final guard stopped this session

    def set_recorder(self, factory: Callable[[], Any]) -> None:
        """Record the session (one file per session, so a recorded session cannot be restarted)."""
        self._recorder_factory = factory
        self.info.restartable = False

    # ---- producer side
    def _emit(self, update: dict[str, Any], recorder: Any) -> None:
        # D6 final guard, for every source: an update whose action its fsm_state does not allow is never
        # recorded or sent; the session ends with an error (and every later update of it is refused too)
        if self._refused is not None or not A.action_allowed_in_state(update.get("fsm_state"), update.get("action")):
            self._refused = GUARD_ERROR
            raise A.DemoError(GUARD_ERROR)
        A.dumps(update)  # strict JSON now, so a bad value fails here and not in a client
        if recorder is not None:
            recorder.write(update)
        with self._cond:
            self._updates.append(update)
            if update.get("source") != A.SOURCE_ENGINE:
                self.info.banner = A.SAMPLE_BANNER
            self._cond.notify_all()

    def _run(self, stop: threading.Event) -> None:
        recorder = None
        error = None
        try:
            recorder = self._recorder_factory() if self._recorder_factory is not None else None
            self._producer(lambda u: self._emit(u, recorder), stop.is_set)
        except A.DemoError as exc:
            error = str(exc)
        except Exception as exc:  # noqa: BLE001 - reported to the page and the console, never hidden
            error = f"{type(exc).__name__}: {exc}"
        finally:
            if recorder is not None:
                recorder.close()
        if error:
            print(f"demo: session stopped: {error}", file=sys.stderr, flush=True)
        with self._cond:
            self._finished, self._error = True, error
            self._cond.notify_all()

    def start(self) -> None:
        with self._cond:
            if self._started:
                return
            self._started = True
            self._stop = threading.Event()
            self._thread = threading.Thread(target=self._run, args=(self._stop,), name="demo-producer", daemon=True)
        self._thread.start()

    def restart(self) -> bool:
        if not self.info.restartable:
            return False
        self.stop()
        with self._cond:
            self._updates, self._started, self._finished, self._error = [], False, False, None
            self._refused = None
            self._generation += 1
            self._cond.notify_all()
        self.start()
        return True

    def stop(self, timeout: float = 5.0) -> None:
        self._stop.set()
        t = self._thread
        if t is not None and t is not threading.current_thread():
            t.join(timeout)

    def join(self, timeout: float | None = None) -> None:
        if self._thread is not None:
            self._thread.join(timeout)

    # ---- subscriber side
    def wait_from(self, pos: int, generation: int, timeout: float) -> tuple[list[dict[str, Any]], bool, str | None, int]:
        """(new updates from ``pos``, finished, error, generation) once something changed or timeout."""
        with self._cond:
            self._cond.wait_for(lambda: len(self._updates) > pos or self._finished or self._generation != generation,
                                timeout)
            if self._generation != generation:
                return [], False, None, self._generation
            return self._updates[pos:], self._finished, self._error, self._generation

    @property
    def generation(self) -> int:
        return self._generation

    def status(self) -> dict[str, Any]:
        with self._cond:
            out = {
                "schema": A.SCHEMA, "mode": self.info.mode, "banner": self.info.banner,
                "sample": self.info.banner == A.SAMPLE_BANNER, "live": self.info.live,
                "started": self._started, "finished": self._finished, "error": self._error,
                "n_updates": len(self._updates), "clips": self.info.clips, "restartable": self.info.restartable,
                "notes": self.info.notes, "limits": list(A.LIMITS), "warmup_voiced_s": self.info.warmup_voiced_s,
                "scene": self.info.scene,
            }
            if self.info.start_note is not None:  # UI2: only for the no-flag start's fixture fallback
                out["start_note"] = self.info.start_note
            return out

    def updates(self) -> list[dict[str, Any]]:
        with self._cond:
            return list(self._updates)


# ============================================================================ presenter scenes
SCENE_SOURCES = ("fixture", "engine", "replay")
SCENES_FORMAT = "vaani-demo-scenes-v1"
_SCENE_ID = re.compile(r"^[a-z0-9][a-z0-9_-]{0,39}$")
_SCENE_KEYS = {"id", "title", "source", "pair", "audio", "session"}


@dataclass(frozen=True)
class Scene:
    """One presenter scene of demo/scenes.json (paths relative to the file's audio_root)."""

    id: str
    title: str
    source: str  # one of SCENE_SOURCES
    pair: bool
    audio: tuple[str, ...] = ()  # engine: one file, or two for a pair
    session: str | None = None  # replay: a recorded session .jsonl


def relative_path_ok(p: Any) -> bool:
    """A non-empty relative path with forward slashes, no drive, no root, no '..', no '~'."""
    if not isinstance(p, str) or not p.strip() or "\\" in p or ":" in p or p.startswith(("/", "~")):
        return False
    return ".." not in PurePosixPath(p).parts


def read_scenes(path: Path) -> tuple[str, list[Scene]]:
    """(audio_root, scenes) of demo/scenes.json; a :class:`DemoError` names the first problem."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise A.DemoError(f"demo/scenes.json is not valid JSON ({type(exc).__name__})") from exc
    if not isinstance(data, dict) or data.get("format") != SCENES_FORMAT:
        raise A.DemoError(f"demo/scenes.json must be an object with \"format\": \"{SCENES_FORMAT}\"")
    root = data.get("audio_root")
    if not isinstance(root, str):
        raise A.DemoError("demo/scenes.json \"audio_root\" must be a string (empty when not set)")
    items = data.get("scenes")
    if not isinstance(items, list):
        raise A.DemoError("demo/scenes.json \"scenes\" must be a list")
    scenes: list[Scene] = []
    for i, s in enumerate(items):
        where = f"demo/scenes.json scene {i + 1}"
        if not isinstance(s, dict) or not set(s) <= _SCENE_KEYS:
            raise A.DemoError(f"{where}: an object with only the keys {sorted(_SCENE_KEYS)}")
        sid, title, source, pair = s.get("id"), s.get("title"), s.get("source"), s.get("pair", False)
        if not isinstance(sid, str) or not _SCENE_ID.match(sid) or any(x.id == sid for x in scenes):
            raise A.DemoError(f"{where}: \"id\" must be a unique lower-case code (a-z, 0-9, _ -)")
        if not isinstance(title, str) or not title.strip() or len(title) > 80:
            raise A.DemoError(f"{where}: \"title\" must be 1 to 80 characters")
        if source not in SCENE_SOURCES:
            raise A.DemoError(f"{where}: \"source\" must be one of {list(SCENE_SOURCES)}")
        if not isinstance(pair, bool):
            raise A.DemoError(f"{where}: \"pair\" must be true or false")
        audio, session = s.get("audio", []), s.get("session")
        if not isinstance(audio, list) or not all(relative_path_ok(a) for a in audio):
            raise A.DemoError(f"{where}: \"audio\" must be a list of relative paths under audio_root")
        if session is not None and not (relative_path_ok(session) and session.endswith(".jsonl")):
            raise A.DemoError(f"{where}: \"session\" must be a relative .jsonl path under audio_root")
        if source == "fixture" and (audio or session is not None):
            raise A.DemoError(f"{where}: a fixture scene takes no audio and no session")
        if source == "engine" and (len(audio) != (2 if pair else 1) or session is not None):
            raise A.DemoError(f"{where}: an engine scene takes {2 if pair else 1} audio file(s) and no session")
        if source == "replay" and (session is None or audio):
            raise A.DemoError(f"{where}: a replay scene takes one \"session\" file and no audio")
        scenes.append(Scene(sid, title.strip(), source, pair, tuple(audio), session))
    return root, scenes


# ============================================================================ agent guidance
SAFE_BRANCH_KEY = "SAFE_BRANCH"  # not an action: the update's safe_branch flag


def allowed_actions_by_state() -> dict[str, list[str]]:
    """The safety layer's own action set per state (safety/actions.py ACTIONS_BY_STATE), by name."""
    from vaani.safety.actions import ACTIONS_BY_STATE

    return {state.name: [a.value for a in enum] for state, enum in ACTIONS_BY_STATE.items()}


def guidance_keys() -> frozenset[str]:
    """Every action of the code's action sets, plus the safe-branch line."""
    return frozenset(a for acts in allowed_actions_by_state().values() for a in acts) | {SAFE_BRANCH_KEY}


def read_guidance(path: Path) -> dict[str, str]:
    """demo/agent_guidance.json, checked: exactly one non-empty line per key of :func:`guidance_keys`."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise A.DemoError(f"demo/agent_guidance.json is missing or not valid JSON ({type(exc).__name__})") from exc
    if not isinstance(data, dict) or set(data) != guidance_keys():
        raise A.DemoError(f"demo/agent_guidance.json must have exactly the keys {sorted(guidance_keys())}")
    if not all(isinstance(v, str) and v.strip() for v in data.values()):
        raise A.DemoError("demo/agent_guidance.json: every line must be a non-empty string")
    return data


# ============================================================================ D6: guard, probe, storage, evidence
GUARD_ERROR = ("safety guard: an update whose action is not allowed in its safety state was stopped before reaching "
               "the page; the session ended")
PROBE_OFF = "the safety probe is not enabled on this server (start it with --safety-probe)"
PROBE_MAX_BYTES = 4096
DRAIN_MAX_BYTES = 64 * 1024  # D6c: a refused POST body up to this size is read and discarded before the reply
DRAIN_TIMEOUT_S = 1.0  # D6c: a body that does not arrive within this time is not waited for (connection closed)
STORED_FORMAT = "vaani-demo-stored-v1"
EVIDENCE_FORMAT = "vaani-demo-evidence-v1"
ETHICS_FORMAT = "vaani-demo-ethics-v1"  # D7
PATH_HIDDEN = "(path hidden)"


def narrowed_allowed_actions(configs_dir: Path) -> dict[str, list[str]]:
    """The action set per state after configs/safety.yaml ``allowed_actions`` narrowing (read only); the code's
    full sets (:func:`allowed_actions_by_state`) when the file cannot be read or resolved."""
    try:
        return R.allowed_by_state(R.read_safety_yaml(configs_dir))
    except Exception:  # noqa: BLE001 - unreadable config: the code's sets, as before D6
        return allowed_actions_by_state()


def probe_info(configs_dir: Path, enabled: bool) -> dict[str, Any]:
    """GET /probe/info: what the page needs for the probe panel and the locked-action chips (no token)."""
    error = None
    try:
        allowed = R.allowed_by_state(R.read_safety_yaml(configs_dir))
    except Exception as exc:  # noqa: BLE001 - shown as one line; the chips fall back to the code's sets
        allowed, error = allowed_actions_by_state(), page_message(f"{type(exc).__name__}: {exc}", [configs_dir])
    return {"available": enabled, "why": None if enabled else PROBE_OFF,
            "steps": [{"kind": k, "label": R.STEP_LABELS[k]} for k in R.STEP_KINDS], "actions": list(R.ALL_ACTIONS),
            "allowed": allowed, "config_error": error, "fuzz_sequences": R.FUZZ_SEQUENCES}


def read_stored(path: Path) -> dict[str, Any]:
    """demo/what_is_stored.json, checked: a format tag and a list of {"what", "text"} lines."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise A.DemoError(f"demo/what_is_stored.json is missing or not valid JSON ({type(exc).__name__})") from exc
    items = data.get("items") if isinstance(data, dict) else None
    if not isinstance(data, dict) or data.get("format") != STORED_FORMAT or not isinstance(items, list) or not all(
            isinstance(it, dict) and set(it) == {"what", "text"} and all(isinstance(v, str) and v.strip()
                                                                          for v in it.values()) for it in items):
        raise A.DemoError(f"demo/what_is_stored.json must have \"format\": \"{STORED_FORMAT}\" and items "
                          "[{\"what\", \"text\"}]")
    return data


def storage_info(configs_dir: Path, stored_path: Path) -> dict[str, Any]:
    """GET /storage (read only): the audit log's folder and on/off from configs/safety.yaml, and what is stored.

    The folder is sent as written in the config when it is a plain relative path, else as "(path hidden)".
    """
    from vaani.safety.audit_log import AuditLogConfig  # read only: the engine's own reading of the block

    audit: dict[str, Any] = {"enabled": None, "dir": None, "error": None}
    try:
        cfg = AuditLogConfig.from_dict(R.read_safety_yaml(configs_dir))
        audit["enabled"] = cfg.enabled
        if cfg.dir is not None:
            d = cfg.dir.as_posix()
            audit["dir"] = d if relative_path_ok(d) else PATH_HIDDEN
    except Exception as exc:  # noqa: BLE001 - one line for the page
        audit["error"] = page_message(f"{type(exc).__name__}: {exc}", [configs_dir])
    try:
        stored, stored_error = read_stored(stored_path), None
    except A.DemoError as exc:
        stored, stored_error = None, str(exc)
    return {"audit_log": audit, "stored": stored, "stored_error": stored_error}


def _evidence_value_ok(v: Any) -> bool:
    if v is None or isinstance(v, str):
        return True
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return False
    return math.isfinite(v)


def read_evidence(path: Path, example_path: Path) -> dict[str, Any]:
    """demo/evidence.json checked against the keys of demo/evidence.example.json (the example, all pending,
    when evidence.json is absent). Values: null, a string ("pending" included), a finite number, or for
    ``columns`` / ``rows`` a list. The page shows "pending" for null and "pending"; it never fills a value."""
    def load(p: Path) -> Any:
        try:
            return json.loads(Path(p).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise A.DemoError(f"demo/{Path(p).name} is missing or not valid JSON ({type(exc).__name__})") from exc

    example = load(example_path)
    data = load(path) if Path(path).is_file() else example
    for name, d in ((Path(example_path).name, example), (Path(path).name, data)):
        if not isinstance(d, dict) or d.get("format") != EVIDENCE_FORMAT or not isinstance(d.get("items"), dict):
            raise A.DemoError(f"demo/{name} must have \"format\": \"{EVIDENCE_FORMAT}\" and an \"items\" object")
    want = {k: set(v) for k, v in example["items"].items() if isinstance(v, dict)}
    got = {k: set(v) if isinstance(v, dict) else None for k, v in data["items"].items()}
    if got != want:
        raise A.DemoError("demo/evidence.json must have exactly the items and fields of demo/evidence.example.json")
    for key, item in data["items"].items():
        for field_name, v in item.items():
            ok = isinstance(v, list) or v is None if field_name in ("columns", "rows") else _evidence_value_ok(v)
            if not ok:
                raise A.DemoError(f"demo/evidence.json {key}.{field_name}: null, a string or a finite number only")
    return {"format": EVIDENCE_FORMAT, "file": Path(path).name if Path(path).is_file() else Path(example_path).name,
            "note": data.get("note"), "items": data["items"]}


def read_ethics_note(path: Path) -> dict[str, Any]:
    """D7: demo/ethics_note.json, checked: a format tag, a list of {"what", "text"} lines and the
    ``fairness_keys`` (demo/evidence.json item names) whose values the page shows as served. Fixed text only:
    no number is filled here or on the page."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise A.DemoError(f"demo/ethics_note.json is missing or not valid JSON ({type(exc).__name__})") from exc
    items = data.get("items") if isinstance(data, dict) else None
    keys = data.get("fairness_keys") if isinstance(data, dict) else None
    if not isinstance(data, dict) or data.get("format") != ETHICS_FORMAT or not isinstance(items, list) or not all(
            isinstance(it, dict) and set(it) == {"what", "text"} and all(isinstance(v, str) and v.strip()
                                                                          for v in it.values()) for it in items) \
            or not isinstance(keys, list) or not all(isinstance(k, str) and k for k in keys):
        raise A.DemoError(f"demo/ethics_note.json must have \"format\": \"{ETHICS_FORMAT}\", items "
                          "[{\"what\", \"text\"}] and fairness_keys [names]")
    return {"format": ETHICS_FORMAT, "items": items, "fairness_keys": keys}


# ============================================================================ HTTP
LIVE_PATHS = ("/live/start", "/live/chunk", "/live/stop", "/live/upload")
TOKEN_HEADER = "X-Vaani-Token"
TOKEN_META = b'<meta name="vaani-live" content="">'
PROBE_META = b'<meta name="vaani-probe" content="">'  # D6: filled only with --safety-probe
_LIVE_HTTP = {"busy": 409, "limit": 409, "not_running": 409, "bad_chunk": 400, "bad_wav": 415}

_PLACEHOLDER ="""<!doctype html><html lang="en"><head><meta charset="utf-8"><title>VAANI-Safe demo</title>
<style>body{font:14px system-ui,sans-serif;margin:2em;max-width:60em}#banner{font-weight:bold;color:#a00}
pre{background:#f4f4f4;padding:.5em;white-space:pre-wrap}</style></head><body>
<h1>VAANI-Safe demo backend</h1><p id="banner"></p>
<p>The frontend (demo/web/) is not built yet. This placeholder shows the raw update stream.</p>
<pre id="log"></pre><script>
const log=document.getElementById('log');
fetch('/status').then(r=>r.json()).then(s=>{document.getElementById('banner').textContent=s.banner||'';});
const es=new EventSource('/events');
es.addEventListener('update',e=>{const u=JSON.parse(e.data);
 log.textContent=`[${u.source}] clip ${u.clip} t=${u.t_s}s ${u.fsm_state} ${u.action} top=${u.top_state}\\n`+log.textContent;});
es.addEventListener('end',()=>{log.textContent='(end of session)\\n'+log.textContent;es.close();});
es.addEventListener('error',e=>{if(e.data){log.textContent='(error) '+e.data+'\\n'+log.textContent;}});
</script></body></html>
"""


class DemoServer(ThreadingHTTPServer):
    """ThreadingHTTPServer bound to 127.0.0.1 only."""

    daemon_threads = True
    allow_reuse_address = False  # a busy port must be reported, not shared

    def __init__(self, port: int, session: Session, web_dir: Path, scenes_path: Path, host: str = HOST,
                 fixture_factory: Callable[[bool], Session] | None = None, scope_path: Path | None = None,
                 browser: Any = None, guidance_path: Path | None = None, configs_dir: Path | None = None,
                 probe: bool = False) -> None:
        if host != HOST:
            raise ValueError(f"the demo server binds to {HOST} only")
        self.session = session
        self.web_dir = Path(web_dir).resolve()
        self.scenes_path = Path(scenes_path)
        self.scope_path = Path(scope_path) if scope_path is not None else self.scenes_path.with_name("scope.json")
        # demo/agent_guidance.json (beside demo/web/ unless given)
        self.guidance_path = Path(guidance_path) if guidance_path is not None else \
            self.web_dir.parent / "agent_guidance.json"
        # D6: configs/ (read only) for /probe, /storage and /guidance; demo/ files beside demo/web/
        self.configs_dir = Path(configs_dir) if configs_dir is not None else self.web_dir.parent.parent / "configs"
        self.stored_path = self.web_dir.parent / "what_is_stored.json"
        self.evidence_path = self.web_dir.parent / "evidence.json"
        self.evidence_example_path = self.web_dir.parent / "evidence.example.json"
        self.ethics_path = self.web_dir.parent / "ethics_note.json"  # D7
        # D6: POST /probe needs the per-run token: the browser-input one when there is one, else a new one
        self.probe_token: str | None = None
        if probe:
            self.probe_token = browser.token if browser is not None else secrets.token_urlsafe(32)
        self.browser = browser  # browser_input.BrowserInput or None (then every /live/ route is refused)
        self._fixture_factory = fixture_factory
        self.realtime = True  # pacing of replay scenes (main() sets it from --realtime)
        self._fixtures: dict[bool, Session] = {}
        self._scenes: dict[str, Session] = {}
        self._fixtures_lock = threading.Lock()
        if session.info.mode == "fixture":
            self._fixtures[len(session.info.clips) > 1] = session
        super().__init__((HOST, port), _Handler)

    def fixture_session(self, pair: bool) -> Session | None:
        """The SAMPLE fixture session for ``?source=fixture`` (created on first use), or None."""
        with self._fixtures_lock:
            if pair not in self._fixtures:
                if self._fixture_factory is None:
                    return None
                self._fixtures[pair] = self._fixture_factory(pair)
            return self._fixtures[pair]

    # ---- presenter scenes
    def scenes(self) -> tuple[str, list[Scene]]:
        """(audio_root, scenes) of demo/scenes.json; ("", []) when the file is absent."""
        if not self.scenes_path.is_file():
            return "", []
        return read_scenes(self.scenes_path)

    def scene_problem(self, scene: Scene, audio_root: str) -> str | None:
        """Why ``scene`` cannot be played on this server (no path in the text), or None."""
        if scene.source == "fixture":
            return None if self._fixture_factory is not None or scene.pair in self._fixtures else \
                "the fixture source is not available on this server"
        if not audio_root:
            return "audio_root is empty in demo/scenes.json (set it to a local folder on this machine)"
        base = Path(audio_root)
        files = list(scene.audio) if scene.source == "engine" else [scene.session]
        missing = sum(not (base / f).is_file() for f in files)
        if missing:
            return f"{missing} of {len(files)} file(s) not found under audio_root"
        if scene.source == "engine" and self.session.engine_factory is None:
            return "engine scenes need the server started with --source engine and a checkpoint (not --live)"
        return None

    def scene_session(self, scene_id: str) -> Session:
        """The session of scene ``scene_id`` (created on first use); DemoError when it cannot play."""
        audio_root, scenes = self.scenes()
        scene = next((s for s in scenes if s.id == scene_id), None)
        if scene is None:
            raise A.DemoError(f"no scene with id {scene_id!r} in demo/scenes.json")
        why = self.scene_problem(scene, audio_root)
        if why:
            raise A.DemoError(f"scene {scene.id} cannot play: {why}")
        if scene.source == "fixture":
            sess = self.fixture_session(scene.pair)
            assert sess is not None
            return sess
        with self._fixtures_lock:
            if scene.id in self._scenes:
                return self._scenes[scene.id]
        base = Path(audio_root)
        if scene.source == "replay":
            sess = replay_session(base / str(scene.session), realtime=self.realtime)
        else:
            assert self.session.engine_factory is not None
            sess = self.session.engine_factory([base / a for a in scene.audio], scene.pair)
        sess.info.scene = {"id": scene.id, "title": scene.title}
        with self._fixtures_lock:
            return self._scenes.setdefault(scene.id, sess)

    def all_sessions(self) -> list[Session]:
        with self._fixtures_lock:
            extra = [s for s in [*self._fixtures.values(), *self._scenes.values()] if s is not self.session]
        return [self.session, *extra]


class _Handler(BaseHTTPRequestHandler):
    server: DemoServer
    protocol_version = "HTTP/1.1"
    _body_unread = False  # D6c: True when a POST body was too large to drain (the reply says Connection: close)

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002 - quiet console (no paths, no ids)
        return

    # ---- helpers
    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        if self._body_unread:
            self.send_header("Connection", "close")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, code: int, obj: Any) -> None:
        self._send(code, json.dumps(obj, ensure_ascii=True, allow_nan=False).encode("ascii"), "application/json")

    def _drain(self) -> None:
        """D6c: read and discard a POST body that will not be used, so that closing the connection
        does not reset it before the client has read the reply (WinError 10053/10054). A body whose
        declared length is invalid, chunked or above DRAIN_MAX_BYTES is NOT read: the connection is
        closed and the reply carries "Connection: close"; so is a body that does not arrive within
        DRAIN_TIMEOUT_S (a client that sent the headers only). Call it only before the body was read."""
        raw = self.headers.get("Content-Length")
        try:
            n = 0 if raw is None else int(raw)
        except ValueError:
            n = -1
        if self.headers.get("Transfer-Encoding") or n < 0 or n > DRAIN_MAX_BYTES:
            self._body_unread = True
            self.close_connection = True
            return
        if n == 0:
            return
        old = self.connection.gettimeout()
        self.connection.settimeout(DRAIN_TIMEOUT_S)
        try:
            while n > 0:
                chunk = self.rfile.read1(n)
                if not chunk:
                    break
                n -= len(chunk)
        except OSError:  # includes the timeout: stop waiting, close after the reply
            self._body_unread = True
            self.close_connection = True
        finally:
            self.connection.settimeout(old)

    def _refuse(self, code: int, obj: Any) -> None:
        """D6c: an early refusal or error on a POST route: drain the unread body, then the same reply."""
        self._drain()
        self._json(code, obj)

    # ---- routes
    def do_HEAD(self) -> None:  # noqa: N802
        self.do_GET()

    def _unsupported(self) -> None:
        """D6d: PUT, DELETE, PATCH and OPTIONS have no route. Drain the unused body with the POST rules
        (``_drain``), then send the standard library's own 501 reply, unchanged (it says "Connection: close")."""
        self._body_unread = False
        self._drain()
        self.send_error(HTTPStatus.NOT_IMPLEMENTED, "Unsupported method (%r)" % self.command)

    def do_PUT(self) -> None:  # noqa: N802
        self._unsupported()

    def do_DELETE(self) -> None:  # noqa: N802
        self._unsupported()

    def do_PATCH(self) -> None:  # noqa: N802
        self._unsupported()

    def do_OPTIONS(self) -> None:  # noqa: N802
        self._unsupported()

    def _session(self) -> tuple[Session | None, str | None]:
        """(session, None) or (None, why): the server's session, the SAMPLE fixture session for
        ``?source=fixture``, or a presenter scene for ``?scene=<id>``."""
        q = parse_qs(urlsplit(self.path).query)
        scene = q.get("scene", [""])[-1]
        if scene:
            try:
                return self.server.scene_session(scene), None
            except A.DemoError as exc:
                return None, str(exc)
        if q.get("source", [""])[-1] == "browser":
            hub = self.server.browser
            return (hub.current(), None) if hub is not None else (None, "browser input is not enabled on this server")
        if q.get("source", [""])[-1] != "fixture":
            return self.server.session, None
        sess = self.server.fixture_session(q.get("pair", [""])[-1] in ("1", "true"))
        return sess, None if sess is not None else "the fixture source is not available on this server"

    def do_GET(self) -> None:  # noqa: N802
        path = urlsplit(self.path).path
        if path in ("/events", "/status"):
            session, why = self._session()
            if session is None:
                return self._json(404, {"error": why})
            return self._events(session) if path == "/events" else self._json(200, session.status())
        if path == "/scenes":
            return self._scenes()
        if path == "/scope":
            return self._scope()
        if path == "/guidance":
            return self._guidance()
        if path == "/probe/info":  # D6
            return self._json(200, probe_info(self.server.configs_dir, self.server.probe_token is not None))
        if path == "/storage":  # D6, read only
            return self._json(200, storage_info(self.server.configs_dir, self.server.stored_path))
        if path == "/evidence":  # D6, read only
            try:
                return self._json(200, read_evidence(self.server.evidence_path, self.server.evidence_example_path))
            except A.DemoError as exc:
                return self._json(500, {"error": str(exc), "items": None})
        if path == "/ethics":  # D7, read only
            try:
                return self._json(200, read_ethics_note(self.server.ethics_path))
            except A.DemoError as exc:
                return self._json(500, {"error": str(exc), "items": None, "fairness_keys": None})
        if path == "/live/info":
            hub = self.server.browser
            return self._json(200, hub.info() if hub is not None else
                              {"available": False, "why": "browser input is not enabled on this server"})
        return self._static(path)

    def do_POST(self) -> None:  # noqa: N802
        self._body_unread = False
        path = urlsplit(self.path).path
        if path in LIVE_PATHS:
            return self._live_post(path)
        if path == "/probe":  # D6
            return self._probe_post()
        if path != "/restart":
            return self._refuse(404, {"error": "not found"})
        self._drain()  # D6c: /restart takes no body; any sent is discarded before the reply
        session, why = self._session()
        if session is None:
            return self._json(404, {"error": why})
        ok = session.restart()
        return self._json(200 if ok else 409, {"restarted": ok})

    def _scenes(self) -> None:
        """The scene list without any path: id, title, source, pair, playable and why not."""
        try:
            audio_root, scenes = self.server.scenes()
        except A.DemoError as exc:
            return self._json(500, {"error": str(exc), "scenes": []})
        out = []
        for s in scenes:
            why = self.server.scene_problem(s, audio_root)
            out.append({"id": s.id, "title": s.title, "source": s.source, "pair": s.pair, "playable": why is None,
                        "why_not": why})
        return self._json(200, {"scenes": out})

    def _scope(self) -> None:
        """demo/scope.json exactly as written (the page renders it; nothing is added)."""
        p = self.server.scope_path
        if not p.is_file():
            return self._json(200, {"items": None})
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return self._json(500, {"error": "demo/scope.json is not valid JSON", "items": None})
        return self._json(200, data)

    def _guidance(self) -> None:
        """demo/agent_guidance.json as written, with the safety layer's own action set per state
        (the page shows a line only for an action that set allows in the received state)."""
        try:
            lines = read_guidance(self.server.guidance_path)
        except A.DemoError as exc:
            return self._json(500, {"error": str(exc), "guidance": None, "allowed": None})
        return self._json(200, {"guidance": lines, "allowed": narrowed_allowed_actions(self.server.configs_dir)})

    # ---- browser input (microphone chunks, WAV upload): same origin + the page's per-run token
    def _trusted(self, token: str) -> bool:
        port = self.server.server_address[1]
        if self.headers.get("Host") != f"{HOST}:{port}" or self.headers.get("Origin") != f"http://{HOST}:{port}":
            return False
        if self.headers.get("Sec-Fetch-Site", "same-origin") != "same-origin":
            return False
        return hmac.compare_digest(self.headers.get(TOKEN_HEADER, "").encode("utf-8"), token.encode("utf-8"))

    def _live_post(self, path: str) -> None:
        from vaani.demo import browser_input as B

        hub = self.server.browser
        if hub is None:
            self.close_connection = True
            return self._refuse(404, {"error": "browser input is not enabled on this server", "code": "off"})
        if not self._trusted(hub.token):
            self.close_connection = True
            return self._refuse(403, {"error": "refused", "code": "refused"})
        limit = {"/live/chunk": B.max_chunk_bytes(hub.sample_rate), "/live/upload": B.MAX_UPLOAD_BYTES}.get(
            path, B.MAX_CONTROL_BYTES)
        try:
            n = int(self.headers.get("Content-Length", ""))
        except ValueError:
            n = -1
        if n < 0 or n > limit:
            self.close_connection = True  # the body is not used (D6c: drained up to DRAIN_MAX_BYTES)
            msg = "the file is larger than 20 MB" if path == "/live/upload" and n > limit else \
                f"a chunk may hold at most {B.MAX_CHUNK_S:g} s of audio" if path == "/live/chunk" and n > limit else \
                "the request needs a valid Content-Length"
            return self._refuse(411 if n < 0 else 413, {"error": msg, "code": "too_large" if n >= 0 else "refused"})
        body = self.rfile.read(n) if n else b""
        try:
            if path == "/live/chunk":
                hub.push(body)
                return self._json(200, {"ok": True})
            if path == "/live/start":
                hub.start_mic()
                return self._json(200, {"started": True})
            if path == "/live/upload":
                _, channels = hub.upload(body)
                return self._json(200, {"started": True, "channels": channels})
            return self._json(200, {"stopped": hub.stop()})
        except B.BrowserInputError as exc:
            return self._json(_LIVE_HTTP.get(exc.code, 400), {"error": str(exc), "code": exc.code})
        except A.DemoError as exc:  # the engine refused to start (a config problem): one plain line
            return self._json(500, {"error": page_message(str(exc), []), "code": "engine"})
        finally:
            del body  # the request's audio is not kept by the handler

    # ---- D6: try to break the safety rule (same origin + the per-run token; a fresh FSM; writes nothing)
    def _probe_post(self) -> None:
        token = self.server.probe_token
        if token is None:
            self.close_connection = True
            return self._refuse(404, {"error": PROBE_OFF, "code": "off"})
        try:
            n = int(self.headers.get("Content-Length", ""))
        except ValueError:
            n = -1
        if n < 0 or n > PROBE_MAX_BYTES:
            self.close_connection = True  # the body is not used (D6c: drained up to DRAIN_MAX_BYTES)
            return self._refuse(411 if n < 0 else 413,
                                {"error": "the request needs a small JSON body", "code": "refused"})
        raw = self.rfile.read(n) if n else b""  # at most 4 KB, read before any answer so the connection ends cleanly
        if not self._trusted(token):
            self.close_connection = True
            return self._json(403, {"error": "refused", "code": "refused"})
        try:
            req = json.loads(raw.decode("utf-8")) if raw else None
        except (UnicodeDecodeError, json.JSONDecodeError):
            req = None
        if not isinstance(req, dict) or req.get("kind") not in ("steps", "fuzz"):
            return self._json(400, {"error": "the body must be {\"kind\": \"steps\" or \"fuzz\", ...}", "code": "bad"})
        try:
            cfg = R.fresh_config(self.server.configs_dir)  # a NEW FSM config per request, from configs/safety.yaml
        except Exception as exc:  # noqa: BLE001 - the FSM refuses to start: one plain line
            msg = page_message(f"the safety layer refused to start: {type(exc).__name__}: {exc}",
                               [self.server.configs_dir])
            return self._json(500, {"error": msg, "code": "config"})
        if req["kind"] == "fuzz":
            return self._json(200, R.fuzz(cfg))
        try:
            return self._json(200, R.run_steps(cfg, req.get("steps"), req.get("request")))
        except R.ProbeError as exc:
            return self._json(400, {"error": str(exc), "code": "bad"})

    def _static(self, path: str) -> None:
        root = self.server.web_dir
        rel = unquote(path).lstrip("/") or "index.html"
        target = (root / rel).resolve()
        if root not in target.parents:
            return self._json(404, {"error": "not found"})
        if target.is_file():
            ctype = _TYPES.get(target.suffix.lower(), "application/octet-stream")
            body = target.read_bytes()
            if rel == "index.html" and self.server.browser is not None:  # the per-run token, in the page only
                body = body.replace(TOKEN_META, f'<meta name="vaani-live" content="{self.server.browser.token}">'
                                    .encode("ascii"), 1)
            if rel == "index.html" and self.server.probe_token is not None:  # D6: --safety-probe only
                body = body.replace(PROBE_META, f'<meta name="vaani-probe" content="{self.server.probe_token}">'
                                    .encode("ascii"), 1)
            return self._send(200, body, ctype)
        if rel == "index.html":
            return self._send(200, _PLACEHOLDER.encode("utf-8"), _TYPES[".html"])
        return self._json(404, {"error": "not found"})

    def _events(self, session: Session) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        session.start()
        gen = session.generation
        pos = 0
        try:
            self._event("meta", json.dumps(session.status(), allow_nan=False))
            while True:
                new, finished, error, g = session.wait_from(pos, gen, KEEPALIVE_S)
                if g != gen:  # restarted: tell the page and follow the new session from its start
                    gen, pos = g, 0
                    self._event("restart", json.dumps(session.status(), allow_nan=False))
                    continue
                for u in new:
                    pos += 1
                    self._event("update", A.dumps(u), event_id=pos)
                if finished and not new:
                    if error:
                        self._event("error", json.dumps({"error": error}))
                    self._event("end", json.dumps({"n_updates": pos}))
                    return
                if not new and not finished:
                    self.wfile.write(b": keep-alive\n\n")
                    self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            return

    def _event(self, name: str, data: str, event_id: int | None = None) -> None:
        head = f"id: {event_id}\n" if event_id is not None else ""
        self.wfile.write(f"{head}event: {name}\ndata: {data}\n\n".encode("utf-8"))
        self.wfile.flush()


def port_is_free(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind((HOST, port))
        except OSError:
            return False
    return True


def next_free_port(port: int, tries: int = PORT_SCAN) -> int | None:
    for p in range(port + 1, min(port + 1 + tries, 65536)):
        if port_is_free(p):
            return p
    return None


def make_server(port: int, session: Session, web_dir: Path, scenes_path: Path,
                fixture_factory: Callable[[bool], Session] | None = None,
                scope_path: Path | None = None, browser: Any = None, configs_dir: Path | None = None,
                probe: bool = False) -> DemoServer:
    """Bind on 127.0.0.1:port, or raise DemoError naming the next free port. ``scope_path``
    defaults to scope.json beside the scenes file; ``browser`` is the --browser-input hub.
    D6: ``configs_dir`` (read only; default configs/ beside demo/) and ``probe`` (--safety-probe)."""
    try:
        return DemoServer(port, session, web_dir, scenes_path, fixture_factory=fixture_factory, scope_path=scope_path,
                          browser=browser, configs_dir=configs_dir, probe=probe)
    except OSError as exc:
        if exc.errno in (errno.EADDRINUSE, getattr(errno, "WSAEADDRINUSE", -1), errno.EACCES) or "in use" in str(exc):
            nxt = next_free_port(port)
            hint = f"; the next free port is {nxt} (rerun with --port {nxt})" if nxt else ""
            raise A.DemoError(f"port {port} on {HOST} is busy{hint}") from exc
        raise


# ============================================================================ command line
DEFAULT_START_HELP = (
    "No --source (UI2, vaani/demo/default_start.py): the checkpoint is searched as --checkpoint, then "
    "models/release/, then models/checkpoints/run1b/seed_42/ (a folder holding best.pt), and the population "
    "statistics file is the one configs/model.yaml baselining.population_stats_path names. Both found: the real "
    "engine with --browser-input, --model-input population and --safety-probe, never --record. Either missing: "
    "the SAMPLE DATA fixture, with one line naming the missing file. WavLM (microsoft/wavlm-base-plus) must be in "
    "the local Hugging Face cache: the demo never downloads it, so cache it once with internet on "
    "(docs/DEMO_RUNBOOK.md). Explicit --source commands are unchanged. Open http://127.0.0.1:8765/ (or the --port "
    "given).")


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(prog="run_demo.py", description="VAANI-Safe local demo server (127.0.0.1 only).",
                                 epilog=DEFAULT_START_HELP)
    ap.add_argument("--source", default=None, choices=("engine", "replay", "fixture"),
                    help="omit for the live-checking default (see below); an explicit --source behaves as before")
    ap.add_argument("--audio", type=Path, help="engine: borrower audio file (mono, or 2-channel per streaming.yaml)")
    ap.add_argument("--audio-b", type=Path, help="engine: second clip of a matched-text pair (own engine and call)")
    ap.add_argument("--checkpoint", type=Path, help="engine: models/checkpoints/<run>/seed_<S>")
    ap.add_argument("--live", action="store_true", help="engine: microphone instead of --audio (needs sounddevice)")
    ap.add_argument("--session", type=Path, help="replay: a recorded session .jsonl")
    ap.add_argument("--record", nargs="?", const="", default=None, metavar="PATH.jsonl",
                    help="save the session; a bare name goes under logs/demo_sessions/")
    ap.add_argument("--realtime", action=argparse.BooleanOptionalAction, default=True,
                    help="pace updates as they would arrive live (default on)")
    ap.add_argument("--diagnostics", action=argparse.BooleanOptionalAction, default=True,
                    help="engine: per-stage timings, baseline warm-up and top deviations on every update "
                         "(measurement only; default on)")
    ap.add_argument("--model-input", choices=A.MODEL_INPUTS, default=A.MODEL_INPUT_POPULATION,
                    help="engine: 'population' (the demo default) holds the model's eGeMAPS input on TRAIN population "
                         "statistics (as in training; reasons compared with typical speakers); the live thresholds "
                         "were set for it. 'call_baseline' is the engine's own default")
    ap.add_argument("--browser-input", action="store_true",
                    help="engine: let the page use the browser's microphone and upload a WAV file (in memory only; "
                         "refused with --record). --audio is then optional")
    ap.add_argument("--metadata", type=Path, help="metadata table for sentence ids (default "
                    "data/processed/metadata_labelled.csv)")
    ap.add_argument("--fixture-seed", type=int, default=0)
    ap.add_argument("--fixture-seconds", type=float, default=45.0)
    ap.add_argument("--fixture-pair", action="store_true", help="fixture: two SAMPLE clips side by side")
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--autostart", action="store_true", help="start the session now, not on the first page connect")
    ap.add_argument("--error-page", action="store_true",
                    help="if the source cannot start (missing file, bad checkpoint, no microphone, ...), keep "
                         "serving the page with that one-line message instead of exiting (exit code 2 on Ctrl+C)")
    ap.add_argument("--safety-probe", action="store_true",
                    help="D6: enable POST /probe ('try to break the safety rule' and the fixed-seed fuzz) on a FRESH "
                         "safety state machine from configs/safety.yaml; the live session is never touched")
    ap.add_argument("--configs-dir", type=Path, help=argparse.SUPPRESS)
    return ap.parse_args(argv)


def scenes_file(root: Path) -> Path:
    """demo/scenes.local.json (a presenter's own scene list, git-ignored) when it exists, else
    demo/scenes.json (committed; stays unchanged)."""
    local = Path(root) / "demo" / "scenes.local.json"
    return local if local.is_file() else Path(root) / "demo" / "scenes.json"


def page_message(message: str, paths: Sequence[Path | None]) -> str:
    """The startup error as shown on the page: every given path is replaced by its file name, and
    anything still looking like an absolute path is hidden (the page never shows local paths)."""
    out = str(message)
    for p in sorted({q for q in paths if q is not None}, key=lambda q: -len(str(q))):
        for form in {str(p), str(Path(p).resolve()), Path(p).as_posix()}:
            if form and form not in (".", ""):
                out = out.replace(form, Path(p).name or "(folder)")
    # fallback for a path that was not given on the command line (e.g. one inside a config)
    out = re.sub(r"(?:[A-Za-z]:[\\/]|\\\\)\S*|\S*\\\S*|(?<!\S)/\S*/\S*", "(path hidden)", out)
    return re.sub(r"\(path hidden\)(?:\s*\(path hidden\))+", "(path hidden)", out)


def error_session(message: str) -> Session:
    """A session that only reports why the source could not start (no updates, no state, no action)."""
    info = SessionInfo("error", None, restartable=False, notes=[message])

    def producer(emit: Emit, stop: Callable[[], bool]) -> None:
        raise A.DemoError(message)

    return Session(info, producer)


def _check_live() -> None:
    try:
        import sounddevice

        sounddevice.query_devices(kind="input")
    except Exception as exc:  # noqa: BLE001 - ImportError, OSError (no PortAudio), PortAudioError (no device)
        raise A.DemoError(f"--live: microphone unavailable ({type(exc).__name__}); install sounddevice/PortAudio "
                          "or use --audio") from exc


def fixture_session(states_mapping: Mapping[str, Any], *, pair: bool, realtime: bool, seed: int,
                    seconds: float) -> Session:
    """A SAMPLE DATA fixture session (one clip, or the two-clip pair)."""
    A.state_coverage(states_mapping)  # refuse a null target_states now, not in the producer thread
    clips = ("a", "b") if pair else ("a",)
    sid = "sample:s01" if pair else None
    info = SessionInfo("fixture", A.SAMPLE_BANNER, [{"clip": c, "sentence_id": sid, "checkpoint_id": None}
                                                    for c in clips],
                       notes=["SAMPLE DATA: synthetic scores; states come from the real safety code run with a "
                              "sample-only config, not configs/safety.yaml"],
                       warmup_voiced_s=A.SAMPLE_WARMUP_VOICED_S)

    def producer(emit: Emit, stop: Callable[[], bool]) -> None:
        A.emit_fixture(states_mapping, emit, realtime=realtime, should_stop=stop, seed=seed, duration_s=seconds,
                       clips=clips, sentence_id=sid)

    return Session(info, producer)


def fixture_factory(args: argparse.Namespace, root: Path) -> Callable[[bool], Session]:
    """Builds the ``?source=fixture`` session on first use (same seed / length / pacing options)."""
    states_mapping = A.read_configs(args.configs_dir or root / "configs")["states_mapping"]
    return lambda pair: fixture_session(states_mapping, pair=pair, realtime=args.realtime, seed=args.fixture_seed,
                                        seconds=args.fixture_seconds)


def build_session(args: argparse.Namespace, root: Path) -> tuple[Session, dict[str, Any]]:
    """Validate the arguments and inputs (before any model is loaded) and build the session."""
    cfgs = A.read_configs(args.configs_dir or root / "configs")
    names, covered, uncovered = A.state_coverage(cfgs["states_mapping"])
    header: dict[str, Any] = {"source_mode": args.source}
    browser = bool(getattr(args, "browser_input", False))
    if args.source != "engine" and (args.audio or args.audio_b or args.checkpoint or args.live or browser):
        raise A.DemoError("--audio, --audio-b, --checkpoint, --live and --browser-input belong to --source engine")

    if args.source == "fixture":
        sess = fixture_session(cfgs["states_mapping"], pair=args.fixture_pair, realtime=args.realtime,
                               seed=args.fixture_seed, seconds=args.fixture_seconds)
        header.update(banner=A.SAMPLE_BANNER, clips=[c["clip"] for c in sess.info.clips])
        return sess, header

    if args.source == "replay":
        if args.session is None:
            raise A.DemoError("--source replay needs --session PATH.jsonl")
        if args.record is not None:
            raise A.DemoError("--record cannot be used with --source replay (the session is already recorded)")
        return replay_session(args.session, realtime=args.realtime), header

    # ---- engine
    if args.live and (args.audio or args.audio_b):
        raise A.DemoError("--live takes the microphone as the borrower; do not give --audio / --audio-b")
    if browser and args.live:
        raise A.DemoError("--browser-input uses the page's microphone; do not give --live")
    if browser and args.record is not None:
        raise A.DemoError("--browser-input refuses --record: nothing from the microphone or an uploaded file may "
                          "be saved")
    if not args.live and not browser and args.audio is None:
        raise A.DemoError("--source engine needs --audio PATH (or --live, or --browser-input)")
    if args.checkpoint is None:
        raise A.DemoError("--source engine needs --checkpoint models/checkpoints/<run>/seed_<S>")
    if not args.checkpoint.is_dir() or not (args.checkpoint / "best.pt").is_file():
        raise A.DemoError(f"checkpoint not found: {args.checkpoint} must be a folder holding best.pt")
    paths = [p for p in (args.audio, args.audio_b) if p is not None]
    meta = args.metadata or root / "data" / "processed" / "metadata_labelled.csv"
    clips_in = _read_engine_clips(cfgs, paths, meta)  # a missing file or a non-matching pair is refused here
    if args.live:
        _check_live()
    A.preflight_engine(cfgs, root)  # a null safety/streaming value stops here, before the model is loaded
    loaded = A.load_checkpoint_model(args.checkpoint, cfgs)
    if not args.live:
        hub = None
        if browser:
            from vaani.demo.browser_input import BrowserInput  # here: browser_input imports this module

            hub = BrowserInput(cfgs, loaded.model, root, loaded.checkpoint_id, diagnostics=args.diagnostics,
                               model_input=args.model_input, notes=_engine_notes(args), warmup_voiced_s=_warmup_s(cfgs))
        sess = _engine_files_session(cfgs, loaded, root, clips_in, args) if paths else hub.idle
        sess.browser_input = hub
        # "engine" scenes reuse the checkpoint loaded here, on their own audio files
        sess.engine_factory = lambda files, pair: _engine_files_session(
            cfgs, loaded, root, _read_engine_clips(cfgs, list(files), meta), args)
        header.update(banner=None, clips=list(clips_in[0]), checkpoint_id=loaded.checkpoint_id)
        return sess, header

    window_s = float(cfgs["model"]["window"]["length_s"])
    ctx = A.ClipContext("a", A.SOURCE_ENGINE, loaded.checkpoint_id, names, covered, uncovered, window_s, None)
    info = SessionInfo("engine", None, [{"clip": "a", "sentence_id": None, "checkpoint_id": loaded.checkpoint_id}],
                       live=True, restartable=False, notes=_engine_notes(args), warmup_voiced_s=_warmup_s(cfgs))

    def producer(emit: Emit, stop: Callable[[], bool]) -> None:
        _run_live(cfgs, loaded.model, root, ctx, emit, stop, diagnostics=args.diagnostics,
                  model_input=args.model_input)

    header.update(banner=None, clips=["a"], checkpoint_id=loaded.checkpoint_id)
    return Session(info, producer), header


UNCALIBRATED_NOTE = ("Thresholds are provisional: chosen on validation joined calls of acted speech, not calibrated "
                     "on real calls.")
POPULATION_INPUT_NOTE = ("Model input: population statistics, as in training. The caller-baseline option is "
                         "implemented but not validated.")


def _engine_notes(args: argparse.Namespace) -> list[str]:
    notes = [UNCALIBRATED_NOTE]
    if getattr(args, "model_input", A.MODEL_INPUT_CALL) != A.MODEL_INPUT_CALL:
        notes.append(POPULATION_INPUT_NOTE)
    return notes


def _warmup_s(cfgs: Mapping[str, Any]) -> float | None:
    warm = (cfgs["model"].get("baselining") or {}).get("warmup_voiced_s")
    return float(warm) if isinstance(warm, (int, float)) else None


def replay_session(path: Path, *, realtime: bool) -> Session:
    """A session replaying a recorded session file (no model loaded)."""
    rec_header, updates = A.read_session(path)
    clips = sorted({u["clip"] for u in updates})
    info = SessionInfo("replay", A.banner_for(updates, "replay"),
                       [{"clip": c, "sentence_id": next(u["sentence_id"] for u in updates if u["clip"] == c),
                         "checkpoint_id": next(u["checkpoint_id"] for u in updates if u["clip"] == c)}
                        for c in clips],
                       notes=[f"replay of a recorded {rec_header.get('source_mode', '?')} session; no model loaded"])

    def producer(emit: Emit, stop: Callable[[], bool]) -> None:
        A.replay_updates(updates, emit, realtime=realtime, should_stop=stop)

    return Session(info, producer)


EngineClips = tuple[dict[str, tuple[Any, Any]], dict[str, str | None]]


def _read_engine_clips(cfgs: Mapping[str, Any], paths: Sequence[Path], metadata: Path) -> EngineClips:
    """({clip: (borrower, agent)}, {clip: sentence id}) for one or two audio files (decoded in
    memory); a missing file or a pair whose sentence ids differ is refused."""
    sr = (cfgs["data"].get("audio") or {}).get("sample_rate_hz")
    bch = (cfgs["streaming"].get("channels") or {}).get("borrower_channel")
    audio = {c: A.read_borrower_audio(p, sr, bch) for c, p in zip(("a", "b"), paths)}  # missing file -> refused
    sids: dict[str, str | None] = {}
    if paths:
        sids = {c: A.lookup_sentence_id(metadata, p) for c, p in zip(("a", "b"), paths)}
        if len(paths) == 2 and sids["a"] and sids["b"] and sids["a"] != sids["b"]:
            raise A.DemoError(f"--audio and --audio-b are not a matched-text pair (sentence ids {sids['a']} and "
                              f"{sids['b']})")
    return audio, sids


def _engine_files_session(cfgs: Mapping[str, Any], loaded: Any, root: Path, clips_in: EngineClips,
                          args: argparse.Namespace) -> Session:
    """The real engine on one or two decoded audio files (a new engine per clip and per run)."""
    audio, sids = clips_in
    names, covered, uncovered = A.state_coverage(cfgs["states_mapping"])
    sr = (cfgs["data"].get("audio") or {}).get("sample_rate_hz")
    window_s = float(cfgs["model"]["window"]["length_s"])
    clips = list(audio)
    ctxs = {c: A.ClipContext(c, A.SOURCE_ENGINE, loaded.checkpoint_id, names, covered, uncovered, window_s,
                             sids.get(c)) for c in clips}
    notes = _engine_notes(args)
    if len(clips) == 2 and not (sids.get("a") and sids.get("b")):
        notes.append("sentence id not found in the metadata table for at least one clip")
    info = SessionInfo("engine", None, [{"clip": c, "sentence_id": sids.get(c), "checkpoint_id": loaded.checkpoint_id}
                                        for c in clips], live=False, restartable=True, notes=notes,
                       warmup_voiced_s=_warmup_s(cfgs))

    def producer(emit: Emit, stop: Callable[[], bool]) -> None:
        errors: list[BaseException] = []

        def one(c: str) -> None:
            try:
                # a fresh engine (and call state) per clip, always on configs/safety.yaml
                eng = A.new_engine(cfgs, loaded.model, root, diagnostics=args.diagnostics,
                                   model_input=getattr(args, "model_input", A.MODEL_INPUT_CALL))
                b, ag = audio[c]
                A.run_engine_clip(eng, A.file_source(b, ag, sr), ctxs[c], emit, realtime=args.realtime,
                                  should_stop=stop)
            except BaseException as exc:  # noqa: BLE001 - re-raised in the producer thread below
                errors.append(exc)

        threads = [threading.Thread(target=one, args=(c,), daemon=True) for c in clips]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        if errors:
            raise errors[0]

    return Session(info, producer)


def _run_live(cfgs: Mapping[str, Any], model: Any, root: Path, ctx: A.ClipContext, emit: Emit,
              stop: Callable[[], bool], *, diagnostics: bool = True,
              model_input: str = A.MODEL_INPUT_CALL) -> None:
    import sounddevice

    from vaani.streaming.mic_runner import StreamSource

    eng = A.new_engine(cfgs, model, root, diagnostics=diagnostics, model_input=model_input)
    sr = eng.config.sample_rate_hz
    block = max(1, int(round(A.CHUNK_S * sr)))
    with sounddevice.InputStream(samplerate=sr, channels=1, dtype="float32", blocksize=block) as stream:
        A.run_engine_clip(eng, StreamSource(stream, block, None), ctx, emit, realtime=False, should_stop=stop)


def prepare(args: argparse.Namespace, root: Path) -> tuple[Session, DemoServer, bool] | None:
    """(session, bound server, startup_error) or None (exit code 2; the one-line reason is printed).

    With ``--error-page`` a source that cannot start becomes an :func:`error_session` (the page
    shows the one-line reason, with no path) instead of an exit; ``startup_error`` is then True."""
    scenes = scenes_file(root)
    try:
        session, header = build_session(args, root)
        if args.record is not None:
            path = A.session_path(args.record, root)
            session.set_recorder(lambda: A.SessionRecorder(path, header))
            print(f"recording to {path.name} (folder {A.SESSIONS_DIR.as_posix()} unless a folder was given)")
        server = make_server(args.port, session, root / "demo" / "web", scenes,
                             fixture_factory=fixture_factory(args, root), browser=session.browser_input,
                             configs_dir=args.configs_dir or root / "configs",
                             probe=bool(getattr(args, "safety_probe", False)))
        server.realtime = args.realtime
        return session, server, False
    except A.DemoError as exc:
        print(f"run_demo: {exc}", file=sys.stderr)
        if not args.error_page:
            return None
        msg = page_message(str(exc), [args.audio, args.audio_b, args.checkpoint, args.session, args.metadata,
                                      args.configs_dir, root])
        session = error_session(msg)
        try:
            return session, make_server(args.port, session, root / "demo" / "web", scenes), True
        except A.DemoError as exc2:
            print(f"run_demo: {exc2}", file=sys.stderr)
            return None


def main(argv: Sequence[str] | None = None, *, root: Path | None = None) -> int:
    """Exit codes: 0 stopped normally (Ctrl+C); 2 an input or setting is missing/invalid."""
    args = parse_args(argv)
    root = Path(root) if root is not None else Path(__file__).resolve().parents[3]
    default = apply_default_start(args, root)  # UI2: None when --source was given (nothing changes then)
    if default is not None:
        print(default.terminal_line(root))
    prepared = prepare(args, root)
    if prepared is None:
        return 2
    session, server, startup_error = prepared
    if default is not None and default.page_line() is not None and not startup_error:
        line = str(default.page_line())  # UI2b: the WavLM caching command holds no local path: as written
        session.info.start_note = line if default.page_raw else page_message(line, [args.configs_dir, root])
    scenes = server.scenes_path
    if scenes.name != "scenes.json":
        print(f"scenes: demo/{scenes.name}")
    url = f"http://{HOST}:{server.server_address[1]}/"
    banner = f" [{session.info.banner}]" if session.info.banner else ""
    if startup_error:
        print(f"VAANI-Safe demo: the source did not start; the page at {url} shows why (Ctrl+C to stop)")
    else:
        print(f"VAANI-Safe demo ({session.info.mode}){banner} on {url} (127.0.0.1 only; Ctrl+C to stop)")
    if default is not None:
        print(f"open this in a browser: {url}")
    if args.autostart:
        session.start()
    try:
        server.serve_forever(poll_interval=0.2)
    except KeyboardInterrupt:
        print("stopped")
    finally:
        if server.browser is not None:
            server.browser.shutdown()
        for s in server.all_sessions():
            s.stop()
        server.server_close()
        time.sleep(0)
    return 2 if startup_error else 0
