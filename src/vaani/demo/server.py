"""Local demo server: stdlib HTTP on 127.0.0.1 only, server-sent events of engine updates.

Routes:
    GET  /            demo/web/index.html (a built-in placeholder page if the frontend is not built)
    GET  /<file>      static files from demo/web/ (nothing outside that folder is ever served)
    GET  /events      text/event-stream: "meta", then every "update" of the session so far and
                      as it arrives, then "end" (or "error"). Starts the session on first connect.
    GET  /status      JSON: mode, banner ("SAMPLE DATA" for sample data), counts, limits
    GET  /scenes      demo/scenes.json if present, else {"scenes": []}
    POST /restart     start the session again (new engine instances; not for --live)

``?source=fixture`` on /events, /status and /restart selects a SAMPLE DATA fixture session
instead of the server's own session (``&pair=1`` for the two-clip fixture), whatever --source
the server was started with, so the page can be built without a checkpoint. It is created on
first use; when the server itself runs --source fixture with the same pair setting, that session
is used.

Bound to 127.0.0.1 only (there is no host option). The server makes no outbound network call.
Run it with scripts/run_demo.py (``main`` below).
"""

from __future__ import annotations

import argparse
import errno
import json
import socket
import sys
import threading
import time
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence
from urllib.parse import parse_qs, unquote, urlsplit

from vaani.demo import adapter as A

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

    mode: str  # "engine" | "replay" | "fixture"
    banner: str | None
    clips: list[dict[str, Any]] = field(default_factory=list)  # [{"clip", "sentence_id", "checkpoint_id"}]
    live: bool = False
    restartable: bool = True
    notes: list[str] = field(default_factory=list)
    # voiced seconds of the within-call baseline warm-up (model.yaml baselining.warmup_voiced_s;
    # the fixture's SAMPLE value); None when not known (replay). Display text only.
    warmup_voiced_s: float | None = None


class Session:
    """Runs one producer in a thread and keeps every update for late subscribers (thread-safe)."""

    def __init__(self, info: SessionInfo, producer: Producer, recorder_factory: Callable[[], Any] | None = None) -> None:
        self.info = info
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

    def set_recorder(self, factory: Callable[[], Any]) -> None:
        """Record the session (one file per session, so a recorded session cannot be restarted)."""
        self._recorder_factory = factory
        self.info.restartable = False

    # ---- producer side
    def _emit(self, update: dict[str, Any], recorder: Any) -> None:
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
            return {
                "schema": A.SCHEMA, "mode": self.info.mode, "banner": self.info.banner,
                "sample": self.info.banner == A.SAMPLE_BANNER, "live": self.info.live,
                "started": self._started, "finished": self._finished, "error": self._error,
                "n_updates": len(self._updates), "clips": self.info.clips, "restartable": self.info.restartable,
                "notes": self.info.notes, "limits": list(A.LIMITS), "warmup_voiced_s": self.info.warmup_voiced_s,
            }

    def updates(self) -> list[dict[str, Any]]:
        with self._cond:
            return list(self._updates)


# ============================================================================ HTTP
_PLACEHOLDER = """<!doctype html><html lang="en"><head><meta charset="utf-8"><title>VAANI-Safe demo</title>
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
                 fixture_factory: Callable[[bool], Session] | None = None) -> None:
        if host != HOST:
            raise ValueError(f"the demo server binds to {HOST} only")
        self.session = session
        self.web_dir = Path(web_dir).resolve()
        self.scenes_path = Path(scenes_path)
        self._fixture_factory = fixture_factory
        self._fixtures: dict[bool, Session] = {}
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

    def all_sessions(self) -> list[Session]:
        with self._fixtures_lock:
            extra = [s for s in self._fixtures.values() if s is not self.session]
        return [self.session, *extra]


class _Handler(BaseHTTPRequestHandler):
    server: DemoServer
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002 - quiet console (no paths, no ids)
        return

    # ---- helpers
    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, code: int, obj: Any) -> None:
        self._send(code, json.dumps(obj, ensure_ascii=True, allow_nan=False).encode("ascii"), "application/json")

    # ---- routes
    def do_HEAD(self) -> None:  # noqa: N802
        self.do_GET()

    def _session(self) -> Session | None:
        """The server's session, or the SAMPLE fixture session for ``?source=fixture``."""
        q = parse_qs(urlsplit(self.path).query)
        if q.get("source", [""])[-1] != "fixture":
            return self.server.session
        return self.server.fixture_session(q.get("pair", [""])[-1] in ("1", "true"))

    def do_GET(self) -> None:  # noqa: N802
        path = urlsplit(self.path).path
        if path in ("/events", "/status"):
            session = self._session()
            if session is None:
                return self._json(404, {"error": "the fixture source is not available on this server"})
            return self._events(session) if path == "/events" else self._json(200, session.status())
        if path == "/scenes":
            return self._scenes()
        return self._static(path)

    def do_POST(self) -> None:  # noqa: N802
        if urlsplit(self.path).path != "/restart":
            return self._json(404, {"error": "not found"})
        session = self._session()
        if session is None:
            return self._json(404, {"error": "the fixture source is not available on this server"})
        ok = session.restart()
        return self._json(200 if ok else 409, {"restarted": ok})

    def _scenes(self) -> None:
        p = self.server.scenes_path
        if not p.is_file():
            return self._json(200, {"scenes": []})
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return self._json(500, {"error": "demo/scenes.json is not valid JSON"})
        return self._json(200, data)

    def _static(self, path: str) -> None:
        root = self.server.web_dir
        rel = unquote(path).lstrip("/") or "index.html"
        target = (root / rel).resolve()
        if root not in target.parents:
            return self._json(404, {"error": "not found"})
        if target.is_file():
            ctype = _TYPES.get(target.suffix.lower(), "application/octet-stream")
            return self._send(200, target.read_bytes(), ctype)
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
                fixture_factory: Callable[[bool], Session] | None = None) -> DemoServer:
    """Bind on 127.0.0.1:port, or raise DemoError naming the next free port."""
    try:
        return DemoServer(port, session, web_dir, scenes_path, fixture_factory=fixture_factory)
    except OSError as exc:
        if exc.errno in (errno.EADDRINUSE, getattr(errno, "WSAEADDRINUSE", -1), errno.EACCES) or "in use" in str(exc):
            nxt = next_free_port(port)
            hint = f"; the next free port is {nxt} (rerun with --port {nxt})" if nxt else ""
            raise A.DemoError(f"port {port} on {HOST} is busy{hint}") from exc
        raise


# ============================================================================ command line
def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(prog="run_demo.py", description="VAANI-Safe local demo server (127.0.0.1 only).")
    ap.add_argument("--source", required=True, choices=("engine", "replay", "fixture"))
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
    ap.add_argument("--metadata", type=Path, help="metadata table for sentence ids (default "
                    "data/processed/metadata_labelled.csv)")
    ap.add_argument("--fixture-seed", type=int, default=0)
    ap.add_argument("--fixture-seconds", type=float, default=45.0)
    ap.add_argument("--fixture-pair", action="store_true", help="fixture: two SAMPLE clips side by side")
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--autostart", action="store_true", help="start the session now, not on the first page connect")
    ap.add_argument("--configs-dir", type=Path, help=argparse.SUPPRESS)
    return ap.parse_args(argv)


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
    if args.source != "engine" and (args.audio or args.audio_b or args.checkpoint or args.live):
        raise A.DemoError("--audio, --audio-b, --checkpoint and --live belong to --source engine")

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
        rec_header, updates = A.read_session(args.session)
        clips = sorted({u["clip"] for u in updates})
        info = SessionInfo("replay", A.banner_for(updates, "replay"),
                           [{"clip": c, "sentence_id": next(u["sentence_id"] for u in updates if u["clip"] == c),
                             "checkpoint_id": next(u["checkpoint_id"] for u in updates if u["clip"] == c)}
                            for c in clips],
                           notes=[f"replay of a recorded {rec_header.get('source_mode', '?')} session; no model loaded"])

        def producer(emit: Emit, stop: Callable[[], bool]) -> None:
            A.replay_updates(updates, emit, realtime=args.realtime, should_stop=stop)

        return Session(info, producer), header

    # ---- engine
    if args.live and (args.audio or args.audio_b):
        raise A.DemoError("--live takes the microphone as the borrower; do not give --audio / --audio-b")
    if not args.live and args.audio is None:
        raise A.DemoError("--source engine needs --audio PATH (or --live)")
    if args.checkpoint is None:
        raise A.DemoError("--source engine needs --checkpoint models/checkpoints/<run>/seed_<S>")
    if not args.checkpoint.is_dir() or not (args.checkpoint / "best.pt").is_file():
        raise A.DemoError(f"checkpoint not found: {args.checkpoint} must be a folder holding best.pt")
    sr = (cfgs["data"].get("audio") or {}).get("sample_rate_hz")
    bch = (cfgs["streaming"].get("channels") or {}).get("borrower_channel")
    paths = [p for p in (args.audio, args.audio_b) if p is not None]
    audio = {c: A.read_borrower_audio(p, sr, bch) for c, p in zip(("a", "b"), paths)}  # missing file -> refused
    sids: dict[str, str | None] = {}
    if paths:
        meta = args.metadata or root / "data" / "processed" / "metadata_labelled.csv"
        sids = {c: A.lookup_sentence_id(meta, p) for c, p in zip(("a", "b"), paths)}
        if len(paths) == 2 and sids["a"] and sids["b"] and sids["a"] != sids["b"]:
            raise A.DemoError(f"--audio and --audio-b are not a matched-text pair (sentence ids {sids['a']} and "
                              f"{sids['b']})")
    if args.live:
        _check_live()
    A.preflight_engine(cfgs, root)  # a null safety/streaming value stops here, before the model is loaded
    loaded = A.load_checkpoint_model(args.checkpoint, cfgs)
    window_s = float(cfgs["model"]["window"]["length_s"])
    clips = ["a"] if args.live else list(audio)
    ctxs = {c: A.ClipContext(c, A.SOURCE_ENGINE, loaded.checkpoint_id, names, covered, uncovered, window_s,
                             sids.get(c)) for c in clips}
    notes = ["distress probability is UNCALIBRATED (no validation calibration yet, P4.8)"]
    if len(paths) == 2 and not (sids.get("a") and sids.get("b")):
        notes.append("sentence id not found in the metadata table for at least one clip")
    warm = (cfgs["model"].get("baselining") or {}).get("warmup_voiced_s")
    info = SessionInfo("engine", None, [{"clip": c, "sentence_id": sids.get(c), "checkpoint_id": loaded.checkpoint_id}
                                        for c in clips], live=args.live, restartable=not args.live, notes=notes,
                       warmup_voiced_s=float(warm) if isinstance(warm, (int, float)) else None)

    def producer(emit: Emit, stop: Callable[[], bool]) -> None:
        if args.live:
            _run_live(cfgs, loaded.model, root, ctxs["a"], emit, stop, diagnostics=args.diagnostics)
            return
        errors: list[BaseException] = []

        def one(c: str) -> None:
            try:
                # a fresh engine (and call state) per clip, always on configs/safety.yaml
                eng = A.new_engine(cfgs, loaded.model, root, diagnostics=args.diagnostics)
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

    header.update(banner=None, clips=clips, checkpoint_id=loaded.checkpoint_id)
    return Session(info, producer), header


def _run_live(cfgs: Mapping[str, Any], model: Any, root: Path, ctx: A.ClipContext, emit: Emit,
              stop: Callable[[], bool], *, diagnostics: bool = True) -> None:
    import sounddevice

    from vaani.streaming.mic_runner import StreamSource

    eng = A.new_engine(cfgs, model, root, diagnostics=diagnostics)
    sr = eng.config.sample_rate_hz
    block = max(1, int(round(A.CHUNK_S * sr)))
    with sounddevice.InputStream(samplerate=sr, channels=1, dtype="float32", blocksize=block) as stream:
        A.run_engine_clip(eng, StreamSource(stream, block, None), ctx, emit, realtime=False, should_stop=stop)


def main(argv: Sequence[str] | None = None, *, root: Path | None = None) -> int:
    """Exit codes: 0 stopped normally (Ctrl+C); 2 an input or setting is missing/invalid."""
    args = parse_args(argv)
    root = Path(root) if root is not None else Path(__file__).resolve().parents[3]
    try:
        session, header = build_session(args, root)
        if args.record is not None:
            path = A.session_path(args.record, root)
            session.set_recorder(lambda: A.SessionRecorder(path, header))
            print(f"recording to {path.name} (folder {A.SESSIONS_DIR.as_posix()} unless a folder was given)")
        server = make_server(args.port, session, root / "demo" / "web", root / "demo" / "scenes.json",
                             fixture_factory=fixture_factory(args, root))
    except A.DemoError as exc:
        print(f"run_demo: {exc}", file=sys.stderr)
        return 2
    url = f"http://{HOST}:{server.server_address[1]}/"
    banner = f" [{session.info.banner}]" if session.info.banner else ""
    print(f"VAANI-Safe demo ({session.info.mode}){banner} on {url} (127.0.0.1 only; Ctrl+C to stop)")
    if args.autostart:
        session.start()
    try:
        server.serve_forever(poll_interval=0.2)
    except KeyboardInterrupt:
        print("stopped")
    finally:
        for s in server.all_sessions():
            s.stop()
        server.server_close()
        time.sleep(0)
    return 0
