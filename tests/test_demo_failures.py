"""Demo failure handling (D4 step 5). SYNTHETIC inputs only; nothing is written into the repository.

Each failure must give a plain one-line message (on the page with ``--error-page``, and on the
console), never a stack trace, never a local path on the page, and never a state or action that
the safety layer did not compute (an error session has no update at all).

Covered: missing audio file, corrupt audio, missing checkpoint, unreadable checkpoint, microphone
absent, WavLM not in the local Hugging Face cache with HF_HUB_OFFLINE=1 (fresh process, empty
cache), server restart mid-call, client reconnect mid-call, the page's connection-lost note.
"""

from __future__ import annotations

import argparse
import builtins
import http.client
import json
import os
import re
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import pytest
import soundfile

from vaani.demo import adapter as A
from vaani.demo import server as S

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "demo" / "web"
STATES = ("NORMAL", "CAUTION", "DISTRESS_LATCH", "HANDOFF")
ACTIONS = ("CONTINUE", "SLOW_EMPATHISE", "OFFER_RESTRUCTURING", "HAND_OFF")


# ============================================================================ helpers
def _get(port: int, path: str) -> tuple[int, bytes]:
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    c.request("GET", path)
    r = c.getresponse()
    body = r.read()
    c.close()
    return r.status, body


def _stream(port: int, path: str = "/events", timeout: float = 30) -> Iterator[tuple[str, str]]:
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    c.request("GET", path)
    r = c.getresponse()
    assert r.status == 200
    name = data = None
    try:
        for raw in r:
            line = raw.decode("utf-8").rstrip("\n")
            if line.startswith("event: "):
                name = line[7:]
            elif line.startswith("data: "):
                data = line[6:]
            elif line == "" and name:
                yield name, data or ""
                if name == "end":
                    return
                name = data = None
    finally:
        c.close()


def _events(port: int, path: str = "/events") -> list[tuple[str, str]]:
    return list(_stream(port, path))


@pytest.fixture
def serving() -> Iterator[Any]:
    servers: list[S.DemoServer] = []

    def start(server: S.DemoServer) -> int:
        threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()
        servers.append(server)
        return server.server_address[1]

    yield start
    for srv in servers:
        for s in srv.all_sessions():
            s.stop()
        srv.shutdown()
        srv.server_close()


def _wav(path: Path, seconds: float = 4.0, sr: int = 16000) -> Path:
    t = np.arange(int(seconds * sr)) / sr
    soundfile.write(str(path), (0.1 * np.sin(2 * np.pi * 150 * t)).astype(np.float32), sr)
    return path


def _ckpt_dir(tmp_path: Path, content: bytes | None = b"not a checkpoint") -> Path:
    d = tmp_path / "ckpts" / "run_t" / "seed_1"
    d.mkdir(parents=True)
    if content is not None:
        (d / "best.pt").write_bytes(content)
    return d


def assert_plain_error_page(port: int, tmp_path: Path, must_contain: str) -> str:
    """The error session: plain one-line message, no path, no stack trace, no state, no action."""
    st = json.loads(_get(port, "/status")[1])
    events = _events(port)
    names = [n for n, _ in events]
    assert names[0] == "meta" and names[-1] == "end" and "update" not in names, names
    err = json.loads(dict(events)["error"])["error"]
    assert must_contain in err, err
    st = json.loads(_get(port, "/status")[1])
    assert st["mode"] == "error" and st["n_updates"] == 0 and st["error"] == err and st["sample"] is False
    for text in (err, json.dumps(st)):
        assert "\n" not in err and "Traceback" not in text and 'File "' not in text
        assert str(tmp_path) not in text and tmp_path.name not in text and str(ROOT) not in text
        assert not re.search(r"[A-Za-z]:\\\\|[A-Za-z]:/", text), text
        assert not any(re.search(rf"\b{w}\b", err) for w in (*STATES, *ACTIONS))
    code, body = _get(port, "/")
    # the page is still served: the built page under the repository root, the built-in
    # placeholder (which also prints the error event) under a temporary root
    assert code == 200 and body.startswith(b"<!doctype html>") and b"VAANI-Safe" in body
    return err


def _prepare(argv: list[str], root: Path) -> tuple[S.Session, S.DemoServer, bool]:
    """``root``: tmp_path (nothing of the repository is needed) or ROOT (read only, no --record)."""
    args = S.parse_args([*argv, "--port", "0", "--error-page", "--configs-dir", str(ROOT / "configs")])
    got = S.prepare(args, root)
    assert got is not None
    return got


# ============================================================================ startup failures -> page
def test_missing_audio_file_shows_a_plain_message_on_the_page(tmp_path: Path, serving: Any,
                                                              capsys: pytest.CaptureFixture[str]) -> None:
    ck = _ckpt_dir(tmp_path)
    sess, srv, startup_error = _prepare(["--source", "engine", "--audio", str(tmp_path / "gone.wav"),
                                         "--checkpoint", str(ck)], tmp_path)
    assert startup_error and capsys.readouterr().err.count("\n") == 1
    err = assert_plain_error_page(serving(srv), tmp_path, "audio file not found: gone.wav")
    assert err == "audio file not found: gone.wav"


def test_corrupt_audio_shows_a_plain_message_on_the_page(tmp_path: Path, serving: Any) -> None:
    bad = tmp_path / "call.wav"
    bad.write_bytes(b"RIFF\x00\x00\x00\x00WAVEnot really audio")
    _, srv, _ = _prepare(["--source", "engine", "--audio", str(bad), "--checkpoint", str(_ckpt_dir(tmp_path))],
                         tmp_path)
    err = assert_plain_error_page(serving(srv), tmp_path, "cannot decode call.wav")


def test_missing_checkpoint_shows_a_plain_message_on_the_page(tmp_path: Path, serving: Any) -> None:
    wav = _wav(tmp_path / "call.wav")
    _, srv, _ = _prepare(["--source", "engine", "--audio", str(wav), "--checkpoint", str(tmp_path / "nope")],
                         tmp_path)
    assert_plain_error_page(serving(srv), tmp_path, "checkpoint not found: nope")


def test_unreadable_checkpoint_shows_a_plain_message_on_the_page(tmp_path: Path, serving: Any) -> None:
    wav = _wav(tmp_path / "call.wav")
    _, srv, _ = _prepare(["--source", "engine", "--audio", str(wav), "--checkpoint", str(_ckpt_dir(tmp_path))],
                         ROOT)
    # the live configs start the engine, so the fake best.pt is reached (or the engine refuses first,
    # e.g. without the population statistics file)
    port = serving(srv)
    err = json.loads(dict(_events(port))["error"])["error"]
    assert "best.pt" in err or "refused to start" in err, err
    assert_plain_error_page(port, tmp_path, "")


def test_microphone_absent_shows_a_plain_message_on_the_page(tmp_path: Path, serving: Any,
                                                             monkeypatch: pytest.MonkeyPatch) -> None:
    real_import = builtins.__import__

    def fake_import(name: str, *a: Any, **k: Any) -> Any:
        if name == "sounddevice":
            raise ImportError("no PortAudio")
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    monkeypatch.delitem(sys.modules, "sounddevice", raising=False)
    _, srv, _ = _prepare(["--source", "engine", "--live", "--checkpoint", str(_ckpt_dir(tmp_path))], tmp_path)
    assert_plain_error_page(serving(srv), tmp_path, "--live: microphone unavailable (ImportError)")


def test_without_error_page_a_startup_failure_still_exits_2_with_one_line(tmp_path: Path,
                                                                          capsys: pytest.CaptureFixture[str]) -> None:
    code = S.main(["--source", "engine", "--audio", str(tmp_path / "gone.wav"), "--checkpoint",
                   str(_ckpt_dir(tmp_path)), "--port", "0", "--configs-dir", str(ROOT / "configs")], root=tmp_path)
    err = capsys.readouterr().err
    assert code == 2 and err.count("\n") == 1 and "audio file not found" in err and "Traceback" not in err


def test_page_message_hides_every_path(tmp_path: Path) -> None:
    p = tmp_path / "a folder (2)" / "call.wav"
    assert S.page_message(f"audio file not found: {p}", [p]) == "audio file not found: call.wav"
    hidden = S.page_message("cannot read C:\\x y\\z.pt here", [])
    assert "C:\\" not in hidden and "z.pt" not in hidden and "(path hidden)" in hidden and hidden.startswith("cannot read")
    assert "/home/" not in S.page_message("bad /home/u/a.wav", [])
    assert S.page_message("plain message", []) == "plain message"


# ============================================================================ offline mode (fresh process)
OFFLINE_CHILD = r"""
import json, sys, threading, http.client
from pathlib import Path
root, ck, wav = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
sys.path.insert(0, str(root / "src"))
import socket
real = socket.socket.connect
def connect(self, address):
    if not (isinstance(address, tuple) and address[0] in ("127.0.0.1", "localhost")):
        raise OSError("outbound connection refused by the test")
    return real(self, address)
socket.socket.connect = connect
from vaani.demo import server as S
args = S.parse_args(["--source", "engine", "--audio", wav, "--checkpoint", ck, "--port", "0", "--error-page",
                     "--configs-dir", str(root / "configs")])
sess, srv, err = S.prepare(args, root)  # the repository root, read only (no --record)
threading.Thread(target=srv.serve_forever, daemon=True).start()
c = http.client.HTTPConnection("127.0.0.1", srv.server_address[1], timeout=60)
c.request("GET", "/events")
body = c.getresponse().read().decode()
print(json.dumps({"startup_error": err, "body": body}))
"""


def test_offline_mode_with_an_empty_wavlm_cache_is_a_plain_page_message(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    import yaml

    from vaani.models.fusion import FusionConfig, FusionModel
    from vaani.streaming.checkpoint import CHECKPOINT_FORMAT

    model_cfg = yaml.safe_load((ROOT / "configs" / "model.yaml").read_text(encoding="utf-8"))
    ck = _ckpt_dir(tmp_path, None)
    torch.save({"format": CHECKPOINT_FORMAT, "finished": True, "ablation": {"branches": "both"}, "best_epoch": 1,
                "model": {"fusion": FusionModel(FusionConfig.from_model_yaml(model_cfg)).state_dict(), "wavlm": {}}},
               ck / "best.pt")
    wav = _wav(tmp_path / "call.wav")
    empty = tmp_path / "empty_hf_cache"
    empty.mkdir()
    env = {k: v for k, v in os.environ.items() if not k.startswith(("HF_", "TRANSFORMERS_"))}
    env.update(HF_HOME=str(empty), HF_HUB_CACHE=str(empty / "hub"), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    child = tmp_path / "child.py"
    child.write_text(OFFLINE_CHILD, encoding="utf-8")
    r = subprocess.run([sys.executable, str(child), str(ROOT), str(ck), str(wav)], capture_output=True, text=True,
                       timeout=300, env=env, cwd=tmp_path)
    assert r.returncode == 0, r.stderr[-2000:]
    out = json.loads(r.stdout.strip().splitlines()[-1])
    if "refused to start" in out["body"]:
        pytest.skip("the live configs do not start the engine here (population statistics not available)")
    assert out["startup_error"] is True
    assert "not in the local Hugging Face cache" in out["body"] and "nothing is ever downloaded" in out["body"]
    assert "event: update" not in out["body"] and "Traceback" not in out["body"]
    assert str(tmp_path) not in out["body"] and "Traceback" not in r.stderr


# ============================================================================ during a call
def _slow_session(n: int = 8, gap_s: float = 0.25) -> S.Session:
    """SAMPLE fixture updates, paced by a small sleep (stands in for a call in real time)."""
    from vaani.demo.server import fixture_session
    import yaml

    sm = yaml.safe_load((ROOT / "configs" / "states_mapping.yaml").read_text(encoding="utf-8"))
    ups = list(A.fixture_updates(sm, duration_s=3 + n - 1))
    sess = fixture_session(sm, pair=False, realtime=False, seed=0, seconds=3 + n - 1)

    def producer(emit: Any, stop: Any) -> None:
        for u in ups:
            if stop():
                return
            time.sleep(gap_s)
            emit(dict(u))

    sess._producer = producer  # test only: same session, slower pacing
    return sess


def test_client_reconnect_mid_call_gets_the_whole_call_from_its_start(serving: Any) -> None:
    sess = _slow_session()
    port = serving(S.make_server(0, sess, WEB, ROOT / "demo" / "no-scenes.json"))
    first = _stream(port)
    got1 = []
    for name, data in first:
        if name == "update":
            got1.append(json.loads(data))
            if len(got1) == 3:
                break
    first.close()  # the page went away mid-call (tab closed, network blip)
    events = _events(port)  # ...and connects again
    names = [n for n, _ in events]
    ups = [json.loads(d) for n, d in events if n == "update"]
    assert names[0] == "meta" and names[-1] == "end" and "error" not in names
    assert ups[:3] == got1 and [u["index"] for u in ups] == list(range(len(ups))) == list(range(8))
    assert ups == sess.updates()


def test_server_restart_mid_call_starts_a_fresh_session_and_never_replays_stale_state(serving: Any) -> None:
    probe = socket.socket()
    probe.bind(("127.0.0.1", 0))
    port = probe.getsockname()[1]
    probe.close()
    s1 = _slow_session()
    srv1 = S.make_server(port, s1, WEB, ROOT / "demo" / "no-scenes.json")
    threading.Thread(target=srv1.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()
    seen = []
    stream = _stream(port)
    for name, data in stream:
        if name == "update":
            seen.append(json.loads(data))
            if len(seen) == 2:
                break
    # the server process stops mid-call (crash / Ctrl+C) ...
    s1.stop()
    srv1.shutdown()
    srv1.server_close()
    with pytest.raises((http.client.HTTPException, OSError, StopIteration)):
        for _ in range(100):
            next(stream)
    # ... and is started again on the same port: the page's retry gets a NEW session from its start
    s2 = _slow_session()
    try:
        srv2 = S.make_server(port, s2, WEB, ROOT / "demo" / "no-scenes.json")
    except A.DemoError:
        pytest.skip("this OS keeps the closed port in TIME_WAIT (the demo laptop, Windows, rebinds at once)")
    port2 = serving(srv2)
    events = _events(port2)
    names = [n for n, _ in events]
    ups = [json.loads(d) for n, d in events if n == "update"]
    assert names[0] == "meta" and json.loads(events[0][1])["n_updates"] == 0  # nothing carried over
    assert [u["index"] for u in ups] == list(range(8)) and ups[:2] == seen


def test_page_says_when_the_connection_is_lost_and_resets_on_a_new_session() -> None:
    app = (WEB / "app.js").read_text(encoding="utf-8")
    assert 'if (state === "retrying") renderEnd(CONN_LOST);' in app
    assert "connection to the demo server lost: the screen shows the last update received" in app
    assert "meta: onNewSession" in app and "restart: onNewSession" in app  # a reconnect starts the page over
    assert "reset(store, meta);" in app


def test_parse_args_has_error_page_flag() -> None:
    assert isinstance(S.parse_args(["--source", "fixture"]), argparse.Namespace)
    assert S.parse_args(["--source", "fixture"]).error_page is False
    assert S.parse_args(["--source", "fixture", "--error-page"]).error_page is True


def test_local_scenes_file_is_preferred_and_scenes_json_is_untouched(tmp_path: Path) -> None:
    (tmp_path / "demo").mkdir()
    committed = tmp_path / "demo" / "scenes.json"
    committed.write_text('{"format": "vaani-demo-scenes-v1", "audio_root": "", "scenes": []}', encoding="utf-8")
    assert S.scenes_file(tmp_path) == committed
    local = tmp_path / "demo" / "scenes.local.json"
    local.write_text('{"format": "vaani-demo-scenes-v1", "audio_root": "", "scenes": []}', encoding="utf-8")
    assert S.scenes_file(tmp_path) == local
    gi = (ROOT / ".gitignore").read_text(encoding="utf-8")
    assert "demo/*.local.json" in gi and "demo/calls/**" in gi
