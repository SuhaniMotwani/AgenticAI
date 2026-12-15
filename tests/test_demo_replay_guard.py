"""D6 hardening: the replay check and the server's final guard for every source.

- A recorded session whose line pairs an fsm_state with an action that state's typed enum does not hold
  (HANDOFF + CONTINUE) is refused by ``read_session``; the message never names the action.
- ``Session._emit`` refuses such an update for EVERY source (fixture, replay, engine on files, --live,
  browser microphone, browser upload): the source is the real session builder, with only the model /
  audio parts replaced by a stand-in that emits SAMPLE fixture updates with one tampered line. The
  updates before it are sent, the tampered one and everything after it are not, and the session ends
  with the guard's error. Nothing loads a model or WavLM; configs/ are read only.
- A normal recorded session still replays unchanged.
Session files are written to temporary folders only.
"""

from __future__ import annotations

import http.client
import json
import struct
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

import numpy as np
import pytest
import yaml

from vaani.demo import adapter as A
from vaani.demo import browser_input as B
from vaani.demo import server as S

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "demo" / "web"
SM = yaml.safe_load((ROOT / "configs" / "states_mapping.yaml").read_text(encoding="utf-8"))
CFGS = A.read_configs(ROOT / "configs")  # read only
GOOD = list(A.fixture_updates(SM, duration_s=7))  # real FSM decisions on the SAMPLE fixture (5 updates)
BAD_AT = 2


def _tampered() -> list[dict[str, Any]]:
    ups = [dict(u) for u in GOOD]
    ups[BAD_AT] = dict(ups[BAD_AT], fsm_state="HANDOFF", action="CONTINUE")
    return ups


def _forbidden(u: dict[str, Any]) -> bool:
    return not A.action_allowed_in_state(u["fsm_state"], u["action"])


def _run(sess: S.Session) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    sess.start()
    sess.join(60)
    return sess.status(), sess.updates()


def _assert_guarded(status: dict[str, Any], updates: list[dict[str, Any]]) -> None:
    assert status["finished"] is True and status["error"] == S.GUARD_ERROR, status
    assert updates == GOOD[:BAD_AT], "the updates before the tampered one are sent, nothing from it on"
    assert not any(_forbidden(u) for u in updates)
    assert "CONTINUE" not in S.GUARD_ERROR


def _emit_all(emit: Callable[[dict[str, Any]], None]) -> None:
    for u in _tampered():
        emit(u)


@pytest.fixture
def stand_in_engine(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """No model, no WavLM, no audio decoding: the engine run emits the tampered SAMPLE updates."""
    monkeypatch.setattr(A, "preflight_engine", lambda cfgs, root: None)
    monkeypatch.setattr(A, "load_checkpoint_model",
                        lambda ck, cfgs: SimpleNamespace(model=None, checkpoint_id="test-ckpt"))
    monkeypatch.setattr(A, "new_engine", lambda *a, **k: None)
    monkeypatch.setattr(A, "run_engine_clip", lambda eng, src, ctx, emit, **k: _emit_all(emit))
    monkeypatch.setattr(S, "_read_engine_clips",
                        lambda cfgs, paths, meta: ({c: (np.zeros(1600, np.float32), None)
                                                    for c, _ in zip(("a", "b"), paths)}, {}))
    monkeypatch.setattr(S, "_check_live", lambda: None)
    monkeypatch.setattr(S, "_run_live", lambda cfgs, model, root, ctx, emit, stop, **k: _emit_all(emit))
    ck = tmp_path / "ckpt"  # TEST folder: an empty placeholder file, never a real checkpoint
    ck.mkdir()
    (ck / "best.pt").write_bytes(b"")
    return ck


# ============================================================================ 1. the replay check
def _record(path: Path, updates: list[dict[str, Any]]) -> Path:
    rec = A.SessionRecorder(path, {"source_mode": "engine"})  # TEST session in a temp folder
    for u in updates:
        rec.write(u)
    rec.close()
    return path


def test_a_tampered_replay_is_refused_without_naming_the_action(tmp_path: Path) -> None:
    path = _record(tmp_path / "tampered.jsonl", _tampered())
    with pytest.raises(A.DemoError) as exc:
        A.read_session(path)
    msg = str(exc.value)
    assert f"line {BAD_AT + 2}" in msg and A.REPLAY_ACTION_REFUSED in msg
    assert "CONTINUE" not in msg and "HANDOFF" not in msg
    with pytest.raises(A.DemoError):
        S.replay_session(path, realtime=False)
    with pytest.raises(A.DemoError, match="not replayed"):
        S.build_session(S.parse_args(["--source", "replay", "--session", str(path)]), ROOT)


@pytest.mark.parametrize("state,action", [("DISTRESS_LATCH", "CONTINUE"), ("DISTRESS_LATCH", "OFFER_RESTRUCTURING"),
                                          ("HANDOFF", "SLOW_EMPATHISE"), ("NORMAL", "HAND_OFF"),
                                          ("LATCHED", "HAND_OFF"), ("HANDOFF", None), ("HANDOFF", 3)])
def test_every_pair_outside_the_states_enum_is_refused(tmp_path: Path, state: Any, action: Any) -> None:
    ups = [dict(u) for u in GOOD]
    ups[0] = dict(ups[0], fsm_state=state, action=action)
    with pytest.raises(A.DemoError, match="not replayed"):
        A.read_session(_record(tmp_path / "s.jsonl", ups))


def test_a_normal_replay_still_plays_unchanged(tmp_path: Path) -> None:
    path = _record(tmp_path / "ok.jsonl", GOOD)
    assert A.read_session(path)[1] == GOOD
    status, updates = _run(S.replay_session(path, realtime=False))
    assert status["error"] is None and updates == GOOD


# ============================================================================ 2. the final guard, every source
def test_guard_fixture_source(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(A, "fixture_updates", lambda *a, **k: iter(_tampered()))
    sess = S.fixture_session(SM, pair=False, realtime=False, seed=0, seconds=7)
    written: list[dict[str, Any]] = []
    sess.set_recorder(lambda: SimpleNamespace(write=written.append, close=lambda: None))  # in memory
    _assert_guarded(*_run(sess))
    assert written == GOOD[:BAD_AT], "the tampered update is not recorded either"


def test_guard_replay_source(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    # read_session's own check is bypassed here, to show the server guard holds on its own
    monkeypatch.setattr(A, "read_session", lambda p: ({"format": A.SESSION_FORMAT}, _tampered()))
    _assert_guarded(*_run(S.replay_session(tmp_path / "any.jsonl", realtime=False)))


def test_guard_engine_on_audio_files(stand_in_engine: Path) -> None:
    args = S.parse_args(["--source", "engine", "--audio", "clip_a.wav", "--checkpoint", str(stand_in_engine),
                         "--no-realtime"])
    sess, _ = S.build_session(args, ROOT)
    _assert_guarded(*_run(sess))


def test_guard_live_microphone(stand_in_engine: Path) -> None:
    args = S.parse_args(["--source", "engine", "--live", "--checkpoint", str(stand_in_engine)])
    sess, _ = S.build_session(args, ROOT)
    assert sess.info.live is True
    _assert_guarded(*_run(sess))


def _wav(seconds: float, sr: int = 16000) -> bytes:
    pcm = (np.sin(np.arange(int(seconds * sr)) * 0.05) * 8000).astype("<i2").tobytes()
    fmt = struct.pack("<HHIIHH", 1, 1, sr, sr * 2, 2, 16)
    body = b"WAVE" + b"fmt " + struct.pack("<I", len(fmt)) + fmt + b"data" + struct.pack("<I", len(pcm)) + pcm
    return b"RIFF" + struct.pack("<I", len(body)) + body


@pytest.mark.parametrize("kind", ["microphone", "upload"])
def test_guard_browser_input(stand_in_engine: Path, kind: str) -> None:
    hub = B.BrowserInput(CFGS, None, ROOT, "test-ckpt", diagnostics=False, model_input="population", notes=[],
                         warmup_voiced_s=None, new_engine=lambda *a, **k: None)
    try:
        sess = hub.start_mic() if kind == "microphone" else hub.upload(_wav(0.2))[0]
        sess.join(60)
        _assert_guarded(sess.status(), sess.updates())
    finally:
        hub.shutdown()


def test_guard_through_the_server_sends_an_error_and_never_the_update(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(A, "fixture_updates", lambda *a, **k: iter(_tampered()))
    srv = S.make_server(0, S.fixture_session(SM, pair=False, realtime=False, seed=0, seconds=7), WEB,
                        ROOT / "demo" / "no-scenes.json")
    threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()
    try:
        c = http.client.HTTPConnection("127.0.0.1", srv.server_address[1], timeout=60)
        c.request("GET", "/events")
        r = c.getresponse()
        events: list[tuple[str, Any]] = []
        name = data = None
        for raw in r:
            line = raw.decode("utf-8").rstrip("\n")
            if line.startswith("event: "):
                name = line[7:]
            elif line.startswith("data: "):
                data = line[6:]
            elif line == "" and name:
                events.append((name, json.loads(data or "null")))
                if name == "end":
                    break
                name = data = None
        c.close()
    finally:
        srv.shutdown()
        srv.server_close()
    ups = [d for n, d in events if n == "update"]
    assert ups == GOOD[:BAD_AT] and not any(_forbidden(u) for u in ups)
    assert ("error", {"error": S.GUARD_ERROR}) in events and events[-1][0] == "end"


def test_a_restart_clears_the_guard_for_a_clean_run(monkeypatch: pytest.MonkeyPatch) -> None:
    streams = [_tampered(), [dict(u) for u in GOOD]]
    monkeypatch.setattr(A, "fixture_updates", lambda *a, **k: iter(streams.pop(0)))
    sess = S.fixture_session(SM, pair=False, realtime=False, seed=0, seconds=7)
    _assert_guarded(*_run(sess))
    assert sess.restart() is True
    sess.join(60)
    assert sess.status()["error"] is None and sess.updates() == GOOD
