"""D5: agent guidance, browser microphone, "Try it yourself" and WAV upload for the demo.

Python: demo/agent_guidance.json (exact lines, keys = the safety layer's action sets + SAFE_BRANCH),
the /guidance route, WAV decoding and chunk checks (bytes built in memory; nothing is written),
the browser-input hub end to end through the local server on a TEST engine (16 kHz, fake model
and features, TEST safety values; configs/ are read only): start / chunk / stop with the final
partial window, one session at a time, limits, same-origin + token refusals, --record refused,
no file written. Node (skipped without node): the guidance display rules (nothing for an action
that was not computed; no escalation line after a latch, checked with the engine's own action sets
and the SAMPLE fixture's real FSM), the live texts and helpers, and the downsampler.
"""

from __future__ import annotations

import ast
import builtins
import hashlib
import http.client
import io
import json
import shutil
import socket
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from vaani.demo import adapter as A
from vaani.demo import browser_input as B
from vaani.demo import server as S
from vaani.features.baseline import BaselineConfig, PopulationStats
from vaani.safety.actions import ACTIONS_BY_STATE, ESCALATION_CLASS, POST_LATCH_STATES
from vaani.streaming.aggregation import TurnConfig
from vaani.streaming.engine import StreamingConfig, StreamingEngine
from vaani.streaming.scoring import Scores

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
WEB = ROOT / "demo" / "web"
SAFETY_DIR = SRC / "vaani" / "safety"
CFGS = A.read_configs(ROOT / "configs")  # read only
SM = yaml.safe_load((ROOT / "configs" / "states_mapping.yaml").read_text(encoding="utf-8"))
NAMES, _, _ = A.state_coverage(SM)
SR = 16000
GUIDANCE = {  # D5 task text, verbatim
    "CONTINUE": "No concern detected. Continue the conversation normally.",
    "SLOW_EMPATHISE": "Slow your pace and soften your tone. Acknowledge the borrower's situation. Pause before the "
                      "next question. Do not press for payment.",
    "OFFER_RESTRUCTURING": "The borrower sounds stressed. You may offer to discuss a repayment plan or restructuring "
                           "option. Do not press for an immediate payment.",
    "HAND_OFF": "Distress detected. Stop the collection conversation and transfer to a human specialist now.",
    "SAFE_BRANCH": "Audio quality is low or the system is unsure. It keeps the last state and recommends nothing "
                   "stronger.",
}
FIXED_NOTE = ("This model was trained on acted English clips. It may react differently to your voice, accent or "
              "microphone. This is a demonstration, not a measurement.")


def _safety_hashes() -> dict[str, str]:
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(SAFETY_DIR.glob("*.py"))}


SAFETY_BEFORE = _safety_hashes()


# ============================================================================ 1. agent guidance
def test_guidance_file_has_exactly_the_task_lines_one_per_action_and_safe_branch() -> None:
    data = json.loads((ROOT / "demo" / "agent_guidance.json").read_text(encoding="utf-8"))
    assert data == GUIDANCE
    code_actions = {a.value for enum in ACTIONS_BY_STATE.values() for a in enum}
    assert set(data) == code_actions | {"SAFE_BRANCH"} == set(S.guidance_keys())  # no extra key, none missing
    assert len(data) == len(code_actions) + 1
    assert S.read_guidance(ROOT / "demo" / "agent_guidance.json") == GUIDANCE
    assert S.allowed_actions_by_state() == {s.name: [a.value for a in e] for s, e in ACTIONS_BY_STATE.items()}


@pytest.mark.parametrize("bad", [
    {k: v for k, v in GUIDANCE.items() if k != "HAND_OFF"},          # one missing
    {**GUIDANCE, "ESCALATE": "Ask for payment now."},                 # an extra key
    {**GUIDANCE, "CONTINUE": ""},                                     # an empty line
    {**GUIDANCE, "SAFE_BRANCH": 3},
    [GUIDANCE["CONTINUE"]],
])
def test_read_guidance_refuses_a_file_that_is_not_exactly_one_line_per_key(tmp_path: Path, bad: Any) -> None:
    p = tmp_path / "agent_guidance.json"
    p.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(A.DemoError, match="agent_guidance"):
        S.read_guidance(p)
    with pytest.raises(A.DemoError, match="agent_guidance"):
        S.read_guidance(tmp_path / "absent.json")


# ============================================================================ 2. audio in memory
def _wav(frames: np.ndarray, rate: int, *, code: int = 1, bits: int = 16, extensible: bool = False,
         sub: int = 1) -> bytes:
    """A WAV file as bytes (memory only; never written)."""
    x = np.asarray(frames)
    ch = 1 if x.ndim == 1 else x.shape[1]
    if bits == 16:
        pcm = np.clip(np.round(x * 32767), -32768, 32767).astype("<i2").tobytes()
    else:
        pcm = np.zeros(x.size * bits // 8, dtype=np.uint8).tobytes()
    align = ch * bits // 8
    if extensible:
        guid = struct.pack("<H", sub) + B._PCM_GUID_TAIL
        fmt = struct.pack("<HHIIHHHHI", 0xFFFE, ch, rate, rate * align, align, bits, 22, bits, 0) + guid
    else:
        fmt = struct.pack("<HHIIHH", code, ch, rate, rate * align, align, bits)
    body = b"WAVE" + b"fmt " + struct.pack("<I", len(fmt)) + fmt + b"data" + struct.pack("<I", len(pcm)) + pcm
    return b"RIFF" + struct.pack("<I", len(body)) + body


def _sine(seconds: float, amp: float, rate: int = SR, f: float = 200.0) -> np.ndarray:
    t = np.arange(int(round(seconds * rate))) / rate
    return (amp * np.sin(2 * np.pi * f * t)).astype(np.float32)


def test_decode_wav_mono_stereo_any_rate_and_extensible_pcm() -> None:
    mono = B.decode_wav(_wav(_sine(1.0, 0.4), SR), SR, 0)
    assert mono.dtype == np.float32 and mono.size == SR and abs(float(np.max(mono)) - 0.4) < 1e-3
    st = np.stack([_sine(2.0, 0.4, 22050), _sine(2.0, 0.1, 22050)], axis=1)
    for ch, amp in ((0, 0.4), (1, 0.1)):  # the configured borrower channel; the other one is dropped
        x = B.decode_wav(_wav(st, 22050), SR, ch)
        assert x.size == 2 * SR and abs(float(np.sqrt(np.mean(x[400:-400] ** 2))) - amp / np.sqrt(2)) < 0.01
    ext = B.decode_wav(_wav(_sine(0.5, 0.2, 48000), 48000, extensible=True), SR, 0)
    assert ext.size == SR // 2


@pytest.mark.parametrize("data,why", [
    (b"ID3\x03" + b"\x00" * 400, "16-bit PCM"),                                   # an mp3
    (_wav(_sine(0.5, 0.2), SR, code=3, bits=32), "16-bit PCM"),                   # float WAV
    (_wav(_sine(0.5, 0.2), SR, bits=24), "16-bit PCM"),
    (_wav(_sine(0.5, 0.2), SR, bits=8), "16-bit PCM"),
    (_wav(_sine(0.5, 0.2), SR, extensible=True, sub=3), "16-bit PCM"),            # extensible float
    (_wav(np.zeros((800, 3), np.float32), SR), "mono or stereo"),
    (_wav(np.zeros(0, np.float32), SR), "no audio"),
    (_wav(_sine(0.5, 0.2, 4000), 4000), "sample rate"),
    (_wav(np.zeros(8000 * 121, np.float32), 8000), "longer than 120 s"),
    (b"RIFF" + b"\x00" * (B.MAX_UPLOAD_BYTES), "larger than 20 MB"),
])
def test_decode_wav_refuses_everything_else_with_a_plain_message(data: bytes, why: str) -> None:
    with pytest.raises(B.BrowserInputError, match=why) as ei:
        B.decode_wav(data, SR, 0)
    msg = str(ei.value)
    assert ei.value.code == "bad_wav" and "\n" not in msg and "Traceback" not in msg and "\\" not in msg


def test_population_note_has_the_d5b_wording() -> None:
    assert S.POPULATION_INPUT_NOTE == ("Model input: population statistics, as in training. The caller-baseline "
                                       "option is implemented but not validated.")
    assert S._engine_notes(S.parse_args(["--source", "fixture"]))[-1] == S.POPULATION_INPUT_NOTE  # demo default


def test_stereo_upload_line_is_on_the_page_and_wired_to_the_reported_channels() -> None:
    html = _html()
    assert '<p id="upload-note" class="upload-note" hidden></p>' in html
    li = html[html.index('id="live-input"'):html.index('id="live-note"')]
    assert 'id="upload-note"' in li
    app = (WEB / "app.js").read_text(encoding="utf-8")
    assert "showUploadNote(uploadNote(r.data && r.data.channels))" in app
    assert 'export const STEREO_NOTE = "stereo file: scoring the borrower channel";' in \
        (WEB / "js" / "live.js").read_text(encoding="utf-8")
    frames, rate = B.read_wav(_wav(np.zeros((800, 2), np.float32), 22050))
    assert frames.shape == (800, 2) and rate == 22050


def test_microphone_chunks_are_checked() -> None:
    x = B.pcm16_chunk(struct.pack("<3h", 0, 16384, -32768), SR)
    assert x.dtype == np.float32 and x.tolist() == [0.0, 0.5, -1.0]
    for bad in (b"", b"\x00", b"\x00" * (B.max_chunk_bytes(SR) + 2)):
        with pytest.raises(B.BrowserInputError) as ei:
            B.pcm16_chunk(bad, SR)
        assert ei.value.code == "bad_chunk"
    assert B.max_chunk_bytes(SR) == int(B.MAX_CHUNK_S * SR) * 2


def test_queue_source_ends_on_close_and_on_silence_from_the_page() -> None:
    q = B.QueueSource(idle_s=0.2)
    q.put(np.ones(3, np.float32))
    c = q.read()
    assert c is not None and c.agent is None and c.borrower.tolist() == [1, 1, 1]
    q.close()
    assert q.read() is None and q.closed
    q.put(np.ones(3, np.float32))  # ignored after close
    t = B.QueueSource(idle_s=0.2)
    t0 = time.monotonic()
    assert t.read() is None and t.timed_out and time.monotonic() - t0 < 2


# ============================================================================ 3. the hub, end to end (TEST engine)
class LoudModel:
    """TEST model over the configured states: distress rises with the window's RMS."""

    state_names = NAMES
    supports_partial_windows = True  # the end-of-stream window (engine flush), as the real checkpoint
    min_samples = 400

    def score(self, audio: np.ndarray, sr: int, z: np.ndarray, missing: np.ndarray, voiced: bool,
              *, mask: np.ndarray | None = None) -> Scores:
        a = audio if mask is None else audio[mask]
        d = min(0.95, float(np.sqrt(np.mean(np.square(a, dtype=np.float64)))) * 3)
        p = np.full(len(NAMES), (1 - d) / (len(NAMES) - 1))
        p[NAMES.index("distressed")] = d
        return Scores(arousal=0.1, valence=-0.1, state_probs=dict(zip(NAMES, p.tolist())), distress_prob=d)


TEST_SAFETY = {  # TEST values only (configs/safety.yaml is human-owned)
    "thresholds": {"caution_enter": 0.4, "distress_latch": 0.8, "min_confidence": 0.1},
    "handoff": {"delay_s": 2}, "smoothing": {"method": "none"},
    "audio_quality": {"clipping_ratio_max": 0.01, "dropout_max_s": 0.5, "min_rms": 0.01},
    "reason_codes": {"top_k": 2, "min_abs_z": 0.5, "features": {"feat_loud": "loudness"}},
    "audit_log": {"enabled": False},
}


def _test_engine(cfgs: Any, model: Any, root: Any, *, diagnostics: bool, model_input: str) -> StreamingEngine:
    cfg = StreamingConfig(sample_rate_hz=SR, window_s=3, hop_s=1, min_voiced_fraction=0.5, clip_level=0.99,
                          confidence="max_state_prob", turns=TurnConfig(gap_s=2, aggregation="mean"))
    base = BaselineConfig(frame_period_s=1, warmup_voiced_s=2, min_voiced_s=2, ema_alpha=0.5, min_std_ratio=0.5,
                          clip_z=5)
    pop = PopulationStats(("feat_loud",), mean=np.array([10.0]), std=np.array([1.0]), n_frames=10)
    return StreamingEngine(cfg, TEST_SAFETY, base, pop,
                           lambda x, sr: {"feat_loud": float(np.sqrt(np.mean(np.square(x, dtype=np.float64))) * 100)},
                           model, lambda x, sr: np.abs(x) >= 0.05)


def _hub(idle_s: float = B.IDLE_TIMEOUT_S) -> B.BrowserInput:
    return B.BrowserInput(CFGS, LoudModel(), ROOT, "test-ckpt", diagnostics=True, model_input="population",
                          notes=[S.UNCALIBRATED_NOTE], warmup_voiced_s=10.0, idle_s=idle_s, new_engine=_test_engine)


@pytest.fixture
def no_writes(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Records any attempt to open a file for writing (and refuses it) while the test runs."""
    seen: list[str] = []
    real = builtins.open

    def guarded(file: Any, mode: str = "r", *a: Any, **k: Any) -> Any:
        if any(c in str(mode) for c in "wax+"):
            seen.append(str(file))
            raise PermissionError("no file may be written by browser input")
        return real(file, mode, *a, **k)

    monkeypatch.setattr(builtins, "open", guarded)
    monkeypatch.setattr(io, "open", guarded)
    monkeypatch.setattr(A, "SessionRecorder", lambda *a, **k: seen.append("SessionRecorder"))
    return seen


@pytest.fixture
def hub_server(no_writes: list[str]):
    made: list[tuple[S.DemoServer, Any]] = []

    def start(hub: Any) -> tuple[int, str]:
        idle = hub.idle if hub is not None else S.Session(S.SessionInfo("replay", None), lambda e, s: None)
        srv = S.make_server(0, idle, WEB, ROOT / "demo" / "no-scenes.json", browser=hub)
        threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()
        made.append((srv, hub))
        return srv.server_address[1], hub.token if hub is not None else ""

    yield start
    for srv, hub in made:
        if hub is not None:
            hub.shutdown()
        srv.shutdown()
        srv.server_close()
    assert no_writes == [], no_writes


def _req(port: int, method: str, path: str, body: bytes = b"", headers: dict[str, str] | None = None,
         ) -> tuple[int, dict[str, Any] | bytes]:
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    c.request(method, path, body=body if method == "POST" else None, headers=headers or {})
    r = c.getresponse()
    raw = r.read()
    c.close()
    try:
        return r.status, json.loads(raw)
    except ValueError:
        return r.status, raw


def _post(port: int, what: str, token: str, body: bytes = b"", **override: str) -> tuple[int, Any]:
    h = {"Origin": f"http://127.0.0.1:{port}", S.TOKEN_HEADER: token, "Content-Type": "application/octet-stream"}
    h.update({k.replace("_", "-"): v for k, v in override.items()})
    return _req(port, "POST", f"/live/{what}", body, {k: v for k, v in h.items() if v is not None})


def _events(port: int, path: str = "/events?source=browser", timeout: float = 30) -> list[tuple[str, Any]]:
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    c.request("GET", path)
    r = c.getresponse()
    assert r.status == 200
    out: list[tuple[str, Any]] = []
    name = data = None
    for raw in r:
        line = raw.decode("utf-8").rstrip("\n")
        if line.startswith("event: "):
            name = line[7:]
        elif line.startswith("data: "):
            data = line[6:]
        elif line == "" and name:
            out.append((name, json.loads(data or "null")))
            if name == "end":
                break
            name = data = None
    c.close()
    return out


def _pcm(x: np.ndarray) -> bytes:
    return np.clip(np.round(x * 32767), -32768, 32767).astype("<i2").tobytes()


def test_microphone_session_runs_the_engine_and_stop_scores_the_final_partial_window(hub_server: Any) -> None:
    hub = _hub()
    port, token = hub_server(hub)
    assert _post(port, "start", token)[0] == 200
    audio = _sine(4.5, 0.4)
    for i in range(0, audio.size, 1600):  # 0.1 s chunks, as the page sends them
        code, d = _post(port, "chunk", token, _pcm(audio[i:i + 1600]))
        assert code == 200 and d == {"ok": True}
    assert _post(port, "stop", token) == (200, {"stopped": True})
    ev = _events(port)
    meta = ev[0][1]
    assert ev[0][0] == "meta" and meta["mode"] == "engine" and meta["live"] is True and meta["sample"] is False
    assert meta["clips"][0]["checkpoint_id"] == "test-ckpt" and B.BROWSER_MIC_NOTE in meta["notes"]
    assert S.UNCALIBRATED_NOTE in meta["notes"] and ev[-1][0] == "end"
    ups = [d for n, d in ev if n == "update"]
    wins = [u for u in ups if u["kind"] == "window"]
    assert [u["t_s"] for u in wins] == [3.0, 4.0, 4.5] and wins[-1]["final_partial_window"] is True
    assert all(u["source"] == "engine" and u["clip"] == "a" for u in ups)
    assert not hub.busy() and _post(port, "start", token)[0] == 200  # a new session after the end
    _post(port, "stop", token)


def test_one_session_at_a_time_and_the_idle_page_ends_the_session(hub_server: Any) -> None:
    hub = _hub(idle_s=0.4)
    port, token = hub_server(hub)
    assert _post(port, "start", token)[0] == 200
    code, d = _post(port, "start", token)
    assert code == 409 and d["code"] == "busy"
    code, d = _post(port, "upload", token, _wav(_sine(1.0, 0.3), SR))
    assert code == 409 and d["code"] == "busy"
    ev = _events(port)  # no chunk arrives: the session ends by itself (end-of-stream flush)
    assert ev[-1][0] == "end" and not hub.busy()
    code, d = _post(port, "chunk", token, _pcm(_sine(0.1, 0.3)))
    assert code == 409 and d["code"] == "not_running"


def test_session_limit_refuses_the_chunk_past_it_and_ends_the_session(hub_server: Any,
                                                                      monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(B, "MAX_SESSION_S", 1.0)  # TEST limit (the real one is 120 s)
    hub = _hub()
    port, token = hub_server(hub)
    assert _post(port, "start", token)[0] == 200
    for _ in range(10):
        assert _post(port, "chunk", token, _pcm(_sine(0.1, 0.3)))[0] == 200
    code, d = _post(port, "chunk", token, _pcm(_sine(0.1, 0.3)))
    assert code == 409 and d["code"] == "limit" and "session limit reached" in d["error"]
    assert _events(port)[-1][0] == "end" and not hub.busy()


def test_upload_plays_the_borrower_channel_in_real_time_and_bad_files_get_a_plain_message(hub_server: Any) -> None:
    hub = _hub()
    port, token = hub_server(hub)
    for bad, code in ((b"not a wav file", 415), (_wav(_sine(0.5, 0.2), SR, bits=24), 415)):
        c, d = _post(port, "upload", token, bad)
        assert c == code and d["code"] == "bad_wav" and "16-bit PCM" in d["error"] and "Traceback" not in d["error"]
    st = np.stack([_sine(3.5, 0.4, 22050), _sine(3.5, 0.1, 22050)], axis=1)  # borrower = channel 0 (streaming.yaml)
    t0 = time.monotonic()
    assert _post(port, "upload", token, _wav(st, 22050)) == (200, {"started": True, "channels": 2})  # page: stereo line
    ev = _events(port)
    took = time.monotonic() - t0
    meta = ev[0][1]
    assert meta["mode"] == "engine" and meta["live"] is False and B.UPLOAD_NOTE in meta["notes"]
    wins = [d for n, d in ev if n == "update" and d["kind"] == "window"]
    assert [u["t_s"] for u in wins] == [3.0, 3.5] and wins[-1]["final_partial_window"] is True
    assert wins[0]["distress_prob"] > 0.7  # the loud channel 0, not the quiet channel 1
    assert took >= 3.0, "played in real time"


def test_stop_during_an_upload_ends_it_with_the_final_partial_window(hub_server: Any) -> None:
    hub = _hub()
    port, token = hub_server(hub)
    assert _post(port, "upload", token, _wav(_sine(10.0, 0.4), SR)) == (200, {"started": True, "channels": 1})
    time.sleep(3.6)
    assert _post(port, "stop", token) == (200, {"stopped": True})
    ev = _events(port)
    wins = [d for n, d in ev if n == "update" and d["kind"] == "window"]
    assert wins and wins[-1]["t_s"] < 9 and ev[-1][0] == "end"
    # flushed at the stop: the last window is the final partial one, unless the stop fell on a hop boundary
    assert wins[-1]["final_partial_window"] is True or float(wins[-1]["t_s"]).is_integer()


def test_posts_need_same_origin_host_and_the_page_token(hub_server: Any) -> None:
    hub = _hub()
    port, token = hub_server(hub)
    other = _hub()
    assert other.token != token and len(token) >= 40  # random per run
    for kw in ({S.TOKEN_HEADER.replace("-", "_"): None}, {S.TOKEN_HEADER.replace("-", "_"): "wrong"},
               {S.TOKEN_HEADER.replace("-", "_"): other.token}, {"Origin": None},
               {"Origin": "http://evil.example"}, {"Origin": f"http://localhost:{port}"},
               {"Origin": f"http://127.0.0.1:{port + 1}"}, {"Host": f"localhost:{port}"},
               {"Sec_Fetch_Site": "cross-site"}, {"Sec_Fetch_Site": "same-site"}):
        for what in ("start", "chunk", "stop", "upload"):
            code, d = _post(port, what, token, b"", **kw)
            assert code == 403 and d == {"error": "refused", "code": "refused"}, (kw, what)
    assert not hub.busy()
    assert _req(port, "GET", "/live/start")[0] == 404  # only POST
    # a body larger than the limit is refused before it is read (headers only are sent here)
    for what, n, text in (("upload", B.MAX_UPLOAD_BYTES + 1, "larger than 20 MB"),
                          ("chunk", B.max_chunk_bytes(SR) + 2, "at most 0.5 s of audio")):
        with socket.create_connection(("127.0.0.1", port), timeout=10) as s:
            s.sendall((f"POST /live/{what} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nOrigin: http://127.0.0.1:{port}\r\n"
                       f"{S.TOKEN_HEADER}: {token}\r\nContent-Length: {n}\r\n\r\n").encode("ascii"))
            head = b""
            while b"}" not in head:
                part = s.recv(4096)
                if not part:
                    break
                head += part
        assert head.startswith(b"HTTP/1.1 413") and text.encode() in head, (what, head)
    assert not hub.busy()


def test_the_token_is_only_in_the_served_page_and_never_logged(hub_server: Any, capsys: pytest.CaptureFixture) -> None:
    hub = _hub()
    port, token = hub_server(hub)
    code, page = _req(port, "GET", "/")
    assert code == 200 and isinstance(page, bytes)
    assert f'<meta name="vaani-live" content="{token}">'.encode() in page and page.count(token.encode()) == 1
    assert page.replace(token.encode(), b"") == (WEB / "index.html").read_bytes()  # nothing else changes
    for path in ("/status", "/live/info", "/guidance", "/scenes", "/status?source=browser"):
        code, body = _req(port, "GET", path)
        assert code == 200 and token not in json.dumps(body), path
    _post(port, "start", token)
    _post(port, "stop", token)
    out = capsys.readouterr()
    assert token not in out.out and token not in out.err
    info = _req(port, "GET", "/live/info")[1]
    assert info["max_session_s"] == 120.0 and info["min_confidence"] == 0.35 and info["sample_rate_hz"] == SR
    assert info["window_s"] == 3.0 and info["max_upload_bytes"] == 20 * 1024 * 1024


def test_without_browser_input_the_routes_are_refused_and_the_page_has_no_token(hub_server: Any) -> None:
    port, _ = hub_server(None)
    assert _req(port, "GET", "/")[1] == (WEB / "index.html").read_bytes()
    assert _req(port, "GET", "/live/info") == (200, {"available": False,
                                                    "why": "browser input is not enabled on this server"})
    for what in ("start", "chunk", "stop", "upload"):
        code, d = _post(port, what, "")
        assert code == 404 and d["code"] == "off"
    assert _req(port, "GET", "/status?source=browser")[0] == 404
    code, g = _req(port, "GET", "/guidance")
    assert code == 200 and g == {"guidance": GUIDANCE, "allowed": S.allowed_actions_by_state()}


def test_browser_input_refuses_record_live_and_other_sources() -> None:
    base = ["--source", "engine", "--browser-input", "--checkpoint", "models/none"]
    with pytest.raises(A.DemoError, match="refuses --record"):
        S.build_session(S.parse_args([*base, "--record", "x.jsonl"]), ROOT)
    with pytest.raises(A.DemoError, match="refuses --record"):
        S.build_session(S.parse_args([*base, "--record"]), ROOT)
    with pytest.raises(A.DemoError, match="do not give --live"):
        S.build_session(S.parse_args([*base, "--live"]), ROOT)
    with pytest.raises(A.DemoError, match="belong to --source engine"):
        S.build_session(S.parse_args(["--source", "fixture", "--browser-input"]), ROOT)
    with pytest.raises(A.DemoError, match="or --browser-input"):
        S.build_session(S.parse_args(["--source", "engine", "--checkpoint", "models/none"]), ROOT)


def test_live_stamp_comes_only_from_the_microphone_session() -> None:
    tree = ast.parse((SRC / "vaani" / "demo" / "browser_input.py").read_text(encoding="utf-8"))
    live: dict[str, Any] = {}
    for fn in ast.walk(tree):
        if isinstance(fn, ast.FunctionDef):
            for node in ast.walk(fn):
                if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "SessionInfo":
                    kw = {k.arg: k.value for k in node.keywords}
                    live[fn.name] = getattr(kw.get("live"), "value", False)
    assert live == {"start_mic": True, "upload": False, "__init__": False}


def test_browser_input_module_loads_no_training_module_or_torch_in_a_fresh_process() -> None:
    code = r"""
import sys
sys.path.insert(0, sys.argv[1])
import vaani.demo.browser_input
bad = [m for m in sys.modules if m.startswith(("torch", "vaani.training", "vaani.data", "vaani.models.adversaries",
       "vaani.eval.probes", "transformers")) or "whisper" in m.lower() or m == "sounddevice"]
print("BAD", bad)
sys.exit(1 if bad else 0)
"""
    r = subprocess.run([sys.executable, "-c", code, str(SRC)], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0 and "BAD []" in r.stdout, r.stdout + r.stderr


# ============================================================================ 4. the page
def _html() -> str:
    return (WEB / "index.html").read_text(encoding="utf-8")


def test_page_elements_for_guidance_live_input_try_it_and_upload() -> None:
    html = _html()
    assert html.count(S.TOKEN_META.decode()) == 1
    live_sec = html[html.index('id="live-call"'):html.index('id="voice-map"')]
    strip = live_sec[live_sec.index('id="strip-action"'):]
    assert 'id="s-guidance"' in strip[:strip.index("</div>\n    </div>")], "guidance sits in the action panel"
    assert '<div id="s-guidance" class="guidance" aria-live="polite" hidden></div>' in html
    li = live_sec[live_sec.index('id="live-input"'):]
    assert '<div id="live-input" class="live-input" hidden>' in live_sec
    for i in ("mic-start", "mic-stop", "wav-file", "mic-level", "mic-listening", "mic-countdown", "mic-scoring",
              "mic-notsure", "live-fail", "live-note"):
        assert f'id="{i}"' in li, i
    assert 'accept=".wav,audio/wav,audio/x-wav"' in li and ">listening, nothing is stored<" in li
    pair = html[html.index('id="same-sentence"'):html.index('id="handoff"')]
    for i in ("try-it", "try-sentence", "try-calm", "try-upset", "try-stop", "try-reset", "pair-who-a", "pair-who-b"):
        assert f'id="{i}"' in pair, i
    assert '<div id="try-it" class="try-it" hidden>' in pair
    app = (WEB / "app.js").read_text(encoding="utf-8")
    assert app.count("renderGuidance(") == 1 and 'renderGuidance($("s-guidance"), u, guidance)' in app
    assert '"/guidance"' in app and "?source=browser" in app
    every_js = " ".join(p.read_text(encoding="utf-8") for p in WEB.rglob("*.js"))
    for never in ("speechSynthesis", "MediaRecorder", "localStorage", "sessionStorage", "indexedDB", "download",
                  "console.log"):
        assert never not in every_js, never
    assert "for the agent only" in (WEB / "js" / "guidance.js").read_text(encoding="utf-8")


NODE = shutil.which("node")
NEW_JS = ("js/guidance.js", "js/live.js", "js/downsample.js", "js/mic-worklet.js", "app.js", "js/format.js")


@pytest.mark.skipif(NODE is None, reason="node is not installed")
@pytest.mark.parametrize("rel", NEW_JS)
def test_new_scripts_parse(rel: str) -> None:
    r = subprocess.run([NODE, "--check", str(WEB / rel)], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr


NODE_RUNNER = r"""
import { pathToFileURL } from "node:url";
import { readFileSync } from "node:fs";
const [webDir, dataPath] = process.argv.slice(2);
const load = (m) => import(pathToFileURL(`${webDir}/js/${m}`).href);
const G = await load("guidance.js");
const L = await load("live.js");
const D = await load("downsample.js");
const F = await load("format.js");
const data = JSON.parse(readFileSync(dataPath, "utf8"));
const out = {};
const check = (name, cond) => { out[name] = Boolean(cond); };
const g = data.payload;
const T = g.guidance;
const escTexts = data.escalation.map((a) => T[a]);
const [st0, acts0] = Object.entries(g.allowed)[0];

// ---- nothing for an action that was not computed
check("none without an update", G.guidanceLines(null, g).length === 0 && G.guidanceLines(undefined, g).length === 0);
check("none without guidance", G.guidanceLines({ fsm_state: st0, action: acts0[0] }, null).length === 0
  && G.guidanceLines({ fsm_state: st0, action: acts0[0] }, { guidance: null, allowed: g.allowed }).length === 0);
let noneOk = true;
for (const bad of [null, undefined, "", 3, "NOT_AN_ACTION", "SAFE_BRANCH", acts0[0].toLowerCase()]) {
  for (const sb of [true, false]) noneOk &&= G.guidanceLines({ fsm_state: st0, action: bad, safe_branch: sb }, g).length === 0;
}
noneOk &&= G.guidanceLines({ fsm_state: st0, safe_branch: true }, g).length === 0;
noneOk &&= G.guidanceLines({ fsm_state: "X_STATE", action: acts0[0] }, g).length === 0;
noneOk &&= G.guidanceLines({ fsm_state: null, action: acts0[0] }, g).length === 0;
check("none for an action that was not computed", noneOk);

// ---- each allowed (state, action): its own line; the SAFE_BRANCH line only with safe_branch true
let allOk = true;
for (const [st, acts] of Object.entries(g.allowed)) for (const a of acts) {
  const l0 = G.guidanceLines({ fsm_state: st, action: a, safe_branch: false }, g);
  const l1 = G.guidanceLines({ fsm_state: st, action: a, safe_branch: true }, g);
  const ln = G.guidanceLines({ fsm_state: st, action: a, safe_branch: "true" }, g);
  allOk &&= l0.length === 1 && l0[0].key === a && l0[0].text === T[a] && l1.length === 2
    && l1[0].text === T[a] && l1[1].key === "SAFE_BRANCH" && l1[1].text === T.SAFE_BRANCH && ln.length === 1;
}
check("each allowed action shows its own line", allOk);

// ---- after a latch: no escalation line for ANY received action (even one the state does not allow)
let latchOk = true;
const everyName = [...Object.keys(T), ...data.escalation, "X"];
for (const st of data.post_latch) for (const a of everyName) for (const sb of [true, false, null]) {
  const ls = G.guidanceLines({ fsm_state: st, action: a, safe_branch: sb }, g);
  latchOk &&= ls.every((l) => !escTexts.includes(l.text) && !data.escalation.includes(l.key));
}
check("post-latch never shows escalation guidance", latchOk && data.post_latch.length === 2 && escTexts.length === 2);

// ---- the real FSM (SAMPLE fixture): lines follow the received action; none escalating after the latch
let latched = false;
let sawLatch = false;
let fixOk = true;
for (const u of data.updates) {
  if (data.post_latch.includes(u.fsm_state)) { latched = true; sawLatch = true; }
  const ls = G.guidanceLines(u, g);
  if (latched) fixOk &&= ls.every((l) => !escTexts.includes(l.text));
  fixOk &&= u.action == null ? ls.length === 0 : ls.length >= 1 && ls[0].text === T[u.action];
}
check("fixture: no escalation line after the latch", fixOk && sawLatch);

// ---- rendering: label "for the agent only", hidden when there is nothing
class FakeEl {
  constructor(tag) { this.tag = tag; this.children = []; this.attrs = {}; this.dataset = {}; this.textContent = ""; this.hidden = true; }
  setAttribute(k, v) { this.attrs[k] = v; }
  append(...c) { this.children.push(...c); }
  replaceChildren(...c) { this.children = [...c]; }
}
globalThis.document = { createElement: (t) => new FakeEl(t) };
const box = new FakeEl("div");
G.renderGuidance(box, { fsm_state: st0, action: acts0[0], safe_branch: false }, g);
const shown = !box.hidden && box.children[0].textContent === "for the agent only" && box.children.length === 2
  && box.children[1].textContent === T[acts0[0]];
G.renderGuidance(box, { fsm_state: st0, action: null }, g);
check("render: label, one line, hidden when empty", shown && box.hidden && box.children.length === 0
  && G.GUIDANCE_LABEL === "for the agent only");

// ---- live texts and helpers
check("fixed note", L.FIXED_NOTE === data.fixed_note && L.LISTENING_TEXT === "listening, nothing is stored"
  && L.NOT_SURE_TEXT === "not sure");
const kinds = ["permission", "no_mic", "unsupported", "connection", "limit"];
check("failure texts are plain and offer upload and replay", kinds.every((k) => {
  const t = L.failureText(k);
  return t.startsWith(L.FAILURES[k]) && t.includes("upload a WAV file") && t.includes("recorded replay")
    && !/error|stack|exception|\\|\/|\.js|line \d/i.test(t);
}) && Object.keys(L.FAILURES).sort().join() === [...kinds].sort().join()
  && L.FAILURES.limit.includes("120 s") && L.failureText("nonsense").startsWith(L.FAILURES.connection));
check("mic errors", L.micFailureKind({ name: "NotAllowedError" }) === "permission"
  && L.micFailureKind({ name: "SecurityError" }) === "permission" && L.micFailureKind({ name: "NotFoundError" }) === "no_mic"
  && L.micFailureKind({ name: "NotReadableError" }) === "no_mic" && L.micFailureKind({ name: "TypeError" }) === "unsupported"
  && L.micFailureKind(null) === "unsupported");
check("countdown", L.countdownText(0, 3, false) === "speak for at least 3 seconds: 3 s to go"
  && L.countdownText(2.2, 3, false) === "speak for at least 3 seconds: 1 s to go"
  && L.countdownText(3.5, 3, false) === "waiting for the first update" && L.countdownText(1, 3, true) === ""
  && L.countdownText(0, null, false) === "speak for at least 3 seconds: 3 s to go");
check("not sure below the configured minimum only", L.notSure({ confidence: 0.2 }, 0.35)
  && !L.notSure({ confidence: 0.35 }, 0.35) && !L.notSure({ confidence: null }, 0.35) && !L.notSure(null, 0.35)
  && !L.notSure({ confidence: 0.2 }, null) && !L.notSure({ confidence: NaN }, 0.35) && !L.notSure({ confidence: "0.1" }, 0.35));
const last = data.updates[data.updates.length - 1];
const kept = L.scoresOnly(last, "calm");
const allowedKeys = new Set([...L.SCORE_FIELDS, "clip", "sentence_id"]);
check("try-it keeps scores only", kept.clip === "calm" && kept.sentence_id === "try-it"
  && !("envelope_peaks" in kept) && !("audit_entries" in kept) && !("action" in kept) && !("reason_text" in kept)
  && Object.keys(kept).every((k) => allowedKeys.has(k)) && kept.distress_prob === last.distress_prob
  && JSON.stringify(kept.state_probs) === JSON.stringify(last.state_probs) && "envelope_peaks" in last);
check("stereo upload line", L.uploadNote(2) === "stereo file: scoring the borrower channel"
  && L.uploadNote(1) === "" && L.uploadNote(undefined) === "" && L.uploadNote("2") === "");
check("try-it labels", L.TRY_TAKES.calm.startsWith("your voice") && L.TRY_TAKES.upset.startsWith("your voice")
  && typeof L.TRY_SENTENCE === "string" && L.TRY_SENTENCE.length > 10 && !/accura|percent|%|detect/i.test(L.TRY_SENTENCE));
check("idle stamp", F.sourceStamp({ mode: "idle", sample: false, banner: null }, null).kind === "wait"
  && !/LIVE|REAL MODEL|REPLAY/.test(F.sourceStamp({ mode: "idle", sample: false, banner: null }, null).text));

// ---- downsampling to 16 kHz
const sine = (rate, secs, f) => Float32Array.from({ length: Math.round(rate * secs) }, (_, i) => 0.5 * Math.sin(2 * Math.PI * f * i / rate));
const run = (ds, x, block) => { const parts = []; for (let i = 0; i < x.length; i += block) parts.push(...ds.push(x.subarray(i, i + block))); return Float32Array.from(parts); };
const x48 = sine(48000, 1, 440);
const y48 = run(new D.Downsampler(48000), x48, 128);
const y44 = run(new D.Downsampler(44100), sine(44100, 1, 440), 128);
const x16 = sine(16000, 0.1, 440);
const y16 = new D.Downsampler(16000).push(x16);
// (each output waits for `half` later inputs: 30 at 48 kHz, so the last 10 outputs of 1 s are pending)
check("48 kHz -> 16 kHz", y48.length === 15990 && Math.abs(D.rms(y48.subarray(20)) - D.rms(x48)) < 0.01);
check("44.1 kHz -> 16 kHz", y44.length <= 16000 && y44.length >= 15988);
check("16 kHz unchanged", y16.length === x16.length - 10 && y16.every((v, i) => Math.abs(v - x16[i]) < 1e-6));
const hi = sine(48000, 0.5, 12000);  // above 8 kHz: must not fold back into the band (the box filter kept a third)
const yhi = run(new D.Downsampler(48000), hi, 128).subarray(20);
check("12 kHz tone removed, not aliased", D.rms(yhi) < 0.01 * D.rms(hi) && D.SINC_ZEROS === 10 && D.KAISER_BETA === 5);
let refused = false;
try { new D.Downsampler(8000); } catch (e) { refused = true; }
check("below 16 kHz refused", refused);
check("int16", JSON.stringify(Array.from(D.toInt16([0, 1, -1, 2, -2, 0.5]))) === JSON.stringify([0, 32767, -32768, 32767, -32768, 16384]));
const chunks = [];
const ch = new D.Chunker(48000, (pcm, r) => chunks.push([pcm, r]));
const xs = sine(48000, 0.55, 300);
for (let i = 0; i < xs.length; i += 128) ch.push(xs.subarray(i, i + 128));
check("100 ms chunks", chunks.length === 5 && chunks.every(([p, r]) => p instanceof Int16Array && p.length === 1600 && r > 0.3)
  && D.CHUNK_SAMPLES === 1600 && D.OUT_RATE === 16000);
check("level meter", D.levelFraction(0) === 0 && D.levelFraction(1) === 1 && D.levelFraction(0.001) === 0
  && Math.abs(D.levelFraction(Math.pow(10, -1.5)) - 0.5) < 1e-9);
console.log(JSON.stringify(out));
"""


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_page_logic_in_node(tmp_path: Path) -> None:
    updates = list(A.fixture_updates(SM, duration_s=45))
    post_latch = sorted(s.name for s in POST_LATCH_STATES)
    assert any(u["fsm_state"] in post_latch for u in updates), "the fixture must latch for this test to mean anything"
    payload = {"guidance": S.read_guidance(ROOT / "demo" / "agent_guidance.json"), "allowed": S.allowed_actions_by_state()}
    data = tmp_path / "data.json"
    data.write_text(json.dumps({"payload": payload, "post_latch": post_latch, "escalation": sorted(ESCALATION_CLASS),
                                "updates": updates, "fixed_note": FIXED_NOTE}), encoding="utf-8")
    runner = tmp_path / "runner.mjs"
    runner.write_text(NODE_RUNNER, encoding="utf-8")
    r = subprocess.run([NODE, str(runner), WEB.as_posix(), str(data)], capture_output=True, text=True, timeout=120,
                       cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    results = json.loads(r.stdout.strip().splitlines()[-1])
    failed = [k for k, ok in results.items() if not ok]
    assert len(results) == 24 and not failed, failed


PORT_RUNNER = r"""
import { pathToFileURL } from "node:url";
import { readFileSync } from "node:fs";
const [webDir, dataPath] = process.argv.slice(2);
const D = await import(pathToFileURL(`${webDir}/js/downsample.js`).href);
const data = JSON.parse(readFileSync(dataPath, "utf8"));
const res = {};
for (const [rate, xs] of Object.entries(data)) {
  const x = Float32Array.from(xs);
  const ds = new D.Downsampler(Number(rate));
  const parts = [];
  for (let i = 0; i < x.length; i += 128) parts.push(...ds.push(x.subarray(i, i + 128)));
  const y = Float32Array.from(parts);
  res[rate] = { y: Array.from(y), q: Array.from(D.toInt16(y)) };
}
console.log(JSON.stringify(res));
"""


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_measurement_script_ports_the_page_downsampler_exactly(tmp_path: Path) -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location("mbd", ROOT / "scripts" / "measure_browser_downsampling.py")
    mbd = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mbd)  # type: ignore[union-attr]
    rng = np.random.default_rng(0)
    data = {str(r): (rng.standard_normal(30011) * 0.4).astype(np.float32).tolist() for r in (48000, 44100, 22050)}
    (tmp_path / "x.json").write_text(json.dumps(data), encoding="utf-8")  # synthetic noise, test folder only
    (tmp_path / "port.mjs").write_text(PORT_RUNNER, encoding="utf-8")
    r = subprocess.run([NODE, str(tmp_path / "port.mjs"), WEB.as_posix(), str(tmp_path / "x.json")], capture_output=True,
                       text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    js = json.loads(r.stdout)
    for rate, xs in data.items():  # the page's D5b windowed-sinc filter (the script's default)
        y = mbd.page_sinc(np.asarray(xs, np.float32), int(rate))
        yj = np.asarray(js[rate]["y"], np.float32)
        assert y.size == yj.size and float(np.max(np.abs(y - yj))) < 1e-6, rate
        q = np.round(mbd.page_int16(y) * 32768).astype(int)
        assert int(np.max(np.abs(q - np.asarray(js[rate]["q"])))) <= 1, rate
    assert mbd.page_box(np.arange(9, dtype=np.float32), 48000).tolist() == [1.0, 4.0, 7.0]  # the D5 box, for "before"


# ============================================================================ safety layer untouched (keep last)
def test_zz_safety_layer_files_are_unchanged_by_this_test_run() -> None:
    assert _safety_hashes() == SAFETY_BEFORE
