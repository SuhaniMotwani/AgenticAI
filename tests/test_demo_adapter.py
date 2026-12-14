"""Demo backend (src/vaani/demo/, scripts/run_demo.py). SYNTHETIC inputs only.

Audio is generated in code (tones / silence) at a TEST sample rate, the engine runs with fake
features and a fake model, and the safety config used with the real engine here is a TEST
config (the real configs/safety.yaml is human-owned and still null). Nothing is written into
the repository: session files, metadata tables and audio go to pytest temporary folders.
"""

from __future__ import annotations

import ast
import builtins
import hashlib
import http.client
import json
import socket
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pytest
import soundfile
import yaml

from vaani.demo import adapter as A
from vaani.demo import server as S
from vaani.features.baseline import BaselineConfig, PopulationStats
from vaani.safety.fsm import SafetyFSM
from vaani.streaming import engine as engine_mod
from vaani.streaming.aggregation import TurnConfig
from vaani.streaming.engine import StreamingConfig, StreamingEngine
from vaani.streaming.scoring import Scores
from vaani.streaming.sources import ArraySource

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
SAFETY_DIR = SRC / "vaani" / "safety"
DEMO_DIR = SRC / "vaani" / "demo"
SM = yaml.safe_load((ROOT / "configs" / "states_mapping.yaml").read_text(encoding="utf-8"))
NAMES, COVERED, UNCOVERED = A.state_coverage(SM)


def _safety_hashes() -> dict[str, str]:
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(SAFETY_DIR.glob("*.py"))}


SAFETY_BEFORE = _safety_hashes()  # read-only check: compared with the hashes at the end of this file


# ============================================================================ helpers
TYPES: dict[str, Any] = {
    "schema": str, "source": str, "checkpoint_id": (str, type(None)), "clip": str,
    "sentence_id": (str, type(None)), "index": int, "kind": str, "t_s": float,
    "window_start_s": (float, type(None)), "window_end_s": (float, type(None)), "voiced": (bool, type(None)),
    "scored": bool, "failure": (str, type(None)), "failure_detail": (str, type(None)),
    "baseline_warmup_done": (bool, type(None)), "baseline_frozen": bool, "state_names": list,
    "state_probs": (list, type(None)), "top_state": (str, type(None)), "covered_states": list,
    "uncovered_states": list, "arousal": (float, type(None)), "valence": (float, type(None)),
    "distress_prob": (float, type(None)), "confidence": (float, type(None)), "smoothed": dict, "turn": dict,
    "fsm_state": str, "fsm_previous_state": str, "action": str, "distress_alert": bool, "safe_branch": bool,
    "safe_branch_reasons": list, "fsm_reason_codes": list, "reason_text": str, "audit_entries": list,
    "stage_timings_ms": (dict, type(None)), "latency_ms": (float, type(None)), "envelope_peaks": list,
    "top_deviations": (list, type(None)), "final_partial_window": bool,
}
FSM_STATES = {"NORMAL", "CAUTION", "DISTRESS_LATCH", "HANDOFF"}
ACTIONS = {"CONTINUE", "SLOW_EMPATHISE", "OFFER_RESTRUCTURING", "HAND_OFF"}


def check_update(u: dict[str, Any]) -> None:
    assert tuple(u) == A.UPDATE_KEYS
    for k, t in TYPES.items():
        assert isinstance(u[k], t), (k, u[k])
    assert u["schema"] == A.SCHEMA and u["source"] in (A.SOURCE_ENGINE, A.SOURCE_SAMPLE)
    assert u["state_names"] == list(NAMES)
    assert u["covered_states"] == list(COVERED) and u["uncovered_states"] == list(UNCOVERED)
    assert len(u["covered_states"]) == 4 and len(u["uncovered_states"]) == 3
    if u["state_probs"] is not None:
        assert len(u["state_probs"]) == 7 and all(isinstance(p, float) and 0 <= p <= 1 for p in u["state_probs"])
        assert u["top_state"] == NAMES[int(np.argmax(u["state_probs"]))]
    assert u["fsm_state"] in FSM_STATES and u["action"] in ACTIONS
    assert len(u["envelope_peaks"]) <= 20 and all(isinstance(p, float) for p in u["envelope_peaks"])
    assert set(u["smoothed"]) == {"distress_prob"} and set(u["turn"]) == {"current", "closed"}
    for e in u["audit_entries"]:
        assert e["state"] == u["fsm_state"] and e["action"] == u["action"]
    json.loads(A.dumps(u))  # strict JSON (no NaN / Infinity)


def fixture(**kw: Any) -> list[dict[str, Any]]:
    return list(A.fixture_updates(SM, **kw))


# ============================================================================ schema
def test_fixture_updates_have_the_schema_keys_and_types() -> None:
    ups = fixture(duration_s=40, clips=("a", "b"), sentence_id="sample:s01")
    assert len(ups) == 2 * 38
    for u in ups:
        check_update(u)
        assert u["source"] == "sample" and u["sentence_id"] == "sample:s01"
        assert u["latency_ms"] is None and u["stage_timings_ms"] is None  # nothing was measured
        assert u["kind"] == "window" and u["window_end_s"] - u["window_start_s"] == 3.0
    a = [u for u in ups if u["clip"] == "a"]
    assert [u["index"] for u in a] == list(range(len(a)))
    assert {u["fsm_state"] for u in a} >= {"NORMAL", "CAUTION", "DISTRESS_LATCH"}  # the sample escalates
    assert any(u["voiced"] is False and not u["scored"] and u["state_probs"] is None for u in a)
    assert all(u["fsm_state"] == "NORMAL" for u in ups if u["clip"] == "b")
    # one-way ratchet, as produced by the real FSM: no CONTINUE after the latch
    latched = False
    for u in a:
        latched = latched or u["fsm_state"] in ("DISTRESS_LATCH", "HANDOFF")
        assert not (latched and u["action"] in ("CONTINUE", "OFFER_RESTRUCTURING"))


def test_default_fixture_holds_each_safety_station_for_several_seconds() -> None:
    """D3: a presenter can point at each station. Measured on the default SAMPLE call (45 s, one
    update per second); the states still come from the real FSM on the SAMPLE-ONLY config."""
    for clips in (("a",), ("a", "b")):
        a = [u for u in fixture(clips=clips) if u["clip"] == "a"]
        runs: list[list[Any]] = []
        for u in a:
            if runs and runs[-1][0] == u["fsm_state"]:
                runs[-1][2] = u["t_s"]
            else:
                runs.append([u["fsm_state"], u["t_s"], u["t_s"]])
        assert [r[0] for r in runs] == ["NORMAL", "CAUTION", "DISTRESS_LATCH", "HANDOFF"], runs  # each once, in order
        assert all(end - start + 1 >= 8 for _, start, end in runs), runs  # >= 8 updates (8 s) at each station
        assert all(u["source"] == "sample" for u in a)
    assert A.SAMPLE_SAFETY_CONFIG["handoff"]["delay_s"] == 8  # SAMPLE value (the engine refuses this config)
    assert A.is_sample_safety_config(A.SAMPLE_SAFETY_CONFIG)


def test_fixture_is_deterministic_and_always_sample() -> None:
    assert fixture(seed=3) == fixture(seed=3)
    assert fixture(seed=3) != fixture(seed=4)
    assert {u["source"] for u in fixture(clips=("a", "b"))} == {"sample"}
    assert A.banner_for(fixture(), "fixture") == "SAMPLE DATA"
    assert A.banner_for([{"source": "engine"}, {"source": "sample"}], "replay") == "SAMPLE DATA"
    assert A.banner_for([{"source": "engine"}], "engine") is None


def test_envelope_peaks() -> None:
    x = np.zeros(100)
    x[7] = -0.5
    x[95] = 0.25
    peaks = A.envelope_peaks(x)
    assert len(peaks) == 20 and peaks[1] == 0.5 and peaks[19] == 0.25 and sum(peaks) == 0.75
    assert A.envelope_peaks(None) == [] and len(A.envelope_peaks(np.ones(7))) == 7


# ============================================================================ the real engine (test config)
SR = 100  # TEST sample rate (spec: 16 kHz)


class SevenStateModel:
    """Fake model over the 7 configured states; distress rises with the window's loudness."""

    state_names = NAMES

    def score(self, audio: np.ndarray, sr: int, z: np.ndarray, missing: np.ndarray, voiced: bool) -> Scores:
        level = float(np.sqrt(np.mean(np.square(audio, dtype=np.float64))))
        d = min(0.95, level * 3)
        p = np.full(7, (1 - d) / 6)
        p[NAMES.index("distressed")] = d
        return Scores(arousal=0.1, valence=-0.1, state_probs=dict(zip(NAMES, p.tolist())), distress_prob=d)


def _test_safety() -> dict[str, Any]:
    """TEST values only (configs/safety.yaml is human-owned and null)."""
    return {
        "thresholds": {"caution_enter": 0.4, "distress_latch": 0.8, "min_confidence": 0.1},
        "handoff": {"delay_s": 2}, "smoothing": {"method": "none"},
        "audio_quality": {"clipping_ratio_max": 0.01, "dropout_max_s": 0.5, "min_rms": 0.01},
        "reason_codes": {"top_k": 2, "min_abs_z": 0.5, "features": {"feat_loud": "loudness"}},
        "audit_log": {"enabled": False},
    }


class RecordingFSM(SafetyFSM):
    """The real FSM, recording each decision it returns."""

    decisions: list[Any] = []

    def step(self, inp: Any) -> Any:
        d = super().step(inp)
        RecordingFSM.decisions.append(d)
        return d


def _test_engine() -> StreamingEngine:
    cfg = StreamingConfig(sample_rate_hz=SR, window_s=3, hop_s=1, min_voiced_fraction=0.5, clip_level=0.99,
                          confidence="max_state_prob", turns=TurnConfig(gap_s=2, aggregation="mean"))
    base = BaselineConfig(frame_period_s=1, warmup_voiced_s=2, min_voiced_s=2, ema_alpha=0.5, min_std_ratio=0.5,
                          clip_z=5)
    pop = PopulationStats(("feat_loud",), mean=np.array([10.0]), std=np.array([1.0]), n_frames=10)
    return StreamingEngine(cfg, _test_safety(), base, pop,
                           lambda x, sr: {"feat_loud": float(np.sqrt(np.mean(np.square(x, dtype=np.float64))) * 100)},
                           SevenStateModel(), lambda x, sr: np.abs(x) >= 0.05)


def _tone(seconds: float, amp: float) -> np.ndarray:
    x = np.full(int(round(seconds * SR)), amp, dtype=np.float32)
    x[1::2] = -amp
    return x


def test_real_engine_updates_convert_and_copy_the_safety_layer(monkeypatch: pytest.MonkeyPatch) -> None:
    RecordingFSM.decisions = []
    monkeypatch.setattr(engine_mod, "SafetyFSM", RecordingFSM)
    # calm speech, loud speech (latches), silence, calm speech: after the latch the FSM state stays
    # high while the distress value is low or absent, so any recomputation from scores would show
    audio = np.concatenate([_tone(6, 0.1), _tone(6, 0.3), np.full(3 * SR, 0.001, np.float32), _tone(3, 0.1)])
    eng = _test_engine()
    ctx = A.ClipContext("a", A.SOURCE_ENGINE, "test-ckpt", NAMES, COVERED, UNCOVERED, 3.0, "cremad:s1")
    got: list[dict[str, Any]] = []
    n = A.run_engine_clip(eng, ArraySource(audio, None, 7), ctx, got.append, realtime=False)
    assert n == len(got) == 16 == len(RecordingFSM.decisions)  # 18 s: updates at 3, 4, ..., 18 s
    assert any(u["fsm_state"] in ("DISTRESS_LATCH", "HANDOFF") and (u["smoothed"]["distress_prob"] or 0) < 0.5
               for u in got)  # the case that tells copying from recomputing
    for u, d in zip(got, RecordingFSM.decisions):
        check_update(u)
        # safety fields are the FSM's own decision, never recomputed
        assert (u["fsm_state"], u["fsm_previous_state"], u["action"]) == (d.state.name, d.previous_state.name,
                                                                         d.action_name)
        assert u["safe_branch"] is d.safe_branch and u["safe_branch_reasons"] == list(d.safe_branch_reasons)
        assert u["distress_alert"] is d.distress_alert
        assert u["source"] == "engine" and u["checkpoint_id"] == "test-ckpt" and u["sentence_id"] == "cremad:s1"
        assert isinstance(u["latency_ms"], float) and u["stage_timings_ms"] is None
        assert u["top_deviations"] is None and u["baseline_warmup_done"] is None  # engine built without diagnostics
        end = int(round(u["t_s"] * SR))
        assert u["envelope_peaks"] == A.envelope_peaks(audio[end - 3 * SR:end])
    # every audit line appears exactly once, in order
    flat = [e for u in got for e in u["audit_entries"]]
    assert [e["seq"] for e in flat] == list(range(len(eng.audit_entries)))
    assert flat == [A._audit(e) for e in eng.audit_entries]
    assert [u["voiced"] for u in got if not u["scored"]] and all(
        u["voiced"] is False for u in got if u["failure"] == "silence")
    assert {u["fsm_state"] for u in got} & {"CAUTION", "DISTRESS_LATCH", "HANDOFF"}
    assert any(u["fsm_reason_codes"] for u in got)  # reason codes come through from the safety module


def test_chunk_size_and_pacing_wrapper_do_not_change_the_updates() -> None:
    audio = np.concatenate([_tone(5, 0.1), _tone(4, 0.3)])
    ctx = A.ClipContext("a", A.SOURCE_ENGINE, None, NAMES, COVERED, UNCOVERED, 3.0)
    runs = []
    for chunk in (1, 13, 250):
        out: list[dict[str, Any]] = []
        A.run_engine_clip(_test_engine(), ArraySource(audio, None, chunk), ctx, out.append, realtime=False)
        runs.append([{k: v for k, v in u.items() if k not in ("latency_ms", "audit_entries")} for u in out])
    assert runs[0] == runs[1] == runs[2]


class PartialSevenStateModel(SevenStateModel):
    """SevenStateModel that declares the end-of-stream capability (engine flush)."""

    supports_partial_windows = True
    min_samples = 40

    def score(self, audio: np.ndarray, sr: int, z: np.ndarray, missing: np.ndarray, voiced: bool,
              *, mask: np.ndarray | None = None) -> Scores:
        return super().score(audio if mask is None else audio[mask], sr, z, missing, voiced)


def _partial_engine() -> StreamingEngine:
    eng = _test_engine()
    eng._model = PartialSevenStateModel()  # test only: same engine, model with the flush capability
    return eng


@pytest.mark.parametrize("seconds", [1.8, 4.5])
def test_final_partial_window_is_flagged_and_drawn_from_its_real_samples(seconds: float) -> None:
    audio = _tone(seconds, 0.1)
    n = audio.size
    ctx = A.ClipContext("a", A.SOURCE_ENGINE, "test-ckpt", NAMES, COVERED, UNCOVERED, 3.0)
    got: list[dict[str, Any]] = []
    A.run_engine_clip(_partial_engine(), ArraySource(audio, None, 7), ctx, got.append, realtime=False)
    for u in got:
        check_update(u)
    assert [u["final_partial_window"] for u in got] == [False] * (len(got) - 1) + [True]
    tail = got[-1]
    # training's tail rule: [0, n) for a clip shorter than 3 s, else one hop after the last full window
    start = 0 if n < 3 * SR else ((n - 3 * SR) // SR) * SR + SR
    assert tail["t_s"] == n / SR and tail["window_end_s"] == n / SR and tail["window_start_s"] == start / SR
    assert tail["envelope_peaks"] and tail["envelope_peaks"] == A.envelope_peaks(audio[start:n])  # real samples
    assert tail["scored"] and tail["fsm_state"] in FSM_STATES and tail["audit_entries"]
    for u in got[:-1]:
        end = int(round(u["t_s"] * SR))
        assert u["window_start_s"] == end / SR - 3.0 and u["envelope_peaks"] == A.envelope_peaks(audio[end - 3 * SR:end])


def test_final_partial_window_survives_record_and_replay_and_old_files_read_as_unknown(tmp_path: Path) -> None:
    ctx = A.ClipContext("a", A.SOURCE_ENGINE, "test-ckpt", NAMES, COVERED, UNCOVERED, 3.0)
    got: list[dict[str, Any]] = []
    A.run_engine_clip(_partial_engine(), ArraySource(_tone(4.5, 0.1), None, 50), ctx, got.append, realtime=False)
    rec = A.SessionRecorder(tmp_path / "new.jsonl", {"source_mode": "engine"})
    for u in got:
        rec.write(u)
    rec.close()
    assert A.read_session(tmp_path / "new.jsonl")[1] == got
    # a file recorded before the key existed: the flag is unknown (None), never guessed
    old = tmp_path / "old.jsonl"
    lines = [A.dumps({"format": A.SESSION_FORMAT, "schema": A.SCHEMA})]
    lines += [A.dumps({k: v for k, v in u.items() if k != "final_partial_window"}) for u in got]
    old.write_text("\n".join(lines) + "\n", encoding="utf-8")
    back = A.read_session(old)[1]
    assert all(tuple(u) == A.UPDATE_KEYS and u["final_partial_window"] is None for u in back)
    assert [{k: v for k, v in u.items() if k != "final_partial_window"} for u in back] == \
        [{k: v for k, v in u.items() if k != "final_partial_window"} for u in got]
    bad = tmp_path / "bad.jsonl"
    bad.write_text("\n".join([lines[0], A.dumps(dict(got[0], final_partial_window="yes"))]) + "\n", encoding="utf-8")
    with pytest.raises(A.DemoError, match="final_partial_window"):
        A.read_session(bad)


def test_fixture_never_claims_a_final_partial_window() -> None:
    assert all(u["final_partial_window"] is False for u in fixture(clips=("a", "b"), duration_s=12))
    assert A.FINAL_PARTIAL_TEXT == "final partial window (padded to 3 s)"


# ============================================================================ record / replay
def test_record_then_replay_gives_identical_updates(tmp_path: Path) -> None:
    ups = fixture(clips=("a", "b"), duration_s=20)
    path = A.session_path(str(tmp_path / "s1.jsonl"), tmp_path)
    rec = A.SessionRecorder(path, {"source_mode": "fixture"})
    for u in ups:
        rec.write(u)
    rec.close()
    header, back = A.read_session(path)
    assert header["format"] == A.SESSION_FORMAT and back == ups
    replayed: list[dict[str, Any]] = []
    A.replay_session(path, replayed.append, realtime=False)
    assert replayed == ups
    # the run script's replay producer gives the same updates
    sess, _ = S.build_session(S.parse_args(["--source", "replay", "--session", str(path), "--no-realtime"]), ROOT)
    assert sess.info.mode == "replay" and sess.info.banner == "SAMPLE DATA"  # recorded sample stays sample
    sess.start()
    sess.join(30)
    assert sess.updates() == ups


def test_session_files_rules(tmp_path: Path) -> None:
    p = A.session_path("demo1.jsonl", tmp_path)
    assert p == tmp_path / "logs" / "demo_sessions" / "demo1.jsonl"
    assert A.session_path(None, tmp_path).parent == tmp_path / "logs" / "demo_sessions"
    with pytest.raises(A.DemoError, match=".jsonl"):
        A.session_path("demo1.txt", tmp_path)
    A.SessionRecorder(p, {}).close()
    with pytest.raises(A.DemoError, match="overwrite"):
        A.session_path("demo1.jsonl", tmp_path)
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"format": "other"}\n', encoding="utf-8")
    with pytest.raises(A.DemoError, match=A.SESSION_FORMAT):
        A.read_session(bad)


# ============================================================================ server
@pytest.fixture
def no_outbound(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """Records (and refuses) every socket connection to anything but 127.0.0.1."""
    seen: list[Any] = []
    real = socket.socket.connect

    def connect(self: socket.socket, address: Any) -> Any:
        if not (isinstance(address, tuple) and address[0] in ("127.0.0.1", "localhost")):
            seen.append(address)
            raise OSError("outbound connection refused by the test")
        return real(self, address)

    monkeypatch.setattr(socket.socket, "connect", connect)
    return seen


def _fixture_session(**kw: Any) -> S.Session:
    sess, _ = S.build_session(S.parse_args(["--source", "fixture", "--no-realtime", *kw.get("args", [])]), ROOT)
    return sess


def _get(port: int, path: str, method: str = "GET") -> tuple[int, dict[str, str], bytes]:
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    c.request(method, path)
    r = c.getresponse()
    body = r.read()
    c.close()
    return r.status, dict(r.getheaders()), body


def _events(port: int) -> list[tuple[str, str]]:
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    c.request("GET", "/events")
    r = c.getresponse()
    assert r.status == 200 and r.getheader("Content-Type").startswith("text/event-stream")
    out: list[tuple[str, str]] = []
    name = data = None
    for raw in r:
        line = raw.decode("utf-8").rstrip("\n")
        if line.startswith("event: "):
            name = line[7:]
        elif line.startswith("data: "):
            data = line[6:]
        elif line == "" and name:
            out.append((name, data or ""))
            if name == "end":
                break
            name = data = None
    c.close()
    return out


@pytest.fixture
def running(tmp_path: Path, no_outbound: list[Any]) -> Callable[..., S.DemoServer]:
    servers: list[S.DemoServer] = []

    def start(session: S.Session, web: Path | None = None, scenes: Path | None = None) -> S.DemoServer:
        import threading

        srv = S.make_server(0, session, web or tmp_path / "web", scenes or tmp_path / "scenes.json")
        threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()
        servers.append(srv)
        return srv

    yield start
    for srv in servers:
        srv.session.stop()
        srv.shutdown()
        srv.server_close()
    assert no_outbound == []


def test_server_binds_127_0_0_1_only_and_streams_the_session(running: Callable[..., S.DemoServer],
                                                             tmp_path: Path) -> None:
    sess = _fixture_session()
    srv = running(sess)
    host, port = srv.server_address[:2]
    assert host == "127.0.0.1" and S.HOST == "127.0.0.1"
    with pytest.raises(ValueError, match="127.0.0.1 only"):
        S.DemoServer(0, sess, tmp_path, tmp_path / "x.json", host="0.0.0.0")
    assert "host" not in vars(S.parse_args(["--source", "fixture"]))  # there is no host option
    code, _, body = _get(port, "/status")
    st = json.loads(body)
    assert code == 200 and st["banner"] == "SAMPLE DATA" and st["sample"] is True and st["mode"] == "fixture"
    assert st["started"] is False  # the session starts when the page connects
    events = _events(port)
    names = [n for n, _ in events]
    assert names[0] == "meta" and names[-1] == "end" and "error" not in names
    updates = [json.loads(d) for n, d in events if n == "update"]
    assert updates == fixture()
    assert json.loads(_get(port, "/status")[2])["n_updates"] == len(updates)
    # a late page gets the whole session again
    assert [json.loads(d) for n, d in _events(port) if n == "update"] == updates


def test_server_static_scenes_restart_and_no_path_escape(running: Callable[..., S.DemoServer],
                                                         tmp_path: Path) -> None:
    web = tmp_path / "web"
    srv = running(_fixture_session(), web=web, scenes=tmp_path / "scenes.json")
    port = srv.server_address[1]
    code, hdr, body = _get(port, "/")
    assert code == 200 and b"frontend (demo/web/) is not built yet" in body  # built-in placeholder
    assert b"http://" not in body and b"https://" not in body  # no external resource
    web.mkdir()
    (web / "index.html").write_text("<p>page</p>", encoding="utf-8")
    (web / "app.js").write_text("1;", encoding="utf-8")
    assert _get(port, "/")[2] == b"<p>page</p>"
    code, hdr, _ = _get(port, "/app.js")
    assert code == 200 and hdr["Content-Type"].startswith("text/javascript")
    (tmp_path / "secret.txt").write_text("no", encoding="utf-8")
    for bad in ("/../secret.txt", "/%2e%2e/secret.txt", "/..%2fsecret.txt", "/missing.js"):
        assert _get(port, bad)[0] == 404, bad
    assert json.loads(_get(port, "/scenes")[2]) == {"scenes": []}
    # D3: /scenes checks the file and sends the scene list without paths (no longer the raw file)
    (tmp_path / "scenes.json").write_text('{"format": "vaani-demo-scenes-v1", "audio_root": "", "scenes": [{"id": '
                                          '"s1", "title": "one", "source": "fixture", "pair": false}]}',
                                          encoding="utf-8")
    assert json.loads(_get(port, "/scenes")[2]) == {"scenes": [
        {"id": "s1", "title": "one", "source": "fixture", "pair": False, "playable": True, "why_not": None}]}
    (tmp_path / "scenes.json").write_text('{"scenes": [{"id": "s1"}]}', encoding="utf-8")
    code, _, body = _get(port, "/scenes")
    assert code == 500 and json.loads(body)["scenes"] == []  # an unchecked file is refused, not passed through
    first = [json.loads(d) for n, d in _events(port) if n == "update"]
    code, _, body = _get(port, "/restart", "POST")
    assert code == 200 and json.loads(body) == {"restarted": True}
    assert [json.loads(d) for n, d in _events(port) if n == "update"] == first


def test_busy_port_is_reported_with_the_next_free_port(tmp_path: Path) -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        s.listen(1)
        busy = s.getsockname()[1]
        with pytest.raises(A.DemoError, match=rf"port {busy} on 127.0.0.1 is busy; the next free port is \d+"):
            S.make_server(busy, _fixture_session(), tmp_path, tmp_path / "s.json")


# ============================================================================ run script refusals
def _wav(path: Path, seconds: float = 4.0, sr: int = 16000) -> Path:
    t = np.arange(int(seconds * sr)) / sr
    soundfile.write(str(path), (0.1 * np.sin(2 * np.pi * 150 * t)).astype(np.float32), sr)
    return path


def _fake_ckpt(tmp_path: Path) -> Path:
    d = tmp_path / "models" / "checkpoints" / "run1" / "seed_42"
    d.mkdir(parents=True)
    (d / "best.pt").write_bytes(b"not a checkpoint")  # never a real model; refused before or at loading
    return d


def test_run_script_refuses_missing_inputs_with_exit_2(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    ck, wav = _fake_ckpt(tmp_path), _wav(tmp_path / "call.wav")
    cases = [
        (["--source", "engine", "--checkpoint", str(ck)], "needs --audio"),
        (["--source", "engine", "--audio", str(wav)], "needs --checkpoint"),
        (["--source", "engine", "--audio", str(wav), "--checkpoint", str(tmp_path / "nope")], "checkpoint not found"),
        (["--source", "engine", "--audio", str(tmp_path / "none.wav"), "--checkpoint", str(ck)], "audio file not found"),
        (["--source", "replay"], "needs --session"),
        (["--source", "replay", "--session", str(tmp_path / "x.jsonl")], "session file not found"),
        (["--source", "fixture", "--audio", str(wav)], "belong to --source engine"),
    ]
    for argv, msg in cases:
        code = S.main([*argv, "--port", "0", "--configs-dir", str(ROOT / "configs")], root=tmp_path)
        err = capsys.readouterr().err
        assert code == 2 and msg in err and err.count("\n") == 1, (argv, err)
    # real configs: safety.yaml is still null, so the engine refuses before any model is loaded
    code = S.main(["--source", "engine", "--audio", str(wav), "--checkpoint", str(ck), "--port", "0",
                   "--configs-dir", str(ROOT / "configs")], root=tmp_path)
    err = capsys.readouterr().err
    assert code == 2 and ("refused to start" in err or "best.pt" in err), err


def test_live_without_sounddevice_is_one_clear_line(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                    capsys: pytest.CaptureFixture[str]) -> None:
    real_import = builtins.__import__

    def fake_import(name: str, *a: Any, **k: Any) -> Any:
        if name == "sounddevice":
            raise ImportError("no PortAudio")
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    monkeypatch.delitem(sys.modules, "sounddevice", raising=False)
    code = S.main(["--source", "engine", "--live", "--checkpoint", str(_fake_ckpt(tmp_path)), "--port", "0",
                   "--configs-dir", str(ROOT / "configs")], root=tmp_path)
    err = capsys.readouterr().err
    assert code == 2 and "--live: microphone unavailable (ImportError)" in err and err.count("\n") == 1


# ============================================================================ matched-text pair
def test_matched_text_pair_gets_the_sentence_id_code_only(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    meta = tmp_path / "meta.csv"
    meta.write_text("clip_id,path,sentence_id\n"
                    "c1,AudioWAV/1001_s1_ANG.wav,cremad:IEO\n"
                    "c2,AudioWAV/1002_s1_SAD.wav,cremad:IEO\n"
                    "c3,AudioWAV/1003_s2_NEU.wav,cremad:TIE\n"
                    "c4,AudioWAV/1004_s3_NEU.wav,It is eleven o'clock\n", encoding="utf-8")
    a, b, c, d = (_wav(tmp_path / n) for n in ("1001_s1_ANG.wav", "1002_s1_SAD.wav", "1003_s2_NEU.wav",
                                               "1004_s3_NEU.wav"))
    assert A.lookup_sentence_id(meta, a) == A.lookup_sentence_id(meta, b) == "cremad:IEO"
    assert A.lookup_sentence_id(meta, d) is None  # text, not an id code: never returned
    assert A.lookup_sentence_id(meta, tmp_path / "unknown.wav") is None
    assert A.lookup_sentence_id(tmp_path / "missing.csv", a) is None
    ck = _fake_ckpt(tmp_path)
    code = S.main(["--source", "engine", "--audio", str(a), "--audio-b", str(c), "--checkpoint", str(ck),
                   "--metadata", str(meta), "--port", "0", "--configs-dir", str(ROOT / "configs")], root=tmp_path)
    err = capsys.readouterr().err
    assert code == 2 and "not a matched-text pair (sentence ids cremad:IEO and cremad:TIE)" in err


def test_fixture_pair_shows_two_clips_with_one_sentence_id() -> None:
    sess = _fixture_session(args=["--fixture-pair"])
    sess.start()
    sess.join(30)
    ups = sess.updates()
    assert {u["clip"] for u in ups} == {"a", "b"} and {u["sentence_id"] for u in ups} == {"sample:s01"}
    assert [c["clip"] for c in sess.status()["clips"]] == ["a", "b"]


# ============================================================================ isolation
TRAINING_ONLY_NAMES = ("adversaries", "probes", "losses", "training", "datasets", "objective", "vaani.data",
                       "loaders", "pipeline", "feature_provider", "labels", "splits", "tables", "whisper")
TRAINING_ONLY_MODULES = ("vaani.models.adversaries", "vaani.eval.probes", "vaani.models.losses",
                         "vaani.training.datasets", "vaani.training.objective", "vaani.training.labels",
                         "vaani.training.pipeline", "vaani.training.feature_provider", "vaani.training.train",
                         "vaani.data", "vaani.data.loaders", "vaani.data.tables", "vaani.data.splits")


@pytest.mark.parametrize("path", [*sorted(DEMO_DIR.glob("*.py")), ROOT / "scripts" / "run_demo.py"],
                         ids=lambda p: p.name)
def test_demo_sources_import_nothing_training_only(path: Path) -> None:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            names += [node.module or "", *(f"{node.module}.{a.name}" for a in node.names)]
        elif isinstance(node, ast.Import):
            names += [a.name for a in node.names]
    assert not [n for n in names if any(t in n.lower() for t in TRAINING_ONLY_NAMES)], names


def test_demo_package_loads_no_training_module_in_a_fresh_process() -> None:
    code = r"""
import sys
sys.path.insert(0, sys.argv[1])
import vaani.demo, vaani.demo.adapter, vaani.demo.server
from pathlib import Path
from vaani.demo import adapter as A
list(A.fixture_updates(A.read_configs(Path(sys.argv[3]))["states_mapping"], duration_s=10))
bad = [m for m in sys.argv[2].split(",") if m in sys.modules]
bad += [m for m in sys.modules if "whisper" in m.lower() or m == "sounddevice" or m.startswith("torch")]
print("BAD", bad)
sys.exit(1 if bad else 0)
"""
    r = subprocess.run([sys.executable, "-c", code, str(SRC), ",".join(TRAINING_ONLY_MODULES), str(ROOT / "configs")],
                       capture_output=True, text=True, timeout=300)
    assert r.returncode == 0 and "BAD []" in r.stdout, r.stdout + r.stderr


def test_no_demo_file_name_contains_token() -> None:
    assert not [p for p in DEMO_DIR.rglob("*") if "_token" in p.name]


# ============================================================================ safety layer untouched (keep last)
def test_zz_safety_layer_files_are_unchanged_by_this_test_run() -> None:
    after = _safety_hashes()
    listing = "\n".join(f"{name} {h}" for name, h in after.items())
    print("src/vaani/safety/ sha256 (after):\n" + listing)
    assert after == SAFETY_BEFORE, listing
    assert set(after) == {"__init__.py", "actions.py", "audit_log.py", "fsm.py", "reason_codes.py"}
