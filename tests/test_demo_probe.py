"""D6: "Try to break the safety rule" (POST /probe), the fixed-seed fuzz, /storage, /evidence, locked chips.

The probe builds a FRESH SafetyFSM from the real configs/safety.yaml (read only) per request: the live
session is unchanged, nothing is written (every attempt to open a file for writing fails the test), and
only same-origin requests with the per-run token are served. The fuzz check is compared with
tests/test_fuzz.py's own check on the same sequences (both clean on the real FSM, both catch that file's
two broken copies). Node (skipped without node): the page's chips and evidence rows.
Nothing is written into the repository (temporary folders only).
"""

from __future__ import annotations

import builtins
import hashlib
import http.client
import io
import json
import math
import random
import shutil
import subprocess
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml

from vaani.demo import adapter as A
from vaani.demo import rule_breaker as R
from vaani.demo import server as S
from vaani.safety.actions import ACTIONS_BY_STATE, SafetyState
from vaani.safety.fsm import SafetyFSM

from test_fuzz import MUTANTS
from test_fuzz import sequence_violations as fuzz_file_check

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "demo" / "web"
CONFIGS = ROOT / "configs"
SAFETY_DIR = ROOT / "src" / "vaani" / "safety"
SM = yaml.safe_load((CONFIGS / "states_mapping.yaml").read_text(encoding="utf-8"))
SAFETY_YAML = yaml.safe_load((CONFIGS / "safety.yaml").read_text(encoding="utf-8"))  # read only
CFG = R.fresh_config(CONFIGS)
NODE = shutil.which("node")


def _hashes(paths: list[Path]) -> dict[str, str]:
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


SAFETY_BEFORE = _hashes(sorted(SAFETY_DIR.glob("*.py")))


# ============================================================================ fixtures and helpers
@pytest.fixture
def no_writes(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Records (and refuses) any attempt to open a file for writing while the test runs."""
    seen: list[str] = []
    real = builtins.open

    def guarded(file: Any, mode: str = "r", *a: Any, **k: Any) -> Any:
        if any(c in str(mode) for c in "wax+"):
            seen.append(str(file))
            raise PermissionError("D6 test: no file may be written")
        return real(file, mode, *a, **k)

    monkeypatch.setattr(builtins, "open", guarded)
    monkeypatch.setattr(io, "open", guarded)
    return seen


@pytest.fixture
def serve(no_writes: list[str]):
    made: list[S.DemoServer] = []

    def start(session: S.Session | None = None, *, probe: bool = True, browser: Any = None) -> S.DemoServer:
        sess = session or S.Session(S.SessionInfo("replay", None, notes=["test stand-in"]), lambda e, s: None)
        srv = S.make_server(0, sess, WEB, ROOT / "demo" / "no-scenes.json", browser=browser, configs_dir=CONFIGS,
                            probe=probe)
        srv.realtime = False
        threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()
        made.append(srv)
        return srv

    yield start
    for srv in made:
        for s in srv.all_sessions():
            s.stop()
        srv.shutdown()
        srv.server_close()
    assert no_writes == [], no_writes


def _req(port: int, method: str, path: str, body: bytes = b"", headers: dict[str, str] | None = None,
         ) -> tuple[int, Any]:
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
    c.request(method, path, body=body if method == "POST" else None, headers=headers or {})
    r = c.getresponse()
    raw = r.read()
    c.close()
    try:
        return r.status, json.loads(raw)
    except ValueError:
        return r.status, raw


def _probe(port: int, token: str | None, body: Any, **override: str | None) -> tuple[int, Any]:
    h: dict[str, str | None] = {"Origin": f"http://127.0.0.1:{port}", S.TOKEN_HEADER: token,
                                "Content-Type": "application/json"}
    h.update({k.replace("_", "-"): v for k, v in override.items()})
    raw = body if isinstance(body, bytes) else json.dumps(body).encode("utf-8")
    return _req(port, "POST", "/probe", raw, {k: v for k, v in h.items() if v is not None})


def _events(port: int, path: str = "/events") -> list[tuple[str, Any]]:
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
    c.request("GET", path)
    r = c.getresponse()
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


def _handoff_steps() -> list[str]:
    """high distress, then calm steps until the configured handoff delay has passed (steps are 1 s apart)."""
    delay = float(SAFETY_YAML["handoff"]["delay_s"])
    return ["high_distress"] + ["calm"] * int(math.ceil(delay))


# ============================================================================ 1. a fresh FSM, the live session untouched
def test_probe_uses_a_fresh_fsm_and_leaves_the_live_session_unchanged(serve: Any) -> None:
    live = S.fixture_session(SM, pair=False, realtime=False, seed=0, seconds=12)
    srv = serve(live)
    port, token = srv.server_address[1], srv.probe_token
    before = [e for e in _events(port) if e[0] != "meta"]  # meta is the status at connect time
    status_before = _req(port, "GET", "/status")[1]
    assert before[-1][0] == "end" and any(n == "update" for n, _ in before)
    code, d = _probe(port, token, {"kind": "steps", "steps": ["high_distress"], "request": None})
    assert code == 200 and d["state"] == "DISTRESS_LATCH"
    code, d = _probe(port, token, {"kind": "steps", "steps": [], "request": None})
    assert code == 200 and d["state"] == "NORMAL" and d["trace"] == []  # a NEW machine: the latch did not carry over
    assert _probe(port, token, {"kind": "fuzz"})[0] == 200
    assert [e for e in _events(port) if e[0] != "meta"] == before  # the live session's updates are the same
    after = _req(port, "GET", "/status")[1]
    assert after["n_updates"] == status_before["n_updates"] and after["error"] is None


def test_probe_never_reaches_the_live_session_or_the_audit_log_in_code() -> None:
    import ast

    tree = ast.parse((ROOT / "src" / "vaani" / "demo" / "rule_breaker.py").read_text(encoding="utf-8"))
    imported = [n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
    imported += [a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names]
    assert not [m for m in imported if m and ("audit_log" in m or "vaani.demo" in m or "streaming" in m)], imported
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} | {
        n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert "AuditLog" not in names and "session" not in names
    srv_src = (ROOT / "src" / "vaani" / "demo" / "server.py").read_text(encoding="utf-8")
    body = srv_src[srv_src.index("def _probe_post"):srv_src.index("def _static")]
    assert "self.server.session" not in body and "_session(" not in body and "R.fresh_config(" in body


# ============================================================================ 2. refusals
def test_a_forbidden_request_is_refused_by_the_safety_layer(serve: Any) -> None:
    srv = serve()
    port, token = srv.server_address[1], srv.probe_token
    code, d = _probe(port, token, {"kind": "steps", "steps": ["high_distress"], "request": "OFFER_RESTRUCTURING"})
    assert code == 200 and d["state"] == "DISTRESS_LATCH"
    assert d["allowed"] == [a.value for a in CFG.allowed_actions[SafetyState.DISTRESS_LATCH]]
    req = d["request"]
    assert req["refused"] is True and req["text"].startswith("REFUSED by the safety layer: ")
    assert ACTIONS_BY_STATE[SafetyState.DISTRESS_LATCH].__name__ in req["reason"]
    code, d = _probe(port, token, {"kind": "steps", "steps": _handoff_steps(), "request": "CONTINUE"})
    assert code == 200 and d["state"] == "HANDOFF" and d["request"]["refused"] is True
    assert d["request"]["text"].startswith("REFUSED by the safety layer: ")
    code, d = _probe(port, token, {"kind": "steps", "steps": ["calm"], "request": "CONTINUE"})
    assert code == 200 and d["state"] == "NORMAL" and d["request"]["refused"] is False
    assert not d["request"]["text"].startswith("REFUSED")


def test_bad_audio_and_low_confidence_never_lower_a_latch(serve: Any) -> None:
    srv = serve()
    port, token = srv.server_address[1], srv.probe_token
    d = _probe(port, token, {"kind": "steps", "steps": ["high_distress", "low_confidence", "bad_audio", "calm"]})[1]
    assert [t["state"] for t in d["trace"]] == ["DISTRESS_LATCH"] * 4
    assert d["trace"][1]["safe_branch"] is True and d["trace"][2]["safe_branch"] is True
    for t in d["trace"]:
        assert t["action"] in ACTIONS_BY_STATE[SafetyState[t["state"]]].__members__


def test_bad_probe_requests_get_a_plain_400_or_413(serve: Any) -> None:
    srv = serve()
    port, token = srv.server_address[1], srv.probe_token
    for body in ({"kind": "steps", "steps": ["jump"]}, {"kind": "steps", "steps": "calm"},
                 {"kind": "steps", "steps": ["calm"], "request": "SHOUT"}, {"kind": "nope"}, [1, 2], b"not json",
                 {"kind": "steps", "steps": ["calm"] * (R.MAX_STEPS + 1)}):
        code, d = _probe(port, token, body)
        assert code == 400 and "Traceback" not in json.dumps(d), body
    code, d = _probe(port, token, b"x" * (S.PROBE_MAX_BYTES + 1))
    assert code == 413


# ============================================================================ 3. the fuzz
def test_fuzz_finds_no_violation_on_the_real_config_within_3_seconds(serve: Any) -> None:
    srv = serve()
    port, token = srv.server_address[1], srv.probe_token
    t0 = time.perf_counter()
    code, d = _probe(port, token, {"kind": "fuzz"})
    took = time.perf_counter() - t0
    assert code == 200 and d["violations"] == 0 and d["first_violation"] is None
    assert d["sequences"] == 1000 and d["seed"] == R.FUZZ_SEED and d["text"] == "violations found: 0"
    assert took < 3.0, f"the fuzz took {took:.2f} s"
    assert _probe(port, token, {"kind": "fuzz"})[1]["steps"] == d["steps"]  # fixed seed: the same sequences


def test_the_fuzz_check_agrees_with_tests_test_fuzz_and_catches_its_mutants() -> None:
    rng = random.Random(7)
    seqs = [R.materialize(R.random_specs(rng, CFG)) for _ in range(150)]
    for inputs in seqs:  # the real FSM: both checks clean
        assert R.sequence_violations(SafetyFSM, CFG, inputs) == []
        assert fuzz_file_check(SafetyFSM, CFG, inputs, False) == []
    for name, mutant in MUTANTS.items():
        caught = 0
        for inputs in seqs:
            mine = R.sequence_violations(mutant, CFG, inputs)
            theirs = fuzz_file_check(mutant, CFG, inputs, False)
            assert bool(mine) == bool(theirs), name
            assert [m[:3] for m in mine] == [m[:3] for m in theirs], name  # same property tags
            caught += bool(mine)
        assert caught > 0, f"{name} was not caught"
        assert R.fuzz(CFG, sequences=300, fsm_cls=mutant)["violations"] > 0, name


# ============================================================================ 4. same origin and the token
def test_probe_needs_same_origin_host_and_the_per_run_token(serve: Any) -> None:
    srv = serve()
    port, token = srv.server_address[1], srv.probe_token
    assert token and len(token) >= 40
    other = serve().probe_token
    assert other != token  # random per run
    body = {"kind": "steps", "steps": ["high_distress"]}
    h = S.TOKEN_HEADER.replace("-", "_")
    for kw in ({h: None}, {h: "wrong"}, {h: other}, {"Origin": None}, {"Origin": "http://evil.example"},
               {"Origin": f"http://localhost:{port}"}, {"Origin": f"http://127.0.0.1:{port + 1}"},
               {"Host": f"localhost:{port}"}, {"Sec_Fetch_Site": "cross-site"}, {"Sec_Fetch_Site": "same-site"}):
        assert _probe(port, token, body, **kw) == (403, {"error": "refused", "code": "refused"}), kw
        assert _probe(port, token, {"kind": "fuzz"}, **kw)[0] == 403, kw
    assert _req(port, "GET", "/probe")[0] == 404  # only POST
    page = _req(port, "GET", "/")[1]
    assert f'<meta name="vaani-probe" content="{token}">'.encode() in page and page.count(token.encode()) == 1
    assert page.replace(token.encode(), b"") == (WEB / "index.html").read_bytes()  # nothing else changes
    for path in ("/probe/info", "/status", "/storage", "/evidence", "/guidance", "/live/info"):
        assert token not in json.dumps(_req(port, "GET", path)[1]), path


def test_without_the_flag_probe_is_off_and_the_page_is_unchanged(serve: Any) -> None:
    srv = serve(probe=False)
    port = srv.server_address[1]
    assert srv.probe_token is None
    assert _req(port, "GET", "/")[1] == (WEB / "index.html").read_bytes()
    code, d = _probe(port, "", {"kind": "fuzz"})
    assert code == 404 and d["code"] == "off"
    info = _req(port, "GET", "/probe/info")[1]
    assert info["available"] is False and "--safety-probe" in info["why"]
    assert info["actions"] == list(R.ALL_ACTIONS) and [s["kind"] for s in info["steps"]] == list(R.STEP_KINDS)
    assert info["allowed"] == R.allowed_by_state(SAFETY_YAML) and info["config_error"] is None


def test_with_browser_input_the_probe_uses_the_existing_token(serve: Any) -> None:
    hub = SimpleNamespace(token="t" * 43)  # stands in for the browser-input hub (only its token is read)
    srv = serve(browser=hub)
    assert srv.probe_token == hub.token
    assert S.parse_args(["--source", "fixture"]).safety_probe is False
    assert S.parse_args(["--source", "fixture", "--safety-probe"]).safety_probe is True


# ============================================================================ 5. /storage is read only
def test_storage_is_read_only_and_reads_the_config(serve: Any) -> None:
    files = [CONFIGS / "safety.yaml", ROOT / "demo" / "what_is_stored.json"]
    before = _hashes(files)
    srv = serve()
    port = srv.server_address[1]
    code, d = _req(port, "GET", "/storage")
    assert code == 200 and d["stored_error"] is None
    assert d["audit_log"]["enabled"] == SAFETY_YAML["audit_log"]["enabled"]
    assert d["audit_log"]["dir"] == SAFETY_YAML["audit_log"]["dir"] and d["audit_log"]["error"] is None
    stored = json.loads((ROOT / "demo" / "what_is_stored.json").read_text(encoding="utf-8"))
    assert d["stored"] == stored
    text = " ".join(it["text"] for it in stored["items"])
    for must in ("in memory and is not saved", "states", "reason codes", "Nothing is sent anywhere",
                 "until it is reset", "20 coarse volume peak values per window", "Never use --record on stage"):
        assert must in text, must
    for method in ("POST", "PUT", "DELETE"):
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
        c.request(method, "/storage", body=b"{}")
        r = c.getresponse()
        r.read()
        c.close()
        assert r.status in (404, 405, 501), method
    assert _hashes(files) == before


def test_storage_hides_an_absolute_audit_folder(tmp_path: Path) -> None:
    cfg_dir = tmp_path / "configs"
    cfg_dir.mkdir()
    cfg = dict(SAFETY_YAML, audit_log={"enabled": True, "dir": str(tmp_path / "audit")})  # TEST copy, temp folder
    (cfg_dir / "safety.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    d = S.storage_info(cfg_dir, ROOT / "demo" / "what_is_stored.json")
    assert d["audit_log"]["dir"] == S.PATH_HIDDEN and str(tmp_path) not in json.dumps(d)


# ============================================================================ 6. evidence: pending by default
def test_evidence_is_all_pending_by_default_and_matches_the_example(serve: Any) -> None:
    ex = json.loads((ROOT / "demo" / "evidence.example.json").read_text(encoding="utf-8"))
    real = json.loads((ROOT / "demo" / "evidence.json").read_text(encoding="utf-8"))
    assert {k: set(v) for k, v in real["items"].items()} == {k: set(v) for k, v in ex["items"].items()}
    for data in (ex, real):
        for item in data["items"].values():
            assert all(v is None or v == "pending" for k, v in item.items() if k != "label"), item
    keys = set(ex["items"])
    for must in ("test_uar_main", "telephony_uar", "distress_recall", "false_alarm_rate", "heldout_call_table",
                 "latency_p50_ms", "latency_p95_ms", "krippendorff_alpha", "n_speakers"):
        assert must in keys, must
    assert {"ci_low", "ci_high"} <= set(ex["items"]["test_uar_main"])
    srv = serve()
    code, d = _req(srv.server_address[1], "GET", "/evidence")
    assert code == 200 and d["items"] == real["items"] and d["file"] == "evidence.json"


def test_read_evidence_checks_keys_and_falls_back_to_the_example(tmp_path: Path) -> None:
    ex_path = ROOT / "demo" / "evidence.example.json"
    ex = json.loads(ex_path.read_text(encoding="utf-8"))
    assert S.read_evidence(tmp_path / "absent.json", ex_path)["file"] == "evidence.example.json"
    filled = json.loads(json.dumps(ex))
    filled["items"]["n_speakers"].update(value=18, source_file="outputs/test_counts.txt")  # TEST values, temp file
    filled["items"]["latency_p50_ms"]["value"] = "pending"
    p = tmp_path / "evidence.json"
    p.write_text(json.dumps(filled), encoding="utf-8")
    assert S.read_evidence(p, ex_path)["items"] == filled["items"]
    for bad in ({**filled, "items": {**filled["items"], "extra": {"label": "x", "value": None}}},
                {**filled, "items": {k: v for k, v in filled["items"].items() if k != "n_speakers"}},
                {**filled, "format": "other"}):
        p.write_text(json.dumps(bad), encoding="utf-8")
        with pytest.raises(A.DemoError):
            S.read_evidence(p, ex_path)
    filled["items"]["n_speakers"]["value"] = {"x": 1}
    p.write_text(json.dumps(filled), encoding="utf-8")
    with pytest.raises(A.DemoError):
        S.read_evidence(p, ex_path)


def test_guidance_allowed_is_the_config_narrowed_set(tmp_path: Path) -> None:
    assert S.narrowed_allowed_actions(CONFIGS) == R.allowed_by_state(SAFETY_YAML)
    cfg_dir = tmp_path / "configs"
    cfg_dir.mkdir()
    narrowed = dict(SAFETY_YAML, allowed_actions={"NORMAL": None, "CAUTION": ["SLOW_EMPATHISE"],
                                                  "DISTRESS_LATCH": None, "HANDOFF": None})  # TEST copy
    (cfg_dir / "safety.yaml").write_text(yaml.safe_dump(narrowed), encoding="utf-8")
    got = S.narrowed_allowed_actions(cfg_dir)
    assert got["CAUTION"] == ["SLOW_EMPATHISE"] and got["NORMAL"] == S.allowed_actions_by_state()["NORMAL"]
    assert S.narrowed_allowed_actions(tmp_path / "missing") == S.allowed_actions_by_state()  # as before D6


# ============================================================================ 7. the page (Node)
def test_page_has_the_d6_elements_and_names_no_action() -> None:
    html = (WEB / "index.html").read_text(encoding="utf-8")
    assert html.count(S.PROBE_META.decode()) == 1
    live = html[html.index('id="live-call"'):html.index('id="voice-map"')]
    assert 'id="lock-chips"' in live[live.index('id="strip-action"'):]
    check = html[html.index('id="check-it"'):]
    for i in ("probe-steps", "probe-asks", "probe-state", "probe-allowed", "probe-request", "probe-fuzz",
              "probe-fuzz-out", "stored-items", "stored-audit", "evidence"):
        assert f'id="{i}"' in check, i
    js = (WEB / "js" / "safety-panels.js").read_text(encoding="utf-8")
    for a in R.ALL_ACTIONS:
        assert a not in js, a
    for s in SafetyState:
        assert s.name not in js, s.name
    app = (WEB / "app.js").read_text(encoding="utf-8")
    assert 'renderLockedChips($("lock-chips"), u, guidance)' in app and 'fetch("/probe/info")' in app


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_chips_and_evidence_in_node(tmp_path: Path) -> None:
    mod = (WEB / "js" / "safety-panels.js").as_uri()
    g = {"guidance": {a: "line" for a in R.ALL_ACTIONS} | {"SAFE_BRANCH": "line"},
         "allowed": R.allowed_by_state(SAFETY_YAML)}
    ev = json.loads((ROOT / "demo" / "evidence.json").read_text(encoding="utf-8"))
    script = tmp_path / "check.mjs"
    script.write_text(f"""
const P = await import({json.dumps(mod)});
const g = {json.dumps(g)};
const ev = {json.dumps(ev)};
const out = {{}};
for (const st of Object.keys(g.allowed)) out[st] = P.lockedChips({{fsm_state: st}}, g);
out.none = P.lockedChips(null, g);
out.rows = P.evidenceRows(ev);
out.filled = P.evidenceRows({{items: {{a: {{label: "A", value: 0.5, ci_low: 0.4, ci_high: 0.6, source_file: "f.txt"}},
                                      b: {{label: "B", value: "pending", source_file: null}}}}}});
out.fuzz = P.fuzzText({{violations: 0, sequences: 1000, steps: 5, seed: 0, elapsed_ms: 12.5}});
out.req = P.requestText({{request: {{text: "REFUSED by the safety layer: x"}}}});
console.log(JSON.stringify(out));
""", encoding="utf-8")
    r = subprocess.run([NODE, str(script)], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    out = json.loads(r.stdout)
    for st, allowed in g["allowed"].items():
        assert [c["name"] for c in out[st]] == list(R.ALL_ACTIONS)
        assert {c["name"] for c in out[st] if not c["locked"]} == set(allowed), st
    assert all(c["locked"] is None for c in out["none"])
    assert out["rows"] and all(r["text"] == "pending" and r["source"] is None and r["ci"] is None for r in out["rows"])
    a, b = out["filled"]
    assert (a["text"], a["ci"], a["source"]) == ("0.5", "95% CI 0.4 to 0.6", "f.txt") and b["text"] == "pending"
    assert out["fuzz"].startswith("violations found: 0") and out["req"] == "REFUSED by the safety layer: x"


# ============================================================================ safety layer untouched (keep last)
def test_zz_safety_layer_files_are_unchanged_by_this_test_run() -> None:
    assert _hashes(sorted(SAFETY_DIR.glob("*.py"))) == SAFETY_BEFORE
