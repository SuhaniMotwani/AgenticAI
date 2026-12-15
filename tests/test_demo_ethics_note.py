"""D7: the ethics and fairness note of section 6. Fixed text from demo/ethics_note.json (served read only by
GET /ethics); the fairness numbers come only from demo/evidence.json, and the page shows "pending" for null
and never fills a number. The note's claims about the action types are checked against the safety code
(read only). No real model is loaded; no file in the repository is written (temporary folders only)."""

from __future__ import annotations

import http.client
import json
import re
import shutil
import subprocess
import threading
from pathlib import Path
from typing import Any

import pytest

from vaani.demo import adapter as A
from vaani.demo import server as S
from vaani.safety.actions import ACTIONS_BY_STATE, ESCALATION_CLASS, SafetyState

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "demo" / "web"
CONFIGS = ROOT / "configs"
NOTE = ROOT / "demo" / "ethics_note.json"
NODE = shutil.which("node")
FAIRNESS_KEYS = ["fairness_distress_recall_gap_gender", "fairness_uar_gap_gender",
                 "fairness_distress_recall_gap_age_30_49_vs_under_30", "fairness_distress_recall_drop_phone"]


@pytest.fixture
def port():
    sess = S.Session(S.SessionInfo("replay", None, notes=["test stand-in"]), lambda e, s: None)
    srv = S.make_server(0, sess, WEB, ROOT / "demo" / "no-scenes.json", configs_dir=CONFIGS, probe=False)
    srv.realtime = False
    threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()
    yield srv.server_address[1]
    for s in srv.all_sessions():
        s.stop()
    srv.shutdown()
    srv.server_close()


def _get(port: int, path: str) -> tuple[int, Any]:
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    try:
        c.request("GET", path)
        r = c.getresponse()
        return r.status, json.loads(r.read())
    finally:
        c.close()


# ============================================================================ the note file
def test_note_says_how_the_handoff_is_enforced_and_how_fairness_is_measured() -> None:
    d = S.read_ethics_note(NOTE)
    text = " ".join(it["text"] for it in d["items"])
    for must in ("action type", "src/vaani/safety/actions.py", "LatchAction", "HandoffAction", "escalation",
                 "gender", "age band", "codec", "TEST speakers", "demo/evidence.json", "pending"):
        assert must in text, must
    assert not re.search(r"\d", text.replace("src/vaani", "")), "the note fills no number"
    assert d["fairness_keys"] == FAIRNESS_KEYS


def test_the_notes_action_type_claim_matches_the_safety_code() -> None:
    for state in (SafetyState.DISTRESS_LATCH, SafetyState.HANDOFF):
        members = {a.value for a in ACTIONS_BY_STATE[state]}
        assert not members & ESCALATION_CLASS, state
    assert ACTIONS_BY_STATE[SafetyState.DISTRESS_LATCH].__name__ == "LatchAction"
    assert ACTIONS_BY_STATE[SafetyState.HANDOFF].__name__ == "HandoffAction"


def test_fairness_items_are_in_both_evidence_files_and_all_null() -> None:
    for name in ("evidence.json", "evidence.example.json"):
        items = json.loads((ROOT / "demo" / name).read_text(encoding="utf-8"))["items"]
        for k in FAIRNESS_KEYS:
            assert k in items, (name, k)
            assert all(v is None for f, v in items[k].items() if f != "label"), (name, k)
    assert S.read_evidence(ROOT / "demo" / "evidence.json", ROOT / "demo" / "evidence.example.json")["items"]


def test_a_broken_note_is_refused(tmp_path: Path) -> None:
    good = json.loads(NOTE.read_text(encoding="utf-8"))
    p = tmp_path / "ethics_note.json"
    for bad in ({**good, "format": "other"}, {**good, "items": [{"what": "x"}]}, {**good, "fairness_keys": "x"},
                {k: v for k, v in good.items() if k != "fairness_keys"}):
        p.write_text(json.dumps(bad), encoding="utf-8")
        with pytest.raises(A.DemoError):
            S.read_ethics_note(p)
    p.write_text("not json", encoding="utf-8")
    with pytest.raises(A.DemoError):
        S.read_ethics_note(p)


# ============================================================================ the route and the page
def test_ethics_route_serves_the_note_read_only(port: int) -> None:
    code, d = _get(port, "/ethics")
    assert code == 200 and d == S.read_ethics_note(NOTE)


def test_section_6_holds_the_note_and_fills_no_number() -> None:
    html = (WEB / "index.html").read_text(encoding="utf-8")
    sec = re.search(r'<section\b[^>]*\bid="handoff"[^>]*>(.*?)</section>', html, re.S).group(1)
    block = re.search(r'<div class="ethics-note">(.*?)\n  </div>', sec, re.S).group(1)
    assert 'id="ethics-note"' in block and 'id="ethics-fairness"' in block
    visible = re.sub(r"<[^>]*>", " ", re.sub(r"<!--.*?-->", "", block, flags=re.S))  # the text, not the tags
    assert not re.search(r"\d", visible), "no number written into the page"
    app = (WEB / "app.js").read_text(encoding="utf-8")
    assert 'renderEthicsNote($("ethics-note"), $("ethics-fairness"), note, ev)' in app
    assert "setupEthicsNote();" in app and 'get("/ethics")' in app and 'get("/evidence")' in app


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_fairness_rows_are_pending_until_filled_in_node(tmp_path: Path) -> None:
    mod = (WEB / "js" / "safety-panels.js").as_uri()
    note = S.read_ethics_note(NOTE)
    ev = json.loads((ROOT / "demo" / "evidence.json").read_text(encoding="utf-8"))
    filled = json.loads(json.dumps(ev))  # TEST values in memory only
    filled["items"]["fairness_uar_gap_gender"].update(value=0.1, ci_low=-0.2, ci_high=0.3, source_file="f.md")
    script = tmp_path / "check.mjs"
    script.write_text(f"""
const P = await import({json.dumps(mod)});
const note = {json.dumps(note)};
const out = {{}};
out.rows = P.evidenceRows(P.fairnessEvidence(note, {json.dumps(ev)}));
out.filled = P.evidenceRows(P.fairnessEvidence(note, {json.dumps(filled)}));
out.missing = P.evidenceRows(P.fairnessEvidence(note, {{items: {{}}}}));
out.none = P.evidenceRows(P.fairnessEvidence(null, {json.dumps(ev)}));
console.log(JSON.stringify(out));
""", encoding="utf-8")
    r = subprocess.run([NODE, str(script)], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    out = json.loads(r.stdout)
    assert [x["key"] for x in out["rows"]] == FAIRNESS_KEYS
    assert all(x["text"] == "pending" and x["ci"] is None and x["source"] is None for x in out["rows"])
    got = {x["key"]: x for x in out["filled"]}
    assert (got["fairness_uar_gap_gender"]["text"], got["fairness_uar_gap_gender"]["ci"]) == ("0.1", "95% CI -0.2 to 0.3")
    assert all(x["text"] == "pending" for k, x in got.items() if k != "fairness_uar_gap_gender")
    assert [x["text"] for x in out["missing"]] == ["pending"] * len(FAIRNESS_KEYS)
    assert out["none"] == []
