"""UI1: the paged layout of the demo page (demo/web/js/pager.js), static checks plus pure logic in Node.

Static: every section id is still in the page and is a page; pager.js is loaded (through app.js,
the page's only script); the rail has one entry per page, in page order; the source stamp is copied
into the slim header of the sticky bar; a prefers-reduced-motion rule makes the turn a cross-fade;
pages are hidden with visibility / opacity / pointer-events, never display: none; pager.js names no
safety state or action and never assigns one.

Node (skipped when node is not on PATH): pager.js parses, and its pure helpers (hash <-> page,
steps without wrap-around) behave as written. Nothing is written into the repository.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from vaani.safety.actions import ACTIONS_BY_STATE, SafetyState

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "demo" / "web"
PAGE_IDS = ["live-call", "voice-map", "audit-trail", "under-the-hood", "same-sentence", "handoff", "scope",
            "check-it"]
NODE = shutil.which("node")


def _text(rel: str) -> str:
    return (WEB / rel).read_text(encoding="utf-8")


def _main_section_ids(html: str) -> list[str]:
    main = re.search(r"<main>(.*?)</main>", html, re.S)
    assert main, "no <main>"
    return re.findall(r"""<section\b[^>]*\bid=["']([\w-]+)["']""", main.group(1))


def _css_rules(css: str) -> list[tuple[str, str]]:
    return [(s.strip(), b) for s, b in re.findall(r"([^{}]+)\{([^{}]*)\}", css)]


def test_every_section_id_is_present_and_is_a_page() -> None:
    html = _text("index.html")
    assert _main_section_ids(html) == PAGE_IDS
    for sid in PAGE_IDS:
        tag = re.search(rf"""<section\b[^>]*\bid=["']{sid}["'][^>]*>""", html).group(0)
        cls = re.search(r'class="([^"]*)"', tag).group(1).split()
        assert "page" in cls, sid
        assert html.count(f'id="{sid}"') == 1, sid


def test_pager_is_loaded_through_app_js_and_wired_to_the_jump_keys() -> None:
    assert (WEB / "js" / "pager.js").is_file()
    html = _text("index.html")
    assert re.findall(r"<script\b[^>]*\bsrc\s*=\s*[\"']([^\"']+)", html, re.I) == ["app.js"]
    app = _text("app.js")
    assert 'import { initPager } from "./js/pager.js";' in app
    assert app.count("initPager(document") == 1
    assert "if (target && pager && pager.goTo(target.id)) return;" in app
    assert 'behavior: reducedMotion.matches ? "auto" : "smooth"' in app  # the old jump stays as a fallback


def test_rail_has_one_entry_per_page_in_order() -> None:
    html = _text("index.html")
    rail = re.search(r'<nav id="page-rail" class="page-rail" aria-label="pages">(.*?)</nav>', html, re.S)
    assert rail, "no page rail"
    buttons = re.findall(r'<button type="button" data-page="([\w-]+)" data-name="([^"]+)" title="([^"]+)">(\d+)</button>',
                         rail.group(1))
    assert [b[0] for b in buttons] == PAGE_IDS
    assert [b[3] for b in buttons] == [str(i) for i in range(1, len(PAGE_IDS) + 1)]
    assert all(b[1] and b[1] in b[2] for b in buttons), "the page name is shown on hover"
    css = _text("app.css")
    assert re.search(r"body\.paged \.page-rail\s*\{[^}]*position:\s*fixed", css)
    assert re.search(r'\.page-rail button\[aria-current="page"\]', css)


def test_stamp_and_state_are_copied_into_the_slim_header() -> None:
    html = _text("index.html")
    bar = re.search(r"""<div id="topbar" class="topbar">(.*?)\n</div>""", html, re.S).group(1)
    assert '<span id="hdr-stamp" class="hdr-stamp" data-kind="wait">source: waiting</span>' in bar
    assert 'id="hdr-state"' in bar
    live = html[html.index('id="live-call"'):html.index('id="voice-map"')]
    assert 'id="stamp"' in live, "the original stamp stays in section 1"
    pager = _text("js/pager.js")
    assert 'mirror("stamp", "hdr-stamp", [["data-kind", "data-kind"], ["title", "title"]]);' in pager
    assert 'mirror("sb-state", "hdr-state", []);' in pager
    css = _text("app.css")
    assert re.search(r"body\.paged \.hdr\s*\{\s*display:\s*flex", css)
    for kind in ("sample", "wait", "replay"):
        assert re.search(rf'\.hdr-stamp\[data-kind="{kind}"\]', css), kind


def test_reduced_motion_turns_the_page_with_a_short_cross_fade() -> None:
    css = _text("app.css")
    blocks = re.findall(r"@media \(prefers-reduced-motion: reduce\)\s*\{(.*?)\n\}", css, re.S)
    ui1 = [b for b in blocks if "body.paged .page" in b]
    assert len(ui1) == 1, "one reduced-motion block for the pages"
    assert "transition-duration: 200ms !important" in ui1[0]
    assert "transition-property: opacity !important" in ui1[0]
    assert re.search(r'\[data-page-state="leaving"\]\s*\{\s*transform:\s*none !important', ui1[0])
    # the full turn: about 500 ms, ease-in-out, a 3D turn of the old page
    leave = next(b for s, b in _css_rules(css) if s == 'body.paged .page[data-page-state="leaving"]')  # the first
    assert "rotateY(" in leave and "transition-duration: 500ms" in leave and "ease-in-out" in leave
    assert "@supports not (transform: rotateY(1deg))" in css


def test_pages_are_hidden_without_display_none() -> None:
    css = _text("app.css")
    for sel, body in _css_rules(css):
        if ".page" in sel and "page-rail" not in sel:
            assert not re.search(r"display:\s*none", body), sel
    base = dict(_css_rules(css))["body.paged .page"]
    for must in ("visibility: hidden", "opacity: 0", "pointer-events: none", "position: absolute", "overflow-y: auto"):
        assert must in base, must
    pager = _text("js/pager.js")
    assert not re.search(r"\.hidden\s*=(?!=)|\.style\.display|display\s*:|\.remove\(\)", pager)


def test_pager_names_no_state_or_action_and_assigns_none() -> None:
    src = _text("js/pager.js")
    names = {s.name for s in SafetyState} | {a.name for acts in ACTIONS_BY_STATE.values() for a in acts}
    for n in names:
        assert not re.search(rf"\b{n}\b", src), n
    assert not re.search(r"""(\.|\[["'])(fsm_state|fsm_previous_state|action|distress_alert)["']?\]?\s*=(?!=)""", src)
    for never in ("fetch(", "innerHTML", "localStorage", "console.log", "download", "http"):
        assert never not in src, never


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_pager_parses_and_its_helpers_work_in_node(tmp_path: Path) -> None:
    r = subprocess.run([NODE, "--check", str(WEB / "js" / "pager.js")], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    script = tmp_path / "check.mjs"
    script.write_text(f"""
const P = await import({json.dumps((WEB / "js" / "pager.js").as_uri())});
const ids = {json.dumps(PAGE_IDS)};
const out = {{
  h3: P.pageFromHash("#page-3", ids), h1: P.pageFromHash("page-1", ids), h0: P.pageFromHash("#page-0", ids),
  h9: P.pageFromHash("#page-9", ids), id: P.pageFromHash("#handoff", ids), none: P.pageFromHash("", ids),
  bad: P.pageFromHash("#nope", ids), hash: P.pageHash(2),
  steps: [P.stepIndex(0, 1, 8), P.stepIndex(7, 1, 8), P.stepIndex(0, -1, 8), P.stepIndex(5, -1, 8)],
}};
console.log(JSON.stringify(out));
""", encoding="utf-8")
    r = subprocess.run([NODE, str(script)], capture_output=True, text=True, timeout=60, cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    out = json.loads(r.stdout)
    assert (out["h3"], out["h1"], out["h0"], out["h9"], out["id"], out["none"], out["bad"]) == (2, 0, -1, -1, 5, -1, -1)
    assert out["hash"] == "#page-3" and out["steps"] == [1, -1, -1, 4]
