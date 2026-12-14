"""Demo frontend (demo/web/): static checks, plus logic checks run in Node when it is installed.

Static: the files exist; nothing is loaded from outside demo/web (no http(s) URL, no off-site
script / stylesheet / import); the design rules that can be checked from source (one palette
defined once, no purple, contrast >= 4.5:1 for text colours, font sizes >= 16 px and key figures
>= 28 px, reduced motion respected, no emoji, no shadows / blur / rounded cards); the page
never hard-codes or assigns a safety state or action.

Node (skipped when node is not on PATH): every script parses, and the pure modules (text,
store, patterns) are run on the SAMPLE fixture updates generated in code here.

Server: ``?source=fixture`` serves the SAMPLE fixture whatever --source the server runs with.
Nothing is written into the repository (temporary folders only).
"""

from __future__ import annotations

import colorsys
import hashlib
import http.client
import importlib.util
import json
import re
import shutil
import socket
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

import pytest
import yaml

from vaani.demo import adapter as A
from vaani.demo import server as S

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "demo" / "web"
SAFETY_DIR = ROOT / "src" / "vaani" / "safety"
SM = yaml.safe_load((ROOT / "configs" / "states_mapping.yaml").read_text(encoding="utf-8"))

MODULES = ("format.js", "store.js", "patterns.js", "roll.js", "plane.js", "panels.js", "header.js", "stream.js",
           "hood.js", "pair.js")
REQUIRED = ("index.html", "app.css", "app.js", *(f"js/{m}" for m in MODULES))
STATIONS = ("NORMAL", "CAUTION", "DISTRESS_LATCH", "HANDOFF")
ACTIONS = ("CONTINUE", "SLOW_EMPATHISE", "OFFER_RESTRUCTURING", "HAND_OFF")
# typographic characters allowed besides ASCII (no emoji, no icon glyphs)
ALLOWED_NON_ASCII = set("·−→–—…")


def _safety_hashes() -> dict[str, str]:
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(SAFETY_DIR.glob("*.py"))}


SAFETY_BEFORE = _safety_hashes()


def web_files() -> list[Path]:
    return sorted(p for p in WEB.rglob("*") if p.is_file())


def text(rel: str) -> str:
    return (WEB / rel).read_text(encoding="utf-8")


def js_files() -> list[Path]:
    return sorted(WEB.rglob("*.js"))


def css_root_vars() -> dict[str, str]:
    m = re.search(r":root\s*\{(.*?)\n\}", text("app.css"), re.S)
    assert m, "app.css has no :root block"
    return dict(re.findall(r"(--[\w-]+)\s*:\s*([^;]+);", m.group(1)))


def hex_rgb(h: str) -> tuple[float, float, float]:
    h = h.strip().lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    return tuple(int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))  # type: ignore[return-value]


def luminance(h: str) -> float:
    def lin(c: float) -> float:
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4
    r, g, b = (lin(c) for c in hex_rgb(h))
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast(a: str, b: str) -> float:
    la, lb = sorted((luminance(a), luminance(b)), reverse=True)
    return (la + 0.05) / (lb + 0.05)


# ============================================================================ files and URLs
def test_frontend_files_exist() -> None:
    missing = [r for r in REQUIRED if not (WEB / r).is_file()]
    assert not missing, missing
    assert {p.suffix for p in web_files()} <= {".html", ".css", ".js"}, "only page sources in demo/web"


def test_no_external_url_anywhere_in_demo_web() -> None:
    bad = []
    for p in web_files():
        for n, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            if re.search(r"https?://", line, re.I):
                # only inside a comment explicitly marked "allowed:"
                if not re.search(r"(//|/\*|<!--).*allowed:", line):
                    bad.append(f"{p.relative_to(WEB)}:{n}")
            if re.search(r"""["'`(]\s*//[\w.-]+""", line):  # protocol-relative //host
                bad.append(f"{p.relative_to(WEB)}:{n} protocol-relative URL")
    assert not bad, bad


def test_html_loads_only_local_files() -> None:
    html = text("index.html")
    scripts = re.findall(r"<script\b[^>]*\bsrc\s*=\s*[\"']([^\"']+)", html, re.I)
    assert scripts == ["app.js"], scripts
    assert not re.search(r"<script\b(?![^>]*\bsrc=)[^>]*>\s*\S", html), "no inline script in the page"
    refs = re.findall(r"\b(?:src|href)\s*=\s*[\"']([^\"']*)", html, re.I)
    for ref in refs:
        if ref == "data:,":  # the empty favicon (stops the browser asking for /favicon.ico)
            continue
        if ref.startswith("#"):  # an in-page section link: its target must exist on the page
            assert re.search(rf"""\bid=["']{re.escape(ref[1:])}["']""", html), f"{ref} has no target"
            continue
        assert ":" not in ref and not ref.startswith("//"), ref
        assert (WEB / ref).is_file(), f"{ref} does not exist in demo/web"


def test_css_imports_nothing() -> None:
    css = text("app.css")
    assert "@import" not in css and "@font-face" not in css
    assert not re.search(r"url\s*\(", css), "no url() of any kind (no fonts, no images)"


def test_js_imports_resolve_inside_demo_web() -> None:
    for p in js_files():
        src = p.read_text(encoding="utf-8")
        specs = re.findall(r"""\bimport\b[^;]*?\bfrom\s*["']([^"']+)["']""", src, re.S)
        specs += re.findall(r"""\bimport\s*\(\s*["']([^"']+)""", src)
        for spec in specs:
            assert spec.startswith("./"), f"{p.name}: {spec} (only relative imports)"
            assert (p.parent / spec).resolve().is_file(), f"{p.name}: {spec} not found"
        assert "importScripts" not in src and "WebSocket" not in src
    app = text("app.js")
    assert '"/events' in app.replace("`", '"') and '"/restart' in app.replace("`", '"')


def test_no_emoji_or_icon_glyphs() -> None:
    for p in web_files():
        odd = {c for c in p.read_text(encoding="utf-8") if ord(c) > 127 and c not in ALLOWED_NON_ASCII}
        assert not odd, (p.name, sorted(odd))


def test_no_demo_web_file_name_contains_token() -> None:
    assert not [p for p in WEB.rglob("*") if "_token" in p.name]


# ============================================================================ design rules
def test_palette_is_defined_once_and_has_no_purple() -> None:
    css = text("app.css")
    root = re.search(r":root\s*\{.*?\n\}", css, re.S).group(0)
    outside = css.replace(root, "")
    assert not re.findall(r"#[0-9a-fA-F]{3,8}\b", outside), "colours only as variables from :root"
    assert not re.search(r"\b(rgba?|hsla?)\s*\(", css)
    for p in [*js_files(), WEB / "index.html"]:
        src = p.read_text(encoding="utf-8")
        assert not re.search(r"""["'`]#[0-9a-fA-F]{3,8}\b""", src), f"{p.name} holds a colour literal"
        assert not re.search(r"\b(rgba?|hsla?)\s*\(", src), p.name
    colours = {k: v for k, v in css_root_vars().items() if v.startswith("#")}
    assert len(colours) == 9, colours
    reds = []
    for name, h in colours.items():
        hue, sat, _ = colorsys.rgb_to_hsv(*hex_rgb(h))
        assert not (0.65 <= hue <= 0.92 and sat > 0.15), f"{name} {h} is blue-purple / purple"
        if sat > 0.5:
            reds.append(name)
    assert reds == ["--signal"], f"exactly one saturated (signal) colour: {reds}"


def test_text_colours_have_contrast_4_5() -> None:
    v = css_root_vars()
    for fg in ("--ink", "--ink-soft", "--muted", "--signal"):
        for bg in ("--paper", "--paper-hi", "--muted-wash"):
            assert contrast(v[fg], v[bg]) >= 4.5, (fg, bg, round(contrast(v[fg], v[bg]), 2))
    for fill in ("--signal", "--muted", "--ink"):  # text written on solid fills (ribbon, stations, buttons)
        assert contrast(v["--paper-hi"], v[fill]) >= 4.5, fill


def test_fonts_are_system_stacks_only() -> None:
    v = css_root_vars()
    assert v["--serif"].rstrip().endswith("serif") and v["--mono"].rstrip().endswith("monospace")
    for decl in re.findall(r"font-family\s*:\s*([^;]+);", text("app.css")):
        assert decl.strip() in ("var(--serif)", "var(--mono)"), decl


def test_font_sizes_are_large_enough() -> None:
    css = text("app.css")
    sizes = re.findall(r"font-size\s*:\s*([^;]+);", css)
    assert sizes
    for s in sizes:
        m = re.fullmatch(r"(\d+(?:\.\d+)?)px", s.strip())
        assert m, f"font sizes in px only: {s}"
        assert float(m.group(1)) >= 16, s
    # key figures >= 28 px, in every rule that sets them (media queries included)
    for sel, body in re.findall(r"([^{}]+)\{([^{}]*)\}", css):
        if re.search(r"\.figure|\.action\b", sel):
            for s in re.findall(r"font-size\s*:\s*(\d+)px", body):
                assert int(s) >= 28, (sel.strip(), s)
    assert re.search(r"body\s*\{[^}]*font-size:\s*18px", css)
    for p in js_files():  # canvas text
        src = p.read_text(encoding="utf-8")
        for n in re.findall(r"\bFONT\s*=\s*(\d+)", src) + re.findall(r"font\(pal,\s*(\d+)", src) \
                + re.findall(r"(\d+)px", src):
            assert int(n) >= 16, (p.name, n)


def test_no_shadows_blur_gradients_or_rounded_cards() -> None:
    css = text("app.css")
    for bad in ("box-shadow", "text-shadow", "backdrop-filter", "filter:", "radial-gradient", "conic-gradient",
                "@keyframes"):
        assert bad not in css, bad
    assert not re.findall(r"(?<![-\w])transition\s*:(?!\s*none\b)", css), "no transitions"
    for r in re.findall(r"border-radius\s*:\s*([^;]+);", css):
        assert r.strip() == "0", f"no rounded corners: {r}"
    for g in re.findall(r"linear-gradient\(([^;]*?)\)\s*[,;]", css):
        # only the hard-stop chart-paper grid lines
        assert re.fullmatch(r"to (right|bottom), var\(--grid\) 1px, transparent 1px", g.strip()), g


def test_reduced_motion_is_respected() -> None:
    assert "@media (prefers-reduced-motion: reduce)" in text("app.css")
    app = text("app.js")
    assert 'matchMedia("(prefers-reduced-motion: reduce)")' in app and "reducedMotion.matches" in app


def test_required_labels_are_present() -> None:
    js = {p.name: p.read_text(encoding="utf-8") for p in js_files()}
    assert "agent channel: not analysed (not attempted)" in js["roll.js"]
    assert "no training data" in js["panels.js"] and "no training data" in js["roll.js"]
    assert "one-way: cannot step back down" in js["panels.js"]
    assert "learning this caller's normal voice" in js["format.js"]
    assert "disconnected, retrying" in js["stream.js"]
    assert '"SAMPLE DATA"' in js["format.js"] and "LIVE ENGINE" in js["format.js"]
    assert "LATENCY_BUDGET_MS = 500" in js["format.js"]
    assert "activated" in js["plane.js"] and "calm" in js["plane.js"]
    assert "negative" in js["plane.js"] and "positive" in js["plane.js"]


# ============================================================================ D2b: the scrolling page
SECTIONS = [  # (number, id, heading) in page order
    (1, "live-call", "Live call"),
    (2, "voice-map", "Voice map"),
    (3, "audit-trail", "Audit trail"),
    (4, "under-the-hood", "Under the hood"),
    (5, "same-sentence", "Same sentence, different voice"),
    (6, "handoff", "How distress becomes a human handoff"),
    (7, "scope", "Scope and limits"),
]
D2_PALETTE = {  # the D2 colours; D2b adds none
    "--paper": "#f3eee2", "--paper-hi": "#faf7ef", "--grid": "#e3dac6", "--grid-major": "#cfc2a5",
    "--ink": "#1c1b18", "--ink-soft": "#4a463e", "--muted": "#3e5c58", "--muted-wash": "#d9ded5",
    "--signal": "#b3301a",
}


def _section_html(html: str, sid: str) -> str:
    m = re.search(rf"""<section\b[^>]*\bid=["']{sid}["'][^>]*>(.*?)</section>""", html, re.S)
    assert m, f"section #{sid} not found"
    return m.group(0)


def test_sections_1_to_7_have_ids_numbered_headings_and_nav_links() -> None:
    html = text("index.html")
    found = re.findall(r"""<section\b[^>]*\bid=["']([\w-]+)["'][^>]*\bdata-section=["'](\d)["']""", html)
    assert found == [(sid, str(n)) for n, sid, _ in SECTIONS], found
    nav = re.search(r"<nav\b[^>]*class=\"sections-nav\"[^>]*>(.*?)</nav>", html, re.S)
    assert nav, "no section nav"
    links = re.findall(r"""<a href=["']#([\w-]+)["']><span class="num">(\d)</span>""", nav.group(1))
    assert links == [(sid, str(n)) for n, sid, _ in SECTIONS], links
    for n, sid, heading in SECTIONS:
        sec = _section_html(html, sid)
        h2 = re.search(r"<h2\b[^>]*>\s*<span class=\"num\">(\d)</span>([^<]+)", sec)
        assert h2 and h2.group(1) == str(n) and h2.group(2).strip() == heading, (sid, h2 and h2.groups())
    app = text("app.js")
    m = re.search(r"const SECTIONS = \[([^\]]*)\]", app)
    assert m and re.findall(r'"([\w-]+)"', m.group(1)) == [sid for _, sid, _ in SECTIONS]  # keys 1-7


def test_sticky_status_bar_shows_state_action_and_uncalibrated_distress() -> None:
    html = text("index.html")
    bar = re.search(r"""<div id="topbar" class="topbar">(.*?)\n</div>""", html, re.S)
    assert bar, "no sticky bar"
    body = bar.group(1)
    for i in ("sb-state", "sb-action", "sb-distress", "sb-sample"):
        assert f'id="{i}"' in body, i
    assert "distress (smoothed, uncalibrated)" in body and ">SAMPLE DATA<" in body  # D3 label
    assert html.index('id="topbar"') < html.index("<main>"), "the bar comes first"
    css = text("app.css")
    rule = re.search(r"\.topbar\s*\{([^}]*)\}", css).group(1)
    assert re.search(r"position:\s*sticky", rule) and re.search(r"top:\s*0", rule)
    app = text("app.js")
    assert "statusParts(u)" in app and '$("sb-state").textContent = s.state' in app
    assert re.search(r"\.sec\s*\{[^}]*scroll-margin-top:\s*var\(--bar-h\)", css)  # headings never under the bar


def test_first_section_holds_the_roll_the_safety_strip_and_the_action_only() -> None:
    sec = _section_html(text("index.html"), "live-call")
    for must in ('id="roll"', 'id="caption"', 'class="safety-strip"', 'id="ratchet"', 'id="latch-note"',
                 'id="s-action"', 'id="s-reasons"', 'id="clock"', 'id="stamp"', 'id="conn"', 'id="gauge"'):
        assert must in sec, must
    assert sec.count('class="safety-strip"') == 1, "exactly one safety strip"
    for elsewhere in ('id="plane-1"', 'id="audit"', 'id="docket"', 'id="limits"', 'id="legend-scope"'):
        assert elsewhere not in sec, f"{elsewhere} belongs below the first screen"
    # the legend sits in the collapsible key, closed by default, with a one-line summary
    key = re.search(r"<details id=\"key\" class=\"key\">\s*<summary>([^<]+)</summary>(.*?)</details>", sec, re.S)
    assert key and 'id="legend"' in key.group(2) and "\n" not in key.group(1)
    assert "<details id=\"key\" class=\"key\" open" not in sec
    # the caption sits directly under the roll
    assert re.search(r'<div class="roll-wrap">\s*<canvas id="roll".*?</div>\s*<p id="caption"', sec, re.S)
    css = text("app.css")
    assert re.search(r"\.screen-one\s*\{[^}]*height:\s*calc\(100vh - var\(--bar-h\)\)", css)


def test_no_new_colours() -> None:
    colours = {k: v.strip().lower() for k, v in css_root_vars().items() if v.strip().startswith("#")}
    assert colours == D2_PALETTE


def test_no_font_size_under_16px_anywhere() -> None:
    css = text("app.css")
    assert not re.search(r"(?<![-\w])font\s*:", css), "no font shorthand (sizes are checked one by one)"
    for s in re.findall(r"font-size\s*:\s*([^;]+);", css):
        assert re.fullmatch(r"\d+(?:\.\d+)?px", s.strip()) and float(s.strip()[:-2]) >= 16, s
    html = text("index.html")
    assert "font-size" not in html and "<font" not in html.lower()
    for p in js_files():  # canvas text sizes passed by name
        src = p.read_text(encoding="utf-8")
        for n in re.findall(r"\bsize\s*[:=]\s*(\d+)", src):
            assert int(n) >= 16, (p.name, n)
        assert "fontSize" not in src and "font-size" not in src, p.name


def test_keys_and_smooth_scrolling_respect_reduced_motion() -> None:
    app = text("app.js")
    for key in ('e.key === " "', 'e.key === "r"', 'e.key === "f"', r"/^[1-7]$/.test(e.key)", 'e.key === "?"'):
        assert key in app, key
    assert 'behavior: reducedMotion.matches ? "auto" : "smooth"' in app
    css = text("app.css")
    smooth = [m.start() for m in re.finditer(r"scroll-behavior:\s*smooth", css)]
    block = re.search(r"@media \(prefers-reduced-motion: no-preference\)\s*\{\s*html\s*\{\s*scroll-behavior:\s*smooth;\s*\}\s*\}",
                      css)
    assert block and smooth == [block.start() + block.group(0).index("scroll-behavior")], "smooth only when allowed"
    html = text("index.html")
    assert 'id="help"' in html and "hidden" in re.search(r'<div id="help"[^>]*>', html).group(0)


def test_label_bugs_fixed_in_the_canvas_code() -> None:
    roll = text("js/roll.js")
    assert "`p ${p}`" not in roll and "`p${p}`" not in roll and '"p ' not in roll, "no p0 / p1 scale labels"
    assert '"high"' in roll and '"low"' in roll
    assert "TITLE_H" in roll and "laneTitle(ctx, pal, title, x0, top)" in roll  # titles above the lanes
    assert "textBox(ctx, pal, label, x0 + 6, mid + 6)" not in roll  # the agent title is no longer on its line
    plane = text("js/plane.js")
    # axis labels are drawn outside the square: above y0, below y0 + s, left of x0, right of x0 + s
    assert "y0 - 16" in plane and "y0 + s + 16" in plane and "x0 - 16" in plane and "x0 + s + 16" in plane
    assert "fillRect(x0 + (s - tw)" not in plane, "no message box drawn over the plane"
    css = text("app.css")
    assert "text-overflow" not in css, "long strings wrap, never truncate"
    assert re.search(r"\[hidden\]\s*\{\s*display:\s*none\s*!important", css)


# ============================================================================ D3: lower sections, presenter
DEMO = ROOT / "demo"
AUDIO_EXT = re.compile(r"\.(wav|mp3|flac|m4a|ogg|opus|amr|aac|wma|aiff|webm|mp4|pt|ckpt|csv|jsonl)\b", re.I)
ABS_PATH = re.compile(r"""(^|["'\s])([A-Za-z]:[\\/]|/|~|\\\\)|\\|\b(Users|home|Desktop|Documents|Downloads)\b""")


def _json_strings(obj: Any) -> list[str]:
    if isinstance(obj, str):
        return [obj]
    if isinstance(obj, dict):
        return [s for k, v in obj.items() for s in (*_json_strings(k), *_json_strings(v))]
    if isinstance(obj, list):
        return [s for v in obj for s in _json_strings(v)]
    return []


def test_scenes_json_is_valid_with_no_paths_and_no_audio() -> None:
    raw = (DEMO / "scenes.json").read_text(encoding="utf-8")
    data = json.loads(raw)
    assert data["audio_root"] == "", "audio_root stays empty in the committed file (set it locally)"
    root, scenes = S.read_scenes(DEMO / "scenes.json")  # the server's own checks
    assert root == "" and len(scenes) >= 2
    fixtures = [s for s in scenes if s.source == "fixture"]
    assert {s.pair for s in fixtures} == {False, True}, "the two default fixture scenes: one clip and the pair"
    for s in _json_strings(data):
        assert not ABS_PATH.search(s), f"no absolute path or personal folder: {s!r}"
        assert not AUDIO_EXT.search(s), f"no audio, data or weight file named: {s!r}"
        assert not re.search(r"https?://", s, re.I)
    for bad in ("C:/calls/a.wav", "/home/x/a.wav", "../a.wav", "a\\b.wav", "~/a.wav", "", "d:a.wav"):
        assert not S.relative_path_ok(bad), bad
    assert S.relative_path_ok("pair_01/a.wav")


def test_read_scenes_refuses_bad_files(tmp_path: Path) -> None:
    base = {"format": "vaani-demo-scenes-v1", "audio_root": ""}
    cases = [
        {**base, "scenes": [{"id": "x", "title": "t", "source": "engine", "pair": False, "audio": ["/abs/a.wav"]}]},
        {**base, "scenes": [{"id": "x", "title": "t", "source": "engine", "pair": True, "audio": ["a.wav"]}]},
        {**base, "scenes": [{"id": "x", "title": "t", "source": "replay", "pair": False, "session": "../s.jsonl"}]},
        {**base, "scenes": [{"id": "x", "title": "t", "source": "fixture", "pair": False, "audio": ["a.wav"]}]},
        {**base, "scenes": [{"id": "x", "title": "t", "source": "live", "pair": False}]},
        {**base, "scenes": [{"id": "X Y", "title": "t", "source": "fixture", "pair": False}]},
        {**base, "scenes": [{"id": "x", "title": "t", "source": "fixture", "pair": False, "text": "words"}]},
        {**base, "scenes": [{"id": "x", "title": "t", "source": "fixture"}, {"id": "x", "title": "u", "source": "fixture"}]},
        {"audio_root": "", "scenes": []},
    ]
    for i, case in enumerate(cases):
        p = tmp_path / f"s{i}.json"
        p.write_text(json.dumps(case), encoding="utf-8")
        with pytest.raises(A.DemoError):
            S.read_scenes(p)


SCOPE_EXPECTED = {  # the initial human-edited content asked for (D3): name keyword -> status
    "states": "partial", "Agent-side monitoring": "not attempted", "credibility": "not attempted",
    "Hindi": "not attempted", "distillation": "not attempted", "Self-recorded": "not attempted", "AMR-NB": "not used",
}


def test_scope_json_is_valid_and_says_what_was_asked() -> None:
    data = json.loads((DEMO / "scope.json").read_text(encoding="utf-8"))
    assert data["format"] == "vaani-demo-scope-v1"
    allowed = ["done", "partial", "not attempted", "not used"]
    assert data["statuses"] == allowed
    m = re.search(r"export const SCOPE_STATUSES = \[([^\]]*)\]", text("js/format.js"))
    assert m and re.findall(r'"([^"]+)"', m.group(1)) == allowed, "the page knows the same statuses"
    items = data["items"]
    assert all(set(it) <= {"name", "status", "note"} and it["status"] in allowed and it["name"] for it in items)
    assert len(items) == len(SCOPE_EXPECTED)
    for key, status in SCOPE_EXPECTED.items():
        hits = [it for it in items if key in it["name"]]
        assert len(hits) == 1 and hits[0]["status"] == status, (key, hits)
    assert not any(it["status"] == "done" for it in items), "nothing is marked done yet"
    assert "4 of 7" in json.dumps(items)
    states = yaml.safe_load((ROOT / "configs" / "states_mapping.yaml").read_text(encoding="utf-8"))
    _, covered, uncovered = A.state_coverage(states)
    assert (len(covered), len(covered) + len(uncovered)) == (4, 7), "the 4 of 7 note matches states_mapping.yaml"
    for s in _json_strings(data):
        assert not ABS_PATH.search(s.replace("configs/telephony.yaml", "")) and not re.search(r"https?://", s)


def test_scope_is_rendered_from_the_file_only() -> None:
    panels = text("js/panels.js")
    body = re.search(r"export function renderScope\(.*?\n\}", panels, re.S).group(0)
    assert "scopeRows(data)" in body and "r.status" in body
    assert not re.search(r"""["'`]done["'`]""", body), "the page never writes the word done itself"
    assert '"done"' not in text("app.js") and "fetch(\"/scope\")" in text("app.js")
    css = text("app.css")
    assert re.search(r'\.scope-items li\[data-done="true"\]', css)


def test_machine_room_stages_are_the_engines_own_names() -> None:
    from vaani.streaming.engine import DIAG_STAGES

    fmt = text("js/format.js")
    m = re.search(r"export const MACHINE_STAGES = \[([^\]]*)\]", fmt)
    assert m and tuple(re.findall(r'"(\w+)"', m.group(1))) == DIAG_STAGES, "no invented, missing or reordered stage"
    explain = re.search(r"export const STAGE_EXPLAIN = \{(.*?)\n\};", fmt, re.S).group(1)
    assert tuple(re.findall(r"^\s+(\w+):", explain, re.M)) == DIAG_STAGES
    hood = text("js/hood.js")
    assert "machineLine(u)" in hood and "JSON.stringify(u, null, 1)" in hood
    html = _section_html(text("index.html"), "under-the-hood")
    for must in ('id="stages"', 'id="mlog"', 'id="raw-json"', 'id="tchart"', 'id="explain-btn"', 'id="hood-devs"',
                 'id="hood-baseline"'):
        assert must in html, must
    app = text("app.js")
    assert '"mouseover"' in app and '"focusin"' in app and '"mousemove"' in app  # line and chart hover -> raw JSON


def test_pair_section_shows_ids_ribbons_trails_and_bars() -> None:
    html = _section_html(text("index.html"), "same-sentence")
    for k in ("a", "b"):
        for must in (f'id="pair-sid-{k}"', f'id="pair-ribbon-{k}"', f'id="pair-plane-{k}"', f'id="pair-devs-{k}"'):
            assert must in html, must
    assert html.count("what changed in the voice, not the words") == 2 and 'id="pair-check"' in html
    assert "these clips do not share a sentence" in text("js/format.js")
    app = text("app.js")
    assert "pairCheck(" in app and "drawPairRibbon(" in app and 'drawPlane($(`pair-plane-${k}`)' in app


def test_ethics_panel_lines_are_marked_for_human_check_and_numbers_come_from_the_tests() -> None:
    html = _section_html(text("index.html"), "handoff")
    ol = re.search(r'<ol class="ethics">(.*?)</ol>', html, re.S).group(1)
    items = re.findall(r"<li>(.*?)</li>(\s*<!--[^>]*-->)?", ol, re.S)
    assert len(items) == 7
    for body, comment in items:
        assert comment.strip() == "<!-- [HUMAN: verify before demo] -->", body
    joined = " ".join(b for b, _ in items)
    for must in ("safety state machine in code", "cannot step back down", "refuses to start", "audit entry",
                 "never shows words or a transcript", "Consented and public data only"):
        assert must in joined, must
    # the counts on the page are the ones the model-check test enumerates (recomputed here)
    spec = importlib.util.spec_from_file_location("mc_counts", ROOT / "tests" / "test_model_check.py")
    mc = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mc  # its dataclasses look the module up while it loads
    try:
        spec.loader.exec_module(mc)
    finally:
        sys.modules.pop(spec.name, None)
    single = sum(len(list(mc.all_inputs(cfg, st.last_t))) for cfg in mc.TEST_CONFIGS.values() for st in mc.starts_for(cfg))
    seqs = len(mc.TEST_CONFIGS) * len(mc.SEQ_ALPHABET) ** mc.SEQ_DEPTH
    assert f"{single:,} single-step cases" in joined and f"{seqs:,} length-{mc.SEQ_DEPTH} sequences" in joined
    assert (ROOT / "tests" / "test_fuzz.py").is_file() and "MUTANTS" in (ROOT / "tests" / "test_fuzz.py").read_text(
        encoding="utf-8")
    live = re.search(r'<div class="ethics-live".*?</div>\s*</div>', html, re.S).group(0)
    assert 'id="e-state"' in live and 'id="e-reasons"' in live
    assert "renderEthicsLive($(\"e-state\"), $(\"e-reasons\"), u)" in text("app.js")


def test_no_transcript_or_word_list_field_in_the_schema_or_the_page() -> None:
    word_field = re.compile(r"transcri|\bwords?\b|word_?list|\basr\b|utterance|lyric|sentence_text|\btokens?\b", re.I)
    assert not [k for k in A.UPDATE_KEYS if word_field.search(k)], A.UPDATE_KEYS
    assert "reason_text" in A.UPDATE_KEYS  # reason CODES as text (e.g. "loudness up"), not speech
    for p in js_files():
        src = p.read_text(encoding="utf-8")
        assert not re.search(r"""\.(transcript|words?|word_list|utterance|asr)\b|\[["'](transcript|words?)["']\]""",
                             src, re.I), p.name
    html = text("index.html")
    assert not re.search(r"""\bid=["'][^"']*(transcript|words)""", html, re.I)
    for f in ("scenes.json", "scope.json"):
        data = json.loads((DEMO / f).read_text(encoding="utf-8"))
        keys = re.findall(r'"(\w+)":', json.dumps(data))
        assert not [k for k in keys if word_field.search(k)], (f, keys)


def test_stamp_texts_for_the_four_sources_and_only_the_microphone_is_live() -> None:
    fmt = text("js/format.js")
    body = re.search(r"export function sourceStamp\(.*?\n\}", fmt, re.S).group(0)
    assert "`LIVE ENGINE · ${ckpt || NA}`" in body and "`REPLAY · recorded engine session · ${ckpt || NA}`" in body
    assert "`REAL MODEL · audio file, played in real time · ${ckpt || NA}`" in body
    assert 'if (mode === "engine" && meta.live === true) return { kind: "live"' in body, \
        "LIVE only when the source says engine on the microphone"
    assert body.count("LIVE ENGINE") == 1, "one place only can produce LIVE"
    assert body.index("isSample(meta, u)") < body.index("LIVE ENGINE"), "SAMPLE DATA is checked first"
    # every kind the stamp can take has its own rule at full size (not only in the small-screen block)
    base_css = text("app.css").split("@media (max-width", 1)[0]
    kinds = set(re.findall(r'kind: "(\w+)"', body))
    assert kinds == {"wait", "sample", "live", "model", "replay"}, kinds
    for kind in kinds:
        assert re.search(rf'\.stamp\[data-kind="{kind}"\]', base_css), kind
    # the server reports `live` only from --live (the microphone path)
    src = (ROOT / "src" / "vaani" / "demo" / "server.py").read_text(encoding="utf-8")
    assert len(re.findall(r"live=True", src)) == 1 and '"live": self.info.live' in src


def test_presenter_keys_scene_title_and_the_safety_strip_is_never_hidden() -> None:
    app = text("app.js")
    for k in ('e.key === "n"', 'e.key === "p"', 'e.key === "e"', 'e.key === "m"'):
        assert k in app, k
    assert "jump(6)" in app and "jump(4)" in app and "switchScene(1)" in app and "switchScene(-1)" in app
    help_dl = re.search(r'<div id="help".*?</dl>', text("index.html"), re.S).group(0)
    for k in ("N / P", "Space", "R", "F", "1 to 7", "E", "M", "?"):
        assert f"<dt>{k}</dt>" in help_dl, k
    bar = re.search(r"""<div id="topbar" class="topbar">(.*?)\n</div>""", text("index.html"), re.S).group(1)
    assert 'id="sb-scene"' in bar and "sceneLabel(scenes, sceneId)" in app
    # no toggle may hide the safety strip: no rule or script hides it or its parts
    css = text("app.css")
    strip_ids = ("safety-strip", "strip-action", "ratchet", "s-action", "s-reasons", "latch-note", "strip-body")
    for sel, decl in re.findall(r"([^{}]+)\{([^{}]*)\}", css):
        if any(s in sel for s in strip_ids):
            assert not re.search(r"display:\s*none|visibility:\s*hidden|opacity:\s*0|height:\s*0", decl), sel
    for p in js_files():
        src = p.read_text(encoding="utf-8")
        assert "safety-strip" not in src and "strip-body" not in src, p.name
        assert not re.search(r"""\$\(["'](strip-action|s-action|s-reasons|ratchet|latch-note)["']\)\.hidden""", src)
    assert '$("sb-distress-item").title = s.raw' in app  # raw distress on hover


def test_scope_and_scene_routes(serve: Any, tmp_path: Path) -> None:
    args = S.parse_args(["--source", "replay", "--no-realtime"])
    port = serve(_not_a_fixture_session(), S.fixture_factory(args, ROOT), scenes=DEMO / "scenes.json")
    code, _, body = _get(port, "/scope")
    assert code == 200 and json.loads(body) == json.loads((DEMO / "scope.json").read_text(encoding="utf-8"))
    sc = json.loads(_get(port, "/scenes")[2])["scenes"]
    assert [s["id"] for s in sc] == ["sample-call", "sample-pair"] and all(s["playable"] for s in sc)
    assert all(set(s) == {"id", "title", "source", "pair", "playable", "why_not"} for s in sc)  # no paths sent
    st = json.loads(_get(port, "/status?scene=sample-pair")[2])
    assert st["mode"] == "fixture" and st["sample"] is True and len(st["clips"]) == 2
    ups = [json.loads(d) for n, d in _events(port, "/events?scene=sample-call") if n == "update"]
    assert ups == list(A.fixture_updates(SM)) and all(u["source"] == "sample" for u in ups)
    assert _get(port, "/status?scene=nope")[0] == 404
    assert _get(port, "/restart?scene=sample-call", "POST")[0] == 200


def test_replay_and_engine_scenes(serve: Any, tmp_path: Path) -> None:
    rec = tmp_path / "local_audio" / "rec"
    rec.mkdir(parents=True)
    ups = [dict(u, source="engine", checkpoint_id="test-ckpt") for u in A.fixture_updates(SM, duration_s=12)]
    r = A.SessionRecorder(rec / "s1.jsonl", {"source_mode": "engine"})  # TEST session (temp folder only)
    for u in ups:
        r.write(u)
    r.close()
    scenes = tmp_path / "scenes.json"
    doc = {"format": "vaani-demo-scenes-v1", "audio_root": "", "scenes": [
        {"id": "rep", "title": "replay", "source": "replay", "pair": False, "session": "rec/s1.jsonl"},
        {"id": "eng", "title": "engine", "source": "engine", "pair": False, "audio": ["clip_a.wav"]}]}
    scenes.write_text(json.dumps(doc), encoding="utf-8")
    port = serve(_not_a_fixture_session(), None, scenes=scenes)
    sc = {s["id"]: s for s in json.loads(_get(port, "/scenes")[2])["scenes"]}
    assert not sc["rep"]["playable"] and "audio_root is empty" in sc["rep"]["why_not"]
    assert _get(port, "/status?scene=rep")[0] == 404
    doc["audio_root"] = str(tmp_path / "local_audio")  # a presenter's local folder (never committed)
    scenes.write_text(json.dumps(doc), encoding="utf-8")
    sc = {s["id"]: s for s in json.loads(_get(port, "/scenes")[2])["scenes"]}
    assert sc["rep"]["playable"] and not sc["eng"]["playable"] and "not found" in sc["eng"]["why_not"]
    sent = " ".join(str(v) for s in sc.values() for v in s.values())  # parsed values (JSON escapes backslashes)
    assert str(tmp_path) not in sent and tmp_path.name not in sent, "no path is sent to the page"
    (tmp_path / "local_audio" / "clip_a.wav").write_bytes(b"")
    sc = {s["id"]: s for s in json.loads(_get(port, "/scenes")[2])["scenes"]}
    assert not sc["eng"]["playable"] and "--source engine" in sc["eng"]["why_not"]  # no engine on this server
    st = json.loads(_get(port, "/status?scene=rep")[2])
    assert st["mode"] == "replay" and st["sample"] is False and st["scene"] == {"id": "rep", "title": "replay"}
    got = [json.loads(d) for n, d in _events(port, "/events?scene=rep") if n == "update"]
    assert got == ups


# ============================================================================ displays, never decides
def test_page_never_assigns_or_hard_codes_a_safety_state_or_action() -> None:
    for p in js_files():
        src = p.read_text(encoding="utf-8")
        assert not re.search(r"""(\.|\[["'])(fsm_state|fsm_previous_state|action|distress_alert)["']?\]?\s*=(?!=)""",
                             src), p.name
        for a in ACTIONS:
            assert not re.search(rf"\b{a}\b", src), f"{p.name} names the action {a}"
        if p.name != "panels.js":  # the four station names live only in the ratchet's display list
            for s in STATIONS:
                assert not re.search(rf"\b{s}\b", src), f"{p.name} names the state {s}"
    assert ".innerHTML" not in "".join(p.read_text(encoding="utf-8") for p in js_files() if p.name != "header.js")
    assert text("js/header.js").count(".innerHTML") == 1  # the gauge, from constant markup only


# ============================================================================ node: parse + logic
NODE = shutil.which("node")
needs_node = pytest.mark.skipif(NODE is None, reason="node is not installed (static checks still run)")


def _node_major() -> int:
    out = subprocess.run([NODE, "--version"], capture_output=True, text=True, timeout=30).stdout.strip()
    return int(out.lstrip("v").split(".")[0])


@needs_node
@pytest.mark.parametrize("rel", ["app.js", *(f"js/{m}" for m in MODULES)])
def test_every_script_parses(rel: str) -> None:
    r = subprocess.run([NODE, "--check", str(WEB / rel)], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr


NODE_RUNNER = r"""
import { pathToFileURL } from "node:url";
import { readFileSync } from "node:fs";
const [webDir, dataPath] = process.argv.slice(2);
const load = (m) => import(pathToFileURL(`${webDir}/js/${m}`).href);
const F = await load("format.js");
const St = await load("store.js");
const P = await load("patterns.js");
const data = JSON.parse(readFileSync(dataPath, "utf8"));
const out = {};
const check = (name, cond) => { out[name] = Boolean(cond); };

check("fmt null", F.fmt(null) === "n/a" && F.fmt(undefined) === "n/a" && F.fmt(NaN) === "n/a");
check("fmt zero stays zero", F.fmt(0) === "0.00" && F.fmtSigned(0) === "0.00" && F.fmtSigned(-0.0001) === "0.00");
check("fmtSigned", F.fmtSigned(0.42) === "+0.42" && F.fmtSigned(-0.31) === "−0.31");
check("clock", F.clock(0) === "00:00" && F.clock(75.9) === "01:15" && F.clock(null) === "--:--");
check("p95", F.p95(Array.from({ length: 100 }, (_, i) => i + 1)) === 95 && F.p95([]) === null
  && F.p95([null, 7]) === 7);
check("warmup learning", F.warmupText({ baseline_warmup_done: false }, 10) === "learning this caller's normal voice, 10 s");
check("warmup unknown", F.warmupText({ baseline_warmup_done: null }, 10).includes("n/a"));

// a voiced window with every number null: n/a, never 0; state and action shown verbatim
const nul = { ...data.updates[data.updates.length - 1], voiced: true, scored: false, top_state: null,
  state_probs: null, arousal: null, valence: null, distress_prob: null, confidence: null,
  smoothed: { distress_prob: null }, failure: "model", fsm_state: "X_STATE_AS_RECEIVED",
  action: "Y_ACTION_AS_RECEIVED", distress_alert: false };
const cn = F.caption(nul, null);
check("caption null fields", cn.includes("n/a") && !/\b0\.00\b/.test(cn) && cn.includes("X_STATE_AS_RECEIVED")
  && cn.includes("Y_ACTION_AS_RECEIVED"));
const sil = data.updates.find((u) => u.voiced === false);
check("caption silence", F.caption(sil, null).includes("silent"));
const last = data.updates[data.updates.length - 1];
const cl = F.caption(last, "rising");
check("caption from fields", cl.includes(`Borrower voice: ${last.top_state} (${F.fmt(F.topProb(last))})`)
  && cl.includes(`Safety state: ${last.fsm_state}.`) && cl.includes(`Action: ${last.action}.`)
  && cl.includes("Distress risk rising"));
// the number shown is the received top state's probability (not the confidence, not another state's)
const probs = last.state_names.map((_, i) => (i === 1 ? 0.61 : 0.39 / (last.state_names.length - 1)));
const mixed = { ...last, state_probs: probs, top_state: last.state_names[1], confidence: 0.11 };
check("caption top prob", F.caption(mixed, null).includes(`Borrower voice: ${last.state_names[1]} (0.61)`)
  && !F.caption(mixed, null).includes("0.11"));
const unc = { ...last, top_state: last.uncovered_states[0] };
check("caption uncovered", F.caption(unc, null).includes("no training data"));
check("trend", F.distressTrend([{ t: 0, v: 0.1 }, { t: 3, v: 0.5 }]) === "rising"
  && F.distressTrend([{ t: 0, v: 0.5 }, { t: 3, v: 0.1 }]) === "falling"
  && F.distressTrend([{ t: 0, v: 0.5 }, { t: 3, v: 0.51 }]) === "steady"
  && F.distressTrend([{ t: 0, v: null }, { t: 3, v: 0.5 }]) === null
  && F.distressTrend([{ t: 2, v: 0.1 }, { t: 3, v: 0.5 }]) === null);

// sticky bar: state and action verbatim, the received smoothed distress, the received alert flag
const sp = F.statusParts(nul);
check("status bar verbatim", sp.state === "X_STATE_AS_RECEIVED" && sp.action === "Y_ACTION_AS_RECEIVED"
  && sp.distress === "n/a" && sp.signal === false);
const sl = F.statusParts(last);
check("status bar from fields", sl.state === last.fsm_state && sl.action === last.action
  && sl.distress === F.fmt(last.smoothed.distress_prob) && sl.signal === (last.distress_alert === true));
check("status bar empty", F.statusParts(null).state === "n/a" && F.statusParts(null).action === "n/a");
check("plane note", F.planeNote(null) === "no point yet" && F.planeNote(nul) === "no value in the latest window"
  && F.planeNote(last) === "" && F.planeNote({ ...last, valence: null }) === "no value in the latest window"
  && F.planeNote({ ...last, arousal: null }) === "no value in the latest window");

check("stamp sample", F.sourceStamp({ mode: "fixture", sample: true, banner: "SAMPLE DATA" }, last).text === "SAMPLE DATA");
const eng = { ...last, source: "engine", checkpoint_id: "run1/seed_1 best epoch 3 sha256:abc" };
check("stamp live", F.sourceStamp({ mode: "engine", sample: false, banner: null, live: true }, eng).text
  === "LIVE ENGINE · run1/seed_1 best epoch 3 sha256:abc");
check("stamp model", F.sourceStamp({ mode: "engine", sample: false, banner: null, live: false }, eng).text
  === "REAL MODEL · audio file, played in real time · run1/seed_1 best epoch 3 sha256:abc");
check("stamp sample update wins", F.sourceStamp({ mode: "replay", sample: false, banner: null }, last).text === "SAMPLE DATA");
check("stamp waiting", F.sourceStamp(null, null).kind === "wait");

// the store keeps what arrived, in order, unchanged
const store = St.createStore();
St.reset(store, { clips: [{ clip: "a", sentence_id: null }] });
const before = JSON.stringify(data.updates);
for (const u of data.updates) St.ingest(store, u);
const clip = store.clips.get("a");
check("store count", store.nUpdates === data.updates.length && clip.updates.length === data.updates.length);
check("store unchanged", JSON.stringify(clip.updates.map((e) => e.u)) === before);
check("store last state", clip.last.fsm_state === last.fsm_state && clip.last.action === last.action);
check("audit tail", JSON.stringify(St.auditTail(clip, 6)) === JSON.stringify(data.audit_tail));
check("head time", store.headT === last.t_s);
check("latency none", store.latencies.length === 0 && store.lastLatency === null);
check("spans", clip.updates.every((e, i) => e.spanStart === null || (i === 0
  ? e.spanStart === e.u.window_start_s : e.spanStart === clip.updates[i - 1].u.t_s)));
const tr = St.trail(clip, 20);
check("trail window", tr.length > 0 && tr.every((p) => p.age >= 0 && p.age < 20));
check("trail gaps", tr.some((p) => p.a === null) === data.updates.slice(-20).some((u) => u.arousal === null));
St.reset(store, { clips: [] });
check("reset", store.nUpdates === 0 && store.clips.size === 0 && store.headT === null);

// latency: rolling window of 60
const s2 = St.createStore();
for (let i = 0; i < 80; i++) St.ingest(s2, { ...last, source: "engine", latency_ms: i, t_s: i });
check("latency window", s2.latencies.length === 60 && s2.latencies[0] === 20 && s2.lastLatency === 79);

// patterns: every state has a mark; uncovered ones are flagged; covered marks distinct
const styles = last.state_names.map((n) => [n, P.stateStyle(n, last.state_names, last.uncovered_states)]);
check("uncovered flagged", styles.every(([n, s]) => s.covered === !last.uncovered_states.includes(n)));
const covMarks = styles.filter(([, s]) => s.covered).map(([, s]) => s.mark);
const uncMarks = styles.filter(([, s]) => !s.covered).map(([, s]) => s.mark);
check("marks distinct", new Set(covMarks).size === covMarks.length && new Set(uncMarks).size === uncMarks.length
  && uncMarks.every((m) => m.startsWith("hatch")));
check("distressed is the signal", P.stateStyle("distressed", last.state_names, last.uncovered_states).mark === "signal");

// ---------------------------------------------------------------- D3
const H = await load("hood.js");
// stamps: the four sources; only the microphone says LIVE; a replay never says LIVE
const engU = { ...last, source: "engine", checkpoint_id: "ckpt-X" };
const sSample = F.sourceStamp({ mode: "fixture", sample: true, banner: "SAMPLE DATA" }, last);
const sLive = F.sourceStamp({ mode: "engine", sample: false, banner: null, live: true }, engU);
const sModel = F.sourceStamp({ mode: "engine", sample: false, banner: null, live: false }, engU);
const sReplay = F.sourceStamp({ mode: "replay", sample: false, banner: null }, engU);
check("stamp four sources", sSample.text === "SAMPLE DATA" && sLive.text === "LIVE ENGINE · ckpt-X" && sLive.kind === "live"
  && sModel.text === "REAL MODEL · audio file, played in real time · ckpt-X" && sModel.kind === "model"
  && sReplay.text === "REPLAY · recorded engine session · ckpt-X" && sReplay.kind === "replay");
const files = [sModel, F.sourceStamp({ mode: "engine", sample: false, banner: null }, engU),
  F.sourceStamp({ mode: "engine", sample: false, banner: null, live: "yes" }, engU),
  F.sourceStamp({ mode: "engine", sample: false, banner: null, live: false, clips: [{ checkpoint_id: "c" }] }, null)];
check("audio file never live", files.every((s) => !/LIVE/i.test(s.text) && s.kind === "model"
  && s.text.startsWith("REAL MODEL · audio file, played in real time · ")) && files[3].text.endsWith(" · c"));
check("sample engine stays sample", F.sourceStamp({ mode: "engine", sample: true, banner: "SAMPLE DATA", live: true }, last).text === "SAMPLE DATA");
const replays = [sReplay, F.sourceStamp({ mode: "replay", sample: false, banner: null, live: true }, engU),
  F.sourceStamp({ mode: "replay", sample: false, banner: null, clips: [{ checkpoint_id: "c" }] }, null),
  F.sourceStamp({ mode: undefined, sample: false, banner: null }, engU), F.sourceStamp(null, engU)];
check("replay never live", replays.every((s) => !/LIVE/i.test(s.text) && !/live/i.test(s.sub) && s.kind !== "live"));
check("replay or unknown mode is never a running model", replays.every((s) => s.kind === "replay"
  && s.text.startsWith("REPLAY · recorded engine session · ") && !/REAL MODEL/.test(s.text)));
check("recorded sample replay stays sample", F.sourceStamp({ mode: "replay", sample: true, banner: "SAMPLE DATA" }, last).text === "SAMPLE DATA");
// sticky bar: smoothed value shown, raw value on hover
const spl = F.statusParts(last);
check("bar raw on hover", spl.raw.includes(F.fmt(last.distress_prob)) && spl.raw.includes("raw distress_prob")
  && spl.distress === F.fmt(last.smoothed.distress_prob) && F.DISTRESS_LABEL === "distress (smoothed, uncalibrated)");
check("caption uncalibrated", F.caption(last, "rising").includes("uncalibrated"));
// machine room: only received fields; n/a for every missing stage or field
const bare = { t_s: 12, voiced: null, window_start_s: null, window_end_s: null, stage_timings_ms: null,
  baseline_warmup_done: null, fsm_state: null, latency_ms: null };
const lb = F.machineLine(bare);
check("machine line n/a", lb === "[12.0s] voiced n/a | window n/a | stages n/a (not reported by this source) | caller baseline n/a | state n/a | total n/a");
const timed = { ...last, stage_timings_ms: { vad: 1.25, wavlm: 150.4, extra_stage: 2 }, latency_ms: 212.2,
  baseline_warmup_done: true, voiced: true };
const lt = F.machineLine(timed);
check("machine line fields", lt.startsWith(`[${last.t_s.toFixed(1)}s] voiced yes | window 3.0 s | window_assembly n/a | vad 1.3 ms`)
  && lt.includes("| wavlm 150 ms |") && lt.includes("| model n/a |") && lt.includes("| extra_stage 2.0 ms |")
  && lt.includes("| caller baseline learned |") && lt.includes(`| state ${last.fsm_state} |`) && lt.endsWith("| total 212 ms"));
check("machine line no invented stage", F.stageCells({ stage_timings_ms: {} }).every((c) => c.text === "n/a" && !c.reported)
  && F.stageCells(null).length === F.MACHINE_STAGES.length);
check("machine line every field", F.machineLine({ ...timed, fsm_state: "Q_AS_RECEIVED" }).includes("state Q_AS_RECEIVED"));
check("stage explain", F.MACHINE_STAGES.every((s) => typeof F.STAGE_EXPLAIN[s] === "string" && F.STAGE_EXPLAIN[s].length > 20)
  && Object.keys(F.STAGE_EXPLAIN).length === F.MACHINE_STAGES.length);
check("baseline words", F.baselineText({ baseline_warmup_done: true }) === "caller baseline learned"
  && F.baselineText({ baseline_warmup_done: false }) === "still learning this caller's normal voice"
  && F.baselineText({ baseline_warmup_done: null }) === "caller baseline n/a");
check("deviation notes", F.deviationNote({ top_deviations: [], baseline_warmup_done: false }) === "still learning this caller's normal voice"
  && F.deviationNote({ top_deviations: [], baseline_warmup_done: true }) === "no feature stands out"
  && F.deviationNote({ top_deviations: null, baseline_warmup_done: true }).startsWith("n/a")
  && F.deviationNote({ top_deviations: [{ feature: "f", z: 1 }], baseline_warmup_done: false }) === ""
  && F.deviationNote(null) === "no update yet");
const rows = F.deviationRows({ top_deviations: [{ feature: "f1", z: -1.5 }, { feature: "f2", z: null }] });
check("deviation rows", rows.length === 2 && rows[0].text === "z −1.50" && rows[1].text === "z n/a" && rows[1].z === null
  && JSON.stringify(F.deviationRows(last).map((r) => [r.feature, r.z])) === JSON.stringify(last.top_deviations.map((d) => [d.feature, d.z])));
check("raw json", H.rawJson(last) === JSON.stringify(last, null, 1) && H.rawJson(null).includes("hover"));
// matched-text pair
check("pair check", F.pairCheck("s1", "s1").ok && F.pairCheck("s1", "s1").text.includes("s1")
  && !F.pairCheck("s1", "s2").ok && F.pairCheck("s1", "s2").text === "these clips do not share a sentence"
  && !F.pairCheck("s1", null).ok && !F.pairCheck(null, null).ok && F.pairCheck(null, "s1").text.includes("cannot confirm"));
// scope: exactly what the file says; never "done" unless the file says done
const scope = { items: [{ name: "a", status: "done" }, { name: "b", status: "partial", note: "n" },
  { name: "c", status: "not attempted" }, { name: "d", status: "not used" }, { name: "e", status: "Done" },
  { name: "f", status: "done!" }, { name: "g" }, { name: "h", status: true }, { status: "partial" }] };
const sr = F.scopeRows(scope);
check("scope verbatim", sr.map((r) => r.status).slice(0, 4).join("|") === "done|partial|not attempted|not used"
  && sr[1].note === "n" && sr[8].name === "n/a");
check("scope never better than the file", sr.every((r, i) => (r.status === "done") === (scope.items[i].status === "done")
  && r.done === (scope.items[i].status === "done") && (scope.items[i].status === "done" || !/\bdone\b/i.test(r.status))));
check("scope missing", F.scopeRows(null) === null && F.scopeRows({ items: null }) === null);
// presenter scenes
const sc = [{ id: "x", title: "one" }, { id: "y", title: "two" }];
check("scene label", F.sceneLabel(sc, "y") === "scene 2/2 · two" && F.sceneLabel(sc, null) === ""
  && F.sceneLabel([], "x").includes("not in the scene list"));
check("scene steps", F.stepScene(sc, null, 1) === "x" && F.stepScene(sc, null, -1) === "y" && F.stepScene(sc, "y", 1) === "x"
  && F.stepScene(sc, "x", -1) === "y" && F.stepScene([], null, 1) === null);
// ---------------------------------------------------------------- D4: final partial window
const R = await load("roll.js");
check("fpw flag only when exactly true", F.isFinalPartial({ final_partial_window: true })
  && !F.isFinalPartial({ final_partial_window: false }) && !F.isFinalPartial({ final_partial_window: null })
  && !F.isFinalPartial({ final_partial_window: "true" }) && !F.isFinalPartial({}) && !F.isFinalPartial(null)
  && F.FINAL_PARTIAL_TEXT === "final partial window (padded to 3 s)");
check("fixture has no fpw", data.updates.every((u) => u.final_partial_window === false));
const s3 = St.createStore();
St.reset(s3, { clips: [{ clip: "a", sentence_id: null }] });
const eA = { seq: 0, t_s: 3, state: "S_A", action: "A_A" };
const eB = { seq: 1, t_s: 4.5, state: "S_B", action: "A_B" };
const uA = { ...last, t_s: 3, window_start_s: 0, window_end_s: 3, audit_entries: [eA], final_partial_window: false };
const uB = { ...last, t_s: 4.5, window_start_s: 2, window_end_s: 4.5, audit_entries: [eB], final_partial_window: true };
St.ingest(s3, uA);
St.ingest(s3, uB);
const c3 = s3.clips.get("a");
check("fpw audit entry marked", St.isFinalAudit(c3, eB) && !St.isFinalAudit(c3, eA) && !St.isFinalAudit(null, eB)
  && JSON.stringify(St.auditTail(c3, 6)) === JSON.stringify([eA, eB]) && c3.last.fsm_state === last.fsm_state);
check("fpw span after the last full window", c3.updates[1].spanStart === 3);
const s4 = St.createStore();
St.ingest(s4, { ...last, t_s: 1.8, window_start_s: 0, window_end_s: 1.8, final_partial_window: true, audit_entries: [] });
check("short clip span is its real samples", s4.clips.get("a").updates[0].spanStart === 0
  && s4.clips.get("a").updates[0].u.window_end_s - s4.clips.get("a").updates[0].u.window_start_s === 1.8);
const texts = [];
const fake = { save() {}, restore() {}, beginPath() {}, moveTo() {}, lineTo() {}, closePath() {}, fill() {}, stroke() {},
  setLineDash() {}, fillRect() {}, measureText: (t) => ({ width: t.length * 9 }), fillText: (t) => texts.push(t) };
const pal = { ink: "#000", paperHi: "#fff", mono: "monospace" };
const Xa = (t) => 1000 - (4.5 - t) * 20;
const nMarks = R.drawFinalPartialMarks(fake, pal, c3.updates, Xa, 70, 1000, 50, 200, 300);
check("fpw mark and label drawn once", nMarks === 1 && texts.filter((t) => t === F.FINAL_PARTIAL_TEXT).length === 1);
texts.length = 0;
const nNarrow = R.drawFinalPartialMarks(fake, pal, c3.updates, Xa, 70, 1000, 50, 200, 900);
check("fpw label never over the lane title", nNarrow === 1 && texts.length === 0);
texts.length = 0;
const nOff = R.drawFinalPartialMarks(fake, pal, c3.updates, (t) => -100, 70, 1000, 50, 200, 300);
const nOld = R.drawFinalPartialMarks(fake, pal, [{ u: { ...uB, final_partial_window: null } }], Xa, 70, 1000, 50, 200, 300);
check("fpw no mark off screen or when unknown", nOff === 0 && nOld === 0 && texts.length === 0);
// a source that did not start (--error-page): no stamp claims a running or recorded source
const sErr = F.sourceStamp({ mode: "error", sample: false, banner: null, clips: [] }, null);
check("stamp error source", sErr.text === "source: not started" && sErr.kind === "wait" && !/LIVE|REAL MODEL|REPLAY/.test(sErr.text));
// ---------------------------------------------------------------- D4e: reason line (reason_text) shown verbatim
const POP_TEXT = "pitch up, loudness down (compared with typical speakers)";
const POP_NONE = "no notable change compared with a typical speaker";
check("reason line verbatim", F.reasonLine({ reason_text: POP_TEXT }) === POP_TEXT
  && F.reasonLine({ reason_text: "no notable change from caller baseline" }) === "no notable change from caller baseline"
  && F.reasonLine({ reason_text: "" }) === "n/a" && F.reasonLine({ reason_text: null }) === "n/a"
  && F.reasonLine({}) === "n/a" && F.reasonLine(null) === "n/a" && F.reasonLine({ reason_text: 3 }) === "n/a");
check("fixture reason line is its reason_text", data.updates.every((u) => F.reasonLine(u) === u.reason_text));
const s5 = St.createStore();
const e1 = { seq: 0, t_s: 3, state: "S1", action: "A1", reason_codes: ["pitch up"] };
const e2 = { seq: 1, t_s: 4, state: "S2", action: "A2", reason_codes: [] };
const e3 = { seq: 2, t_s: 5, state: "S3", action: "A3", reason_codes: [] };
St.ingest(s5, { ...last, t_s: 3, audit_entries: [e1], reason_text: POP_TEXT });
St.ingest(s5, { ...last, t_s: 4, audit_entries: [e2], reason_text: POP_NONE });
St.ingest(s5, { ...last, t_s: 5, audit_entries: [e3], reason_text: null });
const c5 = s5.clips.get("a");
check("audit entry keeps its update's reason line", St.auditReasonText(c5, e1) === POP_TEXT
  && St.auditReasonText(c5, e2) === POP_NONE && St.auditReasonText(c5, e3) === null
  && St.auditReasonText(null, e1) === null && St.auditReasonText(c5, { seq: 9 }) === null
  && JSON.stringify(c5.updates.map((x) => x.u.reason_text)) === JSON.stringify([POP_TEXT, POP_NONE, null]));
// panels with a minimal fake DOM (textContent only, as the page)
class FakeEl {
  constructor(tag) { this.tag = tag; this.children = []; this.attrs = {}; this.dataset = {}; this.textContent = ""; }
  setAttribute(k, v) { this.attrs[k] = v; }
  append(...c) { this.children.push(...c); }
  replaceChildren(...c) { this.children = [...c]; }
  all() { return [this, ...this.children.flatMap((c) => c.all())]; }
}
globalThis.document = { createElement: (t) => new FakeEl(t) };
const Pn = await load("panels.js");
const tbody = new FakeEl("tbody");
Pn.renderAudit(tbody, [e1, e2, e3], () => false, (e) => St.auditReasonText(c5, e));
const cells = tbody.children.map((tr) => tr.children[5]);  // newest first: e3, e2, e1
const spans = (td) => td.children.filter((s) => s.attrs.class === "rtext").map((s) => s.textContent);
check("audit shows the reason line under the codes", cells.length === 3
  && JSON.stringify(spans(cells[2])) === JSON.stringify([POP_TEXT]) && cells[2].textContent === "pitch up"
  && JSON.stringify(spans(cells[1])) === JSON.stringify([POP_NONE]) && cells[1].textContent === "none"
  && spans(cells[0]).length === 0 && tbody.children[2].dataset.reasonText === "true"
  && tbody.children[0].dataset.reasonText === undefined);
const tb2 = new FakeEl("tbody");
Pn.renderAudit(tb2, [e1]);  // the old call without a reason-line lookup still works, unchanged
check("audit without lookup unchanged", tb2.children[0].children[5].children.length === 0
  && tb2.children[0].children[5].textContent === "pitch up");
const ids = Object.fromEntries(["#d-action", "#d-state", "#d-alert", "#d-conf", "#d-safe", "#d-reasons", "#d-reason-text"]
  .map((k) => [k, new FakeEl("x")]));
const droot = { dataset: {}, querySelector: (k) => ids[k] ?? null };
Pn.renderDocket(droot, { ...last, reason_text: POP_TEXT, fsm_reason_codes: ["pitch up", "loudness down"] });
check("docket shows the reason line verbatim", ids["#d-reason-text"].textContent === POP_TEXT
  && ids["#d-reasons"].children.map((c) => c.textContent).join("|") === "pitch up|loudness down");
Pn.renderDocket(droot, null);
const n0 = ids["#d-reason-text"].textContent;
Pn.renderDocket(droot, { ...last, reason_text: POP_NONE, fsm_reason_codes: [] });
check("docket empty and missing", n0 === "n/a" && ids["#d-reason-text"].textContent === POP_NONE
  && ids["#d-reasons"].children[0].textContent === "none received");
delete ids["#d-reason-text"];
Pn.renderDocket(droot, last);  // a page without the element (older index.html) does not break
check("docket without the element", ids["#d-action"].textContent === last.action);
console.log(JSON.stringify(out));
"""


@needs_node
def test_pure_modules_on_the_sample_fixture(tmp_path: Path) -> None:
    if _node_major() < 18:
        pytest.skip("node >= 18 needed for ES modules with top-level await")
    updates = list(A.fixture_updates(SM, duration_s=30))
    audit = [e for u in updates for e in u["audit_entries"]][-6:]
    data = tmp_path / "fixture.json"
    data.write_text(json.dumps({"updates": updates, "audit_tail": audit}), encoding="utf-8")
    runner = tmp_path / "runner.mjs"
    runner.write_text(NODE_RUNNER, encoding="utf-8")
    r = subprocess.run([NODE, str(runner), WEB.as_posix(), str(data)], capture_output=True, text=True,
                       timeout=120, cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    results = json.loads(r.stdout.strip().splitlines()[-1])
    failed = [k for k, ok in results.items() if not ok]
    assert len(results) >= 63 and not failed, failed
    for name in ("reason line verbatim", "audit entry keeps its update's reason line",
                 "audit shows the reason line under the codes", "docket shows the reason line verbatim"):
        assert results.get(name) is True, name


# ============================================================================ server: ?source=fixture
@pytest.fixture
def no_outbound(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    seen: list[Any] = []
    real = socket.socket.connect

    def connect(self: socket.socket, address: Any) -> Any:
        if isinstance(address, tuple) and address[0] not in ("127.0.0.1", "localhost", "::1"):
            seen.append(address)
            raise OSError("outbound connection refused by the test")
        return real(self, address)

    monkeypatch.setattr(socket.socket, "connect", connect)
    return seen


def _get(port: int, path: str, method: str = "GET") -> tuple[int, dict[str, str], bytes]:
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    c.request(method, path)
    r = c.getresponse()
    body = r.read()
    c.close()
    return r.status, dict(r.getheaders()), body


def _events(port: int, path: str) -> list[tuple[str, str]]:
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    c.request("GET", path)
    r = c.getresponse()
    assert r.status == 200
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
def serve(no_outbound: list[Any]):
    servers: list[S.DemoServer] = []

    def start(session: S.Session, factory: Any, scenes: Path = ROOT / "demo" / "no-scenes.json") -> int:
        srv = S.make_server(0, session, WEB, scenes, fixture_factory=factory)
        srv.realtime = False
        threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()
        servers.append(srv)
        return srv.server_address[1]

    yield start
    for srv in servers:
        for s in srv.all_sessions():
            s.stop()
        srv.shutdown()
        srv.server_close()
    assert no_outbound == []


def _not_a_fixture_session() -> S.Session:
    """Stands in for an engine / replay session (emits nothing; no model, no audio)."""
    return S.Session(S.SessionInfo("replay", None, notes=["test stand-in"]), lambda emit, stop: None)


def test_source_fixture_query_serves_the_sample_fixture_whatever_the_server_source(serve: Any) -> None:
    args = S.parse_args(["--source", "replay", "--no-realtime"])
    port = serve(_not_a_fixture_session(), S.fixture_factory(args, ROOT))
    assert json.loads(_get(port, "/status")[2])["mode"] == "replay"
    st = json.loads(_get(port, "/status?source=fixture")[2])
    assert st["mode"] == "fixture" and st["banner"] == "SAMPLE DATA" and st["sample"] is True
    assert st["warmup_voiced_s"] == A.SAMPLE_WARMUP_VOICED_S and [c["clip"] for c in st["clips"]] == ["a"]
    ev = _events(port, "/events?source=fixture")
    assert ev[0][0] == "meta" and json.loads(ev[0][1])["banner"] == "SAMPLE DATA" and ev[-1][0] == "end"
    ups = [json.loads(d) for n, d in ev if n == "update"]
    assert ups == list(A.fixture_updates(SM)) and all(u["source"] == "sample" for u in ups)
    pair = [json.loads(d) for n, d in _events(port, "/events?source=fixture&pair=1") if n == "update"]
    assert {u["clip"] for u in pair} == {"a", "b"} and all(u["sentence_id"] == "sample:s01" for u in pair)
    code, _, body = _get(port, "/restart?source=fixture", "POST")
    assert code == 200 and json.loads(body) == {"restarted": True}
    assert [json.loads(d) for n, d in _events(port, "/events?source=fixture") if n == "update"] == ups
    # the server's own session was never touched
    assert json.loads(_get(port, "/status")[2])["n_updates"] == 0


def test_fixture_query_on_a_fixture_server_uses_its_own_session(serve: Any) -> None:
    sess, _ = S.build_session(S.parse_args(["--source", "fixture", "--no-realtime"]), ROOT)
    port = serve(sess, None)
    a = [json.loads(d) for n, d in _events(port, "/events?source=fixture") if n == "update"]
    assert a == [json.loads(d) for n, d in _events(port, "/events") if n == "update"]
    assert _get(port, "/status?source=fixture&pair=1")[0] == 404  # no factory: not available


def test_server_serves_the_built_page_and_every_file_it_references(serve: Any) -> None:
    port = serve(_not_a_fixture_session(), None)
    code, hdr, body = _get(port, "/?source=fixture")
    assert code == 200 and hdr["Content-Type"].startswith("text/html")
    assert body == (WEB / "index.html").read_bytes()  # the built page, not the placeholder
    for rel in REQUIRED:
        code, hdr, _ = _get(port, "/" + rel)
        want = {".html": "text/html", ".css": "text/css", ".js": "text/javascript"}[Path(rel).suffix]
        assert code == 200 and hdr["Content-Type"].startswith(want), rel
    assert _get(port, "/?source=fixture")[0] == 200 and _get(port, "/status?source=fixture")[0] == 404


# ============================================================================ safety layer untouched (keep last)
def test_zz_safety_layer_files_are_unchanged_by_this_test_run() -> None:
    assert _safety_hashes() == SAFETY_BEFORE
