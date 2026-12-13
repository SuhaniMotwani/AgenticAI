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
import json
import re
import shutil
import socket
import subprocess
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

MODULES = ("format.js", "store.js", "patterns.js", "roll.js", "plane.js", "panels.js", "header.js", "stream.js")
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
    assert "distress (uncalibrated)" in body and ">SAMPLE DATA<" in body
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
check("stamp live", F.sourceStamp({ mode: "engine", sample: false, banner: null }, eng).text
  === "LIVE ENGINE · run1/seed_1 best epoch 3 sha256:abc");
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
    assert len(results) >= 30 and not failed, failed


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

    def start(session: S.Session, factory: Any) -> int:
        srv = S.make_server(0, session, WEB, ROOT / "demo" / "no-scenes.json", fixture_factory=factory)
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
