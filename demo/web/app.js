// VAANI-Safe demo page: wires the /events stream to the store and the renderers.
// Plain ES modules, no framework, no build step, nothing loaded from outside this folder.
// `?source=fixture` (optionally `&pair=1`) asks the local server for its SAMPLE DATA fixture,
// so the page can be built without a checkpoint. `?scene=<id>` plays a presenter scene of
// demo/scenes.json (keys N / P step through them).
//
// The page DISPLAYS what arrives. It never computes a safety state or an action: fsm_state,
// action, reason codes and audit entries are shown exactly as received.
//
// Layout: a slim sticky status bar; section 1 is the first screen (header, paper roll,
// caption, the one safety strip); sections 2-7 follow. Keys: N / P scene, Space pause /
// resume the display, R restart, F full screen, 1-7 jump to a section, E ethics (6),
// M machine room (4), ? help.

import {
  baselineText, caption, distressTrend, fmtSigned, isSample, pairCheck, planeNote, sceneLabel, statusParts,
  stepScene, warmupText,
} from "./js/format.js";
import { buildGauge, renderClock, renderConn, renderLatency, renderStamp } from "./js/header.js";
import { columnAt, drawTiming, rawJson, renderLog, renderStages } from "./js/hood.js";
import { drawPairRibbon, sentenceText } from "./js/pair.js";
import {
  renderAudit, renderClipSwitch, renderDeviations, renderDocket, renderEthicsLive, renderLegend, renderLimits,
  renderRatchet, renderScope, renderStripAction,
} from "./js/panels.js";
import { readPalette } from "./js/patterns.js";
import { drawPlane } from "./js/plane.js";
import { drawRoll } from "./js/roll.js";
import {
  auditReasonText, auditTail, clipIds, createStore, ingest, isFinalAudit, reset, smoothedSeries,
} from "./js/store.js";
import { connect } from "./js/stream.js";

const $ = (id) => document.getElementById(id);

function showPageError(msg) {
  const p = $("page-error");
  if (!p) return;
  p.hidden = false;
  p.textContent = `page error: ${msg}`;
}
window.addEventListener("error", (e) => showPageError(e.message || "unknown error"));
window.addEventListener("unhandledrejection", (e) => showPageError(String(e.reason)));

const params = new URLSearchParams(window.location.search);
const fixture = params.get("source") === "fixture";
const pair = ["1", "true"].includes(params.get("pair") || "");
let sceneId = params.get("scene") || null;  // a presenter scene, or null for the server's / fixture session
// the query that picks the session: a scene, the SAMPLE fixture, or the server's own session
function query() {
  if (sceneId) return `?scene=${encodeURIComponent(sceneId)}`;
  return fixture ? `?source=fixture${pair ? "&pair=1" : ""}` : "";
}
const eventsUrl = () => `/events${query()}`;
const restartUrl = () => `/restart${query()}`;
// section ids in order (keys 1-7 jump to them)
const SECTIONS = ["live-call", "voice-map", "audit-trail", "under-the-hood", "same-sentence", "handoff", "scope"];

const CONN_LOST = "connection to the demo server lost: the screen shows the last update received; retrying every 2 s";
const store = createStore();
const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)");
let pal = null;
let selected = null;
let shownT = null;
let needsDraw = true;
let panelsDirty = true;
let paused = false;
let lastFrame = performance.now();
let stream = null;
let scenes = [];          // from /scenes: [{id, title, source, pair, playable, why_not}]
let explain = false;      // section 4: one plain sentence under each stage name
let logUpdates = [];      // the updates behind the log lines (for the raw-JSON hover)
let chartGeom = null;     // the time chart's columns (for the raw-JSON hover)
let chartHover = -1;

const dpr = () => window.devicePixelRatio || 1;

function currentClip() {
  const ids = clipIds(store);
  if (!ids.includes(selected)) selected = ids.length ? ids[0] : null;
  return selected === null ? null : store.clips.get(selected);
}

// the clips drawn on the voice map: the shown clip, or both clips of a pair
function planeClips() {
  const ids = clipIds(store);
  if (ids.length > 1) return ids.slice(0, 2).map((id) => store.clips.get(id));
  return [currentClip()];
}

// the two columns of section 5: clip a and clip b (null where there is none)
function pairClips() {
  const ids = clipIds(store);
  return [ids[0], ids[1]].map((id) => (id === undefined ? null : store.clips.get(id)));
}

function renderStatusBar(u) {
  const s = statusParts(u);
  $("sb-state").textContent = s.state;
  $("sb-action").textContent = s.action;
  $("sb-distress").textContent = s.distress;
  $("sb-distress-item").title = s.raw;
  $("statusline").dataset.signal = String(s.signal);
  $("sb-sample").hidden = !isSample(store.meta, u) || (!store.meta && !u);
  const scene = sceneLabel(scenes, sceneId);
  $("sb-scene").textContent = scene;
  $("sb-scene").hidden = !scene;
}

function renderPlanes() {
  const clips = planeClips();
  const two = clips.length > 1;
  $("planes").dataset.n = String(clips.length);
  $("plane-fig-2").hidden = !two;
  clips.forEach((clip, i) => {
    const n = i + 1;
    const u = clip ? clip.last : null;
    $(`plane-cap-${n}`).textContent = clip ? `borrower, clip ${clip.id}` : "borrower";
    $(`ro-arousal-${n}`).textContent = fmtSigned(u ? u.arousal : null);
    $(`ro-valence-${n}`).textContent = fmtSigned(u ? u.valence : null);
    $(`plane-note-${n}`).textContent = planeNote(u);
  });
}

// 4. the machine room (the clip shown in the safety strip)
function renderHood(clip, clipLabel) {
  const u = clip ? clip.last : null;
  $("hood-clip").textContent = clipLabel;
  const base = $("hood-baseline");
  base.textContent = u ? baselineText(u) : "";
  base.dataset.state = u && u.baseline_warmup_done === false ? "learning" : "";
  renderStages($("stages"), u, explain);
  logUpdates = renderLog($("mlog"), clip);
  renderDeviations($("hood-devs"), $("hood-dev-note"), u);
}

// 5. the matched-text pair: the same received fields per clip, side by side
function renderPair() {
  const [a, b] = pairClips();
  const check = b ? pairCheck(a ? a.sentenceId : null, b.sentenceId)
    : { ok: false, text: "one clip only: this view needs a pair (press N for a pair scene)" };
  $("pair-check").textContent = check.text;
  $("pair-check").dataset.ok = String(check.ok);
  [["a", a], ["b", b]].forEach(([k, clip]) => {
    $(`pair-sid-${k}`).textContent = sentenceText(clip);
    renderDeviations($(`pair-devs-${k}`), $(`pair-dev-note-${k}`), clip ? clip.last : null);
  });
}

function renderPanels() {
  const ids = clipIds(store);
  const clip = currentClip();
  const u = clip ? clip.last : null;
  document.body.dataset.clips = String(ids.length);
  renderStatusBar(u);
  renderClock($("clock"), store.headT);
  renderStamp($("stamp"), $("stamp-sub"), store.meta, u);
  renderLatency($("gauge"), $("lat-last"), $("lat-p95"), store.lastLatency, store.latencies, isSample(store.meta, u));
  const warm = $("warmup");
  warm.textContent = warmupText(u, store.meta ? store.meta.warmup_voiced_s : null);
  warm.dataset.state = u && u.baseline_warmup_done === false ? "learning" : "";
  const text = caption(u, distressTrend(smoothedSeries(clip)));
  $("caption-text").textContent = ids.length > 1 && u ? `Clip ${u.clip}: ${text}` : text;
  const clipLabel = ids.length > 1 && clip ? `clip ${clip.id}` : "";
  $("strip-clip").textContent = clipLabel;
  $("audit-clip").textContent = clipLabel;
  $("ethics-clip").textContent = clipLabel;
  renderRatchet($("ratchet"), $("latch-note"), u);
  renderStripAction($("strip-action"), $("s-action"), $("s-reasons"), u);
  renderDocket($("docket"), u);
  renderAudit($("audit"), auditTail(clip, 6), (e) => isFinalAudit(clip, e), (e) => auditReasonText(clip, e));
  renderEthicsLive($("e-state"), $("e-reasons"), u);
  renderLegend($("legend"), u, pal, dpr());
  renderLegend($("legend-scope"), u, pal, dpr());
  renderLimits($("limits"), store.meta);
  renderPlanes();
  renderHood(clip, clipLabel);
  renderPair();
  renderClipSwitch($("clip-switch"), ids, selected, (id) => {
    selected = id;
    panelsDirty = true;
    needsDraw = true;
  });
}

function restart(statusNode) {
  if (!store.meta || !store.meta.restartable) {
    if (statusNode) statusNode.textContent = "restart is not available for this session.";
    return;
  }
  fetch(restartUrl(), { method: "POST" })
    .then((r) => {
      if (r.ok) stream.reopen();
      else if (statusNode) statusNode.textContent = `restart refused (HTTP ${r.status}).`;
    })
    .catch(() => { if (statusNode) statusNode.textContent = "restart failed (server unreachable)."; });
}

function renderEnd(note) {
  const box = $("session-end");
  box.replaceChildren();
  if (store.serverError) {
    const s = document.createElement("span");
    s.textContent = `source stopped with an error: ${store.serverError}`;
    box.append(s);
  }
  if (note) {
    const s = document.createElement("span");
    s.textContent = note;
    box.append(s);
  }
  if (!store.ended) return;
  const s = document.createElement("span");
  s.textContent = "session ended.";
  box.append(s);
  if (store.meta && store.meta.restartable) {
    const b = document.createElement("button");
    b.type = "button";
    b.textContent = "run it again (R)";
    b.addEventListener("click", () => restart(s));
    box.append(b);
  }
}

function onNewSession(meta) {
  reset(store, meta);
  shownT = null;
  chartHover = -1;
  $("raw-json").textContent = rawJson(null);
  panelsDirty = true;
  needsDraw = true;
  renderEnd();
}

function frame(now) {
  const dt = Math.min(0.25, (now - lastFrame) / 1000);
  lastFrame = now;
  if (paused) {  // the display is frozen; the stream keeps arriving into the store
    window.requestAnimationFrame(frame);
    return;
  }
  const target = store.headT;
  if (target === null) {
    if (shownT !== null) { shownT = null; needsDraw = true; }
  } else if (shownT === null || reducedMotion.matches || Math.abs(target - shownT) > 5 || target < shownT) {
    if (shownT !== target) { shownT = target; needsDraw = true; }
  } else if (target !== shownT) {
    // the paper glides to the newest update (no motion when reduced motion is requested)
    shownT += (target - shownT) * (1 - Math.exp(-dt / 0.15));
    if (Math.abs(target - shownT) < 0.002) shownT = target;
    needsDraw = true;
  }
  if (panelsDirty) {
    renderPanels();
    panelsDirty = false;
  }
  if (needsDraw) {
    drawRoll($("roll"), store, { now: shownT, pal, dpr: dpr(), selected, ids: clipIds(store) });
    planeClips().forEach((clip, i) => drawPlane($(`plane-${i + 1}`), clip, pal, dpr()));
    chartGeom = drawTiming($("tchart"), currentClip(), pal, dpr(), chartHover);
    pairClips().forEach((clip, i) => {
      const k = i === 0 ? "a" : "b";
      drawPairRibbon($(`pair-ribbon-${k}`), clip, pal, dpr());
      drawPlane($(`pair-plane-${k}`), clip, pal, dpr());
    });
    needsDraw = false;
  }
  window.requestAnimationFrame(frame);
}

// ------------------------------------------------------------------ presenter scenes
function loadScenes() {
  return fetch("/scenes")
    .then((r) => r.json())
    .then((d) => { scenes = Array.isArray(d.scenes) ? d.scenes : []; if (d.error) renderEnd(`scenes: ${d.error}`); })
    .catch(() => { scenes = []; })
    .finally(() => { panelsDirty = true; });
}

// N / P: the next playable scene in that direction (the server checks it can play first)
function switchScene(dir) {
  if (!scenes.length) { renderEnd("no scenes: demo/scenes.json lists none"); return; }
  let id = sceneId;
  let pick = null;
  const skipped = [];
  for (let i = 0; i < scenes.length && !pick; i++) {
    id = stepScene(scenes, id, dir);
    const s = scenes.find((x) => x.id === id);
    if (s.playable) pick = s;
    else skipped.push(`"${s.title}" (${s.why_not || "not playable"})`);
  }
  if (skipped.length) renderEnd(`skipped scene ${skipped.join("; ")}`);
  if (!pick) return;
  id = pick.id;
  fetch(`/status?scene=${encodeURIComponent(id)}`)
    .then((r) => r.json().then((d) => ({ ok: r.ok, d })))
    .then(({ ok, d }) => {
      if (!ok) { renderEnd(`scene not started: ${d.error || "refused"}`); return; }
      sceneId = id;
      window.history.replaceState(null, "", `${window.location.pathname}${query()}`);
      setPaused(false);
      stream.reopen();
    })
    .catch(() => renderEnd("scene not started (server unreachable)"));
}

// ------------------------------------------------------------------ keys and help
function setPaused(on) {
  paused = on;
  $("sb-paused").hidden = !on;
  document.body.dataset.paused = String(on);
  if (!on) { panelsDirty = true; needsDraw = true; }
}

function jump(n) {
  const target = $(SECTIONS[n - 1]);
  if (target) target.scrollIntoView({ behavior: reducedMotion.matches ? "auto" : "smooth", block: "start" });
}

function toggleFullscreen() {
  if (document.fullscreenElement) document.exitFullscreen().catch(() => {});
  else if (document.documentElement.requestFullscreen) {
    document.documentElement.requestFullscreen().catch(() => showPageError("full screen was refused by the browser"));
  }
}

function setHelp(open) {
  $("help").hidden = !open;
  $("help-btn").setAttribute("aria-expanded", String(open));
  if (open) $("help-close").focus();
}

function setExplain(on) {
  explain = on;
  $("explain-btn").setAttribute("aria-pressed", String(on));
  panelsDirty = true;
  if (paused) renderHood(currentClip(), $("hood-clip").textContent);  // a toggle still works while paused
}

function onKey(e) {
  if (e.ctrlKey || e.metaKey || e.altKey) return;
  const tag = e.target && e.target.tagName;
  if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
  if (e.key === " ") {
    if (tag === "BUTTON" || tag === "SUMMARY" || tag === "A") return;  // Space keeps its usual job there
    e.preventDefault();
    setPaused(!paused);
  } else if (e.key === "r" || e.key === "R") {
    renderEnd();
    restart($("session-end"));
  } else if (e.key === "f" || e.key === "F") {
    toggleFullscreen();
  } else if (e.key === "n" || e.key === "N") {
    switchScene(1);
  } else if (e.key === "p" || e.key === "P") {
    switchScene(-1);
  } else if (e.key === "e" || e.key === "E") {
    jump(6);
  } else if (e.key === "m" || e.key === "M") {
    jump(4);
  } else if (/^[1-7]$/.test(e.key)) {
    jump(Number(e.key));
  } else if (e.key === "?") {
    setHelp($("help").hidden);
  } else if (e.key === "Escape") {
    setHelp(false);
  }
}

// raw JSON of a hovered (or focused) log line or chart column; it stays until another is hovered
function wireRawJson() {
  const show = (u) => { $("raw-json").textContent = rawJson(u); };
  const fromLine = (e) => {
    const li = e.target && e.target.closest ? e.target.closest("li[data-k]") : null;
    if (li) show(logUpdates[Number(li.dataset.k)] || null);
  };
  $("mlog").addEventListener("mouseover", fromLine);
  $("mlog").addEventListener("focusin", fromLine);
  const chart = $("tchart");
  chart.addEventListener("mousemove", (e) => {
    const i = columnAt(chartGeom, e.clientX - chart.getBoundingClientRect().left);
    if (i !== chartHover) { chartHover = i; needsDraw = true; }
    if (i >= 0) show(chartGeom.updates[i]);
  });
  chart.addEventListener("mouseleave", () => { chartHover = -1; needsDraw = true; });
}

// the sticky bar's height, so section 1 fills exactly the rest of the screen
function trackBarHeight() {
  const bar = $("topbar");
  const set = () => document.documentElement.style.setProperty("--bar-h", `${Math.ceil(bar.getBoundingClientRect().height)}px`);
  set();
  new ResizeObserver(set).observe(bar);
}

function start() {
  pal = readPalette();
  buildGauge($("gauge"));
  trackBarHeight();
  const ro = new ResizeObserver(() => { needsDraw = true; });
  for (const id of ["roll", "plane-1", "plane-2", "tchart", "pair-ribbon-a", "pair-ribbon-b", "pair-plane-a",
    "pair-plane-b"]) ro.observe($(id).parentElement);
  document.addEventListener("keydown", onKey);
  $("help-btn").addEventListener("click", () => setHelp($("help").hidden));
  $("help-close").addEventListener("click", () => { setHelp(false); $("help-btn").focus(); });
  $("explain-btn").addEventListener("click", () => setExplain(!explain));
  wireRawJson();
  loadScenes();
  fetch("/scope")
    .then((r) => r.json())
    .then((d) => renderScope($("scope-items"), d, false))
    .catch(() => renderScope($("scope-items"), null, true));
  stream = connect(eventsUrl, {
    meta: onNewSession,
    restart: onNewSession,
    update(u) {
      ingest(store, u);
      panelsDirty = true;
      needsDraw = true;
    },
    end(d) {
      store.ended = true;
      const n = d && Number.isInteger(d.n_updates) ? d.n_updates : store.nUpdates;
      renderConn($("conn"), "ended", `session ended (${n} updates)`);
      renderEnd();
    },
    serverError(msg) {
      store.serverError = msg;
      renderConn($("conn"), "error", "source error");
      renderEnd();
    },
    conn(state, text) {
      renderConn($("conn"), state, text);
      // the server went away (restart, crash, laptop sleep): say so plainly; what is on screen is
      // the last update received, and the page starts over from the session's start on reconnect
      if (state === "retrying") renderEnd(CONN_LOST);
    },
    bad: showPageError,
  });
  window.requestAnimationFrame(frame);
}

start();
