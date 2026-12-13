// VAANI-Safe demo page: wires the /events stream to the store and the renderers.
// Plain ES modules, no framework, no build step, nothing loaded from outside this folder.
// `?source=fixture` (optionally `&pair=1`) asks the local server for its SAMPLE DATA fixture,
// so the page can be built without a checkpoint.
//
// The page DISPLAYS what arrives. It never computes a safety state or an action: fsm_state,
// action, reason codes and audit entries are shown exactly as received.
//
// Layout (D2b): a slim sticky status bar; section 1 is the first screen (header, paper roll,
// caption, the one safety strip); sections 2-7 follow. Keys: Space pause / resume the display,
// R restart, F full screen, 1-7 jump to a section, ? help.

import { caption, distressTrend, fmtSigned, isSample, planeNote, statusParts, warmupText } from "./js/format.js";
import { buildGauge, renderClock, renderConn, renderLatency, renderStamp } from "./js/header.js";
import {
  renderAudit, renderClipSwitch, renderDocket, renderLegend, renderLimits, renderRatchet, renderStripAction,
} from "./js/panels.js";
import { readPalette } from "./js/patterns.js";
import { drawPlane } from "./js/plane.js";
import { drawRoll } from "./js/roll.js";
import { auditTail, clipIds, createStore, ingest, reset, smoothedSeries } from "./js/store.js";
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
const query = fixture ? `?source=fixture${pair ? "&pair=1" : ""}` : "";
const EVENTS_URL = `/events${query}`;
const RESTART_URL = `/restart${query}`;
// section ids in order (keys 1-7 jump to them)
const SECTIONS = ["live-call", "voice-map", "audit-trail", "under-the-hood", "same-sentence", "handoff", "scope"];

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

function renderStatusBar(u) {
  const s = statusParts(u);
  $("sb-state").textContent = s.state;
  $("sb-action").textContent = s.action;
  $("sb-distress").textContent = s.distress;
  $("statusline").dataset.signal = String(s.signal);
  $("sb-sample").hidden = !isSample(store.meta, u) || (!store.meta && !u);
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
  renderRatchet($("ratchet"), $("latch-note"), u);
  renderStripAction($("strip-action"), $("s-action"), $("s-reasons"), u);
  renderDocket($("docket"), u);
  renderAudit($("audit"), auditTail(clip, 6));
  renderLegend($("legend"), u, pal, dpr());
  renderLegend($("legend-scope"), u, pal, dpr());
  renderLimits($("limits"), store.meta);
  renderPlanes();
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
  fetch(RESTART_URL, { method: "POST" })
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
    needsDraw = false;
  }
  window.requestAnimationFrame(frame);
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
  } else if (/^[1-7]$/.test(e.key)) {
    jump(Number(e.key));
  } else if (e.key === "?") {
    setHelp($("help").hidden);
  } else if (e.key === "Escape") {
    setHelp(false);
  }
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
  ro.observe($("roll").parentElement);
  ro.observe($("plane-1").parentElement);
  ro.observe($("plane-2").parentElement);
  document.addEventListener("keydown", onKey);
  $("help-btn").addEventListener("click", () => setHelp($("help").hidden));
  $("help-close").addEventListener("click", () => { setHelp(false); $("help-btn").focus(); });
  stream = connect(EVENTS_URL, {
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
    conn: (state, text) => renderConn($("conn"), state, text),
    bad: showPageError,
  });
  window.requestAnimationFrame(frame);
}

start();
