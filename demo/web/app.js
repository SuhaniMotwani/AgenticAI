// VAANI-Safe demo page: wires the /events stream to the store and the renderers.
// Plain ES modules, no framework, no build step, nothing loaded from outside this folder.
// `?source=fixture` (optionally `&pair=1`) asks the local server for its SAMPLE DATA fixture,
// so the page can be built without a checkpoint.
//
// The page DISPLAYS what arrives. It never computes a safety state or an action: fsm_state,
// action, reason codes and audit entries are shown exactly as received.

import { caption, distressTrend, fmtSigned, isSample, warmupText } from "./js/format.js";
import { buildGauge, renderClock, renderConn, renderLatency, renderStamp } from "./js/header.js";
import { renderAudit, renderClipSwitch, renderDocket, renderLegend, renderRatchet } from "./js/panels.js";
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

const store = createStore();
const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)");
let pal = null;
let selected = null;
let shownT = null;
let needsDraw = true;
let panelsDirty = true;
let lastFrame = performance.now();
let stream = null;

const dpr = () => window.devicePixelRatio || 1;

function currentClip() {
  const ids = clipIds(store);
  if (!ids.includes(selected)) selected = ids.length ? ids[0] : null;
  return selected === null ? null : store.clips.get(selected);
}

function renderPanels() {
  const ids = clipIds(store);
  const clip = currentClip();
  const u = clip ? clip.last : null;
  document.body.dataset.clips = String(ids.length);
  renderClock($("clock"), store.headT);
  renderStamp($("stamp"), $("stamp-sub"), store.meta, u);
  renderLatency($("gauge"), $("lat-last"), $("lat-p95"), store.lastLatency, store.latencies, isSample(store.meta, u));
  const warm = $("warmup");
  warm.textContent = warmupText(u, store.meta ? store.meta.warmup_voiced_s : null);
  warm.dataset.state = u && u.baseline_warmup_done === false ? "learning" : "";
  $("ro-arousal").textContent = fmtSigned(u ? u.arousal : null);
  $("ro-valence").textContent = fmtSigned(u ? u.valence : null);
  const text = caption(u, distressTrend(smoothedSeries(clip)));
  $("caption-text").textContent = ids.length > 1 && u ? `Clip ${u.clip}: ${text}` : text;
  renderRatchet($("ratchet"), $("latch-note"), u);
  renderDocket($("docket"), u);
  renderAudit($("audit"), auditTail(clip, 6));
  renderLegend($("legend"), u, pal, dpr());
  renderClipSwitch($("clip-switch"), ids, selected, (id) => {
    selected = id;
    panelsDirty = true;
    needsDraw = true;
  });
}

function renderEnd() {
  const box = $("session-end");
  box.replaceChildren();
  if (store.serverError) {
    const s = document.createElement("span");
    s.textContent = `source stopped with an error: ${store.serverError}`;
    box.append(s);
  }
  if (!store.ended) return;
  const s = document.createElement("span");
  s.textContent = "session ended.";
  box.append(s);
  if (store.meta && store.meta.restartable) {
    const b = document.createElement("button");
    b.type = "button";
    b.textContent = "run it again";
    b.addEventListener("click", () => {
      fetch(RESTART_URL, { method: "POST" })
        .then((r) => {
          if (r.ok) stream.reopen();
          else s.textContent = `session ended; restart refused (HTTP ${r.status}).`;
        })
        .catch(() => { s.textContent = "session ended; restart failed (server unreachable)."; });
    });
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
    drawPlane($("plane"), currentClip(), pal, dpr());
    needsDraw = false;
  }
  window.requestAnimationFrame(frame);
}

function start() {
  pal = readPalette();
  buildGauge($("gauge"));
  const ro = new ResizeObserver(() => { needsDraw = true; });
  ro.observe($("roll").parentElement);
  ro.observe($("plane").parentElement);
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
