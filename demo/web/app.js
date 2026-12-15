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
  baselineText, caption, distressTrend, fmt, fmtSigned, isSample, pairCheck, planeNote, sceneLabel, statusParts,
  stepScene, warmupText,
} from "./js/format.js";
import { buildGauge, renderClock, renderConn, renderLatency, renderStamp } from "./js/header.js";
import { levelFraction } from "./js/downsample.js";
import { renderGuidance } from "./js/guidance.js";
import { columnAt, drawTiming, rawJson, renderLog, renderStages } from "./js/hood.js";
import {
  ALTERNATIVES, chunkSender, countdownText, failureText, FIXED_NOTE, LISTENING_TEXT, livePost, MAX_UPLOAD_BYTES,
  notSure, openMic, pageToken, scoresOnly, TRY_SENTENCE, TRY_TAKES, uploadNote,
} from "./js/live.js";
import { drawPairRibbon, sentenceText } from "./js/pair.js";
import {
  renderAudit, renderClipSwitch, renderDeviations, renderDocket, renderEthicsLive, renderLegend, renderLimits,
  renderRatchet, renderScope, renderStripAction,
} from "./js/panels.js";
import { initPager } from "./js/pager.js";  // UI1: the paged layout
import { readPalette } from "./js/patterns.js";
import { probeToken, renderEthicsNote, renderEvidence, renderLockedChips, renderStored, setupProbe } from "./js/safety-panels.js";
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
let browserMode = false;  // following the browser-input session (microphone or WAV file)
// the query that picks the session: browser input, a scene, the SAMPLE fixture, or the server's own session
function query() {
  if (browserMode) return "?source=browser";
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
let guidance = null;      // /guidance: {guidance: {name: line}, allowed: {state: [actions]}}
let pager = null;         // UI1: js/pager.js (one page per section); null when the page has no sections
// browser input (only when the server runs --browser-input and put its token in this page)
const token = pageToken(document);
let liveInfo = null;      // /live/info
let mic = null;           // the open microphone (live.js openMic handle)
let sender = null;        // the chunk sender of the running microphone session
let micT0 = null;         // when the first chunk was sent (ms, performance.now)
let sentSamples = 0;
let uploading = false;    // a WAV file is playing through the engine
let starting = false;
let tryTake = null;       // "calm" / "upset" while a Try-it take runs
const tryUpdates = { calm: [], upset: [] };  // Try it yourself: scores only (live.js scoresOnly), this page only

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

// Try it yourself: the two takes as clips (built from the kept scores), or null when there is none
function tryClips() {
  if (!tryUpdates.calm.length && !tryUpdates.upset.length) return null;
  const s = createStore();
  for (const k of ["calm", "upset"]) for (const u of tryUpdates[k]) ingest(s, u);
  return ["calm", "upset"].map((k) => s.clips.get(k) || null);
}

// the two columns of section 5: clip a and clip b (null where there is none); the two takes of
// "Try it yourself" when there are any
function pairClips() {
  const takes = tryClips();
  if (takes) return takes;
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
  const takes = tryClips() !== null;
  const [a, b] = pairClips();
  let check = b ? pairCheck(a ? a.sentenceId : null, b.sentenceId)
    : { ok: false, text: "one clip only: this view needs a pair (press N for a pair scene)" };
  if (takes) {
    check = a && b ? { ok: true, text: "your voice: the same sentence, said twice (scores only; a demonstration, not a measurement)" }
      : { ok: false, text: "your voice: say the sentence once more for the second take" };
  }
  $("pair-check").textContent = check.text;
  $("pair-check").dataset.ok = String(check.ok);
  $("pair-who-a").textContent = takes ? TRY_TAKES.calm : "clip a";
  $("pair-who-b").textContent = takes ? TRY_TAKES.upset : "clip b";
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
  renderGuidance($("s-guidance"), u, guidance);  // the received action's line, for the agent only
  renderLockedChips($("lock-chips"), u, guidance);  // D6: the received state's action set, from /guidance
  renderLiveStatus(u);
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

// UI2: the no-flag start fell back to SAMPLE DATA: the server's one line naming the missing file
function renderStartNote(meta) {
  const p = $("start-note");
  const t = meta && typeof meta.start_note === "string" ? meta.start_note : "";
  p.textContent = t;
  p.hidden = !t;
}

function onNewSession(meta) {
  // the server replays a session from its start on every connect: a running take starts over too
  if (browserMode && tryTake) tryUpdates[tryTake] = [];
  renderStartNote(meta);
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

// ------------------------------------------------------------------ browser input (microphone, WAV file)
function showFail(text) {
  const p = $("live-fail");
  p.textContent = text || "";
  p.hidden = !text;
}

// the plain line under the controls after an upload (stereo only); cleared by any new start
function showUploadNote(text) {
  const p = $("upload-note");
  p.textContent = text || "";
  p.hidden = !text;
}

function setLiveUi() {
  const running = Boolean(mic) || uploading || starting;
  $("mic-start").disabled = running;
  $("mic-stop").disabled = !(mic || uploading);
  $("wav-file").disabled = running;
  $("try-calm").disabled = running;
  $("try-upset").disabled = running;
  $("try-stop").disabled = !(mic && tryTake);
  $("mic-listening").hidden = !mic;
  if (!mic) $("mic-level").style.setProperty("--level", "0");
  updateCountdown();
}

function updateCountdown() {
  const gotUpdate = browserMode && store.nUpdates > 0;
  const el = $("mic-countdown");
  if (!mic || micT0 === null) { el.textContent = mic ? countdownText(0, liveInfo && liveInfo.window_s, gotUpdate) : ""; return; }
  el.textContent = countdownText((performance.now() - micT0) / 1000, liveInfo && liveInfo.window_s, gotUpdate);
}

// the scoring indicator and the "not sure" label of the browser-input session
function renderLiveStatus(u) {
  if (!liveInfo) return;
  const sc = $("mic-scoring");
  if (!browserMode) {
    sc.textContent = "";
    sc.dataset.active = "false";
  } else if (store.ended) {
    sc.textContent = `scoring finished: ${store.nUpdates} updates`;
    sc.dataset.active = "false";
  } else if (u) {
    sc.textContent = `scoring: update ${store.nUpdates}, audio time ${fmt(u.t_s, 1)} s`;
    sc.dataset.active = "true";
  } else {
    sc.textContent = mic || uploading ? "scoring: waiting for the first window" : "";
    sc.dataset.active = "false";
  }
  const unsure = browserMode && notSure(u, liveInfo.min_confidence);
  const ns = $("mic-notsure");
  ns.hidden = !unsure;
  ns.title = unsure ? `confidence ${fmt(u.confidence)} is below the configured minimum ${fmt(liveInfo.min_confidence)}` : "";
  updateCountdown();
}

// follow the browser-input session on the event stream
function followBrowserSession() {
  browserMode = true;
  sceneId = null;
  window.history.replaceState(null, "", window.location.pathname);
  setPaused(false);
  stream.reopen();
}

function onChunk(buf) {
  if (!sender) return;
  if (micT0 === null) micT0 = performance.now();
  sentSamples += buf.byteLength / 2;
  sender.send(buf);
  if (liveInfo && sentSamples >= liveInfo.max_session_s * liveInfo.sample_rate_hz) stopMic("limit");
}

async function startMic(take) {
  if (mic || uploading || starting) return;
  showFail("");
  showUploadNote("");
  starting = true;
  setLiveUi();
  try {
    mic = await openMic({ onChunk, onLevel: (r) => $("mic-level").style.setProperty("--level", String(levelFraction(r))) });
  } catch (err) {
    starting = false;
    setLiveUi();
    showFail(failureText(err && err.kind ? err.kind : "unsupported"));
    return;
  }
  let r = null;
  try {
    r = await livePost("start", token);
  } catch (err) {
    r = null;
  }
  starting = false;
  if (!r || !r.ok) {
    const m = mic;
    mic = null;
    m.stop();
    setLiveUi();
    showFail(r && r.data && r.data.error ? `${r.data.error}. ${ALTERNATIVES}` : failureText("connection"));
    return;
  }
  micT0 = null;
  sentSamples = 0;
  sender = chunkSender(token, (kind) => stopMic(kind));
  tryTake = take || null;
  if (tryTake) tryUpdates[tryTake] = [];
  followBrowserSession();
  setLiveUi();
}

// stop the microphone: the last chunks are sent, then the server scores the final partial window
async function stopMic(failKind) {
  if (!mic) return;
  const m = mic;
  const s = sender;
  mic = null;
  sender = null;
  m.stop();
  setLiveUi();
  let kind = failKind || null;
  if (s) await s.drained();
  if (kind !== "connection") {
    try {
      await livePost("stop", token);
    } catch (err) {
      kind = "connection";
    }
  }
  if (kind) showFail(failureText(kind));
}

async function stopUpload() {
  try {
    await livePost("stop", token);
  } catch (err) {
    showFail(failureText("connection"));
  }
}

async function uploadFile(file) {
  if (!file || mic || uploading || starting) return;
  showFail("");
  showUploadNote("");
  if (file.size > MAX_UPLOAD_BYTES) { showFail("the file is larger than 20 MB"); return; }
  starting = true;
  setLiveUi();
  let r = null;
  try {
    r = await livePost("upload", token, await file.arrayBuffer());  // the bytes go to the local server only
  } catch (err) {
    r = null;
  }
  starting = false;
  $("wav-file").value = "";
  if (!r || !r.ok) {
    setLiveUi();
    showFail(r && r.data && r.data.error ? `${r.data.error}.` : failureText("connection"));
    return;
  }
  uploading = true;
  tryTake = null;
  showUploadNote(uploadNote(r.data && r.data.channels));
  followBrowserSession();
  setLiveUi();
}

function resetTakes() {
  if (mic && tryTake) stopMic();
  tryTake = null;
  tryUpdates.calm = [];
  tryUpdates.upset = [];
  $("try-status").textContent = "";
  panelsDirty = true;
  needsDraw = true;
  setLiveUi();
}

function setupBrowserInput() {
  if (!token) return;  // the server did not enable browser input (no token in this page)
  fetch("/live/info")
    .then((r) => r.json())
    .then((d) => {
      if (!d || d.available !== true) return;
      liveInfo = d;
      $("live-note").textContent = FIXED_NOTE;
      $("mic-listening").textContent = LISTENING_TEXT;
      $("try-sentence").textContent = TRY_SENTENCE;
      $("live-input").hidden = false;
      $("try-it").hidden = false;
      $("mic-start").addEventListener("click", () => startMic(null));
      $("mic-stop").addEventListener("click", () => (mic ? stopMic() : stopUpload()));
      $("wav-file").addEventListener("change", (e) => uploadFile(e.target.files && e.target.files[0]));
      $("try-calm").addEventListener("click", () => startMic("calm"));
      $("try-upset").addEventListener("click", () => startMic("upset"));
      $("try-stop").addEventListener("click", () => stopMic());
      $("try-reset").addEventListener("click", resetTakes);
      window.setInterval(updateCountdown, 250);
      setLiveUi();
    })
    .catch(() => {});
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
      if (mic) stopMic();
      browserMode = false;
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
  if (target && pager && pager.goTo(target.id)) return;  // UI1: show that page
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

// ------------------------------------------------------------------ D6: check it yourself
function setupD6() {
  fetch("/storage")
    .then((r) => r.json())
    .then((d) => renderStored($("stored-items"), $("stored-audit"), d))
    .catch(() => renderStored($("stored-items"), $("stored-audit"), null));
  fetch("/evidence")
    .then((r) => r.json().then((d) => ({ ok: r.ok, d })))
    .then(({ ok, d }) => renderEvidence($("evidence"), d, !ok))
    .catch(() => renderEvidence($("evidence"), null, true));
  const els = {
    status: $("probe-status"), steps: $("probe-steps"), seq: $("probe-seq"), clear: $("probe-clear"),
    asks: $("probe-asks"), state: $("probe-state"), allowed: $("probe-allowed"), request: $("probe-request"),
    trace: $("probe-trace"), fuzz: $("probe-fuzz"), fuzzOut: $("probe-fuzz-out"),
  };
  fetch("/probe/info")
    .then((r) => r.json())
    .then((d) => setupProbe(els, probeToken(document), d))
    .catch(() => setupProbe(els, "", null));
}

// ------------------------------------------------------------------ D7: the ethics and fairness note (section 6)
function setupEthicsNote() {
  const get = (url) => fetch(url)
    .then((r) => r.json().then((d) => (r.ok ? d : { ...d, failed: true })))
    .catch(() => null);
  Promise.all([get("/ethics"), get("/evidence")])
    .then(([note, ev]) => renderEthicsNote($("ethics-note"), $("ethics-fairness"), note, ev));
}

function start() {
  pal = readPalette();
  buildGauge($("gauge"));
  trackBarHeight();
  const ro = new ResizeObserver(() => { needsDraw = true; });
  for (const id of ["roll", "plane-1", "plane-2", "tchart", "pair-ribbon-a", "pair-ribbon-b", "pair-plane-a",
    "pair-plane-b"]) ro.observe($(id).parentElement);
  document.addEventListener("keydown", onKey);
  // UI1: the paged layout; a page that is shown is redrawn with the existing drawing code
  pager = initPager(document, { onShow() { needsDraw = true; panelsDirty = true; } });
  $("help-btn").addEventListener("click", () => setHelp($("help").hidden));
  $("help-close").addEventListener("click", () => { setHelp(false); $("help-btn").focus(); });
  $("explain-btn").addEventListener("click", () => setExplain(!explain));
  wireRawJson();
  loadScenes();
  fetch("/scope")
    .then((r) => r.json())
    .then((d) => renderScope($("scope-items"), d, false))
    .catch(() => renderScope($("scope-items"), null, true));
  fetch("/guidance")
    .then((r) => r.json())
    .then((d) => { guidance = d && d.guidance && d.allowed ? d : null; panelsDirty = true; })
    .catch(() => { guidance = null; });
  setupD6();
  setupEthicsNote();
  setupBrowserInput();
  stream = connect(eventsUrl, {
    meta: onNewSession,
    restart: onNewSession,
    update(u) {
      ingest(store, u);
      if (browserMode && tryTake) tryUpdates[tryTake].push(scoresOnly(u, tryTake));
      panelsDirty = true;
      needsDraw = true;
    },
    end(d) {
      store.ended = true;
      const n = d && Number.isInteger(d.n_updates) ? d.n_updates : store.nUpdates;
      renderConn($("conn"), "ended", `session ended (${n} updates)`);
      renderEnd();
      if (browserMode) {
        // the server ended the session while the microphone was still open: the limit, or no chunk arrived
        if (mic) stopMic(liveInfo && sentSamples >= liveInfo.max_session_s * liveInfo.sample_rate_hz ? "limit" : "connection");
        if (tryTake) $("try-status").textContent = `${TRY_TAKES[tryTake]}: ${tryUpdates[tryTake].length} updates kept (scores only)`;
        tryTake = null;
        uploading = false;
        setLiveUi();
      }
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
      if (state === "retrying" && browserMode && mic) stopMic("connection");
    },
    bad: showPageError,
  });
  window.requestAnimationFrame(frame);
}

start();
