// What the page has received, per clip (no DOM). Updates are kept as received; the store adds
// only drawing helpers (the time span each window covers on the roll). It never derives a
// safety state or an action: those are read from the latest update as they arrived.

import { isFinalPartial, isNum, P95_WINDOW, smoothedDistress } from "./format.js";

export const KEEP_UPDATES = 900; // per clip (15 min at one update per second)
export const KEEP_AUDIT = 60;

export function createStore() {
  return {
    meta: null, clips: new Map(), latencies: [], lastLatency: null, headT: null,
    ended: false, serverError: null, nUpdates: 0,
  };
}

function ensureClip(store, id, info) {
  let c = store.clips.get(id);
  if (!c) {
    c = {
      id, updates: [], audit: [], last: null, lastWindowT: null, peakMax: 0,
      finalAudit: new WeakSet(),  // audit entries that arrived with a final partial window
      reasonText: new WeakMap(),  // audit entry -> the reason_text of the update that carried it
      sentenceId: info ? info.sentence_id ?? null : null,
    };
    store.clips.set(id, c);
  }
  return c;
}

// A new session (the "meta" event, a "restart", or a reconnect, which replays from the start).
export function reset(store, meta) {
  const fresh = createStore();
  Object.assign(store, fresh, { meta: meta ?? null });
  for (const info of (meta && Array.isArray(meta.clips)) ? meta.clips : []) ensureClip(store, info.clip, info);
  return store;
}

export function ingest(store, u) {
  const c = ensureClip(store, u.clip ?? "a", null);
  if (u.sentence_id != null) c.sentenceId = u.sentence_id;
  let spanStart = null;
  if (u.kind === "window" && isNum(u.t_s)) {
    const ws = isNum(u.window_start_s) ? u.window_start_s : u.t_s;
    const prev = c.lastWindowT;
    spanStart = isNum(prev) && prev < u.t_s && prev >= ws ? prev : ws;
    c.lastWindowT = u.t_s;
  }
  c.updates.push({ u, spanStart });
  if (c.updates.length > KEEP_UPDATES) c.updates.splice(0, c.updates.length - KEEP_UPDATES);
  if (Array.isArray(u.audit_entries)) {
    for (const e of u.audit_entries) {
      c.audit.push(e);
      if (isFinalPartial(u) && e && typeof e === "object") c.finalAudit.add(e);
      if (e && typeof e === "object" && typeof u.reason_text === "string") c.reasonText.set(e, u.reason_text);
    }
    if (c.audit.length > KEEP_AUDIT) c.audit.splice(0, c.audit.length - KEEP_AUDIT);
  }
  if (Array.isArray(u.envelope_peaks)) {
    for (const p of u.envelope_peaks) if (isNum(p) && p > c.peakMax) c.peakMax = p;
  }
  store.lastLatency = isNum(u.latency_ms) ? u.latency_ms : null;
  if (isNum(u.latency_ms)) {
    store.latencies.push(u.latency_ms);
    if (store.latencies.length > P95_WINDOW) store.latencies.splice(0, store.latencies.length - P95_WINDOW);
  }
  if (isNum(u.t_s) && (store.headT === null || u.t_s > store.headT)) store.headT = u.t_s;
  c.last = u;
  store.nUpdates += 1;
  return c;
}

export function clipIds(store) {
  return [...store.clips.keys()];
}

export function auditTail(clip, n = 6) {
  return clip ? clip.audit.slice(-n) : [];
}

// true if this received audit entry arrived with the clip's final partial window
export function isFinalAudit(clip, entry) {
  return Boolean(clip && entry && typeof entry === "object" && clip.finalAudit.has(entry));
}

// the received reason_text of the update that carried this audit entry, or null
export function auditReasonText(clip, entry) {
  if (!clip || !entry || typeof entry !== "object") return null;
  const t = clip.reasonText.get(entry);
  return typeof t === "string" && t.length ? t : null;
}

// received smoothed distress of one clip as [{t, v}] (v null when the update had none)
export function smoothedSeries(clip) {
  return clip ? clip.updates.map(({ u }) => ({ t: u.t_s, v: smoothedDistress(u) })) : [];
}

// received (valence, arousal) points of the last `seconds` before the clip's latest update
export function trail(clip, seconds = 20) {
  if (!clip || !clip.last || !isNum(clip.last.t_s)) return [];
  const t1 = clip.last.t_s;
  const out = [];
  for (const { u } of clip.updates) {
    if (isNum(u.t_s) && u.t_s > t1 - seconds && u.t_s <= t1) {
      out.push({ t: u.t_s, age: t1 - u.t_s, a: isNum(u.arousal) ? u.arousal : null, v: isNum(u.valence) ? u.valence : null });
    }
  }
  return out;
}
