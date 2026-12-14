// Pure text helpers (no DOM). Every piece of text the page shows about the call is built here
// from received update fields only. A missing value (null / undefined / not finite) is shown as
// "n/a", never as 0. Nothing here decides a safety state or an action.

export const NA = "n/a";
export const SAMPLE_BANNER = "SAMPLE DATA";
export const LATENCY_BUDGET_MS = 500;
export const P95_WINDOW = 60; // rolling p95 over the last 60 measured updates

export function isNum(v) {
  return typeof v === "number" && Number.isFinite(v);
}

// The end-of-stream window (engine flush): fewer than 3 s of real audio, scored padded to 3 s.
// Shown only when the received flag is exactly true (an old recording without it shows nothing).
export const FINAL_PARTIAL_TEXT = "final partial window (padded to 3 s)";
export function isFinalPartial(u) {
  return Boolean(u) && u.final_partial_window === true;
}

// The received reason line (reason_text) exactly as received: the safety layer's text, or in the
// engine's population mode "... (compared with typical speakers)"; n/a when absent.
export function reasonLine(u) {
  return u && typeof u.reason_text === "string" && u.reason_text.length ? u.reason_text : NA;
}

// 0.712 -> "0.71"; null -> "n/a"; 0 -> "0.00" (a real zero stays a zero)
export function fmt(v, digits = 2) {
  return isNum(v) ? v.toFixed(digits) : NA;
}

// signed, with a true minus sign: 0.42 -> "+0.42", -0.31 -> "−0.31", 0 -> "0.00"
export function fmtSigned(v, digits = 2) {
  if (!isNum(v)) return NA;
  const s = Math.abs(v).toFixed(digits);
  if (Number(s) === 0) return s;
  return (v > 0 ? "+" : "−") + s;
}

export function fmtMs(v) {
  return isNum(v) ? `${Math.round(v)} ms` : NA;
}

export function fmtSeconds(v) {
  if (!isNum(v)) return NA;
  return `${Number.isInteger(v) ? v : v.toFixed(1)} s`;
}

// call clock mm:ss from t_s (seconds since the call started)
export function clock(t) {
  if (!isNum(t) || t < 0) return "--:--";
  const s = Math.floor(t);
  return `${String(Math.floor(s / 60)).padStart(2, "0")}:${String(s % 60).padStart(2, "0")}`;
}

// nearest-rank 95th percentile of the finite values; null when there are none
export function p95(values) {
  const v = values.filter(isNum).sort((a, b) => a - b);
  if (v.length === 0) return null;
  return v[Math.min(v.length - 1, Math.ceil(0.95 * v.length) - 1)];
}

// probability of the received top_state, read from the received state_probs
export function topProb(u) {
  if (!u || u.top_state == null || !Array.isArray(u.state_names) || !Array.isArray(u.state_probs)) return null;
  const i = u.state_names.indexOf(u.top_state);
  return i >= 0 && isNum(u.state_probs[i]) ? u.state_probs[i] : null;
}

export function smoothedDistress(u) {
  return u && u.smoothed && isNum(u.smoothed.distress_prob) ? u.smoothed.distress_prob : null;
}

// Direction of the received smoothed distress: the latest value against the latest value at
// least `lookback` seconds older. "rising" / "falling" / "steady", or null when either is missing.
export function distressTrend(series, lookback = 3, eps = 0.03) {
  if (!series.length) return null;
  const last = series[series.length - 1];
  if (!isNum(last.v)) return null;
  for (let i = series.length - 2; i >= 0; i--) {
    const p = series[i];
    if (last.t - p.t >= lookback) {
      if (!isNum(p.v)) return null;
      const d = last.v - p.v;
      return d > eps ? "rising" : d < -eps ? "falling" : "steady";
    }
  }
  return null;
}

function uncoveredNote(u) {
  return Array.isArray(u.uncovered_states) && u.uncovered_states.includes(u.top_state)
    ? ", a state with no training data" : "";
}

// The caption: what the system is saying right now, in words built only from received fields.
export function caption(u, trend) {
  if (!u) return "Waiting for the first update from the source.";
  const parts = [];
  if (u.kind !== "window") {
    parts.push(`Update: ${u.kind ?? NA}.`);
  } else if (u.voiced === false) {
    parts.push("Borrower voice: silent (unvoiced window, no score).");
  } else if (u.top_state == null) {
    parts.push(`Borrower voice: ${NA} (no score${u.failure ? `: ${u.failure}` : ""}).`);
  } else {
    parts.push(`Borrower voice: ${u.top_state} (${fmt(topProb(u))})${uncoveredNote(u)}.`);
  }
  const sm = smoothedDistress(u);
  if (trend && isNum(sm)) {
    parts.push(`Distress risk ${trend} (smoothed ${fmt(sm)}, uncalibrated).`);
  } else {
    parts.push(`Distress risk: ${isNum(sm) ? `${fmt(sm)} smoothed, uncalibrated` : NA}.`);
  }
  parts.push(`Safety state: ${u.fsm_state ?? NA}.`);
  parts.push(`Action: ${u.action ?? NA}.`);
  if (u.distress_alert === true) parts.push("Distress alert raised.");
  return parts.join(" ");
}

// Warm-up / baseline note. warmupS comes from the session (the configured warm-up seconds).
export function warmupText(u, warmupS) {
  if (!u) return "";
  if (u.baseline_warmup_done === false) {
    return isNum(warmupS) ? `learning this caller's normal voice, ${fmtSeconds(warmupS)}`
      : "learning this caller's normal voice";
  }
  if (u.baseline_warmup_done === true) {
    return u.baseline_frozen === true ? "caller baseline learned (frozen)" : "caller baseline learned";
  }
  return `caller baseline warm-up: ${NA} (not reported by this source)`;
}

export function isSample(meta, u) {
  return Boolean((meta && (meta.sample === true || meta.banner === SAMPLE_BANNER)) || (u && u.source !== "engine"));
}

// The header source stamp, one of four:
//   "SAMPLE DATA"                                            anything sample (fixture, or a recorded sample)
//   "REPLAY · recorded engine session · <id>"                a recorded engine session played back
//   "REAL MODEL · audio file, played in real time · <id>"    the real engine running now on an audio file
//   "LIVE ENGINE · <checkpoint_id>"                          only the real engine on the microphone
// <id> is the checkpoint_id. A replay never says LIVE; an audio file never says LIVE.
export function sourceStamp(meta, u) {
  if (!meta && !u) return { kind: "wait", text: "source: waiting", sub: "" };
  const mode = meta ? meta.mode : null;
  // the server could not start its source (run_demo.py --error-page): no source is running at all
  if (mode === "error" && !u) return { kind: "wait", text: "source: not started", sub: "see the message on this page" };
  // browser input is on but nothing was started yet (run_demo.py --browser-input without --audio)
  if (mode === "idle" && !u) return { kind: "wait", text: "source: not started", sub: "use the microphone or play a WAV file" };
  const sub = mode === "fixture" ? "fixture: synthetic scores, real safety code on a sample config"
    : mode === "replay" ? "replay of a recorded session: nothing is computed now"
      : meta && meta.live ? "engine on the microphone" : mode === "engine" ? "engine on an audio file" : "";
  if (isSample(meta, u)) return { kind: "sample", text: SAMPLE_BANNER, sub };
  let ckpt = u && u.checkpoint_id;
  if (!ckpt && meta && Array.isArray(meta.clips) && meta.clips.length) ckpt = meta.clips[0].checkpoint_id;
  if (mode === "engine" && meta.live === true) return { kind: "live", text: `LIVE ENGINE · ${ckpt || NA}`, sub };
  if (mode === "engine") return { kind: "model", text: `REAL MODEL · audio file, played in real time · ${ckpt || NA}`, sub };
  // replay, or a source that did not say what it is: never claim to be live
  return { kind: "replay", text: `REPLAY · recorded engine session · ${ckpt || NA}`, sub: sub || "source mode not reported" };
}

// The distress label everywhere (sticky bar): smoothed, and uncalibrated until a calibration exists.
export const DISTRESS_LABEL = "distress (smoothed, uncalibrated)";

// The sticky status bar: the received safety state and action verbatim, and the received
// smoothed distress (the value sent to the safety layer; uncalibrated). Nothing is derived:
// `signal` is the received distress_alert flag. `raw` (shown on hover) is the received
// unsmoothed distress_prob of the same update.
export function statusParts(u) {
  return {
    state: u && u.fsm_state != null ? String(u.fsm_state) : NA,
    action: u && u.action != null ? String(u.action) : NA,
    distress: fmt(smoothedDistress(u)),
    raw: `raw distress_prob ${fmt(u ? u.distress_prob : null)} (this window, unsmoothed, uncalibrated)`,
    signal: Boolean(u && u.distress_alert === true),
  };
}

// ------------------------------------------------------------------ 4. the machine room
// The engine's diagnostic stages, in pipeline order: the SAME names as
// vaani.streaming.engine.DIAG_STAGES (a test keeps them equal). A stage the update does not
// report is printed "n/a"; a reported stage not in this list is printed too, as received.
export const MACHINE_STAGES = [
  "window_assembly", "vad", "audio_quality", "egemaps", "baselining", "wavlm", "fusion_heads", "model",
  "postprocess", "safety",
];

// one plain-language sentence per stage, for judges who are not ML people
export const STAGE_EXPLAIN = {
  window_assembly: "Takes the latest few seconds of the borrower's audio from the call.",
  vad: "Checks whether the borrower is speaking at all in those seconds.",
  audio_quality: "Checks the sound is usable: not clipped, not cut out, not too quiet.",
  egemaps: "Measures how the voice sounds: pitch, loudness, rhythm and voice quality.",
  baselining: "Compares those measures with this caller's own normal voice, learned early in the call.",
  wavlm: "A pretrained speech model describes the sound of the voice as numbers (it does not read words).",
  fusion_heads: "Combines both descriptions and outputs arousal, valence, state probabilities and distress.",
  model: "The whole model step, timed as one when its two parts are not timed separately.",
  postprocess: "Checks the scores, smooths distress over time and groups the windows into turns.",
  safety: "The safety state machine decides the state and action, writes the audit entry and reason codes.",
};

function fmtStageMs(v) {
  return isNum(v) ? `${v < 10 ? v.toFixed(1) : Math.round(v)} ms` : NA;
}

// [{name, text, reported}] for every stage of MACHINE_STAGES plus any extra received stage
export function stageCells(u) {
  const tm = u && u.stage_timings_ms && typeof u.stage_timings_ms === "object" ? u.stage_timings_ms : null;
  const names = [...MACHINE_STAGES, ...(tm ? Object.keys(tm).filter((k) => !MACHINE_STAGES.includes(k)) : [])];
  return names.map((name) => {
    const v = tm ? tm[name] : null;
    return { name, text: fmtStageMs(v), reported: isNum(v) };
  });
}

// the caller-baseline words, from the received baseline_warmup_done only
export function baselineText(u) {
  if (!u || typeof u.baseline_warmup_done !== "boolean") return `caller baseline ${NA}`;
  return u.baseline_warmup_done ? "caller baseline learned" : "still learning this caller's normal voice";
}

// One log line per update, built ONLY from received fields ("n/a" for anything not reported):
// [12.0s] voiced yes | window 3.0 s | window_assembly 0.4 ms | ... | safety 0.3 ms | caller baseline learned | state <fsm_state> | total 212 ms
export function machineLine(u) {
  if (!u) return NA;
  const t = isNum(u.t_s) ? `${u.t_s.toFixed(1)}s` : NA;
  const voiced = u.voiced === true ? "yes" : u.voiced === false ? "no" : NA;
  const win = isNum(u.window_start_s) && isNum(u.window_end_s)
    ? `${(u.window_end_s - u.window_start_s).toFixed(1)} s` : NA;
  const parts = [`[${t}] voiced ${voiced}`, `window ${win}`];
  if (u.stage_timings_ms == null) parts.push(`stages ${NA} (not reported by this source)`);
  else for (const c of stageCells(u)) parts.push(`${c.name} ${c.text}`);
  parts.push(baselineText(u));
  parts.push(`state ${u.fsm_state != null ? String(u.fsm_state) : NA}`);
  parts.push(`total ${fmtStageMs(u.latency_ms)}`);
  return parts.join(" | ");
}

// The words beside the top-deviation bars. Empty string = there are bars to show.
export function deviationNote(u) {
  if (!u) return "no update yet";
  const devs = u.top_deviations;
  if (Array.isArray(devs) && devs.length) return "";
  if (Array.isArray(devs)) {
    if (u.baseline_warmup_done === false) return "still learning this caller's normal voice";
    if (u.baseline_warmup_done === true) return "no feature stands out";
    return `no feature listed (caller baseline ${NA})`;
  }
  return `${NA}: no deviations reported for this update`;
}

// [{feature, z, text}] of the received top_deviations, in the order received
export function deviationRows(u) {
  const devs = u && Array.isArray(u.top_deviations) ? u.top_deviations : [];
  return devs.filter((d) => d && d.feature != null).map((d) => ({
    feature: String(d.feature), z: isNum(d.z) ? d.z : null, text: isNum(d.z) ? `z ${fmtSigned(d.z)}` : `z ${NA}`,
  }));
}

// ------------------------------------------------------------------ 5. matched-text pair
// Do the two clips share a sentence? Compares the received sentence id CODES only.
export function pairCheck(idA, idB) {
  const has = (v) => typeof v === "string" && v.length > 0;
  if (has(idA) && has(idB)) {
    return idA === idB ? { ok: true, text: `both clips: sentence id ${idA}` }
      : { ok: false, text: "these clips do not share a sentence" };
  }
  return { ok: false, text: `cannot confirm a shared sentence (sentence id ${NA} for at least one clip)` };
}

// ------------------------------------------------------------------ 7. scope (demo/scope.json)
export const SCOPE_STATUSES = ["done", "partial", "not attempted", "not used"];

// Rows exactly as the file says. A status outside SCOPE_STATUSES is shown as invalid, never as
// anything better; a missing name or status is n/a.
export function scopeRows(data) {
  if (!data || !Array.isArray(data.items)) return null;
  return data.items.map((it) => {
    const name = it && typeof it.name === "string" && it.name ? it.name : NA;
    const raw = it ? it.status : null;
    const valid = typeof raw === "string" && SCOPE_STATUSES.includes(raw);
    return {
      name,
      status: valid ? raw : `${NA} (invalid status in scope.json)`,
      done: valid && raw === "done",
      note: it && typeof it.note === "string" ? it.note : "",
    };
  });
}

// ------------------------------------------------------------------ presenter scenes
// the sticky bar's scene label: "scene 2/3 · <title>" ("" when no scene is selected)
export function sceneLabel(scenes, id) {
  if (!Array.isArray(scenes) || id == null) return "";
  const i = scenes.findIndex((s) => s && s.id === id);
  if (i < 0) return `scene ${id} (not in the scene list)`;
  return `scene ${i + 1}/${scenes.length} · ${scenes[i].title}`;
}

// the next / previous scene id (wraps around); null when there is no scene
export function stepScene(scenes, id, dir) {
  if (!Array.isArray(scenes) || !scenes.length) return null;
  const i = scenes.findIndex((s) => s && s.id === id);
  const n = scenes.length;
  const j = i < 0 ? (dir > 0 ? 0 : n - 1) : (i + dir + n) % n;
  return scenes[j].id;
}

// The line under a voice-map plane: why there is no current point (empty when there is one).
export function planeNote(u) {
  if (!u) return "no point yet";
  if (!isNum(u.arousal) || !isNum(u.valence)) return "no value in the latest window";
  return "";
}

export function latencyText(lastMs, sample) {
  if (isNum(lastMs)) return fmtMs(lastMs);
  return sample ? `${NA} (sample: not measured)` : NA;
}
