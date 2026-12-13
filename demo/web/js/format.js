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
    parts.push(`Distress risk ${trend} (smoothed ${fmt(sm)}).`);
  } else {
    parts.push(`Distress risk: ${isNum(sm) ? `${fmt(sm)} smoothed` : NA}.`);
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

// The header source stamp: "SAMPLE DATA" for anything sample, else "LIVE ENGINE · <checkpoint_id>".
export function sourceStamp(meta, u) {
  if (!meta && !u) return { kind: "wait", text: "source: waiting", sub: "" };
  const mode = meta ? meta.mode : null;
  const sub = mode === "fixture" ? "fixture: synthetic scores, real safety code on a sample config"
    : mode === "replay" ? "replay of a recorded session"
      : meta && meta.live ? "engine on the microphone" : mode === "engine" ? "engine on an audio file" : "";
  if (isSample(meta, u)) return { kind: "sample", text: SAMPLE_BANNER, sub };
  let ckpt = u && u.checkpoint_id;
  if (!ckpt && meta && Array.isArray(meta.clips) && meta.clips.length) ckpt = meta.clips[0].checkpoint_id;
  return { kind: "live", text: `LIVE ENGINE · ${ckpt || NA}`, sub };
}

// The sticky status bar: the received safety state and action verbatim, and the received
// smoothed distress (the value sent to the safety layer; uncalibrated). Nothing is derived:
// `signal` is the received distress_alert flag.
export function statusParts(u) {
  return {
    state: u && u.fsm_state != null ? String(u.fsm_state) : NA,
    action: u && u.action != null ? String(u.action) : NA,
    distress: fmt(smoothedDistress(u)),
    signal: Boolean(u && u.distress_alert === true),
  };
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
