// Browser input: the microphone (captured here, 16 kHz mono 16-bit chunks of about 100 ms POSTed
// to the local server) and a WAV file upload, both scored by the real engine on the server.
// Audio is never stored: chunks go from the audio thread straight into a request body. The
// requests carry the per-run token the server put in the page (meta "vaani-live"); it is never
// logged or shown. The pure helpers below (texts, countdown, "not sure", score copies) are tested
// in Node; the capture code needs a browser.

import { CHUNK_SAMPLES, Chunker, OUT_RATE } from "./downsample.js";

export const LISTENING_TEXT = "listening, nothing is stored";
export const FIXED_NOTE = "This model was trained on acted English clips. It may react differently to your voice, "
  + "accent or microphone. This is a demonstration, not a measurement.";
export const NOT_SURE_TEXT = "not sure";
export const ALTERNATIVES = "You can upload a WAV file instead, or play a recorded replay (press N for the scenes).";
export const FAILURES = {
  permission: "Microphone permission was denied.",
  no_mic: "No usable microphone was found (none connected, or another program is using it).",
  unsupported: "This browser cannot capture the microphone here.",
  connection: "The connection to the demo server was lost.",
  limit: "Session limit reached (120 s).",
};
export const MAX_UPLOAD_BYTES = 20 * 1024 * 1024;
export const STEREO_NOTE = "stereo file: scoring the borrower channel";

// the line shown after an upload starts: only for a stereo file (the server reports the channels)
export function uploadNote(channels) {
  return channels === 2 ? STEREO_NOTE : "";
}
// the fixed sentence of "Try it yourself" (a neutral sentence; the system never reads the words)
export const TRY_SENTENCE = "I will check my account and call you back tomorrow.";
export const TRY_TAKES = { calm: "your voice · calm", upset: "your voice · as if upset" };

// the plain message for a failure kind (no stack trace, no path), with the alternatives
export function failureText(kind) {
  const base = FAILURES[kind] || FAILURES.connection;
  return `${base} ${ALTERNATIVES}`;
}

// getUserMedia / audio errors -> a failure kind
export function micFailureKind(err) {
  const name = err && typeof err.name === "string" ? err.name : "";
  if (name === "NotAllowedError" || name === "SecurityError" || name === "PermissionDeniedError") return "permission";
  if (name === "NotFoundError" || name === "DevicesNotFoundError" || name === "OverconstrainedError"
    || name === "NotReadableError" || name === "TrackStartError") return "no_mic";
  return "unsupported";
}

// "speak for at least 3 seconds" until the first update of the session arrives
export function countdownText(elapsedS, windowS, gotUpdate) {
  if (gotUpdate) return "";
  const w = Number.isFinite(windowS) && windowS > 0 ? windowS : 3;
  const left = Math.max(0, Math.ceil(w - (Number.isFinite(elapsedS) ? elapsedS : 0)));
  return left > 0 ? `speak for at least ${w} seconds: ${left} s to go` : "waiting for the first update";
}

// true only when the received confidence is a number below the configured minimum
export function notSure(u, minConfidence) {
  return Boolean(u && typeof u.confidence === "number" && Number.isFinite(u.confidence)
    && typeof minConfidence === "number" && u.confidence < minConfidence);
}

// the fields of an update kept for "Try it yourself": scores and the received state, no audio
// envelope, no audit entries. The clip id becomes the take ("calm" / "upset").
export const SCORE_FIELDS = ["schema", "source", "checkpoint_id", "index", "kind", "t_s", "window_start_s",
  "window_end_s", "voiced", "scored", "state_names", "state_probs", "top_state", "covered_states", "uncovered_states",
  "arousal", "valence", "distress_prob", "confidence", "smoothed", "fsm_state", "safe_branch",
  "baseline_warmup_done", "top_deviations", "final_partial_window"];
export function scoresOnly(u, take) {
  const out = { clip: take, sentence_id: "try-it" };
  for (const k of SCORE_FIELDS) if (k in u) out[k] = u[k];
  return out;
}

// ------------------------------------------------------------------ requests to the local server
export function pageToken(doc) {
  const m = doc.querySelector('meta[name="vaani-live"]');
  return m ? m.getAttribute("content") || "" : "";
}

// POST to /live/<what>; resolves {ok, status, data}; rejects only when the server is unreachable
export function livePost(what, token, body) {
  return fetch(`/live/${what}`, {
    method: "POST", cache: "no-store", credentials: "same-origin",
    headers: { "X-Vaani-Token": token, "Content-Type": "application/octet-stream" },
    body: body === undefined ? new Uint8Array(0) : body,
  }).then((r) => r.json().catch(() => ({})).then((data) => ({ ok: r.ok, status: r.status, data })));
}

// Sends chunks one after another (in order); onFail(kind) once on the first failure.
export function chunkSender(token, onFail) {
  let chain = Promise.resolve();
  let failed = false;
  const fail = (kind) => { if (!failed) { failed = true; onFail(kind); } };
  return {
    send(buf) {
      if (failed) return;
      chain = chain.then(() => (failed ? null : livePost("chunk", token, buf)))
        .then((r) => {
          if (!r || r.ok) return;
          fail(r.data && r.data.code === "limit" ? "limit" : "connection");
        })
        .catch(() => fail("connection"));
    },
    drained() { return chain; },
  };
}

// ------------------------------------------------------------------ microphone capture (browser only)
// opts: {onChunk(ArrayBuffer), onLevel(rms)}. Resolves a handle {stop(), viaWorklet}; rejects with
// an Error whose .kind is a FAILURES key.
export async function openMic(opts) {
  const fail = (kind) => Object.assign(new Error(kind), { kind });
  const md = navigator.mediaDevices;
  const Ctx = window.AudioContext || window.webkitAudioContext;
  if (!md || typeof md.getUserMedia !== "function" || !Ctx) throw fail("unsupported");
  let stream;
  try {
    // raw voice: no echo cancelling, noise suppression or automatic gain (they change the voice)
    stream = await md.getUserMedia({ audio: { channelCount: 1, echoCancellation: false, noiseSuppression: false,
      autoGainControl: false } });
  } catch (err) {
    throw fail(micFailureKind(err));
  }
  const ctx = new Ctx();
  const stopTracks = () => { for (const t of stream.getTracks()) t.stop(); };
  if (!(ctx.sampleRate >= OUT_RATE)) {
    stopTracks();
    ctx.close().catch(() => {});
    throw fail("unsupported");
  }
  const src = ctx.createMediaStreamSource(stream);
  const deliver = (pcm, level) => { opts.onChunk(pcm); opts.onLevel(level); };
  let node = null;
  let viaWorklet = false;
  if (ctx.audioWorklet && typeof AudioWorkletNode === "function") {
    try {
      await ctx.audioWorklet.addModule("js/mic-worklet.js");
      node = new AudioWorkletNode(ctx, "vaani-mic-chunker");
      node.port.onmessage = (e) => deliver(e.data.pcm, e.data.level);
      viaWorklet = true;
    } catch (err) {
      node = null;
    }
  }
  if (!node) {  // fallback: ScriptProcessorNode on the main thread, the same downsampling code
    if (typeof ctx.createScriptProcessor !== "function") {
      stopTracks();
      ctx.close().catch(() => {});
      throw fail("unsupported");
    }
    const chunker = new Chunker(ctx.sampleRate, (pcm, level) => deliver(pcm.buffer, level), CHUNK_SAMPLES);
    node = ctx.createScriptProcessor(4096, 1, 1);
    node.onaudioprocess = (e) => chunker.push(e.inputBuffer.getChannelData(0));
  }
  // the node must be pulled by the graph: through a muted gain (nothing is played back)
  const mute = ctx.createGain();
  mute.gain.value = 0;
  src.connect(node);
  node.connect(mute);
  mute.connect(ctx.destination);
  if (ctx.state === "suspended") await ctx.resume().catch(() => {});
  return {
    viaWorklet,
    stop() {
      if (viaWorklet) node.port.postMessage("stop");
      try { src.disconnect(); node.disconnect(); mute.disconnect(); } catch (err) { /* already gone */ }
      stopTracks();
      ctx.close().catch(() => {});
    },
  };
}
