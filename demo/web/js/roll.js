// The paper roll: the call scrolls right to left past a fixed pen; the voice is drawn as ink.
// Per clip: a borrower lane (voice envelope, voiced shading, arousal / valence / distress
// traces), an agent lane (not analysed), and the state ribbon (top state over time).
// Everything drawn is a received field; a missing value leaves a gap, never a zero.

import { clock, FINAL_PARTIAL_TEXT, fmt, fmtSigned, isFinalPartial, isNum, NA } from "./format.js";
import { labelInk, paintMark, solidMark, stateStyle } from "./patterns.js";

export const VISIBLE_S = 60;
const LEFT = 70;      // left gutter: scale labels
const RIGHT = 168;    // right gutter after the pen: trace end labels
const AXIS_H = 32;    // time axis at the bottom
const AGENT_H = 34;
const RIBBON_H = 36;
const PAD = 12;       // inner padding of the borrower lane (traces never touch its rules)
const FONT = 16;      // px; every canvas text is at least 16 px
const TITLE_H = FONT + 8;  // a lane's title sits in this band ABOVE the lane, never on the ink
const GAP = 6;

function font(pal, size = FONT, weight = "") {
  return `${weight ? weight + " " : ""}${size}px ${pal.mono}`;
}

function textBox(ctx, pal, text, x, y, { ink = pal.ink, bg = pal.paperHi, align = "left", size = FONT } = {}) {
  ctx.font = font(pal, size);
  const w = ctx.measureText(text).width;
  const bx = align === "right" ? x - w - 8 : x;
  ctx.fillStyle = bg;
  ctx.fillRect(bx, y - size + 2, w + 8, size + 6);
  ctx.fillStyle = ink;
  ctx.textAlign = "left";
  ctx.textBaseline = "alphabetic";
  ctx.fillText(text, bx + 4, y + 2);
  return w + 8;
}

// a lane's title, in the band just above the lane (never inside it, so never over the ink)
function laneTitle(ctx, pal, text, x0, laneTop) {
  textBox(ctx, pal, text, x0, laneTop - 6, { ink: pal.ink, bg: pal.paperHi });
}

function sizeCanvas(canvas, dpr) {
  const w = Math.max(1, canvas.clientWidth);
  const h = Math.max(1, canvas.clientHeight);
  const pw = Math.round(w * dpr);
  const ph = Math.round(h * dpr);
  if (canvas.width !== pw || canvas.height !== ph) {
    canvas.width = pw;
    canvas.height = ph;
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w, h };
}

// runs of consecutive window updates that share a key
function runs(entries, keyOf) {
  const out = [];
  for (const e of entries) {
    if (e.spanStart === null) continue;
    const k = keyOf(e.u);
    const last = out[out.length - 1];
    if (last && last.key === k && Math.abs(last.t1 - e.spanStart) < 1e-6) {
      last.t1 = e.u.t_s;
    } else {
      out.push({ key: k, t0: e.spanStart, t1: e.u.t_s, u: e.u });
    }
  }
  return out;
}

function voiceKey(u) {
  if (u.voiced === true) return u.scored ? "voiced" : "unscored";
  if (u.voiced === false) return "silent";
  return "unknown";
}

function drawGrid(ctx, pal, X, x0, x1, top, bottom, now) {
  const tMin = now - VISIBLE_S - 2;
  ctx.lineWidth = 1;
  for (let t = Math.ceil(tMin); t <= now + 1; t += 1) {
    const x = Math.round(X(t)) + 0.5;
    if (x < x0 || x > x1) continue;
    ctx.strokeStyle = t % 5 === 0 ? pal.gridMajor : pal.grid;
    ctx.beginPath();
    ctx.moveTo(x, top);
    ctx.lineTo(x, bottom);
    ctx.stroke();
  }
}

function drawAxis(ctx, pal, X, x0, x1, y, now) {
  ctx.strokeStyle = pal.ink;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(x0, y + 0.5);
  ctx.lineTo(x1, y + 0.5);
  ctx.stroke();
  ctx.font = font(pal);
  ctx.fillStyle = pal.ink;
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  for (let t = Math.ceil(now - VISIBLE_S - 2); t <= now; t += 1) {
    if (t < 0) continue;
    const x = Math.round(X(t)) + 0.5;
    if (x < x0 || x > x1) continue;
    const len = t % 10 === 0 ? 9 : t % 5 === 0 ? 6 : 3;
    ctx.beginPath();
    ctx.moveTo(x, y);
    ctx.lineTo(x, y + len);
    ctx.stroke();
    if (t % 10 === 0 && x > x0 + 24 && x < x1 - 24) ctx.fillText(clock(t), x, y + 11);
  }
  ctx.textAlign = "left";
  ctx.fillStyle = pal.inkSoft;
  ctx.fillText("call time", 6, y + 11);
}

function traceY(v, top, h) {
  return top + PAD + (1 - (v + 1) / 2) * (h - 2 * PAD);   // v in [-1, 1]
}
function probY(p, top, h) {
  return top + PAD + (1 - p) * (h - 2 * PAD);             // p in [0, 1]
}

// one polyline with gaps: a null value (or a missing update) breaks the line
function trace(ctx, entries, X, yOf, valueOf, { marks = false } = {}) {
  let segLen = 0;
  let start = null;
  const singles = [];
  ctx.beginPath();
  for (const { u } of entries) {
    if (u.kind !== "window") continue;
    const v = valueOf(u);
    if (!isNum(v) || !isNum(u.t_s)) {
      if (segLen === 1) singles.push(start);
      segLen = 0;
      continue;
    }
    const x = X(u.t_s);
    const y = yOf(v);
    if (segLen > 0) ctx.lineTo(x, y); else { ctx.moveTo(x, y); start = [x, y]; }
    segLen += 1;
  }
  if (segLen === 1) singles.push(start);
  ctx.stroke();
  // a lone point (gap on both sides) would be invisible as a line: mark it
  ctx.save();
  ctx.setLineDash([]);
  ctx.fillStyle = ctx.strokeStyle;
  for (const [x, y] of singles) { ctx.beginPath(); ctx.arc(x, y, 2, 0, Math.PI * 2); ctx.fill(); }
  if (marks) {
    for (const { u } of entries) {
      const v = valueOf(u);
      if (u.kind === "window" && isNum(v) && isNum(u.t_s)) ctx.fillRect(X(u.t_s) - 2.5, yOf(v) - 2.5, 5, 5);
    }
  }
  ctx.restore();
}

function drawEnvelope(ctx, pal, entries, X, mid, amp, scale) {
  ctx.save();
  ctx.strokeStyle = pal.ink;
  ctx.globalAlpha = 0.42;
  ctx.lineWidth = 1.1;
  ctx.beginPath();
  let sign = 1;
  let started = false;
  for (const { u, spanStart } of entries) {
    const peaks = u.envelope_peaks;
    if (spanStart === null || !Array.isArray(peaks) || peaks.length === 0) { started = false; continue; }
    const wlen = isNum(u.window_end_s) && isNum(u.window_start_s) ? u.window_end_s - u.window_start_s : 0;
    const span = u.t_s - spanStart;
    if (!(span > 0)) continue;
    const k = peaks.length;
    const m = wlen > 0 ? Math.min(k, Math.max(1, Math.round((k * span) / wlen))) : k;
    const part = peaks.slice(k - m);
    for (let j = 0; j < part.length; j++) {
      const p = isNum(part[j]) ? Math.min(1, part[j] / scale) : 0;
      const x = X(spanStart + ((j + 0.5) / part.length) * span);
      const y = mid - sign * p * amp;
      if (started) ctx.lineTo(x, y); else { ctx.moveTo(x, y); started = true; }
      sign = -sign;
    }
  }
  ctx.stroke();
  ctx.restore();
}

function endLabels(ctx, pal, items, x, top, bottom) {
  // items: {y, text, ink}; spread so they never overlap, keep inside the lane
  const gap = FONT + 6;
  const sorted = items.slice().sort((a, b) => a.y - b.y);
  for (let i = 0; i < sorted.length; i++) {
    const minY = i === 0 ? top + FONT : sorted[i - 1].y + gap;
    sorted[i].y = Math.max(sorted[i].y, minY);
  }
  for (let i = sorted.length - 1; i >= 0; i--) {
    const maxY = i === sorted.length - 1 ? bottom - 4 : sorted[i + 1].y - gap;
    sorted[i].y = Math.min(sorted[i].y, maxY);
  }
  for (const it of sorted) textBox(ctx, pal, it.text, x, it.y, { ink: it.ink, bg: pal.paperHi });
}

// The end-of-stream window (received final_partial_window === true): a dashed rule through the
// lane at its time, a small pointer on the lane's top edge, and the label in the title band above
// the lane (never over the ink), right-aligned at the mark, kept clear of the lane title.
// Returns the number of marks drawn.
export function drawFinalPartialMarks(ctx, pal, entries, X, x0, xPen, top, h, titleRight) {
  let n = 0;
  for (const { u } of entries) {
    if (!isFinalPartial(u) || !isNum(u.t_s)) continue;
    const xr = X(u.t_s);
    if (!(xr >= x0 - 0.5 && xr <= xPen + 0.5)) continue;   // the newest update sits exactly on the pen
    const x = Math.min(Math.round(xr) + 0.5, Math.round(xPen) - 0.5);
    ctx.save();
    ctx.strokeStyle = pal.ink;
    ctx.lineWidth = 1.5;
    ctx.setLineDash([4, 3]);
    ctx.beginPath();
    ctx.moveTo(x, top);
    ctx.lineTo(x, top + h);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = pal.ink;
    ctx.beginPath();
    ctx.moveTo(x - 6, top - 1);
    ctx.lineTo(x + 6, top - 1);
    ctx.lineTo(x, top + 8);
    ctx.closePath();
    ctx.fill();
    ctx.font = font(pal);
    const w = ctx.measureText(FINAL_PARTIAL_TEXT).width + 8;
    const right = Math.min(xPen, Math.max(x + 6, titleRight + 12 + w));
    if (right - w >= titleRight + 12 && right - w >= x0) {
      textBox(ctx, pal, FINAL_PARTIAL_TEXT, right, top - 6, { align: "right" });
    }
    ctx.restore();
    n += 1;
  }
  return n;
}

function drawBorrowerLane(ctx, pal, clip, X, x0, xPen, top, h, title) {
  const entries = clip ? clip.updates : [];
  // voiced shading and the marks for silence / no score
  ctx.save();
  ctx.beginPath();
  ctx.rect(x0, top, xPen - x0, h);
  ctx.clip();
  for (const r of runs(entries, voiceKey)) {
    const xa = Math.max(x0, X(r.t0));
    const xb = Math.min(xPen, X(r.t1));
    if (xb <= x0 || xa >= xPen || xb - xa <= 0) continue;
    if (r.key === "voiced" || r.key === "unscored") {
      ctx.fillStyle = pal.mutedWash;
      ctx.fillRect(xa, top, xb - xa, h);
    }
    const label = r.key === "silent" ? "silence" : r.key === "unscored" ? "no score" : r.key === "unknown" ? NA : "";
    if (label) {
      ctx.strokeStyle = pal.ink;
      ctx.setLineDash([3, 3]);
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(xa, top + h - 3);
      ctx.lineTo(xb, top + h - 3);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.font = font(pal);
      if (ctx.measureText(label).width + 6 < xb - xa) {
        ctx.fillStyle = pal.ink;
        ctx.fillText(label, xa + 3, top + h - 10);
      }
    }
  }
  // zero line and scale rules
  ctx.strokeStyle = pal.gridMajor;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(x0, Math.round(traceY(0, top, h)) + 0.5);
  ctx.lineTo(xPen, Math.round(traceY(0, top, h)) + 0.5);
  ctx.stroke();

  const scale = Math.max(clip ? clip.peakMax : 0, 0.05);
  drawEnvelope(ctx, pal, entries, X, traceY(0, top, h), (h - 2 * PAD) * 0.46, scale);

  ctx.lineWidth = 2.5;
  ctx.strokeStyle = pal.ink;
  ctx.setLineDash([]);
  trace(ctx, entries, X, (v) => traceY(v, top, h), (u) => u.arousal);
  ctx.setLineDash([8, 5]);
  trace(ctx, entries, X, (v) => traceY(v, top, h), (u) => u.valence);
  ctx.setLineDash([]);
  ctx.strokeStyle = pal.signal;
  ctx.lineWidth = 3;
  trace(ctx, entries, X, (p) => probY(p, top, h), (u) => u.distress_prob, { marks: true });
  ctx.restore();

  // lane frame
  ctx.strokeStyle = pal.ink;
  ctx.lineWidth = 1;
  ctx.strokeRect(x0 + 0.5, top + 0.5, xPen - x0, h);

  // a plain scale in the left gutter: every trace runs from low (bottom) to high (top);
  // the exact latest values are written after the pen
  ctx.font = font(pal);
  ctx.fillStyle = pal.inkSoft;
  ctx.textAlign = "right";
  ctx.textBaseline = "top";
  ctx.fillText("high", x0 - 8, top + 2);
  ctx.textBaseline = "bottom";
  ctx.fillText("low", x0 - 8, top + h - 2);
  ctx.textAlign = "left";
  ctx.textBaseline = "alphabetic";

  laneTitle(ctx, pal, title, x0, top);
  ctx.font = font(pal);
  drawFinalPartialMarks(ctx, pal, entries, X, x0, xPen, top, h, x0 + ctx.measureText(title).width + 8);

  // trace end labels (latest received values) after the pen
  const u = clip && clip.last;
  if (u && u.kind === "window") {
    const mid = traceY(0, top, h);
    endLabels(ctx, pal, [
      { y: isNum(u.arousal) ? traceY(u.arousal, top, h) : mid, text: `arousal ${fmtSigned(u.arousal)}`, ink: pal.ink },
      { y: isNum(u.valence) ? traceY(u.valence, top, h) : mid, text: `valence ${fmtSigned(u.valence)}`, ink: pal.ink },
      { y: isNum(u.distress_prob) ? probY(u.distress_prob, top, h) : mid, text: `distress ${fmt(u.distress_prob)}`, ink: pal.signal },
    ], xPen + 10, top, top + h);
  }
}

function drawAgentLane(ctx, pal, x0, xPen, top, h, label) {
  const mid = Math.round(top + h / 2) + 0.5;
  ctx.strokeStyle = pal.ink;
  ctx.lineWidth = 2;
  ctx.setLineDash([2, 7]);
  ctx.beginPath();
  ctx.moveTo(x0, mid);
  ctx.lineTo(xPen, mid);
  ctx.stroke();
  ctx.setLineDash([]);
  ctx.lineWidth = 1;
  ctx.strokeRect(x0 + 0.5, top + 0.5, xPen - x0, h);
  laneTitle(ctx, pal, label, x0, top);
  ctx.font = font(pal);
  ctx.fillStyle = pal.inkSoft;
  ctx.textBaseline = "middle";
  ctx.fillText("agent", 6, mid);
  ctx.textBaseline = "alphabetic";
}

function drawRibbon(ctx, pal, clip, X, x0, xPen, top, h) {
  ctx.save();
  ctx.beginPath();
  ctx.rect(x0, top, xPen - x0, h);
  ctx.clip();
  const phase = X(0);
  const entries = clip ? clip.updates.filter((e) => e.u.kind === "window") : [];
  for (const r of runs(entries, (u) => u.top_state ?? null)) {
    const xa = Math.max(x0, X(r.t0));
    const xb = Math.min(xPen, X(r.t1));
    if (xb <= x0 || xa >= xPen) continue;
    if (r.key === null) {
      ctx.strokeStyle = pal.inkSoft;
      ctx.lineWidth = 1;
      ctx.setLineDash([2, 4]);
      ctx.beginPath();
      ctx.moveTo(xa, top + h / 2);
      ctx.lineTo(xb, top + h / 2);
      ctx.stroke();
      ctx.setLineDash([]);
      continue;
    }
    const st = stateStyle(r.key, r.u.state_names, r.u.uncovered_states);
    paintMark(ctx, st.mark, pal, xa, top, xb - xa, h, phase);
    ctx.strokeStyle = pal.ink;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(Math.round(xa) + 0.5, top);
    ctx.lineTo(Math.round(xa) + 0.5, top + h);
    ctx.stroke();
    const label = st.covered ? r.key : `${r.key} (no training data)`;
    ctx.font = font(pal);
    const tw = ctx.measureText(label).width;
    if (tw + 16 < xb - xa) {
      if (solidMark(st.mark)) {
        ctx.fillStyle = labelInk(st.mark, pal);
        ctx.fillText(label, xa + 6, top + h / 2 + 6);
      } else {
        textBox(ctx, pal, label, xa + 4, top + h / 2 + 6);
      }
    }
  }
  ctx.restore();
  ctx.strokeStyle = pal.ink;
  ctx.lineWidth = 1;
  ctx.strokeRect(x0 + 0.5, top + 0.5, xPen - x0, h);
  ctx.font = font(pal);
  ctx.fillStyle = pal.inkSoft;
  ctx.textBaseline = "middle";
  ctx.fillText("state", 6, top + h / 2);
  ctx.textBaseline = "alphabetic";
}

function drawPen(ctx, pal, xPen, top, bottom) {
  const x = Math.round(xPen) + 0.5;
  ctx.strokeStyle = pal.ink;
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.moveTo(x, top);
  ctx.lineTo(x, bottom);
  ctx.stroke();
  ctx.fillStyle = pal.ink;
  ctx.beginPath();
  ctx.moveTo(x - 7, top);
  ctx.lineTo(x + 7, top);
  ctx.lineTo(x, top + 10);
  ctx.closePath();
  ctx.fill();
}

// view: {now (s, eased), pal, dpr, selected (clip id), ids (clip ids in order)}
export function drawRoll(canvas, store, view) {
  const { pal, dpr } = view;
  const { ctx, w, h } = sizeCanvas(canvas, dpr);
  ctx.clearRect(0, 0, w, h);
  const now = isNum(view.now) ? view.now : 0;
  const x0 = LEFT;
  const xPen = w - RIGHT;
  const pxPerS = (xPen - x0) / VISIBLE_S;
  const X = (t) => xPen - (now - t) * pxPerS;
  const plotBottom = h - AXIS_H;
  const ids = view.ids.length ? view.ids : [null];

  drawGrid(ctx, pal, X, x0, xPen, 0, plotBottom, now);
  const pair = ids.length > 1;
  const compact = pair || plotBottom < 300;   // short screens and the two-clip pair
  const agentH = compact ? 26 : AGENT_H;
  const ribbonH = compact ? 30 : RIBBON_H;
  // one clip: [title] borrower lane, [title] agent lane, ribbon. A pair: per clip [title]
  // borrower lane and ribbon, then one [title] agent lane for both (neither agent channel is
  // analysed). Every title has its own band above its lane.
  const agentBlock = TITLE_H + agentH;
  const tracksBottom = pair ? plotBottom - agentBlock - GAP : plotBottom;
  const trackH = tracksBottom / ids.length;
  ids.forEach((id, i) => {
    const clip = id === null ? null : store.clips.get(id);
    const top = i * trackH + TITLE_H;
    const below = GAP + ribbonH + GAP + (pair ? GAP : agentBlock + GAP);
    const laneH = Math.max(40, trackH - TITLE_H - below);
    let title = pair ? `borrower, clip ${id}` : "borrower channel";
    if (clip && clip.sentenceId) title += `, sentence id ${clip.sentenceId}`;
    if (pair && id === view.selected) title += " (shown in the safety strip)";
    drawBorrowerLane(ctx, pal, clip, X, x0, xPen, top, laneH, title);
    let y = top + laneH + GAP;
    if (!pair) {
      drawAgentLane(ctx, pal, x0, xPen, y + TITLE_H, agentH, "agent channel: not analysed (not attempted)");
      y += agentBlock + GAP;
    }
    drawRibbon(ctx, pal, clip, X, x0, xPen, y, ribbonH);
  });
  if (pair) {
    drawAgentLane(ctx, pal, x0, xPen, tracksBottom + GAP + TITLE_H, agentH,
      "agent channel, both clips: not analysed (not attempted)");
  }
  drawPen(ctx, pal, xPen, 0, plotBottom);
  drawAxis(ctx, pal, X, x0, xPen, plotBottom, now);

  if (!store.nUpdates) {
    const msg = "waiting for the first update";
    ctx.font = font(pal, 20);
    const tw = ctx.measureText(msg).width;
    textBox(ctx, pal, msg, (x0 + xPen - tw) / 2, plotBottom / 2, { size: 20 });
  }
}
