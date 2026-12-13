// Section 4, the machine room: the latest update's stages, a monospace log (one line per
// update, newest at the bottom), a time-per-update chart and the raw JSON of a hovered line or
// chart column. Every number shown is a received field; anything not reported is "n/a".
// textContent only (never innerHTML).

import { fmtMs, isNum, LATENCY_BUDGET_MS, machineLine, NA, STAGE_EXPLAIN, stageCells } from "./format.js";

export const LOG_LINES = 40;     // log lines kept on screen (the newest updates)
export const CHART_UPDATES = 60; // columns in the time-per-update chart
const FONT = 16;

function el(tag, text, attrs) {
  const e = document.createElement(tag);
  if (text != null) e.textContent = text;
  for (const [k, v] of Object.entries(attrs || {})) e.setAttribute(k, v);
  return e;
}

// The latest update's stages: name, time (or n/a) and, with `explain`, one plain sentence.
export function renderStages(root, u, explain) {
  const cells = stageCells(u);
  const key = JSON.stringify([cells, explain, u ? u.stage_timings_ms == null : null]);
  if (root.dataset.key === key) return;
  root.dataset.key = key;
  root.replaceChildren();
  for (const c of cells) {
    const li = el("li", null, { "data-reported": String(c.reported) });
    li.append(el("span", c.name, { class: "stage-name" }), el("span", c.text, { class: "stage-ms" }));
    if (explain) li.append(el("span", STAGE_EXPLAIN[c.name] || "a stage reported by the source (no description)", { class: "stage-explain" }));
    root.append(li);
  }
}

// The log: one line per received update of the clip (the last LOG_LINES), newest at the bottom.
// Returns the updates behind the lines, so a hovered line can show its raw JSON.
export function renderLog(ol, clip) {
  const entries = clip ? clip.updates.slice(-LOG_LINES) : [];
  const last = entries.length ? entries[entries.length - 1].u : null;
  const key = `${clip ? clip.id : ""}|${clip ? clip.updates.length : 0}|${last ? last.index : ""}|${last ? last.t_s : ""}`;
  if (ol.dataset.key !== key) {
    ol.dataset.key = key;
    ol.replaceChildren();
    if (!entries.length) ol.append(el("li", "no update yet"));
    entries.forEach(({ u }, i) => ol.append(el("li", machineLine(u), { "data-k": String(i), tabindex: "0" })));
    ol.scrollTop = ol.scrollHeight;  // the log box only; the page does not move
  }
  return entries.map((e) => e.u);
}

export function rawJson(u) {
  return u ? JSON.stringify(u, null, 1) : "hover a log line or a chart column to see that update's raw JSON";
}

// Time per update: one column per received update (latency_ms, the engine's own total), the
// 500 ms budget as a rule, and a dashed "n/a" tick where the update reported no time.
// Returns {x0, colW, updates} so the page can map the pointer to an update.
export function drawTiming(canvas, clip, pal, dpr, hoverIdx) {
  const w = Math.max(1, canvas.clientWidth);
  const h = Math.max(1, canvas.clientHeight);
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  const updates = clip ? clip.updates.slice(-CHART_UPDATES).map((e) => e.u) : [];
  const x0 = 70;
  const x1 = w - 12;
  const top = FONT + 10;
  const bottom = h - FONT - 12;
  const colW = (x1 - x0) / CHART_UPDATES;
  const vals = updates.map((u) => (isNum(u.latency_ms) ? u.latency_ms : null));
  const maxV = Math.max(LATENCY_BUDGET_MS * 1.2, ...vals.filter(isNum));
  const Y = (v) => bottom - (Math.min(v, maxV) / maxV) * (bottom - top);

  ctx.fillStyle = pal.paperHi;
  ctx.fillRect(x0, top, x1 - x0, bottom - top);
  ctx.strokeStyle = pal.ink;
  ctx.lineWidth = 1;
  ctx.strokeRect(x0 + 0.5, top + 0.5, x1 - x0 - 1, bottom - top);
  ctx.font = `${FONT}px ${pal.mono}`;
  ctx.textBaseline = "middle";
  ctx.textAlign = "right";
  ctx.fillStyle = pal.inkSoft;
  ctx.fillText("0 ms", x0 - 6, bottom);
  // the budget rule
  const yb = Math.round(Y(LATENCY_BUDGET_MS)) + 0.5;
  ctx.strokeStyle = pal.ink;
  ctx.lineWidth = 2;
  ctx.setLineDash([6, 4]);
  ctx.beginPath();
  ctx.moveTo(x0, yb);
  ctx.lineTo(x1, yb);
  ctx.stroke();
  ctx.setLineDash([]);
  ctx.fillStyle = pal.ink;
  ctx.fillText(fmtMs(LATENCY_BUDGET_MS), x0 - 6, yb);

  updates.forEach((u, i) => {
    const xa = x0 + i * colW + 1;
    const cw = Math.max(1, colW - 2);
    const v = vals[i];
    if (i === hoverIdx) {
      ctx.fillStyle = pal.mutedWash;
      ctx.fillRect(xa - 1, top + 1, colW, bottom - top - 1);
    }
    if (isNum(v)) {
      ctx.fillStyle = v > LATENCY_BUDGET_MS ? pal.signal : pal.muted;
      ctx.fillRect(xa, Y(v), cw, bottom - Y(v));
    } else {
      ctx.strokeStyle = pal.inkSoft;
      ctx.lineWidth = 1.5;
      ctx.setLineDash([2, 2]);
      ctx.beginPath();
      ctx.moveTo(xa, bottom - 4);
      ctx.lineTo(xa + cw, bottom - 4);
      ctx.stroke();
      ctx.setLineDash([]);
    }
  });
  ctx.textAlign = "left";
  ctx.textBaseline = "alphabetic";
  ctx.fillStyle = pal.inkSoft;
  const shown = updates.length ? `${updates.length} latest updates` : "no update yet";
  ctx.fillText(`${shown}, oldest on the left`, x0, h - 6);
  if (updates.length && !vals.some(isNum)) {
    ctx.fillStyle = pal.ink;
    ctx.fillText(`time per update: ${NA} (not reported by this source)`, x0 + 8, top + FONT + 4);
  }
  return { x0, colW, updates };
}

// pointer x (CSS px inside the canvas) -> index of the column under it, or -1
export function columnAt(geom, x) {
  if (!geom || !geom.updates.length) return -1;
  const i = Math.floor((x - geom.x0) / geom.colW);
  return i >= 0 && i < geom.updates.length ? i : -1;
}
