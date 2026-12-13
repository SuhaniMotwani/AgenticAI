// Header strip: call clock, source stamp, connection state, latency gauge (500 ms budget).

import { clock, fmtMs, isNum, LATENCY_BUDGET_MS, NA, p95, sourceStamp } from "./format.js";

const GAUGE_MAX_MS = 600;
const GAUGE_W = 250;
const GAUGE_H = 30;

function svg(tag, attrs) {
  const a = Object.entries(attrs).map(([k, v]) => `${k}="${v}"`).join(" ");
  return `<${tag} ${a}></${tag}>`;
}

export function renderClock(node, t) {
  node.textContent = clock(t);
}

export function renderStamp(stampNode, subNode, meta, u) {
  const s = sourceStamp(meta, u);
  stampNode.dataset.kind = s.kind;
  stampNode.textContent = s.text;
  stampNode.title = s.text;
  subNode.textContent = s.sub;
  subNode.title = s.sub;
}

// state: "connecting" | "live" | "retrying" | "ended" | "error"
export function renderConn(node, state, text) {
  node.dataset.state = state;
  node.textContent = text;
}

// The gauge is built from constant markup only (no received text), parsed by the HTML parser.
export function buildGauge(root) {
  const x = (ms) => (ms / GAUGE_MAX_MS) * GAUGE_W;
  const parts = [];
  // over-budget zone, hatched (a pattern, not a colour)
  for (let xx = x(LATENCY_BUDGET_MS) + 4; xx < GAUGE_W; xx += 6) {
    parts.push(svg("line", { x1: xx, y1: GAUGE_H, x2: xx + 6, y2: GAUGE_H - 12, class: "g-over" }));
  }
  for (let ms = 0; ms <= GAUGE_MAX_MS; ms += 100) {
    parts.push(svg("line", { x1: x(ms), y1: GAUGE_H, x2: x(ms), y2: GAUGE_H - 6, class: "g-tick" }));
  }
  parts.push(svg("line", { x1: x(LATENCY_BUDGET_MS), y1: 0, x2: x(LATENCY_BUDGET_MS), y2: GAUGE_H, class: "g-budget" }));
  parts.push(svg("rect", { x: 0, y: GAUGE_H - 20, width: 0, height: 8, class: "g-p95" }));
  parts.push(svg("path", { d: "M0 0", class: "g-last" }));
  root.innerHTML = `<svg viewBox="0 0 ${GAUGE_W} ${GAUGE_H}" preserveAspectRatio="none" aria-hidden="true">${parts.join("")}</svg>`;
}

export function renderLatency(gaugeRoot, lastNode, p95Node, lastMs, history, sample) {
  const x = (ms) => (Math.min(ms, GAUGE_MAX_MS) / GAUGE_MAX_MS) * GAUGE_W;
  const q = p95(history);
  const bar = gaugeRoot.querySelector(".g-p95");
  const mark = gaugeRoot.querySelector(".g-last");
  if (bar) bar.setAttribute("width", isNum(q) ? String(x(q)) : "0");
  if (mark) {
    mark.setAttribute("d", isNum(lastMs) ? `M${x(lastMs) - 7} 0 L${x(lastMs) + 7} 0 L${x(lastMs)} 12 Z` : "M0 0");
  }
  lastNode.textContent = isNum(lastMs) ? fmtMs(lastMs) : NA;
  const over = isNum(lastMs) && lastMs > LATENCY_BUDGET_MS ? " OVER BUDGET" : "";
  if (sample && !isNum(lastMs)) p95Node.textContent = "not measured (sample)";
  else p95Node.textContent = `rolling p95 ${isNum(q) ? fmtMs(q) : NA} (n=${history.filter(isNum).length})${over}`;
}
