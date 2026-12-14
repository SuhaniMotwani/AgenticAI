// DOM panels: safety ratchet, action docket, audit tail, ribbon legend. They DISPLAY the
// received fsm_state / action / reason codes / audit entries as they arrived; nothing here
// computes a state or an action. textContent only (never innerHTML with received text).

import { deviationNote, deviationRows, FINAL_PARTIAL_TEXT, fmt, isNum, NA, reasonLine, scopeRows } from "./format.js";
import { paintMark, stateStyle } from "./patterns.js";

// the four stations, lowest to highest (display order only)
export const STATIONS = ["NORMAL", "CAUTION", "DISTRESS_LATCH", "HANDOFF"];
// stations drawn in the signal colour, and those that show the closed latch
const SIGNAL_STATIONS = new Set(["DISTRESS_LATCH", "HANDOFF"]);

function el(tag, text, attrs) {
  const e = document.createElement(tag);
  if (text != null) e.textContent = text;
  for (const [k, v] of Object.entries(attrs || {})) e.setAttribute(k, v);
  return e;
}

function yesNo(v) {
  return v === true ? "yes" : v === false ? "no" : NA;
}

export function renderRatchet(root, note, u) {
  const state = u ? u.fsm_state : null;
  for (const li of root.querySelectorAll(".station")) {
    const name = li.dataset.station;
    li.dataset.current = String(name === state);
    li.dataset.signal = String(SIGNAL_STATIONS.has(name));
  }
  const latched = SIGNAL_STATIONS.has(state);
  root.dataset.latched = String(latched);
  note.dataset.latched = String(latched);
  if (!u) note.textContent = "safety state: n/a (no update yet)";
  else if (latched) note.textContent = "latch closed. one-way: cannot step back down";
  else if (state == null) note.textContent = `safety state: ${NA}`;
  else if (!STATIONS.includes(state)) note.textContent = `received state ${state} is not one of the four stations`;
  else note.textContent = "latch open";
}

export function renderDocket(root, u) {
  const q = (id) => root.querySelector(id);
  const signal = Boolean(u && (u.distress_alert === true || SIGNAL_STATIONS.has(u.fsm_state)));
  root.dataset.signal = String(signal);
  q("#d-action").textContent = u && u.action != null ? u.action : NA;
  q("#d-state").textContent = u
    ? `${u.fsm_state ?? NA}${u.fsm_previous_state != null && u.fsm_previous_state !== u.fsm_state ? ` (from ${u.fsm_previous_state})` : ""}`
    : NA;
  q("#d-alert").textContent = u ? yesNo(u.distress_alert) : NA;
  q("#d-conf").textContent = u ? fmt(u.confidence) : NA;
  let safe = u ? yesNo(u.safe_branch) : NA;
  if (u && Array.isArray(u.safe_branch_reasons) && u.safe_branch_reasons.length) {
    safe += `: ${u.safe_branch_reasons.join(", ")}`;
  }
  q("#d-safe").textContent = safe;
  const ul = q("#d-reasons");
  ul.replaceChildren();
  const codes = u && Array.isArray(u.fsm_reason_codes) ? u.fsm_reason_codes : null;
  if (!codes) ul.append(el("li", NA));
  else if (codes.length === 0) ul.append(el("li", "none received"));
  else for (const c of codes) ul.append(el("li", String(c), { class: "verbatim" }));
  const line = q("#d-reason-text");
  if (line) line.textContent = u ? reasonLine(u) : NA;  // the received reason_text, verbatim
}

// The safety strip's action and reason codes (section 1): the same received fields as the
// action card, shown large. Display only: action and reason codes exactly as received.
export function renderStripAction(root, actionNode, reasonsNode, u) {
  const signal = Boolean(u && (u.distress_alert === true || SIGNAL_STATIONS.has(u.fsm_state)));
  root.dataset.signal = String(signal);
  actionNode.textContent = u && u.action != null ? u.action : NA;
  reasonsNode.replaceChildren();
  const codes = u && Array.isArray(u.fsm_reason_codes) ? u.fsm_reason_codes : null;
  if (!codes) reasonsNode.append(el("li", NA));
  else if (codes.length === 0) reasonsNode.append(el("li", "none received"));
  else for (const c of codes) reasonsNode.append(el("li", String(c), { class: "verbatim" }));
}

// Section 6: the live line beside the ethics text: the received fsm_state and reason codes
// exactly as received (display only, the same expressions as the strip and the docket).
export function renderEthicsLive(stateNode, reasonsNode, u) {
  stateNode.textContent = u && u.fsm_state != null ? String(u.fsm_state) : NA;
  stateNode.dataset.signal = String(Boolean(u && (u.distress_alert === true || SIGNAL_STATIONS.has(u.fsm_state))));
  reasonsNode.replaceChildren();
  const codes = u && Array.isArray(u.fsm_reason_codes) ? u.fsm_reason_codes : null;
  if (!codes) reasonsNode.append(el("li", NA));
  else if (codes.length === 0) reasonsNode.append(el("li", "none received"));
  else for (const c of codes) reasonsNode.append(el("li", String(c), { class: "verbatim" }));
}

// |z| at which a deviation bar fills its half of the track (the printed z is always the real value)
export const DEV_SCALE = 3;

// Top deviations as horizontal bars: feature name, a bar left (negative) or right (positive)
// of the centre line, and the signed z, all from the received top_deviations.
export function renderDeviations(listNode, noteNode, u) {
  const rows = deviationRows(u);
  noteNode.textContent = deviationNote(u);
  const key = JSON.stringify(rows);
  if (listNode.dataset.key === key) return;
  listNode.dataset.key = key;
  listNode.replaceChildren();
  for (const r of rows) {
    const track = el("span", null, { class: "dev-track", "aria-hidden": "true" });
    if (r.z !== null) {
      const bar = el("span", null, { class: "dev-bar", "data-sign": r.z < 0 ? "neg" : "pos" });
      bar.style.setProperty("--w", String(Math.min(1, Math.abs(r.z) / DEV_SCALE)));
      track.append(bar);
    }
    const li = el("li");
    li.append(el("span", r.feature, { class: "dev-name" }), track, el("span", r.text, { class: "dev-z" }));
    listNode.append(li);
  }
}

// Section 7: demo/scope.json exactly as written (name, status, note). The status shown is the
// file's own word; an unknown status is shown as invalid, never as anything better.
export function renderScope(ul, data, failed) {
  const key = JSON.stringify([data ?? null, Boolean(failed)]);
  if (ul.dataset.key === key) return;
  ul.dataset.key = key;
  ul.replaceChildren();
  const rows = scopeRows(data);
  if (failed) { ul.append(el("li", `${NA} (demo/scope.json could not be read)`)); return; }
  if (!rows) { ul.append(el("li", data === undefined ? "reading demo/scope.json" : `${NA} (no demo/scope.json)`)); return; }
  for (const r of rows) {
    const li = el("li", null, { "data-done": String(r.done) });
    li.append(el("span", r.status, { class: "scope-status" }), el("span", r.name, { class: "scope-name" }));
    if (r.note) li.append(el("span", r.note, { class: "scope-item-note" }));
    ul.append(li);
  }
}

// The source's limits (from /status), as received text.
export function renderLimits(ul, meta) {
  const key = JSON.stringify(meta ? meta.limits ?? null : "wait");
  if (ul.dataset.key === key) return;
  ul.dataset.key = key;
  ul.replaceChildren();
  if (!meta) ul.append(el("li", "waiting for the source"));
  else if (!Array.isArray(meta.limits) || !meta.limits.length) ul.append(el("li", `${NA} (not reported by this source)`));
  else for (const t of meta.limits) ul.append(el("li", String(t)));
}

// newest entry first, so a short screen clips the oldest rows, never the newest.
// isFinal(entry): the entry arrived with the final partial window (marked in its reasons cell).
// reasonTextOf(entry): the received reason_text of the update that carried the entry (or null),
// shown verbatim under the entry's own reason codes.
export function renderAudit(tbody, entries, isFinal = () => false, reasonTextOf = () => null) {
  tbody.replaceChildren();
  entries = entries.slice().reverse();
  if (!entries.length) {
    const tr = el("tr", null, { class: "empty" });
    tr.append(el("td", "no audit entries yet", { colspan: "6" }));
    tbody.append(tr);
    return;
  }
  for (const e of entries) {
    const tr = el("tr", null, { "data-signal": String(SIGNAL_STATIONS.has(e.state)) });
    const st = e.previous_state != null && e.previous_state !== e.state ? `${e.previous_state} → ${e.state}` : `${e.state ?? NA}`;
    const reasons = Array.isArray(e.reason_codes) && e.reason_codes.length
      ? e.reason_codes.map((r) => (typeof r === "string" ? r : r && r.text != null ? r.text : JSON.stringify(r))).join("; ")
      : "none";
    const rt = reasonTextOf(e);
    const reasonCell = el("td", reasons, { class: "reasons", title: typeof rt === "string" ? `${reasons} | ${rt}` : reasons });
    if (typeof rt === "string" && rt.length) {
      tr.dataset.reasonText = "true";
      reasonCell.append(el("span", rt, { class: "rtext" }));
    }
    if (isFinal(e)) {
      tr.dataset.finalPartial = "true";
      reasonCell.append(el("span", FINAL_PARTIAL_TEXT, { class: "fpw" }));
    }
    tr.append(
      el("td", e.seq != null ? String(e.seq) : NA),
      el("td", isNum(e.t_s) ? e.t_s.toFixed(1) : NA),
      el("td", st, { class: "state" }),
      el("td", e.action ?? NA),
      el("td", fmt(e.confidence)),
      reasonCell,
    );
    tbody.append(tr);
  }
}

const CHIP_W = 34;
const CHIP_H = 18;

function chipCanvas(dpr) {
  const c = el("canvas", null, { "aria-hidden": "true" });
  c.width = CHIP_W * dpr;
  c.height = CHIP_H * dpr;
  const ctx = c.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { c, ctx };
}

// legend: one chip per received state name, drawn with the same marks as the ribbon; the
// uncovered states are grouped and marked "no training data"
export function renderLegend(root, u, pal, dpr) {
  const names = u && Array.isArray(u.state_names) ? u.state_names : [];
  const key = JSON.stringify([names, u ? u.uncovered_states : null]);
  if (root.dataset.key === key) return;
  root.dataset.key = key;
  root.replaceChildren(el("span", names.length ? "state ribbon:" : "state ribbon: waiting for the state list", { class: "title" }));
  if (!names.length) return;
  const group = el("span", null, { class: "nodata" });
  group.append(el("span", "no training data:", { class: "tag" }));
  for (const name of names) {
    const st = stateStyle(name, names, u.uncovered_states);
    const chip = el("span", null, { class: "chip", "data-covered": String(st.covered) });
    const { c, ctx } = chipCanvas(dpr);
    paintMark(ctx, st.mark, pal, 0, 0, CHIP_W, CHIP_H, 0);
    if (st.covered) {
      ctx.strokeStyle = pal.ink;
      ctx.lineWidth = 1;
      ctx.strokeRect(0.5, 0.5, CHIP_W - 1, CHIP_H - 1);
    }
    chip.append(c, el("span", name));
    (st.covered ? root : group).append(chip);
  }
  const none = el("span", null, { class: "chip" });
  const { c, ctx } = chipCanvas(dpr);
  ctx.strokeStyle = pal.inkSoft;
  ctx.setLineDash([2, 4]);
  ctx.beginPath();
  ctx.moveTo(0, CHIP_H / 2);
  ctx.lineTo(CHIP_W, CHIP_H / 2);
  ctx.stroke();
  none.append(c, el("span", "no score"));
  root.append(none);
  if (group.childElementCount > 1) root.append(group);
}

export function renderClipSwitch(root, ids, selected, onPick) {
  const key = JSON.stringify([ids, selected]);
  if (root.dataset.key === key) return;
  root.dataset.key = key;
  root.replaceChildren();
  if (ids.length < 2) return;
  for (const id of ids) {
    const b = el("button", `clip ${id}`, { type: "button", "aria-pressed": String(id === selected) });
    b.addEventListener("click", () => onPick(id));
    root.append(b);
  }
}
