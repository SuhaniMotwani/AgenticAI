// D6 panels: locked-action chips, "Try to break the safety rule", "What is stored" and "Evidence".
// The page never decides a state or an action and never fills a number: the chips read the received
// fsm_state and the action sets served by /guidance; the probe shows what POST /probe answered (a fresh
// safety state machine on the server); "What is stored" and "Evidence" show /storage and /evidence as
// served. Action names are never written here: they all come from the server.

import { SAFE_BRANCH_KEY } from "./guidance.js";

export const PENDING = "pending";
export const LOCKED_TEXT = "locked";
export const REFUSED_PREFIX = "REFUSED by the safety layer: ";

// ------------------------------------------------------------------ locked-action chips
// every action of the safety layer's sets: the /guidance keys except the safe-branch line
export function actionNames(g) {
  if (!g || !g.guidance || typeof g.guidance !== "object") return [];
  return Object.keys(g.guidance).filter((k) => k !== SAFE_BRANCH_KEY);
}

// [{name, locked}] for the received state; locked is null while no state has been received
export function lockedChips(u, g) {
  const state = u && typeof u.fsm_state === "string" ? u.fsm_state : null;
  const allowed = state !== null && g && g.allowed && Array.isArray(g.allowed[state]) ? g.allowed[state] : null;
  return actionNames(g).map((name) => ({ name, locked: allowed === null ? null : !allowed.includes(name) }));
}

export function renderLockedChips(node, u, g) {
  if (!node) return [];
  const chips = lockedChips(u, g);
  node.replaceChildren();
  node.hidden = chips.length === 0;
  for (const c of chips) {
    const s = document.createElement("span");
    s.setAttribute("class", "lock-chip");
    s.dataset.locked = c.locked === null ? "unknown" : String(c.locked);
    s.textContent = c.locked ? `${c.name} ${LOCKED_TEXT}` : c.name;
    if (c.locked) s.title = "the received safety state does not allow this action";
    node.append(s);
  }
  return chips;
}

// ------------------------------------------------------------------ what is stored
export function auditLine(a) {
  if (!a) return "audit log: n/a";
  if (a.error) return `audit log: configuration not readable (${a.error})`;
  if (a.enabled === true) return `audit log: on, folder ${a.dir === null || a.dir === undefined ? "n/a" : a.dir} (read from configs/safety.yaml)`;
  if (a.enabled === false) return "audit log: off (read from configs/safety.yaml)";
  return "audit log: n/a";
}

export function renderStored(listNode, auditNode, data) {
  listNode.replaceChildren();
  const items = data && data.stored && Array.isArray(data.stored.items) ? data.stored.items : null;
  if (!items) {
    const li = document.createElement("li");
    li.textContent = data && data.stored_error ? data.stored_error : "demo/what_is_stored.json could not be read";
    listNode.append(li);
  } else {
    for (const it of items) {
      const li = document.createElement("li");
      const what = document.createElement("span");
      what.setAttribute("class", "scope-status");
      what.textContent = String(it.what);
      const text = document.createElement("span");
      text.textContent = String(it.text);
      li.append(what, text);
      listNode.append(li);
    }
  }
  auditNode.textContent = auditLine(data ? data.audit_log : null);
}

// ------------------------------------------------------------------ evidence
const isPending = (v) => v === null || v === undefined || v === PENDING;

export function evidenceText(v) {
  return isPending(v) ? PENDING : String(v);
}

// [{key, label, text, ci, source, table}] from /evidence, exactly as written (no value is made up)
export function evidenceRows(data) {
  if (!data || !data.items || typeof data.items !== "object") return [];
  return Object.entries(data.items).map(([key, it]) => {
    const item = it && typeof it === "object" ? it : {};
    const row = { key, label: typeof item.label === "string" ? item.label : key, text: PENDING, ci: null, table: null,
      source: isPending(item.source_file) ? null : String(item.source_file) };
    if ("rows" in item) {
      if (Array.isArray(item.rows) && item.rows.length) {
        row.table = {
          columns: Array.isArray(item.columns) ? item.columns.map(evidenceText) : [],
          rows: item.rows.map((r) => (Array.isArray(r) ? r.map(evidenceText) : [evidenceText(r)])),
        };
        row.text = "";
      }
    } else {
      row.text = evidenceText(item.value);
      if ("ci_low" in item && !isPending(item.ci_low) && !isPending(item.ci_high)) {
        row.ci = `95% CI ${item.ci_low} to ${item.ci_high}`;
      }
    }
    return row;
  });
}

export function renderEvidence(node, data, failed) {
  node.replaceChildren();
  const rows = evidenceRows(data);
  if (failed || !rows.length) {
    const p = document.createElement("p");
    p.textContent = data && data.error ? data.error : "demo/evidence.json could not be read: everything is pending";
    node.append(p);
    return rows;
  }
  const dl = document.createElement("dl");
  dl.setAttribute("class", "evidence-list");
  for (const r of rows) {
    const dt = document.createElement("dt");
    dt.textContent = r.label;
    const dd = document.createElement("dd");
    dd.dataset.pending = String(r.text === PENDING);
    if (r.table) {
      const t = document.createElement("table");
      t.setAttribute("class", "evidence-table");
      if (r.table.columns.length) {
        const tr = document.createElement("tr");
        for (const c of r.table.columns) {
          const th = document.createElement("th");
          th.textContent = c;
          tr.append(th);
        }
        t.append(tr);
      }
      for (const cells of r.table.rows) {
        const tr = document.createElement("tr");
        for (const c of cells) {
          const td = document.createElement("td");
          td.textContent = c;
          tr.append(td);
        }
        t.append(tr);
      }
      dd.append(t);
    } else {
      dd.append(r.ci ? `${r.text} (${r.ci})` : r.text);
    }
    if (r.source) {
      const s = document.createElement("span");
      s.setAttribute("class", "label");
      s.textContent = ` source: ${r.source}`;
      dd.append(s);
    }
    dl.append(dt, dd);
  }
  node.append(dl);
  if (data.file) {
    const p = document.createElement("p");
    p.setAttribute("class", "label");
    p.textContent = `read from demo/${data.file}`;
    node.append(p);
  }
  return rows;
}

// ------------------------------------------------------------------ D7: the ethics and fairness note (section 6)
// only the /evidence items that /ethics names in fairness_keys, exactly as served; a named item that
// /evidence does not hold shows as pending (no value is made up)
export function fairnessEvidence(note, evidence) {
  const keys = note && Array.isArray(note.fairness_keys) ? note.fairness_keys : [];
  const items = evidence && evidence.items && typeof evidence.items === "object" ? evidence.items : {};
  const picked = {};
  for (const k of keys) picked[k] = k in items ? items[k] : { label: k, value: null, source_file: null };
  return { items: picked, file: evidence && evidence.file ? evidence.file : null };
}

export function renderEthicsNote(listNode, fairNode, note, evidence) {
  listNode.replaceChildren();
  const items = note && Array.isArray(note.items) ? note.items : null;
  if (!items) {
    const li = document.createElement("li");
    li.textContent = note && note.error ? note.error : "demo/ethics_note.json could not be read";
    listNode.append(li);
  } else {
    for (const it of items) {
      const li = document.createElement("li");
      const what = document.createElement("span");
      what.setAttribute("class", "scope-status");
      what.textContent = String(it.what);
      const text = document.createElement("span");
      text.textContent = String(it.text);
      li.append(what, text);
      listNode.append(li);
    }
  }
  const failed = !evidence || evidence.failed === true || !evidence.items;
  return renderEvidence(fairNode, failed ? evidence : fairnessEvidence(note, evidence), failed);
}

// ------------------------------------------------------------------ try to break the safety rule
export function probeToken(doc) {
  const m = doc.querySelector('meta[name="vaani-probe"]');
  return m ? m.getAttribute("content") || "" : "";
}

// POST /probe; resolves {ok, status, data}; rejects only when the server is unreachable
export function probePost(token, body) {
  return fetch("/probe", {
    method: "POST", cache: "no-store", credentials: "same-origin",
    headers: { "X-Vaani-Token": token, "Content-Type": "application/json" },
    body: JSON.stringify(body),
  }).then((r) => r.json().catch(() => ({})).then((data) => ({ ok: r.ok, status: r.status, data })));
}

// the request line, verbatim from the server ("REFUSED by the safety layer: ..." or "allowed: ...")
export function requestText(res) {
  if (!res || !res.request) return "n/a";
  return typeof res.request.text === "string" ? res.request.text : "n/a";
}

export function fuzzText(res) {
  if (!res || !Number.isInteger(res.violations)) return "n/a";
  return `violations found: ${res.violations} (${res.sequences} sequences, ${res.steps} steps, seed ${res.seed}, ${res.elapsed_ms} ms)`;
}

export function traceLines(res) {
  if (!res || !Array.isArray(res.trace)) return [];
  return res.trace.map((t, i) => `${i + 1}. ${t.label}: ${t.previous_state} to ${t.state}, the safety layer recommends ${
    t.action}${t.safe_branch ? " (safe branch)" : ""}`);
}

// wires the probe panel; els: {status, steps, seq, clear, asks, state, allowed, request, trace, fuzz, fuzzOut}
export function setupProbe(els, token, info) {
  const steps = [];
  const labels = {};
  let busy = false;
  if (!info) {
    els.status.textContent = "the probe panel could not be loaded (server unreachable)";
    return;
  }
  for (const s of info.steps || []) labels[s.kind] = s.label;
  if (info.config_error) els.status.textContent = `configs/safety.yaml: ${info.config_error}`;
  const enabled = info.available === true && Boolean(token);
  if (!enabled) {
    els.status.textContent = info.why || "the safety probe is not enabled on this server";
  } else if (!info.config_error) {
    els.status.textContent = "each click replays the steps on a NEW safety state machine; nothing is written";
  }
  const show = (res) => {
    els.state.textContent = res && res.state ? res.state : "n/a";
    els.allowed.textContent = res && Array.isArray(res.allowed) ? res.allowed.join(", ") : "n/a";
    const refused = Boolean(res && res.request && res.request.refused === true);
    els.request.textContent = requestText(res);
    els.request.dataset.refused = String(refused);
    els.trace.replaceChildren();
    for (const line of traceLines(res)) {
      const li = document.createElement("li");
      li.textContent = line;
      els.trace.append(li);
    }
  };
  const send = (request) => {
    if (busy || !enabled) return;
    busy = true;
    probePost(token, { kind: "steps", steps: steps.slice(), request })
      .then((r) => {
        if (r.ok) show(r.data);
        else els.status.textContent = r.data && r.data.error ? r.data.error : `refused (HTTP ${r.status})`;
      })
      .catch(() => { els.status.textContent = "the probe failed (server unreachable)"; })
      .finally(() => { busy = false; });
  };
  const seqText = () => { els.seq.textContent = steps.length ? steps.map((k) => labels[k] || k).join(", ") : "none"; };
  for (const s of info.steps || []) {
    const b = document.createElement("button");
    b.type = "button";
    b.textContent = s.label;
    b.disabled = !enabled;
    b.addEventListener("click", () => { steps.push(s.kind); seqText(); send(null); });
    els.steps.append(b);
  }
  for (const name of info.actions || []) {
    const b = document.createElement("button");
    b.type = "button";
    b.textContent = `ask for ${name}`;
    b.disabled = !enabled;
    b.addEventListener("click", () => send(name));
    els.asks.append(b);
  }
  els.clear.disabled = !enabled;
  els.clear.addEventListener("click", () => { steps.length = 0; seqText(); send(null); });
  els.fuzz.textContent = `Run ${info.fuzz_sequences} random sequences`;
  els.fuzz.disabled = !enabled;
  els.fuzz.addEventListener("click", () => {
    if (busy) return;
    busy = true;
    els.fuzzOut.textContent = "running";
    probePost(token, { kind: "fuzz" })
      .then((r) => { els.fuzzOut.textContent = r.ok ? fuzzText(r.data) : (r.data && r.data.error) || `refused (HTTP ${r.status})`; })
      .catch(() => { els.fuzzOut.textContent = "the fuzz failed (server unreachable)"; })
      .finally(() => { busy = false; });
  });
  seqText();
  if (enabled) send(null);
}
