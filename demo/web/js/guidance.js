// Agent guidance (for the agent only, never shown or sent to the borrower): the line of
// demo/agent_guidance.json for the RECEIVED action, as served by /guidance together with the
// safety layer's own action set per state. The page never chooses an action. It shows a line only
// when the received action is a string that the received state's action set allows; otherwise
// nothing at all (an action that was not computed has no line). When the received safe_branch flag
// is true, the SAFE_BRANCH line follows the action's line.

export const GUIDANCE_LABEL = "for the agent only";
export const SAFE_BRANCH_KEY = "SAFE_BRANCH";

// g: {guidance: {name: line}, allowed: {state: [action names]}} from /guidance, or null
export function guidanceLines(u, g) {
  if (!u || !g || !g.guidance || !g.allowed) return [];
  const act = typeof u.action === "string" ? u.action : null;
  const allowed = typeof u.fsm_state === "string" && Array.isArray(g.allowed[u.fsm_state])
    ? g.allowed[u.fsm_state] : [];
  if (act === null || act === SAFE_BRANCH_KEY || !allowed.includes(act)) return [];
  const line = g.guidance[act];
  if (typeof line !== "string" || !line) return [];
  const out = [{ key: act, text: line }];
  const safe = g.guidance[SAFE_BRANCH_KEY];
  if (u.safe_branch === true && typeof safe === "string" && safe) out.push({ key: SAFE_BRANCH_KEY, text: safe });
  return out;
}

// node: the guidance box in the action panel (label + one paragraph per line); hidden when empty
export function renderGuidance(node, u, g) {
  const lines = guidanceLines(u, g);
  node.replaceChildren();
  node.hidden = lines.length === 0;
  if (!lines.length) return lines;
  const label = document.createElement("span");
  label.setAttribute("class", "label");
  label.textContent = GUIDANCE_LABEL;
  node.append(label);
  for (const l of lines) {
    const p = document.createElement("p");
    p.setAttribute("class", "guidance-line");
    p.dataset.key = l.key;
    p.textContent = l.text;
    node.append(p);
  }
  return lines;
}
