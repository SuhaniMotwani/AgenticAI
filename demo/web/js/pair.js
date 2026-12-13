// Section 5, the matched-text pair: per clip, the state ribbon over the whole clip (the top
// state of every received window). The arousal-valence trail reuses plane.js and the
// deviation bars reuse panels.js. Only the sentence id CODE is ever shown, never words.

import { clock, isNum, NA } from "./format.js";
import { labelInk, paintMark, solidMark, stateStyle } from "./patterns.js";

const FONT = 16;

export function drawPairRibbon(canvas, clip, pal, dpr) {
  const w = Math.max(1, canvas.clientWidth);
  const h = Math.max(1, canvas.clientHeight);
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  const top = 2;
  const rh = h - FONT - 12;
  const wins = clip ? clip.updates.filter((e) => e.u.kind === "window" && e.spanStart !== null && isNum(e.u.t_s)) : [];
  ctx.font = `${FONT}px ${pal.mono}`;
  ctx.fillStyle = pal.paperHi;
  ctx.fillRect(0, top, w, rh);
  if (!wins.length) {
    ctx.fillStyle = pal.inkSoft;
    ctx.textBaseline = "middle";
    ctx.fillText(clip ? "no window yet" : "no clip", 8, top + rh / 2);
  } else {
    const t0 = wins[0].spanStart;
    const t1 = wins[wins.length - 1].u.t_s;
    const span = Math.max(1, t1 - t0);
    const X = (t) => ((t - t0) / span) * w;
    // one run per stretch of consecutive windows with the same received top state
    let runStart = 0;
    for (let i = 1; i <= wins.length; i++) {
      const prev = wins[i - 1].u.top_state ?? null;
      if (i < wins.length && (wins[i].u.top_state ?? null) === prev) continue;
      const xa = X(wins[runStart].spanStart);
      const xb = X(wins[i - 1].u.t_s);
      runStart = i;
      if (prev === null) {  // no score: a dotted line, no fill
        ctx.strokeStyle = pal.inkSoft;
        ctx.lineWidth = 1;
        ctx.setLineDash([2, 4]);
        ctx.beginPath();
        ctx.moveTo(xa, top + rh / 2);
        ctx.lineTo(xb, top + rh / 2);
        ctx.stroke();
        ctx.setLineDash([]);
      } else {
        const st = stateStyle(prev, wins[i - 1].u.state_names, wins[i - 1].u.uncovered_states);
        paintMark(ctx, st.mark, pal, xa, top, xb - xa, rh, 0);
        const label = st.covered ? prev : `${prev} (no training data)`;
        const tw = ctx.measureText(label).width;
        if (tw + 12 < xb - xa) {
          ctx.textBaseline = "middle";
          if (solidMark(st.mark)) {
            ctx.fillStyle = labelInk(st.mark, pal);
          } else {
            ctx.fillStyle = pal.paperHi;
            ctx.fillRect(xa + 3, top + rh / 2 - FONT / 2 - 3, tw + 8, FONT + 6);
            ctx.fillStyle = pal.ink;
          }
          ctx.fillText(label, xa + 7, top + rh / 2);
        }
        ctx.strokeStyle = pal.ink;
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(Math.round(xa) + 0.5, top);
        ctx.lineTo(Math.round(xa) + 0.5, top + rh);
        ctx.stroke();
      }
    }
    ctx.fillStyle = pal.inkSoft;
    ctx.textBaseline = "alphabetic";
    ctx.textAlign = "left";
    ctx.fillText(clock(t0), 0, h - 4);
    ctx.textAlign = "right";
    ctx.fillText(clock(t1), w, h - 4);
    ctx.textAlign = "left";
  }
  ctx.strokeStyle = pal.ink;
  ctx.lineWidth = 1;
  ctx.strokeRect(0.5, top + 0.5, w - 1, rh);
}

export function sentenceText(clip) {
  return clip && clip.sentenceId ? String(clip.sentenceId) : NA;
}
