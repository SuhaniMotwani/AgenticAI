// Arousal (vertical: calm to activated) against valence (horizontal: negative to positive), the
// latest received point and a fading 20 s trail. A window with no value is not plotted.

import { isNum } from "./format.js";
import { trail } from "./store.js";

export const TRAIL_S = 20;
const FONT = 16;

export function drawPlane(canvas, clip, pal, dpr) {
  const w = Math.max(1, canvas.clientWidth);
  const h = Math.max(1, canvas.clientHeight);
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);

  const my = FONT + 14;
  const s = Math.max(40, Math.min(w - 8, h - 2 * my));
  const x0 = (w - s) / 2;
  const y0 = (h - s) / 2;
  const X = (v) => x0 + ((v + 1) / 2) * s;
  const Y = (a) => y0 + (1 - (a + 1) / 2) * s;

  ctx.fillStyle = pal.paperHi;
  ctx.fillRect(x0, y0, s, s);
  ctx.lineWidth = 1;
  for (let i = 1; i < 20; i++) {
    const p = x0 + (i * s) / 20;
    const q = y0 + (i * s) / 20;
    ctx.strokeStyle = i % 5 === 0 ? pal.gridMajor : pal.grid;
    ctx.beginPath();
    ctx.moveTo(Math.round(p) + 0.5, y0);
    ctx.lineTo(Math.round(p) + 0.5, y0 + s);
    ctx.moveTo(x0, Math.round(q) + 0.5);
    ctx.lineTo(x0 + s, Math.round(q) + 0.5);
    ctx.stroke();
  }
  ctx.strokeStyle = pal.ink;
  ctx.beginPath();
  ctx.moveTo(X(0), y0);
  ctx.lineTo(X(0), y0 + s);
  ctx.moveTo(x0, Y(0));
  ctx.lineTo(x0 + s, Y(0));
  ctx.stroke();
  ctx.lineWidth = 1.5;
  ctx.strokeRect(x0 + 0.5, y0 + 0.5, s - 1, s - 1);

  // plain-word axis labels
  ctx.font = `${FONT}px ${pal.mono}`;
  ctx.fillStyle = pal.ink;
  ctx.textAlign = "center";
  ctx.textBaseline = "bottom";
  ctx.fillText("activated", X(0), y0 - 6);
  ctx.textBaseline = "top";
  ctx.fillText("calm", X(0), y0 + s + 6);
  ctx.textBaseline = "bottom";
  ctx.textAlign = "left";
  ctx.fillText("negative", x0 + 6, Y(0) - 4);
  ctx.textAlign = "right";
  ctx.fillText("positive", x0 + s - 6, Y(0) - 4);
  ctx.fillStyle = pal.inkSoft;
  ctx.textBaseline = "top";
  ctx.fillText("valence", x0 + s - 6, Y(0) + 4);
  ctx.save();
  ctx.translate(X(0) + 6, y0 + 8);
  ctx.rotate(Math.PI / 2);
  ctx.textAlign = "left";
  ctx.textBaseline = "bottom";
  ctx.fillText("arousal", 0, 0);
  ctx.restore();
  ctx.textAlign = "left";
  ctx.textBaseline = "alphabetic";

  const pts = trail(clip, TRAIL_S);
  // fading trail: older segments lighter; a window with no value breaks the trail
  ctx.strokeStyle = pal.ink;
  ctx.fillStyle = pal.ink;
  ctx.lineWidth = 2;
  for (let i = 0; i < pts.length; i++) {
    const p = pts[i];
    if (!isNum(p.a) || !isNum(p.v)) continue;
    const alpha = Math.max(0.08, 1 - p.age / TRAIL_S);
    ctx.globalAlpha = alpha;
    const q = pts[i - 1];
    if (q && isNum(q.a) && isNum(q.v)) {
      ctx.beginPath();
      ctx.moveTo(X(q.v), Y(q.a));
      ctx.lineTo(X(p.v), Y(p.a));
      ctx.stroke();
    }
    ctx.beginPath();
    ctx.arc(X(p.v), Y(p.a), 3, 0, Math.PI * 2);
    ctx.fill();
  }
  ctx.globalAlpha = 1;

  const last = clip && clip.last;
  if (last && isNum(last.arousal) && isNum(last.valence)) {
    const cx = X(last.valence);
    const cy = Y(last.arousal);
    ctx.fillStyle = pal.paperHi;
    ctx.beginPath();
    ctx.arc(cx, cy, 13, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = pal.ink;
    ctx.beginPath();
    ctx.arc(cx, cy, 9, 0, Math.PI * 2);
    ctx.fill();
  } else {
    // latest window has no value: hollow dashed ring at the last plotted point, and say so
    const prev = [...pts].reverse().find((p) => isNum(p.a) && isNum(p.v));
    if (prev) {
      ctx.strokeStyle = pal.ink;
      ctx.lineWidth = 2;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.arc(X(prev.v), Y(prev.a), 10, 0, Math.PI * 2);
      ctx.stroke();
      ctx.setLineDash([]);
    }
    const msg = last ? "no value in the latest window" : "no point yet";
    ctx.font = `${FONT}px ${pal.mono}`;
    const tw = ctx.measureText(msg).width;
    ctx.fillStyle = pal.paperHi;
    ctx.fillRect(x0 + (s - tw) / 2 - 6, y0 + s - 34, tw + 12, 24);
    ctx.fillStyle = pal.ink;
    ctx.fillText(msg, x0 + (s - tw) / 2, y0 + s - 16);
  }
}
