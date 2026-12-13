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

  // every axis label sits OUTSIDE the square, in a margin of its own (top, bottom, left, right),
  // so no label can cover the point or the trail, and no two labels meet
  const m = FONT + 20;  // label band 16 px clear of the square (the point's ring is 13 px)
  const s = Math.max(40, Math.min(w - 2 * m, h - 2 * m));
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

  // plain-word axis labels, outside the square (top / bottom: arousal; left / right: valence,
  // written along the side). Each is centred on its own side.
  ctx.font = `${FONT}px ${pal.mono}`;
  ctx.fillStyle = pal.ink;
  ctx.textAlign = "center";
  ctx.textBaseline = "bottom";
  ctx.fillText("activated (high arousal)", X(0), y0 - 16);
  ctx.textBaseline = "top";
  ctx.fillText("calm (low arousal)", X(0), y0 + s + 16);
  ctx.save();
  ctx.translate(x0 - 16, Y(0));
  ctx.rotate(-Math.PI / 2);
  ctx.textBaseline = "bottom";
  ctx.fillText("negative valence", 0, 0);
  ctx.restore();
  ctx.save();
  ctx.translate(x0 + s + 16, Y(0));
  ctx.rotate(Math.PI / 2);
  ctx.textAlign = "center";
  ctx.textBaseline = "bottom";
  ctx.fillText("positive valence", 0, 0);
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
    // latest window has no value: hollow dashed ring at the last plotted point (the page says
    // so in words under the plane, never on top of it: format.js planeNote)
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
  }
}
