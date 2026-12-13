// One definition of how each state looks, used by both the state ribbon and its legend chips.
// Every state has a pattern AND a text label, so colour is never the only signal. Colours come
// from the CSS variables in app.css (readPalette); this file holds none of its own.

// covered states by name; any other covered state takes the next fallback mark
const COVERED = {
  calm: { mark: "muted" },         // the muted tone, solid
  stressed: { mark: "dots" },      // ink dots
  angry: { mark: "diagonal" },     // ink diagonals
  distressed: { mark: "signal" },  // the signal colour (vermilion), solid
};
const COVERED_FALLBACK = ["grid", "bars"];
// states with no training data: muted hatching, dashed outline, "no training data"
const UNCOVERED_MARKS = ["hatch-h", "hatch-v", "hatch-x"];

export function readPalette(el) {
  const cs = getComputedStyle(el || document.documentElement);
  const v = (n) => cs.getPropertyValue(n).trim();
  return {
    paper: v("--paper"), paperHi: v("--paper-hi"), grid: v("--grid"), gridMajor: v("--grid-major"),
    ink: v("--ink"), inkSoft: v("--ink-soft"), muted: v("--muted"), mutedWash: v("--muted-wash"),
    signal: v("--signal"), serif: v("--serif"), mono: v("--mono"),
  };
}

// {mark, covered} for `name`, from the received state_names / uncovered_states
export function stateStyle(name, stateNames, uncovered) {
  const unc = Array.isArray(uncovered) ? uncovered : [];
  if (unc.includes(name)) {
    return { mark: UNCOVERED_MARKS[Math.max(0, unc.indexOf(name)) % UNCOVERED_MARKS.length], covered: false };
  }
  if (COVERED[name]) return { mark: COVERED[name].mark, covered: true };
  const others = (stateNames || []).filter((n) => !COVERED[n] && !unc.includes(n));
  return { mark: COVERED_FALLBACK[Math.max(0, others.indexOf(name)) % COVERED_FALLBACK.length], covered: true };
}

// text colour to put on top of a mark (for labels drawn inside a ribbon run)
export function labelInk(mark, pal) {
  return mark === "signal" || mark === "muted" ? pal.paperHi : pal.ink;
}

// marks whose label is written straight on the fill (solid fills with enough contrast)
export function solidMark(mark) {
  return mark === "signal" || mark === "muted";
}

function lines(ctx, x, y, w, h, step, angle, phase) {
  // parallel lines across the rect; angle in {0: horizontal, 90: vertical, 45: diagonal}
  ctx.beginPath();
  if (angle === 0) {
    for (let yy = y + step / 2; yy < y + h; yy += step) { ctx.moveTo(x, yy); ctx.lineTo(x + w, yy); }
  } else if (angle === 90) {
    const start = x + (((phase - x) % step) + step) % step;
    for (let xx = start; xx < x + w; xx += step) { ctx.moveTo(xx, y); ctx.lineTo(xx, y + h); }
  } else {
    const start = x - h + (((phase - x) % step) + step) % step;
    for (let xx = start; xx < x + w; xx += step) { ctx.moveTo(xx, y + h); ctx.lineTo(xx + h, y); }
  }
  ctx.stroke();
}

// Fill the rect with the state's mark. `phase` anchors the pattern to the paper (so it scrolls
// with the roll instead of sliding through it).
export function paintMark(ctx, mark, pal, x, y, w, h, phase = 0) {
  if (w <= 0 || h <= 0) return;
  ctx.save();
  ctx.beginPath();
  ctx.rect(x, y, w, h);
  ctx.clip();
  ctx.fillStyle = pal.paperHi;
  ctx.fillRect(x, y, w, h);
  ctx.lineWidth = 1.5;
  switch (mark) {
    case "muted":
      ctx.fillStyle = pal.muted;
      ctx.fillRect(x, y, w, h);
      break;
    case "signal":
      ctx.fillStyle = pal.signal;
      ctx.fillRect(x, y, w, h);
      break;
    case "dots": {
      ctx.fillStyle = pal.ink;
      const step = 7;
      const start = x + (((phase - x) % step) + step) % step;
      for (let xx = start; xx < x + w; xx += step) {
        for (let yy = y + 3.5; yy < y + h; yy += step) { ctx.fillRect(xx, yy, 2, 2); }
      }
      break;
    }
    case "diagonal":
      ctx.strokeStyle = pal.ink;
      lines(ctx, x, y, w, h, 8, 45, phase);
      break;
    case "grid":
      ctx.strokeStyle = pal.ink;
      lines(ctx, x, y, w, h, 8, 0, phase);
      lines(ctx, x, y, w, h, 8, 90, phase);
      break;
    case "bars":
      ctx.strokeStyle = pal.ink;
      ctx.lineWidth = 3;
      lines(ctx, x, y, w, h, 10, 90, phase);
      break;
    case "hatch-h":
    case "hatch-v":
    case "hatch-x":
      ctx.strokeStyle = pal.muted;
      ctx.lineWidth = 1;
      if (mark !== "hatch-v") lines(ctx, x, y, w, h, 5, 0, phase);
      if (mark !== "hatch-h") lines(ctx, x, y, w, h, 5, 90, phase);
      ctx.setLineDash([4, 3]);
      ctx.lineWidth = 1.5;
      ctx.strokeRect(x + 0.75, y + 0.75, w - 1.5, h - 1.5);
      break;
    default:
      break;
  }
  ctx.restore();
}
