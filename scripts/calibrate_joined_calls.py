"""Call-level calibration with smoothing on joined calls: VALIDATION speakers only (D4d). Read-only.

Input: the results file of scripts/diagnose_demo_calls.py run with ``--settings population``
(each call's per-update raw distress). Only rows with split "val" and setting "population" are
used; any other row is ignored, so the TEST split cannot reach a number printed here.

Why re-smoothing is exact: with model_input="population" the model's input does not depend on
the call baseline, the FSM state or the smoothing, so each window's raw distress is the same for
every smoothing setting. The EMA (vaani.streaming.aggregation.smooth_step, the engine's own code)
is re-run on the scored windows with each alpha IN MEMORY; no config file is read for alpha or
written. The replay is checked against the stored smoothed values at the alpha the run used.

A call reaches CAUTION-or-above at value C exactly when its max smoothed distress >= C, and latches
at value T exactly when its max smoothed distress >= T (fsm.py: rising needs only smoothed >= the
threshold). "Just above v" below means any value in (v, next higher call max].

Per alpha it prints, per call type (neutral / fear / sad): the distribution of max smoothed
distress; the latch values keeping <= 5% / <= 10% of neutral calls latched and the caution values
keeping <= 10% / <= 20% of neutral calls in CAUTION or above; at each value the share of fear and
sad calls crossing it (speaker-level bootstrap 95% CI), the median time from target-section start
to the first crossing, and the share of fear and sad calls crossing BEFORE the target section
(the crossing window ends at or before the target start: no target audio in it; a false alarm);
the separation P(max of a random fear/sad call > max of a random neutral call) with a bootstrap CI;
and a proposal table. Optional (--boundary): raw distress of windows fully inside one sentence vs
windows spanning a sentence boundary or gap, on neutral calls (rebuilds the calls to find the
boundaries). PROVISIONAL: acted speech, 14 validation speakers, joined calls of about 22 windows.
Nothing is chosen and nothing is written.

    .venv\\Scripts\\python scripts\\calibrate_joined_calls.py outputs\\d4c\\pop.json [--boundary]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from vaani.streaming.aggregation import SmoothingConfig, SmoothingState, smooth_step  # noqa: E402

ALPHAS = (0.3, 0.2, 0.15, 0.1, 0.07)
LATCH_RATES = (0.05, 0.10)
CAUTION_RATES = (0.10, 0.20)
BOOT, SEED = 2000, 1234
PROVISIONAL = "PROVISIONAL: acted speech, 14 validation speakers, joined calls of about 22 windows"


# ============================================================================ smoothing replay
def smoothed_series(timeline: Sequence[Sequence[Any]], alpha: float) -> list[tuple[float, float]]:
    """(t, smoothed) of the scored updates, with the engine's EMA at ``alpha``."""
    cfg = SmoothingConfig(method="ema", ema_alpha=alpha)
    st, out = SmoothingState(), []
    for t, _state, raw, _sm in timeline:
        if raw is None:
            continue
        st, s = smooth_step(st, t, raw, cfg)
        out.append((t, s))
    return out


def check_replay(rows: list[dict[str, Any]], alpha: float) -> int:
    """Number of calls whose replayed smoothing equals the stored values exactly; raises otherwise."""
    for r in rows:
        stored = [(t, sm) for t, _s, raw, sm in r["timeline"] if raw is not None]
        if smoothed_series(r["timeline"], alpha) != stored:
            raise SystemExit(f"replay check failed at alpha {alpha}: re-smoothing does not reproduce the run")
    return len(rows)


# ============================================================================ statistics
def threshold(neutral_max: np.ndarray, rate: float) -> float:
    """v such that any value just above v keeps at most floor(rate * n) neutral calls at/above it."""
    s = np.sort(neutral_max)[::-1]
    k = int(np.floor(rate * s.size + 1e-9))
    return float(s[k]) if k < s.size else -np.inf


def crossing(series: list[tuple[float, float]], v: float) -> float | None:
    return next((t for t, s in series if s > v), None)


def auc(pos: np.ndarray, neg: np.ndarray) -> float:
    if pos.size == 0 or neg.size == 0:
        return float("nan")
    d = pos[:, None] - neg[None, :]
    return float(np.mean((d > 0) + 0.5 * (d == 0)))


def ci(xs: Sequence[float]) -> str:
    a = np.asarray([x for x in xs if np.isfinite(x)])
    return "[-, -]" if a.size == 0 else "[{:.3f}, {:.3f}]".format(*np.percentile(a, [2.5, 97.5]))


def pct(x: float) -> str:
    return f"{100 * x:.0f}%"


class Calls:
    """Per speaker and call type: max smoothed, and the smoothed series, at one alpha."""

    def __init__(self, rows: list[dict[str, Any]], alpha: float) -> None:
        self.speakers = sorted({r["speaker_label"] for r in rows})
        self.rows = rows
        self.series = [smoothed_series(r["timeline"], alpha) for r in rows]
        self.mx = np.array([max(s for _, s in ser) if ser else np.nan for ser in self.series])

    def idx(self, kind: str, speakers: Sequence[str] | None = None) -> list[int]:
        sp = self.speakers if speakers is None else speakers
        return [i for s in sp for i, r in enumerate(self.rows) if r["speaker_label"] == s and r["kind"] == kind]

    def maxes(self, kind: str, speakers: Sequence[str] | None = None) -> np.ndarray:
        return self.mx[self.idx(kind, speakers)]


def report_alpha(c: Calls, alpha: float, boots: list[list[str]]) -> dict[str, Any]:
    print(f"\n=== alpha {alpha} ({PROVISIONAL})")
    for kind in ("neutral", "fear", "sad"):
        m = c.maxes(kind)
        q = np.percentile(m, [0, 25, 50, 75, 90, 100])
        print(f"max smoothed, {kind:7} (n={m.size:2d}): min {q[0]:.3f} p25 {q[1]:.3f} median {q[2]:.3f} "
              f"p75 {q[3]:.3f} p90 {q[4]:.3f} max {q[5]:.3f}")
    neu = c.maxes("neutral")
    prop: dict[str, Any] = {}
    for what, rates in (("latch", LATCH_RATES), ("caution", CAUTION_RATES)):
        for rate in rates:
            v = threshold(neu, rate)
            vb = [threshold(c.maxes("neutral", b), rate) for b in boots]
            parts = []
            for kind in ("fear", "sad"):
                ii = c.idx(kind)
                share = float(np.mean(c.mx[ii] > v))
                sb = [float(np.mean(c.maxes(kind, b) > x)) for b, x in zip(boots, vb)]
                times = [crossing(c.series[i], v) for i in ii]
                rel = [t - c.rows[i]["target_s"] for t, i in zip(times, ii) if t is not None]
                before = sum(t is not None and t <= c.rows[i]["target_s"] for t, i in zip(times, ii))
                med = f"{np.median(rel):+.1f} s" if rel else "-"
                parts.append(f"{kind} {pct(share)} {ci(sb)}, median from target {med}, before target "
                             f"{before}/{len(ii)}")
            nrate = float(np.mean(neu > v))
            print(f"{what:7} <= {pct(rate):>3} neutral: value just above {v:.3f} CI {ci(vb)} (neutral {pct(nrate)}); "
                  + "; ".join(parts))
            prop[f"{what}{pct(rate)}"] = (v, ci(vb))
    for name, kinds in (("fear", ("fear",)), ("sad", ("sad",)), ("fear+sad", ("fear", "sad"))):
        pos = np.concatenate([c.maxes(k) for k in kinds])
        bt = [auc(np.concatenate([c.maxes(k, b) for k in kinds]), c.maxes("neutral", b)) for b in boots]
        print(f"separation P({name} call max > neutral call max) = {auc(pos, neu):.3f} CI {ci(bt)}")
    return prop


# ============================================================================ boundary diagnostic
def boundary(rows: list[dict[str, Any]], seed: int) -> None:
    import make_demo_call as M  # rebuilds the calls only to find the sentence boundaries

    inp = M.read_inputs("val")
    rule = M.window_rule()
    w = rule.window_samples
    inside, span = [], []
    by_spk: dict[str, Any] = {}
    for r in rows:
        if r["kind"] != "neutral":
            continue
        spk = r["speaker"]
        if spk not in by_spk:
            by_spk[spk] = M.build_calls(spk, M.speaker_clips(inp, spk), inp.raw_root, seed, rule, lead_sentences=4)
        b = by_spk[spk]
        order = M.neutral_orders(b, seed)[int(r["call"].removeprefix("neutral")) - 1]
        bounds, pos = [], 0
        for k, s in enumerate(order):
            n = b.neutral_clips[s].size
            bounds.append((pos, pos + n))
            pos += n + (int(M.GAP_S * M.SR) if k < len(order) - 1 else 0)
        if abs(pos / M.SR - r["seconds"]) > 1e-6:
            raise SystemExit("boundary diagnostic: rebuilt call length differs from the run")
        for t, _s, raw, _sm in r["timeline"]:
            end = int(round(t * M.SR))
            if raw is None or end % rule.hop_samples:  # unscored, or the final partial window: skipped
                continue
            start = end - w
            (inside if any(a <= start and end <= z for a, z in bounds) else span).append(raw)
    print(f"\n=== boundary diagnostic, neutral calls, raw distress per window (model_input population; {PROVISIONAL})")
    for name, xs in (("fully inside one sentence", inside), ("spanning a boundary or gap", span)):
        a = np.asarray(xs)
        print(f"{name:28}: n={a.size:4d}" + (f" median {np.median(a):.3f} p90 {np.percentile(a, 90):.3f}"
                                             if a.size else " (no window)"))


DEMO_RULE = ("demo speaker rule (D4e, fixed before building calls): among the VALIDATION speakers, the one "
             "whose median (over its 3 neutral calls) of the call's max smoothed distress, population input, "
             "alpha 0.3, is the median across speakers; with an even number of speakers, the LOWER median "
             "(ordered by value, then by number)")


def demo_speaker(rows: list[dict[str, Any]], alpha: float = 0.3) -> tuple[str, str, list[tuple[float, str]]]:
    """(lower-median label, upper-median label, [(value, label)] sorted) of the rule above."""
    c = Calls(rows, alpha)
    vals = sorted((float(np.median(c.maxes("neutral", [s]))), s) for s in c.speakers)
    n = len(vals)
    return vals[(n - 1) // 2][1], vals[n // 2][1], vals


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", type=Path, help="diagnose_demo_calls.py --settings population output")
    ap.add_argument("--run-alpha", type=float, default=0.3, help="the alpha the run used (replay check)")
    ap.add_argument("--boundary", action="store_true", help="also run the boundary diagnostic")
    ap.add_argument("--demo-speaker", action="store_true", help="only print the demo speaker rule and its choice")
    args = ap.parse_args(argv)
    doc = json.loads(args.results.read_text(encoding="utf-8"))
    rows = [r for r in doc["rows"] if r["split"] == "val" and r["setting"] == "population"]
    if not rows:
        print("no VALIDATION population rows in the file", file=sys.stderr)
        return 2
    print(f"VALIDATION only: {len({r['speaker_label'] for r in rows})} speakers, {len(rows)} calls "
          f"(test rows ignored: {sum(r['split'] != 'val' for r in doc['rows'])}); checkpoint {doc['checkpoint_id']}")
    print(f"replay check at alpha {args.run_alpha}: {check_replay(rows, args.run_alpha)} calls reproduced exactly")
    if args.demo_speaker:
        lo, hi, vals = demo_speaker(rows)
        print(DEMO_RULE)
        print("per speaker (value, number): " + ", ".join(f"{lab} {v:.3f}" for v, lab in vals))
        print(f"chosen: {lo} (lower median); the upper median would be {hi}")
        return 0
    spk = sorted({r["speaker_label"] for r in rows})
    rng = np.random.default_rng(SEED)
    boots = [[spk[i] for i in rng.choice(len(spk), len(spk), replace=True)] for _ in range(BOOT)]
    props = {a: report_alpha(Calls(rows, a), a, boots) for a in ALPHAS}
    print(f"\n=== PROPOSAL TABLE ({PROVISIONAL}). Nothing chosen, nothing written. Values are 'just above'.")
    print("alpha | latch <=5% neutral | latch <=10% neutral | caution <=10% neutral | caution <=20% neutral")
    for a, p in props.items():
        print(f"{a:<5} | " + " | ".join(f"{p[k][0]:.3f} {p[k][1]}" for k in ("latch5%", "latch10%", "caution10%",
                                                                               "caution20%")))
    if args.boundary:
        boundary(rows, doc.get("seed", 1234))
    return 0


if __name__ == "__main__":
    sys.exit(main())
