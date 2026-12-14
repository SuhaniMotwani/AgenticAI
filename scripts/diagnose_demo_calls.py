"""OFFLINE diagnostic (D4b, D4c): joined calls under the caller baseline vs TRAIN population statistics.

Run mode: for EVERY CREMA-D speaker of the chosen splits (default validation and test) it builds,
with scripts/make_demo_call.py (seeded per speaker, so the calls equal the demo builder's):
    3 neutral calls: the speaker's 8 neutral sentences (4 lead-in + the 4 target sentences, NEU)
                     in 3 different orders (the first is call A's order);
    1 fear call, 1 sad call: 4 neutral lead-in sentences, then the same 4 target sentences (as D4).
and runs the REAL engine on each, faster than real time (analysis only; never for the demo),
under each --settings value: "call_baseline" (the engine default) and/or "population" (the model
input held on TRAIN population statistics; streaming/engine.py ``model_input``). Nothing is tuned;
configs are read only; no threshold is written anywhere. Results go to a local JSON file (default
under outputs/, git-ignored): speaker ids appear only there, never on screen.

Analysis mode (--from-json A.json [B.json ...]): prints, per setting and split (VALIDATION first,
TEST second and marked "evaluation only"), the counts, latch times and per-speaker max smoothed
distress, then call-level operating points from VALIDATION speakers under "population" only:
the latch value that keeps neutral calls latched at or below 5% / 10%, and the share of fear and
sad calls latched at it, with speaker-level bootstrap 95% CIs. A call latches at value T exactly
when its max smoothed distress >= T (the FSM latches on smoothed >= distress_latch, and smoothing
does not depend on thresholds). Screen output only: a proposal for a human, never applied.

    .venv\\Scripts\\python scripts\\diagnose_demo_calls.py --settings population --out outputs\\d4c\\pop.json
    .venv\\Scripts\\python scripts\\diagnose_demo_calls.py --from-json outputs\\d4c\\pop.json outputs\\d4c\\call.json
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import soundfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import make_demo_call as M  # noqa: E402
from vaani.demo import adapter as A  # noqa: E402

CAUTION_UP = ("CAUTION", "DISTRESS_LATCH", "HANDOFF")
LATCH_UP = ("DISTRESS_LATCH", "HANDOFF")
LEAD_SENTENCES = 4
N_NEUTRAL = 3
SPLIT_NAMES = {"val": "VALIDATION", "test": "TEST (evaluation only, not used to choose anything)"}
BOOT = 2000


# ============================================================================ run
def run_call(cfgs: Any, loaded: Any, audio: np.ndarray, tmp: Path, model_input: str) -> list[dict[str, Any]]:
    """Write as the demo does (PCM_16), read back as the demo does, run the real engine."""
    p = tmp / "call.wav"
    soundfile.write(str(p), audio, M.SR, subtype="PCM_16")
    sr = cfgs["data"]["audio"]["sample_rate_hz"]
    b, ag = A.read_borrower_audio(p, sr, (cfgs["streaming"].get("channels") or {}).get("borrower_channel"))
    names, covered, uncovered = A.state_coverage(cfgs["states_mapping"])
    ctx = A.ClipContext("a", A.SOURCE_ENGINE, loaded.checkpoint_id, names, covered, uncovered,
                        float(cfgs["model"]["window"]["length_s"]), None)
    eng = A.new_engine(cfgs, loaded.model, ROOT, diagnostics=True, model_input=model_input)
    ups: list[dict[str, Any]] = []
    A.run_engine_clip(eng, A.file_source(b, ag, sr), ctx, ups.append, realtime=False)
    return ups


def summarise(ups: list[dict[str, Any]], target_s: float | None) -> dict[str, Any]:
    def first(states: Sequence[str]) -> float | None:
        return next((u["t_s"] for u in ups if u["fsm_state"] in states), None)

    sm = [u["smoothed"]["distress_prob"] for u in ups if u["smoothed"]["distress_prob"] is not None]
    fc, fl = first(CAUTION_UP), first(LATCH_UP)
    return {"first_caution_s": fc, "first_latch_s": fl, "final_state": ups[-1]["fsm_state"] if ups else None,
            "max_smoothed": max(sm) if sm else None, "n_updates": len(ups), "n_scored": len(sm),
            "target_s": target_s, "latch_from_target_s": None if fl is None or target_s is None else fl - target_s,
            "timeline": [[u["t_s"], u["fsm_state"], u["distress_prob"], u["smoothed"]["distress_prob"]]
                         for u in ups]}


def run(args: argparse.Namespace) -> int:
    try:
        rule = M.window_rule()
        cfgs = A.read_configs(ROOT / "configs")
        A.preflight_engine(cfgs, ROOT)
        loaded = A.load_checkpoint_model(args.checkpoint, cfgs)
        plan: list[tuple[str, str, str, M.Built]] = []
        for split in args.splits:
            inp = M.read_inputs(split)
            pool = M.speaker_pool(inp)
            skipped = 0
            for i, spk in enumerate(pool, 1):
                b = M.build_calls(spk, M.speaker_clips(inp, spk), inp.raw_root, args.seed, rule,
                                  lead_sentences=LEAD_SENTENCES)
                if b is None:
                    skipped += 1
                    continue
                plan.append((split, f"{split[0].upper()}{i:02d}", inp.gender.get(spk, "?"), b))
            mine = [g for sp, _, g, _ in plan if sp == split]
            print(f"{SPLIT_NAMES[split].split(' ')[0]}: {len(mine)} speakers ({mine.count('female')} female, "
                  f"{mine.count('male')} male); skipped {skipped} without enough clean clips", flush=True)
    except (M.BuildError, A.DemoError) as exc:
        print(f"diagnose_demo_calls: refused: {exc}", file=sys.stderr)
        return 2
    print(f"checkpoint: {loaded.checkpoint_id}; settings: {', '.join(args.settings)}", flush=True)
    rows: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="vaani_d4c_") as td:
        for setting in args.settings:
            for split, label, gender, b in plan:
                target_s = b.lead_samples / M.SR
                calls = [(f"neutral{k + 1}", "neutral", M.neutral_call(b, o, args.seed), None)
                         for k, o in enumerate(M.neutral_orders(b, args.seed, N_NEUTRAL))]
                calls += [("fear", "fear", b.calls["b"], target_s), ("sad", "sad", b.calls["c"], target_s)]
                for name, kind, audio, ts in calls:
                    r = {"setting": setting, "split": split, "speaker_label": label, "speaker": b.speaker,
                         "gender": gender, "call": name, "kind": kind, "seconds": audio.size / M.SR,
                         **summarise(run_call(cfgs, loaded, audio, Path(td), setting), ts)}
                    rows.append(r)
                    print(f"{setting:13} {label} {gender[:1]} {name:8} {r['seconds']:5.1f}s "
                          f"CAUTION@{_f(r['first_caution_s'])} LATCH@{_f(r['first_latch_s'])} "
                          f"final {r['final_state']:14} max_sm {_f(r['max_smoothed'], 3)}", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"checkpoint_id": loaded.checkpoint_id, "seed": args.seed, "rows": rows},
                                   indent=1) + "\n", encoding="utf-8")
    print(f"wrote {len(rows)} call results to the --out file (local; keep it out of git)")
    if args.heldout:
        heldout(rows, args.seed)
    return 0


# ============================================================================ analysis
def _f(v: Any, nd: int = 1) -> str:
    return "-" if v is None else f"{v:.{nd}f}"


def _med_range(xs: Sequence[float], nd: int = 2) -> str:
    if not xs:
        return "-"
    return f"{np.median(xs):.{nd}f} [{min(xs):.{nd}f}, {max(xs):.{nd}f}]"


def tables(rows: list[dict[str, Any]]) -> None:
    for setting in ("call_baseline", "population"):
        for split in ("val", "test"):
            rs = [r for r in rows if r["setting"] == setting and r["split"] == split]
            if not rs:
                continue
            spk = sorted({r["speaker_label"] for r in rs})
            neu = [r for r in rs if r["kind"] == "neutral"]
            print(f"\n== {setting} | {SPLIT_NAMES[split]} | {len(spk)} speakers, {len(rs)} calls")
            print(f"neutral calls: entered CAUTION {sum(r['first_caution_s'] is not None for r in neu)}/{len(neu)}, "
                  f"latched {sum(r['first_latch_s'] is not None for r in neu)}/{len(neu)}")
            for kind in ("fear", "sad"):
                ks = [r for r in rs if r["kind"] == kind]
                lt = [r["latch_from_target_s"] for r in ks if r["latch_from_target_s"] is not None]
                print(f"{kind:4} calls: latched {len(lt)}/{len(ks)}; of those before the target section "
                      f"{sum(x < 0 for x in lt)}; latch time from target start (s) median [min, max] "
                      f"{_med_range(lt, 1)}")
            for kind in ("neutral", "fear", "sad"):
                per = [max(r["max_smoothed"] for r in rs if r["speaker_label"] == s and r["kind"] == kind
                           and r["max_smoothed"] is not None) for s in spk]
                print(f"per-speaker max smoothed distress, {kind:7}: median [min, max] {_med_range(per)}")


def _threshold(neutral_max: np.ndarray, rate: float) -> float:
    """The value v such that a latch at any T just above v keeps at most floor(rate * n) neutral
    calls latched (calls with max >= T latch)."""
    s = np.sort(neutral_max)[::-1]
    k = int(np.floor(rate * s.size + 1e-9))
    return float(s[k]) if k < s.size else -np.inf


def operating_points(rows: list[dict[str, Any]], seed: int) -> None:
    rs = [r for r in rows if r["setting"] == "population" and r["split"] == "val" and r["max_smoothed"] is not None]
    if not rs:
        print("\n(no VALIDATION population rows: operating points not computed)")
        return
    spk = sorted({r["speaker_label"] for r in rs})
    by = {s: {k: np.array([r["max_smoothed"] for r in rs if r["speaker_label"] == s and r["kind"] == k])
              for k in ("neutral", "fear", "sad")} for s in spk}
    neu = np.concatenate([by[s]["neutral"] for s in spk])
    q = np.percentile(neu, [0, 25, 50, 75, 90, 95, 100])
    print(f"\n== Operating points: VALIDATION only, population statistics; n = {neu.size} neutral calls, "
          f"{len(spk)} speakers. COARSE (acted speech, few speakers, short joined calls); a proposal only.")
    print("neutral max smoothed distress: min {:.3f} | p25 {:.3f} | median {:.3f} | p75 {:.3f} | p90 {:.3f} | "
          "p95 {:.3f} | max {:.3f}".format(*q))
    rng = np.random.default_rng(seed)
    boots = [rng.choice(len(spk), len(spk), replace=True) for _ in range(BOOT)]
    for rate in (0.05, 0.10):
        v = _threshold(neu, rate)
        shares = {k: float(np.mean(np.concatenate([by[s][k] for s in spk]) > v)) for k in ("fear", "sad")}
        neu_rate = float(np.mean(neu > v))
        bt, bf, bs = [], [], []
        for idx in boots:
            ss = [spk[i] for i in idx]
            n_b = np.concatenate([by[s]["neutral"] for s in ss])
            vb = _threshold(n_b, rate)
            bt.append(vb)
            bf.append(np.mean(np.concatenate([by[s]["fear"] for s in ss]) > vb))
            bs.append(np.mean(np.concatenate([by[s]["sad"] for s in ss]) > vb))
        ci = lambda xs: "[{:.3f}, {:.3f}]".format(*np.percentile(xs, [2.5, 97.5]))  # noqa: E731
        print(f"neutral latched <= {rate:.0%}: latch value just above {v:.3f} (95% CI {ci(bt)}); neutral latched "
              f"{neu_rate:.1%}; fear latched {shares['fear']:.1%} (95% CI {ci(bf)}); sad latched "
              f"{shares['sad']:.1%} (95% CI {ci(bs)})")


HELDOUT_BANNER = "TEST, run once, nothing was tuned on this"


def heldout(rows: list[dict[str, Any]], seed: int = 1234, n_boot: int = BOOT) -> dict[str, Any]:
    """The held-out call-level table (D4e), fixed before the TEST run: per call type, the share of
    calls that entered CAUTION (or above) and that latched, with speaker-level bootstrap 95% CIs;
    for fear and sad, the median time from target-section start to the latch and how many latched
    in a window ending at or before the target start."""
    rs = [r for r in rows if r["split"] == "test"]
    spk = sorted({r["speaker_label"] for r in rs})
    rng = np.random.default_rng(seed)
    boots = [[spk[i] for i in rng.choice(len(spk), len(spk), replace=True)] for _ in range(n_boot)]
    by = {(s, k): [r for r in rs if r["speaker_label"] == s and r["kind"] == k]
          for s in spk for k in ("neutral", "fear", "sad")}

    def share(kind: str, key: str, sp: Sequence[str]) -> float:
        xs = [r[key] is not None for s in sp for r in by[(s, kind)]]
        return float(np.mean(xs)) if xs else float("nan")

    print(f"\n== {HELDOUT_BANNER}")
    print(f"{len(spk)} TEST speakers, {len(rs)} calls; live thresholds from configs/safety.yaml; model input: "
          f"{', '.join(sorted({r['setting'] for r in rs}))}")
    out: dict[str, Any] = {}
    for kind in ("neutral", "fear", "sad"):
        n = sum(len(by[(s, kind)]) for s in spk)
        parts = []
        for key, name in (("first_caution_s", "CAUTION or above"), ("first_latch_s", "latched")):
            p = share(kind, key, spk)
            b = [share(kind, key, sp) for sp in boots]
            lo, hi = np.percentile(b, [2.5, 97.5])
            out[(kind, key)] = (p, lo, hi)
            parts.append(f"{name} {p:.1%} [{lo:.1%}, {hi:.1%}]")
        line = f"{kind:7} (n={n}): " + "; ".join(parts)
        if kind != "neutral":
            lt = [r["latch_from_target_s"] for s in spk for r in by[(s, kind)] if r["latch_from_target_s"] is not None]
            med = f"{np.median(lt):+.1f} s" if lt else "-"
            line += f"; median time from target start to latch {med}; latched before the target {sum(x <= 0 for x in lt)}"
            out[(kind, "median_latch_s")] = float(np.median(lt)) if lt else None
        print(line)
    print("PROVISIONAL: acted speech (CREMA-D), 13 speakers, joined calls of about 22 windows; CIs are speaker-level "
          "bootstrap (seed 1234, 2000 resamples).")
    return out


def analyse(args: argparse.Namespace) -> int:
    rows: list[dict[str, Any]] = []
    for p in args.from_json:
        rows += json.loads(Path(p).read_text(encoding="utf-8"))["rows"]
    tables(rows)
    operating_points(rows, args.seed)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", type=Path, default=ROOT / "models" / "checkpoints" / "run1b" / "seed_42")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--splits", nargs="+", choices=("val", "test"), default=["val", "test"])
    ap.add_argument("--settings", nargs="+", choices=A.MODEL_INPUTS, default=list(A.MODEL_INPUTS))
    ap.add_argument("--out", type=Path, default=ROOT / "outputs" / "d4c" / "diagnostic.json",
                    help="results JSON (local; default under outputs/, git-ignored)")
    ap.add_argument("--from-json", nargs="+", help="analysis only: print tables from earlier --out files")
    ap.add_argument("--heldout", action="store_true",
                    help="D4e: the one held-out TEST check (needs --splits test and one --settings value); run ONCE")
    args = ap.parse_args(argv)
    if args.heldout and (args.from_json or args.splits != ["test"] or len(args.settings) != 1):
        ap.error("--heldout runs the TEST split once, under one setting: --splits test --settings <one>")
    return analyse(args) if args.from_json else run(args)


if __name__ == "__main__":
    sys.exit(main())
