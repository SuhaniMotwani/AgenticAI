"""Print a PROVISIONAL proposal for the distress / safety thresholds from VALIDATION predictions.

Example (Windows, from the repo root):
    .venv\\Scripts\\python scripts\\calibrate.py
    .venv\\Scripts\\python scripts\\calibrate.py --predictions models\\checkpoints\\run1b\\seed_42\\predictions_val.csv ^
        --out outputs\\calibration_proposal.txt --seed 1234

Reads configs/safety.yaml (smoothing, operating_point) and configs/model.yaml (window.hop_s);
never writes either. The proposal is printed and also written to --out, which must be inside
outputs/ (git-ignored); configs/ and src/vaani/safety/ are refused. A human copies any value
into configs/safety.yaml by hand. See src/vaani/eval/calibration.py for the definitions.

Smoothing: the engine's smoothing settings live in configs/safety.yaml `smoothing`. While
smoothing.method is null there, pass --smoothing (none | ema | moving_average, with
--ema-alpha / --window-s) to see a candidate; with neither, the table is computed with
method "none" and says so.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import yaml  # noqa: E402

from vaani.eval.calibration import (  # noqa: E402
    FA_RATES,
    CalibrationError,
    bootstrap,
    build_report,
    check_output_path,
    clip_scores,
    operating_point,
    read_predictions,
    smoothing_from_safety,
)
from vaani.streaming.aggregation import AggregationConfigError, SmoothingConfig  # noqa: E402

DEFAULT_PREDICTIONS = Path("models/checkpoints/run1b/seed_42/predictions_val.csv")
DEFAULT_OUT = Path("outputs/calibration_proposal.txt")
N_RESAMPLES = 1000


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--predictions", type=Path, default=DEFAULT_PREDICTIONS, help="validation predictions CSV")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help="text file inside outputs/")
    ap.add_argument("--seed", type=int, default=1234, help="bootstrap seed (default 1234)")
    ap.add_argument("--smoothing", choices=("none", "ema", "moving_average"), default=None,
                    help="only while configs/safety.yaml smoothing.method is null, or to compare a candidate")
    ap.add_argument("--ema-alpha", type=float, default=None)
    ap.add_argument("--window-s", type=float, default=None)
    return ap.parse_args(argv)


def shown_path(p: Path) -> str:
    """Repo-relative path if the file is inside the repo, else its name only (no absolute paths)."""
    r = p.resolve()
    return r.relative_to(ROOT).as_posix() if r.is_relative_to(ROOT) else f"{r.name} (outside the repo)"


def main(argv: Sequence[str] | None = None, *, root: Path = ROOT) -> int:
    args = parse_args(argv)
    try:
        out = check_output_path(args.out, root)  # refuse a bad --out before any work
        safety = yaml.safe_load((root / "configs" / "safety.yaml").read_text(encoding="utf-8")) or {}
        model = yaml.safe_load((root / "configs" / "model.yaml").read_text(encoding="utf-8")) or {}
        hop_s = (model.get("window") or {}).get("hop_s")
        target = (safety.get("operating_point") or {}).get("target_false_alarm_rate")
        configured = smoothing_from_safety(safety)
        if args.smoothing is not None:
            smooth = SmoothingConfig(args.smoothing, window_s=args.window_s, ema_alpha=args.ema_alpha)
            note = (f"method {smooth.method}" + (f", ema_alpha {smooth.ema_alpha:g}" if smooth.method == "ema" else "")
                    + (f", window_s {smooth.window_s:g}" if smooth.method == "moving_average" else "")
                    + " (from the command line, NOT from configs/safety.yaml"
                    + (", which is still null)" if configured is None else f", which says {configured.method})"))
        elif configured is not None:
            smooth = configured
            note = f"method {smooth.method} (configs/safety.yaml), engine code vaani.streaming.aggregation.smooth_step"
        else:
            smooth = SmoothingConfig("none")
            note = ("configs/safety.yaml smoothing.method is NULL: computed with method none (no smoothing);"
                    " re-run with --smoothing once the safety owner sets it")
        path = args.predictions if args.predictions.is_absolute() else root / args.predictions
        loaded = read_predictions(path)
        clips = clip_scores(loaded.rows, smooth, hop_s)
        rates = tuple(sorted(set(FA_RATES) | ({float(target)} if isinstance(target, (int, float)) else set())))
        ops = {a: operating_point(clips.score, clips.label, a) for a in rates}
        boot = bootstrap(clips, rates, N_RESAMPLES, args.seed)
        report = build_report(source=shown_path(path), loaded=loaded, clips=clips, smoothing_note=note,
                              hop_s=float(hop_s), target_fa=None if target is None else float(target),
                              rates=rates, ops=ops, boot=boot)
    except (CalibrationError, AggregationConfigError, OSError) as exc:
        print(f"calibrate: {exc}", file=sys.stderr)
        return 2
    sys.stdout.write(report)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report, encoding="utf-8")
    print(f"written: {shown_path(out) if out.is_relative_to(ROOT) else out.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
