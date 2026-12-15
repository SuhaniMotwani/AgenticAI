"""Fairness report (task A3) from the CACHED TEST predictions of scripts/evaluate.py.

    .venv\\Scripts\\python scripts\\fairness.py

Reads only outputs/a2/predictions_test.csv.gz (written once by
``scripts/evaluate.py --partition test --final``). Loads no model, reads no audio and never scores
the TEST split again. Groups: gender, corpus, codec condition, age band; main model (run1b); state
UAR, distress recall and false-alarm rate at the ONE clean-validation threshold, with speaker-bootstrap
CIs; gaps between groups. Definitions: src/vaani/eval/fairness.py.

Writes only inside outputs/ (git-ignored): outputs/a3/fairness_test.json and
outputs/a3/fairness_test.md. Never writes configs/, docs/ or src/vaani/safety/. Prints the Markdown;
no speaker or clip ids are printed or written.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vaani.eval import evaluation as E  # noqa: E402
from vaani.eval import fairness as F  # noqa: E402

DEFAULT_CACHE = Path("outputs/a2/predictions_test.csv.gz")
DEFAULT_OUT = Path("outputs/a3")
JSON_NAME = "fairness_test.json"
MD_NAME = "fairness_test.md"


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cache", type=Path, default=DEFAULT_CACHE, help="TEST prediction cache from scripts/evaluate.py")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT, help="folder inside outputs/")
    ap.add_argument("--n-boot", type=int, default=E.N_BOOT)
    ap.add_argument("--seed", type=int, default=E.BOOT_SEED, help="bootstrap seed")
    return ap.parse_args(argv)


def rel(p: Path, root: Path) -> str:
    r = root.resolve()
    return p.relative_to(r).as_posix() if p.is_relative_to(r) else p.name


def main(argv: Sequence[str] | None = None, *, root: Path = ROOT) -> int:
    args = parse_args(argv)
    root = Path(root)
    try:
        json_path = E.check_output_path(args.out_dir / JSON_NAME, root)
        md_path = E.check_output_path(args.out_dir / MD_NAME, root)
        cache = args.cache if args.cache.is_absolute() else root / args.cache
        df = E.read_prediction_cache(cache)
        report = F.fairness_report(df, n_boot=args.n_boot, seed=args.seed)
    except E.EvalError as exc:
        print(f"fairness: {exc}", file=sys.stderr)
        return 2
    source = rel(cache, root)
    report = {**report, "source": source, "source_sha256_16": hashlib.sha256(cache.read_bytes()).hexdigest()[:16]}
    md = "\n".join(["# Fairness, TEST predictions (task A3)", ""] + F.markdown_lines(report, source)) + "\n"
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(report, indent=1), encoding="utf-8")
    md_path.write_text(md, encoding="utf-8")
    print(md)
    print(f"written: {rel(json_path, root)}, {rel(md_path, root)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
