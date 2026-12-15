"""Content-invariance check (task A5-lite) from the CACHED TEST predictions and the TRAIN split labels.

    .venv\\Scripts\\python scripts\\content_invariance.py

(a) a text-only baseline whose only input is the sentence id, fitted on TRAIN labels and scored on the
main model's clean TEST clips; (b) the main model's UAR per CREMA-D sentence and the matched-pair
check. Reads outputs/a2/predictions_test.csv.gz (written once by
``scripts/evaluate.py --partition test --final``), data/processed/metadata_labelled.csv and the split
CSVs in data/splits/. Loads no model, reads no audio, never scores TEST again. Definitions:
src/vaani/eval/content_invariance.py.

Writes only inside outputs/ (git-ignored): outputs/a5/content_invariance.json and
outputs/a5/content_invariance.md. Never writes configs/, docs/ or src/vaani/safety/. Prints the
Markdown; no speaker or clip ids are printed or written.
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

from vaani.eval import content_invariance as C  # noqa: E402
from vaani.eval import evaluation as E  # noqa: E402

DEFAULT_CACHE = Path("outputs/a2/predictions_test.csv.gz")
DEFAULT_METADATA = Path("data/processed/metadata_labelled.csv")
DEFAULT_SPLITS = Path("data/splits")
DEFAULT_OUT = Path("outputs/a5")
JSON_NAME = "content_invariance.json"
MD_NAME = "content_invariance.md"


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cache", type=Path, default=DEFAULT_CACHE, help="TEST prediction cache from scripts/evaluate.py")
    ap.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
    ap.add_argument("--splits-dir", type=Path, default=DEFAULT_SPLITS)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT, help="folder inside outputs/")
    ap.add_argument("--n-boot", type=int, default=E.N_BOOT)
    ap.add_argument("--seed", type=int, default=E.BOOT_SEED, help="bootstrap seed")
    return ap.parse_args(argv)


def under(root: Path, p: Path) -> Path:
    return p if p.is_absolute() else root / p


def rel(p: Path, root: Path) -> str:
    r = root.resolve()
    p = p.resolve()
    return p.relative_to(r).as_posix() if p.is_relative_to(r) else p.name


def main(argv: Sequence[str] | None = None, *, root: Path = ROOT) -> int:
    args = parse_args(argv)
    root = Path(root)
    try:
        json_path = E.check_output_path(args.out_dir / JSON_NAME, root)
        md_path = E.check_output_path(args.out_dir / MD_NAME, root)
        cache = under(root, args.cache)
        df = E.read_prediction_cache(cache)
        meta = C.read_metadata(under(root, args.metadata))
        report = C.content_report(df, meta, under(root, args.splits_dir), n_boot=args.n_boot, seed=args.seed)
    except E.EvalError as exc:
        print(f"content_invariance: {exc}", file=sys.stderr)
        return 2
    source = rel(cache, root)
    report = {**report, "source": source, "source_sha256_16": hashlib.sha256(cache.read_bytes()).hexdigest()[:16]}
    md = "\n".join(["# Content invariance, TEST predictions (task A5-lite)", ""]
                   + C.markdown_lines(report, source)) + "\n"
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(report, indent=1), encoding="utf-8")
    md_path.write_text(md, encoding="utf-8")
    print(md)
    print(f"written: {rel(json_path, root)}, {rel(md_path, root)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
