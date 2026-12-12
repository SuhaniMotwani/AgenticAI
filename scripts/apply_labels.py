"""Apply the label mapping to the metadata table (P1.3). A HUMAN runs it.

Usage (from the repo root, after scripts/build_metadata.py):
    .venv\\Scripts\\python scripts\\apply_labels.py
    .venv\\Scripts\\python scripts\\apply_labels.py --overwrite

Reads data/processed/metadata.csv, applies configs/states_mapping.yaml (via
src/vaani/training/labels.py) and writes data/processed/metadata_labelled.csv, a NEW file
(metadata.csv itself is never overwritten). Every input column is kept unchanged (flags
included); no row is dropped. Prints a summary with no paths.

Exit codes: 0 written; 1 the table or the labels were refused (nothing written);
2 the input file is missing, the mapping config is invalid, or the output is refused.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Callable, Sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from vaani.data.tables import TableError, check_output_path  # noqa: E402
from vaani.training.labels import LabelError, LabelMapping, apply_mapping, summary_lines, to_csv_text  # noqa: E402

PROCESSED_DIR = ROOT / "data" / "processed"
INPUT_NAME = "metadata.csv"
DEFAULT_NAME = "metadata_labelled.csv"


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=DEFAULT_NAME,
                    help=f"output file name inside data/processed/ (default {DEFAULT_NAME}; never {INPUT_NAME})")
    ap.add_argument("--overwrite", action="store_true", help="replace an existing labelled table")
    ap.add_argument("--configs-dir", type=Path, default=ROOT / "configs", help=argparse.SUPPRESS)
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None, out: Callable[[str], None] = print,
         processed_dir: Path = PROCESSED_DIR) -> int:
    """Label and write. ``processed_dir`` is a parameter only so tests can use a temp folder."""
    args = parse_args(argv)
    processed_dir = Path(processed_dir)
    out_arg = Path(args.out)
    target = processed_dir / out_arg if len(out_arg.parts) == 1 and not out_arg.is_absolute() else out_arg
    if target.name == INPUT_NAME:
        out(f"refused: the output must be a new file, never {INPUT_NAME}")
        return 2
    try:
        target = check_output_path(target, processed_dir, args.overwrite)
    except TableError as exc:
        out(f"refused: {exc}")
        return 2
    source = processed_dir / INPUT_NAME
    if not source.is_file():
        out(f"input data/processed/{INPUT_NAME} not found: run scripts/build_metadata.py first")
        return 2
    try:
        cfg = yaml.safe_load((args.configs_dir / "states_mapping.yaml").read_text(encoding="utf-8")) or {}
        mapping = LabelMapping.from_config(cfg)
    except LabelError as exc:
        out(f"configs/states_mapping.yaml: {exc}")
        return 2
    table = pd.read_csv(source, dtype=str, keep_default_na=False)  # every cell round-trips unchanged
    try:
        labelled = apply_mapping(table, mapping)
    except LabelError as exc:
        out(f"labels not written: {exc}")
        return 1
    for line in summary_lines(labelled, mapping):
        out(line)
    text = to_csv_text(labelled)
    try:
        with target.open("w" if args.overwrite else "x", encoding="utf-8", newline="") as fh:
            fh.write(text)
    except FileExistsError:
        out(f"refused: {target.name} already exists; pass --overwrite to replace it")
        return 2
    out(f"rows written: {len(labelled)} to data/processed/{target.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
