"""Build the unified metadata table data/processed/metadata.csv (P1.2). A HUMAN runs it.

Usage (from the repo root, after filling configs/data.yaml):
    .venv\\Scripts\\python scripts\\build_metadata.py
    .venv\\Scripts\\python scripts\\build_metadata.py --overwrite

Loads every dataset with ``enabled: true`` in configs/data.yaml through src/vaani/data/loaders.py
(audio HEADERS only; no audio is decoded, modified or written), combines them with
src/vaani/data/tables.py and writes ONE CSV directly in data/processed/ (git-ignored). Prints a
summary with no file paths or user names. Flagged clips stay in the table with their flags.

Exit codes: 0 written; 1 the table failed validation or a loader refused (nothing written);
2 configs/data.yaml not ready, a configured folder/file is missing, or the output is refused.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Callable, Sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import yaml  # noqa: E402

from vaani.data.loaders import LoaderError, NameFormatError, load_from_config  # noqa: E402
from vaani.data.tables import (  # noqa: E402
    TableConfigError,
    TableError,
    build_table,
    check_output_path,
    enabled_datasets,
    null_keys,
    summary_lines,
    write_table,
)

PROCESSED_DIR = ROOT / "data" / "processed"
DEFAULT_NAME = "metadata.csv"


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=None, help=f"output file name inside data/processed/ (default {DEFAULT_NAME})")
    ap.add_argument("--overwrite", action="store_true", help="replace an existing table")
    ap.add_argument("--configs-dir", type=Path, default=ROOT / "configs", help=argparse.SUPPRESS)
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None, out: Callable[[str], None] = print,
         processed_dir: Path = PROCESSED_DIR) -> int:
    """Build and write the table. ``processed_dir`` is a parameter only so tests can use a temp folder."""
    args = parse_args(argv)
    target = Path(processed_dir) / DEFAULT_NAME if args.out is None else Path(args.out)
    if not target.is_absolute() and args.out is not None and len(Path(args.out).parts) == 1:
        target = Path(processed_dir) / args.out
    try:
        check_output_path(target, processed_dir, args.overwrite)
    except TableError as exc:
        out(f"refused: {exc}")
        return 2
    cfg = yaml.safe_load((args.configs_dir / "data.yaml").read_text(encoding="utf-8")) or {}
    nulls = null_keys(cfg)
    if nulls:
        out("configs/data.yaml is not ready: these values are still null and must be set by a human:")
        for key in nulls:
            out(f"  {key}")
        return 2
    try:
        datasets = enabled_datasets(cfg)
    except TableConfigError as exc:
        out(f"configs/data.yaml: {exc}")
        return 2
    results = []
    for d in datasets:
        try:
            results.append(load_from_config(cfg, d))
        except NameFormatError:  # its message names the file: never printed
            out(f"{d}: refused: a file name does not match the documented pattern; "
                "run scripts/check_dataset_counts.py to see the counts by category")
            return 1
        except LoaderError as exc:  # config keys or duplicate clip ids, never paths
            out(f"{d}: refused: {exc}")
            return 1
        except (OSError, ValueError) as exc:  # messages may contain paths: print the type only
            out(f"{d}: a configured folder or file could not be read ({type(exc).__name__}); "
                f"check paths.raw_dir and datasets.{d}.* in configs/data.yaml")
            return 2
    try:
        table = build_table(results)
        for line in summary_lines(table):
            out(line)
        for r in results:
            out(f"{r.summary['dataset']}: loader errors {len(r.errors)}, rejected files {len(r.rejected)} "
                "(not in the table; see scripts/check_dataset_counts.py)")
        written = write_table(table, target, processed_dir, args.overwrite)
    except TableError as exc:
        out(f"table not written: {exc}")
        return 1
    out(f"rows written: {len(table)} to data/processed/{written.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
