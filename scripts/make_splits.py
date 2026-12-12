"""Speaker-independent splits (P1.4). A HUMAN runs it.

Usage (from the repo root, after scripts/build_metadata.py and scripts/apply_labels.py):
    .venv\\Scripts\\python scripts\\make_splits.py
    .venv\\Scripts\\python scripts\\make_splits.py --force      # replace existing split files

Reads data/processed/metadata_labelled.csv and the settings in configs/data.yaml, and writes
into data/splits/ (git-ignored): train_<dataset>.csv, val_<dataset>.csv, test_<dataset>.csv
(columns clip_id, speaker_id only) or, for a dataset in splits.cross_corpus_holdout,
crosscorpus_<dataset>.csv; plus excluded.csv (clip_id, reason). The rules are in
src/vaani/data/splits.py. Prints counts and the SHA-256 of every file (no paths).

Writes nothing when splits.frozen is true (even with --force), when any target file exists
and --force is not given, or when data/splits/ holds split files this run would not replace.

Exit codes: 0 written; 1 the table or the assignment was refused (nothing written);
2 a needed setting is null or invalid, the splits are frozen, the input is missing, or the
output is refused (nothing written).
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

from vaani.data.splits import (  # noqa: E402
    SplitConfigError,
    SplitError,
    SplitFrozenError,
    SplitOutputError,
    SplitSettings,
    ensure_not_frozen,
    make_plan,
    plan_texts,
    summary_lines,
    write_files,
)

INPUT = Path("data") / "processed" / "metadata_labelled.csv"
SPLITS = Path("data") / "splits"


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--force", action="store_true", help="replace existing split files (never when frozen)")
    ap.add_argument("--configs-dir", type=Path, default=None, help=argparse.SUPPRESS)
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None, out: Callable[[str], None] = print, root: Path = ROOT) -> int:
    """Make and write the splits. ``root`` is a parameter only so tests can use a temp folder."""
    args = parse_args(argv)
    root = Path(root)
    configs = args.configs_dir or root / "configs"
    cfg = yaml.safe_load((configs / "data.yaml").read_text(encoding="utf-8")) or {}
    try:
        settings = SplitSettings.from_config(cfg)
        ensure_not_frozen(settings)
    except (SplitConfigError, SplitFrozenError) as exc:
        out(f"refused: {exc}")
        return 2
    splits_cfg = (cfg.get("paths") or {}).get("splits_dir")
    if splits_cfg is None:
        out("refused: configs/data.yaml: paths.splits_dir must be set (currently null)")
        return 2
    splits_dir = (root / SPLITS).resolve()
    if (root / str(splits_cfg)).resolve() != splits_dir:
        out("refused: paths.splits_dir must be data/splits; split files are written only there")
        return 2
    source = root / INPUT
    if not source.is_file():
        out("input data/processed/metadata_labelled.csv not found: run scripts/build_metadata.py and "
            "scripts/apply_labels.py first")
        return 2
    table = pd.read_csv(source, dtype=str, keep_default_na=False)
    try:
        plan = make_plan(table, settings)
    except SplitError as exc:
        out(f"splits not written: {exc}")
        return 1
    for line in summary_lines(plan, table, settings):
        out(line)
    try:
        hashes = write_files(plan_texts(plan), splits_dir, args.force, settings)
    except (SplitOutputError, SplitFrozenError) as exc:
        out(f"refused, nothing written: {exc}")
        return 2
    out(f"files written to data/splits/ (seed {settings.seed}):")
    for name, digest in hashes.items():
        out(f"  {name:<28} sha256 {digest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
