"""Check CREMA-D and RAVDESS (speech) against their documented counts. Prints a summary only.

Usage (from the repo root; a HUMAN runs it on the real folders):
    .venv\\Scripts\\python scripts\\check_dataset_counts.py
    .venv\\Scripts\\python scripts\\check_dataset_counts.py --dataset crema_d --strict

Loads metadata with src/vaani/data/loaders.py using configs/data.yaml (paths, documented counts,
duration bounds). Reads audio HEADERS only (soundfile.info), writes no files, and prints no file
paths, file names or user names: errors and rejected files are shown as reason CATEGORIES only;
flagged clips are shown by clip id (dataset prefix + documented file stem). Documented counts
come from configs/data.yaml only. A MISMATCH is reported for a human to judge (exit code 0).
Exit code 2: configs/data.yaml still has null values, or a configured folder/file is missing.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import yaml  # noqa: E402

from vaani.data.loaders import (  # noqa: E402
    CREMAD_KEY,
    RAVDESS_KEY,
    LoaderError,
    LoadResult,
    NameFormatError,
    load_from_config,
)

DATASETS = (CREMAD_KEY, RAVDESS_KEY)
METRICS = (("clips", "clips"), ("speakers (actors)", "actors"), ("sentences", "sentences"))

# Reason text from the loader -> fixed category. Unknown reasons print as "other" (never verbatim).
_CATEGORIES: tuple[tuple[str, str], ...] = (
    ("unreadable header", "unreadable header"),
    ("not a documented", "file name does not match the documented pattern"),
    ("undocumented crema-d", "undocumented code in file name"),
    ("undocumented ravdess", "undocumented code in file name"),
    ("neutral with strong intensity", "neutral with strong intensity (documented as non-existent)"),
    ("undocumented sex value", "undocumented Sex value in demographics"),
    ("non-integer age", "non-integer Age in demographics"),
    ("modality video-only", "video-only modality"),
    ("modality full-av", "full-AV modality"),
    ("vocal channel song", "song (not speech)"),
    ("not a wav file", "not a WAV file"),
)


def reason_category(reason: str) -> str:
    """Fixed category for a loader reason (never echoes file names or values)."""
    low = reason.lower()
    for key, cat in _CATEGORIES:
        if low.startswith(key):
            return cat
    return "other"


def required_nulls(cfg: Mapping[str, Any], dataset: str) -> list[str]:
    """data.yaml keys the loader needs that are still null."""
    block = (cfg.get("datasets") or {}).get(dataset) or {}
    keys = {"paths.raw_dir": (cfg.get("paths") or {}).get("raw_dir"), f"datasets.{dataset}.root": block.get("root")}
    if dataset == CREMAD_KEY:
        keys[f"datasets.{dataset}.audio_dir"] = block.get("audio_dir")
        keys[f"datasets.{dataset}.demographics_csv"] = block.get("demographics_csv")
    return [k for k, v in keys.items() if v is None]


def summarise(res: LoadResult, out: Callable[[str], None]) -> None:
    """Print the summary of one dataset."""
    s, rows = res.summary, res.rows
    out(f"=== {s['dataset']} ===")
    out("observed vs documented (from configs/data.yaml):")
    for label, key in METRICS:
        obs = s["observed"][key]
        doc = (s.get("documented") or {}).get(key)
        mark = "NO DOCUMENTED VALUE" if doc is None else ("MATCH" if obs == doc else "MISMATCH")
        out(f"  {label:<18} observed {obs:>6}   documented {doc if doc is not None else '-':>6}   {mark}")
    out("clips per source label:")
    for label, n in s["labels"].items():
        text = rows.loc[rows["source_label"] == label, "source_label_text"].iloc[0]
        out(f"  {label:<16} {text:<12} {n}")
    out("clips per intensity:")
    for value, n in rows["intensity"].fillna("(none)").value_counts().sort_index().items():
        out(f"  {value:<16} {n}")
    out("sample rates (Hz): " + (", ".join(f"{sr}: {n}" for sr, n in s["sample_rates_hz"].items()) or "none"))
    per = rows.groupby("speaker_id").size()
    if len(per):
        out(f"clips per speaker: min {int(per.min())}, max {int(per.max())}, mean {per.mean():.2f}")
    else:
        out("clips per speaker: no clips")
    out(f"flagged clips: {len(s['flagged'])}" + ("" if s.get("duration_bounds_set") else
                                                 " (duration bounds not set in data.yaml clip_checks)"))
    for f in s["flagged"]:
        kinds = ", ".join("readme note" if x.startswith("readme_note") else x for x in f["flags"])
        out(f"  {f['clip_id']:<32} {f['duration_s']:.3f} s   {kinds}")
    for name, issues in (("errors", res.errors), ("rejected files", res.rejected)):
        cats = Counter(reason_category(i.reason) for i in issues)
        out(f"{name}: {len(issues)}")
        for cat, n in sorted(cats.items()):
            out(f"  {cat}: {n}")
    if s["dataset"] == CREMAD_KEY:
        out(f"actors missing from the demographics file: {len(s['actors_missing_demographics'])}")
    out("")


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=DATASETS, action="append",
                    help="dataset to check (repeatable); default: both")
    ap.add_argument("--strict", action="store_true",
                    help="stop at the first undocumented file name (default: count it as an error)")
    ap.add_argument("--configs-dir", type=Path, default=ROOT / "configs", help=argparse.SUPPRESS)
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None, out: Callable[[str], None] = print) -> int:
    """Print the summary. Returns 0 on success, 2 if configs are null or a folder/file is missing."""
    args = parse_args(argv)
    cfg = yaml.safe_load((args.configs_dir / "data.yaml").read_text(encoding="utf-8")) or {}
    datasets = tuple(dict.fromkeys(args.dataset or DATASETS))
    nulls = {d: required_nulls(cfg, d) for d in datasets}
    if any(nulls.values()):
        out("configs/data.yaml is not ready: these values are still null and must be set by a human:")
        for d in datasets:
            for key in nulls[d]:
                out(f"  {key}")
        return 2
    for d in datasets:
        try:
            res = load_from_config(cfg, d, strict=args.strict)
        except NameFormatError:  # its message holds the offending file name: never printed
            out(f"{d}: refused (--strict): a file name does not match the documented pattern; "
                "run without --strict to count such files as errors")
            return 2
        except LoaderError as exc:  # config keys or duplicate clip ids (documented stems), never paths
            out(f"{d}: refused: {type(exc).__name__}: {exc}")
            return 2
        except (OSError, ValueError) as exc:  # messages may contain paths: print the type only
            out(f"{d}: a configured folder or file could not be read ({type(exc).__name__}); check "
                f"paths.raw_dir and datasets.{d}.* in configs/data.yaml")
            return 2
        summarise(res, out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
