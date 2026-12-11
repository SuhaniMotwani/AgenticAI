#!/usr/bin/env python
"""Extract eGeMAPS v02 functionals per 3 s window for a folder of clips (prompt P3.1).

A HUMAN runs this (locally or on Kaggle). Writes one cache per dataset:
    data/processed/egemaps_<dataset>.parquet        (git-ignored: *.parquet and /processed/)
    data/processed/egemaps_<dataset>.meta.json      (settings, counts, errors; no audio)
Rows: clip_id (path relative to --input-dir), window columns, 88 functionals, derived
proxies. Labels / speakers are NOT added here; join on clip_id with the metadata table.

Usage:
    python scripts/extract_features.py --dataset crema_d --input-dir data/raw/crema_d
    options: --pattern "*.wav" --limit 20 --channel 0 --overwrite --model-config configs/model.yaml

Requires opensmile + soundfile (pip) and pyarrow for parquet. Refuses to write outside the
repo's data/ folder unless --allow-outside-data. Never overwrites unless --overwrite.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from importlib import metadata
from pathlib import Path
from typing import Any, Callable, Sequence

import pandas as pd
import yaml

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from vaani.features.egemaps import (  # noqa: E402
    FEATURE_LEVEL,
    FEATURE_SET,
    EgemapsConfig,
    EgemapsConfigError,
    EgemapsError,
    EgemapsExtractor,
)

LOGGER = logging.getLogger("extract_features")
DATASET_NAME = re.compile(r"^[a-z0-9][a-z0-9_\-]{0,63}$")
ReadFn = Callable[[Path], tuple[Any, int]]


def check_dataset_name(name: str) -> str:
    """Dataset names become file names: lowercase letters, digits, _ and - only."""
    if not DATASET_NAME.match(name):
        raise SystemExit(f"--dataset must match {DATASET_NAME.pattern}, got {name!r}")
    return name


def resolve_output_dir(output_dir: Path, repo_root: Path, allow_outside_data: bool) -> Path:
    """Absolute output dir; refuse anything outside <repo>/data unless allowed."""
    out = (output_dir if output_dir.is_absolute() else repo_root / output_dir).resolve()
    data_dir = (repo_root / "data").resolve()
    if not allow_outside_data and out != data_dir and data_dir not in out.parents:
        raise SystemExit(f"Refusing to write features to {out}: outside {data_dir} (git-ignored).")
    return out


def read_audio(path: Path) -> tuple[Any, int]:
    """Read audio as float64 (soundfile imported lazily)."""
    import soundfile as sf

    data, sr = sf.read(str(path), dtype="float64", always_2d=False)
    return data, int(sr)


def run(
    extractor: EgemapsExtractor,
    inputs: Sequence[Path],
    input_dir: Path,
    *,
    channel: int | None,
    read_fn: ReadFn = read_audio,
) -> tuple[pd.DataFrame, list[dict[str, str]]]:
    """Extract all clips. Returns (feature table, list of {clip_id, error}). Never raises per clip."""
    frames: list[pd.DataFrame] = []
    errors: list[dict[str, str]] = []
    for path in inputs:
        clip_id = path.relative_to(input_dir).as_posix()
        try:
            audio, sr = read_fn(path)
            if getattr(audio, "ndim", 1) > 1:
                if channel is None:
                    raise ValueError("multi-channel file; pass --channel")
                audio = audio[:, channel]
            df = extractor.extract(audio, sr)
        except (EgemapsError, OSError, RuntimeError, ValueError, IndexError) as exc:
            LOGGER.error("%s: %s", clip_id, exc)
            errors.append({"clip_id": clip_id, "error": f"{type(exc).__name__}: {exc}"[:300]})
            continue
        df.insert(0, "clip_id", clip_id)
        frames.append(df)
    table = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    return table, errors


def _version(pkg: str) -> str:
    try:
        return metadata.version(pkg)
    except metadata.PackageNotFoundError:
        return "not installed"


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point. Returns 0 on success, 1 if any clip failed, 2 on setup errors."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--model-config", type=Path, default=REPO_ROOT / "configs" / "model.yaml")
    parser.add_argument("--pattern", default="*.wav")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--channel", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--allow-outside-data", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    dataset = check_dataset_name(args.dataset)
    try:
        cfg = EgemapsConfig.from_model_yaml(yaml.safe_load(args.model_config.read_text(encoding="utf-8")))
    except EgemapsConfigError as exc:
        print(f"Config error: {exc}", file=sys.stderr)
        return 2
    if not args.input_dir.is_dir():
        print(f"Input dir not found: {args.input_dir}", file=sys.stderr)
        return 2
    out_dir = resolve_output_dir(args.output_dir, REPO_ROOT, args.allow_outside_data)
    out_path = out_dir / f"egemaps_{dataset}.parquet"
    if out_path.exists() and not args.overwrite:
        print(f"{out_path} exists; pass --overwrite to replace it", file=sys.stderr)
        return 2

    inputs = sorted(p for p in args.input_dir.rglob(args.pattern) if p.is_file())
    if args.limit is not None:
        inputs = inputs[: args.limit]
    table, errors = run(EgemapsExtractor(cfg), inputs, args.input_dir, channel=args.channel)

    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_parquet(out_path, index=False)
    meta = {
        "dataset": dataset, "feature_set": FEATURE_SET, "feature_level": FEATURE_LEVEL,
        "window_s": cfg.window_s, "hop_s": cfg.hop_s, "n_inputs": len(inputs),
        "n_clips_ok": int(table["clip_id"].nunique()) if len(table) else 0,
        "n_windows": len(table), "n_partial_windows": int(table["partial"].sum()) if len(table) else 0,
        "errors": errors, "opensmile_version": _version("opensmile"),
        "derived_columns_are_proxies": ["derived_speech_rate_proxy", "derived_pause_ratio_proxy"],
    }
    meta_path = out_dir / f"egemaps_{dataset}.meta.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"{meta['n_clips_ok']}/{len(inputs)} clips, {len(table)} windows "
          f"({meta['n_partial_windows']} partial), {len(errors)} error(s) -> {out_path}")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
