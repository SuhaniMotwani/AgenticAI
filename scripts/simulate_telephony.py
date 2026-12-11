#!/usr/bin/env python
"""Simulate telephony on a folder of clips (prompt P1.5). A HUMAN runs this; it never downloads.

Reads mono WAV files under --input-dir, applies src/vaani/audio/telephony.py with
configs/telephony.yaml, and writes 16-bit PCM WAVs under --output-dir (default
data/simulated/, git-ignored), preserving relative paths, plus manifest.csv recording the
codec requested/used, SNR and clipped fraction per clip.

Usage:
    python scripts/simulate_telephony.py --input-dir data/raw/<dataset> --output-dir data/simulated/<dataset>
    options: --config configs/telephony.yaml --pattern "*.wav" --limit 20 --overwrite --channel 0

Safety rails: refuses to write outside the repo's data/ folder (audio must never land in a
tracked location) unless --allow-outside-data is given; never overwrites unless --overwrite.
Requires `soundfile` (pip) and ffmpeg (system install).
"""

from __future__ import annotations

import argparse
import csv
import logging
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from vaani.audio.telephony import (  # noqa: E402
    TelephonyConfig,
    TelephonyConfigError,
    TelephonyError,
    TelephonySimulator,
)

LOGGER = logging.getLogger("simulate_telephony")
MANIFEST_NAME = "manifest.csv"
MANIFEST_FIELDS: tuple[str, ...] = (
    "clip_id", "status", "output", "source_sample_rate", "codec_requested", "codec_used",
    "snr_db", "clipped_fraction",
)

ReadFn = Callable[[Path], tuple[Any, int]]
WriteFn = Callable[[Path, Any, int], None]


@dataclass(frozen=True)
class ManifestRow:
    """One line of manifest.csv."""

    clip_id: str
    status: str  # done | skipped_existing | skipped_multichannel | error
    output: str = ""
    source_sample_rate: int | None = None
    codec_requested: str = ""
    codec_used: str = ""
    snr_db: float | None = None
    clipped_fraction: float | None = None


def resolve_output_dir(output_dir: Path, repo_root: Path, allow_outside_data: bool) -> Path:
    """Return the absolute output dir; refuse anything outside <repo>/data unless allowed."""
    out = output_dir if output_dir.is_absolute() else (repo_root / output_dir)
    out = out.resolve()
    data_dir = (repo_root / "data").resolve()
    if not allow_outside_data and data_dir != out and data_dir not in out.parents:
        raise SystemExit(
            f"Refusing to write audio to {out}: outside {data_dir} (git-ignored). "
            "Use --allow-outside-data only for a location that is never committed."
        )
    return out


def list_inputs(input_dir: Path, pattern: str, limit: int | None) -> list[Path]:
    """Sorted input files (deterministic order), optionally limited."""
    files = sorted(p for p in input_dir.rglob(pattern) if p.is_file())
    return files[:limit] if limit is not None else files


def read_audio(path: Path) -> tuple[Any, int]:
    """Read a WAV as float64 samples (soundfile imported lazily)."""
    import soundfile as sf  # requirements.txt

    data, sr = sf.read(str(path), dtype="float64", always_2d=False)
    return data, int(sr)


def write_audio(path: Path, audio: Any, sample_rate: int) -> None:
    """Write 16-bit PCM WAV."""
    import soundfile as sf

    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), audio, sample_rate, subtype="PCM_16")


def run(
    sim: TelephonySimulator,
    inputs: Sequence[Path],
    input_dir: Path,
    output_dir: Path,
    *,
    overwrite: bool,
    channel: int | None,
    read_fn: ReadFn = read_audio,
    write_fn: WriteFn = write_audio,
) -> list[ManifestRow]:
    """Process ``inputs``; return one manifest row per input. Errors are recorded, not raised."""
    rows: list[ManifestRow] = []
    for path in inputs:
        clip_id = path.relative_to(input_dir).as_posix()
        out_path = output_dir / Path(clip_id).with_suffix(".wav")
        if out_path.exists() and not overwrite:
            rows.append(ManifestRow(clip_id, "skipped_existing", out_path.as_posix()))
            continue
        try:
            audio, sr = read_fn(path)
            if getattr(audio, "ndim", 1) > 1:
                if channel is None:
                    LOGGER.warning("%s is multi-channel; pass --channel to pick one. Skipped.", clip_id)
                    rows.append(ManifestRow(clip_id, "skipped_multichannel"))
                    continue
                audio = audio[:, channel]
            if sr != sim.config.input_hz:
                LOGGER.info("%s: %d Hz (config input_hz %d); resampled inside the chain", clip_id, sr, sim.config.input_hz)
            res = sim.simulate(audio, sr, clip_id)
            write_fn(out_path, res.audio, res.sample_rate)
        except (TelephonyError, OSError, RuntimeError, ValueError, IndexError) as exc:
            LOGGER.error("%s: %s", clip_id, exc)
            rows.append(ManifestRow(clip_id, "error"))
            continue
        rows.append(
            ManifestRow(clip_id, "done", out_path.as_posix(), sr, res.codec_requested, res.codec_used,
                        res.snr_db, res.clipped_fraction)
        )
    return rows


def write_manifest(rows: Sequence[ManifestRow], output_dir: Path) -> Path:
    """Write manifest.csv for this run (overwrites the previous run's manifest)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / MANIFEST_NAME
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(MANIFEST_FIELDS)
        for r in rows:
            writer.writerow([getattr(r, f) if getattr(r, f) is not None else "" for f in MANIFEST_FIELDS])
    return path


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point. Returns 0 if every clip succeeded or was skipped, 1 if any errored."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("data/simulated"))
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "telephony.yaml")
    parser.add_argument("--pattern", default="*.wav")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--channel", type=int, default=None, help="channel index for multi-channel files")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--allow-outside-data", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    try:
        cfg = TelephonyConfig.from_yaml(args.config)
    except TelephonyConfigError as exc:
        print(f"Config error: {exc}", file=sys.stderr)
        return 2
    if not args.input_dir.is_dir():
        print(f"Input dir not found: {args.input_dir}", file=sys.stderr)
        return 2
    output_dir = resolve_output_dir(args.output_dir, REPO_ROOT, args.allow_outside_data)
    sim = TelephonySimulator(cfg)
    inputs = list_inputs(args.input_dir, args.pattern, args.limit)
    rows = run(sim, inputs, args.input_dir, output_dir, overwrite=args.overwrite, channel=args.channel)
    manifest = write_manifest(rows, output_dir)

    status = Counter(r.status for r in rows)
    used = Counter(r.codec_used for r in rows if r.status == "done")
    fallbacks = sum(1 for r in rows if r.status == "done" and r.codec_used != r.codec_requested)
    print(f"{len(inputs)} input(s): {dict(status)}; codecs used: {dict(used)}; AMR-NB fallbacks: {fallbacks}")
    print(f"manifest: {manifest}")
    return 1 if status.get("error") else 0


if __name__ == "__main__":
    sys.exit(main())
