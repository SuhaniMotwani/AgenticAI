"""Population statistics for within-call baselining, from the TRAIN split only. A HUMAN runs it.

Usage (from the repo root, after scripts/make_splits.py):
    .venv\\Scripts\\python scripts\\compute_population_stats.py
    .venv\\Scripts\\python scripts\\compute_population_stats.py --force          # replace the file
    .venv\\Scripts\\python scripts\\compute_population_stats.py --benchmark 200  # timing only, writes nothing

Reads configs/model.yaml, data.yaml and streaming.yaml, data/processed/metadata_labelled.csv and ONLY
the train split files data/splits/train_<dataset>.csv of the enabled datasets. Val, test,
cross-corpus and excluded files are never opened. Audio is CLEAN: no telephony augmentation,
whatever configs/telephony.yaml says (that file is not read).

Each train clip is cut with the training pipeline's window function (src/vaani/training/pipeline.py
``window_specs`` + ``frame``: 3 s windows, 1 s hop, one zero-padded tail window). Every window goes
through the raw stage of the training feature provider (src/vaani/training/feature_provider.py:
VAD voiced flag, then the 88 eGeMAPS v02 functionals + 2 derived proxies on the real samples).
Per feature, the mean and population std over the VOICED windows are computed by
``PopulationStats.compute`` (NaN values skipped per feature) and written with ``PopulationStats.save``
to model.yaml ``baselining.population_stats_path``, which must be a .json file directly in
data/processed/. Prints counts, the features whose std is below the divisor floor of
features/baseline.py, and the SHA-256 of the file (no paths).

--benchmark N times the raw stage (VAD + eGeMAPS) on the first N train windows in clip_id order
(clean audio) and prints milliseconds per window (median, p95). It writes nothing and needs neither
the population statistics nor the telephony chain.

Exit codes: 0 done; 1 the input was refused (split rows inconsistent with the table, no voiced
window, a feature with no finite value); 2 a needed setting is null or invalid, an input is
missing, or the output is refused (nothing written).
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import time
from pathlib import Path
from typing import Any, Callable, Iterator, Sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from vaani.data.tables import TableConfigError, enabled_datasets  # noqa: E402
from vaani.features.baseline import _STD_EPS, PopulationStats, PopulationStatsError  # noqa: E402
from vaani.features.egemaps import opensmile_backend  # noqa: E402
from vaani.training.feature_provider import (  # noqa: E402
    FEATURE_KEYS,
    STATS_PATH_KEY,
    FeatureConfigError,
    FeatureProviderError,
    FeatureSettings,
    WindowFeatures,
    null_keys,
    read_configs,
    resolve_stats_path,
)
from vaani.training.pipeline import (  # noqa: E402
    TRAIN,
    PipelineConfigError,
    PipelineError,
    RawAudioProvider,
    check_split_rows,
    frame,
    window_specs,
)

METADATA = Path("data") / "processed" / "metadata_labelled.csv"
SPLITS = Path("data") / "splits"
OUTPUT_DIR = Path("data") / "processed"
PARTS_READ: tuple[str, ...] = (TRAIN,)  # the ONLY split files this script opens

Waveforms = Callable[[dict[str, Any]], np.ndarray]


class Refused(Exception):
    """Stop with an exit code and a message (no paths)."""

    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code = code


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--force", action="store_true", help="replace an existing population statistics file")
    ap.add_argument("--benchmark", type=int, default=None, metavar="N",
                    help="time N clean train windows through the provider; writes nothing")
    ap.add_argument("--configs-dir", type=Path, default=None, help=argparse.SUPPRESS)
    return ap.parse_args(argv)


def output_path(root: Path, value: str) -> Path:
    """The statistics file: must be a .json file directly in data/processed/ (else Refused)."""
    target = resolve_stats_path(value, root).resolve()
    if target.parent != (root / OUTPUT_DIR).resolve() or target.suffix != ".json":
        raise Refused(2, f"{STATS_PATH_KEY} must name a .json file directly in data/processed/; "
                         "this script writes nowhere else")
    return target


def train_clips(root: Path, data_cfg: dict[str, Any]) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Train rows joined with the table (sorted by clip_id), the datasets read, the held-out datasets."""
    try:
        enabled = enabled_datasets(data_cfg)
    except TableConfigError as exc:
        raise Refused(2, f"configs/data.yaml: {exc}") from exc
    if not enabled:
        raise Refused(2, "configs/data.yaml: no dataset has enabled: true")
    splits = root / SPLITS
    frames, used, held_out = [], [], []
    for dataset in enabled:
        if (splits / f"crosscorpus_{dataset}.csv").is_file():  # existence only; never opened
            held_out.append(dataset)
            continue
        for part in PARTS_READ:
            name = f"{part}_{dataset}.csv"
            if not (splits / name).is_file():
                raise Refused(2, f"data/splits/{name} not found: run scripts/make_splits.py first")
            df = pd.read_csv(splits / name, dtype=str, keep_default_na=False)
            if list(df.columns) != ["clip_id", "speaker_id"]:
                raise Refused(1, f"{name} must have exactly the columns clip_id, speaker_id")
            frames.append(df.assign(partition=part))
        used.append(dataset)
    if not frames:
        raise Refused(1, "no train split file for any enabled dataset")
    rows = pd.concat(frames, ignore_index=True)
    source = root / METADATA
    if not source.is_file():
        raise Refused(2, "data/processed/metadata_labelled.csv not found: run scripts/build_metadata.py and "
                         "scripts/apply_labels.py first")
    table = pd.read_csv(source, dtype=str, keep_default_na=False)
    try:
        check_split_rows(rows, set(), table)
    except PipelineError as exc:
        raise Refused(1, f"train split refused: {exc}") from exc
    clips = rows[["clip_id"]].merge(table, on="clip_id", how="left", validate="one_to_one")
    return clips.sort_values("clip_id", ignore_index=True), used, held_out


def windows(clips: pd.DataFrame, waveforms: Waveforms, settings: FeatureSettings
            ) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """(window, real-sample mask) for every window of every clip, CLEAN audio, pipeline windowing."""
    for row in clips.to_dict("records"):
        audio = np.asarray(waveforms(row), dtype=np.float32)
        if audio.ndim != 1 or audio.size == 0 or not np.all(np.isfinite(audio)):
            raise Refused(1, f"waveform of clip {row['clip_id']!r} must be finite, non-empty mono audio")
        specs = window_specs(audio.shape[0], settings.window_samples, settings.hop_samples, settings.sample_rate_hz)
        w, m = frame(audio, specs, settings.window_samples)
        for i in range(len(specs)):
            yield w[i], m[i]


def run_benchmark(n: int, clips: pd.DataFrame, waveforms: Waveforms, raw: WindowFeatures,
                  out: Callable[[str], None]) -> int:
    times, voiced = [], 0
    for w, m in windows(clips, waveforms, raw.settings):
        if len(times) == n:
            break
        t0 = time.perf_counter()
        _, v = raw.named(w, m)
        times.append(time.perf_counter() - t0)
        voiced += v
    if not times:
        raise Refused(1, "no train window to time")
    if len(times) < n:
        out(f"only {len(times)} train windows available (asked for {n})")
    ms = np.asarray(times) * 1000.0
    out(f"benchmark: {len(times)} clean train windows ({voiced} voiced); VAD + eGeMAPS only "
        "(audio loading and baselining not included); nothing written")
    out(f"ms per window: median {np.median(ms):.1f}, p95 {np.percentile(ms, 95):.1f}")
    return 0


def run_stats(target: Path, clips: pd.DataFrame, waveforms: Waveforms, raw: WindowFeatures,
              out: Callable[[str], None]) -> int:
    names: tuple[str, ...] | None = None
    values: list[list[float]] = []
    n_windows = 0
    for w, m in windows(clips, waveforms, raw.settings):
        n_windows += 1
        feats, voiced = raw.named(w, m)
        if not voiced or feats is None:
            continue
        if names is None:
            names = tuple(feats)
        elif tuple(feats) != names:
            raise Refused(1, "the feature backend returned a different feature list for another window")
        values.append([float(feats[k]) for k in names])
    if names is None:
        raise Refused(1, f"no voiced window among {n_windows} train windows; nothing written")
    try:
        stats = PopulationStats.compute(np.asarray(values), names, split=TRAIN)
    except PopulationStatsError as exc:
        raise Refused(1, f"population statistics refused: {exc}") from exc
    low = [k for k, s in zip(names, stats.std) if s < _STD_EPS]
    out(f"windows read: {n_windows}; voiced windows used: {len(values)}; "
        f"not voiced or no usable audio: {n_windows - len(values)}")
    out(f"features: {len(names)} (eGeMAPS v02 functionals + derived proxies)")
    out(f"features with std below the baselining divisor floor ({_STD_EPS:g}): "
        + (", ".join(low) if low else "none"))
    stats.save(target)
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    out(f"population statistics written (split {stats.split}, {stats.n_frames} windows), sha256 {digest}")
    return 0


def main(argv: Sequence[str] | None = None, out: Callable[[str], None] = print, root: Path = ROOT,
         waveforms: Waveforms | None = None,
         backend_factory: Callable[[], Any] = opensmile_backend) -> int:
    """Compute and write the statistics (or time the provider). ``root``, ``waveforms`` and
    ``backend_factory`` are parameters only so tests can use a temp folder and fakes."""
    args = parse_args(argv)
    root = Path(root)
    try:
        if args.benchmark is not None and args.benchmark < 1:
            raise Refused(2, "--benchmark N needs a positive N")
        cfgs = read_configs(args.configs_dir or root / "configs")
        keys = dict(FEATURE_KEYS)
        if args.benchmark is None:
            keys[STATS_PATH_KEY] = ("model", ("baselining", "population_stats_path"))
        nulls = null_keys(cfgs, keys)
        if nulls:
            raise Refused(2, f"{', '.join(nulls)} must be set (currently null)")
        try:
            settings = FeatureSettings.from_configs(**cfgs)
        except FeatureConfigError as exc:
            raise Refused(2, str(exc)) from exc
        target = None
        if args.benchmark is None:
            target = output_path(root, str(cfgs["model"]["baselining"]["population_stats_path"]))
            if target.exists() and not args.force:
                raise Refused(2, "the population statistics file already exists; pass --force to replace it")
        clips, used, held_out = train_clips(root, cfgs["data"])
        out(f"train split only: datasets {', '.join(used)}"
            + (f"; held out as cross-corpus (not read): {', '.join(held_out)}" if held_out else ""))
        out(f"train clips: {len(clips)}, speakers: {clips['speaker_id'].nunique()}")
        if waveforms is None:
            try:
                waveforms = RawAudioProvider(cfgs["data"], settings.sample_rate_hz)
            except PipelineConfigError as exc:
                raise Refused(2, str(exc)) from exc
        raw = WindowFeatures(settings, backend_factory=backend_factory)
        if args.benchmark is not None:
            return run_benchmark(args.benchmark, clips, waveforms, raw, out)
        assert target is not None
        return run_stats(target, clips, waveforms, raw, out)
    except Refused as exc:
        out(f"refused: {exc}")
        return exc.code
    except FeatureProviderError as exc:
        out(f"refused: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
