"""Population statistics for within-call baselining, from the TRAIN split only. A HUMAN runs it.

Usage (from the repo root, after scripts/make_splits.py):
    .venv\\Scripts\\python scripts\\compute_population_stats.py
    .venv\\Scripts\\python scripts\\compute_population_stats.py --force            # replace the file
    .venv\\Scripts\\python scripts\\compute_population_stats.py --workers 4        # worker processes
    .venv\\Scripts\\python scripts\\compute_population_stats.py --limit-clips 200  # dry run, writes nothing
    .venv\\Scripts\\python scripts\\compute_population_stats.py --benchmark 200    # timing only, writes nothing

Reads configs/model.yaml, data.yaml, streaming.yaml (and train.yaml ``num_workers`` when --workers is
not given), data/processed/metadata_labelled.csv and ONLY the train split files
data/splits/train_<dataset>.csv of the enabled datasets. Val, test, cross-corpus and excluded files
are never opened. Audio is CLEAN: no telephony augmentation (configs/telephony.yaml is not read).

Each train clip is cut with the training pipeline's window function (src/vaani/training/pipeline.py
``window_specs`` + ``frame``: 3 s windows, 1 s hop, one zero-padded tail window). Every window goes
through the raw stage of the training feature provider (src/vaani/training/feature_provider.py:
VAD voiced flag, then the 88 eGeMAPS v02 functionals + 2 derived proxies on the real samples).
Per feature, the mean and population std over the VOICED windows are computed by
``PopulationStats.compute`` (NaN values skipped per feature) and written with ``PopulationStats.save``
to model.yaml ``baselining.population_stats_path``, which must be a .json file directly in
data/processed/. Prints counts, the number of windows with NaN features, the features whose std is
below the divisor floor of features/baseline.py, the run time and the SHA-256 of the file (no paths).

Parallel run (--workers N, default min(train.yaml num_workers, CPU count), at least 1): the clip
list (sorted by clip_id) is cut into chunks of CHUNK_CLIPS clips in that fixed order; chunks run in
"spawn" worker processes (one openSMILE backend per process, built lazily); the main process puts
the per-chunk results back in CHUNK-INDEX order before computing, so the feature matrix, and the
output file, are byte-identical for any worker count. --workers 1 runs in this process.

Progress goes to stderr every PROGRESS_EVERY clips: clips done / total, windows, voiced windows,
elapsed time and an ETA (no paths, file names or speaker ids). openSMILE's "Segment too short"
warning is suppressed; the number of voiced windows with any NaN feature is printed once instead.

Ctrl+C: workers are stopped, nothing is written, "interrupted: nothing written", exit code 130.
A failing or crashed worker: nothing is written, a one-line reason, exit code 1.

--limit-clips N: dry run on the first N train clips (by clip_id): full summary and timing, NEVER
writes a file; refused together with --force.
--benchmark N times the raw stage (VAD + eGeMAPS) on the first N train windows in clip_id order
(clean audio, this process) and prints milliseconds per window (median, p95). It writes nothing and
needs neither the population statistics nor the telephony chain.

Exit codes: 0 done; 1 the input was refused (split rows inconsistent with the table, no voiced
window, a feature with no finite value) or a worker failed; 2 a needed setting is null or invalid,
an input is missing, or the output is refused; 130 interrupted. Nothing is written unless 0.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import math
import multiprocessing
import os
import signal
import sys
import time
import warnings
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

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
PROGRESS_EVERY = 100  # clips between progress lines (task requirement)
CHUNK_CLIPS = PROGRESS_EVERY  # clips per work unit; fixed, so results never depend on the worker count
POLL_S = 1.0  # main-process wait slice, so Ctrl+C is handled promptly on every OS (no effect on results)
OPENSMILE_SHORT = "Segment too short"  # openSMILE UserWarning text, suppressed in the workers
INTERRUPTED = 130

Waveforms = Callable[[dict[str, Any]], np.ndarray]


class Refused(Exception):
    """Stop with an exit code and a message (no paths). Picklable, so workers can raise it."""

    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code = code

    def __reduce__(self) -> tuple[Any, ...]:
        return (Refused, (self.code, str(self)))


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--force", action="store_true", help="replace an existing population statistics file")
    ap.add_argument("--workers", type=int, default=None, metavar="N",
                    help="worker processes (default: min(train.yaml num_workers, CPU count))")
    ap.add_argument("--limit-clips", type=int, default=None, metavar="N",
                    help="dry run on the first N train clips; never writes a file")
    ap.add_argument("--benchmark", type=int, default=None, metavar="N",
                    help="time N clean train windows through the provider; writes nothing")
    ap.add_argument("--configs-dir", type=Path, default=None, help=argparse.SUPPRESS)
    return ap.parse_args(argv)


def _stderr_line(line: str) -> None:
    print(line, file=sys.stderr, flush=True)


def output_path(root: Path, value: str) -> Path:
    """The statistics file: must be a .json file directly in data/processed/ (else Refused)."""
    target = resolve_stats_path(value, root).resolve()
    if target.parent != (root / OUTPUT_DIR).resolve() or target.suffix != ".json":
        raise Refused(2, f"{STATS_PATH_KEY} must name a .json file directly in data/processed/; "
                         "this script writes nowhere else")
    return target


def default_workers(configs_dir: Path) -> int:
    """min(train.yaml num_workers, CPU count), at least 1."""
    path = configs_dir / "train.yaml"
    cfg = yaml.safe_load(path.read_text(encoding="utf-8")) if path.is_file() else None
    n = (cfg or {}).get("num_workers")
    if n is None:
        raise Refused(2, "train.yaml num_workers must be set (currently null), or pass --workers N")
    if isinstance(n, bool) or not isinstance(n, int) or n < 0:
        raise Refused(2, "train.yaml num_workers must be an integer >= 0")
    return max(1, min(n, os.cpu_count() or 1))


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


def clip_windows(row: dict[str, Any], waveforms: Waveforms, settings: FeatureSettings
                 ) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """(window, real-sample mask) for every window of ONE clip: CLEAN audio, pipeline windowing."""
    audio = np.asarray(waveforms(row), dtype=np.float32)
    if audio.ndim != 1 or audio.size == 0 or not np.all(np.isfinite(audio)):
        raise Refused(1, f"waveform of clip {row['clip_id']!r} must be finite, non-empty mono audio")
    specs = window_specs(audio.shape[0], settings.window_samples, settings.hop_samples, settings.sample_rate_hz)
    w, m = frame(audio, specs, settings.window_samples)
    for i in range(len(specs)):
        yield w[i], m[i]


# ============================================================================ per-chunk work (any process)
@dataclass(frozen=True)
class ChunkResult:
    """One chunk's accumulator: its voiced-window feature rows in clip / window order, and counts."""

    index: int
    n_clips: int
    n_windows: int
    n_nan: int  # voiced windows with at least one non-finite feature value
    names: tuple[str, ...] | None
    rows: np.ndarray  # (voiced windows, F) float64


_STATE: dict[str, Any] = {}  # per-process: the raw-stage provider and the waveform reader


def init_worker(settings: FeatureSettings, backend_factory: Callable[[], Any], waveforms: Waveforms,
                ignore_sigint: bool = True) -> None:
    """Set up one process. Workers ignore Ctrl+C: the main process stops them (no traceback noise)."""
    if ignore_sigint:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
    _STATE["raw"] = WindowFeatures(settings, backend_factory=backend_factory)  # openSMILE built lazily
    _STATE["waveforms"] = waveforms


def process_chunk(index: int, rows: list[dict[str, Any]]) -> ChunkResult:
    """Every window of every clip of one chunk, in order."""
    raw: WindowFeatures = _STATE["raw"]
    names: tuple[str, ...] | None = None
    values: list[list[float]] = []
    n_windows = n_nan = 0
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=OPENSMILE_SHORT, category=UserWarning)
        for row in rows:
            for w, m in clip_windows(row, _STATE["waveforms"], raw.settings):
                n_windows += 1
                feats, voiced = raw.named(w, m)
                if not voiced or feats is None:
                    continue
                if names is None:
                    names = tuple(feats)
                elif tuple(feats) != names:
                    raise Refused(1, "the feature backend returned a different feature list for another window")
                vec = [float(feats[k]) for k in names]
                n_nan += not all(math.isfinite(v) for v in vec)
                values.append(vec)
    f = len(names) if names is not None else 0
    return ChunkResult(index, len(rows), n_windows, n_nan, names,
                       np.asarray(values, dtype=np.float64).reshape(len(values), f))


# ============================================================================ main-process driver
def _fmt(seconds: float) -> str:
    s = int(round(seconds))
    return f"{s // 60}m{s % 60:02d}s" if s >= 60 else f"{s}s"


def _fmt_eta(seconds: float) -> str:
    return f"{math.ceil(seconds / 60)}m" if seconds >= 60 else f"{int(math.ceil(seconds))}s"


class Progress:
    """Running totals; one stderr line each time another PROGRESS_EVERY clips are done."""

    def __init__(self, total: int, err: Callable[[str], None]) -> None:
        self.total, self.err = total, err
        self.clips = self.windows = self.voiced = 0
        self.start = time.perf_counter()
        self.next_mark = PROGRESS_EVERY

    def update(self, r: ChunkResult) -> None:
        self.clips += r.n_clips
        self.windows += r.n_windows
        self.voiced += r.rows.shape[0]
        if self.clips >= self.next_mark or self.clips == self.total:
            self.next_mark = (self.clips // PROGRESS_EVERY + 1) * PROGRESS_EVERY
            el = time.perf_counter() - self.start
            eta = el / self.clips * (self.total - self.clips)
            self.err(f"clips {self.clips}/{self.total} | windows {self.windows} | voiced {self.voiced} | "
                     f"elapsed {_fmt(el)} | ETA {_fmt_eta(eta)}")


def _completed(futures: Iterable[cf.Future]) -> Iterator[cf.Future]:
    """Futures as they finish; waits in POLL_S slices so Ctrl+C reaches the main process."""
    pending = set(futures)
    while pending:
        done, pending = cf.wait(pending, timeout=POLL_S, return_when=cf.FIRST_COMPLETED)
        yield from done


def _stop(ex: cf.ProcessPoolExecutor) -> None:
    """Stop every worker now (Ctrl+C or a failure): cancel queued chunks, terminate running ones."""
    procs = list((getattr(ex, "_processes", None) or {}).values())
    ex.shutdown(wait=False, cancel_futures=True)
    for p in procs:
        if p.is_alive():
            p.terminate()
    for p in procs:
        p.join()


def collect(clips: pd.DataFrame, settings: FeatureSettings, backend_factory: Callable[[], Any],
            waveforms: Waveforms, workers: int, err: Callable[[str], None]) -> list[ChunkResult]:
    """Per-chunk results in CHUNK-INDEX order (never completion order)."""
    records = clips.to_dict("records")
    chunks = [records[i:i + CHUNK_CLIPS] for i in range(0, len(records), CHUNK_CLIPS)]
    progress = Progress(len(records), err)
    results: list[ChunkResult | None] = [None] * len(chunks)
    if workers == 1 or len(chunks) <= 1:
        init_worker(settings, backend_factory, waveforms, ignore_sigint=False)
        for i, chunk in enumerate(chunks):
            results[i] = process_chunk(i, chunk)
            progress.update(results[i])  # type: ignore[arg-type]
        return results  # type: ignore[return-value]
    ex = cf.ProcessPoolExecutor(max_workers=min(workers, len(chunks)),
                                mp_context=multiprocessing.get_context("spawn"),
                                initializer=init_worker, initargs=(settings, backend_factory, waveforms))
    try:
        futures = [ex.submit(process_chunk, i, chunk) for i, chunk in enumerate(chunks)]
        for fut in _completed(futures):
            r = fut.result()
            results[r.index] = r  # keyed by chunk index: the merge order never depends on timing
            progress.update(r)
    except BaseException:
        _stop(ex)
        raise
    ex.shutdown(wait=True)
    return results  # type: ignore[return-value]


def merge(results: Sequence[ChunkResult]) -> tuple[tuple[str, ...] | None, np.ndarray, int, int, int]:
    """(feature names, all voiced rows in chunk-index order, windows, NaN windows, clips)."""
    names: tuple[str, ...] | None = None
    for r in results:
        if r.names is None:
            continue
        if names is None:
            names = r.names
        elif r.names != names:
            raise Refused(1, "the feature backend returned a different feature list for another window")
    if names is None or not results:
        rows = np.zeros((0, 0))
    else:  # chunk-index order; a chunk with no voiced window contributes (0, F)
        rows = np.concatenate([r.rows.reshape(-1, len(names)) for r in results], axis=0)
    return (names, rows, sum(r.n_windows for r in results), sum(r.n_nan for r in results),
            sum(r.n_clips for r in results))


# ============================================================================ modes
def run_benchmark(n: int, clips: pd.DataFrame, waveforms: Waveforms, raw: WindowFeatures,
                  out: Callable[[str], None]) -> int:
    times, voiced = [], 0
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=OPENSMILE_SHORT, category=UserWarning)
        for row in clips.to_dict("records"):
            for w, m in clip_windows(row, waveforms, raw.settings):
                if len(times) == n:
                    break
                t0 = time.perf_counter()
                _, v = raw.named(w, m)
                times.append(time.perf_counter() - t0)
                voiced += v
            if len(times) == n:
                break
    if not times:
        raise Refused(1, "no train window to time")
    if len(times) < n:
        out(f"only {len(times)} train windows available (asked for {n})")
    ms = np.asarray(times) * 1000.0
    out(f"benchmark: {len(times)} clean train windows ({voiced} voiced); VAD + eGeMAPS only "
        "(audio loading and baselining not included); nothing written")
    out(f"ms per window: median {np.median(ms):.1f}, p95 {np.percentile(ms, 95):.1f}")
    return 0


def run_stats(target: Path | None, clips: pd.DataFrame, settings: FeatureSettings,
              backend_factory: Callable[[], Any], waveforms: Waveforms, workers: int,
              out: Callable[[str], None], err: Callable[[str], None]) -> int:
    t0 = time.perf_counter()
    try:
        results = collect(clips, settings, backend_factory, waveforms, workers, err)
    except (Refused, FeatureProviderError, KeyboardInterrupt):
        raise
    except BrokenProcessPool as exc:
        raise Refused(1, f"a worker process stopped unexpectedly ({exc}); nothing written") from exc
    except Exception as exc:  # any other failure inside a worker or a chunk
        raise Refused(1, f"a worker failed ({type(exc).__name__}: {exc}); nothing written") from exc
    names, values, n_windows, n_nan, n_clips = merge(results)
    elapsed = time.perf_counter() - t0
    if names is None:
        raise Refused(1, f"no voiced window among {n_windows} train windows; nothing written")
    try:
        stats = PopulationStats.compute(values, names, split=TRAIN)
    except PopulationStatsError as exc:
        raise Refused(1, f"population statistics refused: {exc}") from exc
    low = [k for k, s in zip(names, stats.std) if s < _STD_EPS]
    out(f"windows read: {n_windows}; voiced windows used: {values.shape[0]}; "
        f"not voiced or no usable audio: {n_windows - values.shape[0]}")
    out(f"windows with NaN features: {n_nan}")
    out(f"features: {len(names)} (eGeMAPS v02 functionals + derived proxies)")
    out(f"features with std below the baselining divisor floor ({_STD_EPS:g}): "
        + (", ".join(low) if low else "none"))
    out(f"time: {_fmt(elapsed)} for {n_clips} clips with {workers} worker(s)")
    if target is None:
        out("dry run (--limit-clips): nothing written")
        return 0
    stats.save(target)
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    out(f"population statistics written (split {stats.split}, {stats.n_frames} windows), sha256 {digest}")
    return 0


def main(argv: Sequence[str] | None = None, out: Callable[[str], None] = print, root: Path = ROOT,
         waveforms: Waveforms | None = None, backend_factory: Callable[[], Any] = opensmile_backend,
         err: Callable[[str], None] = _stderr_line) -> int:
    """Compute and write the statistics (or dry-run / time them). ``root``, ``waveforms``,
    ``backend_factory`` and ``err`` are parameters only so tests can use a temp folder and fakes.
    ``waveforms`` and ``backend_factory`` must be picklable when more than one worker is used."""
    args = parse_args(argv)
    root = Path(root)
    try:
        for flag, value in (("--benchmark", args.benchmark), ("--limit-clips", args.limit_clips),
                            ("--workers", args.workers)):
            if value is not None and value < 1:
                raise Refused(2, f"{flag} N needs a positive N")
        if args.limit_clips is not None and args.force:
            raise Refused(2, "--limit-clips is a dry run and never writes: it cannot be combined with --force")
        if args.limit_clips is not None and args.benchmark is not None:
            raise Refused(2, "use either --limit-clips or --benchmark")
        configs_dir = args.configs_dir or root / "configs"
        cfgs = read_configs(configs_dir)
        writes = args.benchmark is None and args.limit_clips is None
        keys = dict(FEATURE_KEYS)
        if writes:
            keys[STATS_PATH_KEY] = ("model", ("baselining", "population_stats_path"))
        nulls = null_keys(cfgs, keys)
        if nulls:
            raise Refused(2, f"{', '.join(nulls)} must be set (currently null)")
        try:
            settings = FeatureSettings.from_configs(**cfgs)
        except FeatureConfigError as exc:
            raise Refused(2, str(exc)) from exc
        workers = 1
        if args.benchmark is None:
            workers = args.workers if args.workers is not None else default_workers(configs_dir)
        target = None
        if writes:
            target = output_path(root, str(cfgs["model"]["baselining"]["population_stats_path"]))
            if target.exists() and not args.force:
                raise Refused(2, "the population statistics file already exists; pass --force to replace it")
        clips, used, held_out = train_clips(root, cfgs["data"])
        if args.limit_clips is not None:
            clips = clips.iloc[:args.limit_clips].reset_index(drop=True)
        out(f"train split only: datasets {', '.join(used)}"
            + (f"; held out as cross-corpus (not read): {', '.join(held_out)}" if held_out else ""))
        out(f"train clips: {len(clips)}, speakers: {clips['speaker_id'].nunique()}"
            + (f" (dry run: first {args.limit_clips} by clip_id)" if args.limit_clips is not None else ""))
        if waveforms is None:
            try:
                waveforms = RawAudioProvider(cfgs["data"], settings.sample_rate_hz)
            except PipelineConfigError as exc:
                raise Refused(2, str(exc)) from exc
        if args.benchmark is not None:
            raw = WindowFeatures(settings, backend_factory=backend_factory)
            return run_benchmark(args.benchmark, clips, waveforms, raw, out)
        return run_stats(target, clips, settings, backend_factory, waveforms, workers, out, err)
    except KeyboardInterrupt:
        out("interrupted: nothing written")
        return INTERRUPTED
    except Refused as exc:
        out(f"refused: {exc}")
        return exc.code
    except FeatureProviderError as exc:
        out(f"refused: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
