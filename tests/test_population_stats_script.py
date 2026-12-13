"""scripts/compute_population_stats.py: parallel workers, progress, interrupts, dry run.

SYNTHETIC data only, in temporary folders: fake configs (TEST VALUES ONLY), fake split CSVs, a fake
metadata table, synthetic tones and a fake openSMILE backend. Nothing under data/ is read.

Worker processes use "spawn": they import this module and the script by name, so every fake
passed to the script (waveform reader, backend factory) is a top-level, picklable object.

Fake data: 250 train clips (25 speakers x 10), sorted by clip_id -> chunks of 100: [0-99], [100-199],
[200-249]. Clip j: amplitude 0 (digital silence, not voiced) when j % 17 == 0, else 0.03 + 0.002*(j % 100);
3 s long, or 4.5 s (3 windows, the last one padded) when j % 3 == 0. The fake backend returns NaN
jitter (and warns like openSMILE) when the RMS of the analysed samples is >= 0.12.
"""

from __future__ import annotations

import builtins
import hashlib
import importlib
import io
import math
import multiprocessing
import os
import re
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
S = importlib.import_module("compute_population_stats")

from vaani.features.baseline import PopulationStats  # noqa: E402
from vaani.features.egemaps import EGEMAPS_COLUMNS, N_FEATURES  # noqa: E402
from vaani.training.feature_provider import FeatureSettings, WindowFeatures  # noqa: E402
from vaani.training.pipeline import frame, window_specs  # noqa: E402

SR = 16000
FILLER = tuple(f"fake_functional_{i:02d}" for i in range(N_FEATURES - len(EGEMAPS_COLUMNS)))
NAMES88 = tuple(EGEMAPS_COLUMNS.values()) + FILLER
SHORT_WARNING = "Segment too short, filling with NaN."
N_TRAIN = 250
TRAIN = [f"cremad:{2000 + j // 10}_{j % 10:02d}" for j in range(N_TRAIN)]  # already in clip_id order
STALL_S = 90  # test-only: seconds a "stalled" fake worker sleeps
OTHER = {"cremad:2100_00": "val", "cremad:2101_00": "val", "cremad:2102_00": "test", "cremad:2103_00": "test"}


def plan(clip_id: str) -> tuple[float, float]:
    """(amplitude, seconds) of a fake clip."""
    if clip_id in OTHER:
        return 0.5, 3.0
    j = TRAIN.index(clip_id)
    amp = 0.0 if j % 17 == 0 else 0.03 + 0.002 * (j % 100)
    return amp, (4.5 if j % 3 == 0 else 3.0)


def fake_backend_factory() -> tuple[Callable[[np.ndarray, int], dict[str, float]], list[str]]:
    def run(x: np.ndarray, sr: int) -> dict[str, float]:
        x64 = np.asarray(x, dtype=np.float64)
        rms = math.sqrt(float(np.mean(x64 * x64)))
        out = {n: rms * (i + 1) for i, n in enumerate(NAMES88)}
        out[EGEMAPS_COLUMNS["loudness"]] = rms
        out[EGEMAPS_COLUMNS["voiced_segments_per_sec"]] = 2.0 + rms
        out[EGEMAPS_COLUMNS["mean_voiced_segment_s"]] = 0.25
        if rms >= 0.12:  # behave like openSMILE on a too-short segment: warn and give NaN
            warnings.warn(UserWarning(SHORT_WARNING))
            out[EGEMAPS_COLUMNS["jitter"]] = math.nan
        return out

    return run, list(NAMES88)


class Waves:
    """Synthetic tones per clip. Optional test hooks (all picklable):
    gate_dir: chunk 0's first clip waits until chunk 1's last clip has been read (forces chunk 0 to
    finish AFTER chunk 1 when there are >= 2 workers); fail_at / fail_kind: raise or crash at a clip."""

    def __init__(self, gate_dir: str | None = None, fail_at: str | None = None, fail_kind: str = "raise",
                 stall_at: str | None = None) -> None:
        self.gate_dir, self.fail_at, self.fail_kind, self.stall_at = gate_dir, fail_at, fail_kind, stall_at

    def __call__(self, row: dict[str, Any]) -> np.ndarray:
        cid = row["clip_id"]
        if cid == self.stall_at:
            time.sleep(STALL_S)  # a worker busy for a long time (only a terminate stops it early)
        if self.gate_dir is not None:
            marker = Path(self.gate_dir) / "chunk1_read"
            if cid == TRAIN[199]:
                marker.write_text("x", encoding="utf-8")
            if cid == TRAIN[0]:
                deadline = time.monotonic() + 120  # test safety net only
                while not marker.exists() and time.monotonic() < deadline:
                    time.sleep(0.05)
        if cid == self.fail_at:
            if self.fail_kind == "raise":
                raise RuntimeError("fake reader failure")
            if self.fail_kind == "interrupt":
                raise KeyboardInterrupt
            os._exit(3)  # hard crash of a worker process
        amp, sec = plan(cid)
        n = int(sec * SR)
        return (amp * np.sin(2 * np.pi * 200.0 * np.arange(n) / SR)).astype(np.float32)


def configs() -> dict[str, dict[str, Any]]:
    """TEST VALUES ONLY (not the human's values)."""
    return {
        "model": {"window": {"length_s": 3, "hop_s": 1},
                  "egemaps": {"feature_set": "eGeMAPSv02", "feature_level": "functionals"},
                  "baselining": {"population_stats_path": "data/processed/pop_test.json"}},
        "data": {"audio": {"sample_rate_hz": SR}, "paths": {"raw_dir": "data/raw"},
                 "datasets": {"crema_d": {"enabled": True, "root": "CREMA-D"}, "ravdess": {"enabled": None}}},
        "streaming": {"vad": {"method": "energy", "frame_s": 0.02, "threshold_dbfs": -40.0,
                              "min_voiced_fraction": 0.5}},
        "train": {"num_workers": 2},
    }


def fake_repo(tmp_path: Path, name: str = "repo") -> Path:
    root = tmp_path / name
    (root / "configs").mkdir(parents=True)
    for n, cfg in configs().items():
        (root / "configs" / f"{n}.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    splits = root / "data" / "splits"
    splits.mkdir(parents=True)
    spk = lambda c: c.split("_")[0]  # noqa: E731
    pd.DataFrame([(c, spk(c)) for c in TRAIN], columns=["clip_id", "speaker_id"]).to_csv(
        splits / "train_crema_d.csv", index=False)
    for part in ("val", "test"):
        pd.DataFrame([(c, spk(c)) for c, p in OTHER.items() if p == part], columns=["clip_id", "speaker_id"]).to_csv(
            splits / f"{part}_crema_d.csv", index=False)
    pd.DataFrame({"clip_id": ["cremad:9999_00"], "reason": ["fake"]}).to_csv(splits / "excluded.csv", index=False)
    (root / "data" / "processed").mkdir(parents=True)
    pd.DataFrame([{"clip_id": c, "path": f"AudioWAV/{c.split(':')[1]}.wav", "dataset": "crema_d",
                   "speaker_id": spk(c)} for c in TRAIN + list(OTHER)]).to_csv(
        root / "data" / "processed" / "metadata_labelled.csv", index=False)
    return root


def run(root: Path, *args: str, waves: Waves | None = None) -> tuple[int, list[str], list[str]]:
    out: list[str] = []
    err: list[str] = []
    code = S.main(list(args), out=out.append, root=root, waveforms=waves or Waves(),
                  backend_factory=fake_backend_factory, err=err.append)
    return code, out, err


def target(root: Path) -> Path:
    return root / "data" / "processed" / "pop_test.json"


def files(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("*") if p.is_file())


def reference_stats(root: Path) -> tuple[bytes, int, int]:
    """The OLD single-process computation, written out step by step with the same public pieces:
    clips in clip_id order -> pipeline windows -> raw provider -> voiced rows -> PopulationStats.compute."""
    c = configs()
    settings = FeatureSettings.from_configs(model=c["model"], data=c["data"], streaming=c["streaming"])
    raw = WindowFeatures(settings, backend_factory=fake_backend_factory)
    waves, values, names, n_nan = Waves(), [], None, 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for cid in sorted(TRAIN):
            audio = waves({"clip_id": cid})
            specs = window_specs(audio.size, settings.window_samples, settings.hop_samples, SR)
            w, m = frame(audio, specs, settings.window_samples)
            for i in range(len(specs)):
                feats, voiced = raw.named(w[i], m[i])
                if voiced and feats is not None:
                    names = names or tuple(feats)
                    values.append([float(feats[k]) for k in names])
                    n_nan += not np.all(np.isfinite(values[-1]))
    p = PopulationStats.compute(np.asarray(values), names, split="train").save(root / "reference.json")
    data = p.read_bytes()
    p.unlink()
    return data, len(values), n_nan


# ============================================================================ identical for any worker count
def test_json_bytes_identical_for_1_2_and_3_workers_and_equal_to_the_old_computation(tmp_path: Path) -> None:
    root = fake_repo(tmp_path)
    ref, n_voiced, n_nan = reference_stats(tmp_path)
    blobs = {}
    for workers in (1, 2, 3):
        gate = tmp_path / f"gate{workers}"
        gate.mkdir()
        waves = Waves(str(gate)) if workers > 1 else Waves()  # chunk 0 finishes LAST with >= 2 workers
        code, out, _ = run(root, "--workers", str(workers), "--force", waves=waves)
        assert code == 0, out
        blobs[workers] = target(root).read_bytes()
        sha = [ln for ln in out if "sha256" in ln][0].split()[-1]
        assert sha == hashlib.sha256(blobs[workers]).hexdigest()
        assert f"windows with NaN features: {n_nan}" in out and n_nan > 0
    assert blobs[1] == blobs[2] == blobs[3] == ref
    assert PopulationStats.load(target(root)).n_frames == n_voiced


def test_merge_uses_chunk_index_order_not_completion_order(tmp_path: Path) -> None:
    root = fake_repo(tmp_path)
    c = configs()
    settings = FeatureSettings.from_configs(model=c["model"], data=c["data"], streaming=c["streaming"])
    clips, _, _ = S.train_clips(root, c["data"])
    gate = tmp_path / "gate"
    gate.mkdir()
    one = S.merge(S.collect(clips, settings, fake_backend_factory, Waves(), 1, lambda s: None))
    two = S.merge(S.collect(clips, settings, fake_backend_factory, Waves(str(gate)), 2, lambda s: None))
    assert one[0] == two[0] and one[2:] == two[2:]
    assert np.array_equal(one[1], two[1], equal_nan=True)  # same rows, same order


# ============================================================================ progress
PROGRESS = re.compile(r"^clips (\d+)/(\d+) \| windows (\d+) \| voiced (\d+) \| elapsed (\S+) \| ETA (\S+)$")


@pytest.mark.parametrize("workers", [1, 2])
def test_progress_lines_every_100_clips_monotone_and_without_ids(tmp_path: Path, workers: int) -> None:
    root = fake_repo(tmp_path)
    code, out, err = run(root, "--workers", str(workers))
    assert code == 0, out
    parsed = [PROGRESS.match(ln) for ln in err]
    assert err and all(parsed), err
    nums = [tuple(int(m.group(k)) for k in (1, 2, 3, 4)) for m in parsed]  # type: ignore[union-attr]
    clips = [n[0] for n in nums]
    assert all(n[1] == N_TRAIN for n in nums) and clips[-1] == N_TRAIN
    if workers == 1:
        assert clips == [100, 200, 250]  # chunks finish in order
    else:  # chunks finish in any order: a line each time a multiple of 100 (or the total) is passed
        marks = [0] + clips
        assert all(b // 100 > a // 100 or b == N_TRAIN for a, b in zip(marks, marks[1:]))
    for a, b in zip(nums, nums[1:]):
        assert b[0] > a[0] and b[2] >= a[2] and b[3] >= a[3]
    text = "\n".join(err)
    assert str(tmp_path) not in text and "\\" not in text and "cremad" not in text and ".wav" not in text
    assert ".csv" not in text and ".json" not in text


def test_time_formats() -> None:
    assert (S._fmt(5), S._fmt(190), S._fmt_eta(30.2), S._fmt_eta(780), S._fmt_eta(781)) == \
        ("5s", "3m10s", "31s", "13m", "14m")


# ============================================================================ dry run
def test_limit_clips_dry_run_writes_nothing(tmp_path: Path) -> None:
    root = fake_repo(tmp_path)
    before = files(root)
    code, out, err = run(root, "--limit-clips", "120", "--workers", "2")
    assert code == 0, out
    assert files(root) == before
    assert "train clips: 120, speakers: 12 (dry run: first 120 by clip_id)" in out
    assert out[-1] == "dry run (--limit-clips): nothing written"
    assert any(ln.startswith("windows read: ") for ln in out) and any(ln.startswith("time: ") for ln in out)
    assert PROGRESS.match(err[-1]).group(1) == "120"  # type: ignore[union-attr]


def test_limit_clips_refuses_force_and_keeps_an_existing_file(tmp_path: Path) -> None:
    root = fake_repo(tmp_path)
    code, out, _ = run(root, "--limit-clips", "10", "--force")
    assert code == 2 and "--force" in out[-1] and not target(root).exists()
    target(root).write_text("old", encoding="utf-8")
    code, out, _ = run(root, "--limit-clips", "10")
    assert code == 0 and target(root).read_text(encoding="utf-8") == "old"


# ============================================================================ interrupts and crashes
def test_keyboard_interrupt_in_process_writes_nothing(tmp_path: Path) -> None:
    root = fake_repo(tmp_path)
    before = files(root)
    code, out, _ = run(root, "--workers", "1", waves=Waves(fail_at=TRAIN[150], fail_kind="interrupt"))
    assert code == 130 and out[-1] == "interrupted: nothing written"
    assert files(root) == before


def test_keyboard_interrupt_with_workers_stops_them_and_writes_nothing(tmp_path: Path,
                                                                     monkeypatch: pytest.MonkeyPatch) -> None:
    root = fake_repo(tmp_path)
    before = files(root)
    real = S._completed

    def interrupt_after_first(futures: Any) -> Any:  # Ctrl+C arrives after the first finished chunk
        it = real(futures)
        yield next(it)
        raise KeyboardInterrupt

    monkeypatch.setattr(S, "_completed", interrupt_after_first)
    t0 = time.monotonic()
    code, out, _ = run(root, "--workers", "2", waves=Waves(stall_at=TRAIN[150]))  # chunk 1's worker is busy
    assert code == 130 and out[-1] == "interrupted: nothing written"
    assert time.monotonic() - t0 < STALL_S / 2  # the busy worker was terminated, not waited for
    assert files(root) == before
    assert multiprocessing.active_children() == []  # every worker stopped


@pytest.mark.parametrize("workers,kind,expect", [
    (1, "raise", "a worker failed (RuntimeError: fake reader failure)"),
    (2, "raise", "a worker failed (RuntimeError: fake reader failure)"),
    (2, "exit", "a worker process stopped unexpectedly"),
])
def test_worker_failure_writes_nothing_and_exits_1(tmp_path: Path, workers: int, kind: str, expect: str) -> None:
    root = fake_repo(tmp_path)
    before = files(root)
    code, out, _ = run(root, "--workers", str(workers), waves=Waves(fail_at=TRAIN[130], fail_kind=kind))
    assert code == 1 and expect in out[-1] and out[-1].endswith("nothing written")
    assert files(root) == before
    assert multiprocessing.active_children() == []


# ============================================================================ warnings
def test_opensmile_short_segment_warning_is_suppressed_and_counted(tmp_path: Path) -> None:
    root = fake_repo(tmp_path)
    _, _, n_nan = reference_stats(tmp_path)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        code, out, _ = run(root, "--workers", "1")
    assert code == 0
    assert not [w for w in caught if SHORT_WARNING in str(w.message)]
    assert out.count(f"windows with NaN features: {n_nan}") == 1 and n_nan > 0


def test_worker_processes_print_no_warning(tmp_path: Path, capfd: pytest.CaptureFixture[str]) -> None:
    root = fake_repo(tmp_path)
    code, _, _ = run(root, "--workers", "2")
    captured = capfd.readouterr()
    assert code == 0 and SHORT_WARNING not in captured.err and SHORT_WARNING not in captured.out


# ============================================================================ train only, with workers
def test_train_only_spy_with_workers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = fake_repo(tmp_path)
    seen: list[str] = []
    real_open = builtins.open

    def spy(file: Any, *a: Any, **k: Any) -> Any:
        seen.append(str(file))
        return real_open(file, *a, **k)

    monkeypatch.setattr(builtins, "open", spy)
    monkeypatch.setattr(io, "open", spy)
    code, out, _ = run(root, "--workers", "2")
    assert code == 0, out
    names = [Path(p).name for p in seen]
    assert "train_crema_d.csv" in names
    assert not [n for n in names if n.startswith(("val_", "test_", "crosscorpus_", "excluded"))], names


# ============================================================================ options
@pytest.mark.parametrize("args,match", [(("--workers", "0"), "--workers N needs a positive N"),
                                        (("--limit-clips", "0"), "--limit-clips N needs a positive N"),
                                        (("--limit-clips", "5", "--benchmark", "5"), "either")])
def test_bad_options_exit_2(tmp_path: Path, args: tuple[str, ...], match: str) -> None:
    code, out, _ = run(fake_repo(tmp_path), *args)
    assert code == 2 and match in out[-1]


def test_default_workers_from_train_yaml(tmp_path: Path) -> None:
    root = fake_repo(tmp_path)
    assert S.default_workers(root / "configs") == max(1, min(2, os.cpu_count() or 1))
    (root / "configs" / "train.yaml").write_text(yaml.safe_dump({"num_workers": None}), encoding="utf-8")
    code, out, _ = run(root)
    assert code == 2 and "train.yaml num_workers must be set" in out[-1]
    code, out, _ = run(root, "--workers", "1")  # an explicit --workers does not need the key
    assert code == 0, out


def test_benchmark_still_needs_no_statistics_or_train_yaml(tmp_path: Path) -> None:
    root = fake_repo(tmp_path)
    (root / "configs" / "train.yaml").unlink()
    cfg = yaml.safe_load((root / "configs" / "model.yaml").read_text(encoding="utf-8"))
    cfg["baselining"]["population_stats_path"] = None
    (root / "configs" / "model.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    before = files(root)
    code, out, _ = run(root, "--benchmark", "5")
    assert code == 0, out
    assert out[-1].startswith("ms per window: median ") and files(root) == before
