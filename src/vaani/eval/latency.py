"""Streaming latency harness (metric M7, prompt P5.4). Inference only; nothing training-only.

What one sample is
------------------
The COMPUTE time of one engine update on the real code path
(``vaani.streaming.engine.StreamingEngine``): from the moment a full window is available in
the ring buffer to the moment the FSM decision, its action and the reason codes are
returned and the audit entry is recorded (VAD, audio-quality checks, features, baselining,
model, smoothing, turn aggregation, FSM, reason codes, audit log, baseline freeze glue).
It is ``EngineUpdate.latency_s``, measured by the engine itself with ``time.perf_counter``.
It EXCLUDES the time spent waiting for audio to arrive: the harness feeds audio as fast
as possible (exactly one hop per ``push``, no sleeping). The engine does not expose
per-stage timings, so only the total is recorded (``per_stage_ms`` is null).

Protocol
--------
``warmup_updates`` updates are run first and EXCLUDED; then exactly ``measured_updates``
updates are measured (both from configs/eval.yaml ``latency``). The audio clip (>= 10 s)
is looped as needed. One engine = one long call.

Statistics
----------
Percentile method: NEAREST-RANK. For n sorted values v_1 <= ... <= v_n, the p-th
percentile (0 < p <= 100) is v_k with k = ceil(p * n / 100) (computed exactly). Reported
in milliseconds: p50, p95, p99, max, mean, over ALL measured updates and over the VOICED
ones only (voiced = the update ran the full pipeline and was scored). A value "meets" the
target only if it is STRICTLY below ``target_ms``. ``target_met`` is true only if p95 meets
the target over all measured updates AND over the voiced ones (silent updates skip the
model and are cheap, so the all-updates figure alone could flatter the system).

Refusals
--------
- Fewer than ``min_voiced_fraction`` of measured updates voiced -> no result.
- A placeholder model (anything but a ``TorchFusionAdapter`` loaded from a weights file) is
  marked ``"placeholder": true`` and :func:`write_result` refuses to write it.
- Output only to a ``.json`` file under ``results/``; no overwrite unless asked. No audio,
  no file paths (only the model's weight file NAMES) are stored.
"""

from __future__ import annotations

import importlib.metadata
import json
import math
import os
import platform
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from vaani.streaming.engine import EngineUpdate, StreamingEngine

RESULT_FORMAT = "vaani-latency-v1"
PERCENTILE_METHOD = "nearest-rank"
PERCENTILES: tuple[int, ...] = (50, 95, 99)
MIN_AUDIO_S = 10.0  # P5.4 prompt: a speech clip of at least 10 s
TIMING_DEFINITION = (
    "compute time per engine update, from full window available to FSM decision + action + reason codes "
    "returned and audit entry recorded (time.perf_counter inside the engine); excludes waiting for audio"
)

REQUIRED_FIELDS: tuple[str, ...] = (
    "format", "placeholder", "measured_at_utc", "commit", "power_plan_note", "timing_definition",
    "percentile_method", "per_stage_ms", "target_ms", "target_met", "all_updates", "voiced_updates",
    "counts", "voiced_fraction", "min_voiced_fraction", "model", "audio", "window", "runtime",
)
STAT_FIELDS: tuple[str, ...] = ("n", "p50_ms", "p95_ms", "p99_ms", "max_ms", "mean_ms", "met_p50", "met_p95")


class LatencyConfigError(ValueError):
    """configs/eval.yaml `latency` is incomplete or invalid."""


class LatencyResultError(RuntimeError):
    """A result cannot be produced or written."""


class InsufficientVoicedError(LatencyResultError):
    """Too few measured updates ran the full pipeline."""


class PlaceholderResultError(LatencyResultError):
    """The model is a placeholder: the result must not be written as a result."""


def _is_real(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _is_int(v: Any, lo: int) -> bool:
    return isinstance(v, int) and not isinstance(v, bool) and v >= lo


# ============================================================================ config
@dataclass(frozen=True)
class LatencyConfig:
    """Harness settings (configs/eval.yaml ``latency``)."""

    target_ms: float
    warmup_updates: int
    measured_updates: int
    min_voiced_fraction: float
    torch_num_threads: int | None = None

    def __post_init__(self) -> None:
        if not _is_real(self.target_ms) or self.target_ms <= 0:
            raise LatencyConfigError("latency.target_ms must be a positive number")
        if not _is_int(self.warmup_updates, 0):
            raise LatencyConfigError("latency.warmup_updates must be an integer >= 0")
        if not _is_int(self.measured_updates, 1):
            raise LatencyConfigError("latency.measured_updates must be an integer >= 1")
        if not _is_real(self.min_voiced_fraction) or not 0 < self.min_voiced_fraction <= 1:
            raise LatencyConfigError("latency.min_voiced_fraction must be in (0, 1]")
        if self.torch_num_threads is not None and not _is_int(self.torch_num_threads, 1):
            raise LatencyConfigError("latency.torch_num_threads must be null or an integer >= 1")

    @classmethod
    def from_eval_yaml(cls, cfg: Mapping[str, Any]) -> LatencyConfig:
        """Build from parsed configs/eval.yaml. Null required values raise an error."""
        lat = cfg.get("latency") or {}
        keys = ("target_ms", "warmup_updates", "measured_updates", "min_voiced_fraction")
        missing = [f"latency.{k}" for k in keys if lat.get(k) is None]
        if missing:
            raise LatencyConfigError(f"eval.yaml: {', '.join(missing)} must be set (currently null)")
        return cls(**{k: lat[k] for k in keys}, torch_num_threads=lat.get("torch_num_threads"))


# ============================================================================ statistics
def percentile_nearest_rank(values: Sequence[float], p: float) -> float:
    """Nearest-rank percentile: sorted value number ceil(p * n / 100) (1-based), 0 < p <= 100."""
    if len(values) == 0:
        raise ValueError("no values")
    if not _is_real(p) or not 0 < p <= 100:
        raise ValueError("p must be in (0, 100]")
    ordered = sorted(float(v) for v in values)
    rank = math.ceil(Fraction(str(p)) * len(ordered) / 100)  # exact: no float rounding in the rank
    return ordered[rank - 1]


def summarize_ms(latencies_s: Sequence[float], target_ms: float) -> dict[str, Any]:
    """p50/p95/p99/max/mean in ms and the strict-below-target checks (None fields if empty)."""
    n = len(latencies_s)
    if n == 0:
        return {k: (0 if k == "n" else None) for k in STAT_FIELDS}
    ms = [float(v) * 1000.0 for v in latencies_s]
    out: dict[str, Any] = {"n": n}
    for p in PERCENTILES:
        out[f"p{p}_ms"] = percentile_nearest_rank(ms, p)
    out["max_ms"] = max(ms)
    out["mean_ms"] = math.fsum(ms) / n
    out["met_p50"] = out["p50_ms"] < target_ms
    out["met_p95"] = out["p95_ms"] < target_ms
    return out


# ============================================================================ model / runtime info
@dataclass(frozen=True)
class ModelInfo:
    """What was timed. ``file_names`` are base names only, never paths."""

    kind: str
    precision: str | None
    file_names: tuple[str, ...]
    placeholder: bool


def describe_model(model: Any, weight_files: Sequence[str | Path] = ()) -> ModelInfo:
    """Type, precision and weight-file names of the model behind the engine.

    Anything other than a ``TorchFusionAdapter`` with weight files is a PLACEHOLDER
    (fake models, random-init weights, the unbuilt ONNX adapter).
    """
    from vaani.streaming.torch_adapter import TorchFusionAdapter  # lazy: torch only when needed

    names = tuple(Path(f).name for f in weight_files)
    precision: str | None = getattr(model, "precision", None)
    real = isinstance(model, TorchFusionAdapter) and len(names) > 0
    if isinstance(model, TorchFusionAdapter):
        precision = str(next(model.fusion.parameters()).dtype).replace("torch.", "")
    return ModelInfo(kind=type(model).__name__, precision=precision, file_names=names, placeholder=not real)


def _version(dist: str) -> str | None:
    try:
        return importlib.metadata.version(dist)
    except importlib.metadata.PackageNotFoundError:
        return None


def runtime_info(model: Any = None) -> dict[str, Any]:
    """Machine and library facts recorded with the result (nothing personal, no paths)."""
    torch_threads = interop = None
    if "torch" in sys.modules:
        torch = sys.modules["torch"]
        torch_threads, interop = int(torch.get_num_threads()), int(torch.get_num_interop_threads())
    return {
        "cpu_model": platform.processor(),
        "logical_cores": os.cpu_count(),
        "os": platform.platform(),
        "python_version": platform.python_version(),
        "torch_version": _version("torch"),
        "onnxruntime_version": _version("onnxruntime"),
        "torch_num_threads": torch_threads,
        "torch_num_interop_threads": interop,
        "onnxruntime_intra_op_threads": getattr(model, "onnx_intra_op_threads", None),  # ONNX adapter not built
    }


# ============================================================================ collection
@dataclass(frozen=True)
class MeasuredRun:
    """The measured updates (warm-up already dropped)."""

    updates: tuple[EngineUpdate, ...]
    n_warmup: int = field(default=0)

    @property
    def latencies_s(self) -> list[float]:
        return [u.latency_s for u in self.updates]


def _looped(x: np.ndarray, start: int, n: int) -> np.ndarray:
    return np.take(x, np.arange(start, start + n) % x.size)


def collect_updates(
    engine: StreamingEngine,
    borrower: np.ndarray,
    agent: np.ndarray | None,
    warmup_updates: int,
    measured_updates: int,
) -> MeasuredRun:
    """Feed looped audio through ``engine`` (one hop per push, no sleeping) and keep the measured updates.

    The first push is one full window (-> the first update); every later push is exactly
    one hop (-> exactly one update). Updates 0 .. warmup-1 are dropped; the next
    ``measured_updates`` are returned.
    """
    b = np.asarray(borrower, dtype=np.float32)
    a = None if agent is None else np.asarray(agent, dtype=np.float32)
    if b.ndim != 1 or b.size == 0 or (a is not None and a.shape != b.shape):
        raise ValueError("borrower must be non-empty 1-D and agent (if given) the same shape")
    w, h = engine.config.window_samples, engine.config.hop_samples
    total = warmup_updates + measured_updates
    updates: list[EngineUpdate] = []
    pos = 0
    while len(updates) < total:
        n = w if pos == 0 else h
        got = engine.push(_looped(b, pos, n), None if a is None else _looped(a, pos, n))
        pos += n
        if len(got) != 1:
            raise LatencyResultError(f"expected exactly one update per push, got {len(got)}")
        updates.extend(got)
    return MeasuredRun(updates=tuple(updates[warmup_updates:]), n_warmup=warmup_updates)


# ============================================================================ result
def build_result(
    run: MeasuredRun,
    cfg: LatencyConfig,
    *,
    model: ModelInfo,
    audio_duration_s: float,
    sample_rate_hz: int,
    window_s: float,
    hop_s: float,
    runtime: Mapping[str, Any],
) -> dict[str, Any]:
    """The JSON-ready result. Raises InsufficientVoicedError below ``min_voiced_fraction``."""
    ups = run.updates
    if len(ups) != cfg.measured_updates:
        raise LatencyResultError(f"measured {len(ups)} updates, config says {cfg.measured_updates}")
    voiced = [u for u in ups if u.scored]
    frac = len(voiced) / len(ups)
    if frac < cfg.min_voiced_fraction:
        raise InsufficientVoicedError(
            f"only {len(voiced)}/{len(ups)} measured updates were voiced ({frac:.3f} < {cfg.min_voiced_fraction}); "
            "use a clip with more speech"
        )
    all_stats = summarize_ms([u.latency_s for u in ups], cfg.target_ms)
    voiced_stats = summarize_ms([u.latency_s for u in voiced], cfg.target_ms)
    return {
        "format": RESULT_FORMAT,
        "placeholder": bool(model.placeholder),
        "measured_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "commit": "",            # filled by a human (no git from tooling)
        "power_plan_note": "",   # filled by a human: plugged in? performance mode?
        "timing_definition": TIMING_DEFINITION,
        "percentile_method": PERCENTILE_METHOD,
        "per_stage_ms": None,    # the engine exposes the total per update only
        "target_ms": cfg.target_ms,
        "target_met": bool(all_stats["met_p95"] and voiced_stats["met_p95"]),
        "all_updates": all_stats,
        "voiced_updates": voiced_stats,
        "counts": {
            "warmup_updates": run.n_warmup,
            "measured_updates": len(ups),
            "voiced": len(voiced),
            "silent": sum(u.failure == "silence" for u in ups),
            "other_unscored": sum((not u.scored) and u.failure != "silence" for u in ups),
            "safe_branch": sum(bool(u.decision.safe_branch) for u in ups),
        },
        "voiced_fraction": frac,
        "min_voiced_fraction": cfg.min_voiced_fraction,
        "model": {"kind": model.kind, "precision": model.precision, "file_names": list(model.file_names)},
        "audio": {"duration_s": float(audio_duration_s), "sample_rate_hz": int(sample_rate_hz), "looped": True},
        "window": {"window_s": window_s, "hop_s": hop_s},
        "runtime": dict(runtime),
    }


def check_output_path(path: str | Path, results_dir: str | Path, overwrite: bool) -> Path:
    """Resolve ``path``; refuse anything that is not a .json file under ``results_dir`` or would overwrite."""
    p = Path(path).resolve()
    root = Path(results_dir).resolve()
    if p == root or not p.is_relative_to(root):
        raise LatencyResultError(f"output must be inside {root.name}/ (got a path outside it)")
    if p.suffix != ".json":
        raise LatencyResultError("output must be a .json file")
    if p.exists() and not overwrite:
        raise LatencyResultError(f"{p.name} exists; pass --overwrite to replace it")
    return p


def write_result(result: Mapping[str, Any], path: str | Path, results_dir: str | Path,
                 overwrite: bool = False) -> Path:
    """Write the result JSON. Refuses placeholders, incomplete results, bad paths and overwrites."""
    if result.get("placeholder") is not False:
        raise PlaceholderResultError("placeholder model: this is not a result and will not be written")
    missing = [k for k in REQUIRED_FIELDS if k not in result]
    if missing:
        raise LatencyResultError(f"result is missing fields {missing}")
    p = check_output_path(path, results_dir, overwrite)
    text = json.dumps(result, indent=2, allow_nan=False, sort_keys=False) + "\n"
    p.parent.mkdir(parents=True, exist_ok=True)
    try:
        with p.open("w" if overwrite else "x", encoding="utf-8") as fh:
            fh.write(text)
    except FileExistsError as exc:
        raise LatencyResultError(f"{p.name} exists; pass --overwrite to replace it") from exc
    return p
