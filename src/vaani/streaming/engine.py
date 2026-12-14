"""Streaming engine: one object per call, same code path for file replay and microphone.

PROJECT_GUIDE.md Sections 3.1-3.2 (rows 1-9) and prompt P5.3. Inference only: imports
nothing training-only and no ASR. No audio is ever written to disk; audio lives only in
two fixed-size ring buffers in memory.

Timing (sample counts only, no wall clock)
------------------------------------------
W = window_s * sample_rate samples (3 s), H = hop_s * sample_rate samples (1 s), both
from configs. Updates happen when the total number of borrower samples received reaches
W, W + H, W + 2H, ... ; the update at sample count ``e`` scores samples [e - W, e) and has
time ``t_s = e / sample_rate``. ``push`` splits incoming chunks at exactly these sample
counts, so the outputs do not depend on chunk size. BEFORE THE FIRST FULL WINDOW (the first
3 s) NO UPDATE IS EMITTED and the FSM is not stepped (except by
:meth:`StreamingEngine.set_vulnerability_flag`).

End of stream (:meth:`StreamingEngine.flush`, called by ``sources.run_source`` when the clip or
file ends or the microphone stops): if samples remain after the last full window, or the whole
stream was shorter than one window, ONE final partial window is scored with the training rule
(streaming/windows.py): it starts one hop after the last full window's start (or at 0), the VAD,
audio-quality check and eGeMAPS see only its REAL samples, and the model gets it zero-padded to
W samples with a real-sample mask. It goes through the same baselining, score checks, smoothing,
turns and safety FSM as every other window, has ``t_s`` = end of the stream, and is marked
``EngineUpdate.final_partial_window = True``. It is not scored (no update at all) if it has fewer
real samples than the model's ``min_samples`` (training drops such a window) or if the model does
not declare ``supports_partial_windows = True`` (then trailing samples stay unscored, as before).

Channels
--------
The BORROWER channel is scored. The AGENT channel (optional) is used only for turn
boundaries (its VAD); it is never scored. Mono input = borrower only: there are no agent
turns, and turns are split by borrower silence gaps alone.

Per-update pipeline
-------------------
VAD gate (borrower window) -> audio-quality checks -> eGeMAPS features -> within-call
baselining -> model scores -> score validation -> distress smoothing -> confidence ->
per-turn aggregation -> safety FSM -> reason codes + audit log -> baseline freeze glue.
(Baselining runs before the model because the model takes the baselined deviations.)

Fail closed
-----------
- Construction: a null or invalid safety/streaming/baseline config raises and the engine
  does not start (errors are deliberately NOT caught).
- Per update: any exception in any stage, a non-finite score, silence (too little voiced
  speech in the window), non-finite/clipped/dropout/too-quiet audio, a reported input
  overflow -> the FSM gets the SAFE-BRANCH input: no scores, ``confidence=None``,
  ``audio_quality_ok=False``. Never a normal-looking score. The FSM then keeps or raises the
  state, never lowers it (CAUTION's relax timer resets on safe-branch updates).
- ``vulnerability_flag`` is False on every update until :meth:`set_vulnerability_flag` is
  called; from then on it is True for the rest of the call (one way), and the FSM is
  stepped at once so the latch is immediate.

Baseline freeze glue
--------------------
After each FSM decision: state >= CAUTION -> ``baseline.freeze()``; state == NORMAL ->
``baseline.unfreeze()``. The window whose decision first enters CAUTION has already been
absorbed (the baseline computes the deviation and updates in one causal step); freezing
applies from the next window on. The baseline module itself never reads safety state.

Reason codes use only features that are not missing and not on the population fallback,
so every reason is a deviation from the CALLER'S OWN baseline.

Model input (``model_input``, constructor argument; default ``"call_baseline"``)
-------------------------------------------------------------------------------
- ``"call_baseline"`` (default, unchanged): the model gets the deviations of the call's own
  running baseline (``CallBaseline``): TRAIN population statistics per feature until it is
  reliable (``baselining.min_voiced_s``), then the caller's own mean/std.
- ``"population"`` (diagnostic): the model gets what training gives it: each window is
  baselined by a FRESH ``CallBaseline``, i.e. TRAIN population mean/std only (the training
  feature provider's rule). The call baseline is then not updated or used at all, and the
  warm-up never completes. Reason codes (and ``top_deviations``) are computed from the model's
  own population z-scores: every feature that is not missing, through the safety layer's
  unchanged ``top_reasons`` (configured features, top_k, min_abs_z). They then describe
  deviations from TYPICAL (training-population) speakers, not from this caller; the demo
  adapter labels them so. Smoothing, the audio-quality gate, the FSM, the freeze glue and the
  audit log run exactly as in the default.

Latency: each update's processing time (``time.perf_counter``) is kept in memory for
p50/p95 reporting (target < 500 ms, PROJECT_GUIDE Section 2 item 5). It is measurement only
and never influences an output.

Diagnostics (optional, ``diagnostics=True``; default OFF)
--------------------------------------------------------
With diagnostics off, nothing below runs and every output is exactly as before
(``EngineUpdate.diagnostics`` is None). With it on, each update also carries a
:class:`Diagnostics` object, built AFTER the safety layer has run and never passed to it
(FSM input, reason codes and audit log are unchanged):

- ``stage_timings_ms``: wall time (``time.perf_counter``) of the stages that really ran in this
  update, in pipeline order; a stage that did not run (or failed) is absent. Keys:
  ``window_assembly``, ``vad``, ``audio_quality``, ``egemaps``, ``baselining``, then either
  ``wavlm`` + ``fusion_heads`` (when the model reports that split through an optional
  ``stage_timings_ms()`` method, as ``TorchFusionAdapter`` does) or ``model`` (the whole
  scoring call), then ``postprocess`` (score checks, smoothing, confidence, turn aggregation)
  and ``safety`` (FSM step, reason codes, audit record, baseline freeze glue).
- ``baseline_warmup_done``: the call baseline has absorbed at least ``warmup_voiced_s`` worth of
  voiced frames (frames in which any feature updated the statistics), i.e. it has left the
  exact running-statistics phase. Display only.
- ``top_deviations``: on a scored window, the 5 baselined eGeMAPS features with the largest
  ``|z|`` among those not missing and not on the population fallback (the same set the
  reason codes use), as ``(name, z)``; ties by name. None when the window was not scored.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping

import numpy as np
from numpy.typing import NDArray

from vaani.audio.vad import EnergyVad, EnergyVadConfig, Vad
from vaani.features.baseline import BaselineConfig, CallBaseline, PopulationStats
from vaani.features.egemaps import Backend, add_derived
from vaani.safety.actions import SafetyState
from vaani.safety.audit_log import AuditEntry, AuditLog, AuditLogConfig
from vaani.safety.fsm import Decision, FSMInput, SafetyConfig, SafetyFSM
from vaani.safety.reason_codes import ReasonCode, ReasonCodeConfig, format_reasons, top_reasons
from vaani.streaming.aggregation import (
    SmoothingConfig,
    SmoothingState,
    TurnConfig,
    TurnPoint,
    TurnState,
    TurnSummary,
    close_turn,
    smooth_step,
    summarise,
    turn_step,
)
from vaani.streaming.scoring import CONFIDENCE_METHODS, ScoringModel, Scores, check_scores, confidence_of
from vaani.streaming.windows import final_partial_window, pad_window

FeatureFn = Callable[[NDArray[np.float32], int], Mapping[str, float]]

KIND_WINDOW = "window"
KIND_VULNERABILITY = "vulnerability_flag"

# Fixed vocabulary of failure stages (EngineUpdate.failure).
STAGES: tuple[str, ...] = (
    "input_overflow", "audio_nonfinite", "vad", "silence", "audio_quality", "features", "baseline",
    "model", "scores", "smoothing", "confidence", "aggregation",
)
_TIME_TOL = 1e-9

# Diagnostics (measurement only): stage names in pipeline order; the model may split its own.
DIAG_STAGES: tuple[str, ...] = (
    "window_assembly", "vad", "audio_quality", "egemaps", "baselining", "wavlm", "fusion_heads", "model",
    "postprocess", "safety",
)
MODEL_SUBSTAGES: frozenset[str] = frozenset({"wavlm", "fusion_heads"})
TOP_DEVIATIONS = 5

# What baselining the model's eGeMAPS input gets (StreamingEngine ``model_input``; module docstring).
MODEL_INPUT_CALL = "call_baseline"
MODEL_INPUT_POPULATION = "population"
MODEL_INPUTS: tuple[str, ...] = (MODEL_INPUT_CALL, MODEL_INPUT_POPULATION)


class StreamingConfigError(ValueError):
    """A streaming setting is missing or invalid. The engine refuses to start."""


class _NoScore(Exception):
    """Internal: this window must not be scored (silence, bad audio, overflow)."""


def _is_real(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _samples(seconds: float, sr: int, name: str) -> int:
    n = seconds * sr
    if abs(n - round(n)) > _TIME_TOL * max(1.0, abs(n)):
        raise StreamingConfigError(f"{name} * sample_rate must be a whole number of samples (got {n})")
    return int(round(n))


# ============================================================================ configs
@dataclass(frozen=True)
class StreamingConfig:
    """Engine settings (model.yaml window, data.yaml sample rate, streaming.yaml)."""

    sample_rate_hz: int
    window_s: float
    hop_s: float
    min_voiced_fraction: float
    clip_level: float
    confidence: str
    turns: TurnConfig

    def __post_init__(self) -> None:
        sr = self.sample_rate_hz
        if isinstance(sr, bool) or not isinstance(sr, int) or sr <= 0:
            raise StreamingConfigError(f"sample_rate_hz must be a positive integer (got {sr!r})")
        for name in ("window_s", "hop_s"):
            if not _is_real(getattr(self, name)) or getattr(self, name) <= 0:
                raise StreamingConfigError(f"{name} must be a positive number")
        if self.hop_s > self.window_s:
            raise StreamingConfigError("hop_s must be <= window_s")
        _samples(self.window_s, sr, "window_s")
        _samples(self.hop_s, sr, "hop_s")
        if not _is_real(self.min_voiced_fraction) or not 0 < self.min_voiced_fraction <= 1:
            raise StreamingConfigError("vad.min_voiced_fraction must be in (0, 1]")
        if not _is_real(self.clip_level) or not 0 < self.clip_level <= 1:
            raise StreamingConfigError("audio_quality.clip_level must be in (0, 1]")
        if self.confidence not in CONFIDENCE_METHODS:
            raise StreamingConfigError(f"model.confidence must be one of {CONFIDENCE_METHODS}")
        if not isinstance(self.turns, TurnConfig):
            raise StreamingConfigError("turns must be a TurnConfig")

    @property
    def window_samples(self) -> int:
        return _samples(self.window_s, self.sample_rate_hz, "window_s")

    @property
    def hop_samples(self) -> int:
        return _samples(self.hop_s, self.sample_rate_hz, "hop_s")

    @classmethod
    def from_yamls(
        cls, model_cfg: Mapping[str, Any], data_cfg: Mapping[str, Any], streaming_cfg: Mapping[str, Any]
    ) -> StreamingConfig:
        """Build from parsed model.yaml, data.yaml and streaming.yaml. Nulls raise an error."""
        w = model_cfg.get("window") or {}
        a = data_cfg.get("audio") or {}
        v = streaming_cfg.get("vad") or {}
        q = streaming_cfg.get("audio_quality") or {}
        m = streaming_cfg.get("model") or {}
        required = {
            "model.yaml window.length_s": w.get("length_s"),
            "model.yaml window.hop_s": w.get("hop_s"),
            "data.yaml audio.sample_rate_hz": a.get("sample_rate_hz"),
            "streaming.yaml vad.min_voiced_fraction": v.get("min_voiced_fraction"),
            "streaming.yaml audio_quality.clip_level": q.get("clip_level"),
            "streaming.yaml model.confidence": m.get("confidence"),
        }
        missing = [k for k, val in required.items() if val is None]
        if missing:
            raise StreamingConfigError(f"{', '.join(missing)} must be set (currently null)")
        return cls(
            sample_rate_hz=a["sample_rate_hz"],
            window_s=w["length_s"],
            hop_s=w["hop_s"],
            min_voiced_fraction=v["min_voiced_fraction"],
            clip_level=q["clip_level"],
            confidence=m["confidence"],
            turns=TurnConfig.from_streaming_yaml(streaming_cfg),
        )


@dataclass(frozen=True)
class AudioQualityConfig:
    """Upstream audio-quality limits (configs/safety.yaml `audio_quality`; human-owned values)."""

    clipping_ratio_max: float
    dropout_max_s: float
    min_rms: float

    def __post_init__(self) -> None:
        if not _is_real(self.clipping_ratio_max) or not 0 <= self.clipping_ratio_max <= 1:
            raise StreamingConfigError("audio_quality.clipping_ratio_max must be in [0, 1]")
        if not _is_real(self.dropout_max_s) or self.dropout_max_s < 0:
            raise StreamingConfigError("audio_quality.dropout_max_s must be >= 0")
        if not _is_real(self.min_rms) or self.min_rms < 0:
            raise StreamingConfigError("audio_quality.min_rms must be >= 0")

    @classmethod
    def from_safety_yaml(cls, cfg: Mapping[str, Any]) -> AudioQualityConfig:
        """Build from parsed configs/safety.yaml. Null values raise an error."""
        q = cfg.get("audio_quality") or {}
        missing = [f"audio_quality.{k}" for k in ("clipping_ratio_max", "dropout_max_s", "min_rms") if q.get(k) is None]
        if missing:
            raise StreamingConfigError(f"safety.yaml: {', '.join(missing)} must be set by the safety owner (null)")
        return cls(q["clipping_ratio_max"], q["dropout_max_s"], q["min_rms"])


def audio_quality_problems(
    window: NDArray[np.float32], voiced: NDArray[np.bool_], sample_rate: int, cfg: AudioQualityConfig, clip_level: float
) -> tuple[str, ...]:
    """Pure audio-quality check of one finite borrower window.

    - ``clipping``: fraction of samples with |x| >= clip_level is above clipping_ratio_max.
    - ``dropout``: the longest run of exactly-zero samples is longer than dropout_max_s.
    - ``low_level``: RMS over the VOICED samples is below min_rms (no voiced samples -> low_level).
    """
    x = np.asarray(window, dtype=np.float64)
    problems: list[str] = []
    if float(np.mean(np.abs(x) >= clip_level)) > cfg.clipping_ratio_max:
        problems.append("clipping")
    zero = np.concatenate(([0], (x == 0.0).astype(np.int8), [0]))
    edges = np.flatnonzero(np.diff(zero))
    longest = int((edges[1::2] - edges[0::2]).max()) if edges.size else 0
    if longest / sample_rate > cfg.dropout_max_s:
        problems.append("dropout")
    v = x[np.asarray(voiced, dtype=bool)]
    if v.size == 0 or math.sqrt(float(np.mean(v * v))) < cfg.min_rms:
        problems.append("low_level")
    return tuple(problems)


# ============================================================================ ring buffer
class RingBuffer:
    """Fixed-capacity float32 ring buffer (memory only). Keeps the most recent ``capacity`` samples."""

    def __init__(self, capacity: int) -> None:
        if isinstance(capacity, bool) or not isinstance(capacity, int) or capacity < 1:
            raise ValueError("capacity must be a positive integer")
        self._buf = np.zeros(capacity, dtype=np.float32)
        self._pos = 0  # next write index
        self.total = 0  # samples ever pushed

    @property
    def capacity(self) -> int:
        return self._buf.size

    def push(self, x: NDArray[np.float32]) -> None:
        x = np.asarray(x, dtype=np.float32).reshape(-1)
        n, cap = x.size, self._buf.size
        if n >= cap:
            self._buf[:] = x[-cap:]
            self._pos = 0
        else:
            first = min(n, cap - self._pos)
            self._buf[self._pos:self._pos + first] = x[:first]
            self._buf[:n - first] = x[first:]
            self._pos = (self._pos + n) % cap
        self.total += n

    def latest(self, n: int) -> NDArray[np.float32]:
        """Copy of the last ``n`` samples, oldest first."""
        if n < 1 or n > min(self.total, self._buf.size):
            raise ValueError(f"cannot read {n} samples (have {min(self.total, self._buf.size)})")
        idx = (self._pos - n + np.arange(n)) % self._buf.size
        return self._buf[idx].copy()


# ============================================================================ outputs
@dataclass(frozen=True)
class Diagnostics:
    """Measurement / display extras of one update (engine built with ``diagnostics=True``).

    Never given to the safety layer and never used to compute any other output.
    """

    stage_timings_ms: Mapping[str, float]
    baseline_warmup_done: bool
    top_deviations: tuple[tuple[str, float], ...] | None


@dataclass(frozen=True)
class EngineUpdate:
    """One engine output (shown to the human agent; audit-logged through safety/audit_log).

    Attributes:
        index: Update number in the call, from 0.
        kind: ``window`` (a scheduled update) or ``vulnerability_flag``.
        t_s: Seconds since call start (sample count / sample rate).
        decision: The FSM decision (state, action, safe-branch flag and reasons).
        scored: True if the model's scores reached the FSM.
        failure: Stage that stopped scoring (see STAGES), or None.
        failure_detail: Exception class name or quality problems; never audio or text.
        scores: Validated raw scores (None unless scored).
        smoothed_distress: Distress probability sent to the FSM (None unless scored).
        confidence: Confidence sent to the FSM (None unless scored).
        reasons: Reason codes (empty unless scored).
        reason_text: Plain-language reason line.
        borrower_speech / agent_speech: Hop-level VAD results used for turns (None if VAD failed).
        current_turn: Running summary of the open turn after this update, if any.
        closed_turn: The turn this update closed, if any.
        baseline_frozen: Whether the baseline was frozen when this window was processed.
        latency_s: Processing time of this update (measurement only; not compared).
        diagnostics: :class:`Diagnostics` when the engine was built with ``diagnostics=True``,
            else None (measurement only; not compared, not in repr).
        final_partial_window: True only for the end-of-stream window (:meth:`StreamingEngine.flush`):
            fewer than W real samples, zero-padded as in training ("final partial window").
    """

    index: int
    kind: str
    t_s: float
    decision: Decision
    scored: bool
    failure: str | None
    failure_detail: str | None
    scores: Scores | None
    smoothed_distress: float | None
    confidence: float | None
    reasons: tuple[ReasonCode, ...]
    reason_text: str
    borrower_speech: bool | None
    agent_speech: bool | None
    current_turn: TurnSummary | None
    closed_turn: TurnSummary | None
    baseline_frozen: bool
    latency_s: float = field(compare=False, repr=False)
    diagnostics: Diagnostics | None = field(default=None, compare=False, repr=False)
    final_partial_window: bool = False


def _lap(timings: dict[str, float], name: str, since: float) -> float:
    """Add the time since ``since`` to ``timings[name]`` (ms); return the new start time."""
    now = time.perf_counter()
    timings[name] = timings.get(name, 0.0) + (now - since) * 1000.0
    return now


# ============================================================================ engine
class StreamingEngine:
    """Streaming engine for ONE call. Create a new object per call; there is no reset."""

    def __init__(
        self,
        config: StreamingConfig,
        safety_cfg: Mapping[str, Any],
        baseline_config: BaselineConfig,
        population: PopulationStats,
        features: FeatureFn,
        model: ScoringModel,
        vad: Vad,
        *,
        diagnostics: bool = False,
        model_input: str = MODEL_INPUT_CALL,
    ) -> None:
        """Start a call. Any invalid or null config RAISES here: the engine refuses to start.

        Args:
            config: Streaming settings.
            safety_cfg: Parsed configs/safety.yaml. The FSM, reason codes, audit log,
                smoothing and audio-quality limits are all built from it here, fresh per call.
            baseline_config: Within-call baselining settings (hop must equal config.hop_s).
            population: TRAIN-split population statistics (feature names define the order).
            features: Window -> named feature values (e.g. :func:`egemaps_feature_fn`).
            model: A :class:`ScoringModel`.
            vad: Window -> per-sample speech mask.
            diagnostics: Attach :class:`Diagnostics` to every update (default False: off, and
                every output exactly as without it). Measurement only; never reaches the FSM.
            model_input: ``"call_baseline"`` (default) or ``"population"``: what baselining
                the model's eGeMAPS input gets (see the module docstring).
        """
        if not isinstance(config, StreamingConfig):
            raise TypeError("config must be a StreamingConfig")
        if not isinstance(diagnostics, bool):
            raise TypeError("diagnostics must be a bool")
        if model_input not in MODEL_INPUTS:
            raise ValueError(f"model_input must be one of {MODEL_INPUTS} (got {model_input!r})")
        # --- fail-closed construction: none of these errors is caught
        self._fsm = SafetyFSM(SafetyConfig.from_dict(safety_cfg))
        self._reason_cfg = ReasonCodeConfig.from_dict(safety_cfg)
        self._audit = AuditLog(AuditLogConfig.from_dict(safety_cfg))
        self._smoothing = SmoothingConfig.from_safety_yaml(safety_cfg)
        self._quality = AudioQualityConfig.from_safety_yaml(safety_cfg)
        if abs(baseline_config.frame_period_s - config.hop_s) > _TIME_TOL:
            raise StreamingConfigError("baselining frame period must equal the hop (model.yaml window.hop_s)")
        self._baseline = CallBaseline(baseline_config, population)
        if not isinstance(model, ScoringModel):
            raise TypeError("model must implement ScoringModel (state_names + score)")
        names = tuple(model.state_names)
        if not names or len(set(names)) != len(names) or not all(isinstance(n, str) and n for n in names):
            raise TypeError("model.state_names must be unique non-empty strings")
        if not callable(features) or not callable(vad):
            raise TypeError("features and vad must be callables")

        self.config = config
        self._state_names = names
        self._feature_names = population.feature_names
        self._features = features
        self._model = model
        self._vad = vad
        self._w = config.window_samples
        self._h = config.hop_samples
        self._borrower = RingBuffer(self._w)
        self._agent: RingBuffer | None = None
        self._has_agent: bool | None = None
        self._next_end = self._w
        self._n_updates = 0
        self._vulnerable = False
        self._overflow_pending = False
        self._finished = False
        self._flushed = False
        self._smooth = SmoothingState()
        self._turns = TurnState()
        self._latencies: list[float] = []
        # diagnostics (measurement only; read by nothing but _diagnostics_of)
        self._diagnostics = diagnostics
        self._absorbed_frames = 0
        self._model_input = model_input

    # ------------------------------------------------------------------ read-only views
    @property
    def state(self) -> SafetyState:
        """Current FSM state."""
        return self._fsm.state

    @property
    def baseline_frozen(self) -> bool:
        return self._baseline.frozen

    @property
    def model_input(self) -> str:
        """``"call_baseline"`` (default) or ``"population"`` (see the module docstring)."""
        return self._model_input

    @property
    def vulnerability_flag(self) -> bool:
        return self._vulnerable

    @property
    def audit_entries(self) -> tuple[AuditEntry, ...]:
        return tuple(self._audit.entries)

    @property
    def diagnostics(self) -> bool:
        """True if updates carry :class:`Diagnostics`."""
        return self._diagnostics

    @property
    def latencies_s(self) -> tuple[float, ...]:
        return tuple(self._latencies)

    def latency_percentiles(self) -> dict[str, float | int | None]:
        """p50/p95 of per-update processing time in seconds (None before the first update)."""
        if not self._latencies:
            return {"n": 0, "p50_s": None, "p95_s": None}
        lat = np.asarray(self._latencies)
        return {"n": int(lat.size), "p50_s": float(np.percentile(lat, 50)), "p95_s": float(np.percentile(lat, 95))}

    # ------------------------------------------------------------------ inputs
    def set_vulnerability_flag(self) -> EngineUpdate | None:
        """Mark the caller vulnerable (agent toggle / customer-record flag). One way, per call.

        Steps the FSM immediately (time = samples received so far), so the latch does not wait
        for the next window. The FSM gets no scores on this step (safe-branch input with the
        flag True). Returns that update, or None if the flag was already set.
        """
        if self._finished:
            raise RuntimeError("call already finished")
        if self._vulnerable:
            return None
        self._vulnerable = True
        t0 = time.perf_counter()
        tm: dict[str, float] | None = {} if self._diagnostics else None
        t = self._borrower.total / self.config.sample_rate_hz
        frozen = self._baseline.frozen
        ts = time.perf_counter() if tm is not None else 0.0
        decision = self._fsm.step(self._safe_input(t))
        if tm is not None:
            _lap(tm, "safety", ts)
        return self._emit(KIND_VULNERABILITY, t, decision, failure=None, detail=None, scores=None, smoothed=None,
                          conf=None, deviations=None, b_speech=None, a_speech=None, frozen=frozen, t0=t0, tm=tm)

    def note_input_overflow(self) -> None:
        """The audio source lost samples: the next window is not scored (safe branch)."""
        self._overflow_pending = True

    def push(self, borrower: Any, agent: Any | None = None) -> list[EngineUpdate]:
        """Add a chunk of audio; return the updates whose window ended inside it.

        Args:
            borrower: 1-D float array, borrower channel.
            agent: 1-D float array of the same length (agent channel), or None for mono.
                Every push of a call must give the agent channel, or none must.

        Raises:
            TypeError / ValueError: malformed chunk (programming error; nothing is buffered).
        """
        if self._finished or self._flushed:
            raise RuntimeError("call already finished")
        b = _as_chunk(borrower, "borrower")
        a = None if agent is None else _as_chunk(agent, "agent")
        if a is not None and a.size != b.size:
            raise ValueError("borrower and agent chunks must have the same length")
        if self._has_agent is None:
            self._has_agent = a is not None
            if self._has_agent:
                self._agent = RingBuffer(self._w)
        elif self._has_agent != (a is not None):
            raise ValueError("the agent channel must be given on every push of a call, or never")

        out: list[EngineUpdate] = []
        pos = 0
        while pos < b.size:
            take = min(self._next_end - self._borrower.total, b.size - pos)
            self._borrower.push(b[pos:pos + take])
            if self._agent is not None and a is not None:
                self._agent.push(a[pos:pos + take])
            pos += take
            if self._borrower.total == self._next_end:
                out.append(self._update())
                self._next_end += self._h
        return out

    def flush(self) -> EngineUpdate | None:
        """End of stream: score the final partial window (module docstring), at most once per call.

        Returns that update, or None when there is no partial window, it has fewer real samples
        than the model's ``min_samples``, or the model does not declare ``supports_partial_windows``.
        No more audio is accepted afterwards. The window passes through the same stages, smoothing
        and safety FSM as every other window (:meth:`_update`).
        """
        if self._finished:
            raise RuntimeError("call already finished")
        if self._flushed:
            return None
        self._flushed = True
        if getattr(self._model, "supports_partial_windows", False) is not True:
            return None
        span = final_partial_window(int(self._borrower.total), self._w, self._h)
        if span is None:
            return None
        n_real = span[1] - span[0]
        min_samples = getattr(self._model, "min_samples", 1)
        if n_real < (min_samples if isinstance(min_samples, int) and min_samples > 0 else 1):
            return None  # training drops a window with too few real samples for WavLM
        return self._update(n_real=n_real)

    def finish(self) -> TurnSummary | None:
        """End of call: close the open turn (returned, if any). No more audio is accepted."""
        if self._finished:
            return None
        self._finished = True
        self._turns, closed = close_turn(self._turns, self.config.turns)
        return closed

    # ------------------------------------------------------------------ internals
    def _safe_input(self, t: float) -> FSMInput:
        """The FSM's safe-branch input: no scores, no confidence, bad audio flag."""
        return FSMInput(
            t_s=t, distress_prob=None, state_probs=None, arousal=None, valence=None,
            confidence=None, audio_quality_ok=False, vulnerability_flag=self._vulnerable,
        )

    def _speech(self, mask: NDArray[np.bool_]) -> tuple[bool, bool]:
        """(window voiced, latest hop voiced) at the configured voiced fraction."""
        mvf = self.config.min_voiced_fraction
        return bool(mask.mean() >= mvf), bool(mask[-self._h:].mean() >= mvf)

    def _vad_mask(self, audio: NDArray[np.float32]) -> NDArray[np.bool_]:
        """Per-sample VAD of ``audio`` (a full window, or a final partial window's real samples)."""
        mask = np.asarray(self._vad(audio.copy(), self.config.sample_rate_hz))
        if mask.shape != audio.shape or mask.dtype != np.bool_:
            raise ValueError("VAD must return a bool mask with one entry per sample")
        return mask

    def _model_lap(self, tm: dict[str, float], since: float) -> float:
        """Diagnostics: the model's own wavlm / fusion_heads split if it reports one, else ``model``."""
        total = (time.perf_counter() - since) * 1000.0
        split: dict[str, float] | None = None
        report = getattr(self._model, "stage_timings_ms", None)
        if callable(report):
            try:
                got = {str(k): float(v) for k, v in dict(report()).items()}
                if got and set(got) <= MODEL_SUBSTAGES and all(math.isfinite(v) and v >= 0 for v in got.values()):
                    split = got
            except Exception:  # a broken report only loses the split, never the update
                split = None
        if split is None:
            tm["model"] = tm.get("model", 0.0) + total
        else:
            for k in ("wavlm", "fusion_heads"):
                if k in split:
                    tm[k] = tm.get(k, 0.0) + split[k]
        return time.perf_counter()

    def _update(self, n_real: int | None = None) -> EngineUpdate:
        """Score the window ending now: a full window, or (``n_real``) the final partial window made
        of the last ``n_real`` samples, padded for the model only (streaming/windows.py)."""
        partial = n_real is not None
        t0 = time.perf_counter()
        tm: dict[str, float] | None = {} if self._diagnostics else None  # stage timings (diagnostics only)
        ts = t0
        sr = self.config.sample_rate_hz
        t = self._borrower.total / sr
        frozen = self._baseline.frozen
        stage = STAGES[0]
        b_speech: bool | None = None
        a_speech: bool | None = None
        closed: TurnSummary | None = None
        try:
            if self._overflow_pending:
                self._overflow_pending = False
                raise _NoScore("input overflow")
            stage = "audio_nonfinite"
            n_win = n_real if partial else self._w
            win = self._borrower.latest(n_win)
            agent_win = self._agent.latest(n_win) if self._agent is not None else None
            if not np.all(np.isfinite(win)) or (agent_win is not None and not np.all(np.isfinite(agent_win))):
                raise _NoScore("non-finite audio")
            if tm is not None:
                ts = _lap(tm, "window_assembly", ts)
            stage = "vad"
            mask = self._vad_mask(win)
            window_voiced, b_speech = self._speech(mask)
            a_speech = self._speech(self._vad_mask(agent_win))[1] if agent_win is not None else False
            if tm is not None:
                ts = _lap(tm, "vad", ts)
            stage = "silence"
            if not window_voiced:
                raise _NoScore("silence")
            stage = "audio_quality"
            problems = audio_quality_problems(win, mask, sr, self._quality, self.config.clip_level)
            if problems:
                raise _NoScore(",".join(problems))
            if tm is not None:
                ts = _lap(tm, "audio_quality", ts)
            stage = "features"
            feats = self._features(win.copy(), sr)
            vec = np.array([float(feats[n]) for n in self._feature_names], dtype=np.float64)
            if tm is not None:
                ts = _lap(tm, "egemaps", ts)
            stage = "baseline"
            if self._model_input == MODEL_INPUT_POPULATION:
                # training's rule: a FRESH baseline per window -> TRAIN population mean/std only
                frame = CallBaseline(self._baseline.config, self._baseline.population).update(vec, True)
            else:
                frame = self._baseline.update(vec, True)
            if tm is not None:
                ts = _lap(tm, "baselining", ts)
                if self._model_input == MODEL_INPUT_CALL and bool(np.any(frame.updated)):
                    self._absorbed_frames += 1
            stage = "model"
            if partial:  # training's padding: zeros at the end, mask True on real samples
                padded, pmask = pad_window(win, self._w)
                raw = self._model.score(padded, sr, frame.z.copy(), frame.missing.copy(), True, mask=pmask)
            else:
                raw = self._model.score(win.copy(), sr, frame.z.copy(), frame.missing.copy(), True)
            if tm is not None:
                ts = self._model_lap(tm, ts)
            stage = "scores"
            scores = check_scores(raw, self._state_names)
            stage = "smoothing"
            smooth, smoothed = smooth_step(self._smooth, t, scores.distress_prob, self._smoothing)
            stage = "confidence"
            conf = float(confidence_of(scores, self.config.confidence))
            if not (math.isfinite(conf) and 0.0 <= conf <= 1.0):
                raise ValueError("confidence out of range")
            stage = "aggregation"
            turns, closed = turn_step(
                self._turns,
                TurnPoint(t, b_speech, a_speech, scores.distress_prob, dict(scores.state_probs)),
                self.config.turns,
            )
            if tm is not None:
                ts = _lap(tm, "postprocess", ts)
        except Exception as exc:  # deliberately broad: every failure -> FSM safe branch
            detail = str(exc) if isinstance(exc, _NoScore) else type(exc).__name__
            if b_speech is not None:  # VAD worked: the turn boundaries still advance (unscored point)
                try:
                    self._turns, closed = turn_step(self._turns, TurnPoint(t, b_speech, bool(a_speech)),
                                                    self.config.turns)
                except Exception:
                    closed = None
            ts = time.perf_counter() if tm is not None else 0.0
            decision = self._fsm.step(self._safe_input(t))
            if tm is not None:
                _lap(tm, "safety", ts)
            return self._emit(KIND_WINDOW, t, decision, stage, detail, None, None, None, None,
                              b_speech, a_speech, frozen, t0, closed, tm=tm, partial=partial)

        # commit (only after every stage succeeded)
        self._smooth, self._turns = smooth, turns
        if tm is not None:
            ts = time.perf_counter()
        decision = self._fsm.step(FSMInput(
            t_s=t, distress_prob=smoothed, state_probs=dict(scores.state_probs), arousal=scores.arousal,
            valence=scores.valence, confidence=conf, audio_quality_ok=True, vulnerability_flag=self._vulnerable,
        ))
        if tm is not None:
            _lap(tm, "safety", ts)
        # Default: deviations from the caller's own baseline only (not on the population fallback).
        # model_input "population": the model's own population z-scores (every feature is on the
        # fallback by construction), so the reasons say what moved compared with typical speakers.
        population = self._model_input == MODEL_INPUT_POPULATION
        deviations = {
            n: float(frame.z[i]) for i, n in enumerate(self._feature_names)
            if not frame.missing[i] and (population or not frame.fallback[i])
        }
        return self._emit(KIND_WINDOW, t, decision, None, None, scores, smoothed, conf, deviations,
                          b_speech, a_speech, frozen, t0, closed, tm=tm, partial=partial)

    def _emit(
        self, kind: str, t: float, decision: Decision, failure: str | None, detail: str | None,
        scores: Scores | None, smoothed: float | None, conf: float | None, deviations: Mapping[str, float] | None,
        b_speech: bool | None, a_speech: bool | None, frozen: bool, t0: float, closed: TurnSummary | None = None,
        *, tm: dict[str, float] | None = None, partial: bool = False,
    ) -> EngineUpdate:
        ts = time.perf_counter() if tm is not None else 0.0
        reasons = top_reasons(deviations, self._reason_cfg) if deviations is not None else ()
        self._audit.record(decision, conf, reasons)
        # Freeze glue: frozen while >= CAUTION; unfrozen only when back in NORMAL.
        if decision.state >= SafetyState.CAUTION:
            self._baseline.freeze()
        elif decision.state == SafetyState.NORMAL:
            self._baseline.unfreeze()
        if tm is not None:
            _lap(tm, "safety", ts)
        latency = time.perf_counter() - t0
        self._latencies.append(latency)
        # Diagnostics are assembled only now, after the safety layer has run (it never sees them).
        diag = self._diagnostics_of(tm, deviations) if tm is not None else None
        upd = EngineUpdate(
            index=self._n_updates, kind=kind, t_s=t, decision=decision, scored=scores is not None,
            failure=failure, failure_detail=detail, scores=scores, smoothed_distress=smoothed, confidence=conf,
            reasons=reasons, reason_text=format_reasons(reasons), borrower_speech=b_speech,
            agent_speech=a_speech, current_turn=summarise(self._turns, self.config.turns),
            closed_turn=closed, baseline_frozen=frozen, latency_s=latency, diagnostics=diag,
            final_partial_window=partial,
        )
        self._n_updates += 1
        return upd

    def _diagnostics_of(self, tm: dict[str, float], deviations: Mapping[str, float] | None) -> Diagnostics:
        """Measurement-only extras of this update (see the module docstring)."""
        timings = {k: tm[k] for k in DIAG_STAGES if k in tm}
        top = None
        if deviations is not None:
            ranked = sorted(deviations.items(), key=lambda kv: (-abs(kv[1]), kv[0]))
            top = tuple((str(n), float(z)) for n, z in ranked[:TOP_DEVIATIONS])
        warm = self._absorbed_frames >= self._baseline.config.warmup_frames
        return Diagnostics(stage_timings_ms=timings, baseline_warmup_done=warm, top_deviations=top)


def _as_chunk(x: Any, name: str) -> NDArray[np.float32]:
    arr = np.asarray(x)
    if arr.ndim != 1:
        raise ValueError(f"{name} chunk must be 1-D")
    if arr.size and not np.issubdtype(arr.dtype, np.floating):
        raise TypeError(f"{name} chunk must be floating-point audio in [-1, 1] (got {arr.dtype})")
    return arr.astype(np.float32, copy=False)


# ============================================================================ builders
def egemaps_feature_fn(backend: Backend) -> FeatureFn:
    """Window -> eGeMAPS functionals + the two derived proxies (features/egemaps.py)."""

    def run(x: NDArray[np.float32], sr: int) -> Mapping[str, float]:
        feats = {k: float(v) for k, v in backend(x, sr).items()}
        return {**feats, **add_derived(feats)}

    return run


def engine_from_configs(
    model_cfg: Mapping[str, Any],
    data_cfg: Mapping[str, Any],
    safety_cfg: Mapping[str, Any],
    streaming_cfg: Mapping[str, Any],
    model: ScoringModel,
    *,
    features: FeatureFn | None = None,
    vad: Vad | None = None,
    diagnostics: bool = False,
    model_input: str = MODEL_INPUT_CALL,
) -> StreamingEngine:
    """Build a new per-call engine from the parsed configs. Raises while any required value is null.

    ``features`` defaults to the openSMILE eGeMAPS backend; ``vad`` to the energy VAD
    (streaming.yaml ``vad``). Population statistics are READ from model.yaml
    ``baselining.population_stats_path``. ``diagnostics`` (default off) and ``model_input``
    (default ``"call_baseline"``): see the module docstring. No config file is read for either.
    """
    config = StreamingConfig.from_yamls(model_cfg, data_cfg, streaming_cfg)
    baseline_cfg = BaselineConfig.from_model_yaml(model_cfg)
    population = PopulationStats.load(baseline_cfg.population_stats_path)  # type: ignore[arg-type]
    if vad is None:
        vad = EnergyVad(EnergyVadConfig.from_streaming_yaml(streaming_cfg))
    if features is None:
        from vaani.features.egemaps import opensmile_backend  # lazy: opensmile only when needed

        features = egemaps_feature_fn(opensmile_backend()[0])
    return StreamingEngine(config, safety_cfg, baseline_cfg, population, features, model, vad,
                           diagnostics=diagnostics, model_input=model_input)
