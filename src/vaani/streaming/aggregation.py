"""Pure aggregation steps for the streaming engine: distress smoothing and per-turn summaries.

Both are written as pure ``step(state, input, config) -> (new_state, output)`` functions
on frozen dataclasses, so they can be tested alone and the engine only threads state.

Smoothing (configs/safety.yaml `smoothing`, applied UPSTREAM of the FSM)
-------------------------------------------------------------------------
Input: the per-update (per-second) distress probability of SCORED updates only. Failed or
silent updates add nothing and leave the state unchanged (the FSM gets a safe-branch input
for them instead of a probability).
- ``none``: the smoothed value is the raw value. (Not named in safety.yaml; offered so the
  smoothing choice is explicit. Human decision.)
- ``ema``: s_1 = p_1; s_k = alpha * p_k + (1 - alpha) * s_{k-1}.
- ``moving_average``: mean of the scored probabilities whose update time t_i satisfies
  t_i > t - window_s (the current update always included).

Turns (configs/streaming.yaml `turns`)
--------------------------------------
Definition. A TURN is a contiguous stretch of borrower speech between agent turns
(PROJECT_GUIDE 3.2 row 7), measured on the engine's update grid (one point per hop):
- A point is a *borrower-speech* point if the borrower's VAD marks enough of the latest hop.
- A point is an *agent turn* if the agent speaks in the latest hop AND the borrower does not
  (overlapping speech keeps the borrower's turn going; mono input never has agent turns).
- An open turn CLOSES at an agent-turn point, or at a point with no borrower speech whose
  time is at least ``gap_s`` after the turn's last borrower-speech point. The closing point
  itself is not part of the turn.
- A borrower-speech point with no open turn OPENS a new turn.
- Only borrower-speech points that were scored contribute probabilities; silent points
  inside a turn (shorter than the gap) contribute nothing.
- ``start_s`` / ``end_s`` are the times of the first and last borrower-speech points.
Aggregation (``aggregation``): ``mean`` (spec: "aggregate by mean probability") or ``max``,
applied independently to the distress probability and to each discrete-state probability
(so ``max`` state probabilities need not sum to 1). A turn with no scored point has
``distress_prob=None`` and ``state_probs=None``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Any, Mapping, Sequence

SMOOTHING_METHODS: tuple[str, ...] = ("none", "ema", "moving_average")
TURN_AGGREGATIONS: tuple[str, ...] = ("mean", "max")


class AggregationConfigError(ValueError):
    """Smoothing or turn settings are missing or invalid (the engine refuses to start)."""


def _is_real(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _prob(v: Any, name: str) -> float:
    if not _is_real(v) or not 0.0 <= v <= 1.0:
        raise ValueError(f"{name} must be a finite number in [0, 1] (got {v!r})")
    return float(v)


# ============================================================================ smoothing
@dataclass(frozen=True)
class SmoothingConfig:
    """Distress smoothing (configs/safety.yaml `smoothing`; read, never written, by AI code)."""

    method: str
    window_s: float | None = None
    ema_alpha: float | None = None

    def __post_init__(self) -> None:
        if self.method not in SMOOTHING_METHODS:
            raise AggregationConfigError(f"smoothing.method must be one of {SMOOTHING_METHODS} (got {self.method!r})")
        if self.method == "moving_average" and (not _is_real(self.window_s) or self.window_s <= 0):
            raise AggregationConfigError("smoothing.window_s must be a positive number for moving_average")
        if self.method == "ema" and (not _is_real(self.ema_alpha) or not 0 < self.ema_alpha <= 1):
            raise AggregationConfigError("smoothing.ema_alpha must be in (0, 1] for ema")

    @classmethod
    def from_safety_yaml(cls, cfg: Mapping[str, Any]) -> SmoothingConfig:
        """Build from parsed configs/safety.yaml. A null method raises an error."""
        s = cfg.get("smoothing") or {}
        if s.get("method") is None:
            raise AggregationConfigError("safety.yaml: smoothing.method is null. The safety owner must set it.")
        return cls(method=s["method"], window_s=s.get("window_s"), ema_alpha=s.get("ema_alpha"))


@dataclass(frozen=True)
class SmoothingState:
    """History needed by the smoother. ``history`` holds (t, p) of scored updates in the MA window."""

    last: float | None = None
    history: tuple[tuple[float, float], ...] = ()


def smooth_step(state: SmoothingState, t_s: float, p: float, cfg: SmoothingConfig) -> tuple[SmoothingState, float]:
    """Add one scored probability; return the new state and the smoothed probability."""
    p = _prob(p, "distress probability")
    if not _is_real(t_s):
        raise ValueError("t_s must be finite")
    if cfg.method == "none":
        out = p
        return replace(state, last=out), out
    if cfg.method == "ema":
        a = float(cfg.ema_alpha)  # type: ignore[arg-type]
        out = p if state.last is None else a * p + (1.0 - a) * state.last
        out = min(max(out, 0.0), 1.0)  # guards rounding only; a convex mix of [0, 1] values stays in [0, 1]
        return replace(state, last=out), out
    window = float(cfg.window_s)  # type: ignore[arg-type]
    kept = tuple((ti, pi) for ti, pi in state.history if ti > t_s - window) + ((float(t_s), p),)
    out = math.fsum(pi for _, pi in kept) / len(kept)
    out = min(max(out, 0.0), 1.0)
    return SmoothingState(last=out, history=kept), out


# ============================================================================ turns
@dataclass(frozen=True)
class TurnConfig:
    """Turn segmentation and aggregation (configs/streaming.yaml `turns`)."""

    gap_s: float
    aggregation: str

    def __post_init__(self) -> None:
        if not _is_real(self.gap_s) or self.gap_s <= 0:
            raise AggregationConfigError(f"turns.gap_s must be a positive number (got {self.gap_s!r})")
        if self.aggregation not in TURN_AGGREGATIONS:
            raise AggregationConfigError(f"turns.aggregation must be one of {TURN_AGGREGATIONS} (got {self.aggregation!r})")

    @classmethod
    def from_streaming_yaml(cls, cfg: Mapping[str, Any]) -> TurnConfig:
        """Build from parsed configs/streaming.yaml. Null values raise an error."""
        t = cfg.get("turns") or {}
        missing = [f"turns.{k}" for k in ("gap_s", "aggregation") if t.get(k) is None]
        if missing:
            raise AggregationConfigError(f"streaming.yaml: {', '.join(missing)} must be set (currently null)")
        return cls(gap_s=t["gap_s"], aggregation=t["aggregation"])


@dataclass(frozen=True)
class TurnPoint:
    """One engine update as seen by the turn aggregator.

    Attributes:
        t_s: Update time (seconds since call start, from sample counts).
        borrower_speech: Borrower VAD marks enough of the latest hop.
        agent_speech: Agent VAD marks enough of the latest hop (always False for mono input).
        distress_prob: Raw (unsmoothed) distress probability if the update was scored, else None.
        state_probs: Discrete-state probabilities if the update was scored, else None.
    """

    t_s: float
    borrower_speech: bool
    agent_speech: bool
    distress_prob: float | None = None
    state_probs: Mapping[str, float] | None = None


@dataclass(frozen=True)
class TurnSummary:
    """One finished (or, for ``current_turn``, still open) borrower turn."""

    index: int
    start_s: float
    end_s: float
    n_speech_points: int
    n_scored: int
    distress_prob: float | None
    state_probs: Mapping[str, float] | None


@dataclass(frozen=True)
class TurnState:
    """Aggregator state. ``index`` is the number of the next (or currently open) turn."""

    index: int = 0
    open: bool = False
    start_s: float = 0.0
    last_speech_s: float = 0.0
    n_speech_points: int = 0
    probs: tuple[float, ...] = ()
    state_probs: tuple[Mapping[str, float], ...] = field(default=())


def _aggregate(values: Sequence[float], rule: str) -> float:
    return math.fsum(values) / len(values) if rule == "mean" else max(values)


def summarise(state: TurnState, cfg: TurnConfig) -> TurnSummary | None:
    """Summary of the open turn (None if no turn is open)."""
    if not state.open:
        return None
    probs = state.probs
    sp: dict[str, float] | None = None
    if state.state_probs:
        names = sorted(set().union(*(m.keys() for m in state.state_probs)))
        sp = {n: _aggregate([m.get(n, 0.0) for m in state.state_probs], cfg.aggregation) for n in names}
    return TurnSummary(
        index=state.index,
        start_s=state.start_s,
        end_s=state.last_speech_s,
        n_speech_points=state.n_speech_points,
        n_scored=len(probs),
        distress_prob=_aggregate(probs, cfg.aggregation) if probs else None,
        state_probs=sp,
    )


def _check_point(p: TurnPoint) -> None:
    if not isinstance(p, TurnPoint):
        raise TypeError("expected a TurnPoint")
    if not _is_real(p.t_s):
        raise ValueError("TurnPoint.t_s must be finite")
    if not isinstance(p.borrower_speech, bool) or not isinstance(p.agent_speech, bool):
        raise TypeError("borrower_speech and agent_speech must be bool")
    if (p.distress_prob is None) != (p.state_probs is None):
        raise ValueError("distress_prob and state_probs must both be set (scored) or both None")
    if p.distress_prob is not None:
        _prob(p.distress_prob, "distress_prob")
        for k, v in p.state_probs.items():  # type: ignore[union-attr]
            _prob(v, f"state_probs[{k!r}]")


def turn_step(state: TurnState, point: TurnPoint, cfg: TurnConfig) -> tuple[TurnState, TurnSummary | None]:
    """Consume one point; return the new state and the turn closed by this point (or None)."""
    _check_point(point)
    if state.open and point.t_s < state.last_speech_s:
        raise ValueError("TurnPoint times must be non-decreasing")
    closed: TurnSummary | None = None
    agent_turn = point.agent_speech and not point.borrower_speech
    if state.open and (
        agent_turn or (not point.borrower_speech and point.t_s - state.last_speech_s >= cfg.gap_s)
    ):
        closed = summarise(state, cfg)
        state = TurnState(index=state.index + 1)
    if point.borrower_speech:
        if not state.open:
            state = TurnState(index=state.index, open=True, start_s=point.t_s, last_speech_s=point.t_s)
        scored = point.distress_prob is not None
        state = replace(
            state,
            last_speech_s=point.t_s,
            n_speech_points=state.n_speech_points + 1,
            probs=state.probs + ((float(point.distress_prob),) if scored else ()),
            state_probs=state.state_probs + ((dict(point.state_probs),) if scored else ()),  # type: ignore[arg-type]
        )
    return state, closed


def close_turn(state: TurnState, cfg: TurnConfig) -> tuple[TurnState, TurnSummary | None]:
    """End of call: close the open turn, if any."""
    closed = summarise(state, cfg)
    return (TurnState(index=state.index + 1) if closed else state), closed


def aggregate_turns(points: Sequence[TurnPoint], cfg: TurnConfig) -> list[TurnSummary]:
    """All turns of a whole call (the batch equivalent of :func:`turn_step` + :func:`close_turn`)."""
    state = TurnState()
    out: list[TurnSummary] = []
    for p in points:
        state, closed = turn_step(state, p, cfg)
        if closed is not None:
            out.append(closed)
    _, closed = close_turn(state, cfg)
    if closed is not None:
        out.append(closed)
    return out
