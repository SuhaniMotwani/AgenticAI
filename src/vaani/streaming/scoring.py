"""Model interface used by the streaming engine (no torch import here).

The engine talks to any object that satisfies :class:`ScoringModel`: given one borrower
window plus its baselined Branch B deviations, it returns :class:`Scores`. Adapters:
- ``vaani.streaming.torch_adapter.TorchFusionAdapter``: WavLM branch + FusionModel (PyTorch).
- :class:`OnnxScoringModel`: PLACEHOLDER for the distilled int8 ONNX student (P5.2). Not built.
- Tests use small fake models.

Every score is validated by :func:`check_scores` before it can reach the FSM; anything
missing, non-finite or out of range raises :class:`ScoreError`, which the engine maps to
the FSM safe branch.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

CONFIDENCE_METHODS: tuple[str, ...] = ("max_state_prob",)


class ScoreError(ValueError):
    """A model returned a missing, non-finite or out-of-range score."""


@dataclass(frozen=True)
class Scores:
    """Scores for one window.

    Attributes:
        arousal: In [-1, 1] (tanh head).
        valence: In [-1, 1] (tanh head).
        state_probs: Discrete-state name -> probability in [0, 1] (softmax head).
        distress_prob: In [0, 1] (sigmoid head; calibration is applied inside the model/adapter).
    """

    arousal: float
    valence: float
    state_probs: Mapping[str, float]
    distress_prob: float


@runtime_checkable
class ScoringModel(Protocol):
    """Anything that scores one borrower window.

    Attributes:
        state_names: Names of the discrete states, in head order.
    """

    state_names: tuple[str, ...]

    def score(
        self,
        audio: NDArray[np.float32],
        sample_rate: int,
        z: NDArray[np.float64],
        missing: NDArray[np.bool_],
        voiced: bool,
    ) -> Scores:
        """Score one window.

        Args:
            audio: Borrower window, float32 mono, exactly one window long.
            sample_rate: Hz.
            z: Baselined Branch B deviations (F,), already clipped; 0 where missing.
            missing: (F,) True where the feature value was NaN/inf (Branch B missing flags).
            voiced: VAD voiced flag of the window (Branch B voiced flag).

        Optional capability (final partial window, engine ``flush``): a model that sets
        ``supports_partial_windows = True`` must also accept ``score(..., mask=mask)`` with
        ``audio`` zero-padded to one window and ``mask`` True on the real samples, and may set
        ``min_samples`` (fewest real samples it can score). Models without it get no flush.
        """
        ...


def _real(v: Any) -> float | None:
    if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, float, np.integer, np.floating)):
        return None
    f = float(v)
    return f if math.isfinite(f) else None


def check_scores(scores: Any, state_names: tuple[str, ...]) -> Scores:
    """Return a clean copy of ``scores`` or raise :class:`ScoreError`. Never passes NaN on."""
    if not isinstance(scores, Scores):
        raise ScoreError(f"model must return Scores (got {type(scores).__name__})")
    out: dict[str, Any] = {}
    for name, lo, hi in (("arousal", -1.0, 1.0), ("valence", -1.0, 1.0), ("distress_prob", 0.0, 1.0)):
        v = _real(getattr(scores, name))
        if v is None or not lo <= v <= hi:
            raise ScoreError(f"{name} must be a finite number in [{lo}, {hi}] (got {getattr(scores, name)!r})")
        out[name] = v
    sp = scores.state_probs
    if not isinstance(sp, Mapping) or tuple(sp.keys()) != tuple(state_names):
        raise ScoreError(f"state_probs must have exactly the keys {state_names} in order")
    clean: dict[str, float] = {}
    for k, p in sp.items():
        v = _real(p)
        if v is None or not 0.0 <= v <= 1.0:
            raise ScoreError(f"state_probs[{k!r}] must be a finite number in [0, 1] (got {p!r})")
        clean[k] = v
    return Scores(arousal=out["arousal"], valence=out["valence"], state_probs=clean,
                  distress_prob=out["distress_prob"])


def confidence_of(scores: Scores, method: str) -> float:
    """Model confidence for FSMInput.confidence (method from configs/streaming.yaml).

    ``max_state_prob``: the largest discrete-state probability.
    """
    if method != "max_state_prob":
        raise ValueError(f"confidence method must be one of {CONFIDENCE_METHODS} (got {method!r})")
    return max(scores.state_probs.values())


class OnnxScoringModel:
    """PLACEHOLDER for the distilled int8 ONNX student (P5.2). NOT BUILT.

    TODO(P5.2): load the exported model with onnxruntime (installed) and implement
    :meth:`score` with the same inputs/outputs as ``TorchFusionAdapter`` (WavLM student on the
    window audio + Branch B vector -> four heads), plus a float-vs-int8 check. The ``onnx``
    export packages are not installed in .venv, so nothing has been exported yet.
    """

    state_names: tuple[str, ...] = ()

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        raise NotImplementedError("ONNX adapter not built yet (P5.2); use TorchFusionAdapter")

    def score(self, audio: NDArray[np.float32], sample_rate: int, z: NDArray[np.float64],
              missing: NDArray[np.bool_], voiced: bool) -> Scores:  # pragma: no cover
        raise NotImplementedError
