"""Audio sources and the ONE loop that feeds them to the engine (file replay and microphone).

``run_source`` is the shared code path: ``file_runner`` wraps a decoded file in an
:class:`ArraySource`; ``mic_runner`` wraps a sounddevice input stream. Both then call
``run_source``, which only calls ``engine.push`` / ``engine.note_input_overflow`` /
``engine.flush`` (end of stream: final partial window) / ``engine.finish``. Nothing here writes
to disk.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Protocol

import numpy as np
from numpy.typing import NDArray

from vaani.streaming.aggregation import TurnSummary
from vaani.streaming.engine import EngineUpdate, StreamingEngine


@dataclass(frozen=True)
class Chunk:
    """One block of audio. ``agent`` is None for mono (borrower-only) input."""

    borrower: NDArray[np.float32]
    agent: NDArray[np.float32] | None = None
    overflowed: bool = False  # the source dropped samples before this block


class AudioSource(Protocol):
    """Yields chunks until it returns None (end of audio)."""

    def read(self) -> Chunk | None:
        ...


class ArraySource:
    """In-memory audio served in fixed-size chunks (file replay and tests)."""

    def __init__(self, borrower: Any, agent: Any | None, chunk_samples: int) -> None:
        if isinstance(chunk_samples, bool) or not isinstance(chunk_samples, int) or chunk_samples < 1:
            raise ValueError("chunk_samples must be a positive integer")
        self._b = np.asarray(borrower, dtype=np.float32)
        self._a = None if agent is None else np.asarray(agent, dtype=np.float32)
        if self._b.ndim != 1 or (self._a is not None and self._a.shape != self._b.shape):
            raise ValueError("borrower must be 1-D and agent (if given) the same shape")
        self._n = chunk_samples
        self._pos = 0

    def read(self) -> Chunk | None:
        if self._pos >= self._b.size:
            return None
        s = slice(self._pos, self._pos + self._n)
        self._pos += self._n
        return Chunk(self._b[s], None if self._a is None else self._a[s])


@dataclass(frozen=True)
class RunResult:
    """Everything a run produced (in memory)."""

    updates: tuple[EngineUpdate, ...]
    turns: tuple[TurnSummary, ...]


def run_source(
    engine: StreamingEngine,
    source: AudioSource,
    on_update: Callable[[EngineUpdate], None] | None = None,
    *,
    max_chunks: int | None = None,
    should_stop: Callable[[], bool] | None = None,
) -> RunResult:
    """Feed ``source`` to ``engine`` until the source ends, ``max_chunks`` or ``should_stop()``.

    At the end of the stream (any of the three) scores the final partial window
    (``engine.flush()``, same stages, smoothing and FSM as every window), then ends the call with
    ``engine.finish()``; returns all updates and finished turns.
    """
    updates: list[EngineUpdate] = []
    turns: list[TurnSummary] = []
    n = 0
    while (max_chunks is None or n < max_chunks) and not (should_stop is not None and should_stop()):
        chunk = source.read()
        if chunk is None:
            break
        n += 1
        if chunk.overflowed:
            engine.note_input_overflow()
        for upd in engine.push(chunk.borrower, chunk.agent):
            updates.append(upd)
            if upd.closed_turn is not None:
                turns.append(upd.closed_turn)
            if on_update is not None:
                on_update(upd)
    tail = engine.flush()
    if tail is not None:
        updates.append(tail)
        if tail.closed_turn is not None:
            turns.append(tail.closed_turn)
        if on_update is not None:
            on_update(tail)
    last = engine.finish()
    if last is not None:
        turns.append(last)
    return RunResult(tuple(updates), tuple(turns))


def split_channels(block: NDArray[np.float32], borrower_channel: int | None) -> tuple[NDArray, NDArray | None]:
    """(frames, channels) -> (borrower, agent). Mono = borrower only.

    Dual-channel input needs ``borrower_channel`` (0 or 1, configs/streaming.yaml).
    """
    x = np.asarray(block)
    if x.ndim == 1:
        return x, None
    if x.ndim != 2 or x.shape[1] not in (1, 2):
        raise ValueError("audio must be mono or dual-channel")
    if x.shape[1] == 1:
        return x[:, 0], None
    if borrower_channel not in (0, 1) or isinstance(borrower_channel, bool):
        raise ValueError("streaming.yaml channels.borrower_channel must be 0 or 1 for dual-channel audio")
    return x[:, borrower_channel], x[:, 1 - borrower_channel]
