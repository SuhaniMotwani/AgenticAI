"""Live microphone: feed a sounddevice input stream through the streaming engine.

Same engine and same loop (``sources.run_source``) as file replay. ``sounddevice`` is
imported LAZILY inside :func:`run_microphone`, so importing this module never needs it
(it is not in requirements; a human installs it for the demo laptop). Audio stays in
memory: blocks go straight from the stream into the engine's ring buffers and are never
written to disk. A mono microphone is treated as the BORROWER (no agent channel).
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

from vaani.streaming.engine import EngineUpdate, StreamingEngine
from vaani.streaming.sources import Chunk, RunResult, run_source, split_channels


class StreamSource:
    """Adapts a blocking input stream (``read(frames) -> (data, overflowed)``) to an AudioSource."""

    def __init__(self, stream: Any, block_samples: int, borrower_channel: int | None) -> None:
        self._stream = stream
        self._block = block_samples
        self._borrower_channel = borrower_channel

    def read(self) -> Chunk | None:
        data, overflowed = self._stream.read(self._block)
        borrower, agent = split_channels(np.asarray(data, dtype=np.float32), self._borrower_channel)
        return Chunk(borrower, agent, bool(overflowed))


def run_microphone(
    engine: StreamingEngine,
    *,
    block_s: float,
    channels: int = 1,
    borrower_channel: int | None = None,
    device: int | str | None = None,
    max_blocks: int | None = None,
    should_stop: Callable[[], bool] | None = None,
    on_update: Callable[[EngineUpdate], None] | None = None,
) -> RunResult:
    """Run one live call from the microphone until ``max_blocks`` or ``should_stop()``.

    Args:
        block_s: Seconds per block read from the device (does not change the outputs).
        channels: 1 (borrower only) or 2 (needs ``borrower_channel``).
        device: sounddevice device id/name, or None for the default input.
    """
    import sounddevice  # lazy: only needed for a live demo

    if channels not in (1, 2):
        raise ValueError("channels must be 1 or 2")
    sr = engine.config.sample_rate_hz
    block = max(1, int(round(block_s * sr)))
    with sounddevice.InputStream(samplerate=sr, channels=channels, dtype="float32", blocksize=block,
                                 device=device) as stream:
        return run_source(engine, StreamSource(stream, block, borrower_channel), on_update,
                          max_chunks=max_blocks, should_stop=should_stop)
