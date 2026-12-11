"""File replay: decode a call recording in memory and feed it through the streaming engine.

Same engine and same loop (``sources.run_source``) as the microphone runner. The input
file is only READ (``soundfile.read``); nothing is written anywhere. There is no
resampling: the file's sample rate must equal data.yaml ``audio.sample_rate_hz``.
Mono files are treated as borrower-only; dual-channel files need
streaming.yaml ``channels.borrower_channel``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import soundfile

from vaani.streaming.engine import EngineUpdate, StreamingEngine
from vaani.streaming.sources import ArraySource, RunResult, run_source, split_channels


def replay_file(
    path: str | Path,
    engine: StreamingEngine,
    *,
    chunk_samples: int,
    borrower_channel: int | None = None,
    on_update: Callable[[EngineUpdate], None] | None = None,
) -> RunResult:
    """Replay one call file through ``engine`` in chunks of ``chunk_samples``.

    Raises:
        ValueError: wrong sample rate, more than two channels, or missing borrower_channel.
    """
    data, sr = soundfile.read(str(path), dtype="float32", always_2d=True)
    if sr != engine.config.sample_rate_hz:
        raise ValueError(
            f"file sample rate {sr} Hz != configured {engine.config.sample_rate_hz} Hz (no resampling here)"
        )
    borrower, agent = split_channels(data, borrower_channel)
    return run_source(engine, ArraySource(borrower, agent, chunk_samples), on_update)
