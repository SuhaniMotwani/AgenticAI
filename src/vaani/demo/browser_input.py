"""Browser input for the demo page: the browser's microphone and an uploaded WAV file.

Both go through the REAL engine (``adapter.run_engine_clip``, the same loop as every other source)
as the BORROWER channel; the agent channel is silent (None). Audio lives in memory only: the page
POSTs 16 kHz mono 16-bit chunks, which go into a queue the engine reads; an uploaded file is
decoded from the request body. Nothing is written to disk or logged, and a server started with
--record refuses to build this (``server.build_session``). One session at a time.

Limits: a chunk holds at most :data:`MAX_CHUNK_S` of audio; a session at most
:data:`MAX_SESSION_S` (microphone audio received, or the uploaded file's length); an upload at
most :data:`MAX_UPLOAD_BYTES`. When no chunk arrives for :data:`IDLE_TIMEOUT_S` the page is taken
to be gone and the session ends (end-of-stream flush, as on stop).

Every refusal is a :class:`BrowserInputError` with a plain one-line message (no path, no trace).
"""

from __future__ import annotations

import queue
import secrets
import struct
import threading
import time
from typing import Any, Callable, Mapping

import numpy as np

from vaani.audio.telephony import resample
from vaani.demo import adapter as A
from vaani.demo.server import Emit, Session, SessionInfo
from vaani.streaming.sources import Chunk

MAX_SESSION_S = 120.0
MAX_CHUNK_S = 0.5  # the page sends about 0.1 s; a little slack for a late timer
MAX_UPLOAD_BYTES = 20 * 1024 * 1024
MAX_CONTROL_BYTES = 1024  # start / stop bodies (they carry nothing)
IDLE_TIMEOUT_S = 5.0
WAV_RATES = (8000, 192000)  # accepted input sample rates (inclusive), resampled to the engine's rate
BROWSER_MIC_NOTE = "browser microphone: audio is held in memory only and never stored"
UPLOAD_NOTE = "uploaded WAV file, played in real time: audio is held in memory only and never stored"
IDLE_NOTE = "browser input: start the microphone or upload a WAV file"

_PCM_GUID_TAIL = bytes.fromhex("000000001000800000aa00389b71")  # KSDATAFORMAT_SUBTYPE_PCM after the format code


class BrowserInputError(Exception):
    """A refused request: ``code`` for the page, ``str(exc)`` a plain one-line message."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


# ============================================================================ audio in memory
def pcm16_chunk(body: bytes, sample_rate: int) -> np.ndarray:
    """One microphone chunk (little-endian int16, mono) -> float32 in [-1, 1)."""
    if not body or len(body) % 2:
        raise BrowserInputError("bad_chunk", "a chunk must be whole 16-bit samples")
    if len(body) > max_chunk_bytes(sample_rate):
        raise BrowserInputError("bad_chunk", f"a chunk may hold at most {MAX_CHUNK_S:g} s of audio")
    return np.frombuffer(body, dtype="<i2").astype(np.float32) / 32768.0


def max_chunk_bytes(sample_rate: int) -> int:
    return int(round(MAX_CHUNK_S * sample_rate)) * 2


def decode_wav(data: bytes, sample_rate: int, borrower_channel: Any) -> np.ndarray:
    """A 16-bit PCM WAV (mono or stereo, any rate in :data:`WAV_RATES`, at most
    :data:`MAX_SESSION_S`) -> the borrower channel as float32 at ``sample_rate``.

    Stereo: the channel configs/streaming.yaml names as the borrower's; the other is dropped (the
    agent channel stays silent, as for the microphone). Anything else is refused."""
    frames, rate = read_wav(data)
    return borrower_channel_of(frames, rate, sample_rate, borrower_channel)


def borrower_channel_of(frames: np.ndarray, rate: int, sample_rate: int, borrower_channel: Any) -> np.ndarray:
    """(frames, channels) at ``rate`` -> the borrower channel, resampled to ``sample_rate`` (float32)."""
    ch = 0 if frames.shape[1] == 1 else borrower_channel
    if ch not in (0, 1) or isinstance(ch, bool):
        raise BrowserInputError("bad_wav", "stereo needs streaming.yaml channels.borrower_channel (0 or 1)")
    return resample(frames[:, ch], rate, sample_rate).astype(np.float32)


def read_wav(data: bytes) -> tuple[np.ndarray, int]:
    """Check a 16-bit PCM WAV held in memory -> (float64 frames of shape (n, channels), rate)."""
    bad = "only WAV files with 16-bit PCM audio are accepted"
    if len(data) > MAX_UPLOAD_BYTES:
        raise BrowserInputError("bad_wav", "the file is larger than 20 MB")
    if len(data) < 12 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise BrowserInputError("bad_wav", bad)
    fmt = None
    pcm = None
    pos = 12
    while pos + 8 <= len(data):
        cid, size = data[pos:pos + 4], struct.unpack("<I", data[pos + 4:pos + 8])[0]
        body = data[pos + 8:pos + 8 + size]
        if cid == b"fmt " and fmt is None:
            fmt = body
        elif cid == b"data" and pcm is None:
            pcm = body
        pos += 8 + size + (size & 1)
    if fmt is None or pcm is None or len(fmt) < 16:
        raise BrowserInputError("bad_wav", bad)
    code, channels, rate, _, align, bits = struct.unpack("<HHIIHH", fmt[:16])
    if code == 0xFFFE:  # WAVE_FORMAT_EXTENSIBLE: the sub-format must be PCM
        if len(fmt) < 40 or struct.unpack("<H", fmt[24:26])[0] != 1 or fmt[26:40] != _PCM_GUID_TAIL:
            raise BrowserInputError("bad_wav", bad)
    elif code != 1:
        raise BrowserInputError("bad_wav", bad)
    if bits != 16 or align != 2 * channels:
        raise BrowserInputError("bad_wav", bad)
    if channels not in (1, 2):
        raise BrowserInputError("bad_wav", "only mono or stereo WAV files are accepted")
    if not WAV_RATES[0] <= rate <= WAV_RATES[1]:
        raise BrowserInputError("bad_wav", f"the sample rate must be {WAV_RATES[0]} to {WAV_RATES[1]} Hz")
    frames = len(pcm) // align
    if frames == 0:
        raise BrowserInputError("bad_wav", "the file holds no audio")
    if frames > MAX_SESSION_S * rate:
        raise BrowserInputError("bad_wav", f"the file is longer than {MAX_SESSION_S:g} s")
    x = np.frombuffer(pcm[:frames * align], dtype="<i2").reshape(frames, channels).astype(np.float64) / 32768.0
    return x, int(rate)


class QueueSource:
    """AudioSource fed from another thread (the HTTP handler). ``read`` waits for the next chunk;
    it returns None (end of stream: the engine flushes) on :meth:`close` or after ``idle_s``
    without a chunk."""

    def __init__(self, idle_s: float = IDLE_TIMEOUT_S) -> None:
        self._q: queue.Queue[np.ndarray | None] = queue.Queue()
        self._idle = idle_s
        self.closed = False
        self.timed_out = False

    def put(self, samples: np.ndarray) -> None:
        if not self.closed:
            self._q.put(samples)

    def close(self) -> None:
        if not self.closed:
            self.closed = True
            self._q.put(None)

    def read(self) -> Chunk | None:
        try:
            item = self._q.get(timeout=self._idle)
        except queue.Empty:
            self.timed_out = self.closed = True
            return None
        if item is None:
            return None
        return Chunk(item, None)


# ============================================================================ the hub
class BrowserInput:
    """One browser session at a time (microphone or upload), on the checkpoint the server loaded."""

    def __init__(self, cfgs: Mapping[str, Any], model: Any, root: Any, checkpoint_id: str, *,
                 diagnostics: bool, model_input: str, notes: list[str], warmup_voiced_s: float | None,
                 idle_s: float = IDLE_TIMEOUT_S, new_engine: Callable[..., Any] | None = None) -> None:
        self.token = secrets.token_urlsafe(32)  # per run; embedded in the page, never logged
        self._cfgs, self._model, self._root = cfgs, model, root
        self._ckpt = checkpoint_id
        self._diagnostics, self._model_input = diagnostics, model_input
        self._notes, self._warm = list(notes), warmup_voiced_s
        self._idle = idle_s
        self._new_engine = new_engine or A.new_engine
        self.sample_rate = int(cfgs["data"]["audio"]["sample_rate_hz"])
        self.window_s = float(cfgs["model"]["window"]["length_s"])
        self.min_confidence = (cfgs["safety"].get("thresholds") or {}).get("min_confidence")
        self._bch = (cfgs["streaming"].get("channels") or {}).get("borrower_channel")
        self._names, self._covered, self._uncovered = A.state_coverage(cfgs["states_mapping"])
        self._lock = threading.Lock()
        self._session: Session | None = None
        self._source: QueueSource | None = None
        self._received = 0
        self.idle = Session(SessionInfo("idle", None, restartable=False, notes=[IDLE_NOTE]), _wait_producer)

    # ---- what the page needs to know (no path, no token)
    def info(self) -> dict[str, Any]:
        return {"available": True, "sample_rate_hz": self.sample_rate, "chunk_s": A.CHUNK_S,
                "max_chunk_bytes": max_chunk_bytes(self.sample_rate), "max_session_s": MAX_SESSION_S,
                "max_upload_bytes": MAX_UPLOAD_BYTES, "window_s": self.window_s,
                "min_confidence": self.min_confidence, "busy": self.busy()}

    def current(self) -> Session:
        with self._lock:
            return self._session or self.idle

    def busy(self) -> bool:
        s = self._session
        return s is not None and not s.status()["finished"]

    def _ctx(self) -> A.ClipContext:
        return A.ClipContext("a", A.SOURCE_ENGINE, self._ckpt, self._names, self._covered, self._uncovered,
                             self.window_s, None)

    def _engine(self) -> Any:
        return self._new_engine(self._cfgs, self._model, self._root, diagnostics=self._diagnostics,
                                model_input=self._model_input)

    def _claim(self) -> None:
        if self.busy():
            raise BrowserInputError("busy", "another session is running; stop it first")

    # ---- microphone
    def start_mic(self) -> Session:
        with self._lock:
            self._claim()
            src = QueueSource(self._idle)
            ctx = self._ctx()

            def producer(emit: Emit, stop: Callable[[], bool]) -> None:
                try:
                    A.run_engine_clip(self._engine(), src, ctx, emit, realtime=False, should_stop=stop)
                finally:
                    src.close()

            info = SessionInfo("engine", None, [{"clip": "a", "sentence_id": None, "checkpoint_id": self._ckpt}],
                               live=True, restartable=False, notes=[*self._notes, BROWSER_MIC_NOTE],
                               warmup_voiced_s=self._warm)
            sess = Session(info, producer)
            self._session, self._source, self._received = sess, src, 0
        sess.start()
        return sess

    def push(self, body: bytes) -> None:
        with self._lock:
            src = self._source
            if src is None or src.closed or not self.busy():
                raise BrowserInputError("not_running", "no microphone session is running")
            x = pcm16_chunk(body, self.sample_rate)
            if self._received + x.size > MAX_SESSION_S * self.sample_rate:
                src.close()  # the engine scores what it has (end-of-stream flush) and the session ends
                raise BrowserInputError("limit", f"session limit reached ({MAX_SESSION_S:g} s)")
            self._received += x.size
            src.put(x)

    # ---- uploaded file
    def upload(self, data: bytes) -> tuple[Session, int]:
        """Start playing an uploaded WAV; returns (session, the file's channel count)."""
        with self._lock:
            self._claim()
            frames, rate = read_wav(data)  # refused here, before any session
            channels = int(frames.shape[1])
            audio = [borrower_channel_of(frames, rate, self.sample_rate, self._bch)]
            del frames
            ctx = self._ctx()
            sr = self.sample_rate

            def producer(emit: Emit, stop: Callable[[], bool]) -> None:
                try:
                    A.run_engine_clip(self._engine(), A.file_source(audio[0], None, sr), ctx, emit, realtime=True,
                                      should_stop=stop)
                finally:
                    audio.clear()  # nothing is kept after the session

            info = SessionInfo("engine", None, [{"clip": "a", "sentence_id": None, "checkpoint_id": self._ckpt}],
                               live=False, restartable=False, notes=[*self._notes, UPLOAD_NOTE],
                               warmup_voiced_s=self._warm)
            sess = Session(info, producer)
            self._session, self._source, self._received = sess, None, 0
        sess.start()
        return sess, channels

    # ---- stop (either kind): the engine scores the final partial window, then the session ends
    def stop(self) -> bool:
        with self._lock:
            sess, src = self._session, self._source
            if sess is None or not self.busy():
                return False
            if src is not None:
                src.close()
            else:
                sess.stop(timeout=0.0)
        return True

    def shutdown(self) -> None:
        with self._lock:
            if self._source is not None:
                self._source.close()
            if self._session is not None:
                self._session.stop(timeout=0.0)


def _wait_producer(emit: Emit, stop: Callable[[], bool]) -> None:
    """The idle session: emits nothing until the server stops."""
    while not stop():
        time.sleep(0.2)
