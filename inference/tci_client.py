"""TCI (Transceiver Control Interface) WebSocket client for RemoteHamRadio
LocalMate (`ws://127.0.0.1:40001`) and TCI-compatible SDRs (ExpertSDR3, etc.).

Over a single local WebSocket connection (no virtual soundcards or virtual
serial ports required), TCI provides:
  - Binary RX audio frames (64-byte uint32 header + raw PCM payload)
  - Live VFO frequency & mode tracking and programmatic tuning
  - CW text-macro transmission (`cw_macros_speed`, `cw_macros`, `cw_macros_stop`)

Protocol reference: Expert Electronics TCI specification (64-byte Stream header,
StreamType.RX_AUDIO_STREAM = 1, SampleType INT16=0/INT24=1/INT32=2/FLOAT32=3).
"""
from collections.abc import Iterator
from enum import IntEnum
import queue
import struct
import threading
import time

import numpy as np

from model.features import MODEL_SAMPLE_RATE, resample_to_model_rate

TCI_HEADER_FMT = "<16I"
TCI_HEADER_SIZE = struct.calcsize(TCI_HEADER_FMT)  # 64 bytes
DEFAULT_TCI_URL = "ws://127.0.0.1:40001"


class StreamType(IntEnum):
    IQ_STREAM = 0
    RX_AUDIO_STREAM = 1
    TX_AUDIO_STREAM = 2
    TX_CHRONO = 3
    LINEOUT_STREAM = 4


class SampleType(IntEnum):
    INT16 = 0
    INT24 = 1
    INT32 = 2
    FLOAT32 = 3


def build_tci_audio_frame(audio: np.ndarray, sample_rate: int = 48000, *,
                          receiver: int = 0, sample_format: SampleType = SampleType.FLOAT32,
                          stream_type: StreamType = StreamType.RX_AUDIO_STREAM,
                          channels: int = 1, count: int = 0) -> bytes:
    """Pack a NumPy audio array into a TCI binary Stream frame (64-byte header + payload)."""
    arr = np.asarray(audio)
    if sample_format == SampleType.FLOAT32:
        payload = arr.astype("<f4", copy=False).tobytes()
        n_samples = arr.size
    elif sample_format == SampleType.INT16:
        scaled = np.clip(arr, -1.0, 1.0) * 32767.0
        payload = scaled.astype("<i2").tobytes()
        n_samples = arr.size
    elif sample_format == SampleType.INT32:
        scaled = np.clip(arr, -1.0, 1.0) * 2147483647.0
        payload = scaled.astype("<i4").tobytes()
        n_samples = arr.size
    elif sample_format == SampleType.INT24:
        scaled = np.clip(arr.ravel(), -1.0, 1.0) * 8388607.0
        ints = scaled.astype("<i4")
        raw = ints.view(np.uint8).reshape(-1, 4)[:, :3]
        payload = raw.tobytes()
        n_samples = arr.size
    else:
        raise ValueError(f"unsupported TCI sample format: {sample_format}")

    header = struct.pack(
        TCI_HEADER_FMT,
        receiver,
        int(sample_rate),
        int(sample_format),
        0,  # codec
        0,  # crc
        int(n_samples),
        int(stream_type),
        int(channels),
        int(count),
        0, 0, 0, 0, 0, 0, 0,  # reserved[7]
    )
    return header + payload


def parse_tci_audio_frame(data: bytes, expected_receiver: int = 0) -> tuple[np.ndarray, int] | None:
    """Decode one TCI binary WebSocket frame into (mono_float32_audio, sample_rate).

    Returns None if the frame is not an RX_AUDIO_STREAM for `expected_receiver`.
    """
    if len(data) <= TCI_HEADER_SIZE:
        return None
    fields = struct.unpack_from(TCI_HEADER_FMT, data, 0)
    receiver, sample_rate, sample_format, _codec, _crc, _length, stream_type, channels, _count = fields[:9]
    if stream_type != StreamType.RX_AUDIO_STREAM or receiver != expected_receiver:
        return None
    if sample_rate <= 0:
        return None

    payload = data[TCI_HEADER_SIZE:]
    if sample_format == SampleType.FLOAT32:
        n = len(payload) // 4
        if n == 0:
            return None
        samples = np.frombuffer(payload[: n * 4], dtype="<f4").astype(np.float32, copy=True)
    elif sample_format == SampleType.INT16:
        n = len(payload) // 2
        if n == 0:
            return None
        samples = np.frombuffer(payload[: n * 2], dtype="<i2").astype(np.float32) / 32768.0
    elif sample_format == SampleType.INT32:
        n = len(payload) // 4
        if n == 0:
            return None
        samples = np.frombuffer(payload[: n * 4], dtype="<i4").astype(np.float32) / 2147483648.0
    elif sample_format == SampleType.INT24:
        n = len(payload) // 3
        if n == 0:
            return None
        raw = np.frombuffer(payload[: n * 3], dtype=np.uint8).reshape(n, 3)
        # Sign-extend 24-bit little-endian into 32-bit signed integers.
        padded = np.zeros((n, 4), dtype=np.uint8)
        padded[:, :3] = raw
        padded[:, 3] = np.where(raw[:, 2] & 0x80, 0xFF, 0x00)
        samples = padded.view("<i4").ravel().astype(np.float32) / 8388608.0
    else:
        return None

    ch = max(1, int(channels))
    if ch > 1:
        usable = (len(samples) // ch) * ch
        if usable == 0:
            return None
        samples = samples[:usable].reshape(-1, ch).mean(axis=1)

    return samples, int(sample_rate)


def parse_tci_commands(message: str) -> list[tuple[str, list[str]]]:
    """Parse one or more semicolon-delimited TCI text commands into [(cmd, [args...]), ...]."""
    results: list[tuple[str, list[str]]] = []
    for raw in message.split(";"):
        stmt = raw.strip()
        if not stmt:
            continue
        if ":" in stmt:
            name, arg_str = stmt.split(":", 1)
            args = [a.strip() for a in arg_str.split(",")]
            results.append((name.strip().lower(), args))
        else:
            results.append((stmt.lower(), []))
    return results


class TCIClient:
    """Thread-safe synchronous TCI WebSocket client for RHR LocalMate and SDRs.

    Implements the same `read_frequency()` and `send_text()` interface as
    `CatKeyer`/`RigctldClient`, plus `iter_audio_chunks()` for 8 kHz RX audio.
    """

    def __init__(self, url: str = DEFAULT_TCI_URL, receiver: int = 0,
                 enable_audio: bool = True, allow_tx: bool = True,
                 open_timeout: float = 5.0):
        self.url = url
        self.receiver = receiver
        self.enable_audio = enable_audio
        self.allow_tx = allow_tx
        self.open_timeout = open_timeout

        self.freq_hz: int | None = None
        self.mode: str | None = None
        self.native_sample_rate: int | None = None
        self.protocol: str | None = None
        self._lock = threading.RLock()
        self._send_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._freq_event = threading.Event()
        self._audio_q: "queue.Queue[np.ndarray | None]" = queue.Queue()
        self._ws = None
        self._reader_thread: threading.Thread | None = None
        self._last_error: Exception | None = None

    def connect(self) -> "TCIClient":
        try:
            from websockets.sync.client import connect as ws_connect
        except ImportError as exc:
            raise RuntimeError(
                "TCI support requires `websockets` — install with: pip install -e '.[tci]'"
            ) from exc

        self._stop_event.clear()
        self._ws = ws_connect(self.url, open_timeout=self.open_timeout, max_size=None)
        self._reader_thread = threading.Thread(target=self._reader_loop, daemon=True)
        self._reader_thread.start()

        # Request initial state and optionally start RX audio streaming.
        self.send_command(f"vfo:{self.receiver},0")
        self.send_command(f"modulation:{self.receiver}")
        if self.enable_audio:
            self.send_command(f"audio_start:{self.receiver}")
        return self

    def __enter__(self) -> "TCIClient":
        return self.connect()

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def send_command(self, cmd: str) -> None:
        statement = cmd if cmd.endswith(";") else f"{cmd};"
        with self._send_lock:
            if self._ws is None:
                raise ConnectionError("TCI WebSocket is not connected")
            self._ws.send(statement)

    def _handle_text_message(self, message: str) -> None:
        for name, args in parse_tci_commands(message):
            with self._lock:
                if name == "vfo" and len(args) >= 3:
                    try:
                        rx, vfo_idx, hz = int(args[0]), int(args[1]), int(float(args[2]))
                    except ValueError:
                        continue
                    if rx == self.receiver and vfo_idx == 0:
                        self.freq_hz = hz
                        self._freq_event.set()
                elif name == "modulation" and len(args) >= 2:
                    try:
                        rx = int(args[0])
                    except ValueError:
                        continue
                    if rx == self.receiver:
                        self.mode = args[1].upper()
                elif name == "protocol" and args:
                    self.protocol = ",".join(args)

    def _reader_loop(self) -> None:
        try:
            while not self._stop_event.is_set() and self._ws is not None:
                msg = self._ws.recv()
                if isinstance(msg, bytes):
                    parsed = parse_tci_audio_frame(msg, expected_receiver=self.receiver)
                    if parsed is not None:
                        audio, sr = parsed
                        with self._lock:
                            self.native_sample_rate = sr
                        resampled = resample_to_model_rate(audio, sr, MODEL_SAMPLE_RATE)
                        if len(resampled) > 0:
                            self._audio_q.put(resampled)
                elif isinstance(msg, str):
                    self._handle_text_message(msg)
        except Exception as exc:
            if not self._stop_event.is_set():
                self._last_error = exc
        finally:
            self._audio_q.put(None)  # sentinel so iter_audio_chunks() unblocks cleanly

    def read_frequency(self, timeout: float = 1.0) -> int:
        """Return the latest VFO frequency in Hz (querying TCI if not yet cached)."""
        with self._lock:
            if self.freq_hz is not None:
                return self.freq_hz
        self._freq_event.clear()
        self.send_command(f"vfo:{self.receiver},0")
        if self._freq_event.wait(timeout=timeout):
            with self._lock:
                if self.freq_hz is not None:
                    return self.freq_hz
        raise TimeoutError(f"no TCI vfo frequency received from {self.url} within {timeout}s")

    def set_frequency(self, freq_hz: int) -> None:
        self.send_command(f"vfo:{self.receiver},0,{int(freq_hz)}")

    def set_mode(self, mode: str) -> None:
        self.send_command(f"modulation:{self.receiver},{mode.upper()}")

    def send_text(self, text: str, wpm: float, timing_jitter: float = 0.0,
                  rng=None, abort_event: threading.Event | None = None) -> None:
        """Transmit CW text via TCI `cw_macros` (supported by RHR LocalMate)."""
        if not self.allow_tx:
            raise RuntimeError("TCI client is configured receive-only (allow_tx=False)")
        clean = " ".join(text.upper().split())
        if not clean:
            return
        speed = max(5, min(60, int(round(wpm))))
        self.send_command(f"cw_macros_speed:{speed}")
        self.send_command(f"cw_macros:{self.receiver},{clean}")
        # Estimate TX duration so callers/abort_event behave consistently with CatKeyer.
        est_seconds = max(0.2, len(clean) * (1.2 / max(speed, 5)) * 10.0 * 0.5)
        deadline = time.monotonic() + est_seconds
        while time.monotonic() < deadline:
            if abort_event is not None and abort_event.is_set():
                self.send_command("cw_macros_stop")
                return
            time.sleep(0.05)

    def iter_audio_chunks(self, timeout: float | None = None,
                          deadline: float | None = None) -> Iterator[np.ndarray]:
        """Yield resampled 8 kHz mono float32 audio chunks until closed, disconnected, or `deadline`."""
        while not self._stop_event.is_set():
            if deadline is not None and time.monotonic() >= deadline:
                break
            wait = timeout
            if deadline is not None:
                remaining = max(0.01, deadline - time.monotonic())
                wait = remaining if wait is None else min(wait, remaining)
            try:
                chunk = self._audio_q.get(timeout=wait)
            except queue.Empty:
                if self._last_error is not None:
                    raise self._last_error from None
                if deadline is not None and time.monotonic() >= deadline:
                    break
                continue
            if chunk is None:
                if self._last_error is not None and not self._stop_event.is_set():
                    raise self._last_error
                break
            yield chunk

    def close(self) -> None:
        self._stop_event.set()
        ws = self._ws
        if ws is not None:
            try:
                if self.enable_audio:
                    self.send_command(f"audio_stop:{self.receiver}")
            except Exception:
                pass
            try:
                ws.close()
            except Exception:
                pass
            self._ws = None
        if self._reader_thread is not None and self._reader_thread.is_alive():
            self._reader_thread.join(timeout=1.0)
