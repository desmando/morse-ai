"""Keys Morse code over a CAT serial link by toggling RTS or DTR, and optionally
reads the operating frequency over Icom's CI-V protocol.

RTS/DTR line toggling is used for CW keying rather than CI-V commands because
hardware control-line transitions are near-instantaneous and rig-agnostic,
whereas a CI-V frame at 9600 baud takes ~8ms just to transmit.

CI-V frequency polling (command 0x03, 5-byte little-endian BCD, default address
0x94 for IC-7300) defensively discards echoed request frames when USB Echo Back
is enabled on the radio.
"""
import threading
import time
from collections.abc import Callable

import serial

from morse import text_to_key_elements  # noqa: F401 - re-exported for callers

CONTROLLER_ADDRESS = 0xE0
DEFAULT_CIV_ADDRESS = 0x94  # IC-7300 factory default - override if yours differs
READ_FREQ_CMD = 0x03
FREQ_BCD_BYTES = 5  # Modern 5-byte BCD format (non-legacy civ_731_mode)


def _bcd_le_to_freq(data: bytes) -> int:
    """Decode Icom little-endian BCD frequency bytes (2 decimal digits/byte) to Hz."""
    freq = 0
    for i, byte in enumerate(data):
        freq += (byte & 0x0F) * 10 ** (2 * i)
        freq += (byte >> 4) * 10 ** (2 * i + 1)
    return freq


class CatKeyer:
    def __init__(self, port: str, baudrate: int, bytesize: int, stopbits: float, parity: str,
                 key_line: str = "rts", civ_address: int = DEFAULT_CIV_ADDRESS,
                 dry_run: bool = False, log_fn: Callable[[str], None] = print):
        if key_line not in ("rts", "dtr"):
            raise ValueError(f"key_line must be 'rts' or 'dtr', got {key_line!r}")
        self.key_line = key_line
        self.civ_address = civ_address
        self.dry_run = dry_run
        self._log_fn = log_fn
        self._io_lock = threading.Lock()
        # Disable hardware flow control so it never fights manual RTS/DTR keying.
        self._conn = None if dry_run else serial.Serial(
            port=port, baudrate=baudrate, bytesize=bytesize, stopbits=stopbits, parity=parity,
            rtscts=False, dsrdtr=False, timeout=1,
        )

    def _set_key_line(self, on: bool):
        if self.dry_run:
            self._log_fn(f"[dry-run] {self.key_line.upper()} {'DOWN' if on else 'UP  '} @ {time.monotonic():.4f}")
            return
        with self._io_lock:
            if self._conn is None:
                return
            if self.key_line == "rts":
                self._conn.rts = on
            else:
                self._conn.dtr = on

    def key_down(self):
        self._set_key_line(True)

    def key_up(self):
        self._set_key_line(False)

    def send_text(self, text: str, wpm: float, timing_jitter: float = 0.08,
                  rng=None, abort_event: threading.Event | None = None):
        """Transmit `text` in Morse timing. Blocking — call from a worker thread.

        If `abort_event` is set partway through, stops at the next element
        boundary and guarantees key_up() in `finally`.
        """
        elements = text_to_key_elements(text, wpm, timing_jitter, rng)
        try:
            for duration, is_tone in elements:
                if abort_event is not None and abort_event.is_set():
                    break
                if is_tone:
                    self.key_down()
                    time.sleep(duration)
                    self.key_up()
                else:
                    time.sleep(duration)
        finally:
            self.key_up()

    def _civ_frame(self, command: bytes) -> bytes:
        return bytes([0xFE, 0xFE, self.civ_address, CONTROLLER_ADDRESS]) + command + bytes([0xFD])

    def _read_civ_frame(self, timeout: float) -> bytes:
        """Read one FE FE ... FD CI-V frame, re-syncing on leading noise."""
        deadline = time.monotonic() + timeout
        buf = bytearray()
        while time.monotonic() < deadline:
            byte = self._conn.read(1)
            if not byte:
                continue
            buf += byte
            idx = buf.rfind(b"\xfe\xfe")
            if idx > 0:
                buf = buf[idx:]
            if len(buf) >= 6 and buf[:2] == b"\xfe\xfe" and buf[-1] == 0xFD:
                return bytes(buf)
        raise TimeoutError(
            f"no complete CI-V frame received within {timeout}s - "
            f"check the radio is powered on, port/baud rate are correct, "
            f"and CI-V address (0x{self.civ_address:02x}) matches the radio"
        )

    def read_frequency(self, timeout: float = 1.0) -> int:
        """Return the radio's current VFO frequency in Hz (Icom CI-V only)."""
        if self.dry_run:
            self._log_fn("[dry-run] read_frequency -> 14074000 (placeholder)")
            return 14074000

        with self._io_lock:
            request = self._civ_frame(bytes([READ_FREQ_CMD]))
            self._conn.reset_input_buffer()
            self._conn.write(request)

            frame = self._read_civ_frame(timeout)
            if frame == request:
                # Discard our own echoed request if USB Echo Back is enabled.
                frame = self._read_civ_frame(timeout)

        if len(frame) < 5 + FREQ_BCD_BYTES + 1 or frame[4] != READ_FREQ_CMD:
            raise ValueError(f"unexpected CI-V response to frequency query: {frame.hex(' ')}")

        return _bcd_le_to_freq(frame[5:5 + FREQ_BCD_BYTES])

    def close(self):
        with self._io_lock:
            if self._conn is not None:
                if self.key_line == "rts":
                    self._conn.rts = False
                else:
                    self._conn.dtr = False
                self._conn.close()
                self._conn = None
