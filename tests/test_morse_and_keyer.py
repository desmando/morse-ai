import io
import random
import threading

import pytest

from inference.cat_keyer import CatKeyer, _bcd_le_to_freq
from morse import MORSE_CODE, char_elements, jitter_duration, text_to_key_elements


def test_morse_timing_ratios():
    # At 20 WPM, dot = 1.2 / 20 = 0.06s.
    elements = text_to_key_elements("E T", wpm=20.0, timing_jitter=0.0)
    # 'E' (dot=0.06, True), inter-word gap (7*dot=0.42, False), 'T' (dash=0.18, True)
    assert len(elements) == 3
    assert elements[0] == (pytest.approx(0.06), True)
    assert elements[1] == (pytest.approx(0.42), False)
    assert elements[2] == (pytest.approx(0.18), True)


def test_jitter_duration_clamped():
    rng = random.Random(42)
    for _ in range(200):
        d = jitter_duration(1.0, rng, amount=0.5)
        assert 0.5 <= d <= 1.5


def test_bcd_le_to_freq():
    # 14,074,000 Hz -> 00 40 07 14 00 in little-endian BCD
    assert _bcd_le_to_freq(bytes([0x00, 0x40, 0x07, 0x14, 0x00])) == 14_074_000
    # 7,030,500 Hz -> 00 05 03 07 00
    assert _bcd_le_to_freq(bytes([0x00, 0x05, 0x03, 0x07, 0x00])) == 7_030_500
    # 28,050,123 Hz -> 23 01 05 28 00
    assert _bcd_le_to_freq(bytes([0x23, 0x01, 0x05, 0x28, 0x00])) == 28_050_123


def test_cat_keyer_dry_run_uses_log_fn(capsys):
    logged = []
    keyer = CatKeyer("COM5", 9600, 8, 1, "N", key_line="rts", dry_run=True, log_fn=logged.append)
    keyer.send_text("E", wpm=600.0, timing_jitter=0.0)
    freq = keyer.read_frequency()
    captured = capsys.readouterr()

    assert captured.out == ""  # Never pollutes stdout inside TUI
    assert freq == 14_074_000
    assert any("RTS DOWN" in line for line in logged)
    assert any("RTS UP" in line for line in logged)


def test_cat_keyer_abort_stops_early():
    logged = []
    keyer = CatKeyer("COM5", 9600, 8, 1, "N", dry_run=True, log_fn=logged.append)
    abort = threading.Event()
    abort.set()
    keyer.send_text("CQ CQ CQ DE W1ABC K", wpm=20.0, timing_jitter=0.0, abort_event=abort)
    # Only the finally key_up() should have fired, no key_down events.
    assert not any("DOWN" in line for line in logged)
    assert any("UP" in line for line in logged)


class _FakeSerial:
    def __init__(self, rx_bytes: bytes):
        self._buf = io.BytesIO(rx_bytes)
        self.written = bytearray()
        self.rts = False
        self.dtr = False
        self.closed = False

    def reset_input_buffer(self):
        pass

    def write(self, data: bytes):
        self.written.extend(data)

    def read(self, n: int) -> bytes:
        return self._buf.read(n)

    def close(self):
        self.closed = True


def test_cat_keyer_civ_strips_echo_and_leading_noise():
    keyer = CatKeyer("COM5", 9600, 8, 1, "N", civ_address=0x94, dry_run=True)
    request = keyer._civ_frame(bytes([0x03]))
    # Leading garbage + echoed request + actual reply for 14.074 MHz
    reply = bytes([0xFE, 0xFE, 0xE0, 0x94, 0x03, 0x00, 0x40, 0x07, 0x14, 0x00, 0xFD])
    keyer.dry_run = False
    keyer._conn = _FakeSerial(b"\xaa\xbb" + request + reply)

    assert keyer.read_frequency(timeout=1.0) == 14_074_000
    keyer.close()
    assert keyer._conn is None
