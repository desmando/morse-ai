from datetime import datetime, timezone
import json
import threading
import time

import numpy as np
import pytest
import soundfile as sf
from websockets.sync.server import serve as ws_serve

from dataprep.capture_tci import (
    NCDXF_BAND_FREQS_HZ,
    capture_from_tci,
    ncdxf_band_for_freq,
    ncdxf_beacon_for_utc,
)
from inference.tci_client import (
    SampleType,
    StreamType,
    TCIClient,
    build_tci_audio_frame,
    parse_tci_audio_frame,
    parse_tci_commands,
)
from model.features import MODEL_SAMPLE_RATE


@pytest.mark.parametrize("fmt", [SampleType.INT16, SampleType.INT24, SampleType.INT32, SampleType.FLOAT32])
def test_tci_audio_frame_roundtrip_all_formats(fmt):
    t = np.arange(480) / 48000.0
    mono = (0.5 * np.sin(2 * np.pi * 700.0 * t)).astype(np.float32)
    stereo = np.stack([mono, mono], axis=1).ravel()

    frame = build_tci_audio_frame(stereo, sample_rate=48000, receiver=0, sample_format=fmt, channels=2)
    parsed = parse_tci_audio_frame(frame, expected_receiver=0)
    assert parsed is not None
    out, sr = parsed
    assert sr == 48000
    assert out.shape == mono.shape
    np.testing.assert_allclose(out, mono, atol=1e-3)


def test_tci_audio_frame_filters_iq_and_wrong_receiver():
    tone = np.zeros(128, dtype=np.float32)
    iq = build_tci_audio_frame(tone, stream_type=StreamType.IQ_STREAM)
    rx1 = build_tci_audio_frame(tone, receiver=1, stream_type=StreamType.RX_AUDIO_STREAM)
    assert parse_tci_audio_frame(iq, expected_receiver=0) is None
    assert parse_tci_audio_frame(rx1, expected_receiver=0) is None
    assert parse_tci_audio_frame(b"short") is None


def test_parse_tci_commands():
    cmds = parse_tci_commands("protocol:ExpertSDR3,1.8; vfo:0,0,14100000; modulation:0,CW; ready;")
    assert cmds == [
        ("protocol", ["ExpertSDR3", "1.8"]),
        ("vfo", ["0", "0", "14100000"]),
        ("modulation", ["0", "CW"]),
        ("ready", []),
    ]


def test_ncdxf_beacon_schedule_rotation():
    assert ncdxf_band_for_freq(14_100_500) == "20m"
    assert ncdxf_band_for_freq(7_047_500) is None

    # At 00:00:00 UTC: slot 0 -> 20m = 4U1UN, 17m = YV5B
    t0 = datetime(2026, 6, 27, 0, 0, 2, tzinfo=timezone.utc)
    assert ncdxf_beacon_for_utc("20m", t0) == "4U1UN"
    assert ncdxf_beacon_for_utc("17m", t0) == "YV5B"
    assert ncdxf_beacon_for_utc(NCDXF_BAND_FREQS_HZ["20m"], t0) == "4U1UN"

    # At 00:00:10 UTC: slot 1 -> 20m = VE8AT, 17m = 4U1UN
    t1 = datetime(2026, 6, 27, 0, 0, 12, tzinfo=timezone.utc)
    assert ncdxf_beacon_for_utc("20m", t1) == "VE8AT"
    assert ncdxf_beacon_for_utc("17m", t1) == "4U1UN"


def test_tci_client_and_capture_against_loopback_server(tmp_path):
    received_commands: list[str] = []

    def handler(ws):
        ws.send("protocol:LocalMate,1.8;vfo:0,0,14100000;modulation:0,CW;ready;")
        t = np.arange(4800) / 48000.0  # 0.1s @ 48 kHz
        tone = (0.4 * np.sin(2 * np.pi * 700.0 * t)).astype(np.float32)
        stereo = np.stack([tone, tone], axis=1).ravel()
        audio_frame = build_tci_audio_frame(stereo, sample_rate=48000, receiver=0, channels=2)

        for msg in ws:
            received_commands.append(msg)
            if msg.startswith("audio_start:"):
                for _ in range(8):
                    ws.send(audio_frame)
                    time.sleep(0.01)
            elif msg.startswith("vfo:0,0,"):
                ws.send(msg)
            elif msg.startswith("audio_stop:"):
                break

    with ws_serve(handler, "127.0.0.1", 0) as server:
        host, port = server.socket.getsockname()[:2]
        srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
        srv_thread.start()
        url = f"ws://{host}:{port}"

        with TCIClient(url=url, receiver=0, enable_audio=True, allow_tx=True) as client:
            assert client.read_frequency(timeout=2.0) == 14_100_000
            assert client.mode == "CW"

            # Verify CW macro transmission and early abort.
            abort = threading.Event()
            abort.set()
            client.send_text("CQ DE W1ABC K", wpm=22, abort_event=abort)

            out_dir = tmp_path / "tci_out"
            manifest = tmp_path / "tci_manifest.csv"
            records = capture_from_tci(
                client, out_dir,
                duration_seconds=0.35, segment_seconds=0.25,
                ncdxf=True, manifest_out=manifest,
            )
            assert len(records) >= 1
            wav_path = out_dir / records[0]["abs_path"].split("/")[-1]
            audio, sr = sf.read(records[0]["abs_path"])
            assert sr == MODEL_SAMPLE_RATE
            assert len(audio) > 0
            assert records[0]["freq_hz"] == 14_100_000
            assert records[0]["band"] == "20m"
            assert records[0]["label"] != ""  # auto-labeled NCDXF beacon callsign
            assert manifest.exists()
            meta_lines = (out_dir / "capture_metadata.jsonl").read_text(encoding="utf-8").splitlines()
            assert json.loads(meta_lines[0])["band"] == "20m"
            assert wav_path.name == records[0]["abs_path"].split("/")[-1]

        server.shutdown()

    assert any(c.startswith("cw_macros_speed:22;") for c in received_commands)
    assert any(c.startswith("cw_macros:0,CQ DE W1ABC K;") for c in received_commands)
    assert any(c == "cw_macros_stop;" for c in received_commands)
