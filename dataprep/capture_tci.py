"""Capture real off-air HF CW audio + metadata directly from RemoteHamRadio
LocalMate (or any TCI-compatible SDR) over WebSockets (`ws://127.0.0.1:40001`).

Supports three workflows:
  1. General off-air recording (`--duration 300 --segment-seconds 30`):
     Saves 8 kHz mono WAVs + metadata JSONL (UTC timestamps, freq_hz, band, mode).
  2. NCDXF/IARU International Beacon Project auto-labeled capture (`--ncdxf`):
     Aligns to exact 10-second UTC slots on 14.100 / 18.110 / 21.150 / 24.930 /
     28.200 MHz and writes an auto-labeled manifest CSV (22 WPM beacon callsigns).
  3. W1AW scheduled broadcast presets (`--tune-w1aw 20m`):
     Tunes the TCI VFO to W1AW's official CW frequency and CW mode before recording.

Usage:
  morse-capture-tci --duration 120 --segment-seconds 30
  morse-capture-tci --ncdxf --band 20m --duration 180
  morse-capture-tci --tune-w1aw 40m --duration 600
"""
import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import numpy as np
import soundfile as sf

from inference.tci_client import DEFAULT_TCI_URL, TCIClient
from lm.adif_log import freq_to_band
from model.features import MODEL_SAMPLE_RATE
from paths import DATA_ROOT

# Official NCDXF/IARU International Beacon Project 18-beacon rotation (22 WPM).
NCDXF_BEACONS: tuple[str, ...] = (
    "4U1UN", "VE8AT", "W6WX", "KH6RS", "ZL6B", "VK6RBP",
    "JA2IGY", "RR9O", "VR2B", "4S7B", "ZS6DN", "5Z4B",
    "4X6TU", "OH2B", "CS3B", "LU4AA", "OA4B", "YV5B",
)

NCDXF_BAND_FREQS_HZ: dict[str, int] = {
    "20m": 14_100_000,
    "17m": 18_110_000,
    "15m": 21_150_000,
    "12m": 24_930_000,
    "10m": 28_200_000,
}

_NCDXF_ORDERED_BANDS = ("20m", "17m", "15m", "12m", "10m")

# Official ARRL W1AW CW broadcast frequencies (Hz).
W1AW_CW_FREQS_HZ: dict[str, int] = {
    "80m": 3_581_500,
    "40m": 7_047_500,
    "20m": 14_047_500,
    "17m": 18_097_500,
    "15m": 21_067_500,
    "10m": 28_067_500,
}


def ncdxf_band_for_freq(freq_hz: int | None, tolerance_hz: int = 3_000) -> str | None:
    """Return the NCDXF band name if `freq_hz` is within `tolerance_hz` of an IBP beacon frequency."""
    if freq_hz is None:
        return None
    for band, target_hz in NCDXF_BAND_FREQS_HZ.items():
        if abs(freq_hz - target_hz) <= tolerance_hz:
            return band
    return None


def ncdxf_beacon_for_utc(band_or_freq: str | int, when: datetime) -> str | None:
    """Return the scheduled NCDXF/IARU beacon callsign active at UTC datetime `when`."""
    if isinstance(band_or_freq, int):
        band = ncdxf_band_for_freq(band_or_freq)
    else:
        band = band_or_freq.lower()
    if band not in _NCDXF_ORDERED_BANDS:
        return None

    utc = when.astimezone(timezone.utc) if when.tzinfo else when.replace(tzinfo=timezone.utc)
    slot = (utc.minute % 3) * 6 + (utc.second // 10)
    band_idx = _NCDXF_ORDERED_BANDS.index(band)
    return NCDXF_BEACONS[(slot - band_idx) % len(NCDXF_BEACONS)]


def _save_segment(audio: np.ndarray, out_dir: Path, meta_path: Path,
                  *, prefix: str, seg_idx: int, freq_hz: int | None, mode: str | None,
                  utc_start: datetime, utc_end: datetime, label: str | None = None,
                  wpm: str = "") -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    stamp = utc_start.strftime("%Y%m%d_%H%M%S")
    suffix = f"_{label}" if label else ""
    wav_path = out_dir / f"{prefix}_{stamp}_{seg_idx:04d}{suffix}.wav"
    sf.write(wav_path, audio.astype(np.float32, copy=False), MODEL_SAMPLE_RATE)

    band = freq_to_band(freq_hz / 1e6) if freq_hz else ""
    try:
        rel_clip = wav_path.relative_to(DATA_ROOT).as_posix()
    except ValueError:
        rel_clip = wav_path.as_posix()

    record = {
        "clip_path": rel_clip,
        "abs_path": str(wav_path),
        "label": label or "",
        "wpm": wpm,
        "source": f"tci_{prefix}_{stamp}",
        "freq_hz": freq_hz,
        "band": band,
        "mode": mode or "",
        "utc_start": utc_start.isoformat(),
        "utc_end": utc_end.isoformat(),
        "duration_s": round(len(audio) / MODEL_SAMPLE_RATE, 3),
    }
    with open(meta_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
    return record


def capture_from_tci(client: TCIClient, out_dir: Path, *,
                     duration_seconds: float = 60.0,
                     segment_seconds: float = 10.0,
                     ncdxf: bool = False,
                     manifest_out: Path | None = None,
                     prefix: str = "rhr") -> list[dict]:
    """Record 8 kHz mono WAV segments from a connected `TCIClient`.

    In `--ncdxf` mode, flushes segments on exact 10-second UTC boundaries and
    auto-labels each segment with the scheduled NCDXF beacon callsign (22 WPM).
    """
    meta_path = out_dir / "capture_metadata.jsonl"
    records: list[dict] = []
    target_samples = max(1, int(segment_seconds * MODEL_SAMPLE_RATE))

    buf: list[np.ndarray] = []
    buf_samples = 0
    seg_start = datetime.now(timezone.utc)
    seg_slot = seg_start.second // 10
    end_monotonic = time.monotonic() + duration_seconds
    seg_idx = 0

    def _flush_buffer(now_utc: datetime) -> None:
        nonlocal buf, buf_samples, seg_start, seg_slot, seg_idx
        if buf_samples == 0:
            return
        audio = np.concatenate(buf)
        freq_hz = client.freq_hz
        mode = client.mode
        label = ncdxf_beacon_for_utc(freq_hz, seg_start) if (ncdxf and freq_hz is not None) else None
        rec = _save_segment(
            audio, out_dir, meta_path,
            prefix="ncdxf" if ncdxf else prefix,
            seg_idx=seg_idx,
            freq_hz=freq_hz,
            mode=mode,
            utc_start=seg_start,
            utc_end=now_utc,
            label=label,
            wpm="22" if label else "",
        )
        records.append(rec)
        seg_idx += 1
        buf = []
        buf_samples = 0
        seg_start = now_utc
        seg_slot = now_utc.second // 10

    for chunk in client.iter_audio_chunks(timeout=0.5, deadline=end_monotonic):
        now_utc = datetime.now(timezone.utc)
        if ncdxf and buf_samples > 0 and (now_utc.second // 10) != seg_slot:
            _flush_buffer(now_utc)

        buf.append(chunk)
        buf_samples += len(chunk)

        if not ncdxf and buf_samples >= target_samples:
            _flush_buffer(now_utc)

        if time.monotonic() >= end_monotonic:
            break

    _flush_buffer(datetime.now(timezone.utc))

    if manifest_out is not None and records:
        manifest_out.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = ["clip_path", "label", "wpm", "source", "freq_hz", "band", "utc_start"]
        with open(manifest_out, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for rec in records:
                writer.writerow({k: rec.get(k, "") for k in fieldnames})

    return records


def main():
    parser = argparse.ArgumentParser(
        description="Record real off-air HF CW audio and metadata via TCI (e.g. RHR LocalMate)."
    )
    parser.add_argument("--url", default=DEFAULT_TCI_URL,
                        help=f"TCI WebSocket URL (default: {DEFAULT_TCI_URL})")
    parser.add_argument("--receiver", type=int, default=0, help="TCI receiver index (default: 0)")
    parser.add_argument("--out-dir", default=str(DATA_ROOT / "raw" / "tci_captures"))
    parser.add_argument("--manifest-out", default=None,
                        help="optional CSV manifest path (recommended with --ncdxf)")
    parser.add_argument("--duration", type=float, default=120.0, help="total capture duration in seconds")
    parser.add_argument("--segment-seconds", type=float, default=30.0,
                        help="segment WAV length in seconds (ignored when --ncdxf is set)")
    parser.add_argument("--ncdxf", action="store_true",
                        help="align segments to 10s UTC slots and auto-label NCDXF/IARU beacons")
    parser.add_argument("--band", default=None, choices=list(NCDXF_BAND_FREQS_HZ.keys()),
                        help="with --ncdxf, tune the TCI VFO to this beacon band before recording")
    parser.add_argument("--tune-w1aw", default=None, choices=list(W1AW_CW_FREQS_HZ.keys()),
                        help="tune the TCI VFO to W1AW's CW frequency on this band before recording")
    parser.add_argument("--tune-hz", type=int, default=None,
                        help="optional explicit VFO frequency in Hz to tune before recording")
    parser.add_argument("--prefix", default="rhr", help="output WAV filename prefix")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    manifest_out = Path(args.manifest_out) if args.manifest_out else (
        out_dir / "ncdxf_manifest.csv" if args.ncdxf else None
    )

    with TCIClient(url=args.url, receiver=args.receiver, enable_audio=True, allow_tx=False) as client:
        if args.tune_hz is not None:
            client.set_frequency(args.tune_hz)
            client.set_mode("CW")
        elif args.tune_w1aw is not None:
            client.set_frequency(W1AW_CW_FREQS_HZ[args.tune_w1aw])
            client.set_mode("CW")
        elif args.ncdxf and args.band is not None:
            client.set_frequency(NCDXF_BAND_FREQS_HZ[args.band])
            client.set_mode("CW")

        # Give TCI a brief moment to report VFO frequency before saving first segment.
        try:
            freq = client.read_frequency(timeout=1.0)
            print(f"Connected to {args.url} @ {freq / 1e6:.4f} MHz (mode={client.mode or '?'})")
        except TimeoutError:
            print(f"Connected to {args.url} (VFO frequency not yet reported)")

        records = capture_from_tci(
            client, out_dir,
            duration_seconds=args.duration,
            segment_seconds=args.segment_seconds,
            ncdxf=args.ncdxf,
            manifest_out=manifest_out,
            prefix=args.prefix,
        )

    print(f"Captured {len(records)} segments into {out_dir}")
    if manifest_out is not None:
        print(f"Manifest written to {manifest_out}")


if __name__ == "__main__":
    main()
