"""Build an accurately-aligned training manifest from real ARRL/ON6ZQ recordings
using CTC Viterbi forced alignment instead of proportional chars/sec slicing.

`build_manifest.py` slices transcripts by assuming uniform characters-per-second,
which routinely cuts mid-word on real recordings. This script runs a trained
checkpoint (e.g. a clean synthetic model) over each continuous recording,
recovers exact per-character frame spans with `ctc_forced_align()`, and cuts
clips strictly at character boundaries (reusing `slice_into_clips()`).

Usage:
  python dataprep/realign_manifest.py --checkpoint <clean_model.pt> --clip-seconds 8.0
"""
import argparse
import csv
from pathlib import Path
import re

import numpy as np
import soundfile as sf
import torch

from dataprep.build_manifest import clean_transcript
from dataprep.synthesize_morse_audio import slice_into_clips
from model.ctc import ctc_forced_align
from model.decoder import CWDecoder, resolve_device
from model.features import HOP_SAMPLES, MODEL_SAMPLE_RATE, extract_features, resample_to_model_rate
from model.vocab import Vocab
from paths import DATA_ROOT


def align_recording_to_char_spans(audio: np.ndarray, sr: int, text: str,
                                  model, vocab: Vocab, device: str) -> list[tuple[str, float, float]]:
    """Run CTC forced alignment on `audio` against `text`, returning [(char, start_s, end_s), ...]."""
    filtered_chars = [c for c in text.upper() if c in vocab.char_to_idx]
    if not filtered_chars:
        return []
    target_indices = [vocab.char_to_idx[c] for c in filtered_chars]

    features = extract_features(audio, sr)
    if features.shape[0] < len(target_indices):
        return []

    if hasattr(model, "predict_log_probs"):
        log_probs = model.predict_log_probs(features[np.newaxis, :, :])[0]
    else:
        with torch.no_grad():
            x = torch.from_numpy(features).unsqueeze(0).to(device)
            log_probs = model(x)[0].cpu().numpy()

    spans_frames = ctc_forced_align(log_probs, target_indices)
    hop_s = HOP_SAMPLES / sr
    total_s = len(audio) / sr

    char_spans: list[tuple[str, float, float]] = []
    for ch, (f0, f1) in zip(filtered_chars, spans_frames, strict=True):
        if f0 is None or f1 is None:
            continue
        start_s = max(0.0, f0 * hop_s)
        end_s = min(total_s, (f1 + 1) * hop_s)
        char_spans.append((ch, start_s, end_s))
    return char_spans


def main():
    parser = argparse.ArgumentParser(description="Cut real CW recordings into forced-aligned clips.")
    parser.add_argument("--checkpoint", required=True, help="trained .pt checkpoint for forced alignment")
    parser.add_argument("--vocab", default=None, help="optional vocab.txt override")
    parser.add_argument("--raw-dir", default=str(DATA_ROOT / "raw" / "arrl"))
    parser.add_argument("--clips-dir", default=str(DATA_ROOT / "processed" / "aligned_clips"))
    parser.add_argument("--manifest-out", default=str(DATA_ROOT / "manifests" / "aligned_clips_manifest.csv"))
    parser.add_argument("--clip-seconds", type=float, default=8.0)
    parser.add_argument("--min-label-chars", type=int, default=5)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    args = parser.parse_args()

    device = resolve_device(args.device)
    model, vocab = CWDecoder.from_checkpoint(args.checkpoint, device=device, vocab_path=args.vocab)

    raw_dir = Path(args.raw_dir)
    clips_dir = Path(args.clips_dir)
    manifest_path = Path(args.manifest_out)
    clips_dir.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    for mp3_path in sorted(raw_dir.rglob("*.mp3")):
        txt_path_str, n_subs = re.subn(r"_(\d+)WPM\.mp3$", r"_\1.txt", str(mp3_path), flags=re.IGNORECASE)
        if n_subs == 0:
            continue
        txt_path = Path(txt_path_str)
        if not txt_path.exists():
            continue

        audio, sr = sf.read(mp3_path)
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        audio = resample_to_model_rate(audio, sr)
        text = clean_transcript(txt_path.read_text(encoding="utf-8", errors="replace"))
        if not text:
            continue

        char_spans = align_recording_to_char_spans(audio, MODEL_SAMPLE_RATE, text, model, vocab, device)
        if not char_spans:
            print(f"  could not align {mp3_path.name}, skipping")
            continue

        speed_dir = mp3_path.parent.name
        out_dir = clips_dir / speed_dir
        out_dir.mkdir(parents=True, exist_ok=True)

        kept = 0
        for i, (clip_audio, label) in enumerate(
            slice_into_clips(audio, char_spans, MODEL_SAMPLE_RATE, args.clip_seconds)
        ):
            label = label.strip()
            if len(label) < args.min_label_chars:
                continue
            clip_path = out_dir / f"{mp3_path.stem}_al{i:03d}.wav"
            sf.write(clip_path, clip_audio, MODEL_SAMPLE_RATE)
            rows.append({
                "clip_path": clip_path.relative_to(DATA_ROOT).as_posix(),
                "label": label,
                "wpm": speed_dir,
                "source": mp3_path.name,
            })
            kept += 1

        print(f"{mp3_path.name}: aligned {len(char_spans)} chars -> {kept} clips")

    with open(manifest_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["clip_path", "label", "wpm", "source"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote {len(rows)} forced-aligned clips to {manifest_path}")


if __name__ == "__main__":
    main()
