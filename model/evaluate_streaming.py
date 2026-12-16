"""Evaluate a checkpoint on whole, continuous real-ARRL recordings via decode_stream.

Usage:
  python model/evaluate_streaming.py --checkpoint <path> --max-files-per-speed 2
"""
import argparse
import re
from pathlib import Path

import soundfile as sf

from dataprep.build_manifest import clean_transcript
from model.decoder import CWDecoder, cer, decode_stream, resolve_device, wer
from model.features import MODEL_SAMPLE_RATE, resample_to_model_rate
from paths import DATA_ROOT


def find_pairs(raw_dir: Path, max_files_per_speed: int):
    pairs = []
    for speed_dir in sorted(raw_dir.iterdir()):
        if not speed_dir.is_dir():
            continue
        mp3s = sorted(speed_dir.glob("*.mp3"))
        if max_files_per_speed:
            mp3s = mp3s[:max_files_per_speed]
        for mp3_path in mp3s:
            txt_path = Path(re.sub(r"_(\d+)WPM\.mp3$", r"_\1.txt", str(mp3_path), flags=re.IGNORECASE))
            if txt_path.exists():
                pairs.append((mp3_path, txt_path))
    return pairs


def main():
    parser = argparse.ArgumentParser(description="Evaluate a CW checkpoint on continuous ARRL recordings.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--raw-dir", default=str(DATA_ROOT / "raw" / "arrl"))
    parser.add_argument("--vocab", default=None,
                        help="optional vocab.txt override (normally read from checkpoint)")
    parser.add_argument("--max-files-per-speed", type=int, default=2,
                        help="0 = all files (sample for quicker runs)")
    parser.add_argument("--window-seconds", type=float, default=8.0)
    parser.add_argument("--stride-seconds", type=float, default=4.0)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--lm", default=None, metavar="PATH",
                        help="path to ham_char_lm.json to enable CTC beam search")
    parser.add_argument("--lm-weight", type=float, default=0.3)
    parser.add_argument("--beam-width", type=int, default=20)
    args = parser.parse_args()

    device = resolve_device(args.device)
    print(f"device: {device}")

    model, vocab = CWDecoder.from_checkpoint(args.checkpoint, device=device, vocab_path=args.vocab)

    lm = None
    if args.lm:
        from lm.ngram_lm import CharNgramLM
        lm = CharNgramLM.load(args.lm)
        print(f"LM: {args.lm} (weight={args.lm_weight}, beam={args.beam_width})")

    pairs = find_pairs(Path(args.raw_dir), args.max_files_per_speed)
    print(f"evaluating {len(pairs)} whole recordings\n")

    total_cer, total_wer, n = 0.0, 0.0, 0
    for mp3_path, txt_path in pairs:
        audio, sr = sf.read(mp3_path)
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        audio = resample_to_model_rate(audio, sr)
        ref = clean_transcript(txt_path.read_text(encoding="utf-8", errors="replace")).upper()
        if not ref:
            continue

        pred = decode_stream(
            audio, MODEL_SAMPLE_RATE, model, vocab, device,
            window_seconds=args.window_seconds, stride_seconds=args.stride_seconds,
            lm=lm, lm_weight=args.lm_weight, beam_width=args.beam_width,
        ).upper()
        c, w = cer(pred, ref), wer(pred, ref)
        total_cer += c
        total_wer += w
        n += 1
        print(f"{mp3_path.name}: CER {c:.4f}  WER {w:.4f}  ({len(audio) / MODEL_SAMPLE_RATE:.0f}s audio, {len(ref)} ref chars)")

    print(f"\nfiles evaluated: {n}")
    print(f"avg CER: {total_cer / max(n, 1):.4f}")
    print(f"avg WER: {total_wer / max(n, 1):.4f}")


if __name__ == "__main__":
    main()
