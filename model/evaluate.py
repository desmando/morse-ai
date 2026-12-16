"""Evaluate a trained checkpoint's decode quality (CER/WER) on a held-out split.

Usage:
  python model/evaluate.py --checkpoint <path to decoder_epochNNN.pt> --max-clips 500
"""
import argparse

import torch
from torch.utils.data import DataLoader

from model.decoder import (
    CWDecoder,
    MorseClipDataset,
    cer,
    collate_batch,
    ctc_greedy_decode,
    load_manifest_rows,
    resolve_device,
    split_rows_by_source,
    wer,
)
from paths import DATA_ROOT


def main():
    parser = argparse.ArgumentParser(description="Evaluate a trained CW checkpoint on held-out clips.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--manifest", default=str(DATA_ROOT / "manifests" / "augmented_manifest.csv"))
    parser.add_argument("--vocab", default=None,
                        help="optional vocab.txt override (normally read from checkpoint)")
    parser.add_argument("--val-fraction", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-clips", type=int, default=500, help="cap held-out clips evaluated (0 = all)")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    args = parser.parse_args()

    device = resolve_device(args.device)
    print(f"device: {device}")

    model, vocab = CWDecoder.from_checkpoint(args.checkpoint, device=device, vocab_path=args.vocab)
    rows = load_manifest_rows(args.manifest)
    _, val_rows = split_rows_by_source(rows, args.val_fraction, args.seed)
    if args.max_clips:
        val_rows = val_rows[: args.max_clips]
    print(f"held-out clips: {len(val_rows)}")

    loader = DataLoader(MorseClipDataset(val_rows, vocab), batch_size=args.batch_size,
                        shuffle=False, collate_fn=collate_batch)

    total_cer, total_wer, n = 0.0, 0.0, 0
    examples = []
    with torch.no_grad():
        for features, targets, _input_lengths, target_lengths in loader:
            log_probs = model(features.to(device))
            preds = ctc_greedy_decode(log_probs.cpu(), vocab)

            offset = 0
            for i, pred in enumerate(preds):
                tlen = int(target_lengths[i])
                ref = vocab.decode(targets[offset: offset + tlen].tolist())
                offset += tlen
                total_cer += cer(pred, ref)
                total_wer += wer(pred, ref)
                n += 1
                if len(examples) < 5:
                    examples.append((ref, pred))

    print(f"clips evaluated: {n}")
    print(f"avg CER: {total_cer / max(n, 1):.4f}")
    print(f"avg WER: {total_wer / max(n, 1):.4f}")
    print("\nsample predictions (ref -> pred):")
    for ref, pred in examples:
        print(f"  {ref!r} -> {pred!r}")


if __name__ == "__main__":
    main()
