"""Sanity-check an ONNX export against the original PyTorch checkpoint and report
streaming CPU throughput against a real recording.

Usage:
  python export/benchmark_export.py --checkpoint <path> --onnx <path> --audio <real .mp3/.wav>
"""
import argparse
import time

import soundfile as sf

from inference.realtime_decode import ONNXDecoder
from model.decoder import CWDecoder, decode_stream
from model.features import MODEL_SAMPLE_RATE, resample_to_model_rate


def run_benchmark(name: str, model, audio, sr, vocab, window_seconds=8.0, stride_seconds=4.0):
    t0 = time.time()
    text = decode_stream(audio, sr, model, vocab, "cpu",
                         window_seconds=window_seconds, stride_seconds=stride_seconds)
    wall = time.time() - t0
    audio_seconds = len(audio) / sr
    rtf = audio_seconds / wall if wall > 0 else float("inf")
    print(f"\n=== {name} ===")
    print(f"  audio: {audio_seconds:.1f}s, wall time: {wall:.2f}s, real-time factor: {rtf:.1f}x")
    print(f"  decoded ({len(text)} chars): {text[:200]!r}{'...' if len(text) > 200 else ''}")
    return text, rtf


def main():
    parser = argparse.ArgumentParser(description="Benchmark and verify an ONNX export against PyTorch.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--onnx", required=True)
    parser.add_argument("--audio", required=True)
    parser.add_argument("--window-seconds", type=float, default=8.0)
    parser.add_argument("--stride-seconds", type=float, default=4.0)
    args = parser.parse_args()

    audio, sr = sf.read(args.audio)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    audio = resample_to_model_rate(audio, sr)
    sr = MODEL_SAMPLE_RATE
    print(f"benchmarking against {args.audio} ({len(audio) / sr:.1f}s @ {sr} Hz)")

    pt_model, vocab = CWDecoder.from_checkpoint(args.checkpoint, device="cpu")
    pt_text, _ = run_benchmark("PyTorch / CPU", pt_model, audio, sr, vocab,
                               args.window_seconds, args.stride_seconds)

    onnx_model = ONNXDecoder(args.onnx)
    onnx_text, _ = run_benchmark("ONNX / CPU EP", onnx_model, audio, sr, vocab,
                                 args.window_seconds, args.stride_seconds)

    print("\nMATCH" if pt_text == onnx_text else "\nMISMATCH - investigate before trusting the export")


if __name__ == "__main__":
    main()
