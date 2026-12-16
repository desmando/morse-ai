"""Real-time CW (Morse) decoder: capture audio from an input device and print
decoded text continuously.

Supports both PyTorch (.pt) checkpoints and self-contained ONNX (.onnx) exports
(ONNX inference runs on CPU via onnxruntime without requiring PyTorch).
"""
import argparse
import json
import queue
import sys
from pathlib import Path

import numpy as np
import sounddevice as sd

from model.ctc import decode_window_core
from model.features import MODEL_SAMPLE_RATE, resample_to_model_rate
from model.vocab import Vocab
from paths import DATA_ROOT


class ONNXDecoder:
    """Thin ONNX Runtime wrapper matching the predict_log_probs interface."""

    def __init__(self, onnx_path: str | Path):
        import onnxruntime as ort

        self.onnx_path = Path(onnx_path)
        self.session = ort.InferenceSession(str(self.onnx_path), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

    def load_embedded_vocab(self) -> Vocab | None:
        meta = self.session.get_modelmeta().custom_metadata_map
        if "vocab_chars" in meta:
            return Vocab(json.loads(meta["vocab_chars"]))
        sidecar = self.onnx_path.with_suffix(".vocab.json")
        if sidecar.exists():
            return Vocab(json.loads(sidecar.read_text(encoding="utf-8")))
        return None

    def predict_log_probs(self, features: np.ndarray) -> np.ndarray:
        return self.session.run(None, {self.input_name: features.astype(np.float32, copy=False)})[0]


def load_model(checkpoint_path: str | Path, vocab_path: str | Path | None = None,
               device: str = "cpu"):
    """Load either a .onnx export or a .pt checkpoint along with its Vocab.

    When vocab_path is None, reads vocab_chars embedded in the model/checkpoint
    and falls back to $MORSE_AI_DATA/manifests/vocab.txt for older files.
    """
    path = Path(checkpoint_path)
    if path.suffix.lower() == ".onnx":
        model = ONNXDecoder(path)
        if vocab_path is not None:
            vocab = Vocab.from_file(vocab_path)
        else:
            vocab = model.load_embedded_vocab() or Vocab.from_file(DATA_ROOT / "manifests" / "vocab.txt")
        return model, vocab

    from model.decoder import CWDecoder

    return CWDecoder.from_checkpoint(path, device=device, vocab_path=vocab_path)


def parse_device(device: str | None):
    """Convert numeric device index strings to ints for sounddevice."""
    if device is not None and device.lstrip("-").isdigit():
        return int(device)
    return device


class StreamDecoder:
    """Live, feed-incrementally counterpart to model.ctc.decode_stream.

    Uses overlapping windows with core-region trimming so characters straddling
    window boundaries aren't corrupted. Tracks the most recently detected tone
    frequency in `last_tone_hz` for UI display.
    """

    def __init__(self, model, vocab: Vocab, torch_device: str, sr: int,
                 window_seconds: float = 8.0, stride_seconds: float = 4.0,
                 lm=None, lm_weight: float = 0.3, beam_width: int = 20, top_k: int = 15):
        self.model = model
        self.vocab = vocab
        self.torch_device = torch_device
        self.sr = sr
        self.window_samples = int(window_seconds * sr)
        self.stride_samples = int(stride_seconds * sr)
        self.guard_seconds = (window_seconds - stride_seconds) / 2
        self.stride_seconds = stride_seconds
        self.lm = lm
        self.lm_weight = lm_weight
        self.beam_width = beam_width
        self.top_k = top_k
        self.buf = np.zeros(0, dtype=np.float32)
        self.stream_pos_samples = 0
        self.is_first = True
        self.last_tone_hz: float | None = None

    def feed(self, chunk: np.ndarray) -> str:
        self.buf = np.concatenate([self.buf, chunk])
        pieces = []
        while len(self.buf) >= self.window_samples:
            window_audio = self.buf[: self.window_samples]
            window_abs_start = self.stream_pos_samples / self.sr
            core_start = 0.0 if self.is_first else window_abs_start + self.guard_seconds
            core_end = window_abs_start + self.guard_seconds + self.stride_seconds
            text, tone_hz = decode_window_core(
                window_audio, window_abs_start, core_start, core_end,
                self.model, self.vocab, self.torch_device, self.sr,
                lm=self.lm, lm_weight=self.lm_weight,
                beam_width=self.beam_width, top_k=self.top_k,
                return_tone_freq=True,
            )
            self.last_tone_hz = tone_hz
            pieces.append(text)
            self.is_first = False
            self.buf = self.buf[self.stride_samples:]
            self.stream_pos_samples += self.stride_samples
        return "".join(pieces)

    def flush(self) -> str:
        if len(self.buf) == 0:
            return ""
        window_abs_start = self.stream_pos_samples / self.sr
        core_start = 0.0 if self.is_first else window_abs_start + self.guard_seconds
        core_end = window_abs_start + len(self.buf) / self.sr
        text, tone_hz = decode_window_core(
            self.buf, window_abs_start, core_start, core_end,
            self.model, self.vocab, self.torch_device, self.sr,
            lm=self.lm, lm_weight=self.lm_weight,
            beam_width=self.beam_width, top_k=self.top_k,
            return_tone_freq=True,
        )
        self.last_tone_hz = tone_hz
        self.buf = np.zeros(0, dtype=np.float32)
        return text


def iter_decoded_stream(device, decoder: StreamDecoder):
    """Capture audio from `device` and yield newly decoded text chunks."""
    device_info = sd.query_devices(device, "input")
    native_sr = int(device_info["default_samplerate"])

    audio_q: "queue.Queue[np.ndarray]" = queue.Queue()

    def callback(indata, frames, time_info, status):
        if status:
            print(f"[audio status: {status}]", file=sys.stderr)
        audio_q.put(indata[:, 0].copy())

    with sd.InputStream(device=device, channels=1, samplerate=native_sr,
                         dtype="float32", callback=callback):
        while True:
            chunk = resample_to_model_rate(audio_q.get(), native_sr)
            text = decoder.feed(chunk)
            if text:
                yield text


def main():
    parser = argparse.ArgumentParser(
        description="Real-time CW audio decoder from an input device (.pt or .onnx model)."
    )
    parser.add_argument("--checkpoint", help="path to a .pt checkpoint or .onnx model")
    parser.add_argument("--vocab", default=None,
                        help="optional vocab.txt override (normally read from the checkpoint/ONNX metadata)")
    parser.add_argument("--device", default=None, help="input device name or index (see --list-devices)")
    parser.add_argument("--window-seconds", type=float, default=8.0,
                        help="decode window length (match training clip length)")
    parser.add_argument("--stride-seconds", type=float, default=4.0,
                        help="window advance stride (window_seconds/2 gives clean stitching)")
    parser.add_argument("--torch-device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--lm", default=None, metavar="PATH",
                        help="path to ham_char_lm.json to enable beam search + LM decoding")
    parser.add_argument("--lm-weight", type=float, default=0.3)
    parser.add_argument("--beam-width", type=int, default=20)
    parser.add_argument("--list-devices", action="store_true")
    args = parser.parse_args()

    if args.list_devices:
        print(sd.query_devices())
        return

    if not args.checkpoint:
        parser.error("--checkpoint is required (unless using --list-devices)")

    model, vocab = load_model(args.checkpoint, args.vocab, args.torch_device)
    lm = None
    if args.lm:
        from lm.ngram_lm import CharNgramLM
        lm = CharNgramLM.load(args.lm)

    device = parse_device(args.device)
    device_info = sd.query_devices(device, "input")
    decoder = StreamDecoder(
        model, vocab, args.torch_device, MODEL_SAMPLE_RATE,
        window_seconds=args.window_seconds, stride_seconds=args.stride_seconds,
        lm=lm, lm_weight=args.lm_weight, beam_width=args.beam_width,
    )

    print(f"Listening on {device_info['name']!r} at {int(device_info['default_samplerate'])} Hz, "
          f"{args.window_seconds}s windows / {args.stride_seconds}s stride (Ctrl+C to stop) ...")

    try:
        for text in iter_decoded_stream(device, decoder):
            if text:
                print(text, end="", flush=True)
    except KeyboardInterrupt:
        print(decoder.flush(), end="", flush=True)
        print("\nstopped.")


if __name__ == "__main__":
    main()
