"""Real-time CW (Morse) decoder: capture audio from an input device or replay a
recorded audio file, run it through a .onnx or .pt model, and yield decoded text.

ONNX inference runs on CPU via onnxruntime without requiring PyTorch.
"""
import argparse
from collections.abc import Callable
import json
import math
import queue
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

from model.ctc import decode_window_core, dedup_seam_chars
from model.features import MODEL_SAMPLE_RATE, resample_to_model_rate
from model.vocab import Vocab
from paths import DATA_ROOT


def rms_dbfs(chunk: np.ndarray) -> float:
    """Return the RMS level of a float audio chunk in dBFS (floored at -96 dB)."""
    if len(chunk) == 0:
        return -96.0
    rms = float(np.sqrt(np.mean(np.square(chunk, dtype=np.float64))))
    if rms <= 1e-5:
        return -96.0
    return max(-96.0, 20.0 * math.log10(rms))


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
    window boundaries aren't corrupted. Tracks `last_tone_hz`, `last_rms_db`,
    and `noise_floor_db` for live diagnostics, supports optional fixed or
    adaptive silence-triggered early flushing, and offers a side-effect-free
    `peek_preview()` for tentative live UI display.
    """

    def __init__(self, model, vocab: Vocab, torch_device: str, sr: int,
                 window_seconds: float = 8.0, stride_seconds: float = 4.0,
                 lm=None, lm_weight: float = 0.3, beam_width: int = 20, top_k: int = 15,
                 silence_flush_seconds: float = 0.0, silence_threshold_db: float = -45.0,
                 adaptive_silence_margin_db: float | None = None,
                 tone_hz: float | None = None, tone_lock_bw_hz: float = 150.0,
                 min_tone_snr_db: float | None = None, lm_beta: float = 0.0,
                 lexicon: set[str] | None = None, lexicon_bonus: float = 0.0):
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
        self.lm_beta = lm_beta
        self.beam_width = beam_width
        self.top_k = top_k
        self.tone_hz = tone_hz
        self.tone_lock_bw_hz = tone_lock_bw_hz
        self.min_tone_snr_db = min_tone_snr_db
        self.lexicon = lexicon
        self.lexicon_bonus = lexicon_bonus
        self.silence_flush_samples = int(max(0.0, silence_flush_seconds) * sr)
        self.silence_threshold_db = silence_threshold_db
        self.adaptive_silence_margin_db = adaptive_silence_margin_db
        self._min_flush_samples = int(0.5 * sr)
        self._has_signal_in_buf = False
        self._trailing_silence_samples = 0
        self._prefix_tail = ""
        self._last_emitted_char: tuple[str, float] | None = None
        self.buf = np.zeros(0, dtype=np.float32)
        self.stream_pos_samples = 0
        self.is_first = True
        self.last_tone_hz: float | None = None
        self.last_rx_wpm: float | None = None
        self.last_rms_db: float | None = None
        self.noise_floor_db: float | None = None

    def _effective_silence_threshold(self, chunk_db: float) -> float:
        if self.adaptive_silence_margin_db is None:
            return self.silence_threshold_db
        if self.noise_floor_db is None:
            self.noise_floor_db = chunk_db
        elif chunk_db < self.noise_floor_db:
            # Drop quickly during quiet pauses to track the true noise floor.
            self.noise_floor_db = 0.5 * self.noise_floor_db + 0.5 * chunk_db
        else:
            # Drift upward slowly so sustained band noise adjusts without CW bursts raising it.
            self.noise_floor_db = 0.98 * self.noise_floor_db + 0.02 * chunk_db
        return self.noise_floor_db + self.adaptive_silence_margin_db

    def _update_rx_wpm(self, est_wpm: float | None) -> None:
        if est_wpm is None:
            return
        if self.last_rx_wpm is None:
            self.last_rx_wpm = est_wpm
        else:
            self.last_rx_wpm = 0.6 * self.last_rx_wpm + 0.4 * est_wpm

    def feed(self, chunk: np.ndarray) -> str:
        chunk = np.asarray(chunk, dtype=np.float32)
        if len(chunk) == 0:
            return ""

        chunk_db = rms_dbfs(chunk)
        self.last_rms_db = chunk_db
        threshold_db = self._effective_silence_threshold(chunk_db)
        if chunk_db >= threshold_db:
            self._has_signal_in_buf = True
            self._trailing_silence_samples = 0
        elif self._has_signal_in_buf:
            self._trailing_silence_samples += len(chunk)

        self.buf = np.concatenate([self.buf, chunk])
        pieces = []
        while len(self.buf) >= self.window_samples:
            window_audio = self.buf[: self.window_samples]
            window_abs_start = self.stream_pos_samples / self.sr
            core_start = 0.0 if self.is_first else window_abs_start + self.guard_seconds
            core_end = window_abs_start + self.guard_seconds + self.stride_seconds
            core_chars, tone_hz, est_wpm = decode_window_core(
                window_audio, window_abs_start, core_start, core_end,
                self.model, self.vocab, self.torch_device, self.sr,
                lm=self.lm, lm_weight=self.lm_weight,
                beam_width=self.beam_width, top_k=self.top_k,
                return_details=True,
                tone_hz=self.tone_hz, tone_lock_bw_hz=self.tone_lock_bw_hz,
                min_tone_snr_db=self.min_tone_snr_db, lm_beta=self.lm_beta,
                initial_prefix=self._prefix_tail,
                lexicon=self.lexicon, lexicon_bonus=self.lexicon_bonus,
            )
            self.last_tone_hz = tone_hz
            self._update_rx_wpm(est_wpm)
            core_chars = dedup_seam_chars(self._last_emitted_char, core_chars)
            if core_chars:
                self._last_emitted_char = core_chars[-1]
            text = "".join(ch for ch, _ in core_chars)
            if text:
                self._prefix_tail = (self._prefix_tail + text)[-16:]
            pieces.append(text)
            self.is_first = False
            self.buf = self.buf[self.stride_samples:]
            self.stream_pos_samples += self.stride_samples

        # Optional low-latency flush after an active transmission goes quiet.
        if (
            self.silence_flush_samples > 0
            and self._has_signal_in_buf
            and self._trailing_silence_samples >= self.silence_flush_samples
            and len(self.buf) >= self._min_flush_samples
        ):
            flushed = self.flush()
            if flushed:
                pieces.append(flushed)
            self.is_first = True
            self.stream_pos_samples = 0
            self._last_emitted_char = None

        return "".join(pieces)

    def peek_preview(self) -> str:
        """Side-effect-free fast greedy preview of uncommitted audio in `self.buf`."""
        if len(self.buf) < self._min_flush_samples:
            return ""
        window_abs_start = self.stream_pos_samples / self.sr
        core_start = 0.0 if self.is_first else window_abs_start + self.guard_seconds
        core_end = window_abs_start + len(self.buf) / self.sr
        text, tone_hz = decode_window_core(
            self.buf, window_abs_start, core_start, core_end,
            self.model, self.vocab, self.torch_device, self.sr,
            lm=None, return_tone_freq=True,
            tone_hz=self.tone_hz, tone_lock_bw_hz=self.tone_lock_bw_hz,
            min_tone_snr_db=self.min_tone_snr_db,
        )
        self.last_tone_hz = tone_hz
        return text

    def flush(self) -> str:
        self._has_signal_in_buf = False
        self._trailing_silence_samples = 0
        if len(self.buf) == 0:
            return ""
        window_abs_start = self.stream_pos_samples / self.sr
        core_start = 0.0 if self.is_first else window_abs_start + self.guard_seconds
        core_end = window_abs_start + len(self.buf) / self.sr
        core_chars, tone_hz, est_wpm = decode_window_core(
            self.buf, window_abs_start, core_start, core_end,
            self.model, self.vocab, self.torch_device, self.sr,
            lm=self.lm, lm_weight=self.lm_weight,
            beam_width=self.beam_width, top_k=self.top_k,
            return_details=True,
            tone_hz=self.tone_hz, tone_lock_bw_hz=self.tone_lock_bw_hz,
            min_tone_snr_db=self.min_tone_snr_db, lm_beta=self.lm_beta,
            initial_prefix=self._prefix_tail,
            lexicon=self.lexicon, lexicon_bonus=self.lexicon_bonus,
        )
        self.last_tone_hz = tone_hz
        self._update_rx_wpm(est_wpm)
        core_chars = dedup_seam_chars(self._last_emitted_char, core_chars)
        if core_chars:
            self._last_emitted_char = core_chars[-1]
        text = "".join(ch for ch, _ in core_chars)
        if text:
            self._prefix_tail = (self._prefix_tail + text)[-16:]
        self.buf = np.zeros(0, dtype=np.float32)
        return text


def iter_decoded_stream(device, decoder: StreamDecoder,
                        on_preview: Callable[[str], None] | None = None,
                        preview_interval_seconds: float = 1.0):
    """Capture audio from `device` and yield newly decoded text chunks."""
    import sounddevice as sd

    device_info = sd.query_devices(device, "input")
    native_sr = int(device_info["default_samplerate"])

    audio_q: "queue.Queue[np.ndarray]" = queue.Queue()

    def callback(indata, frames, time_info, status):
        if status:
            print(f"[audio status: {status}]", file=sys.stderr)
        audio_q.put(indata[:, 0].copy())

    last_preview_t = time.monotonic()
    with sd.InputStream(device=device, channels=1, samplerate=native_sr,
                         dtype="float32", callback=callback):
        while True:
            chunk = resample_to_model_rate(audio_q.get(), native_sr)
            text = decoder.feed(chunk)
            if text:
                if on_preview is not None:
                    on_preview("")
                    last_preview_t = time.monotonic()
                yield text
            elif on_preview is not None and (time.monotonic() - last_preview_t) >= preview_interval_seconds:
                on_preview(decoder.peek_preview())
                last_preview_t = time.monotonic()


def iter_audio_file_stream(audio_path: str | Path, decoder: StreamDecoder,
                           chunk_seconds: float = 0.5, realtime: bool = False,
                           on_preview: Callable[[str], None] | None = None,
                           preview_interval_seconds: float = 1.0):
    """Replay a recorded audio file through `decoder`, yielding text chunks as they decode."""
    audio, native_sr = sf.read(str(audio_path), dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    audio = resample_to_model_rate(audio, native_sr)

    chunk_samples = max(1, int(chunk_seconds * MODEL_SAMPLE_RATE))
    since_preview = 0.0
    for start in range(0, len(audio), chunk_samples):
        chunk = audio[start: start + chunk_samples]
        dt = len(chunk) / MODEL_SAMPLE_RATE
        if realtime:
            time.sleep(dt)
        text = decoder.feed(chunk)
        since_preview += dt
        if text:
            if on_preview is not None:
                on_preview("")
            since_preview = 0.0
            yield text
        elif on_preview is not None and since_preview >= preview_interval_seconds:
            on_preview(decoder.peek_preview())
            since_preview = 0.0

    tail = decoder.flush()
    if on_preview is not None:
        on_preview("")
    if tail:
        yield tail


def iter_tci_stream(tci_client, decoder: StreamDecoder,
                    on_preview: Callable[[str], None] | None = None,
                    preview_interval_seconds: float = 1.0):
    """Stream 8 kHz RX audio chunks from a connected TCIClient through `decoder`."""
    last_preview_t = time.monotonic()
    for chunk in tci_client.iter_audio_chunks(timeout=0.5):
        text = decoder.feed(chunk)
        if text:
            if on_preview is not None:
                on_preview("")
                last_preview_t = time.monotonic()
            yield text
        elif on_preview is not None and (time.monotonic() - last_preview_t) >= preview_interval_seconds:
            on_preview(decoder.peek_preview())
            last_preview_t = time.monotonic()

    tail = decoder.flush()
    if on_preview is not None:
        on_preview("")
    if tail:
        yield tail


def main():
    parser = argparse.ArgumentParser(
        description="Real-time CW audio decoder from an input device or recorded audio file (.pt or .onnx)."
    )
    parser.add_argument("--checkpoint", help="path to a .pt checkpoint or .onnx model")
    parser.add_argument("--vocab", default=None,
                        help="optional vocab.txt override (normally read from checkpoint/ONNX metadata)")
    parser.add_argument("--device", default=None, help="input device name or index (see --list-devices)")
    parser.add_argument("--tci", default=None, metavar="WS_URL",
                        help="connect to a TCI WebSocket server (e.g. ws://127.0.0.1:40001 for RHR LocalMate)")
    parser.add_argument("--tci-rx", type=int, default=0, help="TCI receiver index (default: 0)")
    parser.add_argument("--audio-file", default=None,
                        help="replay a recorded .wav/.mp3/.flac file instead of capturing live audio")
    parser.add_argument("--realtime-replay", action="store_true",
                        help="with --audio-file, pace chunks at 1x real-time speed")
    parser.add_argument("--window-seconds", type=float, default=8.0,
                        help="decode window length (match training clip length)")
    parser.add_argument("--stride-seconds", type=float, default=4.0,
                        help="window advance stride (window_seconds/2 gives clean stitching)")
    parser.add_argument("--silence-flush", type=float, default=0.0,
                        help="flush buffered audio early after this many seconds of silence (0 = disabled)")
    parser.add_argument("--silence-threshold-db", type=float, default=-45.0,
                        help="fixed RMS threshold in dBFS for --silence-flush (ignored if --silence-margin-db is set)")
    parser.add_argument("--silence-margin-db", type=float, default=None,
                        help="adaptive noise-floor margin in dB for --silence-flush (e.g. 6.0 for noisy HF bands)")
    parser.add_argument("--tone-hz", type=float, default=None,
                        help="lock tone detection around your radio's CW pitch (e.g. 650 Hz)")
    parser.add_argument("--tone-lock-bw", type=float, default=150.0,
                        help="half-bandwidth (+/- Hz) around --tone-hz to search for the CW tone")
    parser.add_argument("--min-tone-snr-db", type=float, default=None,
                        help="skip decoding quiet/static windows whose tone SNR is below this dB (e.g. 6.0)")
    parser.add_argument("--torch-device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--lm", default=None, metavar="PATH",
                        help="path to ham_char_lm.json to enable beam search + LM decoding")
    parser.add_argument("--lm-weight", type=float, default=0.3)
    parser.add_argument("--lm-beta", type=float, default=0.0,
                        help="per-character insertion bonus to counter negative LM log-prob deletion bias")
    parser.add_argument("--lexicon-bonus", type=float, default=0.0,
                        help="word-boundary bonus for valid CW prosigns/sections/active FCC callsigns")
    parser.add_argument("--beam-width", type=int, default=20)
    parser.add_argument("--list-devices", action="store_true")
    args = parser.parse_args()

    if args.list_devices:
        import sounddevice as sd

        print(sd.query_devices())
        return

    if not args.checkpoint:
        parser.error("--checkpoint is required (unless using --list-devices)")

    model, vocab = load_model(args.checkpoint, args.vocab, args.torch_device)
    lm = None
    if args.lm:
        from lm.ngram_lm import CharNgramLM
        lm = CharNgramLM.load(args.lm)

    lexicon = None
    if args.lexicon_bonus > 0.0:
        from inference.fcc_uls import load_active_callsigns
        from lm.ngram_lm import build_cw_lexicon
        lexicon = build_cw_lexicon(load_active_callsigns())

    decoder = StreamDecoder(
        model, vocab, args.torch_device, MODEL_SAMPLE_RATE,
        window_seconds=args.window_seconds, stride_seconds=args.stride_seconds,
        lm=lm, lm_weight=args.lm_weight, beam_width=args.beam_width,
        silence_flush_seconds=args.silence_flush,
        silence_threshold_db=args.silence_threshold_db,
        adaptive_silence_margin_db=args.silence_margin_db,
        tone_hz=args.tone_hz, tone_lock_bw_hz=args.tone_lock_bw,
        min_tone_snr_db=args.min_tone_snr_db, lm_beta=args.lm_beta,
        lexicon=lexicon, lexicon_bonus=args.lexicon_bonus,
    )

    if args.audio_file:
        print(f"Replaying {args.audio_file} ({'real-time' if args.realtime_replay else 'full speed'}) ...")
        for text in iter_audio_file_stream(args.audio_file, decoder, realtime=args.realtime_replay):
            print(text, end="", flush=True)
        print()
        return

    if args.tci:
        from inference.tci_client import TCIClient

        print(f"Connecting to TCI server {args.tci} (rx={args.tci_rx}, Ctrl+C to stop) ...")
        with TCIClient(url=args.tci, receiver=args.tci_rx, enable_audio=True, allow_tx=False) as client:
            try:
                for text in iter_tci_stream(client, decoder):
                    if text:
                        print(text, end="", flush=True)
            except KeyboardInterrupt:
                print(decoder.flush(), end="", flush=True)
                print("\nstopped.")
        return

    import sounddevice as sd

    device = parse_device(args.device)
    device_info = sd.query_devices(device, "input")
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
