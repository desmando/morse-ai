import json

import numpy as np
import soundfile as sf
import torch

from dataprep.augment_hf_channel import augment_clip
from dataprep.build_manifest import clean_transcript, slice_clips
from dataprep.import_on6zq import parse_mp3_name
from dataprep.synthesize_morse_audio import SAMPLE_RATE, slice_into_clips, synthesize_line
from inference.realtime_decode import StreamDecoder, iter_audio_file_stream, rms_dbfs
from model.decoder import CWDecoder
from model.features import MODEL_SAMPLE_RATE
from model.train import save_checkpoint, write_run_status
from model.vocab import Vocab


class _ConstantLetterModel:
    """Stub backend emitting vocab index 1 ('A') at the center frame of every window."""

    def __init__(self, vocab_size: int):
        self.vocab_size = vocab_size
        self.calls = 0

    def predict_log_probs(self, features: np.ndarray) -> np.ndarray:
        self.calls += 1
        b, t, _f = features.shape
        out = np.full((b, t, self.vocab_size), -20.0, dtype=np.float32)
        out[:, :, 0] = 0.0  # blank everywhere
        if t > 2:
            mid = t // 2
            out[:, mid, 0] = -20.0
            out[:, mid, 1] = 0.0
        return out


def test_rms_dbfs():
    assert rms_dbfs(np.zeros(1000, dtype=np.float32)) == -96.0
    sine = np.sin(2 * np.pi * 700.0 * np.arange(8000) / 8000).astype(np.float32)
    assert -4.0 <= rms_dbfs(sine) <= -2.0


def test_stream_decoder_silence_triggered_early_flush():
    vocab = Vocab(["A"])
    stub = _ConstantLetterModel(len(vocab))
    decoder = StreamDecoder(
        stub, vocab, "cpu", MODEL_SAMPLE_RATE,
        window_seconds=8.0, stride_seconds=4.0,
        silence_flush_seconds=0.5, silence_threshold_db=-40.0,
    )

    # 1.0s of active tone -> buffered (less than 8s window), no decode yet.
    t = np.arange(MODEL_SAMPLE_RATE) / MODEL_SAMPLE_RATE
    tone = (0.5 * np.sin(2 * np.pi * 700.0 * t)).astype(np.float32)
    assert decoder.feed(tone) == ""
    assert stub.calls == 0

    # 0.6s of silence -> triggers early flush well before 8.0s!
    silence = np.zeros(int(0.6 * MODEL_SAMPLE_RATE), dtype=np.float32)
    text = decoder.feed(silence)
    assert text == "A"
    assert stub.calls == 1
    assert len(decoder.buf) == 0


def test_stream_decoder_adaptive_noise_floor_flush_and_peek_preview():
    vocab = Vocab(["A"])
    stub = _ConstantLetterModel(len(vocab))
    decoder = StreamDecoder(
        stub, vocab, "cpu", MODEL_SAMPLE_RATE,
        window_seconds=8.0, stride_seconds=4.0,
        silence_flush_seconds=0.5, adaptive_silence_margin_db=6.0,
    )
    rng = np.random.default_rng(42)

    # Calibrate on noisy HF band static around -22 dB (far louder than fixed -45 dB).
    noise_chunk = (0.08 * rng.normal(size=int(0.5 * MODEL_SAMPLE_RATE))).astype(np.float32)
    assert decoder.feed(noise_chunk) == ""
    assert decoder.noise_floor_db is not None

    # Active CW tone burst (+16 dB above noise floor).
    t = np.arange(MODEL_SAMPLE_RATE) / MODEL_SAMPLE_RATE
    signal_chunk = (0.5 * np.sin(2 * np.pi * 700.0 * t)).astype(np.float32)
    assert decoder.feed(signal_chunk) == ""

    # Side-effect-free peek_preview returns tentative text without consuming buf.
    buf_len_before = len(decoder.buf)
    assert decoder.peek_preview() == "A"
    assert len(decoder.buf) == buf_len_before

    # Returning to band noise for 0.6s triggers adaptive flush even at -22 dB!
    trailing_noise = (0.08 * rng.normal(size=int(0.6 * MODEL_SAMPLE_RATE))).astype(np.float32)
    flushed = decoder.feed(trailing_noise)
    assert flushed == "A"
    assert len(decoder.buf) == 0


def test_iter_audio_file_stream_resamples_44100_wav(tmp_path):
    vocab = Vocab(["A"])
    stub = _ConstantLetterModel(len(vocab))
    decoder = StreamDecoder(stub, vocab, "cpu", MODEL_SAMPLE_RATE, window_seconds=2.0, stride_seconds=1.0)

    sr = 44100
    t = np.arange(sr * 2) / sr
    audio = (0.4 * np.sin(2 * np.pi * 700.0 * t)).astype(np.float32)
    wav_path = tmp_path / "sample_44k.wav"
    sf.write(wav_path, audio, sr)

    previews = []
    chunks = list(iter_audio_file_stream(
        wav_path, decoder, chunk_seconds=0.5, realtime=False,
        on_preview=previews.append, preview_interval_seconds=0.5,
    ))
    assert "".join(chunks) != ""
    assert any(p == "A" for p in previews)
    assert previews[-1] == ""  # cleared on flush
    assert decoder.last_tone_hz is not None
    assert abs(decoder.last_tone_hz - 700.0) <= 35.0


def test_clean_transcript_and_slice_clips():
    raw = "= NOW 20 WPM = TEXT IS FROM OCTOBER 2022 QST PAGE 36 = HELLO WORLD END OF 20 WPM TEXT = QST DE W1AW <\x1a"
    assert clean_transcript(raw) == "HELLO WORLD"

    audio = np.zeros(MODEL_SAMPLE_RATE * 8, dtype=np.float32)
    clips = list(slice_clips(audio, MODEL_SAMPLE_RATE, "CQ FD DE W1ABC K5XYZ 3A ENY", clip_seconds=4.0, min_label_chars=5))
    assert len(clips) == 2
    assert all(len(label) >= 5 for _, label in clips)


def test_parse_on6zq_mp3_name():
    assert parse_mp3_name("EnglishQuotations0128") == ("EnglishQuotations01", 28)
    assert parse_mp3_name("If12") == ("If", 12)
    assert parse_mp3_name("unknown_file_20") is None


def test_synthesize_and_augment_clip():
    audio, spans = synthesize_line("CQ DE W1ABC", wpm=25.0, tone_hz=700.0)
    assert len(audio) > 0
    assert any(ch == " " for ch, _, _ in spans)

    clips = list(slice_into_clips(audio, spans, SAMPLE_RATE, clip_seconds=2.0))
    assert "".join(label for _, label in clips) == "CQ DE W1ABC"

    rng = np.random.default_rng(7)
    aug, snr_db = augment_clip(audio, SAMPLE_RATE, rng, (-3.0, 20.0))
    assert aug.shape == audio.shape
    assert -3.0 <= snr_db <= 20.0
    assert float(np.max(np.abs(aug))) <= 1.0 + 1e-6


def test_train_checkpoint_and_status_helpers(tmp_path):
    vocab = Vocab(list(" ABC"))
    model = CWDecoder(vocab_size=len(vocab))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0)
    ckpt_path = tmp_path / "decoder_epoch001.pt"

    save_checkpoint(ckpt_path, model, opt, sched, None, epoch=1, vocab=vocab)
    reloaded, reloaded_vocab = CWDecoder.from_checkpoint(ckpt_path, device="cpu")
    assert reloaded_vocab.chars == vocab.chars

    write_run_status(tmp_path, "converged", 1, "test reason")
    status = json.loads((tmp_path / "RUN_STATUS.json").read_text(encoding="utf-8"))
    assert status == {"status": "converged", "epoch": 1, "reason": "test reason"}
