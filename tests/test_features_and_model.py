import math

import numpy as np
import pytest
import torch

from export.export_onnx import export_checkpoint_to_onnx
from inference.realtime_decode import StreamDecoder, load_model
from lm.ngram_lm import CharNgramLM
from model.ctc import ctc_beam_decode, ctc_forced_align, ctc_greedy_decode
from model.decoder import CWDecoder
from model.features import MODEL_SAMPLE_RATE, N_FREQ_BINS, extract_features, resample_to_model_rate
from model.vocab import DEFAULT_CHARS, Vocab


def test_extract_features_and_tone_detection():
    sr = MODEL_SAMPLE_RATE
    t = np.arange(sr * 2) / sr
    audio = np.sin(2 * np.pi * 700.0 * t).astype(np.float32)

    feats, tone_hz = extract_features(audio, sr, return_tone_freq=True)
    assert feats.ndim == 2
    assert feats.shape[1] == N_FREQ_BINS
    assert abs(tone_hz - 700.0) <= 35.0
    assert abs(float(feats.mean())) < 1e-4


def test_resample_to_model_rate():
    sr_in = 48000
    audio = np.zeros(sr_in, dtype=np.float32)
    out = resample_to_model_rate(audio, sr_in)
    assert len(out) == MODEL_SAMPLE_RATE


def test_ctc_greedy_beam_and_forced_align():
    vocab = Vocab(list(" ABC"))
    # Construct sharp log-probs for sequence: blank, A, A, blank, A, B, blank -> "AAB"
    seq = [0, 2, 2, 0, 2, 3, 0]
    lp = np.full((len(seq), len(vocab)), -20.0, dtype=np.float32)
    for t, idx in enumerate(seq):
        lp[t, idx] = 0.0

    assert ctc_greedy_decode(lp[np.newaxis, :, :], vocab) == ["AAB"]
    assert ctc_beam_decode(lp, vocab, lm=None, beam_width=5) == "AAB"

    spans = ctc_forced_align(lp, vocab.encode("AAB"))
    assert spans == [(1, 2), (4, 4), (5, 5)]


def test_ngram_lm_cached_totals_and_beam_rescoring(tmp_path):
    lm = CharNgramLM(order=4, smoothing=0.1)
    # Empty LM should not crash with ZeroDivisionError.
    assert math.isfinite(lm.log_prob("CQ ", "T"))

    lm.train(["CQ TEST DE W1ABC K", "CQ TEST DE K5XYZ K", "CQ TEST DE N0CALL K"])
    lp_t = lm.log_prob("CQ ", "T")
    lp_z = lm.log_prob("CQ ", "Z")
    assert lp_t > lp_z

    lm_path = tmp_path / "lm.json"
    lm.save(lm_path)
    reloaded = CharNgramLM.load(lm_path)
    assert reloaded.log_prob("CQ ", "T") == pytest.approx(lp_t)
    assert reloaded.log_prob("CQ ", "Z") == pytest.approx(lp_z)


def test_self_contained_checkpoint_and_onnx_roundtrip(tmp_path):
    vocab = Vocab(DEFAULT_CHARS)
    model = CWDecoder(vocab_size=len(vocab))
    model.eval()

    ckpt_path = tmp_path / "decoder_test.pt"
    torch.save({"model_state": model.state_dict(), "epoch": 1, "vocab_chars": vocab.chars}, ckpt_path)

    # Loads without any vocab.txt file present on disk.
    loaded_pt, loaded_vocab = CWDecoder.from_checkpoint(ckpt_path, device="cpu")
    assert loaded_vocab.chars == vocab.chars

    onnx_path = export_checkpoint_to_onnx(ckpt_path, tmp_path / "decoder_test.onnx")
    loaded_onnx, onnx_vocab = load_model(onnx_path)
    assert onnx_vocab.chars == vocab.chars

    rng = np.random.default_rng(0)
    feats = rng.normal(size=(1, 40, N_FREQ_BINS)).astype(np.float32)
    with torch.no_grad():
        pt_out = loaded_pt(torch.from_numpy(feats)).numpy()
    onnx_out = loaded_onnx.predict_log_probs(feats)
    np.testing.assert_allclose(pt_out, onnx_out, rtol=1e-4, atol=1e-4)

    # StreamDecoder works end-to-end with ONNX model and updates last_tone_hz.
    decoder = StreamDecoder(loaded_onnx, onnx_vocab, "cpu", MODEL_SAMPLE_RATE,
                            window_seconds=2.0, stride_seconds=1.0)
    t = np.arange(MODEL_SAMPLE_RATE * 2) / MODEL_SAMPLE_RATE
    tone = np.sin(2 * np.pi * 650.0 * t).astype(np.float32)
    decoder.feed(tone)
    assert decoder.last_tone_hz is not None
    assert abs(decoder.last_tone_hz - 650.0) <= 35.0
