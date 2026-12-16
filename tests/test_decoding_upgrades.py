import json

import numpy as np
import torch

from dataprep.augment_hf_channel import add_qrn_impulses, apply_cw_rx_filter
from dataprep.realign_manifest import align_recording_to_char_spans
from dataprep.synthesize_morse_audio import SAMPLE_RATE, synthesize_line
from inference.session import OperatingSession, StationConfig
from lm.ngram_lm import CharNgramLM, build_cw_lexicon
from model.ctc import ctc_beam_decode, decode_window_core
from model.decoder import CWDecoder
from model.features import MODEL_SAMPLE_RATE, detect_tone_freq, extract_features, spec_augment
from model.vocab import Vocab


def test_tone_lock_ignores_stronger_adjacent_qrm():
    sr = MODEL_SAMPLE_RATE
    t = np.arange(sr * 2) / sr
    desired = 0.25 * np.sin(2 * np.pi * 650.0 * t)
    louder_qrm = 0.90 * np.sin(2 * np.pi * 1100.0 * t)
    mix = (desired + louder_qrm).astype(np.float32)

    # Unlocked search gets hijacked by the louder 1100 Hz QRM.
    unlocked = detect_tone_freq(mix, sr)
    assert abs(unlocked - 1100.0) <= 35.0

    # Pitch-locked search around 650 +/- 120 Hz locks onto the desired station!
    locked = detect_tone_freq(mix, sr, tone_hz=650.0, tone_lock_bw_hz=120.0)
    assert abs(locked - 650.0) <= 35.0


def test_min_tone_snr_gate_skips_pure_static():
    class _CountingStub:
        def __init__(self):
            self.calls = 0

        def predict_log_probs(self, features: np.ndarray) -> np.ndarray:
            self.calls += 1
            b, t, _ = features.shape
            out = np.full((b, t, 2), -10.0, dtype=np.float32)
            out[:, :, 0] = 0.0
            out[:, t // 2, 0] = -10.0
            out[:, t // 2, 1] = 0.0
            return out

    sr = MODEL_SAMPLE_RATE
    vocab = Vocab(["E"])
    stub = _CountingStub()
    rng = np.random.default_rng(123)

    # Pure broadband white noise -> low tone SNR -> gated out, model never called!
    noise = (0.2 * rng.normal(size=sr * 2)).astype(np.float32)
    out_noise = decode_window_core(
        noise, 0.0, 0.0, 2.0, stub, vocab, "cpu", sr, min_tone_snr_db=8.0,
    )
    assert out_noise == ""
    assert stub.calls == 0

    # Real narrowband CW tone -> high tone SNR -> passes gate and decodes!
    t = np.arange(sr * 2) / sr
    signal = (0.3 * np.sin(2 * np.pi * 700.0 * t) + 0.02 * rng.normal(size=sr * 2)).astype(np.float32)
    out_sig = decode_window_core(
        signal, 0.0, 0.0, 2.0, stub, vocab, "cpu", sr, min_tone_snr_db=8.0,
    )
    assert out_sig == "E"
    assert stub.calls == 1


def test_lm_stupid_backoff_and_legacy_json_compatibility(tmp_path):
    lm = CharNgramLM(order=4, smoothing=0.1)
    lm.train(["CQ TEST DE W1AW K", "CQ TEST DE K5XYZ K", "CQ FD DE W1ABC K"])

    # Unseen 3-char context "ZZD" should back off to 1-char "D" -> 'E' strongly beats 'Q'.
    assert lm.log_prob("ZZD", "E") > lm.log_prob("ZZD", "Q")

    # Simulate a legacy JSON file containing ONLY full 3-char contexts (no lower-order keys).
    legacy_counts = {ctx: cnts for ctx, cnts in lm._counts.items() if len(ctx) == 3}
    legacy_path = tmp_path / "legacy_lm.json"
    legacy_path.write_text(json.dumps({
        "order": 4,
        "smoothing": 0.1,
        "vocab": sorted(lm._vocab),
        "counts": legacy_counts,
    }), encoding="utf-8")

    reloaded = CharNgramLM.load(legacy_path)
    assert "" in reloaded._counts  # marginalized unigram backoff created automatically
    assert reloaded.log_prob("ZZD", "E") > reloaded.log_prob("ZZD", "Q")


def test_ctc_beam_lexicon_boost_and_initial_prefix():
    vocab = Vocab(list(" W1AX"))
    # Frame sequence where final char is an exact acoustic tie between 'W' and 'X':
    # W (2), 1 (3), A (4), {W(2) vs X(5)}
    T = 7
    lp = np.full((T, len(vocab)), -20.0, dtype=np.float32)
    lp[0, 0] = 0.0
    lp[1, vocab.char_to_idx["W"]] = 0.0
    lp[2, vocab.char_to_idx["1"]] = 0.0
    lp[3, vocab.char_to_idx["A"]] = 0.0
    lp[4, 0] = 0.0
    # Slight edge for 'X' acoustically (-0.1 vs -0.2), rescued by lexicon containing real callsign "W1AW"
    lp[5, vocab.char_to_idx["X"]] = -0.1
    lp[5, vocab.char_to_idx["W"]] = -0.2
    lp[6, 0] = 0.0

    lex = build_cw_lexicon({"W1AW"})
    decoded = ctc_beam_decode(lp, vocab, lm=None, beam_width=10, lexicon=lex, lexicon_bonus=1.5)
    assert decoded == "W1AW"

    # Test initial_prefix carryover with LM scoring
    lm = CharNgramLM(order=4)
    lm.train(["DE W1AW K"] * 5)
    lp_single = np.full((3, len(vocab)), -20.0, dtype=np.float32)
    lp_single[0, 0] = 0.0
    lp_single[1, vocab.char_to_idx["W"]] = -0.5
    lp_single[1, vocab.char_to_idx["X"]] = -0.5
    lp_single[2, 0] = 0.0
    assert ctc_beam_decode(lp_single, vocab, lm=lm, lm_weight=0.5, initial_prefix="DE ") == "W"


def test_session_tone_slash_command(tmp_path):
    cfg = StationConfig(
        my_call="W1ABC", mode="ragchew",
        adif_log=str(tmp_path / "qso.adi"),
        conversation_log=str(tmp_path / "conv.jsonl"),
        udp_log_enabled=False,
    )
    session = OperatingSession(cfg)
    applied = []
    session._tone_lock_callback = applied.append

    assert "650 Hz" in session.handle_command("/tone 650")[0]
    assert session.tone_lock_hz == 650.0
    assert applied == [650.0]

    assert "auto" in session.handle_command("/tone auto")[0]
    assert session.tone_lock_hz is None
    assert applied == [650.0, None]


def test_hf_rx_filter_qrn_fist_weight_spec_augment_and_dropout_compat():
    audio_std, _ = synthesize_line("TTT", wpm=20.0, tone_hz=700.0, dash_weight=3.0)
    audio_heavy, _ = synthesize_line("TTT", wpm=20.0, tone_hz=700.0, dash_weight=3.5)
    assert len(audio_heavy) > len(audio_std)

    rng = np.random.default_rng(0)
    with_qrn = add_qrn_impulses(audio_std, SAMPLE_RATE, rng, n_impulses=3)
    assert with_qrn.shape == audio_std.shape

    filtered = apply_cw_rx_filter(with_qrn, SAMPLE_RATE, rng, center_hz=700.0, bw_hz=400.0)
    assert filtered.shape == audio_std.shape
    assert np.all(np.isfinite(filtered))

    feats = extract_features(filtered, SAMPLE_RATE)
    masked = spec_augment(feats, rng=rng, max_time_mask=4, max_freq_mask=3)
    assert masked.shape == feats.shape

    # Adding dropout to CWDecoder preserves exact state_dict compatibility with legacy checkpoints.
    m_legacy = CWDecoder(vocab_size=20, dropout=0.0)
    m_dropout = CWDecoder(vocab_size=20, dropout=0.2)
    m_dropout.load_state_dict(m_legacy.state_dict())


def test_align_recording_to_char_spans():
    vocab = Vocab(list(" ABC"))
    audio, _ = synthesize_line("A B", wpm=25.0, tone_hz=700.0)
    model = CWDecoder(vocab_size=len(vocab))
    model.eval()
    with torch.no_grad():
        spans = align_recording_to_char_spans(audio, SAMPLE_RATE, "A B", model, vocab, "cpu")
    assert [ch for ch, _, _ in spans] == ["A", " ", "B"]
    assert all(0.0 <= s <= e for _, s, e in spans)
