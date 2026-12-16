"""Pure-NumPy CTC decoding, forced alignment, sliding-window stitching, and metrics.

Kept free of PyTorch imports so ONNX-only inference can decode audio without
requiring PyTorch to be installed. Every function accepts either NumPy arrays
or PyTorch tensors (via duck-typed conversion to NumPy).
"""
import math

import numpy as np

from model.features import HOP_SAMPLES, extract_features
from model.vocab import Vocab
from morse import estimate_wpm_from_char_times

# Maximum absolute timestamp separation (seconds) for treating identical
# boundary characters across adjacent sliding windows as a CTC spike duplicate.
# Even at 40 WPM, two real consecutive 'E's are >= 120 ms apart (4 * 30 ms),
# so 45 ms catches ±2-frame boundary jitter without ever dropping real doubles (599, 5NN, EE).
SEAM_DEDUP_MAX_GAP_S = 0.045


def dedup_seam_chars(prev_last: tuple[str, float] | None,
                     current_chars: list[tuple[str, float]],
                     max_gap_s: float = SEAM_DEDUP_MAX_GAP_S) -> list[tuple[str, float]]:
    """Drop a leading boundary duplicate if it matches the previous window's last char within `max_gap_s`."""
    if prev_last is None or not current_chars:
        return current_chars
    prev_ch, prev_t = prev_last
    cur_ch, cur_t = current_chars[0]
    if cur_ch == prev_ch and abs(cur_t - prev_t) <= max_gap_s:
        return current_chars[1:]
    return current_chars


def _to_numpy(arr) -> np.ndarray:
    """Convert a PyTorch tensor or array-like to a float32 NumPy array."""
    if isinstance(arr, np.ndarray):
        return arr
    if hasattr(arr, "detach"):
        arr = arr.detach()
    if hasattr(arr, "cpu"):
        arr = arr.cpu()
    if hasattr(arr, "numpy"):
        return arr.numpy()
    return np.asarray(arr)


def _log_sum_exp(a: float, b: float) -> float:
    if a == float("-inf"):
        return b
    if b == float("-inf"):
        return a
    if a > b:
        return a + math.log1p(math.exp(b - a))
    return b + math.log1p(math.exp(a - b))


def _token_lexicon_bonus(text: str, lexicon: set[str] | None, lexicon_bonus: float) -> float:
    """Score the trailing completed token of `text` against an optional CW/callsign lexicon."""
    if not lexicon or lexicon_bonus <= 0.0:
        return 0.0
    token = text.rsplit(" ", 1)[-1].strip()
    if len(token) >= 2 and token in lexicon:
        return lexicon_bonus
    return 0.0


def ctc_beam_decode(log_probs, vocab: Vocab, lm=None,
                    lm_weight: float = 0.3, beam_width: int = 20,
                    top_k: int = 15, *, lm_beta: float = 0.0,
                    initial_prefix: str = "",
                    lexicon: set[str] | None = None,
                    lexicon_bonus: float = 0.0) -> str:
    """CTC prefix beam search with optional ham-domain LM, insertion bonus, and lexicon boost.

    log_probs: (T, vocab_size) for ONE sequence (not batched).
    lm_beta: per-emitted-character bonus to counteract negative LM log-prob deletion bias.
    initial_prefix: trailing context carried from the previous sliding window for LM scoring.
    lexicon: optional set of valid CW tokens/active FCC callsigns rewarded at word boundaries.
    """
    neg_inf = float("-inf")
    lp = _to_numpy(log_probs).astype(np.float32, copy=False)
    T, V = lp.shape

    # beams: {prefix_str: [log_Pb, log_Pnb]}
    beams: dict[str, list[float]] = {"": [0.0, neg_inf]}

    for t in range(T):
        lp_t = lp[t]
        new_beams: dict[str, list[float]] = {}

        k = min(top_k, V - 1)
        top_chars = np.argpartition(lp_t[1:], -k)[-k:] + 1  # +1: skip blank at 0

        for prefix, (log_Pb, log_Pnb) in beams.items():
            log_P = _log_sum_exp(log_Pb, log_Pnb)
            last = prefix[-1] if prefix else None
            full_prefix = (initial_prefix + prefix) if initial_prefix else prefix

            # Blank extension keeps the prefix unchanged.
            cur_entry = new_beams.setdefault(prefix, [neg_inf, neg_inf])
            cur_entry[0] = _log_sum_exp(cur_entry[0], log_P + float(lp_t[0]))

            for c in top_chars:
                char = vocab.idx_to_char.get(int(c))
                if not char:
                    continue
                lp_char = float(lp_t[c])
                lm_score = (lm.log_prob(full_prefix, char) * lm_weight + lm_beta) if lm is not None else 0.0
                if char == " " and lexicon and lexicon_bonus > 0.0:
                    lm_score += _token_lexicon_bonus(full_prefix, lexicon, lexicon_bonus)

                if char == last:
                    # Non-blank path stays on current prefix (CTC repeat collapse).
                    cur_entry[1] = _log_sum_exp(cur_entry[1], log_Pnb + lp_char)
                    # Blank path separates a repeated character and extends prefix.
                    ext = prefix + char
                    ext_entry = new_beams.setdefault(ext, [neg_inf, neg_inf])
                    ext_entry[1] = _log_sum_exp(ext_entry[1], log_Pb + lp_char + lm_score)
                else:
                    ext = prefix + char
                    ext_entry = new_beams.setdefault(ext, [neg_inf, neg_inf])
                    ext_entry[1] = _log_sum_exp(ext_entry[1], log_P + lp_char + lm_score)

        beams = dict(sorted(
            new_beams.items(),
            key=lambda kv: -_log_sum_exp(kv[1][0], kv[1][1]),
        )[:beam_width])

    def _final_score(kv: tuple[str, list[float]]) -> float:
        prefix, (log_Pb, log_Pnb) = kv
        score = _log_sum_exp(log_Pb, log_Pnb)
        if lexicon and lexicon_bonus > 0.0 and prefix and not prefix.endswith(" "):
            full_prefix = (initial_prefix + prefix) if initial_prefix else prefix
            score += _token_lexicon_bonus(full_prefix, lexicon, lexicon_bonus)
        return score

    best = max(beams.items(), key=_final_score)
    return best[0]


def ctc_greedy_decode(log_probs, vocab: Vocab) -> list[str]:
    """log_probs: (batch, T, vocab_size) -> collapse repeats and drop blanks."""
    pred_ids = _to_numpy(log_probs).argmax(axis=-1)
    results = []
    for seq in pred_ids:
        chars = []
        prev = None
        for idx in seq.tolist():
            if idx != prev and idx != 0:
                chars.append(vocab.idx_to_char.get(idx, ""))
            prev = idx
        results.append("".join(chars))
    return results


def ctc_greedy_decode_with_times(log_probs, vocab: Vocab,
                                  hop_seconds: float) -> list[list[tuple[str, float]]]:
    """Greedy decode pairing each character with its start time in the window."""
    pred_ids = _to_numpy(log_probs).argmax(axis=-1)
    results = []
    for seq in pred_ids:
        chars = []
        prev = None
        for frame_idx, idx in enumerate(seq.tolist()):
            if idx != prev and idx != 0:
                chars.append((vocab.idx_to_char.get(idx, ""), frame_idx * hop_seconds))
            prev = idx
        results.append(chars)
    return results


def ctc_forced_align(log_probs, target_indices: list[int], blank: int = 0):
    """Viterbi forced alignment of target_indices onto log_probs (T, vocab_size).

    Returns [(first_frame, last_frame), ...] per target character, or (None, None)
    if a character was assigned zero frames.
    """
    lp = _to_numpy(log_probs)
    T = lp.shape[0]
    L = len(target_indices)
    states = [blank]
    for c in target_indices:
        states.append(c)
        states.append(blank)
    n_states = len(states)

    neg_inf = float("-inf")
    log_probs_list = lp.tolist()

    v_prev = [neg_inf] * n_states
    v_prev[0] = log_probs_list[0][states[0]]
    if n_states > 1:
        v_prev[1] = log_probs_list[0][states[1]]

    back = [[0] * n_states for _ in range(T)]

    for t in range(1, T):
        row = log_probs_list[t]
        v_cur = [neg_inf] * n_states
        for s in range(n_states):
            best, choice = v_prev[s], 0
            if s >= 1 and v_prev[s - 1] > best:
                best, choice = v_prev[s - 1], 1
            if s >= 2 and states[s] != states[s - 2] and v_prev[s - 2] > best:
                best, choice = v_prev[s - 2], 2
            back[t][s] = choice
            if best != neg_inf:
                v_cur[s] = best + row[states[s]]
        v_prev = v_cur

    s = (n_states - 1) if v_prev[n_states - 1] >= v_prev[n_states - 2] else (n_states - 2)
    path_states = [0] * T
    for t in range(T - 1, -1, -1):
        path_states[t] = s
        s = max(0, s - back[t][s])

    spans = []
    for i in range(L):
        s_idx = 2 * i + 1
        frames = [t for t in range(T) if path_states[t] == s_idx]
        spans.append((min(frames), max(frames)) if frames else (None, None))
    return spans


def _run_inference(model, features: np.ndarray, device: str) -> np.ndarray:
    """Run either a NumPy-callable backend (ONNX) or a PyTorch nn.Module."""
    if hasattr(model, "predict_log_probs"):
        return _to_numpy(model.predict_log_probs(features[np.newaxis, :, :]))[0]

    import torch

    with torch.no_grad():
        x = torch.from_numpy(features).unsqueeze(0).to(device)
        log_probs = model(x)
    return _to_numpy(log_probs)[0]


def decode_window_core(window_audio, window_abs_start: float, core_start: float, core_end: float,
                        model, vocab: Vocab, device: str, sr: int,
                        lm=None, lm_weight: float = 0.3, beam_width: int = 20,
                        top_k: int = 15, *, return_tone_freq: bool = False,
                        return_details: bool = False,
                        tone_hz: float | None = None, tone_lock_bw_hz: float = 150.0,
                        min_tone_snr_db: float | None = None,
                        lm_beta: float = 0.0, initial_prefix: str = "",
                        lexicon: set[str] | None = None, lexicon_bonus: float = 0.0):
    """Decode one audio window and keep only characters in [core_start, core_end).

    When `min_tone_snr_db` is set and the detected tone does not exceed the
    surrounding passband noise floor by that many dB, returns "" without
    running the acoustic model (preventing phantom static hallucinations).
    Pass `return_details=True` to receive `(core_chars_abs_time, detected_tone, est_wpm)`.
    """
    hop_seconds = HOP_SAMPLES / sr
    features, detected_tone, tone_snr_db = extract_features(
        window_audio, sr, tone_hz=tone_hz, tone_lock_bw_hz=tone_lock_bw_hz,
        return_tone_freq=True, return_tone_snr=True,
    )
    if min_tone_snr_db is not None and tone_snr_db < min_tone_snr_db:
        if return_details:
            return [], detected_tone, None
        return ("", detected_tone) if return_tone_freq else ""

    log_probs_np = _run_inference(model, features, device)  # (T, vocab_size)

    if lm is not None or (lexicon and lexicon_bonus > 0.0):
        text = ctc_beam_decode(
            log_probs_np, vocab, lm=lm,
            lm_weight=lm_weight, beam_width=beam_width, top_k=top_k,
            lm_beta=lm_beta, initial_prefix=initial_prefix,
            lexicon=lexicon, lexicon_bonus=lexicon_bonus,
        )
        if not text:
            if return_details:
                return [], detected_tone, None
            return ("", detected_tone) if return_tone_freq else ""
        target_indices = [vocab.char_to_idx[c] for c in text if c in vocab.char_to_idx]
        if not target_indices:
            if return_details:
                return [], detected_tone, None
            return ("", detected_tone) if return_tone_freq else ""
        spans = ctc_forced_align(log_probs_np, target_indices)
        chars_with_time = []
        char_idx = 0
        for c in text:
            if c not in vocab.char_to_idx:
                continue
            f0, _f1 = spans[char_idx]
            t = f0 * hop_seconds if f0 is not None else 0.0
            chars_with_time.append((c, t))
            char_idx += 1
    else:
        chars_with_time = ctc_greedy_decode_with_times(
            log_probs_np[np.newaxis, :, :], vocab, hop_seconds)[0]

    est_wpm = estimate_wpm_from_char_times(chars_with_time)
    core_chars = [
        (ch, window_abs_start + t)
        for ch, t in chars_with_time
        if core_start <= window_abs_start + t < core_end
    ]
    if return_details:
        return core_chars, detected_tone, est_wpm

    decoded = "".join(ch for ch, _ in core_chars)
    if return_tone_freq:
        return decoded, detected_tone
    return decoded


def decode_stream(audio, sr: int, model, vocab: Vocab, device: str,
                   window_seconds: float = 8.0, stride_seconds: float = 4.0,
                   lm=None, lm_weight: float = 0.3, beam_width: int = 20,
                   top_k: int = 15, *, tone_hz: float | None = None,
                   tone_lock_bw_hz: float = 150.0, min_tone_snr_db: float | None = None,
                   lm_beta: float = 0.0, lexicon: set[str] | None = None,
                   lexicon_bonus: float = 0.0) -> str:
    """Decode a continuous recording using overlapping windows with core-region stitching."""
    n_samples = len(audio)
    window_samples = int(window_seconds * sr)
    stride_samples = int(stride_seconds * sr)
    guard_seconds = (window_seconds - stride_seconds) / 2
    total_seconds = n_samples / sr

    pieces: list[str] = []
    prefix_tail = ""
    prev_last: tuple[str, float] | None = None
    window_start_sample = 0
    while window_start_sample < n_samples:
        window_end_sample = min(window_start_sample + window_samples, n_samples)
        is_first = window_start_sample == 0
        is_last = window_end_sample >= n_samples
        window_abs_start = window_start_sample / sr

        core_start = 0.0 if is_first else window_abs_start + guard_seconds
        core_end = total_seconds if is_last else window_abs_start + guard_seconds + stride_seconds

        core_chars, _tone, _wpm = decode_window_core(
            audio[window_start_sample:window_end_sample], window_abs_start,
            core_start, core_end, model, vocab, device, sr,
            lm=lm, lm_weight=lm_weight, beam_width=beam_width, top_k=top_k,
            return_details=True,
            tone_hz=tone_hz, tone_lock_bw_hz=tone_lock_bw_hz,
            min_tone_snr_db=min_tone_snr_db, lm_beta=lm_beta,
            initial_prefix=prefix_tail, lexicon=lexicon, lexicon_bonus=lexicon_bonus,
        )
        core_chars = dedup_seam_chars(prev_last, core_chars)
        if core_chars:
            prev_last = core_chars[-1]
        piece = "".join(ch for ch, _ in core_chars)
        pieces.append(piece)
        if piece:
            prefix_tail = (prefix_tail + piece)[-16:]

        if is_last:
            break
        window_start_sample += stride_samples

    return "".join(pieces)


def edit_distance(a, b) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[-1]


def cer(pred: str, ref: str) -> float:
    if not ref:
        return 0.0 if not pred else 1.0
    return edit_distance(list(pred), list(ref)) / len(ref)


def wer(pred: str, ref: str) -> float:
    ref_words = ref.split()
    if not ref_words:
        return 0.0 if not pred.split() else 1.0
    return edit_distance(pred.split(), ref_words) / len(ref_words)
