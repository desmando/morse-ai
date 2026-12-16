"""Audio -> spectrogram-band features for the CW decoder.

Auto-detects the CW tone frequency per clip (optionally constrained around the
operator's known radio CW pitch to ignore stronger adjacent QRM), computes
tone-to-background SNR for optional silence/static gating, and extracts a
fixed-width normalized log-magnitude frequency band around the tone.
"""
from math import gcd

import numpy as np
from scipy.signal import resample_poly, spectrogram

MODEL_SAMPLE_RATE = 8000

NFFT = 256
# Hop = NFFT - NOVERLAP = 112 samples (~14ms @ 8kHz). Still ~2 frames/dot at
# 40 WPM (dot = 30ms), keeping T manageable for CTC without losing timing detail.
NOVERLAP = 144
HOP_SAMPLES = NFFT - NOVERLAP
N_FREQ_BINS = 32
TONE_FMIN_HZ = 300.0
TONE_FMAX_HZ = 1500.0


def resample_to_model_rate(audio: np.ndarray, native_sr: int,
                           target_sr: int = MODEL_SAMPLE_RATE) -> np.ndarray:
    """Resample 1D audio to the sample rate the acoustic model expects (8 kHz)."""
    if native_sr == target_sr or len(audio) == 0:
        return audio
    g = gcd(int(native_sr), int(target_sr))
    return resample_poly(audio, target_sr // g, native_sr // g).astype(np.float32, copy=False)


def detect_tone_freq_from_spec(freqs: np.ndarray, Sxx: np.ndarray,
                               tone_hz: float | None = None,
                               tone_lock_bw_hz: float = 150.0) -> float:
    """Find the dominant CW tone frequency.

    When `tone_hz` is given (e.g. the radio's 650 Hz CW pitch), constrains the
    peak search to `tone_hz +/- tone_lock_bw_hz` so stronger QRM elsewhere in
    the audio passband cannot hijack the crop window.
    """
    if tone_hz is not None:
        lo_hz = max(TONE_FMIN_HZ, tone_hz - abs(tone_lock_bw_hz))
        hi_hz = min(TONE_FMAX_HZ, tone_hz + abs(tone_lock_bw_hz))
    else:
        lo_hz, hi_hz = TONE_FMIN_HZ, TONE_FMAX_HZ

    band_mask = (freqs >= lo_hz) & (freqs <= hi_hz)
    if not band_mask.any():
        if tone_hz is not None:
            return float(freqs[int(np.argmin(np.abs(freqs - tone_hz)))])
        return float(freqs[len(freqs) // 2])
    avg_power = Sxx[band_mask].mean(axis=1)
    return float(freqs[band_mask][np.argmax(avg_power)])


def estimate_tone_snr_db(freqs: np.ndarray, Sxx: np.ndarray, tone_freq: float) -> float:
    """Estimate narrowband CW tone prominence (dB) above surrounding passband bins.

    Uses the 95th-percentile magnitude at the tone bin (so a short CW burst in
    a mostly-quiet window still registers strongly) versus the median across
    surrounding bins in [TONE_FMIN_HZ, TONE_FMAX_HZ] at least 100 Hz away.
    """
    peak_bin = int(np.argmin(np.abs(freqs - tone_freq)))
    signal_mag = float(np.percentile(Sxx[peak_bin, :], 95))

    bg_mask = (freqs >= TONE_FMIN_HZ) & (freqs <= TONE_FMAX_HZ) & (np.abs(freqs - tone_freq) >= 100.0)
    if not bg_mask.any():
        return 0.0
    noise_mag = float(np.median(Sxx[bg_mask, :])) + 1e-12
    ratio = max(signal_mag / noise_mag, 1e-6)
    return float(20.0 * np.log10(ratio))


def detect_tone_freq(audio: np.ndarray, sr: int,
                     tone_hz: float | None = None,
                     tone_lock_bw_hz: float = 150.0) -> float:
    freqs, _times, Sxx = spectrogram(audio, sr, nperseg=NFFT, noverlap=NOVERLAP, mode="magnitude")
    return detect_tone_freq_from_spec(freqs, Sxx, tone_hz=tone_hz, tone_lock_bw_hz=tone_lock_bw_hz)


def extract_features(audio: np.ndarray, sr: int, n_freq_bins: int = N_FREQ_BINS,
                     *, tone_hz: float | None = None, tone_lock_bw_hz: float = 150.0,
                     return_tone_freq: bool = False, return_tone_snr: bool = False):
    """Return a (T, n_freq_bins) normalized log-magnitude feature matrix.

    Computes the spectrogram once and reuses it for tone-frequency and SNR
    estimation. Pass `tone_hz` to lock onto the radio's CW pitch +/- `tone_lock_bw_hz`.
    """
    freqs, _times, Sxx = spectrogram(audio, sr, nperseg=NFFT, noverlap=NOVERLAP, mode="magnitude")
    detected_tone = detect_tone_freq_from_spec(
        freqs, Sxx, tone_hz=tone_hz, tone_lock_bw_hz=tone_lock_bw_hz,
    )
    peak_bin = int(np.argmin(np.abs(freqs - detected_tone)))

    half = n_freq_bins // 2
    lo = max(0, peak_bin - half)
    hi = lo + n_freq_bins
    if hi > len(freqs):
        hi = len(freqs)
        lo = max(0, hi - n_freq_bins)
    band = Sxx[lo:hi, :]

    if band.shape[0] < n_freq_bins:
        band = np.pad(band, ((0, n_freq_bins - band.shape[0]), (0, 0)))

    log_band = np.log1p(band)
    log_band = (log_band - log_band.mean()) / (log_band.std() + 1e-6)
    features = log_band.T.astype(np.float32)  # (T, n_freq_bins)

    if return_tone_freq and return_tone_snr:
        return features, detected_tone, estimate_tone_snr_db(freqs, Sxx, detected_tone)
    if return_tone_freq:
        return features, detected_tone
    if return_tone_snr:
        return features, estimate_tone_snr_db(freqs, Sxx, detected_tone)
    return features


def spec_augment(features: np.ndarray, rng: np.random.Generator | None = None,
                 max_time_mask: int = 12, max_freq_mask: int = 4,
                 num_time_masks: int = 2, num_freq_masks: int = 1) -> np.ndarray:
    """Apply SpecAugment (random time and frequency zero-masking) to (T, F) features."""
    rng = rng or np.random.default_rng()
    out = features.copy()
    T, F = out.shape
    for _ in range(num_time_masks):
        w = int(rng.integers(0, min(max_time_mask, max(1, T // 6)) + 1))
        if w > 0 and T > w:
            t0 = int(rng.integers(0, T - w + 1))
            out[t0: t0 + w, :] = 0.0
    for _ in range(num_freq_masks):
        w = int(rng.integers(0, min(max_freq_mask, max(1, F // 4)) + 1))
        if w > 0 and F > w:
            f0 = int(rng.integers(0, F - w + 1))
            out[:, f0: f0 + w] = 0.0
    return out
