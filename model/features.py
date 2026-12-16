"""Audio -> spectrogram-band features for the CW decoder.

Auto-detects the CW tone frequency per clip (handling different sidetone pitches
and HF frequency drift), then extracts a fixed-width frequency band around it so
the model sees a consistent input shape regardless of tone pitch.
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


def detect_tone_freq_from_spec(freqs: np.ndarray, Sxx: np.ndarray) -> float:
    """Find the dominant CW tone frequency within [TONE_FMIN_HZ, TONE_FMAX_HZ]."""
    band_mask = (freqs >= TONE_FMIN_HZ) & (freqs <= TONE_FMAX_HZ)
    if not band_mask.any():
        return float(freqs[len(freqs) // 2])
    avg_power = Sxx[band_mask].mean(axis=1)
    return float(freqs[band_mask][np.argmax(avg_power)])


def detect_tone_freq(audio: np.ndarray, sr: int) -> float:
    freqs, _times, Sxx = spectrogram(audio, sr, nperseg=NFFT, noverlap=NOVERLAP, mode="magnitude")
    return detect_tone_freq_from_spec(freqs, Sxx)


def extract_features(audio: np.ndarray, sr: int, n_freq_bins: int = N_FREQ_BINS,
                     *, return_tone_freq: bool = False):
    """Return a (T, n_freq_bins) normalized log-magnitude feature matrix.

    Computes the spectrogram once and reuses it for tone-frequency detection.
    Pass return_tone_freq=True to also receive the detected CW tone in Hz.
    """
    freqs, _times, Sxx = spectrogram(audio, sr, nperseg=NFFT, noverlap=NOVERLAP, mode="magnitude")
    tone_freq = detect_tone_freq_from_spec(freqs, Sxx)
    peak_bin = int(np.argmin(np.abs(freqs - tone_freq)))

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
    if return_tone_freq:
        return features, tone_freq
    return features
