"""Shared Morse code table and element timing utilities.

Used by both audio synthesis (dataprep/synthesize_morse_audio.py) and live CW
keying (inference/cat_keyer.py) so runtime inference doesn't depend on dataprep.
"""
import random

MORSE_CODE: dict[str, str] = {
    "A": ".-", "B": "-...", "C": "-.-.", "D": "-..", "E": ".", "F": "..-.",
    "G": "--.", "H": "....", "I": "..", "J": ".---", "K": "-.-", "L": ".-..",
    "M": "--", "N": "-.", "O": "---", "P": ".--.", "Q": "--.-", "R": ".-.",
    "S": "...", "T": "-", "U": "..-", "V": "...-", "W": ".--", "X": "-..-",
    "Y": "-.--", "Z": "--..",
    "0": "-----", "1": ".----", "2": "..---", "3": "...--", "4": "....-",
    "5": ".....", "6": "-....", "7": "--...", "8": "---..", "9": "----.",
    ".": ".-.-.-", ",": "--..--", "?": "..--..", "/": "-..-.", "=": "-...-",
    "-": "-....-", "'": ".----.", '"': ".-..-.", "(": "-.--.", ")": "-.--.-",
}


def char_elements(ch: str, dot_s: float, dash_s: float, gap_s: float) -> list[tuple[float, bool]]:
    """Return [(duration_s, is_tone), ...] for a single Morse character."""
    code = MORSE_CODE.get(ch)
    if code is None:
        return []
    elements: list[tuple[float, bool]] = []
    for i, sym in enumerate(code):
        if i > 0:
            elements.append((gap_s, False))
        elements.append((dash_s if sym == "-" else dot_s, True))
    return elements


def jitter_duration(duration: float, rng: random.Random, amount: float) -> float:
    """Nudge an element's duration by a clamped Gaussian factor so keying sounds human."""
    if amount <= 0:
        return duration
    factor = max(0.5, min(1.5, rng.gauss(1.0, amount)))
    return duration * factor


def text_to_key_elements(text: str, wpm: float, timing_jitter: float = 0.0,
                         rng: random.Random | None = None) -> list[tuple[float, bool]]:
    """Return [(duration_s, is_key_down), ...] for `text` at `wpm`."""
    rng = rng or random.Random()
    dot_s = 1.2 / wpm
    dash_s = 3 * dot_s
    intra_gap_s = dot_s
    inter_char_gap_s = 3 * dot_s
    inter_word_gap_s = 7 * dot_s

    elements: list[tuple[float, bool]] = []
    words = text.upper().split(" ")
    for wi, word in enumerate(words):
        chars_in_word = [c for c in word if c in MORSE_CODE]
        for ci, ch in enumerate(chars_in_word):
            for d, is_tone in char_elements(ch, dot_s, dash_s, intra_gap_s):
                elements.append((jitter_duration(d, rng, timing_jitter), is_tone))
            if ci < len(chars_in_word) - 1:
                elements.append((jitter_duration(inter_char_gap_s, rng, timing_jitter), False))
        if wi < len(words) - 1 and chars_in_word:
            elements.append((jitter_duration(inter_word_gap_s, rng, timing_jitter), False))

    return elements


def char_dot_units(ch: str) -> int:
    """Return the standard Morse duration of `ch` in dot units (excluding inter-char gap)."""
    code = MORSE_CODE.get(ch.upper())
    if not code:
        return 0
    return sum(3 if sym == "-" else 1 for sym in code) + (len(code) - 1)


def estimate_wpm_from_char_times(chars_with_time: list[tuple[str, float]],
                                 min_chars: int = 4) -> float | None:
    """Estimate CW speed (WPM) from character start timestamps [(char, t_sec), ...].

    Uses standard PARIS timing (1 dot = 1.2 / WPM seconds). Computes per-pair
    inter-character dot units across consecutive non-space characters (ignoring
    long pauses > 1.5s that indicate manual breaks or silence) and takes the
    median WPM for robustness against CTC frame jitter and Farnsworth gaps.
    """
    if len(chars_with_time) < min_chars:
        return None

    estimates: list[float] = []
    for i in range(len(chars_with_time) - 1):
        ch, t0 = chars_with_time[i]
        next_ch, t1 = chars_with_time[i + 1]
        dt = t1 - t0
        if ch == " " or dt <= 0.04 or dt > 1.5:
            continue
        dots = char_dot_units(ch)
        if dots <= 0:
            continue
        # Time from start of `ch` to start of `next_ch` = char_dots + inter-char gap (3 dots).
        # If the next symbol is a space token, skip (space timestamp is less consistent).
        if next_ch == " ":
            continue
        wpm = 1.2 * (dots + 3) / dt
        if 4.0 <= wpm <= 60.0:
            estimates.append(wpm)

    if len(estimates) < max(2, min_chars - 2):
        return None
    estimates.sort()
    mid = len(estimates) // 2
    if len(estimates) % 2 == 1:
        return estimates[mid]
    return 0.5 * (estimates[mid - 1] + estimates[mid])
