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
