"""Generate the next CW transmission for an ARRL Field Day QSO.

Stateless per-message responder:
  1. Exchange (class + section) heard -> acknowledge and sign off (TU 73).
  2. Callsign + CQ heard              -> answer with their call + ours.
  3. Callsign heard (answering us)    -> send our class + section exchange.
  4. Nothing confidently parsed       -> ask for a repeat (AGN).

Usage:
  python lm/field_day_responder.py --my-call W1ABC --my-class 3A --my-section ENY \
      --heard "CQ FD DE K5XYZ K5XYZ K5XYZ K"
"""
import argparse
import re
import sys

from lm.generate_qso_corpus import ARRL_SECTIONS

# Matches standard 1-2 letter prefixes (W1AW, K5XYZ, VE3ABC) as well as
# digit-leading DX prefixes (9A1A, 4X1A, 3DA0RU) and optional portable suffixes
# (/P, /M, /4), without matching bare Field Day classes (3A) or power (100W).
CALLSIGN_RE = re.compile(r"\b(?:[A-Z]{1,2}|[0-9][A-Z]{1,2})[0-9][A-Z]{1,4}(?:/[A-Z0-9]{1,4})?\b")

# Class + adjacent 2-4 letter section abbreviation (e.g. "3A ENY").
# Adjacency avoids colliding with prosigns like "DE" (also Delaware) without
# needing a closed whitelist of sections.
EXCHANGE_RE = re.compile(r"\b(\d{1,2}[A-F])\s+([A-Z]{2,4})\b")


def extract_callsigns(text: str) -> list[str]:
    return CALLSIGN_RE.findall(text.upper())


def base_callsign(callsign: str) -> str:
    """Strip portable/operating suffixes (e.g. 'K5XYZ/P' -> 'K5XYZ')."""
    return callsign.upper().split("/", 1)[0]


def extract_exchange(text: str, exclude: tuple[str, str] | None = None):
    """Return the last (class, section) pair in text not matching `exclude`."""
    text = text.upper()
    candidates = EXCHANGE_RE.findall(text)
    if not candidates:
        return None
    if exclude:
        filtered = [c for c in candidates if c != exclude]
        return filtered[-1] if filtered else None
    return candidates[-1]


def generate_response(heard: str, my_call: str, my_class: str, my_section: str) -> str:
    heard_upper = heard.upper()
    my_call, my_class, my_section = my_call.upper(), my_class.upper(), my_section.upper()

    exchange = extract_exchange(heard_upper, exclude=(my_class, my_section))
    if exchange is not None:
        their_class, their_section = exchange
        return f"R {their_class} {their_section} TU 73"

    calls = extract_callsigns(heard_upper)
    their_call = next((c for c in calls if base_callsign(c) != base_callsign(my_call)), None)
    if their_call:
        if "CQ" in heard_upper:
            return f"{their_call} DE {my_call} {my_call} K"
        return f"{their_call} DE {my_call} {my_class} {my_section} {my_class} {my_section} K"

    return f"DE {my_call} AGN K"


def main():
    parser = argparse.ArgumentParser(description="Suggest the next ARRL Field Day CW transmission.")
    parser.add_argument("--my-call", required=True)
    parser.add_argument("--my-class", required=True, help="e.g. 3A, 1D, 5F")
    parser.add_argument("--my-section", required=True, help="ARRL/RAC section abbreviation, e.g. ENY, WCF")
    parser.add_argument("--heard", required=True, help="decoded text received from the other station")
    args = parser.parse_args()

    if args.my_section.upper() not in ARRL_SECTIONS:
        print(f"warning: {args.my_section!r} isn't in the sample ARRL section list "
              f"({len(ARRL_SECTIONS)} listed) - continuing anyway", file=sys.stderr)

    print(generate_response(args.heard, args.my_call, args.my_class, args.my_section))


if __name__ == "__main__":
    main()
