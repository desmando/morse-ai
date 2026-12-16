"""Generate suggested CW responses for normal HF contacts and rag chewing.

Contact stages:
  1. They call CQ                 -> answer with their call + ours.
  2. They call us directly        -> greeting + RST + name + QTH.
  3. They send RST/name/QTH info  -> acknowledge theirs and send ours.
  4. Sign-off (73/SK/CUL/CUAGN)   -> reply with 73 TU SK.

For rag chewing, pre-fills the other station's callsign and our DE line so the
operator can type freely from there.
"""
import argparse
import re
from datetime import datetime

from lm.field_day_responder import base_callsign, extract_callsigns

# Supports both standard numeric reports (599, 579, 449) and CW cut numbers (5NN, 59N).
RST_RE = re.compile(r"\b([1-5][1-9N][1-9N])\b")
NAME_RE = re.compile(r"\bNAME\s+([A-Z]{2,12})\b")
QTH_RE = re.compile(r"\bQTH\s+([A-Z]{2,20}(?:\s+[A-Z]{2,20})?)\b")
SIGNOFF_RE = re.compile(r"\b(73|SK|CUL|CUAGN)\b")


def time_of_day_greeting(now: datetime | None = None) -> str:
    """Return GM (morning), GA (afternoon), or GE (evening) for the current local hour."""
    hour = (now or datetime.now()).hour
    if hour < 12:
        return "GM"
    if hour < 18:
        return "GA"
    return "GE"


def extract_rst(text: str) -> str | None:
    m = RST_RE.search(text.upper())
    return m.group(1) if m else None


def extract_name(text: str) -> str | None:
    m = NAME_RE.search(text.upper())
    return m.group(1).strip() if m else None


def extract_qth(text: str) -> str | None:
    m = QTH_RE.search(text.upper())
    return m.group(1).strip() if m else None


def is_signoff(text: str) -> bool:
    return bool(SIGNOFF_RE.search(text.upper()))


def generate_contact_response(heard: str, my_call: str, my_name: str = "", my_qth: str = "",
                              my_rst: str = "599", *, now: datetime | None = None) -> str:
    heard_upper = heard.upper()
    my_call = my_call.upper()

    calls = extract_callsigns(heard_upper)
    their_call = next((c for c in calls if base_callsign(c) != base_callsign(my_call)), None)
    prefix = f"{their_call} DE {my_call}" if their_call else f"DE {my_call}"

    if is_signoff(heard_upper):
        return f"{prefix} 73 TU SK"

    their_rst = extract_rst(heard_upper)
    their_name = extract_name(heard_upper)
    their_qth = extract_qth(heard_upper)

    if their_rst or their_name or their_qth:
        parts = ["R TU"]
        if their_name:
            parts.append(their_name)
        parts.append(f"UR RST {my_rst} {my_rst}")
        if my_name:
            parts.append(f"NAME {my_name.upper()}")
        if my_qth:
            parts.append(f"QTH {my_qth.upper()}")
        parts.append("HW? K")
        return f"{prefix} " + " ".join(parts)

    if their_call and "CQ" in heard_upper:
        return f"{their_call} DE {my_call} {my_call} K"

    if their_call and base_callsign(my_call) in heard_upper:
        greeting = time_of_day_greeting(now)
        info = f"{greeting} UR RST {my_rst} {my_rst}"
        if my_name:
            info += f" NAME {my_name.upper()}"
        if my_qth:
            info += f" QTH {my_qth.upper()}"
        return f"{prefix} {info} HW? K"

    if their_call:
        return f"{prefix} K"

    return f"DE {my_call} AGN? K"


def generate_ragchew_response(heard: str, my_call: str) -> str:
    """Pre-fill the other station's callsign and our DE line for manual typing."""
    calls = extract_callsigns(heard.upper())
    their_call = next((c for c in calls if base_callsign(c) != base_callsign(my_call)), None)
    if their_call:
        return f"{their_call} DE {my_call.upper()} "
    return f"DE {my_call.upper()} "


def main():
    parser = argparse.ArgumentParser(description="Suggest the next CW transmission for a general HF contact.")
    parser.add_argument("--my-call", required=True)
    parser.add_argument("--my-name", default="")
    parser.add_argument("--my-qth", default="")
    parser.add_argument("--my-rst", default="599", help="RST to send the other station")
    parser.add_argument("--heard", required=True)
    args = parser.parse_args()
    print(generate_contact_response(args.heard, args.my_call, args.my_name, args.my_qth, args.my_rst))


if __name__ == "__main__":
    main()
