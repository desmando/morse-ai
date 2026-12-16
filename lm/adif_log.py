"""ADIF 3.1.7 QSO record formatting, file logging, UDP broadcast, parsing,
session summaries, and ARRL Field Day Cabrillo 3.0 export.

Verified against the ADIF 3.1.7 specification (adif.org/317/ADIF_317.htm):
  - Case-insensitive <TAG:LENGTH>VALUE specifiers; header ends with <EOH>,
    each QSO record ends with <EOR>.
  - CLASS, ARRL_SECT, SRX_STRING describe the contacted station;
    STATION_CALLSIGN, MY_ARRL_SECT, STX_STRING describe our station.
  - CONTEST_ID for ARRL Field Day is "ARRL-FIELD-DAY".

Usage:
  morse-log --adif /path/to/qso_log.adi --summary
  morse-log --adif /path/to/qso_log.adi --cabrillo field_day.cbr --my-call W1ABC --my-class 3A --my-section ENY
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import re
import socket

from paths import DATA_ROOT

ADIF_VERSION = "3.1.7"

_FIELD_RE = re.compile(r"<([A-Za-z_0-9]+)(?::(\d+)(?::[A-Za-z])?)?>")

# (lower_mhz, upper_mhz, band_name) - standard amateur HF/VHF band edges.
BAND_EDGES = [
    (1.8, 2.0, "160m"), (3.5, 4.0, "80m"), (5.3, 5.4, "60m"),
    (7.0, 7.3, "40m"), (10.1, 10.15, "30m"), (14.0, 14.35, "20m"),
    (18.068, 18.168, "17m"), (21.0, 21.45, "15m"), (24.89, 24.99, "12m"),
    (28.0, 29.7, "10m"), (50.0, 54.0, "6m"), (144.0, 148.0, "2m"),
]

# Fallback nominal Cabrillo frequency (kHz) when only BAND is present in ADIF.
_BAND_DEFAULT_KHZ = {
    "160m": "1800", "80m": "3500", "60m": "5332", "40m": "7000",
    "30m": "10100", "20m": "14000", "17m": "18068", "15m": "21000",
    "12m": "24890", "10m": "28000", "6m": "50", "2m": "144",
}


def freq_to_band(freq_mhz: float) -> str:
    for lo, hi, name in BAND_EDGES:
        if lo <= freq_mhz <= hi:
            return name
    return ""


def _field(tag: str, value: str) -> str:
    return f"<{tag}:{len(value)}>{value}"


def format_qso_record(my_call: str, their_call: str, freq_hz: float | None = None,
                      mode: str = "CW", when=None, *,
                      band: str | None = None,
                      my_class: str | None = None, my_section: str | None = None,
                      their_exchange: tuple[str, str] | None = None,
                      rst_sent: str | None = None, rst_rcvd: str | None = None,
                      their_name: str | None = None, their_qth: str | None = None) -> str:
    """Return one ADIF QSO record (fields + <EOR>, newline-terminated).

    `freq_hz` is optional so radios without CI-V/rigctld polling (or receive-only
    sessions) still log cleanly, optionally with a manually supplied `band`.
    """
    when = when or datetime.now(timezone.utc)

    fields = [
        _field("CALL", their_call.upper()),
        _field("QSO_DATE", when.strftime("%Y%m%d")),
        _field("TIME_ON", when.strftime("%H%M%S")),
    ]

    resolved_band = band.lower() if band else ""
    if freq_hz is not None:
        freq_mhz = freq_hz / 1e6
        fields.append(_field("FREQ", f"{freq_mhz:.6f}"))
        if not resolved_band:
            resolved_band = freq_to_band(freq_mhz)

    fields.extend([
        _field("MODE", mode.upper()),
        _field("STATION_CALLSIGN", my_call.upper()),
    ])
    if resolved_band:
        fields.append(_field("BAND", resolved_band))

    if my_section:
        my_exchange_str = f"{my_class} {my_section}" if my_class else my_section
        fields.append(_field("MY_ARRL_SECT", my_section.upper()))
        fields.append(_field("STX_STRING", my_exchange_str.upper()))
        fields.append(_field("CONTEST_ID", "ARRL-FIELD-DAY"))
    if their_exchange:
        their_class, their_section = their_exchange
        fields.append(_field("CLASS", their_class.upper()))
        fields.append(_field("ARRL_SECT", their_section.upper()))
        fields.append(_field("SRX_STRING", f"{their_class} {their_section}".upper()))

    if rst_sent:
        fields.append(_field("RST_SENT", rst_sent))
    if rst_rcvd:
        fields.append(_field("RST_RCVD", rst_rcvd))
    if their_name:
        fields.append(_field("NAME", their_name.upper()))
    if their_qth:
        fields.append(_field("QTH", their_qth.upper()))

    return " ".join(fields) + " <EOR>\n"


def _adif_header() -> str:
    return (
        "morse-ai QSO log\n"
        f"<ADIF_VER:{len(ADIF_VERSION)}>{ADIF_VERSION}\n"
        "<PROGRAMID:8>morse-ai\n"
        "<EOH>\n"
    )


def append_qso(log_path, **kwargs) -> str:
    """Format one QSO record and append it to log_path, writing the ADIF header if new."""
    record = format_qso_record(**kwargs)
    path = Path(log_path)
    is_new = not path.exists()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        if is_new:
            f.write(_adif_header())
        f.write(record)
    return record


def broadcast_qso_udp(record: str, host: str = "255.255.255.255", port: int = 2333) -> None:
    """Broadcast one ADIF QSO record over UDP for external logging software."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        if host == "255.255.255.255" or host.endswith(".255"):
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
        sock.sendto(record.encode("utf-8"), (host, port))


def parse_records(text: str) -> list[dict]:
    """Parse ADIF <TAG:LENGTH>VALUE records, skipping everything before <EOH>."""
    records = []
    current: dict = {}
    in_header = True
    pos = 0
    while pos < len(text):
        m = _FIELD_RE.search(text, pos)
        if not m:
            break
        tag = m.group(1).upper()
        length = m.group(2)
        if tag == "EOH":
            in_header = False
            pos = m.end()
            continue
        if tag == "EOR":
            if not in_header:
                records.append(current)
            current = {}
            pos = m.end()
            continue
        if length is None:
            pos = m.end()
            continue
        length = int(length)
        value_start = m.end()
        value = text[value_start:value_start + length]
        pos = value_start + length
        if not in_header:
            current[tag] = value
    return records


def load_worked_calls(log_path) -> dict[str, set[str]]:
    """Return {band: {callsign, ...}} from an existing ADIF log, or {} if absent."""
    path = Path(log_path)
    if not path.exists():
        return {}
    worked: dict[str, set[str]] = {}
    for rec in parse_records(path.read_text(encoding="utf-8")):
        call, band = rec.get("CALL"), rec.get("BAND")
        if call and band:
            worked.setdefault(band.lower(), set()).add(call.upper())
    return worked


def count_qsos(log_path) -> int:
    """Return the total number of QSO records in an existing ADIF log, or 0."""
    path = Path(log_path)
    if not path.exists():
        return 0
    return len(parse_records(path.read_text(encoding="utf-8")))


def summarize_records(records: list[dict]) -> dict:
    """Compute QSO totals, per-band counts, unique callsigns, and duplicate count."""
    by_band: Counter[str] = Counter()
    seen_band_call: set[tuple[str, str]] = set()
    unique_calls: set[str] = set()
    duplicates = 0

    for rec in records:
        call = rec.get("CALL", "").upper()
        band = rec.get("BAND", "unknown").lower() or "unknown"
        by_band[band] += 1
        if call:
            unique_calls.add(call)
            key = (band, call)
            if band != "unknown" and key in seen_band_call:
                duplicates += 1
            seen_band_call.add(key)

    return {
        "total_qsos": len(records),
        "unique_calls": len(unique_calls),
        "duplicates": duplicates,
        "by_band": dict(sorted(by_band.items())),
    }


def _cabrillo_freq(rec: dict) -> str:
    if "FREQ" in rec:
        try:
            mhz = float(rec["FREQ"])
            if mhz >= 50.0:
                return str(int(mhz))
            return str(int(round(mhz * 1000)))
        except ValueError:
            pass
    band = rec.get("BAND", "").lower()
    return _BAND_DEFAULT_KHZ.get(band, "14000")


def export_field_day_cabrillo(records: list[dict], my_call: str, my_class: str,
                              my_section: str, club: str = "") -> str:
    """Format ADIF records into an ARRL Field Day Cabrillo 3.0 log string."""
    my_call = my_call.upper()
    my_class = my_class.upper()
    my_section = my_section.upper()

    lines = [
        "START-OF-LOG: 3.0",
        "CONTEST: ARRL-FIELD-DAY",
        f"CALLSIGN: {my_call}",
        "CATEGORY-OPERATOR: SINGLE-OP",
        "CATEGORY-MODE: CW",
        f"LOCATION: {my_section}",
        "CREATED-BY: morse-ai",
    ]
    if club:
        lines.append(f"CLUB: {club}")

    for rec in records:
        call = rec.get("CALL", "").upper()
        if not call:
            continue
        freq = _cabrillo_freq(rec)
        mode = "CW" if rec.get("MODE", "CW").upper() == "CW" else rec.get("MODE", "CW").upper()
        raw_date = rec.get("QSO_DATE", "19700101")
        date_str = f"{raw_date[:4]}-{raw_date[4:6]}-{raw_date[6:8]}" if len(raw_date) == 8 else raw_date
        time_str = rec.get("TIME_ON", "0000")[:4].ljust(4, "0")
        sent_call = rec.get("STATION_CALLSIGN", my_call).upper()
        sent_exch = rec.get("STX_STRING", f"{my_class} {my_section}").upper()
        rcvd_exch = rec.get("SRX_STRING") or f"{rec.get('CLASS', '')} {rec.get('ARRL_SECT', '')}".strip()
        rcvd_exch = rcvd_exch.upper() or "-- --"
        lines.append(
            f"QSO: {freq:>5} {mode:<2} {date_str} {time_str} "
            f"{sent_call:<13} {sent_exch:<10} {call:<13} {rcvd_exch}"
        )

    lines.append("END-OF-LOG:")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description="Inspect ADIF logs and export ARRL Field Day Cabrillo 3.0.")
    parser.add_argument("--adif", default=str(DATA_ROOT / "logs" / "qso_log.adi"), help="input ADIF log path")
    parser.add_argument("--summary", action="store_true", help="print QSO and band summary")
    parser.add_argument("--cabrillo", default=None, metavar="OUT_PATH",
                        help="write an ARRL Field Day Cabrillo 3.0 log to this file")
    parser.add_argument("--my-call", default=None, help="station callsign for Cabrillo header")
    parser.add_argument("--my-class", default=None, help="Field Day class for Cabrillo header (e.g. 3A)")
    parser.add_argument("--my-section", default=None, help="ARRL/RAC section for Cabrillo header (e.g. ENY)")
    parser.add_argument("--club", default="", help="optional club name for Cabrillo header")
    args = parser.parse_args()

    adif_path = Path(args.adif)
    if not adif_path.exists():
        parser.error(f"ADIF log not found: {adif_path}")

    records = parse_records(adif_path.read_text(encoding="utf-8"))
    if args.summary or not args.cabrillo:
        stats = summarize_records(records)
        print(f"ADIF log: {adif_path}")
        print(f"  Total QSOs:   {stats['total_qsos']}")
        print(f"  Unique calls: {stats['unique_calls']}")
        print(f"  Duplicates:   {stats['duplicates']}")
        if stats["by_band"]:
            print("  By band:")
            for band, count in stats["by_band"].items():
                print(f"    {band:<8} {count}")

    if args.cabrillo:
        if not (args.my_call and args.my_class and args.my_section):
            parser.error("--my-call, --my-class, and --my-section are required with --cabrillo")
        cbr_text = export_field_day_cabrillo(
            records, my_call=args.my_call, my_class=args.my_class,
            my_section=args.my_section, club=args.club,
        )
        out_path = Path(args.cabrillo)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(cbr_text, encoding="utf-8")
        print(f"Wrote Cabrillo log ({len(records)} QSOs) to {out_path}")


if __name__ == "__main__":
    main()
