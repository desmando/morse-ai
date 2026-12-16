"""Operating session state and QSO workflow controller for the live TUI.

Separates pure QSO state transitions, station configuration, CW macros,
callsign/duplicate checks, slash commands, and ADIF/conversation logging from
prompt_toolkit UI widgets so everything is thread-safe and unit-testable.
"""
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
import threading
from typing import Any

from inference.fcc_uls import is_us_pattern
from lm.adif_log import append_qso, broadcast_qso_udp, count_qsos, freq_to_band, load_worked_calls
from lm.contact_responder import (
    extract_name,
    extract_qth,
    extract_rst,
    generate_contact_response,
    generate_ragchew_response,
    is_signoff,
)
from lm.field_day_responder import base_callsign, extract_callsigns, extract_exchange, generate_response
from paths import DATA_ROOT

VALID_MODES = ("field-day", "contact", "ragchew")


def load_station_config_toml(path: str | Path) -> dict[str, Any]:
    """Load station/CLI defaults from a TOML file (Python 3.11+ tomllib).

    Flattens standard sections like [station], [model], [hardware] while
    preserving [macros] as a nested dict of {f1: ..., f2: ...} templates.
    """
    try:
        import tomllib
    except ImportError as exc:  # pragma: no cover - Python 3.10 fallback
        raise RuntimeError("--config requires Python 3.11+ (built-in tomllib)") from exc

    raw = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    merged: dict[str, Any] = {}
    for k, v in raw.items():
        if k == "macros" and isinstance(v, dict):
            merged["macros"] = {mk.lower(): str(mv) for mk, mv in v.items()}
        elif isinstance(v, dict):
            merged.update(v)
        else:
            merged[k] = v
    return merged


@dataclass
class StationConfig:
    my_call: str
    mode: str = "field-day"
    my_class: str | None = None
    my_section: str | None = None
    my_name: str = ""
    my_qth: str = ""
    my_rst: str = "599"
    band: str | None = None
    tx_wpm: float = 20.0
    tx_wpm_step: float = 5.0
    tx_wpm_min: float = 5.0
    tx_wpm_max: float = 40.0
    tx_jitter: float = 0.08
    adif_log: str = str(DATA_ROOT / "logs" / "qso_log.adi")
    conversation_log: str = str(DATA_ROOT / "logs" / "conversation_log.jsonl")
    udp_log_enabled: bool = True
    udp_log_host: str = "255.255.255.255"
    udp_log_port: int = 2333
    civ_enabled: bool = True
    macros: dict[str, str] = field(default_factory=dict)


@dataclass
class QsoState:
    call: str | None = None
    exchange: tuple[str, str] | None = None
    rst_rcvd: str | None = None
    their_name: str | None = None
    their_qth: str | None = None

    def reset(self) -> None:
        self.call = None
        self.exchange = None
        self.rst_rcvd = None
        self.their_name = None
        self.their_qth = None

    def summary(self) -> str:
        if not self.call:
            return "idle"
        details = []
        if self.exchange:
            details.append(f"{self.exchange[0]} {self.exchange[1]}")
        if self.rst_rcvd:
            details.append(f"RST {self.rst_rcvd}")
        if self.their_name:
            details.append(self.their_name)
        if self.their_qth:
            details.append(self.their_qth)
        return f"{self.call} ({', '.join(details)})" if details else self.call


class OperatingSession:
    """Thread-safe controller for live CW decoding, responses, macros, commands, and logging."""

    def __init__(self, config: StationConfig, active_callsigns: set[str] | None = None,
                 worked_calls: dict[str, set[str]] | None = None, freq_reader=None):
        self.config = config
        self.active_callsigns: set[str] = active_callsigns if active_callsigns is not None else set()
        self.worked_calls: dict[str, set[str]] = (
            worked_calls if worked_calls is not None else load_worked_calls(config.adif_log)
        )
        self.freq_reader = freq_reader
        self.qso = QsoState()
        self.current_wpm: float = config.tx_wpm
        self.manual_band: str | None = config.band.lower() if config.band else None
        self.last_freq_hz: int | None = None
        self.last_tone_hz: float | None = None
        self.last_rms_db: float | None = None
        self.last_suggestion: str = ""
        self.qso_count: int = count_qsos(config.adif_log)
        self.is_transmitting: bool = False
        self._civ_available: bool = config.civ_enabled or (freq_reader is not None)
        self._lock = threading.RLock()

    def log_conversation(self, direction: str, text: str) -> None:
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "direction": direction,
            "text": text,
        }
        log_path = Path(self.config.conversation_log)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")

    def adjust_wpm(self, delta: float) -> float:
        with self._lock:
            self.current_wpm = max(
                self.config.tx_wpm_min,
                min(self.config.tx_wpm_max, self.current_wpm + delta),
            )
            return self.current_wpm

    def set_wpm(self, wpm: float) -> float:
        with self._lock:
            self.current_wpm = max(self.config.tx_wpm_min, min(self.config.tx_wpm_max, wpm))
            return self.current_wpm

    def current_band(self) -> str | None:
        with self._lock:
            if self.manual_band:
                return self.manual_band
            if self.last_freq_hz is not None:
                return freq_to_band(self.last_freq_hz / 1e6) or None
            return None

    def expand_macro(self, slot: str) -> str:
        """Expand a canned CW macro slot ('f1'..'f4') using current station & QSO context."""
        key = slot.lower()
        with self._lock:
            my_call = self.config.my_call.upper()
            my_class = (self.config.my_class or "").upper()
            my_section = (self.config.my_section or "").upper()
            my_name = self.config.my_name.upper()
            my_qth = self.config.my_qth.upper()
            my_rst = self.config.my_rst.upper()
            their_call = (self.qso.call or "").upper()
            their_exch = f"{self.qso.exchange[0]} {self.qso.exchange[1]}" if self.qso.exchange else ""
            prefix = f"{their_call} DE {my_call}" if their_call else f"DE {my_call}"

            custom = self.config.macros.get(key)
            if custom:
                rendered = custom.format(
                    my_call=my_call,
                    my_class=my_class,
                    my_section=my_section,
                    my_name=my_name,
                    my_qth=my_qth,
                    my_rst=my_rst,
                    their_call=their_call,
                    their_exchange=their_exch,
                )
                return " ".join(rendered.split())

            if key == "f1":
                cq_type = "FD" if self.config.mode == "field-day" else "CQ"
                return f"CQ {cq_type} DE {my_call} {my_call} K"

            if key == "f2":
                if self.config.mode == "field-day":
                    return f"{prefix} {my_class} {my_section} {my_class} {my_section} K"
                parts = [f"UR RST {my_rst} {my_rst}"]
                if my_name:
                    parts.append(f"NAME {my_name}")
                if my_qth:
                    parts.append(f"QTH {my_qth}")
                parts.append("HW? K")
                return f"{prefix} " + " ".join(parts)

            if key == "f3":
                return f"{prefix} AGN? K"

            if key == "f4":
                if self.config.mode == "field-day":
                    return f"R {their_exch} TU 73" if their_exch else f"{prefix} TU 73"
                return f"{prefix} 73 TU SK"

            return ""

    def _poll_frequency_safe(self, keyer, *, warn_on_disable: bool = True) -> tuple[int | None, list[str]]:
        """Query radio frequency via rigctld (if configured) or Icom CI-V; auto-pause on failure."""
        notes: list[str] = []
        reader = self.freq_reader or keyer
        if reader is None or not self._civ_available:
            return None, notes
        # Avoid polling CI-V over the shared serial port while keying CW.
        if self.freq_reader is None and self.is_transmitting:
            return None, notes
        try:
            freq_hz = reader.read_frequency()
            self.last_freq_hz = freq_hz
            return freq_hz, notes
        except Exception as exc:
            self._civ_available = False
            if warn_on_disable:
                backend = "rigctld" if self.freq_reader is not None else "CI-V"
                notes.append(
                    f"[{backend} frequency poll failed ({exc}) - pausing auto-poll; "
                    f"use /band <band> for manual band or /civ to retry]"
                )
            return None, notes

    def handle_decoded_text(self, text: str, keyer=None,
                            tone_hz: float | None = None,
                            rms_db: float | None = None) -> tuple[list[str], str]:
        """Process one decoded text chunk and return (transcript_lines, suggested_response)."""
        messages: list[str] = [text]
        self.log_conversation("received", text)
        text_upper = text.upper()

        with self._lock:
            if tone_hz is not None:
                self.last_tone_hz = tone_hz
            if rms_db is not None:
                self.last_rms_db = rms_db

            if "QRQ" in text_upper:
                new_wpm = self.adjust_wpm(self.config.tx_wpm_step)
                messages.append(f"[QRQ heard - sending speed up to {new_wpm:.0f} WPM]")
            elif "QRS" in text_upper:
                new_wpm = self.adjust_wpm(-self.config.tx_wpm_step)
                messages.append(f"[QRS heard - sending speed down to {new_wpm:.0f} WPM]")

            calls = extract_callsigns(text_upper)
            my_base = base_callsign(self.config.my_call)
            their_call = next((c for c in calls if base_callsign(c) != my_base), None)

            if their_call and self.active_callsigns:
                their_base = base_callsign(their_call)
                if is_us_pattern(their_base) and their_base not in self.active_callsigns:
                    messages.append(
                        f"[{their_call} looks like a US callsign but isn't in the FCC "
                        f"active-license list - verify before logging]"
                    )

            band = self.manual_band
            if band is None and their_call and (self.freq_reader is not None or keyer is not None):
                freq_hz, poll_notes = self._poll_frequency_safe(keyer)
                messages.extend(poll_notes)
                if freq_hz is not None:
                    band = freq_to_band(freq_hz / 1e6) or None
            if band is None:
                band = self.current_band()

            already_worked = bool(
                band and their_call and their_call.upper() in self.worked_calls.get(band, set())
            )

            if self.config.mode == "field-day":
                my_class = (self.config.my_class or "").upper()
                my_section = (self.config.my_section or "").upper()
                exchange = extract_exchange(text_upper, exclude=(my_class, my_section))
                if already_worked and exchange:
                    response = f"{their_call} DE {self.config.my_call.upper()} QSO B4 {band.upper()} K"
                elif already_worked and "CQ" in text_upper:
                    response = f"[{their_call} already logged on {band} - not calling]"
                else:
                    if their_call:
                        self.qso.call = their_call
                    if exchange:
                        self.qso.exchange = exchange
                    response = generate_response(text, self.config.my_call, my_class, my_section)

            elif self.config.mode == "contact":
                if their_call:
                    self.qso.call = their_call
                rst = extract_rst(text_upper)
                if rst:
                    self.qso.rst_rcvd = rst
                name = extract_name(text_upper)
                if name:
                    self.qso.their_name = name
                qth = extract_qth(text_upper)
                if qth:
                    self.qso.their_qth = qth
                if already_worked and "CQ" in text_upper:
                    response = f"[{their_call} already logged on {band} - not calling]"
                else:
                    response = generate_contact_response(
                        text, self.config.my_call, self.config.my_name,
                        self.config.my_qth, self.config.my_rst,
                    )

            else:  # ragchew
                if their_call:
                    self.qso.call = their_call
                response = generate_ragchew_response(text, self.config.my_call)

            self.last_suggestion = response
            return messages, response

    def is_signoff_transmission(self, text: str) -> bool:
        sent_upper = text.upper()
        if self.config.mode == "field-day":
            return "TU 73" in sent_upper or is_signoff(sent_upper)
        return is_signoff(sent_upper)

    def complete_transmission(self, text: str, keyer=None) -> list[str]:
        """Record a finished transmission and auto-log if it was a sign-off."""
        self.log_conversation("sent", text)
        if self.is_signoff_transmission(text):
            return self.log_current_qso(keyer=keyer)
        return []

    def log_current_qso(self, keyer=None) -> list[str]:
        """Log `self.qso` to ADIF (+ optional UDP) even when CI-V frequency polling fails."""
        messages: list[str] = []
        with self._lock:
            if not self.qso.call:
                messages.append("[no callsign captured for this QSO - not logged]")
                return messages

            freq_hz, poll_notes = self._poll_frequency_safe(keyer, warn_on_disable=False)
            messages.extend(poll_notes)

            band = self.manual_band
            if freq_hz is not None:
                band = band or (freq_to_band(freq_hz / 1e6) or None)
                messages.append(f"[QSO complete @ {freq_hz / 1e6:.4f} MHz]")
            elif band:
                messages.append(f"[QSO complete on {band} (manual band, no CI-V freq)]")
            else:
                messages.append("[QSO complete (no frequency/band available)]")

            try:
                if self.config.mode == "field-day":
                    record = append_qso(
                        self.config.adif_log,
                        my_call=self.config.my_call,
                        their_call=self.qso.call,
                        freq_hz=freq_hz,
                        band=band,
                        my_class=self.config.my_class,
                        my_section=self.config.my_section,
                        their_exchange=self.qso.exchange,
                    )
                else:
                    record = append_qso(
                        self.config.adif_log,
                        my_call=self.config.my_call,
                        their_call=self.qso.call,
                        freq_hz=freq_hz,
                        band=band,
                        rst_sent=self.config.my_rst,
                        rst_rcvd=self.qso.rst_rcvd,
                        their_name=self.qso.their_name,
                        their_qth=self.qso.their_qth,
                    )
                if band:
                    self.worked_calls.setdefault(band, set()).add(self.qso.call.upper())
                self.qso_count += 1
                messages.append(f"[logged {self.qso.call} to {self.config.adif_log}]")

                if self.config.udp_log_enabled:
                    try:
                        broadcast_qso_udp(
                            record, host=self.config.udp_log_host, port=self.config.udp_log_port
                        )
                        messages.append(
                            f"[broadcast via UDP to {self.config.udp_log_host}:{self.config.udp_log_port}]"
                        )
                    except Exception as exc:
                        messages.append(f"[UDP broadcast failed: {exc}]")
            except Exception as exc:
                messages.append(f"[ADIF log write failed: {exc}]")
            finally:
                self.qso.reset()

            return messages

    def reset_qso(self) -> list[str]:
        with self._lock:
            prev = self.qso.call
            self.qso.reset()
            return [f"[cleared current QSO ({prev})]" if prev else "[current QSO already empty]"]

    def handle_command(self, raw: str, keyer=None) -> list[str] | None:
        """Execute an operator slash command (e.g. /band 20m, /wpm 22, /stats, /log).

        Returns None if `raw` is not a slash command.
        """
        stripped = raw.strip()
        if not stripped.startswith("/"):
            return None

        parts = stripped.split()
        cmd = parts[0].lower()
        arg = parts[1] if len(parts) > 1 else ""

        with self._lock:
            if cmd == "/band":
                if not arg:
                    return [f"[current band: {self.current_band() or 'unset'} (usage: /band 20m | /band clear)]"]
                if arg.lower() == "clear":
                    self.manual_band = None
                    return ["[manual band cleared]"]
                self.manual_band = arg.lower()
                return [f"[manual band set to {self.manual_band}]"]

            if cmd == "/wpm":
                try:
                    val = float(arg)
                except ValueError:
                    return [f"[current speed: {self.current_wpm:.0f} WPM (usage: /wpm 22)]"]
                new_wpm = self.set_wpm(val)
                return [f"[sending speed set to {new_wpm:.0f} WPM]"]

            if cmd == "/mode":
                if arg not in VALID_MODES:
                    return [f"[invalid mode {arg!r} - choose from: {', '.join(VALID_MODES)}]"]
                if arg == "field-day" and (not self.config.my_class or not self.config.my_section):
                    return ["[cannot switch to field-day without --my-class and --my-section]"]
                self.config.mode = arg
                return [f"[mode switched to {arg}]"]

            if cmd == "/clear":
                return self.reset_qso()

            if cmd == "/log":
                return self.log_current_qso(keyer=keyer)

            if cmd in ("/civ", "/rig"):
                self._civ_available = True
                freq_hz, notes = self._poll_frequency_safe(keyer)
                if freq_hz is not None:
                    backend = "rigctld" if self.freq_reader is not None else "CI-V"
                    return notes + [f"[{backend} OK: {freq_hz / 1e6:.4f} MHz]"]
                return notes or ["[frequency polling enabled]"]

            if cmd == "/stats":
                band_counts = ", ".join(
                    f"{b}: {len(calls)}" for b, calls in sorted(self.worked_calls.items())
                ) or "none"
                civ_state = "on" if self._civ_available else "paused/off"
                return [
                    f"[stats: {self.qso_count} total QSOs | unique by band: {band_counts} | "
                    f"WPM: {self.current_wpm:.0f} | CI-V: {civ_state}]"
                ]

            if cmd == "/help":
                return [
                    "[commands: /band <20m|clear> | /wpm <n> | /mode <field-day|contact|ragchew> | "
                    "/log | /clear | /stats | /civ | /help]",
                    "[hotkeys: F1=CQ F2=Exch F3=AGN F4=73 | F5/F6=WPM -/+ | Enter=send | "
                    "Esc=abort TX | Tab=switch pane | Ctrl+R=apply suggestion | Ctrl+L=log | Ctrl+X=clear | Ctrl+Q=quit]",
                ]

            return [f"[unknown command {cmd!r} - type /help for commands]"]

    def status_line(self) -> str:
        with self._lock:
            band = self.current_band()
            if self.last_freq_hz is not None:
                freq_part = f"{band or '?'} ({self.last_freq_hz / 1e6:.4f} MHz)"
            elif band:
                freq_part = f"{band} (manual)"
            else:
                freq_part = "band unset"
            tone_part = f"{self.last_tone_hz:.0f} Hz" if self.last_tone_hz is not None else "-- Hz"
            if self.last_rms_db is None:
                lvl_part = "-- dB"
            elif self.last_rms_db <= -70.0:
                lvl_part = "SILENT"
            else:
                lvl_part = f"{self.last_rms_db:.0f} dB"
            tx_part = " | TRANSMITTING (Esc to abort)" if self.is_transmitting else ""
            return (
                f" Mode: {self.config.mode} | Working: {self.qso.summary()} | "
                f"Band: {freq_part} | Audio: {lvl_part} / {tone_part} | {self.current_wpm:.0f} WPM | "
                f"QSOs: {self.qso_count}{tx_part} "
            )
