"""Text-based live CW operating console (ARRL Field Day, normal contacts, ragchew).

Top pane shows the scrollable decoded transcript; a status strip shows the
active QSO, band/frequency, audio level & CW pitch, WPM, and QSO count; the
bottom pane is an editable response field that protects operator edits from
being clobbered by incoming decodes.

Supports PyTorch (.pt) and ONNX (.onnx) models, live audio or recorded
--audio-file replay, TOML station configs (--config), canned CW macros
(F1-F4), and slash commands (/band, /wpm, /mode, /log, /clear, /stats, /civ, /help).
"""
import argparse
from collections import deque
import sys
import threading

import serial.tools.list_ports
from prompt_toolkit import Application
from prompt_toolkit.document import Document
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.key_binding.bindings.focus import focus_next, focus_previous
from prompt_toolkit.layout import HSplit, Layout
from prompt_toolkit.shortcuts import button_dialog, radiolist_dialog
from prompt_toolkit.widgets import Frame, Label, TextArea

from inference.cat_keyer import CatKeyer
from inference.fcc_uls import load_active_callsigns
from inference.realtime_decode import (
    MODEL_SAMPLE_RATE,
    StreamDecoder,
    iter_audio_file_stream,
    iter_decoded_stream,
    iter_tci_stream,
    load_model,
    parse_device,
)
from inference.rig_control import RigctldClient, parse_host_port
from inference.session import (
    OperatingSession,
    StationConfig,
    VALID_MODES,
    load_station_config_toml,
    render_station_toml,
)
from paths import DATA_ROOT

# 9600 8N1 - a conservative, widely-supported default for CAT serial links.
DEFAULT_SERIAL_SETTINGS = {"baudrate": 9600, "bytesize": 8, "stopbits": 1, "parity": "N"}
BAUD_RATE_CHOICES = [300, 1200, 2400, 4800, 9600, 19200, 38400, 57600, 115200]
DATA_BITS_CHOICES = [5, 6, 7, 8]
STOP_BITS_CHOICES = [1, 1.5, 2]
PARITY_CHOICES = [("N", "None"), ("E", "Even"), ("O", "Odd"), ("M", "Mark"), ("S", "Space")]
MAX_TRANSCRIPT_LINES = 1000


def prompt_audio_device():
    import sounddevice as sd

    devices = sd.query_devices()
    choices = [(i, f"{i}: {d['name']}") for i, d in enumerate(devices) if d["max_input_channels"] > 0]
    if not choices:
        sys.exit("No audio input devices found.")
    index = radiolist_dialog(
        title="Select audio input device",
        text="Receiving the radio's audio (e.g. a USB sound card fed by its audio-out):",
        values=choices,
    ).run()
    if index is None:
        sys.exit("No audio device selected.")
    return index, devices[index]["name"]


def prompt_serial_port():
    ports = list(serial.tools.list_ports.comports())
    choices = [(p.device, f"{p.device} - {p.description}") for p in ports]
    choices.append((None, "(skip - no CAT control)"))
    return radiolist_dialog(
        title="Select CAT control serial port",
        text="For sending responses as CW via RTS/DTR keying (radio must be in CW mode):",
        values=choices,
        default=None,
    ).run()


def prompt_serial_settings() -> dict:
    change = button_dialog(
        title="Serial settings",
        text="Use default serial settings (9600 baud, 8 data bits, 1 stop bit, no parity)?",
        buttons=[("Use defaults", False), ("Change", True)],
    ).run()
    if not change:
        return dict(DEFAULT_SERIAL_SETTINGS)

    def pick(title, values, default):
        result = radiolist_dialog(title=title, text=f"Select {title.lower()}:",
                                  values=values, default=default).run()
        return default if result is None else result

    return {
        "baudrate": pick("Baud rate", [(b, str(b)) for b in BAUD_RATE_CHOICES],
                         DEFAULT_SERIAL_SETTINGS["baudrate"]),
        "bytesize": pick("Data bits", [(b, str(b)) for b in DATA_BITS_CHOICES],
                         DEFAULT_SERIAL_SETTINGS["bytesize"]),
        "stopbits": pick("Stop bits", [(b, str(b)) for b in STOP_BITS_CHOICES],
                         DEFAULT_SERIAL_SETTINGS["stopbits"]),
        "parity": pick("Parity", PARITY_CHOICES, DEFAULT_SERIAL_SETTINGS["parity"]),
    }


def format_serial_settings(settings: dict) -> str:
    stopbits = settings["stopbits"]
    stopbits_str = str(int(stopbits)) if stopbits == int(stopbits) else str(stopbits)
    return f"{settings['baudrate']} {settings['bytesize']}{settings['parity']}{stopbits_str}"


def list_serial_ports_text() -> str:
    ports = list(serial.tools.list_ports.comports())
    if not ports:
        return "No serial ports found."
    return "\n".join(f"{p.device} - {p.description}" for p in ports)


def run_init_config_wizard(out_path: str) -> None:
    """Interactive terminal prompts to generate a ready-to-use station.toml."""
    print(f"Creating station config at {out_path} (press Enter to accept defaults)\n")

    def ask(prompt_text: str, default: str = "", required: bool = False) -> str:
        suffix = f" [{default}]" if default else ""
        while True:
            val = input(f"{prompt_text}{suffix}: ").strip()
            if val:
                return val
            if default or not required:
                return default
            print("  (required)")

    values: dict = {}
    values["my_call"] = ask("Your callsign", required=True).upper()

    while True:
        mode = ask("Operating mode (field-day / contact / ragchew)", "field-day").lower()
        if mode in VALID_MODES:
            values["mode"] = mode
            break
        print(f"  choose one of: {', '.join(VALID_MODES)}")

    if mode == "field-day":
        values["my_class"] = ask("Field Day class (e.g. 3A)", "1A").upper()
        values["my_section"] = ask("ARRL/RAC section (e.g. ENY)", required=True).upper()
    else:
        values["my_name"] = ask("Your name (optional)")
        values["my_qth"] = ask("Your QTH (optional)")
        values["my_rst"] = ask("Default RST to send", "599")

    values["checkpoint"] = ask("Path to .onnx or .pt model checkpoint (optional)")
    values["lm"] = ask("Path to ham_char_lm.json (optional)")

    print("\nAvailable audio devices:")
    try:
        import sounddevice as sd

        for i, d in enumerate(sd.query_devices()):
            if d["max_input_channels"] > 0:
                print(f"  {i}: {d['name']}")
    except Exception as exc:
        print(f"  (could not list audio devices: {exc})")
    values["device"] = ask("Audio input device name or index (leave blank to prompt at launch)")

    print("\nAvailable serial ports:")
    print("  " + list_serial_ports_text().replace("\n", "\n  "))
    serial_port = ask("CAT serial port for CW keying (optional, e.g. COM5 or /dev/ttyUSB0)")
    if serial_port:
        values["serial_port"] = serial_port
        key_line = ask("CW keying control line (rts / dtr)", "rts").lower()
        values["key_line"] = key_line if key_line in ("rts", "dtr") else "rts"

    freq_src = ask("Frequency polling (civ / rigctld / manual / none)", "civ").lower()
    if freq_src == "rigctld":
        values["rigctld"] = ask("Hamlib rigctld address", "127.0.0.1:4532")
        values["no_civ"] = True
    elif freq_src == "manual":
        values["no_civ"] = True
        values["band"] = ask("Default band (e.g. 20m)", "20m").lower()
    elif freq_src == "none":
        values["no_civ"] = True
    else:
        values["civ_address"] = ask("Icom CI-V address", "0x94")

    wpm_raw = ask("Default transmit WPM", "20")
    try:
        values["tx_wpm"] = float(wpm_raw)
    except ValueError:
        values["tx_wpm"] = 20.0

    from pathlib import Path
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(render_station_toml(values), encoding="utf-8")
    print(f"\nWrote {target}\nRun with: morse-ai --config {target}")


class OperatingConsole:
    """Thread-safe prompt_toolkit UI wrapping OperatingSession and CatKeyer."""

    def __init__(self, session: OperatingSession, device_name: str,
                 serial_port: str | None, serial_settings: dict | None,
                 keyer: CatKeyer | None, fake_decode: bool = False,
                 live_preview: bool = False):
        self.session = session
        self.device_name = device_name
        self.serial_port = serial_port
        self.serial_settings = serial_settings
        self.keyer = keyer
        self.fake_decode = fake_decode
        self.live_preview = live_preview

        self._transcript_lines: deque[str] = deque(maxlen=MAX_TRANSCRIPT_LINES)
        self._last_autofilled: str = ""
        self._tx_lock = threading.Lock()
        self._tx_abort_event: threading.Event | None = None

        self.transcript_area = TextArea(text="", read_only=True, scrollbar=True, wrap_lines=True)
        self.response_area = TextArea(text="", multiline=False, accept_handler=self._on_response_accept)
        self.inject_area = (
            TextArea(text="", multiline=False, accept_handler=self._on_inject_accept)
            if fake_decode else None
        )

        cat_status = (
            f"{serial_port} @ {format_serial_settings(serial_settings)}"
            if serial_port and serial_settings else "none (receive/log only)"
        )
        self.header = Label(
            text=f" Audio: {device_name!r} | CAT: {cat_status} | DE {session.config.my_call.upper()} | "
                 f"Type /help for commands | Ctrl+Q to quit "
        )
        self.status_bar = Label(text=session.status_line())
        self.preview_bar = Label(text=" Live preview: ") if live_preview else None
        self.suggestion_bar = Label(text=" Suggestion: (waiting for decoded audio) ")
        self.macro_bar = Label(
            text=" Macros: F1=CQ  F2=Exch  F3=AGN  F4=73 | F5/F6=WPM -/+ | Ctrl+R=Apply  Ctrl+L=Log  Ctrl+X=Clear "
        )

        panes = [self.header, self.status_bar, Frame(self.transcript_area, title="Decoded (Tab to focus/scroll)")]
        if self.preview_bar is not None:
            panes.append(self.preview_bar)
        if self.inject_area is not None:
            panes.append(Frame(self.inject_area, title="Inject pretend decoded text (Enter to feed in)"))
        panes.append(self.suggestion_bar)
        panes.append(Frame(self.response_area, title="Response (Enter=send/command, Esc=abort)"))
        panes.append(self.macro_bar)

        kb = self._build_keybindings()
        focused = self.inject_area if self.inject_area is not None else self.response_area
        self.app = Application(
            layout=Layout(HSplit(panes), focused_element=focused),
            key_bindings=kb,
            full_screen=True,
            mouse_support=True,
        )

    def _build_keybindings(self) -> KeyBindings:
        kb = KeyBindings()

        @kb.add("c-c")
        @kb.add("c-q")
        def _quit(event):
            event.app.exit()

        @kb.add("escape")
        def _abort(event):
            self.abort_tx()

        @kb.add("c-r")
        def _apply_suggestion(event):
            if self.session.last_suggestion:
                self._set_response_text(self.session.last_suggestion)

        @kb.add("c-x")
        def _clear_qso(event):
            self.append_lines(self.session.reset_qso())

        @kb.add("c-l")
        def _manual_log(event):
            self.append_lines(self.session.log_current_qso(keyer=self.keyer))

        for slot in ("f1", "f2", "f3", "f4"):
            @kb.add(slot)
            def _fill_macro(event, _slot=slot):
                text = self.session.expand_macro(_slot)
                if text:
                    self._set_response_text(text)
                    self.app.layout.focus(self.response_area)

        @kb.add("f5")
        def _slower(event):
            wpm = self.session.adjust_wpm(-self.session.config.tx_wpm_step)
            self.append_lines([f"[sending speed down to {wpm:.0f} WPM]"])

        @kb.add("f6")
        def _faster(event):
            wpm = self.session.adjust_wpm(self.session.config.tx_wpm_step)
            self.append_lines([f"[sending speed up to {wpm:.0f} WPM]"])

        kb.add("tab")(focus_next)
        kb.add("s-tab")(focus_previous)
        return kb

    def _call_on_ui(self, fn) -> None:
        """Marshal mutations onto prompt_toolkit's event loop when running."""
        loop = getattr(self.app, "loop", None)
        if loop is not None and loop.is_running():
            loop.call_soon_threadsafe(fn)
        else:
            fn()

    def _refresh_status_ui(self) -> None:
        self.status_bar.text = self.session.status_line()
        self.app.invalidate()

    def _set_response_text(self, text: str) -> None:
        self._last_autofilled = text
        self.response_area.buffer.set_document(Document(text, cursor_position=len(text)))
        self.app.invalidate()

    def append_lines(self, lines: list[str]) -> None:
        if not lines:
            return

        def _update():
            for line in lines:
                self._transcript_lines.append(line)
            rendered = "\n".join(self._transcript_lines) + "\n"
            self.transcript_area.buffer.set_document(
                Document(rendered, cursor_position=len(rendered)), bypass_readonly=True
            )
            self._refresh_status_ui()

        self._call_on_ui(_update)

    def append_line(self, line: str) -> None:
        self.append_lines([line])

    def set_preview(self, text: str) -> None:
        if self.preview_bar is None:
            return

        def _update():
            self.preview_bar.text = f" Live preview: {text} "
            self.app.invalidate()

        self._call_on_ui(_update)

    def handle_decoded_text(self, text: str, tone_hz: float | None = None,
                            rms_db: float | None = None, rx_wpm: float | None = None) -> None:
        messages, suggestion = self.session.handle_decoded_text(
            text, keyer=self.keyer, tone_hz=tone_hz, rms_db=rms_db, rx_wpm=rx_wpm,
        )

        def _update():
            for line in messages:
                self._transcript_lines.append(line)
            rendered = "\n".join(self._transcript_lines) + "\n"
            self.transcript_area.buffer.set_document(
                Document(rendered, cursor_position=len(rendered)), bypass_readonly=True
            )

            # Never clobber text the operator is actively editing.
            current = self.response_area.text
            if current == "" or current == self._last_autofilled:
                self._set_response_text(suggestion)
                self.suggestion_bar.text = f" Suggestion (auto-filled): {suggestion} "
            else:
                self.suggestion_bar.text = f" New suggestion (Ctrl+R to apply): {suggestion} "
            self._refresh_status_ui()

        self._call_on_ui(_update)

    def abort_tx(self) -> None:
        abort_event = self._tx_abort_event
        if abort_event is not None:
            abort_event.set()
            self.append_line("[transmission aborted]")

    def _on_inject_accept(self, buf) -> bool:
        text = buf.text.strip()
        if text:
            self.handle_decoded_text(text)
        return False

    def _on_response_accept(self, buf) -> bool:
        text = buf.text.strip()
        self._last_autofilled = ""
        if not text:
            return False

        cmd_output = self.session.handle_command(text, keyer=self.keyer)
        if cmd_output is not None:
            self.append_lines(cmd_output)
            return False

        if text.startswith("["):
            return False  # Informational duplicate-contact notice; never transmit.

        # Receive-only / paddle-only mode (no CAT keyer): still record & log QSOs.
        if self.keyer is None:
            self.append_line(f"[sent (no CAT)] {text}")
            self.append_lines(self.session.complete_transmission(text, keyer=None))
            return False

        if not self._tx_lock.acquire(blocking=False):
            self.append_line("[already transmitting - wait or press Esc to abort]")
            return False

        def tx_worker():
            abort_event = threading.Event()
            self._tx_abort_event = abort_event
            self.session.is_transmitting = True
            self._call_on_ui(self._refresh_status_ui)
            try:
                self.keyer.send_text(
                    text,
                    wpm=self.session.current_wpm,
                    timing_jitter=self.session.config.tx_jitter,
                    abort_event=abort_event,
                )
                if abort_event.is_set():
                    return
                self.append_line(f"[TX @ {self.session.current_wpm:.0f} WPM] {text}")
                self.session.is_transmitting = False
                self.append_lines(self.session.complete_transmission(text, keyer=self.keyer))
            except Exception as exc:
                self.append_line(f"[transmit error: {exc}]")
            finally:
                self._tx_abort_event = None
                self.session.is_transmitting = False
                self._tx_lock.release()
                self._call_on_ui(self._refresh_status_ui)

        threading.Thread(target=tx_worker, daemon=True).start()
        return False


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Real-time CW decoder, auto-responder, and operating console."
    )
    parser.add_argument("--list-devices", action="store_true", help="list available audio devices and exit")
    parser.add_argument("--list-ports", action="store_true", help="list available serial ports and exit")
    parser.add_argument("--init-config", nargs="?", const="station.toml", default=None, metavar="PATH",
                        help="interactive wizard to create a station.toml config file and exit")
    parser.add_argument("--config", default=None,
                        help="optional TOML station config file (CLI flags override config values)")
    parser.add_argument("--checkpoint", default=None,
                        help="path to a .pt checkpoint or .onnx model (required unless --fake-decode)")
    parser.add_argument("--vocab", default=None,
                        help="optional vocab.txt override (normally read from checkpoint/ONNX metadata)")
    parser.add_argument("--fake-decode", action="store_true",
                        help="skip audio/model and add a manual text injection field for testing")
    parser.add_argument("--audio-file", default=None,
                        help="replay a recorded .wav/.mp3/.flac file instead of capturing live audio")
    parser.add_argument("--realtime-replay", action="store_true",
                        help="with --audio-file, pace playback at 1x real-time speed")
    parser.add_argument("--device", default=None, help="audio input device name or index")
    parser.add_argument("--serial-port", default=None, help="CAT serial port (e.g. COM5, /dev/ttyUSB0)")
    parser.add_argument("--baud-rate", type=int, default=DEFAULT_SERIAL_SETTINGS["baudrate"])
    parser.add_argument("--data-bits", type=int, default=DEFAULT_SERIAL_SETTINGS["bytesize"])
    parser.add_argument("--stop-bits", type=float, default=DEFAULT_SERIAL_SETTINGS["stopbits"])
    parser.add_argument("--parity", default=DEFAULT_SERIAL_SETTINGS["parity"], choices=["N", "E", "O", "M", "S"])
    parser.add_argument("--tx-wpm", type=float, default=20.0, help="starting CW transmit speed")
    parser.add_argument("--tx-wpm-step", type=float, default=5.0, help="WPM step for QRQ/QRS and F5/F6")
    parser.add_argument("--tx-wpm-min", type=float, default=5.0)
    parser.add_argument("--tx-wpm-max", type=float, default=40.0)
    parser.add_argument("--tx-jitter", type=float, default=0.08, help="relative per-element timing jitter")
    parser.add_argument("--key-line", default="rts", choices=["rts", "dtr"], help="serial CW keying line")
    parser.add_argument("--civ-address", default="0x94", help="Icom CI-V address (IC-7300 default: 0x94)")
    parser.add_argument("--no-civ", action="store_true", help="disable Icom CI-V frequency polling")
    parser.add_argument("--rigctld", default=None, metavar="HOST[:PORT]",
                        help="Hamlib rigctld address (e.g. 127.0.0.1:4532) for rig-agnostic frequency polling")
    parser.add_argument("--tci", default=None, metavar="WS_URL",
                        help="TCI WebSocket server (e.g. ws://127.0.0.1:40001 for RHR LocalMate: audio + VFO + CW)")
    parser.add_argument("--tci-rx", type=int, default=0, help="TCI receiver index (default: 0)")
    parser.add_argument("--tci-rx-only", action="store_true",
                        help="with --tci, disable CW macro transmit (listen + VFO + log only)")
    parser.add_argument("--cat-dry-run", action="store_true",
                        help="log key-down/up transitions to the transcript without opening the serial port")
    parser.add_argument("--mode", default="field-day", choices=list(VALID_MODES))
    parser.add_argument("--my-call", default=None, help="your station callsign (required via CLI or --config)")
    parser.add_argument("--my-class", default=None, help="Field Day class, e.g. 3A")
    parser.add_argument("--my-section", default=None, help="ARRL/RAC section, e.g. ENY")
    parser.add_argument("--my-name", default="", help="your name for contact mode")
    parser.add_argument("--my-qth", default="", help="your QTH for contact mode")
    parser.add_argument("--my-rst", default="599", help="RST to send in contact mode")
    parser.add_argument("--band", default=None, help="optional manual band (e.g. 20m) for non-Icom rigs")
    parser.add_argument("--adif-log", default=str(DATA_ROOT / "logs" / "qso_log.adi"))
    parser.add_argument("--conversation-log", default=str(DATA_ROOT / "logs" / "conversation_log.jsonl"))
    parser.add_argument("--no-udp-log", action="store_true", help="disable UDP ADIF broadcast")
    parser.add_argument("--udp-log-host", default="255.255.255.255")
    parser.add_argument("--udp-log-port", type=int, default=2333)
    parser.add_argument("--window-seconds", type=float, default=8.0)
    parser.add_argument("--stride-seconds", type=float, default=4.0)
    parser.add_argument("--silence-flush", type=float, default=0.0,
                        help="flush buffered audio early after this many seconds of silence (0 = disabled)")
    parser.add_argument("--silence-threshold-db", type=float, default=-45.0,
                        help="fixed RMS threshold in dBFS for --silence-flush (ignored if --silence-margin-db is set)")
    parser.add_argument("--silence-margin-db", type=float, default=None,
                        help="adaptive noise-floor margin in dB for --silence-flush (e.g. 6.0 for noisy HF bands)")
    parser.add_argument("--live-preview", action="store_true",
                        help="show fast uncommitted decode preview of the trailing audio buffer in the TUI")
    parser.add_argument("--tone-hz", type=float, default=None,
                        help="lock tone detection around your radio's CW pitch (e.g. 650 Hz)")
    parser.add_argument("--tone-lock-bw", type=float, default=150.0,
                        help="half-bandwidth (+/- Hz) around --tone-hz to search for the CW tone")
    parser.add_argument("--min-tone-snr-db", type=float, default=None,
                        help="skip decoding quiet/static windows below this tone SNR dB (e.g. 6.0)")
    parser.add_argument("--lm", default=None, metavar="PATH",
                        help="path to ham_char_lm.json for CTC beam search + LM decoding")
    parser.add_argument("--lm-weight", type=float, default=0.3)
    parser.add_argument("--lm-beta", type=float, default=0.0,
                        help="per-character insertion bonus to counter negative LM log-prob deletion bias")
    parser.add_argument("--lexicon-bonus", type=float, default=0.0,
                        help="word-boundary bonus for valid CW prosigns/sections/active FCC callsigns")
    parser.add_argument("--beam-width", type=int, default=20)
    parser.add_argument("--torch-device", default="cpu", choices=["cpu", "cuda"])
    return parser


def parse_args_with_config(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI args, applying any defaults from --config before final parsing."""
    pre_parser = argparse.ArgumentParser(add_help=False)
    pre_parser.add_argument("--config", default=None)
    pre_args, _ = pre_parser.parse_known_args(argv)

    parser = build_arg_parser()
    macros: dict[str, str] = {}
    if pre_args.config:
        cfg_values = load_station_config_toml(pre_args.config)
        macros = cfg_values.pop("macros", {})
        normalized = {k.replace("-", "_"): v for k, v in cfg_values.items()}
        parser.set_defaults(**normalized)

    args = parser.parse_args(argv)
    args.macros = macros

    if args.list_devices or args.list_ports or args.init_config:
        return args

    if not args.my_call:
        parser.error("--my-call is required (pass on CLI or in --config)")
    if args.mode == "field-day" and (not args.my_class or not args.my_section):
        parser.error("--my-class and --my-section are required for --mode field-day")
    if not args.fake_decode and not args.checkpoint:
        parser.error("--checkpoint is required unless --fake-decode is set")
    return args


def main():
    args = parse_args_with_config()

    if args.init_config:
        run_init_config_wizard(args.init_config)
        return

    if args.list_devices:
        import sounddevice as sd

        print(sd.query_devices())
    if args.list_ports:
        print(list_serial_ports_text())
    if args.list_devices or args.list_ports:
        return

    tci_client = None
    if args.fake_decode:
        model, vocab, device, device_name, lm = None, None, None, "FAKE (manual injection)", None
    else:
        model, vocab = load_model(args.checkpoint, args.vocab, args.torch_device)
        lm = None
        if args.lm:
            from lm.ngram_lm import CharNgramLM
            lm = CharNgramLM.load(args.lm)
        if args.tci:
            from inference.tci_client import TCIClient

            try:
                tci_client = TCIClient(
                    url=args.tci, receiver=args.tci_rx, enable_audio=True, allow_tx=not args.tci_rx_only,
                ).connect()
            except Exception as exc:
                sys.exit(f"Failed to connect to TCI server {args.tci}: {exc}")
            device = None
            device_name = f"TCI: {args.tci}"
        elif args.audio_file:
            device = None
            device_name = f"FILE: {args.audio_file}"
        elif args.device is not None:
            import sounddevice as sd

            device = parse_device(args.device)
            device_name = sd.query_devices(device, "input")["name"]
        else:
            device, device_name = prompt_audio_device()

    if args.tci and args.serial_port is None:
        serial_port, serial_settings = None, None
    elif args.serial_port is not None:
        serial_port = args.serial_port
        serial_settings = {
            "baudrate": args.baud_rate,
            "bytesize": args.data_bits,
            "stopbits": args.stop_bits,
            "parity": args.parity,
        }
    else:
        serial_port = prompt_serial_port()
        serial_settings = prompt_serial_settings() if serial_port else None

    active_callsigns = load_active_callsigns()
    if not active_callsigns:
        print(
            "warning: no FCC active-license index found - run `morse-fcc-sync --download` "
            "to enable US callsign verification (continuing without it)",
            file=sys.stderr,
        )

    config = StationConfig(
        my_call=args.my_call,
        mode=args.mode,
        my_class=args.my_class,
        my_section=args.my_section,
        my_name=args.my_name,
        my_qth=args.my_qth,
        my_rst=args.my_rst,
        band=args.band,
        tx_wpm=args.tx_wpm,
        tx_wpm_step=args.tx_wpm_step,
        tx_wpm_min=args.tx_wpm_min,
        tx_wpm_max=args.tx_wpm_max,
        tx_jitter=args.tx_jitter,
        adif_log=args.adif_log,
        conversation_log=args.conversation_log,
        udp_log_enabled=not args.no_udp_log,
        udp_log_host=args.udp_log_host,
        udp_log_port=args.udp_log_port,
        civ_enabled=not args.no_civ,
        macros=args.macros,
    )
    freq_reader = None
    if args.rigctld:
        rig_host, rig_port = parse_host_port(args.rigctld)
        freq_reader = RigctldClient(host=rig_host, port=rig_port)
    elif tci_client is not None:
        freq_reader = tci_client

    session = OperatingSession(config, active_callsigns=active_callsigns, freq_reader=freq_reader)
    session.tone_lock_hz = args.tone_hz

    lexicon = None
    if args.lexicon_bonus > 0.0:
        from lm.ngram_lm import build_cw_lexicon
        lexicon = build_cw_lexicon(active_callsigns)

    console = OperatingConsole(
        session=session,
        device_name=device_name,
        serial_port=serial_port,
        serial_settings=serial_settings,
        keyer=None,
        fake_decode=args.fake_decode,
        live_preview=args.live_preview,
    )

    keyer = None
    if serial_port:
        try:
            keyer = CatKeyer(
                port=serial_port,
                key_line=args.key_line,
                civ_address=int(str(args.civ_address), 0),
                dry_run=args.cat_dry_run,
                log_fn=console.append_line,
                **serial_settings,
            )
            console.keyer = keyer
        except Exception as exc:
            sys.exit(f"Failed to open {serial_port} for CAT control: {exc}")
    elif tci_client is not None and not args.tci_rx_only:
        console.keyer = tci_client

    def decode_worker():
        decoder = StreamDecoder(
            model, vocab, args.torch_device, MODEL_SAMPLE_RATE,
            window_seconds=args.window_seconds, stride_seconds=args.stride_seconds,
            lm=lm, lm_weight=args.lm_weight, beam_width=args.beam_width,
            silence_flush_seconds=args.silence_flush,
            silence_threshold_db=args.silence_threshold_db,
            adaptive_silence_margin_db=args.silence_margin_db,
            tone_hz=args.tone_hz, tone_lock_bw_hz=args.tone_lock_bw,
            min_tone_snr_db=args.min_tone_snr_db, lm_beta=args.lm_beta,
            lexicon=lexicon, lexicon_bonus=args.lexicon_bonus,
        )
        session._tone_lock_callback = lambda hz: setattr(decoder, "tone_hz", hz)
        on_preview = console.set_preview if args.live_preview else None
        try:
            if tci_client is not None:
                stream = iter_tci_stream(tci_client, decoder, on_preview=on_preview)
            elif args.audio_file:
                stream = iter_audio_file_stream(
                    args.audio_file, decoder, realtime=args.realtime_replay, on_preview=on_preview,
                )
            else:
                stream = iter_decoded_stream(device, decoder, on_preview=on_preview)
            for text in stream:
                if text:
                    console.handle_decoded_text(
                        text, tone_hz=decoder.last_tone_hz, rms_db=decoder.last_rms_db,
                        rx_wpm=decoder.last_rx_wpm,
                    )
            if args.audio_file:
                console.append_line(f"[finished replaying {args.audio_file}]")
        except Exception as exc:
            console.append_line(f"[worker error: {exc}]")

    if not args.fake_decode:
        threading.Thread(target=decode_worker, daemon=True).start()
    else:
        console.append_line("[fake-decode mode - type pretend decoded text in the Inject field below, or /help]")

    try:
        console.app.run()
    finally:
        if keyer:
            keyer.close()
        if tci_client:
            tci_client.close()


if __name__ == "__main__":
    main()
