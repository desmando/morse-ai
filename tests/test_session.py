import json

from inference.session import OperatingSession, StationConfig, load_station_config_toml
from inference.tui import OperatingConsole, parse_args_with_config
from lm.adif_log import parse_records


class _FailingCivKeyer:
    """Simulates a non-Icom radio whose CI-V frequency query times out."""

    def __init__(self):
        self.read_calls = 0

    def read_frequency(self, timeout: float = 1.0) -> int:
        self.read_calls += 1
        raise TimeoutError("no CI-V response")


class _MockIcomKeyer:
    def __init__(self, freq_hz: int = 14_035_000):
        self.freq_hz = freq_hz

    def read_frequency(self, timeout: float = 1.0) -> int:
        return self.freq_hz


def _make_config(tmp_path, **overrides) -> StationConfig:
    defaults = dict(
        my_call="W1ABC",
        mode="field-day",
        my_class="3A",
        my_section="ENY",
        adif_log=str(tmp_path / "qso.adi"),
        conversation_log=str(tmp_path / "conv.jsonl"),
        udp_log_enabled=False,
    )
    defaults.update(overrides)
    return StationConfig(**defaults)


def test_field_day_qso_logging_and_duplicate_detection(tmp_path):
    cfg = _make_config(tmp_path)
    session = OperatingSession(cfg, active_callsigns={"K5XYZ"})
    keyer = _MockIcomKeyer(14_035_000)

    msgs, reply = session.handle_decoded_text("CQ FD DE K5XYZ K5XYZ K", keyer=keyer, tone_hz=710.0)
    assert reply == "K5XYZ DE W1ABC W1ABC K"
    assert session.qso.call == "K5XYZ"
    assert "710 Hz" in session.status_line()

    msgs, reply = session.handle_decoded_text("W1ABC DE K5XYZ 2A WCF K", keyer=keyer)
    assert reply == "R 2A WCF TU 73"
    assert session.qso.exchange == ("2A", "WCF")

    log_msgs = session.complete_transmission(reply, keyer=keyer)
    assert any("logged K5XYZ" in m for m in log_msgs)
    assert session.qso_count == 1
    assert session.qso.call is None

    # Hearing K5XYZ again on 20m triggers duplicate detection.
    _, dup_cq = session.handle_decoded_text("CQ FD DE K5XYZ K", keyer=keyer)
    assert dup_cq.startswith("[K5XYZ already logged on 20m")

    _, dup_exch = session.handle_decoded_text("W1ABC DE K5XYZ 2A WCF K", keyer=keyer)
    assert "QSO B4 20M" in dup_exch


def test_non_icom_rig_still_logs_qso_and_pauses_civ_poll(tmp_path):
    cfg = _make_config(tmp_path)
    session = OperatingSession(cfg)
    keyer = _FailingCivKeyer()

    msgs1, _ = session.handle_decoded_text("W1ABC DE K5XYZ 2A WCF K", keyer=keyer)
    assert keyer.read_calls == 1
    assert any("pausing auto-poll" in m for m in msgs1)

    # Subsequent decoded text should NOT keep blocking on CI-V timeout.
    session.handle_decoded_text("W1ABC DE K5XYZ 2A WCF K", keyer=keyer)
    assert keyer.read_calls == 1

    # Manual /band command sets band for ADIF + duplicate checking.
    cmd_out = session.handle_command("/band 40m")
    assert cmd_out == ["[manual band set to 40m]"]

    # Completing QSO STILL writes ADIF record despite CI-V failure.
    log_msgs = session.complete_transmission("R 2A WCF TU 73", keyer=keyer)
    assert any("logged K5XYZ" in m for m in log_msgs)

    records = parse_records((tmp_path / "qso.adi").read_text(encoding="utf-8"))
    assert len(records) == 1
    assert records[0]["CALL"] == "K5XYZ"
    assert records[0]["BAND"] == "40m"
    assert "FREQ" not in records[0]


def test_fcc_warning_on_unverified_us_portable_and_skips_dx(tmp_path):
    cfg = _make_config(tmp_path)
    session = OperatingSession(cfg, active_callsigns={"W1AW"})

    msgs_bad, _ = session.handle_decoded_text("CQ FD DE K9FAKE/P K")
    assert any("verify before logging" in m for m in msgs_bad)

    msgs_good, _ = session.handle_decoded_text("CQ FD DE W1AW/4 K")
    assert not any("verify before logging" in m for m in msgs_good)

    msgs_dx, _ = session.handle_decoded_text("CQ FD DE 9A1A K")
    assert not any("verify before logging" in m for m in msgs_dx)


def test_qrq_qrs_and_slash_commands(tmp_path):
    cfg = _make_config(tmp_path, mode="contact", my_name="Mike", my_qth="Chicago IL")
    session = OperatingSession(cfg)

    msgs, _ = session.handle_decoded_text("QRS PSE DE K5XYZ K")
    assert session.current_wpm == 15.0
    assert any("15 WPM" in m for m in msgs)

    assert session.handle_command("/wpm 999") == ["[sending speed set to 40 WPM]"]
    assert session.current_wpm == 40.0

    assert session.handle_command("/mode ragchew") == ["[mode switched to ragchew]"]
    assert session.config.mode == "ragchew"

    assert session.handle_command("not a command") is None
    assert any("commands:" in line for line in session.handle_command("/help"))


def test_console_edit_protection_does_not_clobber_user_typing(tmp_path):
    cfg = _make_config(tmp_path, mode="ragchew")
    session = OperatingSession(cfg)
    console = OperatingConsole(
        session=session, device_name="FAKE", serial_port=None,
        serial_settings=None, keyer=None, fake_decode=True,
    )

    # First decode auto-fills empty response field.
    console.handle_decoded_text("CQ DE K5XYZ K")
    assert console.response_area.text == "K5XYZ DE W1ABC "

    # Operator edits the field.
    console.response_area.text = "K5XYZ DE W1ABC FB SIGNAL HR IN CHICAGO"

    # Another decode arrives — must NOT wipe out the operator's text!
    console.handle_decoded_text("CQ DE N0NEW K")
    assert console.response_area.text == "K5XYZ DE W1ABC FB SIGNAL HR IN CHICAGO"
    assert "N0NEW DE W1ABC" in console.suggestion_bar.text

    # Receive-only Enter logs the sent text and ADIF QSO when sign-off is sent.
    console.response_area.text = "K5XYZ DE W1ABC 73 SK"
    console._on_response_accept(console.response_area.buffer)
    conv_lines = [json.loads(line) for line in (tmp_path / "conv.jsonl").read_text().splitlines()]
    assert any(e["direction"] == "sent" and "73 SK" in e["text"] for e in conv_lines)


def test_toml_config_and_cli_override(tmp_path):
    cfg_path = tmp_path / "station.toml"
    cfg_path.write_text(
        '[station]\nmy_call = "W1ABC"\nmode = "field-day"\nmy_class = "3A"\nmy_section = "ENY"\n',
        encoding="utf-8",
    )
    loaded = load_station_config_toml(cfg_path)
    assert loaded["my_call"] == "W1ABC"

    args = parse_args_with_config(["--config", str(cfg_path), "--fake-decode", "--mode", "ragchew"])
    assert args.my_call == "W1ABC"
    assert args.mode == "ragchew"
