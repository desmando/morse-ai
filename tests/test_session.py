import json

from inference.session import OperatingSession, StationConfig, load_station_config_toml, render_station_toml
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
        '[station]\nmy_call = "W1ABC"\nmode = "field-day"\nmy_class = "3A"\nmy_section = "ENY"\n'
        '[macros]\nf1 = "CQ TEST DE {my_call} K"\n',
        encoding="utf-8",
    )
    loaded = load_station_config_toml(cfg_path)
    assert loaded["my_call"] == "W1ABC"
    assert loaded["macros"] == {"f1": "CQ TEST DE {my_call} K"}

    args = parse_args_with_config(["--config", str(cfg_path), "--fake-decode", "--mode", "ragchew"])
    assert args.my_call == "W1ABC"
    assert args.mode == "ragchew"
    assert args.macros == {"f1": "CQ TEST DE {my_call} K"}


def test_macros_stats_rms_and_qso_count_resume(tmp_path):
    cfg = _make_config(tmp_path, my_name="Mike", my_qth="Chicago IL",
                       macros={"f3": "PSE AGN {their_call} DE {my_call} K"})
    session = OperatingSession(cfg)
    keyer = _MockIcomKeyer(14_035_000)

    assert session.expand_macro("f1") == "CQ FD DE W1ABC W1ABC K"
    session.handle_decoded_text("W1ABC DE K5XYZ 2A WCF K", keyer=keyer, tone_hz=700.0, rms_db=-18.0)
    assert "-18 dB / 700 Hz" in session.status_line()
    assert session.expand_macro("f2") == "K5XYZ DE W1ABC 3A ENY 3A ENY K"
    assert session.expand_macro("f3") == "PSE AGN K5XYZ DE W1ABC K"
    assert session.expand_macro("f4") == "R 2A WCF TU 73"

    session.complete_transmission("R 2A WCF TU 73", keyer=keyer)
    stats_out = session.handle_command("/stats")
    assert any("1 total QSOs" in line and "20m: 1" in line for line in stats_out)

    # Restarting a new session against the same ADIF log restores qso_count.
    restarted = OperatingSession(cfg)
    assert restarted.qso_count == 1
    restarted.handle_decoded_text("...", rms_db=-80.0)
    assert "SILENT" in restarted.status_line()


def test_list_flags_skip_required_station_args():
    args = parse_args_with_config(["--list-devices", "--list-ports"])
    assert args.list_devices is True
    assert args.list_ports is True


def test_console_live_preview_bar(tmp_path):
    cfg = _make_config(tmp_path, mode="ragchew")
    session = OperatingSession(cfg)
    console = OperatingConsole(
        session=session, device_name="FAKE", serial_port=None,
        serial_settings=None, keyer=None, fake_decode=True, live_preview=True,
    )
    assert console.preview_bar is not None
    console.set_preview("CQ FD DE K5X")
    assert "CQ FD DE K5X" in console.preview_bar.text


def test_render_station_toml_roundtrip_with_windows_paths(tmp_path):
    rendered = render_station_toml({
        "my_call": "W1ABC",
        "mode": "field-day",
        "my_class": "3A",
        "my_section": "ENY",
        "checkpoint": r"C:\morse-ai-data\models\cw.onnx",
        "rigctld": "127.0.0.1:4532",
        "no_civ": True,
        "tx_wpm": 22.0,
        "macros": {"f1": "CQ FD DE {my_call} K"},
    })
    cfg_path = tmp_path / "generated.toml"
    cfg_path.write_text(rendered, encoding="utf-8")

    loaded = load_station_config_toml(cfg_path)
    assert loaded["my_call"] == "W1ABC"
    assert loaded["checkpoint"] == r"C:\morse-ai-data\models\cw.onnx"
    assert loaded["no_civ"] is True
    assert loaded["tx_wpm"] == 22.0
    assert loaded["macros"] == {"f1": "CQ FD DE {my_call} K"}

    args = parse_args_with_config(["--init-config", str(cfg_path)])
    assert args.init_config == str(cfg_path)
