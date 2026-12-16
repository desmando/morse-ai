from datetime import datetime, timezone

from lm.adif_log import (
    append_qso,
    count_qsos,
    export_field_day_cabrillo,
    format_qso_record,
    freq_to_band,
    load_worked_calls,
    parse_records,
    summarize_records,
)


def test_freq_to_band():
    assert freq_to_band(14.074) == "20m"
    assert freq_to_band(7.030) == "40m"
    assert freq_to_band(144.2) == "2m"
    assert freq_to_band(15.0) == ""


def test_format_and_parse_field_day_record():
    when = datetime(2026, 6, 27, 18, 30, 0, tzinfo=timezone.utc)
    rec = format_qso_record(
        my_call="w1abc",
        their_call="k5xyz",
        freq_hz=14_035_000,
        when=when,
        my_class="3a",
        my_section="eny",
        their_exchange=("2a", "wcf"),
    )
    parsed = parse_records("<EOH>\n" + rec)
    assert len(parsed) == 1
    row = parsed[0]
    assert row["CALL"] == "K5XYZ"
    assert row["STATION_CALLSIGN"] == "W1ABC"
    assert row["BAND"] == "20m"
    assert row["FREQ"] == "14.035000"
    assert row["CONTEST_ID"] == "ARRL-FIELD-DAY"
    assert row["CLASS"] == "2A"
    assert row["ARRL_SECT"] == "WCF"
    assert row["STX_STRING"] == "3A ENY"
    assert row["SRX_STRING"] == "2A WCF"


def test_format_record_without_frequency_for_non_icom_rig():
    rec = format_qso_record(
        my_call="W1ABC",
        their_call="N0CALL",
        freq_hz=None,
        band="40m",
        rst_sent="599",
        rst_rcvd="5NN",
        their_name="Bob",
        their_qth="Denver CO",
    )
    row = parse_records("<EOH>\n" + rec)[0]
    assert "FREQ" not in row
    assert row["BAND"] == "40m"
    assert row["RST_RCVD"] == "5NN"
    assert row["NAME"] == "BOB"
    assert row["QTH"] == "DENVER CO"

    rec_no_band = format_qso_record(my_call="W1ABC", their_call="N0CALL", freq_hz=None)
    row_no_band = parse_records("<EOH>\n" + rec_no_band)[0]
    assert "FREQ" not in row_no_band
    assert "BAND" not in row_no_band
    assert row_no_band["CALL"] == "N0CALL"


def test_append_and_load_worked_calls(tmp_path):
    log_file = tmp_path / "qso.adi"
    append_qso(log_file, my_call="W1ABC", their_call="K5XYZ", freq_hz=14_040_000)
    append_qso(log_file, my_call="W1ABC", their_call="VE3ABC", freq_hz=None, band="40M")
    append_qso(log_file, my_call="W1ABC", their_call="N2DEF", freq_hz=None)  # no band

    worked = load_worked_calls(log_file)
    assert worked == {"20m": {"K5XYZ"}, "40m": {"VE3ABC"}}
    assert count_qsos(log_file) == 3


def test_summarize_records_and_cabrillo_export(tmp_path):
    when = datetime(2026, 6, 27, 19, 15, 0, tzinfo=timezone.utc)
    log_file = tmp_path / "fd.adi"
    append_qso(
        log_file, my_call="W1ABC", their_call="K5XYZ", freq_hz=14_035_000, when=when,
        my_class="3A", my_section="ENY", their_exchange=("2A", "WCF"),
    )
    append_qso(
        log_file, my_call="W1ABC", their_call="K5XYZ", freq_hz=14_040_000, when=when,
        my_class="3A", my_section="ENY", their_exchange=("2A", "WCF"),
    )
    append_qso(
        log_file, my_call="W1ABC", their_call="VE3ABC", freq_hz=None, band="40m", when=when,
        my_class="3A", my_section="ENY", their_exchange=("1D", "ONS"),
    )

    records = parse_records(log_file.read_text(encoding="utf-8"))
    stats = summarize_records(records)
    assert stats == {
        "total_qsos": 3,
        "unique_calls": 2,
        "duplicates": 1,
        "by_band": {"20m": 2, "40m": 1},
    }

    cbr = export_field_day_cabrillo(records, my_call="W1ABC", my_class="3A", my_section="ENY", club="Test Club")
    assert "START-OF-LOG: 3.0" in cbr
    assert "CONTEST: ARRL-FIELD-DAY" in cbr
    assert "CLUB: Test Club" in cbr
    assert "QSO: 14035 CW 2026-06-27 1915 W1ABC" in cbr
    assert "2A WCF" in cbr
    assert "QSO:  7000 CW 2026-06-27 1915 W1ABC" in cbr
    assert "1D ONS" in cbr
    assert cbr.strip().endswith("END-OF-LOG:")
