from datetime import datetime

from lm.contact_responder import (
    extract_name,
    extract_qth,
    extract_rst,
    generate_contact_response,
    generate_ragchew_response,
    is_signoff,
    time_of_day_greeting,
)
from lm.field_day_responder import base_callsign, extract_callsigns, extract_exchange, generate_response


def test_extract_callsigns_us_dx_portable_and_rejects_noise():
    text = "CQ FD DE 9A1A K5XYZ/P W1AW 3DA0RU 3A ENY 599 5NN 100W 73"
    calls = extract_callsigns(text)
    assert calls == ["9A1A", "K5XYZ/P", "W1AW", "3DA0RU"]
    assert base_callsign("K5XYZ/P") == "K5XYZ"


def test_field_day_responder_stages():
    assert generate_response("CQ FD DE K5XYZ K5XYZ K", "W1ABC", "3A", "ENY") == "K5XYZ DE W1ABC W1ABC K"
    assert generate_response("W1ABC DE K5XYZ K", "W1ABC", "3A", "ENY") == "K5XYZ DE W1ABC 3A ENY 3A ENY K"
    assert generate_response("R 3A ENY UR 2A WCF K", "W1ABC", "3A", "ENY") == "R 2A WCF TU 73"
    assert generate_response("QRM QSB ...", "W1ABC", "3A", "ENY") == "DE W1ABC AGN K"
    assert extract_exchange("R 3A ENY UR 2A WCF", exclude=("3A", "ENY")) == ("2A", "WCF")


def test_contact_extraction_and_cut_numbers():
    assert extract_rst("UR RST 5NN 5NN") == "5NN"
    assert extract_rst("UR RST 579") == "579"
    assert extract_name("NAME BOB QTH TEXAS") == "BOB"
    assert extract_qth("NAME BOB QTH CHICAGO IL") == "CHICAGO IL"
    assert is_signoff("TNX QSO 73 SK")
    assert not is_signoff("CQ TEST DE W1ABC K")


def test_contact_time_of_day_greeting():
    assert time_of_day_greeting(datetime(2026, 6, 27, 9, 0)) == "GM"
    assert time_of_day_greeting(datetime(2026, 6, 27, 14, 0)) == "GA"
    assert time_of_day_greeting(datetime(2026, 6, 27, 20, 0)) == "GE"

    reply = generate_contact_response(
        "W1ABC DE K5XYZ K", "W1ABC", "Mike", "Chicago IL", "599",
        now=datetime(2026, 6, 27, 20, 0),
    )
    assert reply == "K5XYZ DE W1ABC GE UR RST 599 599 NAME MIKE QTH CHICAGO IL HW? K"


def test_contact_and_ragchew_responses():
    reply = generate_contact_response(
        "W1ABC DE K5XYZ UR RST 5NN NAME BOB QTH DENVER CO K",
        "W1ABC", "Mike", "Chicago IL", "599",
    )
    assert reply == "K5XYZ DE W1ABC R TU BOB UR RST 599 599 NAME MIKE QTH CHICAGO IL HW? K"
    assert generate_contact_response("W1ABC DE K5XYZ 73 SK", "W1ABC") == "K5XYZ DE W1ABC 73 TU SK"
    assert generate_ragchew_response("W1ABC DE K5XYZ/P HW?", "W1ABC") == "K5XYZ/P DE W1ABC "
