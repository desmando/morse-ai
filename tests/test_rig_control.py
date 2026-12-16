import socketserver
import threading

import pytest

from inference.rig_control import RigctldClient, parse_host_port
from inference.session import OperatingSession, StationConfig
from lm.adif_log import parse_records


class _MockRigctldServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True

    def __init__(self, freq_hz: int = 7_032_500, mode: str = "CW", passband: int = 400, fail: bool = False):
        self.freq_hz = freq_hz
        self.mode = mode
        self.passband = passband
        self.fail = fail
        super().__init__(("127.0.0.1", 0), _MockRigctldHandler)


class _MockRigctldHandler(socketserver.StreamRequestHandler):
    def handle(self):
        cmd = self.rfile.readline().decode("ascii").strip()
        if self.server.fail:
            self.wfile.write(b"RPRT -1\n")
            return
        if cmd == "f":
            self.wfile.write(f"{self.server.freq_hz}\n".encode("ascii"))
        elif cmd == "m":
            self.wfile.write(f"{self.server.mode}\n{self.server.passband}\n".encode("ascii"))
        else:
            self.wfile.write(b"RPRT -8\n")


def _serve(server: _MockRigctldServer):
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return thread


def test_parse_host_port():
    assert parse_host_port("127.0.0.1:4532") == ("127.0.0.1", 4532)
    assert parse_host_port("192.168.1.50") == ("192.168.1.50", 4532)
    assert parse_host_port(":4534") == ("127.0.0.1", 4534)


def test_rigctld_client_reads_freq_and_mode():
    with _MockRigctldServer(freq_hz=7_032_500, mode="CW", passband=400) as srv:
        _serve(srv)
        host, port = srv.server_address
        client = RigctldClient(host=host, port=port, timeout=1.0)
        assert client.read_frequency() == 7_032_500
        assert client.read_mode() == ("CW", 400)
        srv.shutdown()


def test_rigctld_client_raises_on_hamlib_error():
    with _MockRigctldServer(fail=True) as srv:
        _serve(srv)
        host, port = srv.server_address
        client = RigctldClient(host=host, port=port, timeout=1.0)
        with pytest.raises(RuntimeError, match="RPRT -1"):
            client.read_frequency()
        srv.shutdown()


def test_session_logs_with_rigctld_without_cat_keyer(tmp_path):
    with _MockRigctldServer(freq_hz=7_035_000) as srv:
        _serve(srv)
        host, port = srv.server_address
        client = RigctldClient(host=host, port=port, timeout=1.0)

        cfg = StationConfig(
            my_call="W1ABC",
            mode="field-day",
            my_class="3A",
            my_section="ENY",
            adif_log=str(tmp_path / "qso.adi"),
            conversation_log=str(tmp_path / "conv.jsonl"),
            udp_log_enabled=False,
            civ_enabled=False,  # rigctld should still be enabled via freq_reader
        )
        session = OperatingSession(cfg, freq_reader=client)
        session.handle_decoded_text("W1ABC DE K5XYZ 2A WCF K", keyer=None)
        log_msgs = session.complete_transmission("R 2A WCF TU 73", keyer=None)
        assert any("7.0350 MHz" in m for m in log_msgs)

        recs = parse_records((tmp_path / "qso.adi").read_text(encoding="utf-8"))
        assert len(recs) == 1
        assert recs[0]["BAND"] == "40m"
        assert recs[0]["FREQ"] == "7.035000"
        srv.shutdown()
