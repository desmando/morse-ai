"""Rig-agnostic frequency and mode polling via Hamlib's `rigctld` TCP daemon.

Works with any radio supported by Hamlib (Yaesu, Kenwood, Elecraft, Icom,
FlexRadio, SDRs, etc.) without needing brand-specific serial framing.

Start rigctld externally (example for Yaesu FT-891 on COM5):
  rigctld -m 1036 -r COM5 -s 38400

Then pass `--rigctld 127.0.0.1:4532` to `morse-ai`.
"""
import socket


def parse_host_port(spec: str, default_port: int = 4532) -> tuple[str, int]:
    """Parse 'host:port' or 'host' into (host, port)."""
    spec = spec.strip()
    if ":" in spec:
        host, port_str = spec.rsplit(":", 1)
        return host or "127.0.0.1", int(port_str)
    return spec or "127.0.0.1", default_port


class RigctldClient:
    """Minimal TCP client for Hamlib's rigctld protocol (commands `f` and `m`)."""

    def __init__(self, host: str = "127.0.0.1", port: int = 4532, timeout: float = 1.0):
        self.host = host
        self.port = int(port)
        self.timeout = timeout

    def _query_lines(self, command: str, expected_lines: int = 1) -> list[str]:
        with socket.create_connection((self.host, self.port), timeout=self.timeout) as sock:
            sock.settimeout(self.timeout)
            sock.sendall((command + "\n").encode("ascii"))
            reader = sock.makefile("r", encoding="ascii", errors="replace")
            lines = []
            for _ in range(expected_lines):
                line = reader.readline()
                if not line:
                    raise ConnectionError(f"rigctld closed connection before replying to {command!r}")
                stripped = line.strip()
                if stripped.startswith("RPRT "):
                    code = stripped.split(None, 1)[1]
                    if code != "0":
                        raise RuntimeError(f"rigctld returned error for {command!r}: {stripped}")
                lines.append(stripped)
            return lines

    def read_frequency(self) -> int:
        """Return the radio's current VFO frequency in Hz."""
        line = self._query_lines("f", expected_lines=1)[0]
        try:
            return int(float(line))
        except ValueError as exc:
            raise ValueError(f"unexpected rigctld frequency response: {line!r}") from exc

    def read_mode(self) -> tuple[str, int]:
        """Return (mode_str, passband_hz), e.g. ('CW', 500)."""
        mode_line, pb_line = self._query_lines("m", expected_lines=2)
        try:
            passband = int(float(pb_line))
        except ValueError as exc:
            raise ValueError(f"unexpected rigctld passband response: {pb_line!r}") from exc
        return mode_line.upper(), passband
