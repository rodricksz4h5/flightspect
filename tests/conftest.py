import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(__file__))

DATA = os.path.join(os.path.dirname(__file__), "data")
SMALL = os.path.join(DATA, "sample_log_small.ulg")
EVENTS = os.path.join(DATA, "sample_px4_events.ulg")


@pytest.fixture(autouse=True)
def _isolate(tmp_path, monkeypatch):
    """Keep every test away from the real home folder."""
    home = tmp_path / "home"
    home.mkdir()
    for var in ("HOME", "USERPROFILE", "LOCALAPPDATA", "APPDATA", "HERMES_HOME"):
        monkeypatch.setenv(var, str(home))
    monkeypatch.delenv("FLIGHTSPECT_UNC_HOSTS", raising=False)


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    """flightspect never connects anywhere; a test that tries fails. Loopback stays open:
    asyncio on Windows builds its self-pipe from a local socket pair."""
    import socket
    real_connect = socket.socket.connect
    real_create = socket.create_connection

    def local(address):
        host = address[0] if isinstance(address, tuple) else address
        return host in ("127.0.0.1", "::1", "localhost") or not isinstance(address, tuple)

    def connect(self, address):
        if not local(address):
            raise AssertionError(f"flightspect opened a network connection to {address!r}")
        return real_connect(self, address)

    def create_connection(address, *a, **k):
        if not local(address):
            raise AssertionError(f"flightspect opened a network connection to {address!r}")
        return real_create(address, *a, **k)
    monkeypatch.setattr(socket.socket, "connect", connect)
    monkeypatch.setattr(socket, "create_connection", create_connection)
