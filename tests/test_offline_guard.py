"""The guard that keeps test runs away from the internet, the AI service and the real browser."""

import os
import socket
import subprocess

import pytest

from tests.offline_guard import OfflineError


def test_internet_and_real_browser_port_are_blocked():
    with pytest.raises(OSError):
        socket.create_connection(("example.com", 443), timeout=1)
    for address in (("93.184.216.34", 443), ("127.0.0.1", 9222)):
        with socket.socket() as client, pytest.raises(OfflineError):
            client.connect(address)


def test_loopback_still_works():
    with socket.socket() as server:
        server.bind(("127.0.0.1", 0))
        server.listen(1)
        socket.create_connection(server.getsockname(), timeout=2).close()


def test_ai_key_is_empty_even_after_the_engine_loads_dotenv():
    import jobpilot.config as config

    config.load_dotenv(override=False)
    assert not os.environ["GEMINI_API_KEY"]


def test_browse_command_is_blocked():
    with pytest.raises(OfflineError):
        subprocess.run(["C:/somewhere/browse.exe", "status"])
