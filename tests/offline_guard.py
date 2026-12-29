"""Keep every test run offline: no internet, no AI key, no real browser.

Both conftest files call install() before any engine module is imported. Loopback stays
open, because the web tests and asyncio need it, except the port of the user's own Chrome.
"""

from __future__ import annotations

import ipaddress
import os
import socket
import subprocess
from pathlib import PurePath

_KEYS = (
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "ANTHROPIC_API_KEY",
    "OPENAI_API_KEY",
    "GMAIL_ADDRESS",
    "GMAIL_APP_PASSWORD",
)
_REAL_BROWSER_PORTS = {9222}
_DEAD_PROXY = "http://127.0.0.1:9"
_installed = False


class OfflineError(OSError):
    """A test tried to reach something outside this computer."""


def _is_local(host: object) -> bool:
    if host is None:
        return True
    text = host.decode() if isinstance(host, bytes) else str(host)
    if text in ("", "localhost"):
        return True
    try:
        return ipaddress.ip_address(text.split("%")[0]).is_loopback
    except ValueError:
        return False


def _check(address: object) -> None:
    if isinstance(address, tuple) and (not _is_local(address[0]) or address[1] in _REAL_BROWSER_PORTS):
        raise OfflineError(f"Blocked by tests/offline_guard.py: {address[0]}:{address[1]}")


def _guard_sockets() -> None:
    real_connect, real_connect_ex = socket.socket.connect, socket.socket.connect_ex
    real_sendto, real_lookup = socket.socket.sendto, socket.getaddrinfo

    def connect(self, address):
        _check(address)
        return real_connect(self, address)

    def connect_ex(self, address):
        _check(address)
        return real_connect_ex(self, address)

    def sendto(self, data, *args):
        _check(args[-1])
        return real_sendto(self, data, *args)

    def getaddrinfo(host, *args, **kwargs):
        if not _is_local(host):
            raise socket.gaierror(f"Blocked by tests/offline_guard.py: {host}")
        return real_lookup(host, *args, **kwargs)

    socket.socket.connect = connect
    socket.socket.connect_ex = connect_ex
    socket.socket.sendto = sendto
    socket.getaddrinfo = getaddrinfo


def _guard_browse_command() -> None:
    real_init = subprocess.Popen.__init__

    def init(self, args, *rest, **kwargs):
        first = args if isinstance(args, (str, bytes, os.PathLike)) else next(iter(args), "")
        name = os.fsdecode(first).strip().strip('"')
        if PurePath(name).stem.lower() == "browse" or name.lower().startswith("browse "):
            raise OfflineError("Blocked by tests/offline_guard.py: the browse command drives the real browser")
        real_init(self, args, *rest, **kwargs)

    subprocess.Popen.__init__ = init


def _guard_playwright() -> None:
    try:
        from playwright.async_api import BrowserType as AsyncType
        from playwright.sync_api import BrowserType as SyncType
    except ImportError:
        return
    no_dns = "--host-resolver-rules=MAP * ~NOTFOUND , EXCLUDE localhost , EXCLUDE 127.0.0.1"

    def refuse(self, *args, **kwargs):
        raise OfflineError("Blocked by tests/offline_guard.py: attaching to a running browser")

    for cls in (SyncType, AsyncType):
        cls.connect_over_cdp = refuse
        for name in ("launch", "launch_persistent_context"):
            real = getattr(cls, name)

            def launch(self, *args, _real=real, **kwargs):
                kwargs["args"] = [*(kwargs.get("args") or []), no_dns]
                return _real(self, *args, **kwargs)

            setattr(cls, name, launch)


def install() -> None:
    global _installed
    if _installed:
        return
    _installed = True
    for key in _KEYS:
        os.environ[key] = ""  # empty, not missing: load_dotenv() then leaves it alone
    # Child processes do not get the socket guard; point them at a dead proxy instead.
    for key in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
        os.environ[key] = os.environ[key.lower()] = _DEAD_PROXY
    os.environ["NO_PROXY"] = os.environ["no_proxy"] = "localhost,127.0.0.1,::1"
    _guard_sockets()
    _guard_browse_command()
    _guard_playwright()
