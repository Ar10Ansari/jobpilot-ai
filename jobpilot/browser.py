"""Chrome CDP attach mode and managed Chrome launcher for JobPilot v2."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from playwright.sync_api import Browser, BrowserContext, Page, Playwright, sync_playwright

from jobpilot.config import DEFAULT_PROJECT_ROOT, get_cdp_url, resolve_path
from jobpilot.logger import get_logger

logger = get_logger("browser")

STARTUP_TABS: dict[str, str] = {
    "linkedin": "https://www.linkedin.com/feed/",
    "naukri": "https://www.naukri.com/mnjuser/homepage",
    "wellfound": "https://wellfound.com/jobs",
    "indeed": "https://profile.indeed.com/",
    "internshala": "https://internshala.com/student/dashboard",
    "gmail": "https://mail.google.com/mail/u/0/#inbox",
}

PLATFORM_DOMAINS: dict[str, str] = {
    "linkedin": "linkedin.com",
    "naukri": "naukri.com",
    "wellfound": "wellfound.com",
    "indeed": "indeed.com",
    "internshala": "internshala.com",
    "gmail": "mail.google.com",
}


BROWSE_URL = "browse://local"


def uses_browse(cdp_url: str | None) -> bool:
    """True when the session should go through the opencode browser, not a Chrome debug port."""
    return str(cdp_url or "").strip().lower().startswith("browse:")


def _browse_connected() -> bool:
    from jobpilot.browse_bridge import BrowseNotReadyError, BrowseRunner

    try:
        return bool(BrowseRunner().status().get("connected"))
    except (BrowseNotReadyError, OSError, subprocess.SubprocessError):
        return False


class ChromeNotRunningError(RuntimeError):
    """Raised when Chrome remote debugging endpoint is unreachable."""

    def __init__(self, cdp_url: str) -> None:
        self.cdp_url = cdp_url
        if uses_browse(cdp_url):
            super().__init__(
                "The opencode browser (browse) is not connected to a browser.\n"
                "Open Chrome with the browse extension and check with:\n"
                "  browse status\n"
                "Then sign in to LinkedIn, Naukri, Wellfound, and Gmail in that Chrome."
            )
            return
        super().__init__(
            f"Chrome is not running on {cdp_url}.\n"
            "Start it first with:\n"
            "  python main.py chrome\n"
            "Then sign in to LinkedIn, Naukri, Wellfound, and Gmail in that Chrome window."
        )


def find_chrome_executable(configured_path: str = "") -> str | None:
    """Locate the installed Google Chrome binary on Windows/macOS/Linux."""
    candidates = [
        os.getenv("CHROME_PATH", "").strip(),
        (configured_path or "").strip(),
        str(Path(os.getenv("ProgramFiles", r"C:\Program Files")) / "Google" / "Chrome" / "Application" / "chrome.exe"),
        str(Path(os.getenv("ProgramFiles(x86)", r"C:\Program Files (x86)")) / "Google" / "Chrome" / "Application" / "chrome.exe"),
        str(Path(os.getenv("LocalAppData", "")) / "Google" / "Chrome" / "Application" / "chrome.exe"),
        shutil.which("chrome") or "",
        shutil.which("google-chrome") or "",
    ]
    for path in candidates:
        if path and Path(path).exists():
            return path
    return None


def _cdp_candidate_urls(cdp_url: str) -> list[str]:
    base = cdp_url.rstrip("/")
    candidates = [base]
    if "://localhost:" in base or base.endswith("://localhost"):
        candidates.insert(0, base.replace("://localhost", "://127.0.0.1", 1))
    return candidates


def is_cdp_ready(cdp_url: str = "http://localhost:9222", timeout: float = 2.0) -> bool:
    """Return True if Chrome remote debugging HTTP endpoint responds (or browse is connected)."""
    if uses_browse(cdp_url):
        return _browse_connected()
    for base in _cdp_candidate_urls(cdp_url):
        version_url = f"{base}/json/version"
        try:
            with urllib.request.urlopen(version_url, timeout=timeout) as resp:
                if resp.status == 200:
                    return True
        except (urllib.error.URLError, TimeoutError, ValueError, OSError):
            continue
    return False


def launch_chrome_session(config: dict[str, Any]) -> None:
    """Launch installed Chrome with --remote-debugging-port=9222 and open platform tabs."""
    root = Path(config.get("_project_root", DEFAULT_PROJECT_ROOT))
    browser_cfg = config.get("browser") or {}
    cdp_url = get_cdp_url(config)
    if uses_browse(cdp_url):
        # Nothing to launch: the opencode browser drives the Chrome the user already has open.
        if not _browse_connected():
            raise ChromeNotRunningError(cdp_url)
        from jobpilot.browse_bridge import BrowseSession

        print("[JobPilot] Using the opencode browser (your own Chrome, no debug port). Opening the sign-in tabs...")
        with BrowseSession(keep_tabs=True) as session:
            for site, url in STARTUP_TABS.items():
                try:
                    session.get_or_open_tab(PLATFORM_DOMAINS.get(site, site), fallback_url=url, navigate_if_new=True)
                except Exception as exc:
                    print(f"[JobPilot] Could not open {site}: {str(exc).splitlines()[0][:120]}")
        print("[JobPilot] Sign in to each site in those tabs, then run: python main.py doctor")
        return
    port = int(browser_cfg.get("cdp_port", 9222))
    profile_dir = resolve_path(browser_cfg.get("chrome_profile_dir", "data/chrome_profile"), root)
    profile_dir.mkdir(parents=True, exist_ok=True)

    if is_cdp_ready(cdp_url):
        print(f"[JobPilot] Chrome is already running on {cdp_url}. Ensuring platform tabs are open...")
        with ChromeCDPSession(cdp_url=cdp_url) as session:
            for plat, url in STARTUP_TABS.items():
                session.get_or_open_tab(PLATFORM_DOMAINS[plat], fallback_url=url, navigate_if_new=True)
        print("[JobPilot] Tabs ready. Sign in manually to any site that needs authentication.")
        return

    chrome_exe = find_chrome_executable(str(browser_cfg.get("chrome_path", "")))
    if not chrome_exe:
        raise FileNotFoundError(
            "Could not find Google Chrome. Set CHROME_PATH in .env or browser.chrome_path in config.yaml."
        )

    cmd = [
        chrome_exe,
        f"--remote-debugging-port={port}",
        f"--user-data-dir={profile_dir}",
        "--no-first-run",
        "--no-default-browser-check",
        "about:blank",
    ]
    creation_flags = 0
    if os.name == "nt":
        creation_flags = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)

    subprocess.Popen(
        cmd,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=creation_flags,
    )
    logger.info("Launched Chrome (%s) with CDP port=%d, profile=%s", chrome_exe, port, profile_dir)

    for _ in range(20):
        if is_cdp_ready(cdp_url):
            break
        time.sleep(0.5)
    else:
        raise RuntimeError(f"Chrome started, but CDP endpoint {cdp_url} did not respond in time.")

    print(f"\n[JobPilot] Chrome launched on {cdp_url} using profile: {profile_dir}")
    print("Opened tabs: LinkedIn, Naukri, Wellfound, and Gmail.")
    print("Sign in manually once in that window (JobPilot never stores or types passwords).")
    print("Leave Chrome open, then run: python main.py doctor")


def _reset_stalled_cdp_tabs(connect_url: str) -> None:
    """Close hung background tabs (e.g., Gmail/heavy SPAs) while keeping Chrome alive with about:blank."""
    import json as _json

    try:
        with urllib.request.urlopen(f"{connect_url}/json/list", timeout=3.0) as resp:
            targets = _json.loads(resp.read().decode("utf-8", errors="replace"))
    except Exception:
        return
    pages = [t for t in targets if isinstance(t, dict) and t.get("type") == "page"]
    if not any(p.get("url") == "about:blank" for p in pages):
        try:
            req = urllib.request.Request(f"{connect_url}/json/new?about:blank", method="PUT")
            urllib.request.urlopen(req, timeout=3.0).close()
        except Exception:
            pass
    for p in pages:
        if p.get("url") == "about:blank" or not p.get("id"):
            continue
        try:
            urllib.request.urlopen(f"{connect_url}/json/close/{p['id']}", timeout=2.0).close()
        except Exception:
            pass
    time.sleep(0.8)


class ChromeCDPSession:
    """Attach Playwright to the user's running Chrome via CDP (localhost:9222)."""

    def __init__(self, cdp_url: str = "http://localhost:9222", keep_tabs: bool = False) -> None:
        self.cdp_url = cdp_url
        self.keep_tabs = keep_tabs  # opencode browser only: leave this session's tabs open (sign-in)
        self._pw: Playwright | None = None
        self.browser: Browser | None = None
        self.context: BrowserContext | None = None
        self._browse: Any = None  # a BrowseSession when cdp_url is BROWSE_URL

    def __enter__(self) -> ChromeCDPSession:
        if uses_browse(self.cdp_url):
            from jobpilot.browse_bridge import BrowseNotReadyError, BrowseSession

            try:
                self._browse = BrowseSession(keep_tabs=self.keep_tabs).__enter__()
            except BrowseNotReadyError as exc:
                self._browse = None
                raise ChromeNotRunningError(self.cdp_url) from exc
            logger.debug("Using the opencode browser (no Chrome debug port)")
            return self
        connect_url = self.cdp_url.rstrip("/")
        for cand in _cdp_candidate_urls(self.cdp_url):
            if is_cdp_ready(cand):
                connect_url = cand
                break
        else:
            raise ChromeNotRunningError(self.cdp_url)
        try:
            self._pw = sync_playwright().start()
            try:
                self.browser = self._pw.chromium.connect_over_cdp(connect_url, timeout=15000)
            except Exception as first_exc:
                if "Timeout" not in str(first_exc):
                    raise
                logger.warning("CDP attach timed out on %s; resetting stalled Chrome tabs and retrying...", connect_url)
                _reset_stalled_cdp_tabs(connect_url)
                self.browser = self._pw.chromium.connect_over_cdp(connect_url, timeout=30000)
            self.context = self.browser.contexts[0] if self.browser.contexts else self.browser.new_context()
            logger.debug("Attached Playwright to Chrome over CDP at %s", self.cdp_url)
            return self
        except Exception as exc:
            self.__exit__(None, None, None)
            raise ChromeNotRunningError(self.cdp_url) from exc

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._browse is not None:
            browse, self._browse = self._browse, None
            browse.__exit__(exc_type, exc, tb)
            return
        # Stop Playwright cleanly without closing the user's external Chrome browser.
        if self._pw is not None:
            try:
                self._pw.stop()
            except Exception:
                pass
        self._pw = None
        self.browser = None
        self.context = None

    def leave_tabs_open(self) -> None:
        """Keep this session's tabs after it ends (a captcha the user must clear in that tab).

        Only the opencode browser closes tabs when a session ends; over CDP they stay anyway.
        """
        if self._browse is not None:
            self._browse.leave_open()

    def get_or_open_tab(
        self,
        domain: str,
        fallback_url: str | None = None,
        navigate_if_new: bool = True,
    ) -> Page:
        """Reuse an existing tab matching `domain`, or open a new tab in the Chrome context."""
        if self._browse is not None:
            return self._browse.get_or_open_tab(domain, fallback_url=fallback_url, navigate_if_new=navigate_if_new)
        if self.context is None:
            raise RuntimeError("ChromeCDPSession is not connected")
        dom_lower = domain.lower()
        for existing in self.context.pages:
            try:
                if dom_lower in (existing.url or "").lower():
                    existing.set_default_timeout(15000)
                    existing.set_default_navigation_timeout(20000)
                    try:
                        existing.bring_to_front()
                    except Exception:
                        pass
                    return existing
            except Exception:
                continue

        page = self.context.new_page()
        page.set_default_timeout(15000)
        page.set_default_navigation_timeout(20000)
        if navigate_if_new and fallback_url:
            page.goto(fallback_url, wait_until="domcontentloaded")
        return page


class BrowserSession:
    """Platform-scoped CDP tab session reusing the user's logged-in Chrome."""

    def __init__(
        self,
        platform: str,
        cdp_url: str = "http://localhost:9222",
        **_ignored: Any,
    ) -> None:
        self.platform = platform.lower()
        self.cdp_url = cdp_url
        self._cdp: ChromeCDPSession | None = None
        self.page: Page | None = None

    def __enter__(self) -> Page:
        self._cdp = ChromeCDPSession(cdp_url=self.cdp_url)
        self._cdp.__enter__()
        domain = PLATFORM_DOMAINS.get(self.platform, self.platform)
        fallback = STARTUP_TABS.get(self.platform)
        try:
            self.page = self._cdp.get_or_open_tab(domain, fallback_url=fallback, navigate_if_new=True)
        except BaseException:
            # __exit__ is not called when __enter__ fails: close what this session opened.
            self._cdp.__exit__(*sys.exc_info())
            raise
        return self.page

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._cdp is not None:
            self._cdp.__exit__(exc_type, exc, tb)


def check_site_login(page: Page, platform: str) -> tuple[bool, str]:
    """Verify whether a platform tab is currently signed in."""
    plat = platform.lower().strip()
    target_url = STARTUP_TABS.get(plat)
    if not target_url:
        return False, f"Unknown platform {platform}"

    try:
        current = (page.url or "").lower()
        domain = PLATFORM_DOMAINS.get(plat, "")
        if domain not in current or "about:blank" in current:
            page.goto(target_url, wait_until="domcontentloaded")
            time.sleep(2.0)

        # Navigate to authenticated landing page to verify session cookies.
        if plat == "linkedin" and "/feed" not in (page.url or "").lower():
            page.goto(target_url, wait_until="domcontentloaded")
            time.sleep(2.0)
        elif plat == "naukri" and "mnjuser" not in (page.url or "").lower():
            page.goto(target_url, wait_until="domcontentloaded")
            time.sleep(2.0)
        elif plat == "gmail" and "mail.google.com/mail" not in (page.url or "").lower():
            page.goto(target_url, wait_until="domcontentloaded")
            time.sleep(2.0)

        # A verdict needs the address the tab really shows. The opencode browser's `page.url`
        # falls back to the last address it read when a read fails; `fresh_url` raises instead.
        fresh_url = getattr(page, "fresh_url", None)
        if type(page).__name__ == "BrowsePage" and callable(fresh_url):
            try:
                url = (fresh_url() or "").lower()
            except Exception as exc:
                return False, f"Login check failed: the page address could not be read ({str(exc).splitlines()[0][:120]})"
        else:
            url = (page.url or "").lower()
        if plat == "linkedin":
            if any(x in url for x in ("/login", "/authwall", "/uas/login", "/signup")):
                return False, "Not signed in to LinkedIn (login page shown)"
            return True, "Signed in"
        if plat == "naukri":
            if "/nlogin" in url or "/login" in url:
                return False, "Not signed in to Naukri (login page shown)"
            return True, "Signed in"
        if plat == "wellfound":
            if "/login" in url or "/signup" in url:
                return False, "Not signed in to Wellfound"
            login_btn = page.locator('a[href*="/login"], button:has-text("Log in")').first
            if login_btn.count() > 0 and login_btn.is_visible(timeout=500):
                return False, "Not signed in to Wellfound (Log in button visible)"
            return True, "Signed in"
        if plat == "indeed":
            if "secure.indeed.com/auth" in url or "/account/login" in url:
                return False, "Not signed in to Indeed (run `python main.py login indeed`)"
            return True, "Signed in"
        if plat == "internshala":
            if "/login" in url or "/registration" in url:
                return False, "Not signed in to Internshala (run `python main.py login internshala`)"
            login_btn = page.locator('a:text-is("Login / Register"), button:text-is("Login")').first
            if login_btn.count() > 0 and login_btn.is_visible(timeout=400):
                return False, "Not signed in to Internshala"
            return True, "Signed in"
        if plat == "gmail":
            if "accounts.google.com" in url or "workspace.google.com" in url:
                return False, "Not signed in to Gmail"
            if "mail.google.com/mail" in url:
                return True, "Signed in"
            return False, f"Unexpected Gmail URL: {page.url}"
    except Exception as exc:
        return False, f"Login check failed: {exc}"
    return False, "Unknown login state"


def login_platform(platform: str, config: dict[str, Any]) -> None:
    """Ensure Chrome is running and focus the requested platform's login tab."""
    plat = platform.lower().strip()
    if plat not in STARTUP_TABS:
        raise ValueError(f"Unsupported platform {platform!r}. Choose from: {', '.join(STARTUP_TABS)}")
    cdp_url = get_cdp_url(config)
    if not is_cdp_ready(cdp_url):
        launch_chrome_session(config)
    with ChromeCDPSession(cdp_url=cdp_url, keep_tabs=True) as session:  # the tab must outlive this call
        page = session.get_or_open_tab(PLATFORM_DOMAINS[plat], fallback_url=STARTUP_TABS[plat], navigate_if_new=True)
        page.bring_to_front()
    print(f"\n[JobPilot] {plat.title()} tab is open in Chrome ({cdp_url}). Sign in manually if needed.")
