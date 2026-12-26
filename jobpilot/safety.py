"""Safety checks: captcha/restriction detection, active hours, and random delays."""

from __future__ import annotations

import random
import time
from datetime import datetime, time as dt_time, timedelta, timezone, tzinfo
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from jobpilot.logger import get_logger

logger = get_logger("safety")


class CaptchaOrBlockError(RuntimeError):
    """Raised immediately when a captcha, human check, or account restriction is detected."""

    def __init__(self, platform: str, reason: str, url: str = "") -> None:
        self.platform = platform
        self.reason = reason
        self.url = url
        super().__init__(f"[{platform}] Safety stop triggered ({reason}) at {url}")


_URL_TRIGGERS = (
    "/checkpoint/challenge",
    "/checkpoint/lg/",
    "challenge-platform",
    "captcha",
    "arkose",
    "account-restricted",
    "/restricted",
)

_TEXT_TRIGGERS = (
    "verify you are human",
    "verify that you are human",
    "complete the security check",
    "quick security check",
    "let's do a quick security check",
    "are you a robot",
    "i am not a robot",
    "unusual activity",
    "your account has been restricted",
    "account is temporarily restricted",
    "account has been temporarily restricted",
    "we've restricted your account",
    "suspicious activity detected",
    "checking your browser before accessing",
    "just a moment...",
)

_CAPTCHA_SELECTORS = (
    'iframe[src*="captcha"]',
    'iframe[src*="recaptcha"]',
    'iframe[src*="hcaptcha"]',
    'iframe[src*="turnstile"]',
    'iframe[src*="arkoselabs"]',
    "#captcha-internal",
    ".g-recaptcha",
    ".h-captcha",
    ".cf-turnstile",
)


def detect_captcha_or_block(url: str, title: str, body_text: str) -> str | None:
    """Inspect URL, title, and page text for captcha or account restriction markers."""
    url_l = (url or "").lower()
    title_l = (title or "").lower()
    body_l = (body_text or "").lower()

    for token in _URL_TRIGGERS:
        if token in url_l:
            return f"URL matched safety trigger '{token}'"

    combined = f"{title_l}\n{body_l}"
    for phrase in _TEXT_TRIGGERS:
        if phrase in combined:
            return f"Page text matched safety trigger '{phrase}'"

    return None


def check_page_safety(page: Any, platform: str = "") -> None:
    """Check a live Playwright page for captchas, human verification, or restrictions."""
    url = ""
    title = ""
    body_text = ""
    try:
        url = page.url or ""
    except Exception:
        pass
    try:
        title = page.title() or ""
    except Exception:
        pass
    try:
        body_text = page.locator("body").inner_text(timeout=2000)[:5000]
    except Exception:
        pass

    reason = detect_captcha_or_block(url, title, body_text)
    if reason:
        logger.critical("SAFETY STOP [%s]: %s (url=%s)", platform, reason, url)
        raise CaptchaOrBlockError(platform=platform or "unknown", reason=reason, url=url)

    for selector in _CAPTCHA_SELECTORS:
        try:
            if page.locator(selector).first.is_visible(timeout=300):
                reason = f"Visible captcha element matched '{selector}'"
                logger.critical("SAFETY STOP [%s]: %s (url=%s)", platform, reason, url)
                raise CaptchaOrBlockError(platform=platform or "unknown", reason=reason, url=url)
        except CaptchaOrBlockError:
            raise
        except Exception:
            continue


def _parse_hhmm(value: str) -> dt_time:
    parts = value.strip().split(":")
    return dt_time(hour=int(parts[0]), minute=int(parts[1]))


def _resolve_tz(tz_name: str) -> tzinfo | None:
    try:
        return ZoneInfo(tz_name)
    except ZoneInfoNotFoundError:
        if tz_name == "Asia/Kolkata":
            return timezone(timedelta(hours=5, minutes=30), name="IST")
        return datetime.now().astimezone().tzinfo


def is_within_active_hours(config: dict[str, Any], now: datetime | None = None) -> bool:
    """Return True if current local time is within configured active_hours."""
    ah = ((config or {}).get("safety") or {}).get("active_hours") or {}
    start_str = ah.get("start")
    end_str = ah.get("end")
    if not start_str or not end_str:
        return True

    tz_name = ah.get("timezone", "Asia/Kolkata")
    tz = _resolve_tz(tz_name)
    current = (now or datetime.now(tz)).astimezone(tz).time()
    start_t = _parse_hhmm(start_str)
    end_t = _parse_hhmm(end_str)

    if start_t <= end_t:
        return start_t <= current <= end_t
    # Overnight window (e.g. 22:00 to 06:00).
    return current >= start_t or current <= end_t


def random_delay(min_seconds: float = 25.0, max_seconds: float = 75.0) -> float:
    """Sleep for a randomized duration between min_seconds and max_seconds."""
    low = max(0.0, float(min_seconds))
    high = max(low, float(max_seconds))
    delay = random.uniform(low, high)
    logger.info("Sleeping %.1f seconds before next application...", delay)
    time.sleep(delay)
    return delay
