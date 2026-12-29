"""Did the site accept the application? "applied" is only ever recorded when the site says so.

A click on Submit proves nothing: the form may have an error, the session may have ended or
a check may have appeared. After the click the page is watched for a new confirmation, then
the job page is opened again. Without either the job goes to the user's list as NOT verified,
and nothing sends it a second time.
"""

from __future__ import annotations

import re
import time
from typing import Any
from urllib.parse import urlparse

from jobpilot.logger import get_logger
from jobpilot.platforms.base import ApplyResult
from jobpilot.safety import CaptchaOrBlockError, check_page_safety
from jobpilot.workflow import _OTHER_JOBS_RE, _body_text, _visible, page_says_you_applied

logger = get_logger("submission")

_CLEAR_RE = re.compile(
    r"\byour application (?:(?:has|have) been|was|is) (?:successfully )?(?:sent|submitted|received)\b"
    r"|\b(?:you have |you've |you\u2019ve )?successfully applied\b|\bapplied successfully\b"
    r"|\bthank(?:s| you) for applying\b",
    re.I,
)
# Too short to trust on a page about something else, such as a list of all your applications.
_SHORT_RE = re.compile(r"^\W*application (?:successfully )?(?:sent|submitted)(?: successfully)?\W*$", re.I)
# "Once your application is submitted ...", "20 candidates have successfully applied".
_NOT_A_CONFIRMATION_RE = re.compile(
    r"\b(?:not|once|after|when|if|until|unless|before|candidates?|applicants?|people|others|students?|already)\b", re.I
)
_POLLS = 4
_POLL_SECONDS = 2.0


def _same_page(page: Any, job: dict[str, Any]) -> bool:
    def key(url: object) -> tuple[str, str]:
        parts = urlparse(str(url or "").lower())
        return parts.netloc.removeprefix("www."), parts.path.rstrip("/")

    return key(getattr(page, "url", "")) == key(job.get("url"))


def submission_markers(page: Any, job: dict[str, Any], badge: str = "") -> set[str]:
    """Everything on the page now that says this account's application was accepted.

    badge: a selector for the site's own "Applied" mark, trusted on the job's own page only.
    """
    text = _body_text(page)
    own_page = _same_page(page, job)
    markers: set[str] = set()
    other = _OTHER_JOBS_RE.search(text)
    for line in (text[: other.start()] if other else text).splitlines():
        for sentence in re.findall(r"[^.!?]+[.!?]*", line):
            clean = " ".join(sentence.split()).lower()
            if not clean or len(clean) > 200 or clean.endswith("?"):
                continue
            found = _CLEAR_RE.search(clean) or (_SHORT_RE.search(clean) if own_page else None)
            if found and not _NOT_A_CONFIRMATION_RE.search(clean[: found.start()]):
                markers.add(clean)
    if own_page and page_says_you_applied(text):
        markers.add("applied-status")
    if own_page and badge and _visible(page, badge):
        markers.add("applied-badge")
    return markers


def unverified(label: str, why: str = "no confirmation was seen") -> ApplyResult:
    return ApplyResult(
        status="manual",
        handoff=False,
        notes=f"NOT verified: {label} was clicked but {why}. Check the site or your email before applying again.",
    )


def confirm_submission(page: Any, job: dict[str, Any], before: set[str], *, label: str, badge: str = "") -> ApplyResult:
    """Call right after the final click, with the markers seen just before it.

    Never raises: from here on the application may have gone through, and an error that
    escaped would leave the job in the queue, to be sent again on the next run.
    """
    try:
        for _ in range(_POLLS):
            time.sleep(_POLL_SECONDS)
            check_page_safety(page, str(job.get("platform") or ""))
            if submission_markers(page, job, badge) - before:
                return ApplyResult(status="applied", notes=f"Submitted via {label}; the site confirmed it")
        page.goto(job["url"], wait_until="domcontentloaded")
        time.sleep(_POLL_SECONDS)
        check_page_safety(page, str(job.get("platform") or ""))
        if submission_markers(page, job, badge) - before:
            return ApplyResult(status="applied", notes=f"Submitted via {label}; the job page shows it as applied")
    except CaptchaOrBlockError as exc:
        # The next page this site opens runs the same check, and that one stops the run.
        return unverified(label, f"the site then showed a safety check ({exc.reason})")
    except Exception as exc:
        logger.warning("Could not confirm the %s submission: %s", label, exc)
        return unverified(label, "the page could not be read afterwards")
    return unverified(label)
