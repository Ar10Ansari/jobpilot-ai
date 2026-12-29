"""Workflow helpers: preflight, lanes (auto / review / you-apply), manual kits, retries, verification."""

from __future__ import annotations

import json
import re
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from jobpilot.logger import get_logger
from jobpilot.matcher import strip_site_footer
from jobpilot.tracker import MAX_TOTAL_ATTEMPTS, JobTracker, is_unconfirmed

logger = get_logger("workflow")

_CLOSED_PHRASES = (
    "no longer accepting applications",
    "not currently accepting applications",
    "this job is no longer available",
    "job has expired",
    "job you are looking for is expired",
    "job you are looking for has expired",
    "position has been closed",
    "this job has been closed",
)
# The site's own status line: a short line that says only that *you* applied. Sentences do not
# count: descriptions say things like "ignore this post if you have already applied", and
# job sites show promo lines such as "150+ candidates have already applied".
_APPLIED_LINE_RE = re.compile(
    r"^\W{0,3}(?:"
    r"already applied|"
    r"you(?:'ve|\u2019ve| have)? (?:already )?applied(?: (?:to|for) this (?:job|role|position|internship|opening))?"
    r"(?: on [a-z0-9 ,]{3,20})?|"
    r"application (?:already )?submitted|"
    r"applied (?:\d+|an?|few) (?:second|minute|hour|day|week|month|year)s? ago|"
    r"applied on [a-z0-9 ,]{3,20}"
    r")[^\w?]{0,3}$",  # "Already applied?" is a question on a sign-in page, not a status
    re.I | re.M,
)
# Below these headings the page is about other jobs, whose cards carry their own badges.
_OTHER_JOBS_RE = re.compile(
    r"^\W{0,3}(?:similar (?:jobs|internships|roles)|recommended (?:jobs|for you)|people also viewed|more jobs|"
    r"jobs you may (?:like|be interested in)|other (?:jobs|openings)|you might also like)\b.*$",
    re.I | re.M,
)
# Where the job header (title, status, Apply button) sits in a page's visible text.
_HEADER_CHARS = 3500


_NOT_THIS_JOB_RE = re.compile(r"agenc|unsolicited|recruiters?\b", re.I)


def page_says_job_closed(body: str, extra_phrases: tuple[str, ...] = ()) -> bool:
    """True when the job header says this posting is closed.

    Only short lines near the top count. Further down, and in lists of other openings,
    FAQs and notices to recruitment agencies, the same words are about something else.
    """
    phrases = _CLOSED_PHRASES + tuple(extra_phrases)
    for raw in (body or "")[:_HEADER_CHARS].lower().splitlines():
        line = raw.strip()
        if not line or len(line) > 140 or _NOT_THIS_JOB_RE.search(line):
            continue
        for phrase in phrases:
            at = line.find(phrase)
            # "Data Analyst - this job is no longer available" is one row of a list, not this page.
            if at >= 0 and not line[:at].rstrip().endswith(("-", "\u2013", "\u2014", "|", ":")):
                return True
    return False


def page_says_you_applied(body: str) -> bool:
    """True only when the page states, as its own status line, that this account applied to this job."""
    text = body or ""
    other = _OTHER_JOBS_RE.search(text)
    if other:
        text = text[: other.start()]
    return bool(_APPLIED_LINE_RE.search(text))
# Blockers the agent must never try to get past: these jobs go to the you-apply lane.
_HARD_BLOCK_TOKENS = (
    "captcha", "anti-bot", "requires login", "account creation", "login/onboarding", "safety stop",
    # Submit may have gone through: only you can check that, and a retry could apply twice.
    "not verified", "confirmation not detected", "confirmation text not detected",
)
# Failures worth another automatic attempt on a later run.
_RETRYABLE_TOKENS = (
    "call_json",
    "apply error",
    "external site error",
    "timeout",
    "max steps",
    "submit button not found",
    "apply button not found",
    "no recognizable",
    "ai agent error",
    "ai browser agent error",
    "runner error",
)


def keyword_scored(reason: object) -> bool:
    """The AI scorer was not available, so words were counted instead."""
    return str(reason or "").lower().startswith(("heuristic", "no ai/genai/llm stack keywords"))


def is_retryable(notes: str, question: str = "") -> bool:
    """Whether a later run takes this manual job again by itself: a passing fault, and nothing asked of you."""
    if is_hard_blocked(notes):
        return False
    remark = is_page_remark(question)
    if (question or "").strip() and not remark:
        return False
    return remark or any(tok in (notes or "").lower() for tok in _RETRYABLE_TOKENS)


def workflow_cfg(config: dict[str, Any]) -> dict[str, Any]:
    cfg = config.get("workflow") or {}
    return {
        "preflight": bool(cfg.get("preflight", True)),
        "review_lane": bool(cfg.get("review_lane", True)),
        "max_attempts": int(cfg.get("max_attempts", 3)),
        "max_total_attempts": int(cfg.get("max_total_attempts", MAX_TOTAL_ATTEMPTS)),
        "retry_manual_per_run": int(cfg.get("retry_manual_per_run", 25)),
        "kits_dir": str(cfg.get("kits_dir", "data/manual_kits")),
    }


@dataclass
class Preflight:
    """What the job page looks like before any tailoring work is spent on it."""

    kind: str  # easy_apply | external | platform | closed | already_applied | unknown
    description: str = ""


def _body_text(page: Any) -> str:
    try:
        txt = page.locator("body").first.inner_text(timeout=4000)
    except Exception:
        return ""
    return txt if isinstance(txt, str) else ""


def _visible(page: Any, selector: str) -> bool:
    try:
        loc = page.locator(selector).first
        cnt = loc.count()
        return isinstance(cnt, int) and cnt > 0 and loc.is_visible(timeout=800) is True
    except Exception:
        return False


def extract_job_description(body: str) -> str:
    """Pull the job description out of a job page's visible text."""
    for marker in ("About the job", "Job description", "Job Description", "About the role", "About the internship"):
        if marker in body:
            tail = body.split(marker, 1)[1].strip()
            for stop in ("Set alert for similar jobs", "Similar jobs", "People also viewed", "About the company\n"):
                if stop in tail:
                    tail = tail.split(stop, 1)[0].strip()
            tail = strip_site_footer(tail)  # the site's fraud warning is not part of the posting
            if len(tail) > 80:
                return tail[:8000]
    return ""


def preflight_job(page: Any, job: dict[str, Any]) -> Preflight:
    """Open the job page once and classify how (or whether) it can be applied to.

    Returns kind='unknown' whenever the page cannot be read, so callers simply continue.
    """
    try:
        page.goto(job["url"], wait_until="domcontentloaded")
        time.sleep(1.5)
    except Exception as exc:
        logger.debug("Preflight navigation failed for %s: %s", job.get("url"), exc)
        return Preflight("unknown")

    body = _body_text(page)
    if not body:
        return Preflight("unknown")
    body_l = body.lower()
    desc = extract_job_description(body)

    # Only the header area describes *this* job; text further down belongs to similar
    # jobs, FAQs and promos. A missed case here just falls through to the site adapter.
    if page_says_job_closed(body):
        return Preflight("closed", desc)
    if page_says_you_applied(body):
        return Preflight("already_applied", desc)
    if _visible(page, 'button:has-text("Easy Apply"), a[aria-label*="Easy Apply"]'):
        return Preflight("easy_apply", desc)
    if "apply on company" in body_l or _visible(
        page, 'a[href*="/safety/go/"], #company-site-button, button:has-text("Apply on company")'
    ):
        return Preflight("external", desc)
    if _visible(page, 'button:has-text("Apply"), a:has-text("Apply")'):
        return Preflight("platform", desc)
    return Preflight("unknown", desc)


def is_hard_blocked(notes: str) -> bool:
    n = (notes or "").lower()
    return any(tok in n for tok in _HARD_BLOCK_TOKENS)


def needs_review_for_experience(job: dict[str, Any], config: dict[str, Any]) -> bool:
    max_years = float((config.get("matching") or {}).get("max_years_experience", 1))
    try:
        return float(job.get("years_required") or 0) > max_years
    except (TypeError, ValueError):
        return False


def load_review_answers(job: dict[str, Any]) -> dict[str, str]:
    raw = job.get("review_answers") or ""
    try:
        items = json.loads(raw) if raw else []
    except ValueError:
        return {}
    return {str(i.get("question", "")): str(i.get("answer", "")) for i in items if isinstance(i, dict) and i.get("answer")}


def build_manual_kit(
    *,
    job: dict[str, Any],
    resume_path: Path,
    cover_note: str,
    answers: dict[str, Any],
    reason: str,
    root: Path,
    kits_dir: str = "data/manual_kits",
) -> Path:
    """Prepare everything needed to apply by hand: tailored resume, cover note, saved answers."""
    kit = (root / kits_dir / f"job_{job.get('id', 'x')}").resolve()
    kit.mkdir(parents=True, exist_ok=True)
    try:
        if resume_path and Path(resume_path).exists():
            shutil.copyfile(resume_path, kit / "resume.pdf")
    except OSError as exc:
        logger.warning("Could not copy resume into kit for job #%s: %s", job.get("id"), exc)
    (kit / "cover_note.txt").write_text(cover_note or "", encoding="utf-8")

    lines = [
        f"# {job.get('title', '')} - {job.get('company', '')}",
        "",
        f"- **Apply here:** {job.get('url', '')}",
        f"- **Location:** {job.get('location', '')}",
        f"- **Match score:** {job.get('score', '')}",
        f"- **Why the agent could not apply:** {reason}",
        "- **Resume to upload:** `resume.pdf` (in this folder)",
        "- **Cover note:** `cover_note.txt`",
        "",
        "## Your saved answers",
    ]
    for section, vals in (answers or {}).items():
        if not isinstance(vals, dict):
            continue
        lines.append(f"### {section}")
        for key, val in vals.items():
            lines.append(f"- {key}: {val}")
    desc = str(job.get("description") or "").strip()
    if desc:
        lines.extend(["", "## Job description", desc[:6000]])
    (kit / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return kit


# "Page is blank" is a remark about the browser, once saved as if a form had asked it.
_PAGE_REMARK_RE = re.compile(
    r"^\W*(?:the )?(?:current )?(?:page|browser|no interactive elements)\b.*?"
    r"(?:\bblank\b|\bempty\b|\bnot (?:\w+ ){0,2}loaded\b|\bfailed to load\b|\bmissing\b|^\W*no interactive elements\b)",
    re.I | re.S,
)


def is_page_remark(question: str) -> bool:
    """True for a remark about the state of the page: no answer of yours can settle it."""
    text = (question or "").strip()
    return not text.endswith("?") and bool(_PAGE_REMARK_RE.search(text))


def requeue_job(tracker: JobTracker, job: dict[str, Any], why: str) -> bool:
    """Put a manual job back in the queue, keeping what its earlier attempt said.

    The site adapters read that history: a company-site hand-off, for one, must not be forgotten.
    A job that may already have been sent (NOT verified) is refused.
    """
    earlier = " ".join(str(job.get("notes") or "").split())
    if is_unconfirmed(earlier):
        return False
    tracker.record_first_failure(job["id"], earlier)
    notes = f"{why} | was: {earlier[:400]}" if earlier else why
    tracker.update_status(job_id=job["id"], status="queued", notes=notes, missing_question="")
    return True


def _used_up(job: dict[str, Any], max_attempts: int, max_total: int) -> bool:
    return int(job.get("attempts") or 0) >= max_attempts or int(job.get("attempts_total") or 0) >= max_total


def requeue_retryable_manual_jobs(
    tracker: JobTracker,
    platform: str | None,
    max_attempts: int,
    limit: int,
    max_total_attempts: int = MAX_TOTAL_ATTEMPTS,
) -> int:
    """Give manual jobs another go when their failure was a transient or since-fixed problem."""
    requeued = 0
    for job in tracker.list_manual_jobs(limit=500):
        if requeued >= limit:
            break
        if platform and job.get("platform") != platform.lower():
            continue
        question = (job.get("missing_question") or "").strip()
        if job.get("lane") == "you_apply" or not is_retryable(job.get("notes") or "", question):
            continue
        # A lost tab once used up tries without trying anything: those are given back, once.
        if _used_up(job, max_attempts, max_total_attempts) and not (
            is_page_remark(question) and tracker.grant_tries(job["id"], question, max_total_attempts) is True
        ):
            continue
        requeued += requeue_job(tracker, job, "Auto-retry")
    if requeued:
        logger.info("Re-queued %d retryable manual job(s)%s", requeued, f" on {platform}" if platform else "")
    return requeued


def verify_submission(page: Any, job: dict[str, Any]) -> bool:
    """Re-open the job page and look for the site's own 'you applied' marker."""
    try:
        page.goto(job["url"], wait_until="domcontentloaded")
        time.sleep(2.0)
    except Exception:
        return False
    return page_says_you_applied(_body_text(page))


def open_questions(tracker: JobTracker, limit: int = 500) -> list[tuple[str, int]]:
    """Distinct unanswered questions blocking manual jobs, most common first."""
    counts: dict[str, int] = {}
    for job in tracker.list_manual_jobs(limit=limit):
        q = (job.get("missing_question") or "").strip()
        if q and not is_page_remark(q):
            counts[q] = counts.get(q, 0) + 1
    return sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
