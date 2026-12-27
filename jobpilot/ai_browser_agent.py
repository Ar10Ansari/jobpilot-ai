"""Autonomous Gemini + Playwright CDP browser agent for manual-apply & complex external ATS flows."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

from pydantic import BaseModel, Field

from jobpilot.forms import (
    ROBOT_CHECK_REASON,
    FormAnswerer,
    ManualRequiredError,
    is_sensitive_question,
    should_tick_checkbox,
)
from jobpilot.gemini_client import GeminiClient
from jobpilot.logger import get_logger
from jobpilot.platforms.base import ApplyResult, TailoredContent, decline_cookie_banner
from jobpilot.browse_bridge import action_may_have_landed
from jobpilot.config import is_fill_me
from jobpilot.safety import CaptchaOrBlockError, check_page_safety
from jobpilot.workflow import page_says_job_closed, page_says_you_applied

logger = get_logger("ai_browser_agent")


def platform_for_page(page: Any) -> str:
    """Name the job portal a page belongs to, or 'external' for any other site.

    The engine halts the whole run on a CAPTCHA from a job portal, but only skips the
    job when the CAPTCHA is on an external site (company ATS, Workday, etc.).
    """
    from jobpilot.browser import PLATFORM_DOMAINS

    try:
        host = (urlparse(str(page.url or "")).hostname or "").lower()
    except Exception:
        host = ""
    for name, domain in PLATFORM_DOMAINS.items():
        if host == domain or host.endswith("." + domain):
            return name
    return "external"

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_IGNORED_EMAIL_PREFIXES = ("noreply", "no-reply", "donotreply", "do-not-reply", "mailer-daemon", "bounce")
_IGNORED_EMAIL_DOMAINS = (
    "example.com",
    "sentry.io",
    "wixpress.com",
    "w3.org",
    "schema.org",
    "linkedin.com",
    "naukri.com",
    "wellfound.com",
    "indeed.com",
    "internshala.com",
    "google.com",
    "facebook.com",
    "twitter.com",
    "x.com",
)

_CONFIRMATION_PHRASES = (
    "thank you for applying",
    "thanks for applying",
    "application received",
    "application has been submitted",
    "your application has been received",
    "successfully submitted",
    "we have received your application",
    "your application was sent",
    "application complete",
    "your response has been recorded",
    "submitted successfully",
)

# The model's own "done_applied" is a claim, not proof: something on the page must back it,
# and it must be something that appeared because of what the agent did.
_CLAIM_EVIDENCE_RE = re.compile(
    r"thank(?:s| you) for (?:applying|your application|submitting)|"
    r"application (?:has been |was |is )?(?:sent|received|submitted|successful|complete)\b|"
    r"successfully (?:applied|submitted)|\byou(?:'ve|\u2019ve| have)? applied\b",
    re.I,
)
# Wording that means the job board handed off to another site, where the real form still waits.
_HANDOFF_RE = re.compile(
    r"compan(?:y|y's|y\u2019s|ies) (?:web)?site|company (?:career|page|portal)|external (?:web)?site|"
    r"employer(?:'s|\u2019s)? (?:web)?site|careers? (?:page|site|portal)",
    re.I,
)


_NON_FIELD_INPUT_TYPES = ("submit", "button", "hidden", "search", "checkbox", "radio", "image", "reset")


def _extract_elements(page: Any) -> list[dict[str, Any]] | None:
    """The page's interactive elements, or None when the page could not be read.

    Reading only numbers the elements (data-jp-idx), so trying again is harmless. "Could not
    read" must stay different from "nothing there": an empty list means the form is gone.
    """
    for pause in (0.5, 1.0, None):
        try:
            return page.evaluate(_EXTRACT_ELEMENTS_JS) or []
        except Exception as exc:
            logger.debug("DOM element extraction failed: %s", exc)
            if pause is not None:
                time.sleep(pause)
    return None


def _safe_elements(page: Any) -> list[dict[str, Any]]:
    return _extract_elements(page) or []


def _fields_still_present(page: Any) -> bool:
    """Whether the page still shows form fields. An unreadable page counts as "yes": no proof."""
    elements = _extract_elements(page)
    return True if elements is None else _page_has_form_fields(elements)



def _page_has_form_fields(elements: list[dict[str, Any]]) -> bool:
    """True when the page still has something to fill in (text, file, select, textarea)."""
    for e in elements or []:
        tag = str(e.get("tag") or "").lower()
        if tag in ("textarea", "select"):
            return True
        if tag == "input" and str(e.get("type") or "text").lower() not in _NON_FIELD_INPUT_TYPES:
            return True
    return False


def _submission_proof(
    body_lower: str,
    prior_text: str,
    *,
    strong_only: bool,
    page_changed: bool,
    fields_now: bool,
    fields_at_click: bool,
) -> bool:
    """Decide whether the page proves a submission caused by the agent's last click.

    Confirmation wording counts when it is new since that click, or when the click took a
    form away and left a receipt. Wording that was already there (job descriptions say
    "successfully submitted") proves nothing, and a new page that still has a form to fill
    is an intro ("thank you for applying, now complete the form"), not a receipt.
    """
    if page_changed and fields_now:
        return False
    form_gone = fields_at_click and not fields_now
    strong = [p for p in _CONFIRMATION_PHRASES if p in body_lower]
    if any(p not in prior_text for p in strong) or (strong and form_gone):
        return True
    if strong_only:
        return False
    soft = [m.group(0) for m in _CLAIM_EVIDENCE_RE.finditer(body_lower)]
    return any(t not in prior_text for t in soft) or (bool(soft) and form_gone)


def _on_job_board(url: str) -> bool:
    host = urlparse(url or "").netloc.lower().split(":")[0]
    return any(host == h or host.endswith("." + h) for h in _JOB_BOARD_HOSTS)


def _clicked_handoff(history: list[str]) -> bool:
    """True when the agent itself clicked a control that sends you to the company's own site."""
    return any(h.startswith("click[") and _HANDOFF_RE.search(h) for h in history)


def _site_marks_applied(page: Any, body: str) -> bool:
    """True when the job board itself shows this job as applied (badge/button)."""
    if page_says_you_applied(body):
        return True
    try:
        badge = page.locator("#already-applied, .already-applied").first
        return badge.count() > 0 and badge.is_visible(timeout=400) is True
    except Exception:
        return False


_CLOSED_JOB_PHRASES = (
    "we are no longer accepting",
    "no longer accepting applications",
    "this job is no longer available",
    "position has been closed",
    "job has expired",
    "posting has expired",
)

_FINAL_SUBMIT_RE = re.compile(
    r"\b(submit(\s+application)?|send\s+application|finish\s+and\s+submit|complete\s+application)\b",
    re.I,
)
# Job boards where the Apply control itself sends the application (no form in between).
# A dry run must stop before it, exactly as it stops before a Submit button.
_ONE_CLICK_APPLY_HOSTS = (
    "naukri.com", "foundit.in", "shine.com", "timesjobs.com", "instahyre.com", "cutshort.io", "hirist.tech", "apna.co",
)
_ONE_CLICK_APPLY_RE = re.compile(
    r"^\s*(?:easy |quick |1[- ]click |one[- ]click )?apply(?: now)?\s*$|\bi(?:'m| am) interested\b|^\s*interested\s*$",
    re.I,
)


_JOB_BOARD_HOSTS = _ONE_CLICK_APPLY_HOSTS + (
    "linkedin.com", "indeed.com", "internshala.com", "wellfound.com", "glassdoor.com", "glassdoor.co.in",
)


# On a page that has a form, these bare labels are its final button.
_FORM_COMMIT_RE = re.compile(r"^\s*(?:apply(?: now)?|send|finish|done|confirm|complete)\s*$", re.I)
# Controls that sign in, sign up or hand the application to another identity provider.
_ACCOUNT_ACTION_RE = re.compile(
    r"\b(?:sign\s*in|log\s*in|login|sign\s*up|signup|register|create (?:an? |my )?account|create (?:a )?password|"
    r"send (?:otp|code)|verify (?:otp|email|mobile)|forgot password|"
    r"(?:apply|continue|sign in|log in|sign up) with (?:linkedin|google|facebook|apple|microsoft|indeed|github))\b",
    re.I,
)
_LOGIN_WORDS_RE = re.compile(
    r"\b(?:log\s*in|login|sign\s*in|sign\s*up|register|account creation|create (?:an? )?account|password|otp|verification code)\b",
    re.I,
)


def _control_text(meta: dict[str, Any]) -> str:
    """What a clickable control says. <input type=submit> keeps its text in value, not in a label."""
    label = str(meta.get("label") or "").strip()
    tag = str(meta.get("tag") or "").lower()
    typ = str(meta.get("type") or "").lower()
    if tag == "button" or typ in ("submit", "button", "image", "reset"):
        return f"{label} {meta.get('value') or ''}".strip()
    return label


def _label_parts(text: str) -> list[str]:
    return [part.strip() for part in re.split(r"[|\n\r]+", text or "") if part.strip()]


def _is_one_click_apply(url: str, label: str) -> bool:
    host = urlparse(url or "").netloc.lower()
    on_board = any(host == h or host.endswith("." + h) for h in _ONE_CLICK_APPLY_HOSTS)
    return on_board and any(_ONE_CLICK_APPLY_RE.search(part) for part in _label_parts(label))


def _is_final_form_button(label: str, elements: list[dict[str, Any]], reviewing: bool = False) -> bool:
    """A bare commit label on a form, after filling one, or on a field-less review page.

    Only a bare "Apply" on a page with none of these is an opener; "Confirm" or "Finish" never is.
    """
    parts = [p for p in _label_parts(label) if _FORM_COMMIT_RE.search(p)]
    # "Apply on company website" opens the employer's form; it never sends anything. A job
    # page has search boxes, so its form fields say nothing about this button.
    if _HANDOFF_RE.search(label):
        return False
    if not parts:
        return False
    return reviewing or _page_has_form_fields(elements) or any(not p.lower().startswith("apply") for p in parts)


def _plain(value: str) -> str:
    return re.sub(r"^https?://(?:www\.)?|/$", "", re.sub(r"\s+", " ", str(value or "")).strip().lower())


# Sites whose Apply button only opens a sign-in or sign-up window for a visitor.
_SIGN_IN_FIRST_HOSTS = ("cutshort.io", "hirist.com", "hirist.tech", "ratch.ai", "account.ycombinator.com")
_SIGN_IN_TEXT_RE = re.compile(r"get otp|one time password|log ?in here|sign (?:in|up) to (?:apply|continue)|login to apply", re.I)


def _wants_sign_in(url: str, body_lower: str, has_fields: bool = False) -> bool:
    host = urlparse(url or "").netloc.lower()
    listed = any(host == h or host.endswith("." + h) for h in _SIGN_IN_FIRST_HOSTS)
    # "Log in here" beside a guest application form is only a hint, not a wall.
    return listed or (not has_fields and bool(_SIGN_IN_TEXT_RE.search(body_lower or "")))


class BrowserAction(BaseModel):
    """Single structured browser action chosen by Gemini."""

    action: Literal[
        "fill",
        "select",
        "click",
        "upload_file",
        "scroll",
        "wait",
        "done_applied",
        "done_dry_run",
        "need_human",
        "closed_job",
    ]
    element_id: int | None = None
    value: str = ""
    reason: str = ""
    missing_question: str = ""
    recruiter_email: str = ""


_EXTRACT_ELEMENTS_JS = """
() => {
  const isVisible = (el) => {
    const style = window.getComputedStyle(el);
    if (!style || style.display === 'none' || style.visibility === 'hidden' || style.opacity === '0') return false;
    const rect = el.getBoundingClientRect();
    if (el.tagName === 'INPUT' && el.type === 'file') return true;
    return rect.width > 0 && rect.height > 0;
  };
  const getLabel = (el) => {
    const parts = [];
    if (el.id) {
      const lbl = document.querySelector(`label[for="${CSS.escape(el.id)}"]`);
      if (lbl && lbl.innerText) parts.push(lbl.innerText.trim());
    }
    const parentLabel = el.closest('label');
    if (parentLabel && parentLabel.innerText) parts.push(parentLabel.innerText.trim());
    if (el.getAttribute('aria-label')) parts.push(el.getAttribute('aria-label').trim());
    if (el.getAttribute('placeholder')) parts.push(el.getAttribute('placeholder').trim());
    if (el.getAttribute('name')) parts.push(el.getAttribute('name').trim());
    if (el.innerText && ['BUTTON', 'A'].includes(el.tagName)) parts.push(el.innerText.trim());
    return parts.filter(Boolean).join(' | ').slice(0, 140);
  };
  const selector = 'input, textarea, select, button, a[href], [role="button"], [role="combobox"], [role="radio"], [role="checkbox"]';
  const nodes = Array.from(document.querySelectorAll(selector));
  const out = [];
  let idx = 0;
  for (const el of nodes) {
    if (!isVisible(el)) continue;
    if (el.disabled) continue;
    const tag = el.tagName.toLowerCase();
    const type = (el.getAttribute('type') || '').toLowerCase();
    if (type === 'hidden') continue;
    const label = getLabel(el);
    if (!label && tag === 'a') continue;
    el.setAttribute('data-jp-idx', String(idx));
    const group = el.closest('fieldset, [role="radiogroup"], [role="group"]');
    const legend = group && group.querySelector('legend');
    const by = group && group.getAttribute('aria-labelledby');
    const question = group ? ((legend && legend.innerText) || group.getAttribute('aria-label') || (by && document.getElementById(by) && document.getElementById(by).innerText) || '') : '';
    const item = {
      question: question.trim().slice(0, 200),
      idx,
      tag,
      type: type || el.getAttribute('role') || '',
      label,
      value: (el.value || '').slice(0, 80),
      required: Boolean(el.required || el.getAttribute('aria-required') === 'true'),
    };
    if (tag === 'select') {
      item.options = Array.from(el.options || []).slice(0, 20).map(o => (o.text || o.value || '').trim()).filter(Boolean);
    }
    out.push(item);
    idx++;
    if (out.length >= 65) break;
  }
  return out;
}
"""


def extract_visible_recruiter_email(
    page: Any,
    ignore_emails: set[str] | list[str] | tuple[str, ...] | None = None,
) -> str:
    """Return the first literal, plausible recruiter/HR email visible on the page, or ''."""
    ignored = {e.strip().lower() for e in (ignore_emails or ()) if e and "@" in e}
    candidates: list[str] = []
    try:
        mailto_hrefs = page.eval_on_selector_all(
            'a[href^="mailto:"]',
            "els => els.map(e => e.getAttribute('href') || '')",
        )
        for href in mailto_hrefs or []:
            addr = href.replace("mailto:", "").split("?")[0].strip()
            if addr:
                candidates.append(addr)
    except Exception:
        pass

    try:
        body_text = page.locator("body").first.inner_text(timeout=2000) or ""
        candidates.extend(_EMAIL_RE.findall(body_text[:12000]))
    except Exception:
        pass

    for raw in candidates:
        addr = raw.strip().rstrip(".,;:")
        lower = addr.lower()
        if "@" not in lower:
            continue
        if lower in ignored:
            continue
        local, domain = lower.split("@", 1)
        if any(local.startswith(p) for p in _IGNORED_EMAIL_PREFIXES):
            continue
        if any(domain == d or domain.endswith(f".{d}") for d in _IGNORED_EMAIL_DOMAINS):
            continue
        if domain.endswith((".png", ".jpg", ".jpeg", ".svg", ".webp", ".gif")):
            continue
        return addr
    return ""


def _build_agent_prompt(
    *,
    url: str,
    title: str,
    body_snippet: str,
    elements: list[dict[str, Any]],
    job: dict[str, Any],
    profile: dict[str, Any],
    answers: dict[str, Any],
    tailored: TailoredContent,
    resume_path: Path,
    live: bool,
    history: list[str],
) -> str:
    candidate_facts = {
        "name": profile.get("name") or "",
        "email": profile.get("email") or "",
        "phone": profile.get("phone") or "",
        "location": profile.get("location") or "",
        "linkedin_url": profile.get("linkedin_url") or "",
        "github_url": profile.get("github_url") or "",
        "portfolio_url": profile.get("portfolio_url") or "",
        "skills": (profile.get("skills") or [])[:20],
        "education": (profile.get("education") or [])[:3],
        # Unfilled placeholders are not facts; the model must never see them as something to type.
        "answers": {
            sec: {k: v for k, v in vals.items() if not is_fill_me(v)} if isinstance(vals, dict) else vals
            for sec, vals in (answers or {}).items()
        },
        "cover_note": tailored.cover_note,
        "resume_file": str(resume_path),
    }
    mode_rule = (
        "LIVE MODE: You may click the final Submit/Apply button once all required fields and resume are filled."
        if live
        else "DRY-RUN MODE: Fill all fields and upload resume, but DO NOT click the final Submit button. Return action='done_dry_run' when ready to submit."
    )
    return (
        f"You are an autonomous browser job-application agent controlling Chrome via Playwright.\n"
        f"Target Job: {job.get('title', '')} at {job.get('company', '')} ({job.get('url', '')})\n"
        f"{mode_rule}\n\n"
        "STRICT RULES:\n"
        "1. NEVER fabricate personal facts, employers, degrees, salary expectations, or answers not present in candidate_facts.\n"
        "2. If a required field/question cannot be answered from candidate_facts, return action='need_human' with missing_question set to that exact question.\n"
        "3. If the page requires signing in / creating an account, return action='need_human' with missing_question='Login / account creation required on external site'.\n"
        "4. If the page shows the job is closed/expired, return action='closed_job'.\n"
        "5. If the application is already confirmed submitted on the actual application form, return action='done_applied'. NEVER click 'Yes' on LinkedIn's 'Did you finish applying?' popup or mark applied unless you actually submitted the form yourself.\n"
        "6. For file upload inputs (type='file'), use action='upload_file' with element_id.\n"
        "7. If a literal recruiter/HR email is visible on the page, include it in recruiter_email.\n\n"
        f"Current Page URL: {url}\n"
        f"Current Page Title: {title}\n"
        f"Recent Actions: {history[-5:]}\n\n"
        f"Candidate Facts:\n{json.dumps(candidate_facts, ensure_ascii=False, indent=2)}\n\n"
        f"Visible Interactive Elements:\n{json.dumps(elements, ensure_ascii=False, indent=2)}\n\n"
        f"Visible Page Text Snippet:\n{body_snippet[:2500]}"
    )


def _open_tabs(page: Any) -> list[Any]:
    tabs = getattr(getattr(page, "context", None), "pages", None)
    return list(tabs) if isinstance(tabs, (list, tuple)) else []


_OWN_DETAIL_RE = re.compile(
    r"\b(?:name|e-?mail|phone|mobile|contact|location|city|address|linked\s*in|git\s*hub|portfolio|website)\b", re.I
)
_ABOUT_SOMEONE_ELSE_RE = re.compile(
    r"\b(?:reference|referr\w*|previous|employer|company|manager|supervisor|emergency|spouse|father|mother|parent)\b", re.I
)

class AIBrowserAgent:
    """Gemini-driven Playwright CDP agent for manual-apply & complex external career sites."""

    def __init__(
        self,
        gemini: GeminiClient,
        profile: dict[str, Any],
        answers: dict[str, Any],
        max_steps: int = 15,
    ) -> None:
        self.gemini = gemini
        self.profile = profile
        self.answers = answers
        self.max_steps = max_steps
        self._submit_unanswered = False  # a live Submit click the browser never answered
        self._submit_sent = False  # a live final Submit was clicked: nothing more is clicked
        self._popups: list[Any] = []

    def apply_on_page(
        self,
        page: Any,
        job: dict[str, Any],
        tailored: TailoredContent,
        resume_path: Path,
        live: bool = False,
        navigate_to_url: bool = False,
    ) -> tuple[ApplyResult, str]:
        """Take control of the open Chrome tab and drive the application flow."""
        self._submit_unanswered = False
        self._submit_sent = False
        self._popups = []
        try:
            result, email = self._drive(page, job, tailored, resume_path, live=live, navigate_to_url=navigate_to_url)
        except CaptchaOrBlockError:
            raise
        except Exception as exc:
            if not self._submit_unanswered:
                raise
            logger.warning("AI browser agent stopped after an unanswered Submit click: %s", exc)
            result, email = ApplyResult(status="manual", notes=f"AI agent error: {str(exc)[:160]}"), ""
        if self._submit_unanswered and result.status != "applied":
            # A Submit click may have gone through without the browser saying so. Whatever
            # stopped the agent afterwards, this job must not be retried before you have looked.
            result = ApplyResult(
                status="manual",
                notes="NOT verified: the browser gave no answer to the Submit click and no confirmation was seen. "
                f"Check your email or the site before applying again. ({(result.notes or '')[:160]})",
            )
        elif self._submit_sent and result.status != "applied":
            result = ApplyResult(
                status="manual",
                notes="NOT verified: Submit was clicked but no confirmation was seen. "
                f"Check your email or the site before applying again. ({(result.notes or '')[:160]})",
            )
        for popup in self._popups:
            try:
                popup.close()
            except Exception:
                pass
        return result, email

    def _answerer(self) -> FormAnswerer:
        answerer = FormAnswerer(self.answers, self.profile, exclude_terms=[])
        answerer.begin_job("defer")  # never a model-written answer
        return answerer

    def _unsupported_value(self, meta: dict[str, Any], value: str, job: dict[str, Any], cover_note: str) -> str:
        """The question, when your saved facts do not give this typed or selected value; else ''."""
        label = str(meta.get("label") or "")
        answerer = self._answerer()
        options = meta.get("options")
        parts = [p for p in [str(meta.get("question") or ""), *_label_parts(label)] if p]
        # Only the question the person sees is judged. A field's name or placeholder is
        # generic ("total_experience") and must not approve what the question itself refuses.
        question = parts[0] if parts else ""
        # "Reference name" or "City of your previous employer" never takes your own details.
        personal = self.answers.get("personal") or {}
        keys = ("name", "email", "phone", "location", "linkedin_url", "github_url", "portfolio_url")
        own = {_plain(f) for f in [self.profile.get(k) for k in keys] + list(personal.values()) if f}
        if _plain(value) in own and _ABOUT_SOMEONE_ELSE_RE.search(question):
            return question
        if question:
            try:
                if _plain(answerer.answer_question(question, options=options, job_context=job)) == _plain(value):
                    return ""
            except ManualRequiredError:
                pass
        # Your own contact details, or the prepared cover note, only in the field that asks for them.
        if not is_sensitive_question(label) and not _ABOUT_SOMEONE_ELSE_RE.search(question):
            if _OWN_DETAIL_RE.search(question) and _plain(value) in own:
                return ""
            if cover_note and _plain(value) == _plain(cover_note):
                return ""
        return question or "Unlabelled field"

    def _unsupported_choice(self, meta: dict[str, Any], elements: list[dict[str, Any]], job: dict[str, Any]) -> str:
        """The question, when your saved facts do not support clicking this radio, checkbox or yes/no; else ''."""
        parts = _label_parts(str(meta.get("label") or ""))
        option = parts[0] if parts else ""
        kind = str(meta.get("type") or "").lower()
        question = str(meta.get("question") or "")
        answerer = self._answerer()
        if kind == "checkbox":
            text = " ".join(p for p in [question, option] if p)
            try:
                if should_tick_checkbox(option, True, answerer):
                    return ""
            except ManualRequiredError as exc:
                if exc.reason == ROBOT_CHECK_REASON:
                    raise
            try:
                if answerer.answer_question(text, options=["Yes", "No"], job_context=job) == "Yes":
                    return ""
            except ManualRequiredError:
                pass
            return text or "Unlabelled checkbox"
        question = question or (parts[1] if len(parts) > 1 else "")
        if not question:
            return option or "Unlabelled choice"
        options = [
            _label_parts(str(e.get("label") or ""))[0]
            for e in elements
            if _label_parts(str(e.get("label") or ""))
            and (e.get("question") == meta.get("question"))
            and (meta.get("question") or _label_parts(str(e.get("label")))[1:2] == parts[1:2])
        ]
        try:
            if _plain(answerer.answer_question(question, options=options, job_context=job)) == _plain(option):
                return ""
        except ManualRequiredError:
            pass
        return question

    def _drive(
        self,
        page: Any,
        job: dict[str, Any],
        tailored: TailoredContent,
        resume_path: Path,
        live: bool = False,
        navigate_to_url: bool = False,
    ) -> tuple[ApplyResult, str]:
        discovered_email = ""
        self_emails = {
            e.strip().lower()
            for e in ((self.profile or {}).get("email"), (self.answers or {}).get("personal", {}).get("email") if isinstance(self.answers, dict) else "")
            if isinstance(e, str) and "@" in e
        }
        if navigate_to_url and job.get("url"):
            try:
                page.goto(job["url"], wait_until="domcontentloaded", timeout=25000)
                time.sleep(1.5)
            except Exception as exc:
                return ApplyResult(status="manual", notes=f"AI agent failed to open URL: {str(exc)[:180]}"), ""

        history: list[str] = []
        stalled_clicks = 0
        prior_text = ""  # everything the pages said up to the agent's last click
        click_key = ""  # the page that click was made on
        fields_at_click = False  # did that page have a form to fill
        baseline_marked: bool | None = None  # did the site show "applied" before the agent did anything
        acted = False  # the agent has clicked something
        watch_left = 4  # looks at the page after a Submit click the browser never answered
        last_page_sig = ""
        for step in range(1, self.max_steps + 1):
            check_page_safety(page, platform=platform_for_page(page))
            if not self._submit_sent:
                decline_cookie_banner(page)

            text_known = True
            try:
                body_text = page.locator("body").first.inner_text(timeout=2000) or ""
            except Exception:
                body_text, text_known = "", False  # unreadable, which is not the same as empty
            body_lower = body_text.lower()
            # Proof of submission must be something that appeared after the agent's own click.
            page_key = str(getattr(page, "url", "") or "").split("#")[0].split("?")[0]
            if baseline_marked is None:
                baseline_marked = _site_marks_applied(page, body_lower)

            if not discovered_email:
                discovered_email = extract_visible_recruiter_email(page, ignore_emails=self_emails)

            if page_says_job_closed(body_text, _CLOSED_JOB_PHRASES):
                return ApplyResult(status="failed", notes="Job posting is closed/expired"), discovered_email

            if (
                live
                and acted
                and any(p in body_lower for p in _CONFIRMATION_PHRASES)
                and _submission_proof(
                    body_lower, prior_text, strong_only=True, page_changed=page_key != click_key,
                    fields_now=_fields_still_present(page), fields_at_click=fields_at_click,
                )
            ):
                if "linkedin.com/jobs/" in (getattr(page, "url", "") or "").lower() and "did you finish applying" in body_lower:
                    return (
                        ApplyResult(status="manual", notes="External site application not confirmed on company form"),
                        discovered_email,
                    )
                return (
                    ApplyResult(status="applied", notes=f"AI browser agent confirmed submission (step {step})"),
                    discovered_email,
                )

            if self._submit_unanswered:
                # Submit may already have gone through. From here the agent only watches for the
                # receipt (the check just above); it never clicks or types again, so the same
                # application cannot be sent twice. apply_on_page files it as "NOT verified".
                watch_left -= 1
                if watch_left <= 0:
                    break
                time.sleep(2.0)
                continue

            read_elements = _extract_elements(page)
            elements = read_elements or []
            elements_known = read_elements is not None

            url = getattr(page, "url", "") or ""
            try:
                title = page.title() or ""
            except Exception:
                title = ""

            prompt = _build_agent_prompt(
                url=url,
                title=title,
                body_snippet=body_text,
                elements=elements,
                job=job,
                profile=self.profile,
                answers=self.answers,
                tailored=tailored,
                resume_path=resume_path,
                live=live,
                history=history,
            )

            try:
                decision = self.gemini.generate_json(
                    prompt=prompt,
                    schema=BrowserAction,
                    system_instruction="You control a Chrome tab to complete job applications accurately without fabricating data.",
                    temperature=0.1,
                )
            except Exception as exc:
                logger.warning("AI browser agent Gemini error on step %d: %s", step, exc)
                return ApplyResult(status="manual", notes=f"AI browser agent error: {str(exc)[:180]}"), discovered_email

            if decision.recruiter_email and not discovered_email:
                cand_email = decision.recruiter_email.strip()
                if cand_email.lower() not in self_emails:
                    discovered_email = cand_email

            logger.info(
                "AI agent step %d/%d: action=%s idx=%s reason=%s",
                step,
                self.max_steps,
                decision.action,
                decision.element_id,
                decision.reason,
            )

            # Stop early when clicking keeps changing nothing (e.g. an Apply button that
            # will not open), instead of burning every remaining step on it.
            page_sig = f"{url}|{len(body_text)}|{body_text[:1500]}"
            if decision.action == "click" and page_sig == last_page_sig:
                stalled_clicks += 1
            else:
                stalled_clicks = 0
            last_page_sig = page_sig
            if stalled_clicks >= 3:
                if _wants_sign_in(url, body_lower, _page_has_form_fields(elements)):
                    site = urlparse(url).netloc.removeprefix("www.")
                    return (
                        ApplyResult(
                            status="manual",
                            notes=f"External site requires login/account creation: sign in to {site} once in Chrome, then retry ({url})",
                        ),
                        discovered_email,
                    )
                return (
                    ApplyResult(
                        status="manual",
                        notes="AI browser agent stuck: the page did not change after repeated clicks (Apply control not responding)",
                    ),
                    discovered_email,
                )

            if decision.action == "done_applied":
                if "linkedin.com/jobs/" in url.lower() and (
                    "did you finish applying" in body_lower
                    or any("apply on company" in h.lower() or ":yes" in h.lower() for h in history)
                ):
                    return (
                        ApplyResult(status="manual", notes="External site application requires completion on company page"),
                        discovered_email,
                    )
                if not live:
                    return (
                        ApplyResult(
                            status="manual",
                            notes="AI browser agent reported 'applied' during a dry run; this run submitted nothing (check by hand)",
                        ),
                        discovered_email,
                    )
                text_proof = acted and _submission_proof(
                    body_lower, prior_text, strong_only=False, page_changed=page_key != click_key,
                    # A page that could not be read has not lost its form: no proof from that.
                    fields_now=_page_has_form_fields(elements) if elements_known else True,
                    fields_at_click=fields_at_click,
                )
                clicked_handoff = _clicked_handoff(history)
                handoff = clicked_handoff or bool(_HANDOFF_RE.search(decision.reason or ""))
                # A job board marks "Applied" as soon as its company-site button is clicked, so while
                # still on the board neither its badge nor its wording proves the company form was sent.
                if handoff and (not text_proof or (clicked_handoff and _on_job_board(url))):
                    return (
                        ApplyResult(status="manual", notes="External site application requires completion on company page"),
                        discovered_email,
                    )
                badge_proof = acted and not handoff and not baseline_marked and _site_marks_applied(page, body_lower)
                if not (text_proof or badge_proof):
                    return (
                        ApplyResult(
                            status="manual",
                            notes="AI browser agent reported success but the page shows no confirmation (check by hand)",
                        ),
                        discovered_email,
                    )
                return ApplyResult(status="applied", notes=decision.reason or "Submitted by AI browser agent"), discovered_email
            if decision.action == "done_dry_run":
                return ApplyResult(status="dry_run_ok", notes=decision.reason or "AI browser agent dry-run complete"), discovered_email
            if decision.action == "closed_job":
                return ApplyResult(status="failed", notes=decision.reason or "Job closed/expired"), discovered_email
            if decision.action == "need_human" and _LOGIN_WORDS_RE.search(
                f"{decision.reason or ''} {decision.missing_question or ''}"
            ):
                # Not a question you can answer for the agent: it must not log in for you.
                return (
                    ApplyResult(status="manual", notes=f"External site requires login/account creation: {url}"),
                    discovered_email,
                )
            if decision.action == "need_human":
                return (
                    ApplyResult(
                        status="manual",
                        notes=decision.reason or "AI browser agent needs human input",
                        missing_question=decision.missing_question or decision.reason,
                    ),
                    discovered_email,
                )

            if self._submit_sent and decision.action in ("click", "fill", "select", "upload_file", "need_human"):
                # Submit may have gone through: never click it again. apply_on_page files this as NOT verified.
                return ApplyResult(status="manual", notes="No confirmation after Submit"), discovered_email

            if decision.action == "scroll":
                delta = -500 if decision.value.lower() == "up" else 600
                page.mouse.wheel(0, delta)
                history.append(f"scroll:{decision.value or 'down'}")
                time.sleep(0.8)
                continue

            if decision.action == "wait":
                history.append("wait")
                time.sleep(2.0)
                continue

            if decision.element_id is None:
                history.append(f"noop:{decision.action}")
                continue

            target = page.locator(f'[data-jp-idx="{decision.element_id}"]').first
            elem_meta = next((e for e in elements if e.get("idx") == decision.element_id), {})
            if not elem_meta:
                # Not in the list read on this step (the read failed, or the number is from an
                # earlier page). Its label is unknown, so no safety guard below could judge it.
                history.append(f"noop:{decision.action}[{decision.element_id}] is not on the page as read now")
                continue
            if live and decision.action == "click" and not text_known:
                # What the page said before a click is the baseline for proof afterwards. Without
                # it, wording that was there all along would look like a new confirmation.
                history.append(f"noop:click[{decision.element_id}] skipped, the page text could not be read; wait and look again")
                continue
            elem_label = str(elem_meta.get("label") or "")
            ctl = _control_text(elem_meta)

            # Never sign in, sign up or type a password, whatever the model asks for.
            on_account_form = any(str(e.get("type") or "").lower() == "password" for e in elements)
            is_commit = str(elem_meta.get("type") or "").lower() == "submit" or bool(
                _FINAL_SUBMIT_RE.search(ctl) or _FORM_COMMIT_RE.search(ctl)
            )
            if (decision.action == "click" and (_ACCOUNT_ACTION_RE.search(ctl) or (on_account_form and is_commit))) or (
                decision.action in ("fill", "select", "upload_file")
                and (on_account_form or str(elem_meta.get("type") or "").lower() == "password")
            ):
                return (
                    ApplyResult(
                        status="manual",
                        notes=f"External site requires login/account creation (the agent never signs in or creates accounts): {url}",
                    ),
                    discovered_email,
                )

            if decision.action == "click" and "linkedin.com/jobs/" in url.lower() and "did you finish applying" in body_lower and elem_label.strip().lower().startswith("yes"):
                return (
                    ApplyResult(status="manual", notes="Blocked false 'Did you finish applying? -> Yes' confirmation on LinkedIn"),
                    discovered_email,
                )

            filled_any = any(h.startswith(("fill[", "select[", "upload[")) for h in history)
            is_final = bool(
                _FINAL_SUBMIT_RE.search(ctl)
                or _is_one_click_apply(url, ctl)
                or _is_final_form_button(ctl, elements, reviewing=filled_any or "review your application" in body_lower)
            )
            if decision.action == "click" and not live and is_final:
                return (
                    ApplyResult(
                        status="dry_run_ok",
                        notes=f"AI browser agent dry-run: stopped before clicking '{ctl or elem_label}'",
                    ),
                    discovered_email,
                )

            unsupported = ""
            kind = str(elem_meta.get("type") or "").lower()
            first = (_label_parts(elem_label) or [""])[0].lower()
            try:
                if decision.action in ("fill", "select") and kind not in ("radio", "checkbox"):
                    unsupported = self._unsupported_value(elem_meta, decision.value, job, tailored.cover_note)
                elif decision.action == "click" and (kind in ("radio", "checkbox") or first in ("yes", "no")):
                    unsupported = self._unsupported_choice(elem_meta, elements, job)
            except ManualRequiredError as exc:
                return ApplyResult(status="manual", notes=f"{exc.reason}: {url}"), discovered_email
            if unsupported:
                return (
                    ApplyResult(status="manual", notes="This question needs your own answer", missing_question=unsupported),
                    discovered_email,
                )

            final_click = decision.action == "click" and is_final
            try:
                if decision.action == "fill":
                    target.scroll_into_view_if_needed(timeout=3000)
                    target.fill(decision.value, timeout=5000)
                    history.append(f"fill[{decision.element_id}]={decision.value[:20]}")
                elif decision.action == "select":
                    target.scroll_into_view_if_needed(timeout=3000)
                    try:
                        target.select_option(label=decision.value, timeout=4000)
                    except Exception:
                        target.select_option(value=decision.value, timeout=4000)
                    history.append(f"select[{decision.element_id}]={decision.value[:20]}")
                elif decision.action == "upload_file" and f"upload[{decision.element_id}]" in history:
                    # A file field often looks unchanged after an upload; asking again never helps.
                    history.append(
                        f"noop: the resume is already attached to [{decision.element_id}]; "
                        "do not upload again, fill the next field or press Next or Submit"
                    )
                elif decision.action == "upload_file":
                    target.set_input_files(str(resume_path), timeout=8000)
                    history.append(f"upload[{decision.element_id}]")
                elif decision.action == "click":
                    target.scroll_into_view_if_needed(timeout=3000)
                    tabs_before = _open_tabs(page)
                    target.click(timeout=5000)
                    if live and final_click:
                        self._submit_sent = True
                    history.append(f"click[{decision.element_id}]:{elem_label[:25]}")
                    acted = True
                    prior_text += "\n" + body_lower
                    click_key = page_key
                    fields_at_click = _page_has_form_fields(elements)
                    time.sleep(1.5)
                    new_tabs = [t for t in _open_tabs(page) if t not in tabs_before]
                    if new_tabs:
                        # The click opened a new tab: the application continues there.
                        page = new_tabs[-1]
                        self._popups.extend(new_tabs)
                        try:
                            page.wait_for_load_state("domcontentloaded", timeout=10000)
                        except Exception:
                            pass
                        history.append("switched to the new tab")
            except CaptchaOrBlockError:
                raise
            except Exception as exc:
                if decision.action == "click" and action_may_have_landed(exc):
                    # Treat it as clicked: the page that follows must be able to count as its
                    # result, and the model must look before it clicks the same thing again.
                    acted = True
                    prior_text += "\n" + body_lower
                    click_key = page_key
                    fields_at_click = _page_has_form_fields(elements)
                    if live and is_final:
                        self._submit_unanswered = True  # see apply_on_page: never ends as a plain failure
                    history.append(
                        f"click[{decision.element_id}]:{elem_label[:25]} got no answer from the browser and may have "
                        "gone through; read the page before clicking it again"
                    )
                    time.sleep(1.5)
                else:
                    history.append(f"err[{decision.element_id}]:{str(exc)[:40]}")
                logger.debug("AI browser agent action error on step %d: %s", step, exc)

        return (
            ApplyResult(
                status="manual",
                notes=f"AI browser agent reached max steps ({self.max_steps}) without confirmation",
            ),
            discovered_email,
        )
