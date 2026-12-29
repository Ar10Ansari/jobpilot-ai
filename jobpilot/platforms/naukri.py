"""Naukri discovery (experience=0), Apply flow, profile reader/updater, and weekly refresh."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator
from urllib.parse import quote_plus

from jobpilot.browse_bridge import action_may_have_landed
from jobpilot.config import get_exclude_terms
from jobpilot.forms import FormAnswerer, ManualRequiredError
from jobpilot.gemini_client import ExcludedTermError, find_excluded_terms
from jobpilot.logger import get_logger
from jobpilot.matcher import (
    _max_review_years,
    extract_url_min_years,
    find_excluded_title_term,
    get_exclude_title_terms,
)
from jobpilot.platforms.base import (
    ApplyResult,
    DiscoveryBudget,
    JobPosting,
    PlatformAdapter,
    css_quote,
    is_grounded_resume_skill,
    ordered_resume_skills,
    skills_match,
)
from jobpilot.platforms.external_apply import apply_on_external_site
from jobpilot.platforms.internshala import (
    limit_after_click,
    limit_result,
    require_no_captcha,
    stopped_before_submit,
)
from jobpilot.platforms.submission import confirm_submission, submission_markers, unverified
from jobpilot.profile_facts import education_years, project_key, short_institution
from jobpilot.safety import CaptchaOrBlockError, check_page_safety, is_lost_tab_error
from jobpilot.tailor import TailoredContent, extract_recruiter_email
from jobpilot.tracker import compute_url_hash

logger = get_logger("platforms.naukri")


_REMOTE_WORDS = {"remote", "work from home", "wfh"}
_WORLDWIDE_WORDS = {"worldwide", "global", "anywhere"}


def build_naukri_search_url(role: str, location: str, experience: int = 0, page_num: int = 1) -> str:
    """Build a Naukri job search URL explicitly filtering experience=0 with optional page pagination.

    "Remote" is a filter on Naukri (wfhType=2, work from home), not a place: searched as a place
    it returned office jobs from all over India.
    """
    role_slug = re.sub(r"[^a-z0-9]+", "-", role.lower()).strip("-")
    page_suffix = f"-{page_num}" if page_num > 1 else ""
    if location.strip().lower() in _REMOTE_WORDS:
        url = (
            f"https://www.naukri.com/{role_slug}-jobs{page_suffix}"
            f"?k={quote_plus(role)}&experience={int(experience)}&wfhType=2"
        )
    else:
        loc_slug = re.sub(r"[^a-z0-9]+", "-", location.lower()).strip("-")
        url = (
            f"https://www.naukri.com/{role_slug}-jobs-in-{loc_slug}{page_suffix}"
            f"?k={quote_plus(role)}&l={quote_plus(location)}&experience={int(experience)}"
        )
    if page_num > 1:
        url += f"&pageNo={int(page_num)}"
    return url


# Words our own notes use when a job was handed off to a company site and not finished there.
_HANDOFF_NOTE_TOKENS = (
    "external site", "external application", "company page", "company site", "company website", "dry run filled",
)
_URL_IN_NOTES_RE = re.compile(r"https?://[^\s)\"']+")


def _company_url_from_notes(notes: str) -> str:
    """The company-site address an earlier attempt reached, as recorded in the job's notes."""
    for url in reversed(_URL_IN_NOTES_RE.findall(notes or "")):
        if "naukri.com" not in url.lower():
            return url.rstrip(".,;")
    return ""


def _history_text(job: dict[str, Any]) -> str:
    """What earlier attempts at this job recorded: the current notes and the first failure."""
    return " ".join(str(job.get(key) or "") for key in ("first_failure", "notes"))


def _company_site_history(job: dict[str, Any]) -> bool:
    """Did an earlier attempt click "Apply on company site"?"""
    history = _history_text(job).lower()
    return (
        str(job.get("apply_type") or "") == "external"
        or bool(str(job.get("company_url") or "").strip())
        or any(tok in history for tok in _HANDOFF_NOTE_TOKENS)
    )


# Submit may already have gone through on an earlier attempt.
_UNCONFIRMED_RE = re.compile(r"\bnot verified\b|\bconfirmation (?:text )?not detected\b", re.I)
# The notes a job gets when it goes back in the queue. The job row handed to us may have been read
# before this attempt was counted, so attempts=1 alone does not prove this is the first one.
_REQUEUED_RE = re.compile(r"\bauto-?requeued\b|\bre-?queued\b|\bauto-retry\b|\bapply error\b", re.I)


def _tried_before(job: dict[str, Any]) -> bool:
    return (
        int(job.get("attempts") or 0) > 1
        or bool(str(job.get("first_failure") or "").strip())
        or bool(_REQUEUED_RE.search(str(job.get("notes") or "")))
        or bool(job.get("_naukri_apply_clicked"))
    )


def _known_company_url(job: dict[str, Any]) -> str:
    saved = str(job.get("company_url") or "").strip()
    if saved.lower().startswith(("http://", "https://")) and "naukri.com" not in saved.lower():
        return saved
    return _company_url_from_notes(_history_text(job))


class _UrlTrigger:
    """Stands in for the company-site button once Naukri has replaced it with the 'Applied' badge."""

    def __init__(self, page: Any, url: str) -> None:
        self._page, self._url = page, url

    def get_attribute(self, name: str) -> str | None:
        return self._url if name == "href" else None

    def click(self, **_kwargs: Any) -> None:
        self._page.goto(self._url, wait_until="domcontentloaded")


def _it_skill_years(answers: dict[str, Any] | None) -> dict[str, tuple[int, str]]:
    """experience.skill_years from answers.yaml as {skill: (years, last used year or "")}.

    An entry is a whole number of years, or {years: N, last_used: YYYY}. Anything else is skipped with a warning.
    """
    listed = ((answers or {}).get("experience") or {}).get("skill_years")
    out: dict[str, tuple[int, str]] = {}
    if listed and not isinstance(listed, dict):
        logger.warning("experience.skill_years is skipped: it must map each skill to its years")
    for name, entry in (listed.items() if isinstance(listed, dict) else []):
        item = entry if isinstance(entry, dict) else {"years": entry}
        years = str(item.get("years", "")).strip()
        last_used = str(item.get("last_used") or "").strip()
        if str(name).strip() and years.isdigit() and int(years) > 0:
            out[str(name).strip()] = (int(years), last_used if re.fullmatch(r"(?:19|20)\d\d", last_used) else "")
        else:
            logger.warning("experience.skill_years: skipped %r (%r): years must be a whole number above 0", name, entry)
    return out


# Naukri's own mark on a job this account applied to.
_APPLIED_BADGE = '#already-applied, .already-applied, span:text-is("Applied")'

# The chat that asks the recruiter's questions after Apply. Its live markup was never captured, so
# every part is looked for in several ways and nothing found means stop, not guess.
_CHAT_DRAWER = '.chatbot_Drawer, div[class*="chatbot"]'
_CHAT_MESSAGES = '.botItem .botMsg, [class*="botMsg"]'
_CHAT_OPTIONS = (
    'button.chip, .chatbot_Chip, .chipItem, .ssrc__radio-btn label, .ssrc__label, label:has(input[type="radio"]), '
    '[role="option"], [role="radio"]'
)
_CHAT_BOXES = (
    'input[type="text"], input[type="number"], input[type="tel"], input[type="email"], input[type="url"], '
    'input:not([type]), textarea, [contenteditable="true"], [contenteditable=""], [contenteditable="plaintext-only"]',
    '[role="textbox"], .textArea',  # only when nothing above shows: these can be wrappers
)
_CHAT_SEND = (
    'button:has-text("Save"), button:has-text("Send"), button:has-text("Submit")',
    ".sendMsg",
    'div[class*="send"]',
)
_CHAT_FINISHED_RE = re.compile(r"\bthank(?:s| you) for (?:your|the|all your) (?:responses?|answers?)\b", re.I)
# "Hi, thank you for showing interest. Kindly answer the recruiter's questions": a greeting, not a question.
_CHAT_GREETING_RE = re.compile(
    r"\bthank(?:s| you) for (?:showing |your )?interest\b|\b(?:kindly|please) answer (?:all )?(?:the|these|a few|our)\b",
    re.I,
)
_CHAT_MAX_QUESTIONS = 15
_NO_ANSWER = "no answer to give"
_CHAT_POLLS = 10  # x _CHAT_POLL_SECONDS: about 5 seconds for a question, its options or its box
_CHAT_POLL_SECONDS = 0.5
# An option above the newest question belongs to an earlier one still shown in the chat.
_CHAT_IS_OLD_JS = """(el, sel) => {
  const root = el.closest('.chatbot_Drawer') || document;
  const last = Array.from(root.querySelectorAll(sel)).pop();
  return !!last && !!(el.compareDocumentPosition(last) & Node.DOCUMENT_POSITION_FOLLOWING);
}"""
_CHAT_DISABLED_JS = """el => !!el.closest('[disabled], [aria-disabled="true"], .disabled')"""
# Names of the parts only, never their text: what is needed to write the right selector later.
_CHAT_OUTLINE_JS = """el => Array.from(el.querySelectorAll('*')).slice(-60).map(e =>
  e.tagName.toLowerCase() + (typeof e.className === 'string' && e.className ? '.' + e.className.trim().split(/\\s+/).join('.') : '')
  + ['type', 'role', 'contenteditable'].filter(a => e.hasAttribute(a)).map(a => `[${a}=${e.getAttribute(a)}]`).join('')
).join(' ')"""


@dataclass
class _ChatPrompt:
    """What the chat shows now: a new question with a way to answer it, or that it is over."""

    question: str = ""
    options: list[tuple[str, Any]] = field(default_factory=list)
    box: Any = None
    over: bool = False


def _shown(loc: Any) -> list[Any]:
    """The visible elements of a locator (the first 30 at most)."""
    count = loc.count()
    if not isinstance(count, int):
        return [loc.first]  # a stand-in page in the tests that only describes one element
    elements = (loc.nth(i) for i in range(min(count, 30)))
    return [el for el in elements if el.is_visible(timeout=300) is not False]


def _squash(text: Any) -> str:
    return " ".join(str(text or "").replace("\u200b", "").split())


def _naukri_cv_note(result: ApplyResult) -> ApplyResult:
    """Naukri's own Apply sends the CV stored on the profile, never the one tailored for the job."""
    sent = "" if result.status == "applied" else "If it went through, "
    result.notes = f"{result.notes.rstrip('. ')}. {sent}CV sent: the one on your Naukri profile"
    return result


class NaukriAdapter(PlatformAdapter):
    platform = "naukri"

    def _ensure_logged_in(self, page: Any) -> None:
        url = (page.url or "").lower()
        if "/nlogin" in url:
            raise RuntimeError("Naukri session is not logged in. Sign in inside Chrome (`python main.py chrome`).")

    def discover(
        self,
        page: Any,
        roles: list[str],
        locations: list[str],
        max_jobs_per_query: int,
        config: dict[str, Any],
    ) -> list[JobPosting]:
        return list(self.iter_discover(page, roles, locations, max_jobs_per_query, config))

    def iter_discover(
        self,
        page: Any,
        roles: list[str],
        locations: list[str],
        max_jobs_per_query: int,
        config: dict[str, Any],
    ) -> Iterator[JobPosting]:
        plat_cfg = (config.get("platforms") or {}).get("naukri") or {}
        exp = int(plat_cfg.get("experience", 0))
        exclude_title_terms = get_exclude_title_terms(config)
        max_pages = max(1, int((config.get("search") or {}).get("max_pages_per_query", 1)))
        known_hashes = set(config.get("_known_url_hashes") or ())
        budget = DiscoveryBudget.of(config)
        max_years = _max_review_years(config)
        # Naukri lists jobs in India: as a place, "Worldwide" only brings unrelated ones.
        places = [loc for loc in locations if loc.strip().lower() not in _WORLDWIDE_WORDS]

        seen_urls: set[str] = set()
        exhausted: set[tuple[str, str]] = set()  # searches whose later pages are not worth opening

        for page_num, role, location in budget.searches(roles, places, max_pages):
            if (role, location) in exhausted:
                continue
            search_url = build_naukri_search_url(role, location, experience=exp, page_num=page_num)
            logger.info("Naukri search (p%d): %s | %s -> %s", page_num, role, location, search_url)
            page.goto(search_url, wait_until="domcontentloaded")
            time.sleep(2.5)
            check_page_safety(page, self.platform)

            matching, candidate_links = self._read_search_cards(
                page, budget, exclude_title_terms, known_hashes, seen_urls, max_jobs_per_query
            )
            if matching == 0:
                exhausted.add((role, location))
            logger.info("Naukri found %d new links for %s / %s (p%d)", len(candidate_links), role, location, page_num)
            for job_url, card_title in candidate_links:
                if budget.done:
                    break
                try:
                    posting = self._read_posting(page, job_url, card_title, location, exclude_title_terms)
                except CaptchaOrBlockError:
                    raise
                except Exception as exc:
                    if is_lost_tab_error(exc):
                        raise
                    budget.opened += 1
                    logger.warning("Failed reading Naukri job %s: %s", job_url, exc)
                    continue
                if posting is None:
                    budget.opened += 1
                    continue
                if (extract_url_min_years(job_url) or 0) > max_years:
                    # Naukri often gives the experience range in the address only, which the budget does not
                    # see. The posting is still passed on, so that its skip is saved.
                    budget.opened += 1
                else:
                    budget.count(posting.title, posting.description, posting.location, posting.company)
                yield posting

    def _read_search_cards(
        self,
        page: Any,
        budget: DiscoveryBudget,
        exclude_title_terms: list[str],
        known_hashes: set[str],
        seen_urls: set[str],
        limit: int,
    ) -> tuple[int, list[tuple[str, str]]]:
        """(how many cards have a fitting title, the new ones to open). Known jobs count as fitting."""
        anchors = page.locator('a.title, a[href*="job-listings-"]')
        matching = 0
        links: list[tuple[str, str]] = []
        for idx in range(min(anchors.count(), limit * 3)):
            el = anchors.nth(idx)
            href = (el.get_attribute("href") or "").split("?")[0]
            title = (el.inner_text() or "").strip()
            if not title or not href or "naukri.com" not in href:
                continue  # no title: the company logo, which links to the same job
            excl = find_excluded_title_term(title, exclude_title_terms)
            if excl or not budget.title_ok(title):
                logger.info("Naukri discovery skipped (role_not_target, matched %r): %s", excl or "title check", title)
                continue
            matching += 1
            if href in seen_urls or compute_url_hash(href) in known_hashes:
                continue
            seen_urls.add(href)
            links.append((href, title))
            if len(links) >= limit:
                break
        return matching, links

    def _read_posting(
        self, page: Any, job_url: str, card_title: str, location: str, exclude_title_terms: list[str]
    ) -> JobPosting | None:
        """Open one job and read it; None when its full title is not a target role."""
        page.goto(job_url, wait_until="domcontentloaded")
        time.sleep(1.5)
        check_page_safety(page, self.platform)

        title = self._first_text(page, ["h1.styles_jd-header-title__rZwM1", "h1"]) or card_title
        excl_full = find_excluded_title_term(title, exclude_title_terms)
        if excl_full:
            logger.info("Naukri discovery skipped (role_not_target, matched %r): %s", excl_full, title)
            return None
        company = self._first_text(
            page, [".styles_jd-header-comp-name__MvqAI a", ".jd-header-comp-name a", "a[title*='Jobs']"]
        )
        loc_text = self._first_text(page, [".styles_jhc__loc___Du2H", ".location"]) or location
        description = self._first_text(page, ["section.styles_job-desc-container__txpYf", ".job-desc", "main"])
        recruiter_block = self._first_text(
            page, [".styles_recruiter-details__aBc12", ".recruiter-details", ".contact-details"]
        )
        return JobPosting(
            platform=self.platform,
            url=job_url,
            title=title.strip(),
            company=company.strip(),
            location=loc_text.strip()[:120],
            description=description.strip(),
            recruiter_email=extract_recruiter_email(description, recruiter_block),
        )

    def _first_text(self, page: Any, selectors: list[str]) -> str:
        for sel in selectors:
            try:
                loc = page.locator(sel).first
                if loc.count() > 0:
                    txt = loc.inner_text(timeout=2000).strip()
                    if txt:
                        return txt
            except Exception as exc:
                if is_lost_tab_error(exc):
                    raise  # not an empty page: nothing more can be read here
                continue
        return ""

    def apply(
        self,
        page: Any,
        job: dict[str, Any],
        tailored: TailoredContent,
        form_answerer: FormAnswerer,
        resume_path: Path,
        live: bool = False,
    ) -> ApplyResult:
        job.pop("_cv_sent", None)
        if _UNCONFIRMED_RE.search(_history_text(job)):
            # Naukri cannot tell us whether that went through: its badge also follows a mere click.
            return ApplyResult(
                status="manual",
                handoff=False,
                company_url=_known_company_url(job),
                notes="NOT verified: an earlier attempt may already have sent this application. "
                "Check the company site or your email before applying again.",
            )
        page.goto(job["url"], wait_until="domcontentloaded")
        try:
            page.wait_for_selector(
                '#company-site-button, #apply-button, #already-applied, .already-applied, '
                'button:has-text("Apply on company site"), a:has-text("Apply on company site"), button:has-text("Apply")',
                timeout=7000,
            )
        except Exception:
            time.sleep(2.0)
        check_page_safety(page, self.platform)
        self._ensure_logged_in(page)

        company_site_btn = page.locator(
            '#company-site-button, button:has-text("Apply on company site"), a:has-text("Apply on company site")'
        ).first
        if company_site_btn.count() > 0 and company_site_btn.is_visible(timeout=1500):
            return self._apply_on_company_site(
                page, company_site_btn, job, tailored, form_answerer, resume_path, live
            )

        already_applied = page.locator(_APPLIED_BADGE).first
        if already_applied.count() > 0 and already_applied.is_visible(timeout=500):
            # Naukri shows this badge as soon as its "Apply on company site" button is clicked, so it
            # only proves an application when no earlier attempt of ours could have caused it.
            if _company_site_history(job):
                company_url = _known_company_url(job)
                if company_url:
                    # Go back to the company form the earlier attempt reached and carry on there.
                    return self._apply_on_company_site(
                        page, _UrlTrigger(page, company_url), job, tailored, form_answerer, resume_path, live
                    )
                return ApplyResult(
                    status="manual",
                    handoff=False,
                    notes="Naukri shows 'Applied' only because its company-site button was clicked earlier; "
                    "the application on the company site was not completed (finish it there)",
                )
            if _tried_before(job):
                return ApplyResult(
                    status="manual",
                    handoff=False,
                    notes="NOT verified: Naukri shows 'Applied', but an earlier attempt may have caused that without "
                    "finishing (its company-site button sets the same mark). Check your email or the company site "
                    "before applying again.",
                )
            return ApplyResult(status="skipped", notes="Already applied on Naukri")

        apply_btn = page.locator('#apply-button, button:has-text("Apply")').first
        if apply_btn.count() == 0 or not apply_btn.is_visible(timeout=3000):
            return ApplyResult(status="manual", notes="Naukri Apply button not found")

        if not live:
            return ApplyResult(
                status="dry_run_ok",
                notes="Dry run verified Naukri Apply button and session without submitting "
                "(a live run sends the CV on your Naukri profile)",
            )

        # Without questions this one click is the whole application, so the last check comes before it.
        before = submission_markers(page, job, _APPLIED_BADGE)
        require_no_captcha(page, self.platform)
        job["_cv_sent"] = {"kind": "site_profile", "name": ""}
        stopped = limit_result(page, "Naukri") or stopped_before_submit(job)
        if stopped is not None:
            return stopped
        job["_naukri_apply_clicked"] = True  # a second try on this same job must not trust the badge
        try:
            apply_btn.click()
        except Exception as exc:
            if not action_may_have_landed(exc):
                raise  # the click never started, so nothing was sent
            logger.warning("Naukri: the browser gave no answer to the Apply click; reading the page")

        stopped = self._answer_chat(page, job, form_answerer, before)
        if stopped is None and not submission_markers(page, job, _APPLIED_BADGE) - before:
            stopped = self._limit_reached(page)
        if stopped is not None:
            return stopped
        return _naukri_cv_note(confirm_submission(page, job, before, label="Naukri Apply", badge=_APPLIED_BADGE))

    def _apply_on_company_site(
        self,
        page: Any,
        trigger: Any,
        job: dict[str, Any],
        tailored: TailoredContent,
        form_answerer: FormAnswerer,
        resume_path: Path,
        live: bool,
    ) -> ApplyResult:
        """Continue on the employer's site, and keep its address whatever happens there.

        The click turns Naukri's button into the 'Applied' badge, so the link cannot be found on
        Naukri again. The job row is marked first: a second try in this run gets the same row.
        """
        known = _known_company_url(job)
        job["apply_type"] = "external"
        result = apply_on_external_site(page, trigger, job, tailored, form_answerer, resume_path, live=live)
        reached = getattr(result, "company_url", "")
        reached = reached if isinstance(reached, str) and reached else ""
        notes = getattr(result, "notes", "")
        url = reached or _company_url_from_notes(notes if isinstance(notes, str) else "") or known
        if url:
            result.company_url = job["company_url"] = url
        return result

    def _limit_reached(self, page: Any) -> ApplyResult | None:
        limited = limit_after_click(page, "Naukri Apply")
        return _naukri_cv_note(limited) if limited is not None else None

    # --- The chat with the recruiter's questions ---

    def _answer_chat(
        self, page: Any, job: dict[str, Any], form_answerer: FormAnswerer, before: set[str]
    ) -> ApplyResult | None:
        """Answer the questions Naukri asks after Apply. None: the chat is over, look for the confirmation.

        The last answer sends the application, and nothing marks which one is the last. So once an
        answer was given, the job only goes back to the user as unfinished when a new question shows.
        Until a question was seen, the click on Apply may have been the whole application.
        """
        previous, answered, asked = "", False, False
        try:
            time.sleep(2.0)
            check_page_safety(page, self.platform)
            limited = None if submission_markers(page, job, _APPLIED_BADGE) - before else self._limit_reached(page)
            if limited is not None:  # read now: such a message can fade within seconds
                return limited
            drawer = page.locator(_CHAT_DRAWER).first
            if not self._chat_opened(page, job, drawer, before):
                return None
            for _ in range(_CHAT_MAX_QUESTIONS):
                prompt = self._await_chat_prompt(page, job, drawer, before, previous)
                if prompt.over:
                    return None
                if not prompt.question:
                    if answered:
                        return None  # no further question came: the application may have been sent
                    self._log_chat_outline(drawer, job)
                    self._close_chat(drawer)
                    return ApplyResult(status="manual", handoff=False, notes="Naukri chat: the question could not be read")
                asked = True
                if not prompt.options and prompt.box is None:
                    self._log_chat_outline(drawer, job)
                    if answered and "?" not in prompt.question:
                        return None  # may be a closing line in words we do not know, with the application sent
                    return self._stop_chat(drawer, "no answer box found", prompt.question)
                if prompt.options:
                    chosen = self._chat_choice(prompt, form_answerer, job)
                    require_no_captcha(page, self.platform)  # any answer may be the one that sends
                    answered = True  # set before the click: a click whose answer is lost may have landed
                    self._click_option(page, drawer, chosen, prompt.question)
                else:
                    problem = self._type_answer(page, prompt, form_answerer, job)
                    send = None if problem else self._chat_send_button(drawer)
                    if problem or send is None:
                        why = problem or "no active Send button found"
                        return self._stop_chat(drawer, why, prompt.question, no_answer=problem == _NO_ANSWER)
                    require_no_captcha(page, self.platform)
                    answered = True
                    send.click()
                previous = prompt.question
                time.sleep(_CHAT_POLL_SECONDS)
                check_page_safety(page, self.platform)
            prompt = self._await_chat_prompt(page, job, drawer, before, previous)
            if prompt.over or not prompt.question:
                return None
            return self._stop_chat(drawer, f"still asking after {_CHAT_MAX_QUESTIONS} answers", prompt.question)
        except ManualRequiredError as exc:
            self._close_chat(drawer)
            return ApplyResult(status="manual", notes=str(exc), missing_question=exc.question)
        except CaptchaOrBlockError as exc:
            return _naukri_cv_note(unverified("Naukri Apply", f"the site then showed a safety check ({exc.reason})"))
        except Exception as exc:
            if not asked:
                logger.warning("Naukri page not read after the click on Apply: %s", exc)
                return _naukri_cv_note(unverified("Naukri Apply", "the page could not be read after the click"))
            if not answered:
                raise  # a question is open, so nothing was sent; the engine knows a lost tab from a failed click
            logger.warning("Naukri chat stopped after an answer was given: %s", exc)
            return _naukri_cv_note(unverified("Naukri Apply", "the chat stopped answering after an answer was given"))

    def _chat_opened(self, page: Any, job: dict[str, Any], drawer: Any, before: set[str]) -> bool:
        """Wait a little for the chat: leaving the page while it opens would lose the application."""
        for attempt in range(6):
            if drawer.count() > 0 and drawer.is_visible(timeout=500):
                return True
            if submission_markers(page, job, _APPLIED_BADGE) - before:
                return False
            if attempt < 5:
                time.sleep(_CHAT_POLL_SECONDS)
        return False

    def _chat_over(self, page: Any, job: dict[str, Any], drawer: Any, before: set[str]) -> bool:
        if drawer.count() == 0 or not drawer.is_visible(timeout=500):
            return True
        # The chat window can stay open with "successfully applied" in it.
        return bool(submission_markers(page, job, _APPLIED_BADGE) - before)

    def _await_chat_prompt(
        self, page: Any, job: dict[str, Any], drawer: Any, before: set[str], previous: str
    ) -> _ChatPrompt:
        """Wait up to about 5 seconds for a new question and the options or box to answer it with.

        Options must show twice and a box three times in a row for the same question: the box is
        often there before the options, and the last question's options can outlive it for a moment.
        """
        prompt, steady, last_seen = _ChatPrompt(), 0, None
        for _ in range(_CHAT_POLLS):
            if self._chat_over(page, job, drawer, before):
                return _ChatPrompt(over=True)
            question = self._chat_question(drawer)
            if _CHAT_FINISHED_RE.search(question):
                return _ChatPrompt(question=question, over=True)
            greeting = bool(_CHAT_GREETING_RE.search(question)) and "?" not in question
            if question and question != previous and not greeting:
                options = self._chat_options(drawer)
                box = None if options else self._chat_box(drawer)
                prompt = _ChatPrompt(question=question, options=options, box=box)
                seen = (question, tuple(text for text, _ in options), prompt.box is not None)
                steady = steady + 1 if seen == last_seen else 1
                last_seen = seen
                if (options and steady >= 2) or (prompt.box is not None and steady >= 3):
                    return prompt
            time.sleep(_CHAT_POLL_SECONDS)
        return prompt

    def _chat_question(self, drawer: Any) -> str:
        message = drawer.locator(_CHAT_MESSAGES).last
        return _squash(message.inner_text(timeout=1000))[:500] if message.count() > 0 else ""

    def _chat_options(self, drawer: Any) -> list[tuple[str, Any]]:
        """The answers offered for the newest question, as (text, element)."""
        found = _shown(drawer.locator(_CHAT_OPTIONS)) or _shown(drawer.locator('input[type="radio"]'))
        options: list[tuple[str, Any]] = []
        for el in found:
            if el.evaluate(_CHAT_IS_OLD_JS, _CHAT_MESSAGES) is True:
                continue
            text = self._option_text(drawer, el)
            if text and text.lower() not in {seen.lower() for seen, _ in options}:
                options.append((text, el))
        return options

    def _option_text(self, drawer: Any, el: Any) -> str:
        text = _squash(el.inner_text())
        if text:
            return text
        label = self._label_for(drawer, el)
        return (_squash(label.inner_text()) if label is not None else "") or _squash(
            el.get_attribute("value") or el.get_attribute("id")
        )

    def _label_for(self, drawer: Any, el: Any) -> Any | None:
        el_id = el.get_attribute("id")
        if not isinstance(el_id, str) or not el_id.strip():
            return None
        label = drawer.locator(f"label[for={css_quote(el_id)}]").first
        return label if label.count() > 0 else None

    def _chat_box(self, drawer: Any) -> Any | None:
        """The one box to type in. Several at once (day, month, year) are not one answer: none."""
        for selector in _CHAT_BOXES:
            boxes = _shown(drawer.locator(selector))
            if boxes:
                return boxes[0] if len(boxes) == 1 else None
        return None

    def _chat_send_button(self, drawer: Any) -> Any | None:
        """The Send/Save control once it is active, or None. Naukri keeps it inactive while the box is empty."""
        for attempt in range(5):
            for selector in _CHAT_SEND:
                buttons = _shown(drawer.locator(selector))
                if buttons:
                    if buttons[0].evaluate(_CHAT_DISABLED_JS) is not True:
                        return buttons[0]
                    break
            if attempt < 4:
                time.sleep(_CHAT_POLL_SECONDS)
        return None

    def _chat_choice(self, prompt: _ChatPrompt, form_answerer: FormAnswerer, job: dict[str, Any]) -> Any:
        texts = [text for text, _ in prompt.options]
        # "Skip this question" is a way out, not an answer.
        real = [text for text in texts if not text.lower().startswith("skip")] or texts
        answer = _squash(form_answerer.answer_question(prompt.question, options=real, job_context=job)).lower()
        for text, el in prompt.options:
            if text.lower() == answer:
                return el
        raise ManualRequiredError(prompt.question, "Naukri chat: the saved answer is not one of the options")

    def _click_option(self, page: Any, drawer: Any, el: Any, question: str) -> None:
        try:
            el.click()
        except Exception as exc:
            if action_may_have_landed(exc):
                raise
            label = self._label_for(drawer, el)
            if label is not None:
                label.click()
            else:
                el.click(force=True)
        time.sleep(_CHAT_POLL_SECONDS)
        # A chip answers at once. If the next question is there already, its Save is not ours to click.
        if drawer.count() == 0 or self._chat_question(drawer) != question:
            return
        send = self._chat_send_button(drawer)
        if send is not None:
            require_no_captcha(page, self.platform)
            send.click()

    def _type_answer(
        self, page: Any, prompt: _ChatPrompt, form_answerer: FormAnswerer, job: dict[str, Any]
    ) -> str:
        """Type the answer with the keyboard, so Send becomes active. Returns what went wrong, else ""."""
        box = prompt.box
        extra = {"numeric_only": True} if box.get_attribute("type") == "number" else {}
        # One line: Enter would send half an answer.
        answer = _squash(form_answerer.answer_question(prompt.question, options=None, job_context=job, **extra))
        if not answer:
            return _NO_ANSWER
        box.click()
        if self._box_text(box):
            page.keyboard.press("Control+A")
            page.keyboard.press("Delete")
        page.keyboard.type(answer)
        if self._box_text(box) != answer:
            return "the typed answer did not appear in the box"
        return ""

    def _box_text(self, box: Any) -> str:
        return _squash(box.evaluate("el => 'value' in el ? el.value : el.innerText"))

    def _log_chat_outline(self, drawer: Any, job: dict[str, Any]) -> None:
        """Keep the names of the chat's parts in the log, so the right selector can be added."""
        try:
            outline = str(drawer.evaluate(_CHAT_OUTLINE_JS))[:3000]
            logger.warning("Naukri chat not understood for job #%s; its parts: %s", job.get("id"), outline)
        except Exception as exc:
            logger.debug("Chat outline not read: %s", exc)

    def _stop_chat(self, drawer: Any, why: str, question: str, no_answer: bool = False) -> ApplyResult:
        """Give the job to the user. The question counts as missing only when there is no answer to it.

        When the page would not take an answer, saving one changes nothing: as a missing question
        the job would be queued again on every run, and the user asked what is already answered.
        """
        self._close_chat(drawer)
        return ApplyResult(
            status="manual",
            handoff=False,
            notes=f"Naukri chat: {why} for: {question[:200]}",
            missing_question=question if no_answer else "",
        )

    def _close_chat(self, drawer: Any) -> None:
        try:
            close = drawer.locator('button[aria-label="Close"], [class*="cross"], [class*="close"]').first
            if close.count() > 0:
                close.click(timeout=2000)
        except Exception as exc:
            logger.debug("Naukri chat not closed: %s", exc)

    def _scroll_profile(self, page: Any) -> None:
        """Scroll through Naukri profile page so lazy/virtualized sections mount cleanly."""
        try:
            for y in range(0, 4800, 600):
                page.evaluate(f"window.scrollTo(0, {y})")
                time.sleep(0.15)
            page.evaluate("window.scrollTo(0, 0)")
            time.sleep(0.3)
        except Exception:
            pass

    def _close_modal(self, page: Any) -> None:
        for sel in (
            'div[role="dialog"] button:has-text("Cancel"):visible',
            '[class*="modal"] button:has-text("Cancel"):visible',
            'a.cancel:visible',
            'button:has-text("Cancel"):visible',
            '.crossLayer:visible',
        ):
            try:
                loc = page.locator(sel).last
                if loc.count() > 0 and loc.is_visible(timeout=400):
                    loc.click(timeout=2000)
                    time.sleep(0.4)
                    return
            except Exception:
                continue
        try:
            page.keyboard.press("Escape")
            time.sleep(0.3)
        except Exception:
            pass

    def _click_save(self, page: Any) -> None:
        save_btn = page.locator(
            'div[role="dialog"] button:has-text("Save"), [class*="modal"] button:has-text("Save"), button:has-text("Save"):visible'
        ).last
        save_btn.wait_for(state="visible", timeout=5000)
        save_btn.click()
        time.sleep(2.0)

    def _select_naukri_dropdown(self, page: Any, input_sel: str, desired_value: str) -> bool:
        try:
            inp = page.locator(input_sel).last
            if inp.count() == 0 or not inp.is_visible(timeout=800):
                return False
            inp.click(timeout=2500)
            time.sleep(0.4)
            opt = page.locator(
                f'li:text-is("{desired_value}"), a:text-is("{desired_value}"), div[role="option"]:has-text("{desired_value}"), li:has-text("{desired_value}")'
            ).first
            if opt.count() > 0 and opt.is_visible(timeout=800):
                opt.click(timeout=2500)
                time.sleep(0.3)
                return True
        except Exception:
            pass
        return False

    def _fill_naukri_suggester(self, page: Any, input_sel: str, value: str, exact: bool = False) -> bool:
        """Type `value` and take a suggestion. With `exact`, only one reading exactly that (any case)."""
        inp = page.locator(input_sel).last
        inp.wait_for(state="visible", timeout=5000)
        try:
            max_len = inp.get_attribute("maxlength")
            if max_len is not None and str(max_len).strip() == "0":
                return False
        except Exception:
            pass
        inp.fill(value)
        time.sleep(0.7)
        try:
            options = page.locator(
                'ul[class*="Sdrop"] li:visible, [id*="sugDrp"] li:visible, .sugDrp li:visible, ul.Sbtn li:visible, .sugCont li:visible, [class*="suggest"] li:visible, div[class*="dropDown"] li:visible'
            )
            if exact:
                for i in range(options.count()):
                    if (options.nth(i).inner_text(timeout=700) or "").strip().casefold() == value.strip().casefold():
                        options.nth(i).click(timeout=2000)
                        time.sleep(0.3)
                        return True
                return False
            opt = options.first
            if opt.count() > 0 and opt.is_visible(timeout=700):
                opt.click(timeout=2000)
                time.sleep(0.3)
                return True
        except Exception:
            if exact:
                return False
        try:
            cur_val = (inp.input_value() or "").strip()
            if cur_val and len(cur_val) < len(value.strip()) and value.strip().lower().startswith(cur_val.lower()):
                inp.fill("")
                return False
            inp.press("Enter")
            time.sleep(0.3)
            return True
        except Exception:
            return False

    def read_profile(self, page: Any) -> dict[str, Any]:
        """Read current Naukri profile sections across legacy and CSS-module React layouts."""
        page.goto("https://www.naukri.com/mnjuser/profile", wait_until="domcontentloaded")
        time.sleep(3.0)
        check_page_safety(page, self.platform)
        self._ensure_logged_in(page)
        self._scroll_profile(page)

        dom_data: dict[str, Any] = {}
        try:
            raw = page.evaluate(
                """() => {
                    const textOf = (el) => ((el && el.innerText) || '').trim();
                    const sectionByTitle = (title) => {
                        const headers = [...document.querySelectorAll('[class*="widgetTitle"], h1, h2, h3, span, div')]
                            .filter(h => textOf(h).toLowerCase() === title.toLowerCase());
                        for (const hdr of headers) {
                            if (hdr.closest('ul[class*="collection"], [class*="quickLink"]')) continue;
                            let cur = hdr.parentElement;
                            for (let i = 0; i < 5 && cur; i++) {
                                const txt = textOf(cur);
                                if (txt.length > title.length + 5 && !txt.includes('Quick links')) return txt;
                                cur = cur.parentElement;
                            }
                        }
                        return '';
                    };
                    const cleanBody = (document.body.innerText || '').trim();
                    return {
                        headline: textOf(document.querySelector('#lazyResumeHead .prefill, #lazyResumeHead')) || sectionByTitle('Resume headline'),
                        summary: textOf(document.querySelector('#lazyProfileSummary .prefill, #lazyProfileSummary')) || sectionByTitle('Profile summary'),
                        skills: textOf(document.querySelector('#lazyKeySkills')) || sectionByTitle('Key skills'),
                        it_skills: textOf(document.querySelector('#lazyITSkills')) || sectionByTitle('IT skills'),
                        employment: textOf(document.querySelector('#lazyEmployment')) || sectionByTitle('Employment'),
                        education: textOf(document.querySelector('#lazyEducation')) || sectionByTitle('Education'),
                        projects: textOf(document.querySelector('#lazyProject')) || sectionByTitle('Projects'),
                        certifications: textOf(document.querySelector('#lazyCertification, #lazyAccomplishment')) || sectionByTitle('Certification') || sectionByTitle('Accomplishments'),
                        desired_profile: textOf(document.querySelector('#lazyDesiredProfile')) || sectionByTitle('Career profile'),
                        page_text: cleanBody,
                    };
                }"""
            )
            if isinstance(raw, dict):
                dom_data = raw
        except Exception:
            dom_data = {}

        headline = str(dom_data.get("headline") or "").removeprefix("Resume headline").strip()
        summary = str(dom_data.get("summary") or "").removeprefix("Profile summary").strip()
        skills = str(dom_data.get("skills") or "") or self._first_text(page, ["#lazyKeySkills", ".key-skills"])
        it_skills = str(dom_data.get("it_skills") or "")
        employment = str(dom_data.get("employment") or "") or self._first_text(page, ["#lazyEmployment", ".employment"])
        education = str(dom_data.get("education") or "") or self._first_text(page, ["#lazyEducation", ".education"])
        projects = str(dom_data.get("projects") or "") or self._first_text(page, ["#lazyProject", ".projects"])
        certifications = str(dom_data.get("certifications") or "") or self._first_text(page, ["#lazyCertification", "#lazyAccomplishment"])
        desired_profile = str(dom_data.get("desired_profile") or "")
        main_text = str(dom_data.get("page_text") or "") or self._first_text(page, ["main", "body"])

        if main_text:
            body_text = main_text.split("Supported Formats:", 1)[-1]
            if (not headline or headline == "Key skills") and "Resume headline\n" in body_text:
                headline = body_text.split("Resume headline\n", 1)[1].splitlines()[0].strip()
            if (not skills or skills == "Employment") and "Key skills\n" in body_text:
                skills = body_text.split("Key skills\n", 1)[1].splitlines()[0].strip()
            if (not summary or summary == "Accomplishments") and "Profile summary\n" in body_text:
                seg = body_text.split("Profile summary\n", 1)[1]
                for stop in ("\nAccomplishments", "\nCareer profile", "\nProjects"):
                    if stop in seg:
                        seg = seg.split(stop, 1)[0]
                summary = seg.strip()[:1500]
            if not employment and "Employment\n" in body_text:
                seg = body_text.split("Employment\n", 1)[1]
                if "\nEducation" in seg:
                    seg = seg.split("\nEducation", 1)[0]
                employment = seg.strip()[:1500]
            if not projects and "Projects\n" in body_text:
                seg = body_text.split("Projects\n", 1)[1]
                if "\nProfile summary" in seg:
                    seg = seg.split("\nProfile summary", 1)[0]
                projects = seg.strip()[:1500]

        return {
            "url": page.url,
            "headline": headline[:350],
            "summary": summary[:1500],
            "skills_raw": skills[:2000],
            "it_skills_raw": it_skills[:2000],
            "employment_raw": employment[:2500],
            "education_raw": education[:1500],
            "projects_raw": projects[:2000],
            "certifications_raw": certifications[:2000],
            "desired_profile_raw": desired_profile[:1500],
            "page_text_excerpt": main_text[:8000],
        }

    def fill_profile(
        self,
        page: Any,
        profile_copy: dict[str, Any],
        fields: list[str] | None = None,
        profile: dict[str, Any] | None = None,
        resume_path: Path | None = None,
        exclude_terms: list[str] | None = None,
        answers: dict[str, Any] | None = None,
    ) -> tuple[bool, str]:
        """Update all Naukri profile sections cleanly from profile_copy and canonical profile JSON."""
        default_fields = [
            "headline",
            "summary",
            "skills",
            "it_skills",
            "experience",
            "education",
            "projects",
            "certifications",
            "resume",
        ]
        target_fields = set(fields or default_fields)
        terms = get_exclude_terms() if exclude_terms is None else exclude_terms
        prof = profile or {}
        it_map = _it_skill_years(answers)

        headline = str(profile_copy.get("naukri_headline") or "")
        summary = str(profile_copy.get("naukri_summary") or "")
        desired_skills = ordered_resume_skills(prof, list(profile_copy.get("naukri_skills") or []))
        if not desired_skills:
            desired_skills = [str(s).strip() for s in (profile_copy.get("naukri_skills") or []) if str(s).strip()]

        hits = find_excluded_terms(
            {"headline": headline, "summary": summary, "skills": desired_skills, "profile": prof, "it_skills": list(it_map)},
            terms,
        )
        if hits:
            raise ExcludedTermError(hits, context="NaukriAdapter.fill_profile")

        updated_parts: list[str] = []
        manual_parts: list[str] = []

        page.goto("https://www.naukri.com/mnjuser/profile", wait_until="domcontentloaded")
        try:
            page.wait_for_selector(
                '#lazyResumeHead, [aria-label="Edit Resume headline"], .resume-headline',
                timeout=10000,
            )
        except Exception:
            time.sleep(3.0)
        check_page_safety(page, self.platform)
        self._ensure_logged_in(page)
        self._scroll_profile(page)

        if "headline" in target_fields and headline:
            try:
                edit_hl = page.locator(
                    '[aria-label="Edit Resume headline"], #lazyResumeHead .edit, span.edit.icon:near(:text("Resume headline"))'
                ).first
                edit_hl.scroll_into_view_if_needed(timeout=4000)
                edit_hl.wait_for(state="visible", timeout=6000)
                edit_hl.click()
                time.sleep(1.2)
                hl_box = page.locator(
                    'textarea#FIELD_GPT_TEXTAREA_EDIT, textarea#resumeHeadlineTxt, div[role="dialog"] textarea, [class*="modal"] textarea, textarea:visible'
                ).last
                hl_box.wait_for(state="visible", timeout=5000)
                hl_box.fill(headline[:250])
                self._click_save(page)
                updated_parts.append("headline")
            except Exception as exc:
                if exc.__class__.__name__ == "CaptchaOrBlockError":
                    raise
                self._close_modal(page)
                manual_parts.append(f"headline ({exc})")

        if "summary" in target_fields and summary:
            try:
                edit_sum = page.locator(
                    '[aria-label="Edit Profile summary"], #lazyProfileSummary .edit'
                ).first
                edit_sum.scroll_into_view_if_needed(timeout=4000)
                edit_sum.wait_for(state="visible", timeout=6000)
                edit_sum.click()
                time.sleep(1.2)
                sum_box = page.locator(
                    'textarea#FIELD_GPT_TEXTAREA_EDIT, textarea#profileSummaryTxt, div[role="dialog"] textarea, [class*="modal"] textarea, textarea:visible'
                ).last
                sum_box.wait_for(state="visible", timeout=5000)
                sum_box.fill(summary[:1000])
                self._click_save(page)
                updated_parts.append("summary")
            except Exception as exc:
                if exc.__class__.__name__ == "CaptchaOrBlockError":
                    raise
                self._close_modal(page)
                manual_parts.append(f"summary ({exc})")

        if "skills" in target_fields and desired_skills:
            try:
                edit_ks = page.locator('[aria-label="Edit Key skills"], #lazyKeySkills .edit').first
                try:
                    edit_ks.evaluate("el => el.scrollIntoView({block: 'center'})")
                except Exception:
                    edit_ks.scroll_into_view_if_needed(timeout=4000)
                edit_ks.wait_for(state="visible", timeout=6000)
                edit_ks.click()
                time.sleep(1.2)

                existing_chips_raw = page.evaluate(
                    """() => [...document.querySelectorAll('.chipsContainer .chip, .ltLayer .tagit-label')]
                        .filter(e => e.offsetParent !== null)
                        .map(e => ({
                            title: (e.getAttribute('title') || e.querySelector('.tagTxt')?.innerText || e.innerText || '').replace(/[×✕x]$/i, '').trim(),
                            rmAria: e.querySelector('i[aria-label]')?.getAttribute('aria-label') || ''
                        }))
                        .filter(x => x.title)"""
                )
                chips_list: list[dict[str, str]] = []
                for entry in existing_chips_raw or []:
                    if isinstance(entry, dict) and entry.get("title"):
                        chips_list.append({"title": str(entry["title"]).strip(), "rmAria": str(entry.get("rmAria") or "").strip()})
                    elif isinstance(entry, str) and entry.strip():
                        chips_list.append({"title": entry.strip(), "rmAria": f"Remove {entry.strip()}"})

                removed_count = 0
                kept_titles: list[str] = []
                for chip in chips_list:
                    ctitle = chip["title"]
                    if prof and not is_grounded_resume_skill(ctitle, prof):
                        rm_aria = chip["rmAria"] or f"Remove {ctitle}"
                        rm_loc = page.locator(f'[aria-label="{rm_aria}"]').first
                        if rm_loc.count() > 0:
                            try:
                                rm_loc.click(timeout=2000)
                                time.sleep(0.25)
                                removed_count += 1
                                continue
                            except Exception:
                                pass
                    kept_titles.append(ctitle)

                max_naukri_chips = 20
                added_count = 0
                for skill in desired_skills:
                    if len(kept_titles) >= max_naukri_chips:
                        break
                    if any(skills_match(skill, ex) for ex in kept_titles):
                        continue
                    if self._fill_naukri_suggester(
                        page,
                        'input#FIELD_PROFILE_KEY_SKILLS, input.sugInp[placeholder*="Add skills"], input[placeholder*="skills"]:visible',
                        skill,
                    ):
                        kept_titles.append(skill)
                        added_count += 1

                self._click_save(page)
                updated_parts.append(f"skills (+{added_count}, -{removed_count})")
            except Exception as exc:
                if exc.__class__.__name__ == "CaptchaOrBlockError":
                    raise
                self._close_modal(page)
                manual_parts.append(f"skills ({exc})")

        # IT skills state years per skill, so only the skills you listed with years are touched.
        if "it_skills" in target_fields and it_map:
            try:
                it_snapshot = page.evaluate(
                    """() => {
                        const sec = document.querySelector('#lazyITSkills') || [...document.querySelectorAll('[class*="widgetTitle"]')].find(e => e.innerText.trim() === 'IT skills')?.parentElement?.parentElement;
                        return (sec && sec.innerText) || '';
                    }"""
                )
                existing_it = str(it_snapshot or "").lower()
                it_added = it_updated = 0
                for skill, (years, last_used) in it_map.items():
                    years_label = f"{years} Year" + ("" if years == 1 else "s")
                    row_edit = page.locator(f'[aria-label={css_quote("Edit " + skill)} i]').first
                    if row_edit.count() > 0 and row_edit.is_visible(timeout=600):
                        try:
                            row_edit.evaluate("el => el.scrollIntoView({block: 'center'})")
                        except Exception:
                            row_edit.scroll_into_view_if_needed(timeout=3000)
                        row_edit.click()
                        time.sleep(1.0)
                        # Fill only what the row leaves blank (or at zero); never replace your own entry.
                        changed = False
                        yrs_val = (page.locator("#itskills-exp-years-droopeFor").last.input_value() or "").strip()
                        months_val = (page.locator("#itskills-exp-months-droopeFor").last.input_value() or "").strip()
                        if all(re.match(r"(?:0\D*)?$", v) for v in (yrs_val, months_val)):
                            changed = self._select_naukri_dropdown(page, "#itskills-exp-years-droopeFor", years_label)
                            if changed:
                                self._select_naukri_dropdown(page, "#itskills-exp-months-droopeFor", "0 Month")
                        last_val = (page.locator("#FIELD-DROPDOWN-LAST-USEDFor").last.input_value() or "").strip()
                        if last_used and not last_val:
                            changed = self._select_naukri_dropdown(page, "#FIELD-DROPDOWN-LAST-USEDFor", last_used) or changed
                        if changed:
                            self._click_save(page)
                            it_updated += 1
                        else:
                            self._close_modal(page)
                        continue
                    if re.search(rf"(?<![a-z0-9]){re.escape(skill.lower())}(?![a-z0-9])", existing_it):
                        continue
                    add_it = page.locator('[aria-label="Add details IT skills"], #lazyITSkills .add').first
                    if add_it.count() == 0 or not add_it.is_visible(timeout=1000):
                        # Naukri removes 'Add details' once the 10-skill IT Skills limit is reached.
                        continue
                    add_it.scroll_into_view_if_needed(timeout=4000)
                    add_it.click()
                    time.sleep(1.0)
                    named = self._fill_naukri_suggester(
                        page,
                        'input#FIELD_SUGGESTER_SKILL_SOFTWARE_NAME, input[placeholder*="Skill / Software name"]',
                        skill,
                        exact=True,
                    )
                    if not named or not self._select_naukri_dropdown(page, "#itskills-exp-years-droopeFor", years_label):
                        self._close_modal(page)
                        manual_parts.append(f"it_skills ({skill}: could not enter it)")
                        continue
                    self._select_naukri_dropdown(page, "#itskills-exp-months-droopeFor", "0 Month")
                    if last_used:
                        self._select_naukri_dropdown(page, "#FIELD-DROPDOWN-LAST-USEDFor", last_used)
                    self._click_save(page)
                    it_added += 1
                updated_parts.append(f"it_skills (+{it_added}, upd={it_updated})")
            except Exception as exc:
                if exc.__class__.__name__ == "CaptchaOrBlockError":
                    raise
                self._close_modal(page)
                manual_parts.append(f"it_skills ({exc})")

        if "experience" in target_fields and (prof.get("experience") or []):
            try:
                exp_entry = (prof.get("experience") or [])[0]
                exp_title = str(exp_entry.get("role") or exp_entry.get("title") or "").strip()
                exp_company = str(exp_entry.get("company") or "").strip()
                exp_lines = exp_entry.get("highlights") or exp_entry.get("bullets") or []
                exp_desc = " ".join(str(b).strip() for b in exp_lines if str(b).strip())[:1000]
                edit_emp = page.locator(
                    f'[aria-label="Edit {exp_title}"], #lazyEmployment .edit'
                ).first
                if edit_emp.count() > 0:
                    edit_emp.scroll_into_view_if_needed(timeout=4000)
                    edit_emp.click()
                else:
                    add_emp = page.locator('[aria-label="Add employment Employment"], #add-employment').first
                    add_emp.scroll_into_view_if_needed(timeout=4000)
                    add_emp.click()
                time.sleep(1.2)
                comp_inp = page.locator('#FIELD_SUGGESTER_CURRENT_COMPANY_NAME, input[placeholder*="organization"]').last
                if exp_company and comp_inp.count() > 0 and comp_inp.is_visible(timeout=1500):
                    comp_inp.fill(exp_company)
                title_inp = page.locator('#FIELD_SUGGESTER_CURRENT_JOB_TITLE, input[placeholder*="designation"]').last
                if title_inp.count() > 0 and title_inp.is_visible(timeout=1500):
                    title_inp.fill(exp_title)
                if exp_desc:
                    desc_box = page.locator('textarea#FIELD_GPT_TEXTAREA_EDIT, div[role="dialog"] textarea, textarea:visible').last
                    if desc_box.count() > 0 and desc_box.is_visible(timeout=1500):
                        desc_box.fill(exp_desc)
                self._click_save(page)
                updated_parts.append("experience")
            except Exception as exc:
                if exc.__class__.__name__ == "CaptchaOrBlockError":
                    raise
                self._close_modal(page)
                manual_parts.append(f"experience ({exc})")

        if "education" in target_fields and (prof.get("education") or []):
            try:
                edu_entry = (prof.get("education") or [])[0]
                inst_name = str(edu_entry.get("institution") or "").strip()
                start_year, end_year = education_years(edu_entry)
                edu_snapshot = str(
                    page.evaluate(
                        """() => {
                            const sec = document.querySelector('#lazyEducation') || [...document.querySelectorAll('[class*="widgetTitle"]')].find(e => e.innerText.trim() === 'Education')?.parentElement?.parentElement;
                            return (sec && sec.innerText) || '';
                        }"""
                    )
                    or ""
                ).lower()
                if inst_name and short_institution(edu_entry) in edu_snapshot and end_year in edu_snapshot:
                    updated_parts.append("education")
                else:
                    add_edu = page.locator('[aria-label="Add education Education"], #lazyEducation .add').first
                    add_edu.scroll_into_view_if_needed(timeout=4000)
                    add_edu.click()
                    time.sleep(1.2)
                    self._fill_naukri_suggester(
                        page,
                        '#FIELD_SUGGESTER_UNIVERSITY_INSTITUTE, input[placeholder*="university"]',
                        inst_name,
                    )
                    if start_year:
                        self._select_naukri_dropdown(page, "#FIELD-COURSE-DURATION-COURSE-DURATION-startYearFor", start_year)
                    if end_year:
                        self._select_naukri_dropdown(page, "#FIELD-COURSE-DURATION-COURSE-DURATION-endYearFor", end_year)
                    self._click_save(page)
                    updated_parts.append("education")
            except Exception as exc:
                if exc.__class__.__name__ == "CaptchaOrBlockError":
                    raise
                self._close_modal(page)
                manual_parts.append(f"education ({exc})")

        if "projects" in target_fields and (prof.get("projects") or []):
            try:
                proj = (prof.get("projects") or [])[0]
                proj_name = str(proj.get("name") or "").strip()[:100]
                edit_name = project_key(proj)
                highlights = " ".join(str(h).strip() for h in (proj.get("highlights") or []) if str(h).strip())
                stack = ", ".join(str(s).strip() for s in (proj.get("tech_stack") or []) if str(s).strip())
                proj_desc = f"{highlights} Tech Stack: {stack}.".strip()[:980]
                named = f"[aria-label^={css_quote(f'Edit {edit_name}')}], " if edit_name else ""
                edit_proj = page.locator(named + "#lazyProject .edit").first
                if edit_proj.count() > 0:
                    edit_proj.scroll_into_view_if_needed(timeout=4000)
                    edit_proj.click()
                else:
                    add_proj = page.locator('[aria-label="Add project Projects"], #lazyProject .add').first
                    add_proj.scroll_into_view_if_needed(timeout=4000)
                    add_proj.click()
                time.sleep(1.2)
                title_inp = page.locator('#FIELD_INPUT_PROJECT_TITLE, input[placeholder*="project title"]').last
                if title_inp.count() > 0 and title_inp.is_visible(timeout=1500):
                    title_inp.fill(proj_name)
                desc_box = page.locator('textarea#FIELD_GPT_TEXTAREA_EDIT, div[role="dialog"] textarea, textarea:visible').last
                desc_box.wait_for(state="visible", timeout=5000)
                desc_box.fill(proj_desc)
                self._click_save(page)
                updated_parts.append("projects")
            except Exception as exc:
                if exc.__class__.__name__ == "CaptchaOrBlockError":
                    raise
                self._close_modal(page)
                manual_parts.append(f"projects ({exc})")

        if "certifications" in target_fields and (prof.get("certifications") or []):
            try:
                cert_snapshot = str(
                    page.evaluate(
                        """() => {
                            const sec = document.querySelector('#lazyAccomplishment, #lazyCertification') || [...document.querySelectorAll('[class*="widgetTitle"]')].find(e => e.innerText.trim() === 'Accomplishments')?.parentElement?.parentElement;
                            return (sec && sec.innerText) || '';
                        }"""
                    )
                    or ""
                ).lower()
                added_certs = 0
                for raw_cert in prof.get("certifications") or []:
                    cert_clean = str(raw_cert).strip().rstrip(".")
                    parts = [p.strip() for p in cert_clean.split(",") if p.strip()]
                    core_name = parts[0] if parts else ""
                    if not core_name:
                        continue
                    has_aria = page.locator(f'[aria-label*="{core_name}"]').count() > 0
                    if has_aria or core_name.lower() in cert_snapshot:
                        continue
                    provider = parts[1] if len(parts) >= 2 and not re.match(r"^\d{4}$", parts[1]) else ""
                    prov_inp = page.locator(
                        '#FIELD_CERTIFICATION_PROVIDER, input[placeholder*="provider" i], input[placeholder*="institute" i]'
                    ).last
                    # Never fabricate a provider if Naukri requires Certification Provider and none exists in profile.json.
                    if not provider:
                        continue
                    add_cert = page.locator('[aria-label="Add Certification"], #lazyAccomplishment a.add').last
                    add_cert.scroll_into_view_if_needed(timeout=4000)
                    add_cert.click()
                    time.sleep(1.2)
                    name_inp = page.locator('#FIELD_CERTIFICATION_NAME, input[placeholder*="certification name"]').last
                    name_inp.wait_for(state="visible", timeout=5000)
                    name_inp.fill(core_name[:100])
                    if prov_inp.count() > 0 and prov_inp.is_visible(timeout=500):
                        prov_inp.fill(provider[:100])
                    no_exp = page.locator("#FIELD_CERTIFICATION_VALIDITY-doesNotExpire").first
                    if no_exp.count() > 0 and not no_exp.is_checked():
                        lbl = page.locator('label[for="FIELD_CERTIFICATION_VALIDITY-doesNotExpire"]').first
                        if lbl.count() > 0 and lbl.is_visible(timeout=500):
                            lbl.click()
                        else:
                            no_exp.check()
                    self._click_save(page)
                    added_certs += 1
                updated_parts.append(f"certifications (+{added_certs})")
            except Exception as exc:
                if exc.__class__.__name__ == "CaptchaOrBlockError":
                    raise
                self._close_modal(page)
                manual_parts.append(f"certifications ({exc})")

        if "resume" in target_fields and resume_path and Path(resume_path).exists():
            try:
                file_inp = page.locator('input#attachCV, input[aria-label="Upload resume"], input[type="file"][accept*="pdf"]').first
                if file_inp.count() > 0:
                    file_inp.set_input_files(str(resume_path))
                    time.sleep(2.0)
                    updated_parts.append("resume")
            except Exception as exc:
                if exc.__class__.__name__ == "CaptchaOrBlockError":
                    raise
                manual_parts.append(f"resume ({exc})")

        return len(updated_parts) > 0 and not manual_parts, (
            f"Updated: {updated_parts}; Manual/Failed: {manual_parts}"
        )

    def refresh_profile(self, page: Any, resume_path: Path | None) -> tuple[bool, str]:
        """Weekly Naukri refresh: re-upload resume and re-save headline to stay active in search.

        resume_path None leaves the CV on the profile as it is.
        """
        page.goto("https://www.naukri.com/mnjuser/profile", wait_until="domcontentloaded")
        time.sleep(2.5)
        check_page_safety(page, self.platform)
        self._ensure_logged_in(page)

        actions: list[str] = []
        # 1. Re-upload resume PDF if file input exists.
        try:
            file_inp = page.locator('input#attachCV, input[type="file"][accept*="pdf"]').first
            if resume_path is not None and file_inp.count() > 0 and resume_path.exists():
                file_inp.set_input_files(str(resume_path))
                time.sleep(2.5)
                actions.append("re-uploaded resume.pdf")
        except Exception as exc:
            logger.warning("Naukri resume re-upload selector skipped: %s", exc)

        # 2. Tweak/re-save Resume Headline so Naukri updates 'Profile Last Updated'.
        try:
            edit_hl = page.locator('[aria-label="Edit Resume headline"], #lazyResumeHead .edit').first
            if edit_hl.count() > 0:
                edit_hl.scroll_into_view_if_needed()
                edit_hl.click()
                time.sleep(1.0)
                hl_box = page.locator(
                    'textarea#FIELD_GPT_TEXTAREA_EDIT, textarea#resumeHeadlineTxt, textarea:visible'
                ).last
                if hl_box.count() > 0:
                    current = (hl_box.input_value() or "").strip()
                    tweaked = current.rstrip(".") if current.endswith(".") else (f"{current}." if len(current) < 249 else current)
                    hl_box.fill(tweaked)
                    page.locator('button:has-text("Save"):visible').last.click()
                    time.sleep(1.5)
                    actions.append("saved headline tweak")
        except Exception as exc:
            logger.warning("Naukri headline tweak skipped: %s", exc)

        if not actions:
            return False, "Could not locate Naukri resume upload or headline edit controls"
        return True, "Naukri profile refreshed: " + ", ".join(actions)
