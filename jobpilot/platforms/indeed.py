"""Indeed India discovery, dual-mode Apply (Indeed Apply + company site), and profile creator/updater."""

from __future__ import annotations

import re
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any, Iterator
from urllib.parse import quote_plus

from jobpilot.config import get_exclude_terms
from jobpilot.forms import FormAnswerer, ManualRequiredError
from jobpilot.gemini_client import ExcludedTermError, find_excluded_terms
from jobpilot.logger import get_logger
from jobpilot.matcher import (
    DEFAULT_SENIOR_TITLE_KEYWORDS,
    find_excluded_title_term,
    get_exclude_title_terms,
    is_senior_title,
    keywords_not_asked_for,
)
from jobpilot.platforms.base import (
    ApplyResult,
    DiscoveryBudget,
    JobPosting,
    PlatformAdapter,
    click_checked,
    css_quote,
    evaluate_read,
    locate_steady,
    mask_phone,
    upload_through_chooser,
)
from jobpilot.platforms.external_apply import apply_on_external_site
from jobpilot.platforms.internshala import (
    UnclearQuestionError,
    attach_cv,
    box_question,
    claim_question,
    fill_box,
    limit_result,
    number_only,
    open_form,
    require_no_empty_box,
    require_step_button,
    submit_and_confirm,
)
from jobpilot.safety import CaptchaOrBlockError, check_page_safety, is_lost_tab_error
from jobpilot.tailor import TailoredContent, extract_recruiter_email
from jobpilot.tracker import compute_url_hash
from jobpilot.workflow import page_says_you_applied

logger = get_logger("platforms.indeed")

# The boxes of an Indeed Apply step that take typed text.
_INDEED_BOXES = "textarea, input" + "".join(
    f':not([type="{kind}"])'
    for kind in ("hidden", "file", "checkbox", "radio", "search", "submit", "button", "image", "reset")
)


def build_indeed_search_url(role: str, location: str, page_num: int = 1) -> str:
    """Build an Indeed India job search URL with recency filter and pagination."""
    url = f"https://in.indeed.com/jobs?q={quote_plus(role)}&l={quote_plus(location)}&fromage=14"
    if page_num > 1:
        url += f"&start={(page_num - 1) * 10}"
    return url


# --- Profile (profile.indeed.com) -----------------------------------------------------------
# The Indeed profile is a contact line, ONE resume and a list of job preferences. It has no
# headline, summary, skills, experience or project sections of its own.

INDEED_PROFILE_URL = "https://profile.indeed.com/"
INDEED_CONTACT_URL = "https://profile.indeed.com/edit/contact"
INDEED_PREFERENCES_URL = "https://profile.indeed.com/preferences"
INDEED_PROFILE_FIELDS = ["contact", "resume", "preferences"]
INDEED_MAX_JOB_TITLES = 10
INDEED_JOB_TYPES = (
    "Full-time", "Permanent", "Fresher", "Internship", "Part-time", "Freelance", "Contractual / Temporary", "Volunteer",
)
REMOTE_ALL, REMOTE_ONLY, REMOTE_NONE = "Open to all jobs", "Only remote", "Only on-site or hybrid"
RELOCATE_ANYWHERE, RELOCATE_NO = "I'm willing to relocate anywhere", "I am not willing to relocate"

# section key -> its heading on the Preferences tab, the words after "Add"/"Edit" on the button
# that opens its editor, and the words the editor's own Save button must contain.
_PREF_SECTIONS: dict[str, dict[str, str]] = {
    "job_titles": {"heading": "job titles", "open": "job titles", "save": "job titles"},
    "remote": {"heading": "remote", "open": "remote preference", "save": "remote"},
    "job_types": {"heading": "job types", "open": "job types", "save": "job types"},
    "relocation": {"heading": "relocation", "open": "relocation", "save": "relocation"},
}
_OTHER_PREF_HEADINGS = {"minimum base pay": "minimum_base_pay", "commute": "commute", "work schedule": "work_schedule"}

_HEADER_JS = """() => {
  const txt = e => e ? String(e.innerText || e.textContent || "").replace(/\\s+/g, " ").trim() : "";
  const q = s => document.querySelector(s);
  const label = s => { const e = q(s); return e ? String(e.getAttribute("aria-label") || "") : ""; };
  const names = Array.from(document.querySelectorAll('button, a, [role="button"]')).map(b => String(b.getAttribute("aria-label") || txt(b)));
  return {
    url: location.href,
    name: txt(q('[aria-label="Contact Information"]')) || txt(q('[data-testid^="profile-verification-status"]')),
    location: txt(q('button[aria-label="Location"]')),
    phone: txt(q('[data-testid="contact-info-phone"]')),
    email: txt(q('[data-testid="contact-info-email"]')),
    visibility: label('button[aria-label^="Sourcing status"]').replace(/^Sourcing status:\\s*/i, ""),
    resume_file: label('button[aria-label^="Preview resume"]').replace(/^Preview resume\\s*/i, ""),
    upload_button: names.some(t => /upload (a |your )?resume/i.test(t)),
    ready: !!q('[data-testid="resume-tab-panel"], [data-testid="preferences-tab-panel"], [data-testid="contact-info-phone-email-row"]'),
  };
}"""

_PREFERENCES_JS = """() => {
  const panel = document.querySelector('[data-testid="preferences-tab-panel"]');
  if (!panel) return { url: location.href, ready: false, sections: [] };
  const sections = Array.from(panel.querySelectorAll("h2")).map(h => {
    let sec = h;
    while (sec.parentElement && sec !== panel && sec.parentElement.querySelectorAll("h2").length === 1) sec = sec.parentElement;
    const sw = sec.querySelector('[role="switch"]');
    return {
      heading: String(h.innerText || "").trim(),
      lines: String(sec.innerText || "").split(/\\n+/).map(s => s.trim()).filter(Boolean),
      buttons: Array.from(sec.querySelectorAll('button, [role="button"]')).map(b => String(b.getAttribute("aria-label") || "")).filter(Boolean),
      chips: Array.from(sec.querySelectorAll('[data-testid^="edit-chip-"]')).map(c => String(c.innerText || "").replace(/\\s+/g, " ").trim()).filter(Boolean),
      switch_on: sw ? sw.getAttribute("aria-checked") === "true" : null,
    };
  });
  const have = sections.map(s => s.heading.toLowerCase());
  return { url: location.href, ready: ["job titles", "remote", "job types", "relocation", "availability"].every(h => have.includes(h)), sections: sections };
}"""

_CONTACT_FORM_JS = """() => {
  const v = t => { const e = document.querySelector('[data-testid="' + t + '"]'); return e ? String(e.value || "") : null; };
  const code = document.querySelector('[data-testid="phone-input-area-code-combobox-trigger"]');
  return {
    url: location.href,
    first: v("first-name-input"), last: v("last-name-input"), phone: v("phone-input-input"),
    location: v("location-input-autocomplete-input"),
    code: code ? String(code.getAttribute("aria-label") || code.innerText || "") : null,
    ready: !!document.querySelector('[data-testid="contact-info-save"]') && v("first-name-input") !== null,
  };
}"""

# What the open editor is: its Save button's label, its job-title rows and its options.
_EDITOR_JS = """() => {
  const shown = e => { const r = e.getBoundingClientRect(); return r.width > 0 && r.height > 0; };
  const txt = e => String(e.innerText || e.textContent || "").replace(/\\s+/g, " ").trim();
  const labels = Array.from(document.querySelectorAll('button[aria-label^="Save this"]')).filter(shown).map(b => String(b.getAttribute("aria-label")));
  return {
    open: !!document.querySelector('[data-testid="modal-back-button"]'),
    save_labels: labels,
    titles: Array.from(document.querySelectorAll('[data-testid^="preferred-job-titles-row-"][data-testid$="-input-autocomplete-input"]')).map(i => String(i.value || "")),
    radios: Array.from(document.querySelectorAll('[role="radio"]')).filter(shown).map(r => ({ text: txt(r), on: r.getAttribute("aria-checked") === "true" })),
    checks: Array.from(document.querySelectorAll('[role="checkbox"][data-testid^="job-type-chip-"]')).filter(shown).map(c => ({ text: String(c.getAttribute("aria-label") || txt(c)), on: c.getAttribute("aria-checked") === "true" })),
    options: Array.from(document.querySelectorAll('[role="option"]')).filter(shown).map(txt),
  };
}"""


def _norm(text: Any) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip().lower()


def _is_yes(value: Any) -> bool | None:
    """Yes/No as stored in answers.yaml; None when the value says neither."""
    text = _norm(value)
    if text in {"yes", "y", "true", "1"}:
        return True
    if text in {"no", "n", "false"}:
        return False
    return None


def split_full_name(name: str, answers: dict[str, Any] | None = None) -> tuple[str, str]:
    """First name(s) and surname. answers.yaml stores them split; otherwise the last word is the surname."""
    full = re.sub(r"\s+", " ", str(name or "")).strip()
    personal = (answers or {}).get("personal") or {}
    first = str(personal.get("first_name") or "").strip()
    last = str(personal.get("last_name") or "").strip()
    stored_ok = first and last and "FILL_ME" not in f"{first}{last}".upper()
    if stored_ok and (not full or _norm(f"{first} {last}") == _norm(full)):
        return first, last
    parts = full.split(" ")
    if len(parts) < 2:
        return full, ""
    return " ".join(parts[:-1]), parts[-1]


def indeed_location(location: str) -> str:
    """"City, State" as Indeed lists it: the profile's location without the country."""
    parts = [p.strip() for p in str(location or "").split(",") if p.strip()]
    if len(parts) > 1 and parts[-1].lower() == "india":
        parts = parts[:-1]
    return ", ".join(parts[:2])


def phone_parts(phone: str, location: str = "") -> tuple[str, str]:
    """(country, local 10 digits). Country is "IN" for an Indian number and "" when it cannot be told."""
    raw = str(phone or "").strip()
    digits = re.sub(r"\D", "", raw)
    if digits.startswith("00"):  # 0091... is +91...
        digits = digits[2:]
    elif len(digits) == 11 and digits.startswith("0"):  # 0 in front of a national number
        digits = digits[1:]
    if len(digits) < 10:
        return "", ""
    local = digits[-10:]
    indian = len(digits) == 12 and digits.startswith("91")
    if not indian and len(digits) == 10 and "india" in str(location or "").lower():
        indian = True
    return ("IN" if indian else ""), local


def same_location(current: str, wanted: str) -> bool:
    cur, want = _norm(current), _norm(wanted)
    return bool(cur and want) and (cur == want or cur.startswith(want + ","))


def desired_job_titles(config: dict[str, Any] | None) -> list[str]:
    """The roles being searched for (config search.roles), at most what Indeed accepts."""
    roles = ((config or {}).get("search") or {}).get("roles") or []
    out: list[str] = []
    for role in roles:
        title = re.sub(r"\s+", " ", str(role or "")).strip()
        if title and _norm(title) not in {_norm(t) for t in out}:
            out.append(title)
    return out[:INDEED_MAX_JOB_TITLES]


def desired_job_types(config: dict[str, Any] | None) -> list[str]:
    """Job types from config platforms.indeed.profile_job_types, spelled as Indeed spells them."""
    wanted = (((config or {}).get("platforms") or {}).get("indeed") or {}).get("profile_job_types") or []
    known = {_norm(t): t for t in INDEED_JOB_TYPES}
    out: list[str] = []
    for item in wanted:
        name = known.get(_norm(item))
        if name and name not in out:
            out.append(name)
    return out


def desired_remote_choice(answers: dict[str, Any] | None) -> str:
    """Indeed's remote option that matches the work modes answers.yaml accepts ("" when unknown).

    An unanswered mode is not a "no": "Only remote" would hide the profile from office jobs.
    """
    logistics = (answers or {}).get("logistics") or {}
    remote = _is_yes(logistics.get("comfortable_remote"))
    office = [_is_yes(logistics.get("comfortable_hybrid")), _is_yes(logistics.get("comfortable_onsite"))]
    if remote and any(office):
        return REMOTE_ALL
    if remote and all(v is False for v in office):
        return REMOTE_ONLY
    if remote is False and any(office):
        return REMOTE_NONE
    return ""


def desired_relocation_choice(answers: dict[str, Any] | None) -> str:
    willing = _is_yes(((answers or {}).get("logistics") or {}).get("willing_to_relocate"))
    if willing is None:
        return ""
    return RELOCATE_ANYWHERE if willing else RELOCATE_NO


def desired_available_now(answers: dict[str, Any] | None) -> bool:
    """True only when answers.yaml says the candidate can start immediately."""
    availability = (answers or {}).get("availability") or {}
    if _is_yes(availability.get("available_immediately")):
        return True
    return str(availability.get("notice_period_days") or "").strip() == "0"


def parse_indeed_preferences(raw_sections: list[dict[str, Any]] | None) -> dict[str, Any]:
    """Turn the sections read from the Preferences tab into plain values.

    A section shows its heading first and then one line per value, so the value "Remote" under
    the heading "Remote" is kept: only the first line is dropped.
    """
    prefs: dict[str, Any] = {
        "job_titles": [], "remote": [], "job_types": [], "relocation": "", "available_immediately": None,
        "minimum_base_pay": "", "commute": "", "work_schedule": [], "open_buttons": {},
    }
    keys = {spec["heading"]: key for key, spec in _PREF_SECTIONS.items()}
    for sec in raw_sections or []:
        heading = _norm(sec.get("heading"))
        lines = [str(line).strip() for line in (sec.get("lines") or []) if str(line).strip()]
        values = lines[1:] if lines and _norm(lines[0]) == heading else lines
        chips = [str(c).strip() for c in (sec.get("chips") or []) if str(c).strip()]
        if heading == "availability":
            prefs["available_immediately"] = sec.get("switch_on")
            continue
        key = keys.get(heading)
        if key:
            found = chips or values
            prefs[key] = " / ".join(found) if key == "relocation" else found
            words = _PREF_SECTIONS[key]["open"]
            for label in sec.get("buttons") or []:
                if _norm(label) in {f"add {words}", f"edit {words}"}:
                    prefs["open_buttons"][key] = str(label)
                    break
            continue
        other = _OTHER_PREF_HEADINGS.get(heading)
        if other:
            prefs[other] = values if other == "work_schedule" else " / ".join(values)
    return prefs


def resume_upload_name(profile: dict[str, Any] | None, resume_path: Path) -> str:
    """The file name employers see on Indeed: "<Name>_Resume.pdf" rather than "resume.pdf"."""
    words = re.findall(r"[A-Za-z0-9]+", str((profile or {}).get("name") or ""))
    suffix = Path(resume_path).suffix or ".pdf"
    return f"{'_'.join(words)}_Resume{suffix}" if words else Path(resume_path).name


class IndeedAdapter(PlatformAdapter):
    platform = "indeed"

    def _is_logged_in(self, page: Any) -> bool:
        url = (page.url or "").lower()
        if "secure.indeed.com/auth" in url or "/account/login" in url:
            return False
        sign_in = page.locator('a:text-is("Sign in"), button:text-is("Sign in")').first
        if sign_in.count() > 0 and sign_in.is_visible(timeout=400):
            return False
        return True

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
        exclude_title_terms = get_exclude_title_terms(config)
        senior_keywords = keywords_not_asked_for(DEFAULT_SENIOR_TITLE_KEYWORDS, config)
        max_pages = max(1, int((config.get("search") or {}).get("max_pages_per_query", 2)))
        known_hashes = set(config.get("_known_url_hashes") or ())
        budget = DiscoveryBudget.of(config)
        seen_urls: set[str] = set()
        ended: set[tuple[str, str]] = set()  # searches that had no more jobs on an earlier page

        for page_num, role, location in budget.searches(roles, locations, max_pages):
            if (role, location) in ended:
                continue
            search_url = build_indeed_search_url(role, location, page_num=page_num)
            logger.info("Indeed search (p%d): %s | %s -> %s", page_num, role, location, search_url)
            page.goto(search_url, wait_until="domcontentloaded")
            time.sleep(2.5)
            check_page_safety(page, self.platform)

            cards = page.locator('a[data-jk], a.jcs-JobTitle')
            total_cards = cards.count()
            if not isinstance(total_cards, int) or total_cards == 0:
                ended.add((role, location))
                continue
            candidates: list[tuple[str, str]] = []
            for idx in range(min(total_cards, max(max_jobs_per_query * 3, 60))):
                el = cards.nth(idx)
                jk = (el.get_attribute("data-jk") or "").strip()
                href = (el.get_attribute("href") or "").strip()
                if not jk and "jk=" in href:
                    jk = href.split("jk=", 1)[1].split("&", 1)[0]
                if not jk:
                    continue
                job_url = f"https://in.indeed.com/viewjob?jk={jk}"
                if job_url in seen_urls or compute_url_hash(job_url) in known_hashes:
                    continue
                title = next((ln.strip() for ln in (el.inner_text(timeout=800) or "").splitlines() if ln.strip()), "")
                if not title or find_excluded_title_term(title, exclude_title_terms) or is_senior_title(title, senior_keywords):
                    continue
                seen_urls.add(job_url)
                if not budget.title_ok(title):
                    continue
                candidates.append((job_url, title))
                if len(candidates) >= max_jobs_per_query:
                    break

            logger.info("Indeed found %d candidate links for %s / %s (p%d)", len(candidates), role, location, page_num)
            for job_url, card_title in candidates:
                if budget.done:
                    break
                try:
                    page.goto(job_url, wait_until="domcontentloaded")
                    time.sleep(1.5)
                    check_page_safety(page, self.platform)
                    title = self._first_text(page, ["h1.jobsearch-JobInfoHeader-title", "h1", "h2"]) or card_title
                    if find_excluded_title_term(title, exclude_title_terms):
                        budget.opened += 1
                        continue
                    company = self._first_text(page, ['[data-testid="inlineHeader-companyName"]', '[data-company-name="true"]'])
                    loc_text = self._first_text(page, ['[data-testid="inlineHeader-companyLocation"]']) or location
                    desc = self._first_text(page, ["#jobDescriptionText", "main", "body"])
                    posting = JobPosting(
                        platform=self.platform,
                        url=job_url,
                        title=title.strip(),
                        company=company.strip(),
                        location=loc_text.strip()[:120],
                        description=desc.strip(),
                        recruiter_email=extract_recruiter_email(desc),
                    )
                    budget.count(posting.title, posting.description, posting.location, posting.company)
                except Exception as exc:
                    if isinstance(exc, CaptchaOrBlockError) or is_lost_tab_error(exc):
                        raise
                    logger.warning("Failed reading Indeed job %s: %s", job_url, exc)
                    continue
                yield posting

    def _first_text(self, page: Any, selectors: list[str]) -> str:
        for sel in selectors:
            try:
                loc = page.locator(sel).first
                if loc.count() > 0:
                    txt = loc.inner_text(timeout=1500).strip()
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
        page.goto(job["url"], wait_until="domcontentloaded")
        time.sleep(2.0)
        check_page_safety(page, self.platform)

        body = self._first_text(page, ["body"]) or ""
        body_l = body.lower()
        if page_says_you_applied(body):
            return ApplyResult(status="skipped", notes="Already applied on Indeed")
        limited = limit_result(page, "Indeed")
        if limited is not None:
            return limited

        ext_btn = page.locator(
            'button:has-text("Apply on company site"), a:has-text("Apply on company site"), '
            'button:has-text("Apply on employer site"), a:has-text("Apply on employer site")'
        ).first
        if ext_btn.count() > 0 and ext_btn.is_visible(timeout=1500):
            return apply_on_external_site(page, ext_btn, job, tailored, form_answerer, resume_path, live=live)

        ia_btn = page.locator("#indeedApplyButton, button:has-text('Apply now'), a:has-text('Apply now')").first
        if ia_btn.count() == 0 or not ia_btn.is_visible(timeout=2000):
            return ApplyResult(status="manual", notes="Indeed Apply button not found")

        if not self._is_logged_in(page):
            return ApplyResult(
                status="manual",
                notes="Sign in to Indeed in Chrome (`python main.py login indeed`) to use Indeed Apply",
            )

        if not live:
            return ApplyResult(status="dry_run_ok", notes="Dry run verified Indeed Apply button cleanly")

        stopped = open_form(page, job, ia_btn, site="Indeed", wait=2.5)
        if stopped is not None:
            return stopped
        if "secure.indeed.com/auth" in (page.url or "").lower():
            return ApplyResult(status="manual", notes="Indeed Apply redirected to login/OTP screen")

        try:
            cv = {"kind": "site_profile", "name": ""}
            for _ in range(8):
                check_page_safety(page, self.platform)
                if cv["kind"] != "uploaded":  # each step is a page of its own; one of them takes the CV
                    found = attach_cv(page, page.locator("body").first, resume_path)
                    cv = found if found["name"] else cv

                self._fill_boxes(page, job, tailored, form_answerer)

                sub_btn = page.locator('button:has-text("Submit your application"), button:has-text("Submit application"), button[type="submit"]:has-text("Submit")').first
                if sub_btn.count() > 0 and sub_btn.is_visible(timeout=600):
                    require_no_empty_box(page)
                    job["_cv_sent"] = cv
                    return submit_and_confirm(page, job, sub_btn, label="Indeed Apply")

                cont_btn = page.locator('button:has-text("Continue"), button:has-text("Review your application")').first
                if cont_btn.count() > 0 and cont_btn.is_visible(timeout=600):
                    require_step_button(cont_btn)
                    cont_btn.click()
                    time.sleep(1.5)
                    continue
                break
        except UnclearQuestionError as exc:
            return exc.result("Indeed Apply")
        except ManualRequiredError as exc:
            return ApplyResult(status="manual", notes=str(exc), missing_question=exc.question)

        return ApplyResult(status="manual", notes=f"Indeed Apply paused before final submit ({page.url})")

    def _fill_boxes(
        self, page: Any, job: dict[str, Any], tailored: TailoredContent, form_answerer: FormAnswerer
    ) -> None:
        """Answer every empty text or number box of this step. A box that refuses its answer stops the application."""
        boxes = page.locator(_INDEED_BOXES)
        asked: set[str] = set()
        for inp in [boxes.nth(i) for i in range(boxes.count())]:
            if not self._waits_for_an_answer(inp):
                continue
            question = claim_question(box_question(page, inp), asked)
            if "cover" in question.lower():
                answer = tailored.cover_note
            else:
                answer = form_answerer.answer_question(question, job_context=job, **number_only(inp))
            fill_box(inp, answer, question)

    @staticmethod
    def _waits_for_an_answer(box: Any) -> bool:
        try:
            if not box.is_visible(timeout=200) or (box.input_value(timeout=200) or "").strip():
                return False
            return box.is_editable(timeout=200) is not False
        except Exception as exc:
            if is_lost_tab_error(exc):
                raise
            logger.debug("Indeed form box not read: %s", exc)  # if it is required, the check before Submit finds it
            return False

    # --- Profile ------------------------------------------------------------------------------

    def _wait_read(self, page: Any, script: str, timeout_s: float = 25.0, step: float = 1.5) -> dict[str, Any]:
        """Read with `script` until it reports `ready` and two reads in a row agree.

        Indeed draws headings and empty fields first and their values a moment later: a single
        read could take a filled section for an empty one. Not settled in time = not ready.
        """
        previous: dict[str, Any] | None = None
        waited = 0.0
        data: dict[str, Any] = {}
        while True:
            got = evaluate_read(page, script)
            data = got if isinstance(got, dict) else {}
            if data.get("ready") and data == previous:
                return data
            if waited >= timeout_s:
                return {**data, "ready": False}
            previous = data
            time.sleep(step)
            waited += step

    def _open_profile_page(self, page: Any, url: str) -> None:
        page.goto(url, wait_until="domcontentloaded")
        time.sleep(2.5)
        check_page_safety(page, self.platform)

    def _read_header(self, page: Any) -> dict[str, Any]:
        """Name, location, phone, visibility and resume file from the top of the profile."""
        return self._wait_read(page, _HEADER_JS)

    def _read_preferences(self, page: Any, navigate: bool = True) -> dict[str, Any]:
        if navigate:
            self._open_profile_page(page, INDEED_PREFERENCES_URL)
        raw = self._wait_read(page, _PREFERENCES_JS)
        prefs = parse_indeed_preferences(raw.get("sections"))
        prefs["read_ok"] = bool(raw.get("ready"))
        return prefs

    def read_profile(self, page: Any) -> dict[str, Any]:
        """Read the Indeed profile: contact line, resume file, visibility and job preferences."""
        self._open_profile_page(page, INDEED_PROFILE_URL)
        if not self._is_logged_in(page):
            return {"url": page.url, "logged_in": False, "error": "Not signed in to Indeed; run `python main.py login indeed`."}
        header = self._read_header(page)
        if not header.get("ready"):
            return {"url": page.url, "logged_in": True, "error": "The Indeed profile page did not finish loading."}
        prefs = self._read_preferences(page)
        prefs.pop("open_buttons", None)
        return {
            "url": INDEED_PROFILE_URL,
            "logged_in": True,
            "contact": {
                "name": str(header.get("name") or ""),
                "location": str(header.get("location") or ""),
                "phone": mask_phone(str(header.get("phone") or "")),
                "email_on_file": bool(str(header.get("email") or "").strip()),
            },
            "resume": {"present": bool(header.get("resume_file")), "file_name": str(header.get("resume_file") or "")},
            "visibility": str(header.get("visibility") or ""),
            "preferences": prefs,
        }

    def fill_profile(
        self,
        page: Any,
        profile_copy: dict[str, Any],
        fields: list[str] | None = None,
        profile: dict[str, Any] | None = None,
        resume_path: Path | None = None,
        exclude_terms: list[str] | None = None,
        config: dict[str, Any] | None = None,
        answers: dict[str, Any] | None = None,
        replace_resume: bool = False,
        unattended: bool = False,
    ) -> tuple[bool, str]:
        """Bring the Indeed profile in line with profile.json, config.yaml and answers.yaml.

        fields: "contact" (name, phone, location), "resume" (upload when the profile has none),
        "preferences" (job titles, remote, job types, relocation, availability: only the ones
        that are still empty). An existing resume is replaced only with replace_resume=True.
        With unattended=True the availability switch is left alone: "off" looks the same whether
        it was never set or the user turned it off, and a recurring run must not undo the latter.
        Nothing is deleted and the visibility setting is never touched. A run on a profile that
        already matches changes nothing and returns (False, "... already in place ...").
        """
        prof = profile or {}
        terms = get_exclude_terms() if exclude_terms is None else exclude_terms
        target = set(fields or INDEED_PROFILE_FIELDS)
        first, last = split_full_name(str(prof.get("name") or ""), answers)
        location = indeed_location(str(prof.get("location") or ""))
        country, local_phone = phone_parts(str(prof.get("phone") or ""), str(prof.get("location") or ""))
        titles = desired_job_titles(config)
        job_types = desired_job_types(config)
        hits = find_excluded_terms(
            {"name": f"{first} {last}", "location": location, "job_titles": titles, "job_types": job_types, "profile": prof},
            terms,
        )
        if hits:
            raise ExcludedTermError(hits, context="IndeedAdapter.fill_profile")

        self._open_profile_page(page, INDEED_PROFILE_URL)
        if not self._is_logged_in(page):
            return False, "Not signed in to Indeed. Run `python main.py login indeed` first."

        report: dict[str, list[str]] = {"updated": [], "in_place": [], "skipped": [], "failed": []}
        resume_touched = False
        if "resume" in target:
            try:
                resume_touched = self._sync_resume(page, prof, resume_path, replace_resume, report)
            except Exception as exc:
                if exc.__class__.__name__ == "CaptchaOrBlockError":
                    raise
                resume_touched = True  # the file may have reached Indeed: check the contact line below
                report["failed"].append(f"resume ({exc})")

        # Indeed re-reads name and phone from every resume it saves, so they are checked again.
        if "contact" in target or resume_touched:
            try:
                self._sync_contact(page, first, last, location, country, local_phone, report)
            except Exception as exc:
                if exc.__class__.__name__ == "CaptchaOrBlockError":
                    raise
                report["failed"].append(f"contact ({exc})")

        if "preferences" in target:
            try:
                self._sync_preferences(page, titles, job_types, answers, report, unattended)
            except Exception as exc:
                if exc.__class__.__name__ == "CaptchaOrBlockError":
                    raise
                self._close_editor(page)
                report["failed"].append(f"preferences ({exc})")

        absent = sorted(target & {"headline", "summary", "skills"})
        if absent:
            report["skipped"].append(f"{', '.join(absent)} (Indeed has no such section: it reads them from the resume)")
        ok = bool(report["updated"]) and not report["failed"]
        return ok, (
            f"Indeed profile: updated {report['updated'] or 'nothing'}; already in place {report['in_place'] or 'nothing'}; "
            f"skipped {report['skipped'] or 'nothing'}; failed {report['failed'] or 'nothing'}"
        )

    # --- resume ---

    def _sync_resume(
        self, page: Any, prof: dict[str, Any], resume_path: Path | None, replace: bool, report: dict[str, list[str]]
    ) -> bool:
        """Upload the resume when the profile has none (or replace it when asked). True once a file was sent."""
        header = self._read_header(page)
        if not header.get("ready"):
            report["failed"].append("resume (the profile page did not finish loading)")
            return False
        current = str(header.get("resume_file") or "")
        if not resume_path or not Path(resume_path).exists():
            report["skipped"].append(f"resume (no file at {resume_path})")
            return False
        if current and not replace:
            report["in_place"].append(f"resume ({current})")
            return False
        if not current and not header.get("upload_button"):
            report["failed"].append("resume (no resume shown and no Upload button found)")
            return False

        # The copy carries the file name employers will see. It is kept until Indeed has saved the
        # resume: a browser may read the file only when the page asks for it.
        staging = Path(tempfile.mkdtemp(prefix="jobpilot-indeed-resume-"))
        try:
            upload = staging / resume_upload_name(prof, Path(resume_path))
            shutil.copy2(resume_path, upload)
            return self._send_resume(page, upload, current, report)
        finally:
            shutil.rmtree(staging, ignore_errors=True)

    def _send_resume(self, page: Any, upload: Path, current: str, report: dict[str, list[str]]) -> bool:
        """Hand the file to Indeed and save it. True once the file was sent (saved or not)."""
        if current:
            menu_item = '[data-testid="container-resumeOptionsList"] [role="option"]'
            if not click_checked(page, 'button[aria-label="Open resume options"]'):
                report["failed"].append("resume (could not open the resume options)")
                return False
            time.sleep(1.2)
            if not locate_steady(page, menu_item, "Replace file"):
                page.keyboard.press("Escape")
                report["failed"].append("resume (the Replace file entry did not show)")
                return False
            upload_through_chooser(page, menu_item, upload, text="Replace file")
        else:
            # The button goes on: "Upload a resume PDF, .doc or .docx file under 5 MB."
            upload_through_chooser(page, "button", upload, text="Upload a resume", starts=True)

        # Indeed shows what it read from the file and saves only on "Save resume".
        if not self._wait_for_url(page, "/document/review", present=True, timeout_s=60):
            after = self._reread_header(page)
            if after.get("resume_file") and not current:
                report["updated"].append(f"resume ({after['resume_file']})")
            else:
                report["failed"].append("resume (Indeed did not show its review page after the upload)")
            return True
        time.sleep(2.0)
        if not click_checked(page, "button", "Save resume"):
            report["failed"].append("resume (uploaded, but the Save resume button was not found: not saved)")
            return True
        # Leaving the review page is Indeed's sign that it saved: on a replacement the header shows
        # a resume either way, and usually under the same file name.
        saved = self._wait_for_url(page, "/document/review", present=False, timeout_s=45)
        shown = str(self._reread_header(page).get("resume_file") or "")
        if not saved:
            report["failed"].append("resume (Indeed stayed on its review page after Save resume: probably not saved)")
        elif _norm(shown) != _norm(upload.name):
            report["failed"].append(f"resume (saved, but the profile shows {shown or 'no resume'})")
        else:
            report["updated"].append(f"resume ({'replaced with' if current else 'uploaded'} {shown})")
        return True

    def _wait_for_url(self, page: Any, part: str, present: bool, timeout_s: float) -> bool:
        waited = 0.0
        while waited <= timeout_s:
            if (part in str(page.url or "")) == present:
                return True
            time.sleep(1.5)
            waited += 1.5
        return False

    def _reread_header(self, page: Any) -> dict[str, Any]:
        self._open_profile_page(page, INDEED_PROFILE_URL)
        return self._read_header(page)

    # --- contact ---

    def _sync_contact(
        self, page: Any, first: str, last: str, location: str, country: str, local_phone: str, report: dict[str, list[str]]
    ) -> None:
        """Make name, phone and location match the profile. Fields that already match are left alone."""
        self._open_profile_page(page, INDEED_CONTACT_URL)
        form = self._wait_read(page, _CONTACT_FORM_JS)
        if not form.get("ready"):
            report["failed"].append("contact (the contact form did not open)")
            return
        changed: list[str] = []
        failures = len(report["failed"])
        if local_phone:
            code_ok = country != "IN" or "+91" in str(form.get("code") or "")
            if not code_ok:
                code_ok = self._choose_country_code(page, "IN", "+91")
                if code_ok:
                    changed.append("country code")
                else:
                    report["failed"].append("contact (could not choose the +91 country code: phone left as it was)")
                    # The list may still be open: start again from the saved form.
                    self._open_profile_page(page, INDEED_CONTACT_URL)
                    form = self._wait_read(page, _CONTACT_FORM_JS)
                    if not form.get("ready"):
                        report["failed"].append("contact (the contact form did not open again)")
                        return
            if code_ok and re.sub(r"\D", "", str(form.get("phone") or "")) != local_phone:
                if country:
                    page.locator('[data-testid="phone-input-input"]').fill(local_phone)
                    changed.append("phone")
                else:  # these digits under whatever code Indeed shows could be a stranger's number
                    report["skipped"].append("phone (profile.json does not say which country it belongs to)")
        if first and str(form.get("first") or "").strip() != first:
            page.locator('[data-testid="first-name-input"]').fill(first)
            changed.append("first name")
        if last and str(form.get("last") or "").strip() != last:
            page.locator('[data-testid="last-name-input"]').fill(last)
            changed.append("surname")
        if changed and not self._save_contact(page):
            report["failed"].append(f"contact ({', '.join(changed)}: Save was not clicked)")
            return
        if location and not same_location(str(form.get("location") or ""), location):
            form_open = True
            if changed:  # the form closed on Save: open it again for the location
                self._open_profile_page(page, INDEED_CONTACT_URL)
                form_open = bool(self._wait_read(page, _CONTACT_FORM_JS).get("ready"))
            if not form_open:
                report["failed"].append("contact (location: the contact form did not open again)")
            elif not self._choose_location(page, location):
                report["failed"].append(f'contact (location: Indeed offered no entry "{location}")')
            elif not self._save_contact(page):
                report["failed"].append("contact (location: Save was not clicked)")
            else:
                changed.append("location")
        if not changed:
            matching = [
                word for word, ok in (
                    ("name", bool(first)),
                    ("phone", bool(local_phone) and re.sub(r"\D", "", str(form.get("phone") or "")) == local_phone),
                    ("location", bool(location)),
                ) if ok
            ]
            if len(report["failed"]) == failures and matching:
                report["in_place"].append(f"contact ({', '.join(matching)})")
            return

        header = self._reread_header(page)
        problems: list[str] = []
        if first and _norm(header.get("name")) != _norm(f"{first} {last}"):
            problems.append("name")
        shown = re.sub(r"\D", "", str(header.get("phone") or ""))
        if country == "IN" and len(report["failed"]) == failures and shown != f"91{local_phone}":
            problems.append("phone")
        if "location" in changed and not same_location(str(header.get("location") or ""), location):
            problems.append("location")
        if problems:
            report["failed"].append(f"contact (saved, but the profile still shows a different {', '.join(problems)})")
        else:
            report["updated"].append(f"contact ({', '.join(changed)})")

    def _choose_country_code(self, page: Any, country: str, dial: str) -> bool:
        trigger = '[data-testid="phone-input-area-code-combobox-trigger"]'
        if not click_checked(page, trigger):
            return False
        time.sleep(1.2)
        if not click_checked(page, f'[data-testid="phone-input-area-code-combobox-option-{country}"]'):
            return False
        time.sleep(1.0)
        form = evaluate_read(page, _CONTACT_FORM_JS)
        return dial in str((form or {}).get("code") or "")

    def _choose_location(self, page: Any, location: str) -> bool:
        """Type the city and take Indeed's own entry for it; False when it offers no exact one."""
        selector = '[data-testid="location-input-autocomplete-input"]'
        box = page.locator(selector)
        box.fill("")
        if not click_checked(page, selector):
            return False
        box.press_sequentially(location.split(",")[0].strip(), delay=90)
        time.sleep(3.0)
        if not click_checked(page, '[role="option"]', location):
            return False
        time.sleep(1.0)
        return same_location(str(box.input_value() or ""), location)

    def _save_contact(self, page: Any) -> bool:
        if not click_checked(page, '[data-testid="contact-info-save"]'):
            return False
        # Leaving the page too early could cut the save off: wait for the form to close. The caller
        # then checks the profile itself, so a form that stays open is found out there.
        self._wait_for_url(page, "/edit/contact", present=False, timeout_s=20)
        time.sleep(1.5)
        return True

    # --- preferences ---

    def _sync_preferences(
        self,
        page: Any,
        titles: list[str],
        job_types: list[str],
        answers: dict[str, Any] | None,
        report: dict[str, list[str]],
        unattended: bool = False,
    ) -> None:
        """Fill the preference sections that are still empty. A section with any value is left as it is."""
        prefs = self._read_preferences(page)
        if not prefs.get("read_ok"):
            report["failed"].append("preferences (the Preferences tab did not open)")
            return
        wanted: dict[str, Any] = {
            "job_titles": titles,
            "remote": desired_remote_choice(answers),
            "job_types": job_types,
            "relocation": desired_relocation_choice(answers),
        }
        sources = {
            "job_titles": "no search.roles in config.yaml",
            "remote": "no work-mode answers in answers.yaml",
            "job_types": "no platforms.indeed.profile_job_types in config.yaml",
            "relocation": "no willing_to_relocate answer in answers.yaml",
        }
        for key, value in wanted.items():
            name = key.replace("_", " ")
            if prefs.get(key):
                report["in_place"].append(name)
                continue
            if not value:
                report["skipped"].append(f"{name} ({sources[key]})")
                continue
            if self._fill_preference(page, key, value):
                report["updated"].append(name)
            else:
                self._close_editor(page)
                report["failed"].append(f"{name} (not saved)")

        if prefs.get("available_immediately"):
            report["in_place"].append("availability")
        elif not desired_available_now(answers):
            report["skipped"].append("availability (answers.yaml does not say available immediately)")
        elif unattended:
            report["skipped"].append("availability (off; only turned on when you run `python main.py profiles` yourself)")
        elif prefs.get("available_immediately") is None:
            report["failed"].append("availability (switch not found)")
        else:
            switch = '[data-testid="availability-toggle"]'
            clicked = click_checked(page, switch)
            time.sleep(2.0)
            now = self._read_preferences(page, navigate=False) if clicked else {}
            if now.get("available_immediately"):
                report["updated"].append("availability")
            else:
                report["failed"].append("availability (switch did not turn on)")

    def _open_editor(self, page: Any, key: str, label: str) -> bool:
        """Open one preference editor and make sure it is that one (a click can land on a neighbour)."""
        words = _PREF_SECTIONS[key]["save"]
        for _attempt in range(2):
            if not click_checked(page, f"button[aria-label={css_quote(label)}]"):
                return False
            time.sleep(2.5)
            editor = evaluate_read(page, _EDITOR_JS) or {}
            saves = [str(s).lower() for s in editor.get("save_labels") or []]
            if editor.get("open") and len(saves) == 1 and words in saves[0]:
                return True
            self._close_editor(page)
        return False

    def _close_editor(self, page: Any) -> None:
        """Leave an open editor without saving (its Back button)."""
        try:
            editor = evaluate_read(page, _EDITOR_JS, tries=1) or {}
            if editor.get("open"):
                click_checked(page, '[data-testid="modal-back-button"]')
                time.sleep(2.0)
        except Exception as exc:
            if exc.__class__.__name__ == "CaptchaOrBlockError":
                raise

    def _save_editor(self, page: Any, key: str) -> bool:
        words = _PREF_SECTIONS[key]["save"]
        editor = evaluate_read(page, _EDITOR_JS) or {}
        saves = [str(s) for s in editor.get("save_labels") or []]
        if len(saves) != 1 or words not in saves[0].lower():
            return False
        if not click_checked(page, f"button[aria-label={css_quote(saves[0])}]"):
            return False
        for _ in range(14):  # up to about 20 s: the editor closes once Indeed has saved
            time.sleep(1.5)
            if not (evaluate_read(page, _EDITOR_JS) or {}).get("open"):
                return True
        return False

    def _fill_preference(self, page: Any, key: str, value: Any) -> bool:
        """Fill one EMPTY preference section and save it. True only when the tab then shows a value."""
        prefs = self._read_preferences(page, navigate=False)
        label = prefs.get("open_buttons", {}).get(key) or f"Add {_PREF_SECTIONS[key]['open']}"
        if not label.lower().startswith("add ") or prefs.get(key):
            return False  # the section is not empty (any more): never edit what is there
        if not self._open_editor(page, key, label):
            return False
        if key == "job_titles":
            done = self._type_job_titles(page, list(value))
        elif key == "job_types":
            done = self._tick_job_types(page, list(value))
        else:
            done = self._pick_radio(page, str(value))
        if not done or not self._save_editor(page, key):
            return False
        for _ in range(8):  # the tab can take a moment to show what was saved
            if self._read_preferences(page, navigate=False).get(key):
                return True
            time.sleep(1.5)
        return False

    def _pick_radio(self, page: Any, text: str) -> bool:
        if not click_checked(page, '[role="radio"]', text):
            return False
        time.sleep(0.8)
        editor = evaluate_read(page, _EDITOR_JS) or {}
        return any(r.get("on") and _norm(r.get("text")) == _norm(text) for r in editor.get("radios") or [])

    def _tick_job_types(self, page: Any, wanted: list[str]) -> bool:
        editor = evaluate_read(page, _EDITOR_JS) or {}
        state = {_norm(c.get("text")): bool(c.get("on")) for c in editor.get("checks") or []}
        for name in wanted:
            if _norm(name) not in state:
                return False
            if state[_norm(name)]:
                continue
            if not click_checked(page, f'[role="checkbox"][aria-label={css_quote(name)}]'):
                return False
            time.sleep(0.6)
        editor = evaluate_read(page, _EDITOR_JS) or {}
        on = {_norm(c.get("text")) for c in editor.get("checks") or [] if c.get("on")}
        return on == {_norm(n) for n in wanted}

    def _type_job_titles(self, page: Any, titles: list[str]) -> bool:
        """One row per title: type it, take Indeed's own suggestion when it has that exact title."""
        for index, title in enumerate(titles[:INDEED_MAX_JOB_TITLES]):
            row = f'[data-testid="preferred-job-titles-row-{index}-input-autocomplete-input"]'
            if index > 0:
                if not click_checked(page, "button", "Add another"):
                    return False
                time.sleep(1.5)
            box = page.locator(row)
            if not click_checked(page, row):
                return False
            box.fill(title)
            # Suggestions only open on a real key press: retype the last letter.
            page.keyboard.press("End")
            page.keyboard.press("Backspace")
            time.sleep(0.4)
            page.keyboard.type(title[-1])
            time.sleep(3.0)
            if _norm(box.input_value()) != _norm(title):
                box.fill(title)
                time.sleep(0.8)
            editor = evaluate_read(page, _EDITOR_JS) or {}
            options = [o for o in editor.get("options") or [] if str(o).strip()]
            if sum(1 for o in options if _norm(o) == _norm(title)) == 1:
                click_checked(page, '[role="option"]', title)
                time.sleep(1.5)
            elif options:
                page.keyboard.press("Tab")  # keep the typed title; the open list would cover "Add another"
                time.sleep(0.6)
            if _norm(box.input_value()) != _norm(title):
                return False
        editor = evaluate_read(page, _EDITOR_JS) or {}
        typed = [_norm(t) for t in editor.get("titles") or [] if _norm(t)]
        return typed == [_norm(t) for t in titles[:INDEED_MAX_JOB_TITLES]]
