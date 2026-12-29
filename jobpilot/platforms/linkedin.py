"""LinkedIn discovery (f_E=1,2 & f_AL=true), Easy Apply, profile reader, and profile updater."""

from __future__ import annotations

import base64
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator
from urllib.parse import parse_qs, quote_plus, urlsplit

from jobpilot.browse_bridge import action_may_have_landed
from jobpilot.forms import FormAnswerer, ManualRequiredError, should_tick_checkbox
from jobpilot.logger import get_logger
from jobpilot.matcher import find_excluded_title_term, get_exclude_title_terms
from jobpilot.platforms.base import (
    ApplyResult,
    DiscoveryBudget,
    JobPosting,
    PlatformAdapter,
    css_quote,
    upload_through_chooser,
)
from jobpilot.platforms.external_apply import apply_on_external_site
from jobpilot.platforms.internshala import (
    UnclearQuestionError,
    clean_file_name,
    cv_file_box,
    file_names,
    limit_after_click,
    limit_result,
    names_in_text,
    open_form,
    require_no_captcha,
    require_no_empty_box,
    require_step_button,
    shown_text,
    shows_uploaded_cv,
    stopped_before_submit,
)
from jobpilot.platforms.linkedin_choices import fill_choice_groups
from jobpilot.platforms.submission import unverified
from jobpilot.safety import CaptchaOrBlockError, check_page_safety, is_lost_tab_error
from jobpilot.tailor import TailoredContent, extract_recruiter_email
from jobpilot.tracker import compute_url_hash
from jobpilot.workflow import page_says_job_closed, page_says_you_applied
from jobpilot.platforms.linkedin_choices import fill_choice_groups

# Gives the CV to the input that "Upload resume" opens, without Chrome's file chooser
# (browse 0.5.2 fails there with "Session with given id not found").
_GIVE_RESUME_JS = """async (a) => {
  const btn = [...document.querySelectorAll(':is(dialog[open], [role="dialog"]) :is(button, label)')]
    .find(e => e.offsetWidth && (e.innerText || "").trim().toLowerCase().startsWith("upload resume"));
  if (!btn) return "no-button";
  const proto = HTMLInputElement.prototype, click = proto.click, picker = proto.showPicker;
  let input = null;
  const seen = e => { if (e.target && e.target.type === "file") { input = e.target; e.preventDefault(); } };
  proto.click = function () { if (this.type === "file") { input = this; return; } return click.apply(this, arguments); };
  proto.showPicker = function () { if (this.type === "file") { input = this; return; } return picker.apply(this, arguments); };
  window.addEventListener("click", seen, true);
  try {
    btn.click();
    for (let i = 0; i < 20 && !input; i++) await new Promise(r => setTimeout(r, 100));
  } finally {
    proto.click = click; proto.showPicker = picker;
    window.removeEventListener("click", seen, true);
  }
  if (!input) return "no-input";
  const dt = new DataTransfer();
  dt.items.add(new File([Uint8Array.from(atob(a.data), c => c.charCodeAt(0))], a.name, {type: "application/pdf"}));
  input.files = dt.files;
  input.dispatchEvent(new Event("input", {bubbles: true}));
  input.dispatchEvent(new Event("change", {bubbles: true}));
  return "sent";
}"""

logger = get_logger("platforms.linkedin")

_NO_CV = {"kind": "none", "name": ""}  # no step of the form showed a CV


PAST_WEEK = "r604800"
PAST_MONTH = "r2592000"
_FEW_RESULTS = 10  # fewer cards than this on page 1 of the past week: look at the past month instead
_MAX_CARDS_READ = 60  # a results page holds 25; more than this means the list is an endless feed


@dataclass(frozen=True)
class _Place:
    """Where to search. LinkedIn reads "Remote" as a place name, so remote work is a filter (f_WT=2)."""

    name: str
    geo_id: str = ""
    remote: bool = False


def _search_place(location: str) -> _Place:
    """Turn a configured location ("India", "Remote", "Worldwide", a city) into a LinkedIn place."""
    text = (location or "").strip().lower()
    remote = bool(re.search(r"\bremote\b|\bwork from home\b|\bwfh\b", text))
    if re.search(r"\b(?:worldwide|global|globally|anywhere|everywhere)\b", text):
        return _Place("Worldwide", "92000000", True)
    if re.search(r"\bunited states\b|\busa\b", text):
        return _Place("United States", "103644278", remote)
    if remote or text == "india":
        return _Place("India", "102713980", remote)
    return _Place((location or "").strip())


def build_linkedin_search_url(
    role: str,
    location: str,
    exp_levels: str = "1,2",
    easy_apply: bool = True,
    page_num: int = 1,
    posted: str = PAST_WEEK,
) -> str:
    """LinkedIn jobs search URL: place and remote filter, entry level, recent postings, newest first."""
    place = _search_place(location)
    url = (
        f"https://www.linkedin.com/jobs/search/"
        f"?keywords={quote_plus(role)}&location={quote_plus(place.name)}&f_E={quote_plus(exp_levels)}"
    )
    return url + _search_filters(place, easy_apply, page_num, posted)


def _build_ai_search_url(role: str, location: str, easy_apply: bool, page_num: int, posted: str) -> str:
    """The newer /jobs/search-results/ page reads the place from the words typed, so they carry it too."""
    place = _search_place(location)
    words = f"{role} remote" if place.remote and "remote" not in role.lower() else role
    if place.name.lower() not in words.lower():
        words = f"{words} {place.name}".strip()
    url = f"https://www.linkedin.com/jobs/search-results/?keywords={quote_plus(words)}"
    return url + _search_filters(place, easy_apply, page_num, posted)


def _search_filters(place: _Place, easy_apply: bool, page_num: int, posted: str) -> str:
    out = f"&geoId={place.geo_id}" if place.geo_id else ""
    if place.remote:
        out += "&f_WT=2"
    if easy_apply:
        out += "&f_AL=true"
    if posted:
        out += f"&f_TPR={posted}"
    out += "&sortBy=DD"
    if page_num > 1:
        out += f"&start={(page_num - 1) * 25}"
    return out


# Status lines LinkedIn draws on cards and around the job pane. Read as a title or a company they
# got real jobs rejected ("3 weeks ago" is not a target role), so such a value is never saved.
_LABEL_RE = re.compile(
    r"(?:"
    r"(?:re)?posted\b.*|"
    r"(?:about |over )?(?:\d+|an?|few) (?:second|minute|hour|day|week|month|year)s? ago.*|"
    r"(?:linkedin )?easy apply|apply|save|saved|viewed|new|promoted(?: by .*)?|"
    r"applied(?: (?:on )?\d.*)?|"
    r"be (?:an early applicant|among the first\b.*)|"
    r"(?:over )?\d+\+? (?:applicants?|people clicked apply|notifications?)\b.*|"
    r"how ai search works.*|"
    r"actively (?:recruiting|hiring|reviewing)\b.*|"
    r"\d+ .*\bworks? here|"
    r"selected,.*|"
    r"no longer accepting applications.*|"
    r"responses managed off linkedin|"
    r"\W*"
    r")",
    re.I,
)


def _is_label(text: str) -> bool:
    """True for a LinkedIn status line, or nothing at all: never a job title, company or place."""
    return _LABEL_RE.fullmatch((text or "").strip()) is not None


def _pick(*values: str) -> str:
    """The first line of the first value that is real text and not one of LinkedIn's labels."""
    for value in values:
        line = next((ln.strip() for ln in (value or "").splitlines() if ln.strip()), "")
        if not _is_label(line):
            return line
    return ""


def _card_fields(lines: list[str]) -> tuple[str, str, str]:
    """(title, company, location) from a search card's text lines, with the status lines left out."""
    real: list[str] = []
    for line in lines:
        # The title is there twice: as shown, and for screen readers ("... with verification").
        if _is_label(line) or (len(real) == 1 and line in (real[0], f"{real[0]} with verification")):
            continue
        real.append(line)
    title, company, place = (real + ["", "", ""])[:3]
    return title, company, place


_ABOUT_LINE = "About the job"
# "Nagpur, India \u00b7 3 weeks ago \u00b7 45 applicants": the line under the title in the job pane.
_HEADER_LINE_RE = re.compile(r"\bago\b|\bapplicants?\b|\bclicked apply\b", re.I)

_JOB_PANE_SELECTORS = [
    ".jobs-search__job-details--container",
    ".jobs-search__job-details",
    ".job-view-layout",
    ".jobs-details",
]

# Scrolls the last loaded card's list to its end, so that LinkedIn adds the next cards.
_SCROLL_LIST_JS = """el => {
  el.scrollIntoView({block: 'end'});
  for (let box = el.parentElement; box; box = box.parentElement) {
    if (box.scrollHeight > box.clientHeight + 20 && /(auto|scroll)/.test(getComputedStyle(box).overflowY)) {
      box.scrollTop = box.scrollHeight;
      return true;
    }
  }
  window.scrollTo(0, document.body.scrollHeight);
  return true;
}"""

# The place named in the search box of the results page ("" when the page has no such box).
_SHOWN_PLACE_JS = """() => {
  const boxes = document.querySelectorAll(
    'input[id*="jobs-search-box-location"], input[aria-label*="City, state" i], input[name="location"]');
  for (const box of boxes) if ((box.value || '').trim()) return box.value.trim();
  return '';
}"""


@dataclass
class _Search:
    """One role in one place, kept while its result pages alternate with other searches."""

    role: str
    location: str
    posted: str = PAST_WEEK
    ai_page: bool = False  # LinkedIn sent this search to /jobs/search-results/
    finished: bool = False  # no more result pages worth opening


def _canonical_linkedin_job_url(href: str) -> str:
    match = re.search(r"/jobs/view/(\d+)", href or "")
    if match:
        return f"https://www.linkedin.com/jobs/view/{match.group(1)}/"
    id_match = re.search(r"currentJobId=(\d+)", href or "")
    if id_match:
        return f"https://www.linkedin.com/jobs/view/{id_match.group(1)}/"
    if href.startswith("/"):
        return f"https://www.linkedin.com{href.split('?')[0]}"
    return href.split("?")[0]


_SENT_PHRASES = ("your application was sent", "application sent", "application submitted", "your application has been submitted")


class LinkedInAdapter(PlatformAdapter):
    platform = "linkedin"
    _cv_sent: dict[str, str] = _NO_CV  # which CV this application sends
    _new_cv_box: Any = None  # the file box that was just given the CV

    def _ensure_logged_in(self, page: Any) -> None:
        url = (page.url or "").lower()
        if "/login" in url or "/authwall" in url or "/uas/login" in url:
            raise RuntimeError(
                "LinkedIn session is not logged in. Sign in inside the Chrome window opened by `python main.py chrome`."
            )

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
        plat_cfg = (config.get("platforms") or {}).get("linkedin") or {}
        exp_levels = str(plat_cfg.get("experience_levels", "1,2"))
        easy_apply = bool(plat_cfg.get("easy_apply_only", True))
        exclude_title_terms = get_exclude_title_terms(config)
        max_pages = max(1, int((config.get("search") or {}).get("max_pages_per_query", 1)))
        budget = DiscoveryBudget.of(config)
        self._known_hashes = set(config.get("_known_url_hashes") or ())
        self._seen_urls: set[str] = set()
        self._seen_cards: set[str] = set()
        searches: dict[tuple[str, str], _Search] = {}

        for page_num, role, location in budget.searches(roles, locations, max_pages):
            search = searches.setdefault((role, location), _Search(role, location))
            if search.finished:
                continue
            cards = self._open_results(page, search, page_num, exp_levels, easy_apply)
            if page_num == 1 and not search.finished and len(cards) < _FEW_RESULTS:
                search.posted = PAST_MONTH
                logger.info("LinkedIn: %d cards from the past week; looking at the past month", len(cards))
                cards = self._open_results(page, search, page_num, exp_levels, easy_apply)
            logger.info("LinkedIn found %d candidate cards for %s / %s (p%d)", len(cards), role, location, page_num)
            if not cards:
                search.finished = True
                continue

            results_url = str(getattr(page, "url", "") or "")
            opened = 0
            for idx in range(len(cards)):
                # The cap counts opened cards: known and unwanted ones must not use up the page.
                if budget.done or opened >= max_jobs_per_query:
                    break
                if opened and "/jobs/view/" in str(getattr(page, "url", "") or "").lower() and results_url:
                    try:
                        page.goto(results_url, wait_until="domcontentloaded")
                        time.sleep(2.0)
                        cards = self._load_all_cards(page, easy_apply)
                    except Exception as exc:
                        if is_lost_tab_error(exc):
                            raise
                        logger.debug("Could not return to the LinkedIn results: %s", exc)
                if idx >= len(cards):
                    break
                try:
                    hint = self._wanted_card(cards[idx], exclude_title_terms, budget)
                    if hint is None:
                        continue
                    opened += 1
                    posting = self._read_opened_card(page, cards[idx], hint, location, exclude_title_terms)
                    if posting is None:
                        budget.opened += 1  # it was opened, but there is nothing to save
                        continue
                    budget.count(posting.title, posting.description, posting.location, posting.company)
                except Exception as exc:
                    if isinstance(exc, CaptchaOrBlockError) or is_lost_tab_error(exc):
                        raise
                    logger.warning("Failed reading LinkedIn job card: %s", exc)
                    continue
                yield posting

    def _open_results(self, page: Any, search: _Search, page_num: int, exp_levels: str, easy_apply: bool) -> list[Any]:
        """Open one results page and return its cards; none when it shows another place than asked for."""
        role, location = search.role, search.location
        if search.ai_page:
            url = _build_ai_search_url(role, location, easy_apply, page_num, search.posted)
        else:
            url = build_linkedin_search_url(role, location, exp_levels, easy_apply, page_num, search.posted)
        logger.info("LinkedIn search (p%d): %s | %s -> %s", page_num, role, location, url)
        if not self._goto_results(page, url):
            search.finished = True
            return []
        cards = self._load_all_cards(page, easy_apply)
        if not cards and not search.ai_page and "search-results" in str(getattr(page, "url", "") or "").lower():
            search.ai_page = True
            url = _build_ai_search_url(role, location, easy_apply, page_num, search.posted)
            logger.info("LinkedIn AI-search fallback (p%d): %s", page_num, url)
            if not self._goto_results(page, url):
                search.finished = True
                return []
            cards = self._load_all_cards(page, easy_apply)
        if cards and not self._shows_place(page, _search_place(location)):
            logger.warning("LinkedIn shows results for another place than %r; nothing saved from this search", location)
            search.finished = True
            return []
        return cards

    def _goto_results(self, page: Any, url: str) -> bool:
        """Open a results page; False when it timed out."""
        try:
            page.goto(url, wait_until="domcontentloaded", timeout=30000)
        except Exception as exc:
            if "ERR_ABORTED" in str(exc):  # LinkedIn replaced the address while it was loading
                logger.debug("LinkedIn search redirect aborted the first navigation (%s); continuing", exc)
            elif "timeout" in str(exc).lower():
                logger.warning("LinkedIn search timed out (%s); skipping the rest of this search", exc)
                return False
            else:
                raise
        time.sleep(2.8)
        check_page_safety(page, self.platform)
        self._ensure_logged_in(page)
        return True

    def _shows_place(self, page: Any, place: _Place) -> bool:
        """False only when the results page names another place than the one searched for."""
        wanted = place.name.split(",")[0].strip().lower()
        for attempt in range(2):
            if attempt:
                time.sleep(2.0)  # the search box is filled a moment after the page
            geo = parse_qs(urlsplit(str(getattr(page, "url", "") or "")).query).get("geoId", [""])[0]
            try:
                raw = page.evaluate(_SHOWN_PLACE_JS)
            except Exception as exc:
                if is_lost_tab_error(exc):
                    raise
                raw = ""
            shown = raw.strip().lower() if isinstance(raw, str) else ""
            named = re.search(rf"\b{re.escape(wanted)}\b", shown) is not None  # "India" is not "Indiana"
            if (not shown or named) and (not geo or not place.geo_id or geo == place.geo_id):
                return True
        return False

    def _result_cards(self, page: Any, easy_apply: bool) -> list[Any]:
        # The first selector matches every slot of the list, also those not drawn yet.
        selectors = [
            "li[data-occludable-job-id]",
            "li.jobs-search-results__list-item",
            "div.job-card-container",
            "div[data-job-id]",
            'div[componentkey^="job-card-component-ref-"]',
        ]
        if easy_apply:
            selectors.append('div[role="button"]:has-text("Easy Apply")')
        for sel in selectors:
            loc = page.locator(sel)
            count = loc.count()
            if isinstance(count, int) and count > 0:
                return [loc.nth(i) for i in range(min(count, _MAX_CARDS_READ))]
        return []

    def _load_all_cards(self, page: Any, easy_apply: bool) -> list[Any]:
        """Scroll the results list until no more cards appear (LinkedIn first draws about ten)."""
        cards = self._result_cards(page, easy_apply)
        still = 0
        while cards and still < 2 and len(cards) < _MAX_CARDS_READ:
            try:
                cards[-1].evaluate(_SCROLL_LIST_JS)
            except Exception as exc:
                if is_lost_tab_error(exc):
                    raise
                logger.debug("LinkedIn results list not scrolled: %s", exc)
                break
            time.sleep(0.8)
            more = self._result_cards(page, easy_apply)
            still = 0 if len(more) > len(cards) else still + 1
            if len(more) >= len(cards):
                cards = more
        return cards

    def _card_job_url(self, card: Any) -> str:
        """The job's address, when the card itself carries its number or a link."""
        for attr in ("data-occludable-job-id", "data-job-id", "componentkey"):
            raw = card.get_attribute(attr)
            match = re.search(r"\d{7,}", raw) if isinstance(raw, str) else None
            if match:
                return f"https://www.linkedin.com/jobs/view/{match.group(0)}/"
        link = card.locator('a[href*="/jobs/view/"], a[href*="currentJobId="]').first
        href = link.get_attribute("href") if link.count() > 0 else ""
        return _canonical_linkedin_job_url(href) if isinstance(href, str) and href else ""

    def _is_known(self, job_url: str) -> bool:
        return job_url in self._seen_urls or compute_url_hash(job_url) in self._known_hashes

    def _wanted_card(
        self, card: Any, exclude_title_terms: list[str], budget: DiscoveryBudget
    ) -> tuple[str, str, str, str] | None:
        """(title, company, location, url) of a card worth opening; None for known and unwanted ones."""
        url = self._card_job_url(card)
        if url and self._is_known(url):
            return None
        lines = self._card_lines(card)
        if not lines:  # a slot far down the list is drawn only once it is in view
            card.scroll_into_view_if_needed(timeout=3000)
            time.sleep(0.4)
            lines = self._card_lines(card)
        title, company, place = _card_fields(lines)
        title = _pick(self._first_text(card, ["a.job-card-list__title", "strong"])) or title
        if any("no longer accepting applications" in ln.lower() for ln in lines):
            logger.info("LinkedIn discovery skipped (closed): %s", title)
            return None
        excluded = find_excluded_title_term(title, exclude_title_terms)
        if excluded:
            logger.info("LinkedIn discovery skipped (role_not_target, matched %r): %s", excluded, title)
            return None
        if title and not budget.title_ok(title):
            logger.info("LinkedIn discovery skipped (title does not pass the free checks): %s", title)
            return None
        key = f"{title.lower()}::{company.lower()}"
        if title and key in self._seen_cards:
            return None
        self._seen_cards.add(key)
        return title, company, place, url

    @staticmethod
    def _card_lines(card: Any) -> list[str]:
        text = card.inner_text(timeout=1500)
        return [ln.strip() for ln in text.splitlines() if ln.strip()] if isinstance(text, str) else []

    def _opened_job_url(self, page: Any, card: Any) -> str:
        """The address of the job now open: from the card, the job pane, or the page itself."""
        url = self._card_job_url(card)
        if url:
            return url
        top = page.locator('.job-details-jobs-unified-top-card__job-title a[href*="/jobs/view/"]').first
        href = top.get_attribute("href") if top.count() > 0 else ""
        if not isinstance(href, str) or not href:
            href = page.url if isinstance(page.url, str) else ""
        url = _canonical_linkedin_job_url(href)
        return url if "/jobs/view/" in url else ""

    def _read_opened_card(
        self, page: Any, card: Any, hint: tuple[str, str, str, str], location: str, exclude_title_terms: list[str]
    ) -> JobPosting | None:
        """Open a card and read its job; None when it is known, closed, unwanted or unreadable."""
        card_title, card_company, card_place, card_url = hint
        card.scroll_into_view_if_needed(timeout=3000)
        card.click(timeout=4000)
        time.sleep(1.2)
        check_page_safety(page, self.platform)
        job_url = card_url or self._opened_job_url(page, card)
        if not job_url or self._is_known(job_url):
            return None
        self._seen_urls.add(job_url)

        pane = self._job_pane_text(page)
        pane_title, pane_company, pane_place, pane_desc = self._parse_job_pane(pane)
        title = _pick(
            self._first_text(page, [".job-details-jobs-unified-top-card__job-title", "h1.t-24", "h2.t-24", "h1"]),
            pane_title,
            card_title,
        )
        company_texts = (
            self._first_text(
                page, [".job-details-jobs-unified-top-card__company-name", ".jobs-unified-top-card__company-name"]
            ),
            pane_company,
            self._first_text(card, [".job-card-container__primary-description", ".artdeco-entity-lockup__subtitle"]),
            card_company,
        )
        company = _pick(*company_texts)
        if not title or (not company and any(company_texts)):
            logger.warning("LinkedIn job %s skipped: only page labels were read as its title or company", job_url)
            return None
        if page_says_job_closed(self._pane_header(pane, title)):
            logger.info("LinkedIn discovery skipped (closed): %s", title)
            return None
        excluded = find_excluded_title_term(title, exclude_title_terms)
        if excluded:
            logger.info("LinkedIn discovery skipped (role_not_target, matched %r): %s", excluded, title)
            return None
        top_line = self._first_text(
            page, [".job-details-jobs-unified-top-card__primary-description-container", ".jobs-unified-top-card__bullet"]
        )
        # A remote search says nothing about where the job is; only a named place may stand in for it.
        searched = _search_place(location)
        place = _pick(top_line.split(" \u00b7 ")[0], pane_place, card_place)
        if not place and not searched.remote:
            place = searched.name
        description = (
            self._first_text(
                page,
                [
                    "#job-details",
                    ".jobs-description__content",
                    ".jobs-box__html-content",
                    '[data-testid="expandable-text-box"]',
                ],
            )
            or pane_desc
        )
        poster = self._first_text(page, [".hirer-card__hirer-information", ".jobs-poster__name"])
        return JobPosting(
            platform=self.platform,
            url=job_url,
            title=title,
            company=company,
            location=place[:120],
            description=description.strip(),
            recruiter_email=extract_recruiter_email(description, poster),
        )

    def _job_pane_text(self, page: Any) -> str:
        """Text of the open job. The whole page is the last resort: it carries the search list too."""
        return self._first_text(page, [*_JOB_PANE_SELECTORS, "main"])

    def _pane_header(self, pane: str, title: str) -> str:
        """The lines from the job's title to its description, where LinkedIn says that a job is closed."""
        lines = [ln.strip() for ln in pane.splitlines()]
        end = lines.index(_ABOUT_LINE) if _ABOUT_LINE in lines else len(lines)
        starts = [i for i, ln in enumerate(lines[:end]) if ln == title]
        return "\n".join(lines[starts[-1] : end]) if starts else ""  # else: another card's words

    def _extract_sdui_details(self, page: Any) -> tuple[str, str, str, str]:
        """Title, company, location and description from the 2026 LinkedIn job page."""
        return self._parse_job_pane(self._job_pane_text(page))

    def _parse_job_pane(self, text: str) -> tuple[str, str, str, str]:
        """Read "company / title / place \u00b7 age \u00b7 applicants" above the description.

        The same dot separates words in the search list and the filters, which come first on the
        page. So the last line that carries an age or a number of applicants counts, and a line
        whose neighbours are only labels never does.
        """
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        about = lines.index(_ABOUT_LINE) if _ABOUT_LINE in lines else -1
        desc = "\n".join(lines[about + 1 :]) if about >= 0 else ""
        if f"\n{_ABOUT_LINE}\n" in text:
            desc = text.split(f"\n{_ABOUT_LINE}\n", 1)[1].strip()  # keeps the blank lines

        headers: list[tuple[str, str, str]] = []
        dated: list[tuple[str, str, str]] = []
        for idx, line in enumerate(lines[:about] if about >= 0 else lines):
            if idx < 2 or " \u00b7 " not in line:
                continue
            place, rest = line.split(" \u00b7 ", 1)
            found = (lines[idx - 1], lines[idx - 2], place.strip())
            if any(_is_label(part) for part in found):
                continue
            headers.append(found)
            if _HEADER_LINE_RE.search(rest):
                dated.append(found)
        if dated:
            title, company, place = dated[-1] if about >= 0 else dated[0]
        elif headers:
            title, company, place = headers[0]
        else:
            title = company = place = ""
        return title, company, place, desc

    def _first_text(self, root: Any, selectors: list[str]) -> str:
        for sel in selectors:
            try:
                loc = root.locator(sel).first
                cnt = loc.count()
                if not isinstance(cnt, int) or cnt > 0:
                    txt = loc.inner_text(timeout=2000)
                    if isinstance(txt, str) and txt.strip():
                        return txt.strip()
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
        self._apply_page = page
        self._cv_sent, self._new_cv_box = _NO_CV, None
        job.pop("_cv_sent", None)
        url = job["url"]
        page.goto(url, wait_until="domcontentloaded")
        time.sleep(2.0)
        check_page_safety(page, self.platform)
        self._ensure_logged_in(page)

        # Status lines in the job header only: descriptions and other jobs' cards use the same words.
        body = self._first_text(page, ["body"]) or ""
        body_l = body.lower()
        if page_says_job_closed(body):
            return ApplyResult(status="skipped", notes="LinkedIn job is no longer accepting applications")
        if page_says_you_applied(body):
            return ApplyResult(status="skipped", notes="Already applied on LinkedIn")
        limited = limit_result(page, "LinkedIn")
        if limited is not None:
            return limited

        easy_apply_btn = page.locator(
            'button.jobs-apply-button:has-text("Easy Apply"), button:has-text("Easy Apply"), '
            'button[aria-label*="Easy Apply"], a[aria-label*="Easy Apply"]'
        ).first
        if easy_apply_btn.count() == 0 or not easy_apply_btn.is_visible(timeout=2500):
            ext_apply_btn = page.locator(
                'button[aria-label*="Apply on company"], a[aria-label*="Apply on company"], '
                'button.jobs-apply-button:has-text("Apply"), a.jobs-apply-button:has-text("Apply"), '
                'a[href*="/safety/go/"]:has-text("Apply"), button:text-is("Apply"), a:text-is("Apply")'
            ).first
            if ext_apply_btn.count() > 0 and ext_apply_btn.is_visible(timeout=2000):
                return apply_on_external_site(
                    page, ext_apply_btn, job, tailored, form_answerer, resume_path, live=live
                )
            return ApplyResult(status="manual", notes="Apply button not available on LinkedIn job page")

        stopped = open_form(page, job, easy_apply_btn, site="LinkedIn")
        if stopped is not None:
            return stopped

        modal = page.locator('div.jobs-easy-apply-modal, dialog[open], div[role="dialog"]').first
        if modal.count() == 0:
            return ApplyResult(status="failed", notes="Easy Apply modal did not open")

        try:
            last_signature = ""
            for _ in range(10):
                check_page_safety(page, self.platform)
                filled_questions = self._handle_modal_step(
                    modal, job, tailored, form_answerer, resume_path, live=live
                )
                last_signature = self._modal_step_signature(modal)

                submit_btn = modal.locator('button:has-text("Submit application")').first
                if submit_btn.count() > 0 and submit_btn.is_visible(timeout=500):
                    require_no_empty_box(modal)
                    if not live:
                        self._dismiss_modal(page, modal)
                        return ApplyResult(
                            status="dry_run_ok",
                            notes="Dry run reached LinkedIn Easy Apply final Submit step without submitting",
                        )
                    before = self._submit_proof(page)
                    require_no_captcha(page, self.platform)  # it may have come while the form was filled
                    job["_cv_sent"] = self._cv_sent
                    stopped = limit_result(page, "LinkedIn") or stopped_before_submit(job)
                    if stopped is not None:
                        self._dismiss_modal(page, modal)
                        return stopped
                    return self._submit_easy_apply(page, submit_btn, before)

                next_btn = modal.locator(
                    'button:has-text("Next"), button:has-text("Review"), button[aria-label*="Continue"]'
                ).first
                if next_btn.count() > 0 and next_btn.is_visible(timeout=500):
                    require_step_button(next_btn)
                    next_btn.click()
                    time.sleep(1.2)
                    self._check_inline_validation_errors(modal, filled_questions)
                    new_signature = self._modal_step_signature(modal)
                    if new_signature == last_signature:
                        first_q = filled_questions[0] if filled_questions else "LinkedIn Easy Apply step validation"
                        raise ManualRequiredError(
                            first_q,
                            "LinkedIn Easy Apply step could not advance (validation or missing required input)",
                        )
                    continue

                return ApplyResult(
                    status="manual",
                    notes="Easy Apply modal had neither Next/Review nor Submit button",
                )

            return ApplyResult(status="manual", notes="Exceeded Easy Apply step limit")
        except UnclearQuestionError as exc:
            self._dismiss_modal(page, modal)
            return exc.result("LinkedIn Easy Apply")
        except ManualRequiredError as exc:
            self._dismiss_modal(page, modal)
            return ApplyResult(status="manual", notes=str(exc), missing_question=exc.question)

    def _submit_easy_apply(self, page: Any, submit_btn: Any, before: set[str]) -> ApplyResult:
        """Click Submit and wait for LinkedIn's confirmation.

        Once the click may have gone through nothing may escape from here: the job would stay
        queued, or be tried again in a new tab, and be sent a second time.
        """
        label = "LinkedIn Easy Apply Submit"
        try:
            submit_btn.click()
        except Exception as exc:
            if not action_may_have_landed(exc):
                raise  # the click never started, so nothing was sent
            logger.warning("LinkedIn: the browser gave no answer to the Submit click; reading the page")
        try:
            for _wait in range(4):
                time.sleep(2.0)
                check_page_safety(page, self.platform)
                if self._submit_proof(page) - before:
                    return ApplyResult(status="applied", notes="Submitted via LinkedIn Easy Apply")
                limited = limit_after_click(page, label)
                if limited is not None:
                    return limited
        except CaptchaOrBlockError as exc:
            return unverified(label, f"a safety check appeared ({exc.reason})")
        except Exception as exc:
            logger.warning("Could not confirm the LinkedIn submission: %s", exc)
            return unverified(label, "the page could not be read afterwards")
        return unverified(label)

    def _modal_step_signature(self, modal: Any) -> str:
        try:
            return str(
                modal.evaluate(
                    """m => [...m.querySelectorAll('input:not([type=hidden]), select, textarea')]
                        .map(e => `${e.tagName}:${e.id}:${e.getAttribute('aria-label') || ''}`).join('|')"""
                )
            )
        except Exception:
            return ""

    def _check_inline_validation_errors(self, modal: Any, filled_questions: list[str]) -> None:
        try:
            err_loc = modal.locator('[role="alert"], .artdeco-inline-feedback--error, [class*="error"]')
            err_texts: list[str] = []
            for i in range(min(err_loc.count(), 6)):
                txt = (err_loc.nth(i).inner_text(timeout=200) or "").strip()
                if txt:
                    err_texts.append(txt)
            combined = " | ".join(err_texts)
            if not combined:
                return
            if any(k in combined.lower() for k in ("whole number", "valid number", "numeric", "decimal", "larger than", "required", "invalid")):
                exp_q = next((x for x in filled_questions if "experience" in x.lower() or "year" in x.lower()), "")
                ctc_q = next((x for x in filled_questions if "salary" in x.lower() or "ctc" in x.lower()), "")
                if exp_q and ("larger than" in combined.lower() or not ctc_q):
                    raise ManualRequiredError(exp_q, f"LinkedIn validation rejected experience input: {combined}")
                if ctc_q and re.search(r"whole\s*number|valid\s*number|numeric|decimal", combined, re.I):
                    raise ManualRequiredError(ctc_q, "numeric expected CTC required")
                fallback_q = filled_questions[0] if filled_questions else "Expected CTC"
                reason = "numeric expected CTC required" if fallback_q == "Expected CTC" else combined
                raise ManualRequiredError(fallback_q, reason)
        except ManualRequiredError:
            raise
        except Exception:
            pass

    def _give_resume_in_page(self, page: Any, resume_path: Path) -> bool:
        """Put the file into the upload control from inside the page. True when the page took it."""
        try:
            data = base64.b64encode(resume_path.read_bytes()).decode("ascii")
            result = page.evaluate(_GIVE_RESUME_JS, {"data": data, "name": resume_path.name})
        except Exception as exc:
            logger.warning("In-page resume upload failed: %s", exc)
            return False
        if result != "sent":
            logger.warning("In-page resume upload not done: %s", result)
        return result == "sent"

    def _attach_resume(self, modal: Any, resume_path: Path, live: bool) -> None:
        """Upload the CV on the resume step, or note which stored one LinkedIn would send.

        LinkedIn keeps earlier uploads and pre-selects one of them, so a failed upload would send
        that older file. self._cv_sent says what goes out; the check before Submit compares it.
        """
        box = cv_file_box(modal)
        if not live:
            if box is not None:
                logger.info("[DRY-RUN] Would upload resume %s in LinkedIn Easy Apply modal", resume_path.name)
            return
        own = clean_file_name(resume_path.name)
        uploaded = {"kind": "uploaded", "name": str(resume_path)}
        if self._cv_sent == uploaded:
            names = file_names(modal)
            if names and own not in names:
                raise ManualRequiredError("", "LinkedIn shows another CV than the one uploaded; not submitting")
            return
        if box is not None:
            try:
                box.set_input_files(str(resume_path))
            except Exception as exc:
                if is_lost_tab_error(exc):
                    raise
                logger.warning("Resume upload failed on LinkedIn: %s", exc)
                raise ManualRequiredError(
                    "", "LinkedIn did not take the CV upload; not submitting with an older stored CV"
                ) from exc
            self._cv_sent, self._new_cv_box = uploaded, box
            return
        text = shown_text(modal)
        names = names_in_text(text)
        if not names:
            return  # no CV on this step
        # Being listed does not make a file the selected one: upload even when this name shows.
        offered = "upload resume" in text.lower()
        if offered and self._upload_resume_by_control(modal, resume_path, names.count(own)):
            self._cv_sent = uploaded
            return
        if set(names) == {own} or (own in names and self._pick_resume(modal, resume_path.name)):
            self._cv_sent = {"kind": "stored", "name": resume_path.name}
            return
        if offered or re.fullmatch(r"cv_job_\d+\.pdf", resume_path.name, flags=re.IGNORECASE):
            # No question to answer, so this becomes an apply-by-hand kit.
            raise ManualRequiredError(
                "", "LinkedIn would send another stored CV, not the one chosen for this job; not submitting"
            )
        # LinkedIn takes no upload here. The check before Submit refuses a CV you did not see on the list.
        self._cv_sent = {"kind": "stored", "name": next((n for n in names if n != own), "")}

    def _confirm_upload(self, modal: Any, resume_path: Path) -> None:
        """After an upload into a file box: LinkedIn must show the file, and send that one."""
        box, self._new_cv_box = self._new_cv_box, None
        if box is None:
            return
        shown = shows_uploaded_cv(modal, box, resume_path.name)
        if not shown or self._pick_resume(modal, resume_path.name) is False:
            raise ManualRequiredError("", "LinkedIn does not show the uploaded CV as the chosen one; not submitting")
        logger.info("Uploaded resume %s in LinkedIn Easy Apply modal", resume_path.name)

    @staticmethod
    def _pick_resume(modal: Any, name: str) -> bool | None:
        """Select the stored CV with exactly this name. None: the step has no such choice."""
        radio = modal.locator(f'input[type="radio"][aria-label={css_quote(name)}]')
        found = radio.count()
        if not isinstance(found, int) or found == 0:
            return None
        if found > 1:
            return False  # cannot tell the new entry from the old one
        if not radio.is_checked():
            radio.check()
        return bool(radio.is_checked())

    def _upload_resume_by_control(self, modal: Any, resume_path: Path, before: int = 0) -> bool:
        """True only when a NEW entry with this CV's name shows after the upload."""
        page = getattr(modal, "page", None) or getattr(self, "_apply_page", None)
        if page is None:
            return False

        def arrived() -> bool:
            return file_names(modal).count(clean_file_name(resume_path.name)) > before

        selector = ':is(dialog[open], [role="dialog"]) :is(button, label)'
        # Right after the step appears the browser can drop its session while the page is still
        # changing. Hand the file over in the page, or upload the same CV again: neither submits.
        for attempt in range(1, 4):
            try:
                upload_through_chooser(page, selector, resume_path, text="Upload resume", starts=True)
                break
            except Exception as exc:
                logger.warning("Resume upload through the file chooser failed (try %d of 3): %s", attempt, exc)
                time.sleep(3)
                if arrived():  # never send the file twice
                    break
                if attempt == 1 and self._give_resume_in_page(page, resume_path):
                    break
        else:
            return False
        for _ in range(10):
            if arrived():
                if self._pick_resume(modal, resume_path.name) is False:
                    return False
                logger.info("Uploaded resume %s in LinkedIn Easy Apply modal", resume_path.name)
                return True
            time.sleep(1)
        return False

    def _handle_modal_step(
        self,
        modal: Any,
        job: dict[str, Any],
        tailored: TailoredContent,
        form_answerer: FormAnswerer,
        resume_path: Path,
        live: bool = False,
    ) -> list[str]:
        filled_questions: list[str] = []
        self._attach_resume(modal, resume_path, live)
        self._confirm_upload(modal, resume_path)

        groups = modal.locator("div.jobs-easy-apply-form-section__grouping, div.fb-dash-form-element")
        if groups.count() > 0:
            for idx in range(groups.count()):
                q = self._fill_group_element(groups.nth(idx), job, tailored, form_answerer)
                if q:
                    filled_questions.append(q)
            return filled_questions

        # 2026 LinkedIn SDUI modal uses direct inputs/selects/fieldsets without legacy grouping classes.
        selects = modal.locator("select")
        sel_cnt = selects.count()
        for idx in range(sel_cnt if isinstance(sel_cnt, int) else 0):
            select_el = selects.nth(idx)
            if not select_el.is_visible(timeout=200):
                continue
            raw_val = select_el.input_value()
            current_val = raw_val.strip() if isinstance(raw_val, str) else ""
            if current_val and not re.search(r"select", current_val, re.I):
                continue
            label = self._extract_control_label(modal, select_el)
            if not label:
                continue
            options = [
                select_el.locator("option").nth(i).inner_text().strip()
                for i in range(select_el.locator("option").count())
            ]
            options = [o for o in options if o and o.lower() not in ("select an option", "--select--")]
            if not options:
                continue
            answer = form_answerer.answer_question(label, options=options, job_context=job)
            select_el.select_option(label=answer)
            filled_questions.append(label)

        filled_questions.extend(fill_choice_groups(modal, job, form_answerer))

        fieldsets = modal.locator("fieldset")
        fs_cnt = fieldsets.count()
        for idx in range(fs_cnt if isinstance(fs_cnt, int) else 0):
            fs = fieldsets.nth(idx)
            radios = fs.locator('input[type="radio"]')
            rad_cnt = radios.count()
            if not isinstance(rad_cnt, int) or rad_cnt == 0:
                continue
            if any(radios.nth(i).is_checked() for i in range(rad_cnt)):
                continue
            label = self._extract_control_label(modal, fs)
            if not label:
                continue
            opt_labels: list[str] = []
            for r_idx in range(rad_cnt):
                r = radios.nth(r_idx)
                r_id = r.get_attribute("id")
                opt_txt = ""
                if r_id:
                    lbl = fs.locator(f'label[for="{r_id}"]').first
                    if lbl.count() > 0:
                        opt_txt = lbl.inner_text().strip()
                if not opt_txt:
                    opt_txt = (r.get_attribute("value") or "").strip()
                if opt_txt:
                    opt_labels.append(opt_txt)
            if not opt_labels:
                continue
            answer = form_answerer.answer_question(label, options=opt_labels, job_context=job)
            matched = False
            for r_idx in range(rad_cnt):
                r = radios.nth(r_idx)
                r_id = r.get_attribute("id")
                lbl = fs.locator(f'label[for="{r_id}"]').first if r_id else None
                txt = lbl.inner_text().strip() if (lbl and lbl.count() > 0) else (r.get_attribute("value") or "")
                if txt.strip().lower() == answer.strip().lower():
                    if lbl and lbl.count() > 0:
                        lbl.click()
                    else:
                        r.check()
                    matched = True
                    break
            if not matched:
                raise ManualRequiredError(label, f"Could not click matched radio option {answer!r}")
            filled_questions.append(label)

        text_inputs = modal.locator(
            'input[type="text"], input[type="number"], input[type="tel"], input[type="email"], textarea'
        )
        ti_cnt = text_inputs.count()
        for idx in range(ti_cnt if isinstance(ti_cnt, int) else 0):
            inp = text_inputs.nth(idx)
            if not inp.is_visible(timeout=200):
                continue
            raw_val = inp.input_value()
            current_val = raw_val.strip() if isinstance(raw_val, str) else ""
            if current_val:
                continue
            label = self._extract_control_label(modal, inp)
            if not label:
                continue
            if "cover" in label.lower() or "summary" in label.lower() or "note" in label.lower():
                inp.fill(tailored.cover_note)
            else:
                input_type = (inp.get_attribute("type") or "text").lower()
                answer = form_answerer.answer_question(
                    label,
                    options=None,
                    job_context=job,
                    numeric_only=(input_type == "number"),
                )
                inp.fill(answer)
            filled_questions.append(label)

        checkboxes = modal.locator('input[type="checkbox"]')
        cb_cnt = checkboxes.count()
        for idx in range(cb_cnt if isinstance(cb_cnt, int) else 0):
            cb = checkboxes.nth(idx)
            try:
                if not cb.is_visible(timeout=200) or cb.is_checked():
                    continue
                label = self._extract_control_label(modal, cb)
                required = cb.get_attribute("required") is not None or cb.get_attribute("aria-required") == "true"
                if should_tick_checkbox(label, required, form_answerer):
                    cb.check()
                    filled_questions.append(label)
            except ManualRequiredError:
                raise
            except Exception as exc:
                if is_lost_tab_error(exc):
                    raise
                continue  # if it is required, the check before Submit finds it
        return filled_questions

    def _submit_proof(self, page: Any) -> set[str]:
        """Confirmation markers showing now: sent wording in a dialog, or the job's own Applied status."""
        found: set[str] = set()
        try:
            dialogs = page.locator('dialog[open], div[role="dialog"]')
            count = dialogs.count()
            for i in range(min(count, 4) if isinstance(count, int) else 0):
                text = str(dialogs.nth(i).inner_text(timeout=1000) or "").lower()
                found.update(p for p in _SENT_PHRASES if p in text)
        except Exception:
            pass
        body = self._first_text(page, ["body"])
        if page_says_you_applied(body):
            found.add("applied-status")
        return found

    def _extract_control_label(self, modal: Any, control: Any) -> str:
        try:
            aria_label = (control.get_attribute("aria-label") or "").strip()
            if aria_label:
                return aria_label.replace("Required", "").rstrip("* ").strip()
            el_id = (control.get_attribute("id") or "").strip()
            if el_id:
                lbl = modal.locator(f'label[for="{el_id}"]').first
                if lbl.count() > 0:
                    txt = lbl.inner_text(timeout=200).strip()
                    if txt:
                        return txt.replace("Required", "").rstrip("* ").strip()
            txt = str(
                control.evaluate(
                    """el => {
                        const leg = el.querySelector && el.querySelector('legend');
                        if (leg && leg.innerText.trim()) return leg.innerText.trim();
                        let cur = el.parentElement;
                        for (let i = 0; i < 4 && cur; i++) {
                            const t = (cur.innerText || '').trim().split('\\n')[0].trim();
                            if (t && t.length > 3 && !/^\\d+\\s*(of|\\/)\\s*\\d+/.test(t)) return t;
                            cur = cur.parentElement;
                        }
                        return '';
                    }"""
                )
            ).strip()
            return txt.replace("Required", "").rstrip("* ").strip()
        except Exception:
            return ""

    def _fill_group_element(
        self,
        group: Any,
        job: dict[str, Any],
        tailored: TailoredContent,
        form_answerer: FormAnswerer,
    ) -> str:
        label = self._extract_group_label(group)
        if not label:
            return ""

        select_el = group.locator("select").first
        if select_el.count() > 0 and select_el.is_visible(timeout=300):
            options = [
                select_el.locator("option").nth(i).inner_text().strip()
                for i in range(select_el.locator("option").count())
            ]
            options = [o for o in options if o and o.lower() not in ("select an option", "--select--")]
            answer = form_answerer.answer_question(label, options=options, job_context=job)
            select_el.select_option(label=answer)
            return label

        radios = group.locator('input[type="radio"]')
        if radios.count() > 0:
            if any(radios.nth(i).is_checked() for i in range(radios.count())):
                return ""
            opt_labels = []
            for r_idx in range(radios.count()):
                r = radios.nth(r_idx)
                r_id = r.get_attribute("id")
                opt_txt = ""
                if r_id:
                    lbl = group.locator(f'label[for="{r_id}"]').first
                    if lbl.count() > 0:
                        opt_txt = lbl.inner_text().strip()
                if not opt_txt:
                    opt_txt = (r.get_attribute("value") or "").strip()
                if opt_txt:
                    opt_labels.append(opt_txt)
            answer = form_answerer.answer_question(label, options=opt_labels, job_context=job)
            matched = False
            for r_idx in range(radios.count()):
                r = radios.nth(r_idx)
                r_id = r.get_attribute("id")
                lbl = group.locator(f'label[for="{r_id}"]').first if r_id else None
                txt = lbl.inner_text().strip() if (lbl and lbl.count() > 0) else (r.get_attribute("value") or "")
                if txt.strip().lower() == answer.strip().lower():
                    if lbl and lbl.count() > 0:
                        lbl.click()
                    else:
                        r.check()
                    matched = True
                    break
            if not matched:
                raise ManualRequiredError(label, f"Could not click matched radio option {answer!r}")
            return label

        text_input = group.locator('input[type="text"], input[type="number"], input[type="tel"], input[type="email"], textarea').first
        if text_input.count() > 0 and text_input.is_visible(timeout=300):
            current_val = (text_input.input_value() or "").strip()
            if current_val:
                return ""
            if "cover" in label.lower() or "summary" in label.lower() or "note" in label.lower():
                text_input.fill(tailored.cover_note)
            else:
                input_type = (text_input.get_attribute("type") or "text").lower()
                answer = form_answerer.answer_question(
                    label,
                    options=None,
                    job_context=job,
                    numeric_only=(input_type == "number"),
                )
                text_input.fill(answer)
            return label
        return ""

    def _extract_group_label(self, group: Any) -> str:
        for sel in ("label", "legend", "span.t-14", "span.fb-dash-form-element__label"):
            try:
                loc = group.locator(sel).first
                if loc.count() > 0:
                    txt = loc.inner_text(timeout=300).strip()
                    if txt:
                        return txt.replace("Required", "").strip()
            except Exception:
                continue
        return ""

    def _dismiss_modal(self, page: Any, modal: Any) -> None:
        try:
            dismiss = modal.locator('button[aria-label="Dismiss"], button:has-text("Cancel")').first
            if dismiss.count() > 0:
                dismiss.click()
                time.sleep(0.5)
                discard = page.locator('button:has-text("Discard")').first
                if discard.count() > 0 and discard.is_visible(timeout=1000):
                    discard.click()
        except Exception:
            pass

    def read_profile(self, page: Any) -> dict[str, Any]:
        """Read current LinkedIn profile fields for before/after comparison."""
        page.goto("https://www.linkedin.com/in/me/", wait_until="domcontentloaded")
        time.sleep(3.0)
        check_page_safety(page, self.platform)
        self._ensure_logged_in(page)

        headline = self._first_text(
            page,
            [
                "div.text-body-medium.break-words",
                ".pv-text-details__left-panel .text-body-medium",
                "main section:first-of-type div.text-body-medium",
            ],
        )
        about = self._first_text(
            page,
            [
                'section:has(#about) .pv-shared-text-with-see-more',
                'section:has(#about) span[aria-hidden="true"]',
                'section:has(#about) .inline-show-more-text',
            ],
        )
        skills = self._first_text(page, ['section:has(#skills)'])
        experience = self._first_text(page, ['section:has(#experience)'])
        projects = self._first_text(page, ['section:has(#projects)'])
        certifications = self._first_text(page, ['section:has(#licenses_and_certifications)'])
        main_text = self._first_text(page, ["main"])
        if not headline and main_text:
            lines = [ln.strip() for ln in main_text.splitlines() if ln.strip()]
            for i, ln in enumerate(lines):
                if ln in ("He/Him", "She/Her", "They/Them") and i + 1 < len(lines):
                    headline = lines[i + 1]
                    break
            if not headline and len(lines) >= 2:
                headline = lines[1]
        if not about and main_text and "\nAbout\n" in main_text:
            seg = main_text.split("\nAbout\n", 1)[1]
            for stop in ("\nTop skills", "\nActivity", "\nExperience", "\nShow all"):
                if stop in seg:
                    seg = seg.split(stop, 1)[0]
            about = seg.strip()[:2000]
        if not skills and main_text and "Top skills" in main_text:
            seg = main_text.split("Top skills", 1)[1]
            for stop in ("\nActivity", "\nExperience", "\nEducation"):
                if stop in seg:
                    seg = seg.split(stop, 1)[0]
            skills = seg.strip()[:1000]

        return {
            "url": page.url,
            "headline": headline,
            "about": about,
            "skills_raw": skills[:2000],
            "experience_raw": experience[:2500],
            "projects_raw": projects[:1500],
            "certifications_raw": certifications[:1000],
            "page_text_excerpt": main_text[:4500],
        }

    def fill_profile(
        self,
        page: Any,
        profile_copy: dict[str, Any],
        fields: list[str] | None = None,
    ) -> tuple[bool, str]:
        target_fields = set(fields or ["headline", "about"])
        headline = profile_copy.get("linkedin_headline", "")
        about = profile_copy.get("linkedin_about", "")
        skills = profile_copy.get("linkedin_top_skills") or profile_copy.get("naukri_skills", [])
        updated_parts: list[str] = []
        manual_parts: list[str] = []

        page.goto("https://www.linkedin.com/in/me/", wait_until="domcontentloaded")
        time.sleep(2.5)
        check_page_safety(page, self.platform)
        self._ensure_logged_in(page)

        if "headline" in target_fields:
            try:
                edit_intro = page.locator(
                    'a[aria-label*="Edit intro"], button[aria-label*="Edit intro"], a[href*="/edit/intro/"]'
                ).first
                if edit_intro.count() == 0:
                    raise RuntimeError("Edit intro control not found")
                edit_intro.click()
                time.sleep(2.0)
                dlg = page.locator('dialog[open], div[role="dialog"]').first
                headline_input = dlg.locator(
                    '[contenteditable="true"][aria-label*="Headline"], input[id*="headline"], textarea[id*="headline"]'
                ).first
                if headline_input.count() == 0:
                    raise RuntimeError("Headline input not found")
                headline_input.click()
                headline_input.fill(headline[:220])
                save_btn = dlg.locator('button:has-text("Save")').first
                if save_btn.count() == 0:
                    raise RuntimeError("Headline Save button not found")
                save_btn.click()
                try:
                    dlg.wait_for(state="hidden", timeout=8000)
                except Exception:
                    page.goto("https://www.linkedin.com/in/me/", wait_until="domcontentloaded")
                time.sleep(2.0)
                updated_parts.append("headline")
            except Exception as exc:
                if exc.__class__.__name__ == "CaptchaOrBlockError":
                    raise
                try:
                    page.keyboard.press("Escape")
                    time.sleep(0.5)
                except Exception:
                    pass
                print(f"\n[LinkedIn Headline] Selector fallback -> paste manually ({exc}):\n{headline}\n")
                manual_parts.append("headline")

        if "about" in target_fields:
            try:
                # Ensure any prior modal/toast dialog is dismissed before opening About.
                if page.locator("dialog[open]").count() > 0:
                    page.goto("https://www.linkedin.com/in/me/", wait_until="domcontentloaded")
                    time.sleep(2.5)
                edit_about = page.locator(
                    'a[aria-label*="Edit about"], button[aria-label*="Edit about"], a[href*="/edit/forms/summary/"], #about ~ div button[aria-label*="Edit"], section:has(#about) button[aria-label*="Edit"]'
                ).first
                if edit_about.count() == 0:
                    raise RuntimeError("About edit control not found")
                edit_about.click()
                time.sleep(2.0)
                dlg = page.locator('dialog[open], div[role="dialog"]').first
                about_box = dlg.locator('[contenteditable="true"], textarea').first
                if about_box.count() == 0:
                    raise RuntimeError("About editor not found")
                about_box.click()
                about_box.fill(about)
                save_btn = dlg.locator('button:has-text("Save")').first
                if save_btn.count() == 0:
                    raise RuntimeError("About Save button not found")
                save_btn.click()
                try:
                    dlg.wait_for(state="hidden", timeout=8000)
                except Exception:
                    pass
                time.sleep(2.0)
                updated_parts.append("about")
            except Exception as exc:
                if exc.__class__.__name__ == "CaptchaOrBlockError":
                    raise
                try:
                    page.keyboard.press("Escape")
                    time.sleep(0.5)
                except Exception:
                    pass
                print(f"\n[LinkedIn About] Selector fallback -> paste manually ({exc}):\n{about}\n")
                manual_parts.append("about")

        if "skills" in target_fields:
            print(f"\n[LinkedIn Top 15 Skills] Paste manually from data/profile_copy.md:\n{', '.join(skills)}\n")
            manual_parts.append("skills (paste manually)")

        return len(updated_parts) > 0 and not manual_parts, (
            f"Updated: {updated_parts}; Manual/Paste: {manual_parts}"
        )
