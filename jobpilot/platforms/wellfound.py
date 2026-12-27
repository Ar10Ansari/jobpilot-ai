"""Wellfound discovery, note-plus-apply flow, and profile updater."""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any, Iterator
from urllib.parse import quote_plus

from jobpilot.facts import claimed, degree_field, education_span, school_key
from jobpilot.config import first_filled, get_exclude_terms, is_fill_me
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
    JobPosting,
    PlatformAdapter,
    is_grounded_resume_skill,
    ordered_resume_skills,
    skills_match,
)
from jobpilot.roles import non_ai_roles
from jobpilot.safety import check_page_safety
from jobpilot.tailor import TailoredContent, extract_recruiter_email
from jobpilot.tracker import compute_url_hash

logger = get_logger("platforms.wellfound")

_WELLFOUND_NOISE_PREFIXES = (
    "we read your resume",
    "34 things on it",
    "add them in one click",
    "ready to interview",
    "discover",
    "startups",
)

# The application form is a ReactModal. A job page also carries the help widget's container,
# a hidden and empty <div role="dialog"> that comes earlier in the document, so a bare
# role="dialog" lookup returns that container and every field of the form looks missing.
# Tried in this order; only a visible match counts.
_APPLICATION_DIALOG_SELECTORS = (
    'div[role="dialog"]:has(button:has-text("Send application"))',
    'div.ReactModal__Content[role="dialog"]',
    'div[role="dialog"][aria-modal="true"]',
    'form:has(button:has-text("Send application"))',
)
_DIALOG_WAIT_ATTEMPTS = 6  # the form is drawn a moment after the click
_DIALOG_CLOSE_SELECTOR = 'button[aria-label="Close"], button:has-text("Cancel")'


def _clean_wellfound_description(raw: str) -> str:
    """Strip Wellfound top-navbar & resume-upsell banner noise from extracted text."""
    lines = [ln.strip() for ln in (raw or "").splitlines()]
    cleaned: list[str] = []
    skipping_nav = True
    for ln in lines:
        ll = ln.lower()
        if not ln:
            if not skipping_nav and cleaned and cleaned[-1] != "":
                cleaned.append("")
            continue
        if skipping_nav and (
            ll in ("home", "profile", "jobs", "applied", "messages", "review", "dismiss", "ready to interview", "discoverstartups", "discover", "startups")
            or any(ll.startswith(p) for p in _WELLFOUND_NOISE_PREFIXES)
        ):
            continue
        skipping_nav = False
        cleaned.append(ln)
    return "\n".join(cleaned).strip()


def _wellfound_role_slug(role: str) -> str:
    """Map target AI/GenAI/Full-Stack role strings to valid Wellfound /role/ URL slugs."""
    rl = (role or "").lower()
    if any(k in rl for k in ("full stack", "full-stack", "fullstack")):
        return "full-stack-engineer"
    if "backend" in rl or "back-end" in rl or "back end" in rl:
        return "backend-engineer"
    if "frontend" in rl or "front-end" in rl or "front end" in rl:
        return "frontend-engineer"
    if "software" in rl:
        return "software-engineer"
    if re.search(r"(?<![a-z])(ai|aiml|genai|generative|llms?|prompt)(?![a-z])", rl):
        return "ai-engineer"
    return re.sub(r"[^a-z0-9]+", "-", rl).strip("-") or "ai-engineer"


def build_wellfound_search_url(role: str, location: str) -> str:
    """Build a working Wellfound role/location discovery URL (Wellfound ignores ?query= on /jobs)."""
    slug = _wellfound_role_slug(role)
    loc_l = (location or "").strip().lower()
    if "remote" in loc_l:
        return f"https://wellfound.com/role/r/{slug}"
    loc_slug = re.sub(r"[^a-z0-9]+", "-", loc_l).strip("-") or "india"
    return f"https://wellfound.com/role/l/{slug}/{loc_slug}"


def _build_wellfound_discovery_urls(roles: list[str], locations: list[str]) -> list[tuple[str, str]]:
    """Build a deduplicated list of (url, location_label) pairs covering target AI & full-stack roles."""
    urls: list[tuple[str, str]] = []
    seen: set[str] = set()

    def _add(url: str, loc_label: str) -> None:
        if url not in seen:
            seen.add(url)
            urls.append((url, loc_label))

    for role in roles:
        for loc in locations:
            _add(build_wellfound_search_url(role, loc), loc)

    # Supplement with Full-Stack / Software & AI-filtered general feeds if target_candidates is not yet met.
    others = non_ai_roles(roles)
    if others and len(others) == len(roles):
        return urls  # those feeds are for AI and full-stack work, which was not asked for
    has_india = any("india" in (l or "").lower() for l in locations)
    has_remote = any("remote" in (l or "").lower() for l in locations)
    if has_india:
        _add("https://wellfound.com/role/l/full-stack-engineer/india", "India")
        _add("https://wellfound.com/location/india", "India")
    if has_remote:
        _add("https://wellfound.com/role/r/full-stack-engineer", "Remote")
        _add("https://wellfound.com/remote", "Remote")
    return urls


def _is_general_wellfound_feed(url: str) -> bool:
    return url.rstrip("/").endswith(("/location/india", "/remote"))


def _matches_ai_or_fullstack_hint(title: str) -> bool:
    return bool(
        re.search(
            r"\b(ai|genai|generative|llm|prompt|rag|agent|agentic|full[\s-]?stack)\b",
            title or "",
            re.I,
        )
    )


class WellfoundAdapter(PlatformAdapter):
    platform = "wellfound"

    def _ensure_logged_in(self, page: Any) -> None:
        url = (page.url or "").lower()
        if "/login" in url or "/signup" in url:
            raise RuntimeError("Wellfound session is not logged in. Sign in inside Chrome (`python main.py chrome`).")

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
        target_candidates = int((config.get("search") or {}).get("target_candidates_per_platform", 25))
        max_pages = max(1, int((config.get("search") or {}).get("max_pages_per_query", 1)))
        known_hashes = set(config.get("_known_url_hashes") or ())
        yielded_count = 0
        seen_urls: set[str] = set()

        for search_url, location in _build_wellfound_discovery_urls(roles, locations):
            if yielded_count >= target_candidates:
                break
            try:
                logger.info("Wellfound search (%s): %s", location, search_url)
                page.goto(search_url, wait_until="domcontentloaded")
                time.sleep(2.5)
                check_page_safety(page, self.platform)
                self._ensure_logged_in(page)

                for _scroll in range(max(0, max_pages - 1)):
                    try:
                        page.evaluate("window.scrollBy(0, 1600)")
                        time.sleep(1.0)
                    except Exception:
                        break

                links = page.locator('a[href*="/jobs/"]')
                total_links = links.count()
                candidate_urls: list[tuple[str, str]] = []
                for idx in range(min(total_links, max(max_jobs_per_query * 4 * max_pages, 60))):
                    try:
                        el = links.nth(idx)
                        href = (el.get_attribute("href", timeout=2000) or "").split("?")[0]
                        if not href or not re.search(r"/jobs/\d+", href):
                            continue
                        full_url = f"https://wellfound.com{href}" if href.startswith("/") else href
                        if full_url in seen_urls or full_url.rstrip("/") == "https://wellfound.com/jobs" or compute_url_hash(full_url) in known_hashes:
                            continue
                        raw_text = (el.inner_text(timeout=2000) or "").strip()
                    except Exception as exc:
                        logger.debug("Skipping stale Wellfound link #%d: %s", idx, exc)
                        continue
                    title = next((ln.strip() for ln in raw_text.splitlines() if ln.strip()), "")
                    if not title:
                        continue
                    excl = find_excluded_title_term(title, exclude_title_terms)
                    if excl:
                        logger.info("Wellfound discovery skipped (role_not_target, matched %r): %s", excl, title)
                        continue
                    if is_senior_title(title, senior_keywords):
                        continue
                    if _is_general_wellfound_feed(search_url) and not _matches_ai_or_fullstack_hint(title):
                        continue
                    seen_urls.add(full_url)
                    candidate_urls.append((full_url, title))
                    if len(candidate_urls) >= max_jobs_per_query:
                        break
            except Exception as exc:
                if exc.__class__.__name__ == "CaptchaOrBlockError":
                    raise
                logger.warning("Wellfound search failed for %s: %s", search_url, exc)
                continue

            for job_url, card_title in candidate_urls:
                if yielded_count >= target_candidates:
                    break
                try:
                    page.goto(job_url, wait_until="domcontentloaded")
                    time.sleep(1.5)
                    check_page_safety(page, self.platform)

                    title = self._first_text(page, ["h1", "h2"]) or card_title
                    excl_full = find_excluded_title_term(title, exclude_title_terms)
                    if excl_full:
                        logger.info("Wellfound discovery skipped (role_not_target, matched %r): %s", excl_full, title)
                        continue
                    company = self._extract_company(page, title)
                    raw_desc = self._first_text(page, ['[data-test="JobDescription"]', "#job-description", "main", "article", "body"])
                    description = _clean_wellfound_description(raw_desc)
                    if not title:
                        continue
                    yielded_count += 1
                    yield JobPosting(
                        platform=self.platform,
                        url=job_url,
                        title=title.strip(),
                        company=company.strip(),
                        location=location,
                        description=description,
                        recruiter_email=extract_recruiter_email(description),
                    )
                except Exception as exc:
                    if exc.__class__.__name__ == "CaptchaOrBlockError":
                        raise
                    logger.warning("Failed reading Wellfound job %s: %s", job_url, exc)
                    continue

    def _extract_company(self, page: Any, title: str) -> str:
        """Extract company name, skipping empty avatar links and falling back to 'Role at Company'."""
        ignore_texts = {"overview", "people", "jobs"}
        try:
            comp_links = page.locator('a[href*="/company/"], a[href*="/companies/"], [data-test="CompanyName"]')
            cnt = comp_links.count()
            for i in range(min(cnt if isinstance(cnt, int) else 0, 8)):
                txt = (comp_links.nth(i).inner_text(timeout=500) or "").strip()
                tl = txt.lower()
                if txt and tl not in ignore_texts and not tl.startswith(("view ", "jobs")):
                    return txt
        except Exception:
            pass
        if " at " in (title or ""):
            return title.rsplit(" at ", 1)[1].strip()
        return self._first_text(page, ["h2"])

    def _first_text(self, page: Any, selectors: list[str]) -> str:
        for sel in selectors:
            try:
                loc = page.locator(sel).first
                if loc.count() > 0:
                    txt = loc.inner_text(timeout=2000).strip()
                    if txt:
                        return txt
            except Exception:
                continue
        return ""

    def _extract_dialog_label(self, dialog: Any, control: Any) -> str:
        """Extract label text for a field inside the Wellfound application modal."""
        try:
            el_id = (control.get_attribute("id") or "").strip()
            if el_id:
                lbl = dialog.locator(f'label[for="{el_id}"]').first
                if lbl.count() > 0:
                    txt = (lbl.inner_text(timeout=300) or "").strip()
                    if txt:
                        return txt.rstrip("* ").strip()
            for attr in ("aria-label", "placeholder"):
                val = (control.get_attribute(attr) or "").strip()
                if val:
                    return val.rstrip("* ").strip()
            txt = str(
                control.evaluate(
                    """el => {
                        let cur = el.parentElement;
                        for (let i = 0; i < 4 && cur; i++) {
                            const lbl = cur.querySelector('label');
                            if (lbl && lbl.innerText.trim()) return lbl.innerText.trim();
                            const t = (cur.innerText || '').trim().split('\\n')[0].trim();
                            if (t && t.length > 3 && t.length < 220) return t;
                            cur = cur.parentElement;
                        }
                        return '';
                    }"""
                )
            ).strip()
            return txt.rstrip("* ").strip()
        except Exception:
            return ""

    def _find_application_dialog(self, page: Any, attempts: int = _DIALOG_WAIT_ATTEMPTS) -> Any | None:
        """The open application form, or None. Never a hidden dialog such as the help widget's."""
        for attempt in range(max(1, attempts)):
            if attempt:
                time.sleep(0.5)
            for sel in _APPLICATION_DIALOG_SELECTORS:
                try:
                    cand = page.locator(sel).first
                    if cand.count() > 0 and cand.is_visible(timeout=300):
                        return cand
                except Exception as exc:
                    logger.debug("Wellfound dialog lookup %r failed: %s", sel, exc)
        return None

    def _is_signup_dialog(self, dialog: Any) -> bool:
        """True for the form a signed-out visitor gets: it asks for a name, an email and a new password."""
        try:
            cnt = dialog.locator('input[type="password"]').count()
            if isinstance(cnt, int) and cnt > 0:
                return True
            txt = dialog.inner_text(timeout=500)
            tl = txt.lower() if isinstance(txt, str) else ""
            return "log in with your account" in tl or "set a password" in tl
        except Exception:
            return False

    def apply(
        self,
        page: Any,
        job: dict[str, Any],
        tailored: TailoredContent,
        form_answerer: FormAnswerer,
        resume_path: Path,
        live: bool = False,
    ) -> ApplyResult:
        page.goto(job["url"], wait_until="domcontentloaded")
        time.sleep(2.0)
        check_page_safety(page, self.platform)
        self._ensure_logged_in(page)

        already_btn = page.locator('button:text-is("Applied")').first
        if already_btn.count() > 0 and already_btn.is_visible(timeout=400):
            return ApplyResult(status="skipped", notes="Already applied on Wellfound")

        # Handle direct external company-site Apply links when Wellfound redirects off-site.
        ext_link = page.locator('a[target="_blank"][href^="http"]:has-text("Apply"), button:has-text("Apply on company"), a:has-text("Apply on website")').first
        if ext_link.count() > 0 and ext_link.is_visible(timeout=400):
            raw_href = ext_link.get_attribute("href")
            href = raw_href.strip().lower() if isinstance(raw_href, str) else ""
            raw_txt = ext_link.inner_text(timeout=300) if hasattr(ext_link, "inner_text") else ""
            el_txt = raw_txt.strip().lower() if isinstance(raw_txt, str) else ""
            is_ext_href = href.startswith("http") and "wellfound.com" not in href
            is_ext_btn = any(k in el_txt for k in ("apply on company", "apply on website", "company site"))
            if is_ext_href or is_ext_btn:
                from jobpilot.platforms.external_apply import apply_on_external_site
                return apply_on_external_site(page, ext_link, job, tailored, form_answerer, resume_path, live=live)

        apply_btn = page.locator('button:has-text("Apply"), a:has-text("Apply")').first
        if apply_btn.count() == 0 or not apply_btn.is_visible(timeout=3000):
            return ApplyResult(status="manual", notes="Wellfound Apply button not found")

        apply_btn.click()
        time.sleep(1.5)
        check_page_safety(page, self.platform)

        dialog = self._find_application_dialog(page)
        if dialog is None:
            return ApplyResult(status="manual", notes="Wellfound application modal did not open")
        if self._is_signup_dialog(dialog):
            # Signed out: this form would create an account. Fill nothing in it.
            try:
                close_btn = dialog.locator(_DIALOG_CLOSE_SELECTOR).first
                if close_btn.count() > 0:
                    close_btn.click()
            except Exception:
                pass
            return ApplyResult(
                status="manual",
                notes="Wellfound requires login: the application form asks to create an account. Sign in to Wellfound in Chrome.",
            )

        try:
            file_inp = dialog.locator('input[type="file"]').first
            if file_inp.count() > 0:
                if live:
                    file_inp.set_input_files(str(resume_path))
                else:
                    logger.info("[DRY-RUN] Would upload resume %s in Wellfound modal", resume_path.name)

            # Handle optional Wellfound location confirmation radio/select inside application modal.
            personal = getattr(form_answerer, "answers", None)
            personal = (personal.get("personal") or {}) if isinstance(personal, dict) else {}
            own_profile = getattr(form_answerer, "profile", None)
            own_profile = own_profile if isinstance(own_profile, dict) else {}
            city = str(first_filled(personal.get("city"), own_profile.get("location")) or "").split(",")[0].strip()
            loc_radio = dialog.locator('input[name="qualification.location.action"][value="living_in"], input[id*="qualification.location.action--living_in"]').first
            if loc_radio.count() > 0:
                try:
                    if not loc_radio.is_checked():
                        loc_radio.check(force=True)
                    loc_inp = dialog.locator('input[id*="qualification.location.locationId-input"]').first
                    if city and loc_inp.count() > 0 and loc_inp.is_visible(timeout=300):
                        loc_inp.click(force=True)
                        loc_inp.fill(city)
                        time.sleep(0.8)
                        opt = page.locator('[class*="select__option"], [id*="-option-"]').first
                        if opt.count() > 0 and opt.is_visible(timeout=500):
                            opt.click()
                except Exception as exc:
                    logger.debug("Wellfound modal location prefill skipped: %s", exc)

            def _close_dialog() -> None:
                close_btn = dialog.locator(_DIALOG_CLOSE_SELECTOR).first
                if close_btn.count() > 0:
                    try:
                        close_btn.click()
                    except Exception:
                        pass

            def _disabled_result() -> ApplyResult:
                try:
                    dlg_text = (dialog.inner_text(timeout=500) or "").lower()
                except Exception:
                    dlg_text = ""
                _close_dialog()
                loc_gated = any(
                    tok in dlg_text
                    for tok in (
                        "does not support the locations",
                        "not accepting applications from your current location",
                        "timezone or relocation constraints",
                    )
                )
                if loc_gated:
                    return ApplyResult(
                        status="skipped",
                        notes="Skipped: Wellfound location/timezone restriction",
                    )
                return ApplyResult(
                    status="manual",
                    notes="Wellfound application inputs disabled (qualification/requirement restriction)",
                )

            def _fill_control(ctrl, value: str, *, is_select: bool = False) -> bool:
                if ctrl.is_disabled() is True:
                    return False
                try:
                    if is_select:
                        ctrl.select_option(label=value)
                    else:
                        ctrl.fill(value)
                    return True
                except Exception as exc:
                    msg = str(exc).lower()
                    if "disabled" in msg or "not enabled" in msg or "timeout" in msg:
                        return False
                    raise

            textareas = dialog.locator("textarea")
            ta_cnt = textareas.count()
            for idx in range(ta_cnt if isinstance(ta_cnt, int) else 0):
                ta = textareas.nth(idx)
                if not ta.is_visible(timeout=300):
                    continue
                if ta.is_disabled() is True:
                    return _disabled_result()
                if idx == 0:
                    ans = tailored.cover_note
                else:
                    label = self._extract_dialog_label(dialog, ta) or "Additional question"
                    ans = form_answerer.answer_question(label, options=None, job_context=job)
                if not _fill_control(ta, ans):
                    return _disabled_result()

            text_inputs = dialog.locator('input[type="text"], input:not([type])')
            ti_cnt = text_inputs.count()
            for idx in range(ti_cnt if isinstance(ti_cnt, int) else 0):
                inp = text_inputs.nth(idx)
                try:
                    inp_id = (inp.get_attribute("id") or "").strip()
                    if inp_id.startswith("react-select-"):
                        continue
                    if not inp.is_visible(timeout=300):
                        continue
                    if inp.is_disabled() is True:
                        return _disabled_result()
                    cur_val = (inp.input_value() or "").strip()
                    if cur_val:
                        continue
                except Exception:
                    continue
                label = self._extract_dialog_label(dialog, inp)
                if not label:
                    continue
                if any(k in label.lower() for k in ("cover", "note to", "introduce yourself")):
                    ans = tailored.cover_note
                else:
                    ans = form_answerer.answer_question(label, options=None, job_context=job)
                if not _fill_control(inp, ans):
                    return _disabled_result()

            selects = dialog.locator("select")
            sel_cnt = selects.count()
            for idx in range(sel_cnt if isinstance(sel_cnt, int) else 0):
                sel = selects.nth(idx)
                if not sel.is_visible(timeout=300):
                    continue
                if sel.is_disabled() is True:
                    return _disabled_result()
                label = sel.get_attribute("aria-label") or sel.get_attribute("name") or "Dropdown question"
                opts = [sel.locator("option").nth(i).inner_text().strip() for i in range(sel.locator("option").count())]
                ans = form_answerer.answer_question(label, options=opts, job_context=job)
                if not _fill_control(sel, ans, is_select=True):
                    return _disabled_result()

            checkboxes = dialog.locator('input[type="checkbox"]')
            cb_cnt = checkboxes.count()
            for idx in range(cb_cnt if isinstance(cb_cnt, int) else 0):
                cb = checkboxes.nth(idx)
                try:
                    if not cb.is_visible(timeout=200) or cb.is_checked():
                        continue
                    label = self._extract_dialog_label(dialog, cb)
                    ll = label.lower()
                    if any(k in ll for k in ("agree", "confirm", "acknowledge", "terms", "privacy", "consent")):
                        cb.check()
                    elif label:
                        ans = form_answerer.answer_question(label, options=["Yes", "No"], job_context=job)
                        if ans.strip().lower().startswith("yes"):
                            cb.check()
                except ManualRequiredError:
                    raise
                except Exception:
                    continue

            submit_btn = dialog.locator('button:has-text("Send application"), button[type="submit"]').first
            if submit_btn.count() == 0 or not submit_btn.is_visible(timeout=1000):
                return ApplyResult(status="manual", notes="Wellfound Send application button not visible")

            if not live:
                _close_dialog()
                return ApplyResult(
                    status="dry_run_ok",
                    notes="Dry run filled Wellfound note-plus-apply modal without submitting",
                )

            if submit_btn.is_disabled() is True:
                return _disabled_result()

            submit_btn.click()
            time.sleep(2.0)
            check_page_safety(page, self.platform)
            return ApplyResult(status="applied", notes="Submitted via Wellfound note-plus-apply")
        except ManualRequiredError as exc:
            close_btn = dialog.locator(_DIALOG_CLOSE_SELECTOR).first
            if close_btn.count() > 0:
                try:
                    close_btn.click()
                except Exception:
                    pass
            return ApplyResult(status="manual", notes=str(exc), missing_question=exc.question)

    def _select_react_option(self, page: Any, input_sel: str, term: str, exact: bool = False) -> bool:
        """Pick `term` in a react-select. With `exact`, only an option reading exactly that (any case)."""
        try:
            inp = page.locator(input_sel).first
            if inp.count() == 0:
                return False
            try:
                inp.evaluate(
                    """el => {
                        el.scrollIntoView({block: 'center'});
                        const ctrl = el.closest('[class*="control"]') || el.parentElement?.parentElement?.parentElement;
                        if (ctrl) {
                            ctrl.dispatchEvent(new MouseEvent('mousedown', {bubbles: true}));
                        }
                    }"""
                )
            except Exception:
                inp.click(timeout=2000)
            time.sleep(0.5)

            is_readonly = False
            try:
                is_readonly = bool(inp.evaluate("el => el.hasAttribute('readonly') || el.readOnly"))
            except Exception:
                is_readonly = False
            if not is_readonly:
                try:
                    inp.fill(term)
                    time.sleep(0.55)
                except Exception:
                    pass

            if exact:
                options = page.locator('[id^="react-select-"][id*="-option-"], div[class*="select__option"]:visible')
                for i in range(options.count()):
                    option = options.nth(i)
                    if (option.inner_text(timeout=400) or "").strip().casefold() == term.strip().casefold():
                        option.scroll_into_view_if_needed(timeout=1500)
                        option.click(timeout=2000)
                        time.sleep(0.5)
                        return True
                inp.press("Escape")
                return False

            for opt_sel in (
                f'[id^="react-select-"][id*="-option-"]:text-is("{term}")',
                f'[id^="react-select-"][id*="-option-"]:has-text("{term}")',
            ):
                exact_opt = page.locator(opt_sel).first
                if exact_opt.count() > 0 and exact_opt.is_visible(timeout=800):
                    exact_opt.scroll_into_view_if_needed(timeout=1500)
                    exact_opt.click(timeout=2000)
                    time.sleep(0.5)
                    return True

            opt = page.locator('[id^="react-select-"][id*="-option-"], div[class*="select__option"]:visible').first
            if opt.count() > 0 and opt.is_visible(timeout=500):
                opt_txt = (opt.inner_text(timeout=400) or "").strip().lower()
                if not opt_txt or term.lower() in opt_txt:
                    opt.click(timeout=2000)
                    time.sleep(0.5)
                    return True
            inp.press("Escape")
        except Exception:
            pass
        return False

    def _react_is_empty(self, page: Any, input_sel: str) -> bool:
        """True only when the dropdown is there and shows no selection (unreadable counts as filled)."""
        try:
            inp = page.locator(input_sel).first
            if inp.count() == 0:
                return False
            return inp.evaluate(
                """el => {
                    const box = el.closest('[class*="control"]');
                    return !!box && !box.querySelector(
                        '[class*="singleValue"], [class*="single-value"], [class*="multiValue"], [class*="multi-value"]');
                }"""
            ) is True
        except Exception:
            return False

    def _save_textarea_form(self, page: Any, textarea_selector: str) -> bool:
        """Click the Save button Wellfound shows in a textarea's form once its text changes.

        Bio and "What I've built" are not saved on blur: after a change the form shows
        Cancel / Save, and the text is lost on reload unless Save is clicked.
        """
        save_btn = page.locator(f'form:has({textarea_selector}) button:has-text("Save"):visible').first
        cnt = save_btn.count()
        if isinstance(cnt, int) and cnt > 0:
            save_btn.click()
            time.sleep(1.2)
            return True
        return False

    def _add_downshift_chip(self, page: Any, input_sel: str, term: str) -> bool:
        try:
            inp = page.locator(input_sel).first
            if inp.count() == 0:
                return False
            inp.scroll_into_view_if_needed(timeout=2000)
            inp.click(timeout=2000)
            inp.fill(term)
            time.sleep(0.7)
            opts = page.locator('[role="option"]:visible, ul[id*="downshift"] li:visible')
            cnt = opts.count()
            if isinstance(cnt, int) and cnt > 0:
                term_l = term.lower().strip()
                term_compact = re.sub(r"[.\s()/-]+", "", term_l)
                words = [w for w in re.split(r"[.\s()/-]+", term_l) if len(w) >= 2]
                chosen = None
                for idx in range(min(cnt, 6)):
                    cand = opts.nth(idx)
                    if not cand.is_visible(timeout=400):
                        continue
                    cand_txt = (cand.inner_text(timeout=400) or "").strip().lower()
                    cand_compact = re.sub(r"[.\s()/-]+", "", cand_txt)
                    if not cand_txt:
                        chosen = cand
                        break
                    if cand_txt == term_l or term_l in cand_txt or (term_compact and term_compact in cand_compact):
                        chosen = cand
                        break
                    if len(words) >= 2 and all(w in re.sub(r"[.\-]+", " ", cand_txt) for w in words):
                        chosen = cand
                        break
                    if len(words) == 1 and len(term_l) >= 4 and re.search(rf"(?<![a-z0-9]){re.escape(term_l)}(?![a-z0-9])", cand_txt):
                        chosen = cand
                        break
                if chosen is not None:
                    chosen.click(timeout=2000)
                    time.sleep(0.5)
                    return True
            inp.fill("")
        except Exception:
            pass
        return False

    def _set_control(self, page: Any, control_id: str, checked: bool = True) -> None:
        """Check or uncheck a Wellfound control even when its <input> is visually hidden behind a <label>."""
        inp = page.locator(f"#{control_id}").first
        if inp.count() == 0:
            return
        try:
            cur = bool(inp.is_checked())
        except Exception:
            cur = False
        if cur == checked:
            return
        if inp.is_visible(timeout=300):
            if checked:
                inp.check()
            else:
                inp.uncheck()
        else:
            lbl = page.locator(f'label[for="{control_id}"]').first
            if lbl.count() > 0:
                try:
                    lbl.evaluate("el => el.scrollIntoView({block: 'center'})")
                except Exception:
                    lbl.scroll_into_view_if_needed(timeout=2000)
                lbl.click()
            elif not checked:
                inp.uncheck()
        time.sleep(0.45)

    def _check_control(self, page: Any, control_id: str) -> None:
        """Check a Wellfound radio/checkbox even when its <input> is styled visually hidden behind a <label>."""
        self._set_control(page, control_id, checked=True)

    def _apply_resume_review_selectively(
        self,
        page: Any,
        prof: dict[str, Any],
        exclude_terms: list[str] | None = None,
    ) -> int:
        """Selectively confirm unadded resume Education & grounded Skills without duplicating Experience."""
        rev_btn = page.locator('button:has-text("Review")').first
        if rev_btn.count() == 0 or not rev_btn.is_visible(timeout=800):
            return 0
        before_txt = str(page.evaluate("() => document.body.innerText || ''") or "").lower()
        try:
            rev_btn.scroll_into_view_if_needed(timeout=2000)
            rev_btn.click(timeout=2500)
            time.sleep(1.2)
        except Exception:
            return 0

        items = page.evaluate(
            """() => [...document.querySelectorAll('[role="dialog"] input[type="checkbox"][id^="suggestion-"], input[type="checkbox"][id^="suggestion-"]')]
                .map(cb => ({
                    id: cb.id || '',
                    checked: !!cb.checked,
                    text: (cb.closest('label, li, div')?.innerText || '').trim(),
                }))"""
        )
        if not isinstance(items, list) or not items:
            not_now = page.locator('button:has-text("Not now"):visible').last
            if not_now.count() > 0:
                not_now.click()
            return 0

        terms = exclude_terms if exclude_terms is not None else get_exclude_terms()
        before_compact = re.sub(r"[.\s]+", "", before_txt)
        # What the profile already lists under Experience and Education, in the short forms the site shows.
        first_role = str(((prof.get("experience") or [{}])[0]).get("role") or "").lower().split()
        known_entries = [first_role[0] if first_role else "", school_key(((prof.get("education") or [{}])[0]).get("institution"))]
        edu_schools = [
            re.sub(r"[.\s]+", "", str(e.get("institution") or "").lower())
            for e in (prof.get("education") or [])
            if str(e.get("institution") or "").strip()
        ]

        kept_checked = 0
        for item in items:
            cb_id = str(item.get("id") or "").strip()
            txt = str(item.get("text") or "").strip()
            txt_l = txt.lower()
            if not cb_id:
                continue
            if find_excluded_terms(txt, terms):
                try:
                    self._set_control(page, cb_id, checked=False)
                except Exception:
                    pass
                continue
            if cb_id.startswith("suggestion-skill-"):
                skill_name = cb_id.split("-", 3)[-1].strip() if cb_id.count("-") >= 3 else txt.splitlines()[0].strip()
                if is_grounded_resume_skill(skill_name, prof):
                    if not item.get("checked"):
                        try:
                            self._set_control(page, cb_id, checked=True)
                        except Exception:
                            pass
                    kept_checked += 1
                else:
                    try:
                        self._set_control(page, cb_id, checked=False)
                    except Exception:
                        pass
                continue

            # Education / Experience suggestion: keep ONLY missing canonical Education (never duplicate Experience)
            txt_compact = re.sub(r"[.\s]+", "", txt_l)
            is_missing_edu = any(sch and sch in txt_compact and sch not in before_compact for sch in edu_schools)
            already_present = any(k and k in txt_l and k in before_txt for k in known_entries)
            if is_missing_edu and not already_present:
                if not item.get("checked"):
                    try:
                        self._set_control(page, cb_id, checked=True)
                    except Exception:
                        pass
                kept_checked += 1
            else:
                try:
                    self._set_control(page, cb_id, checked=False)
                except Exception:
                    pass

        if kept_checked > 0:
            add_btn = page.locator('button:has-text("Add "):has-text("to profile"):visible, button:has-text("to profile"):visible').last
            if add_btn.count() > 0:
                add_btn.click(timeout=3000)
                time.sleep(1.8)
                return kept_checked
        not_now = page.locator('button:has-text("Not now"):visible').last
        if not_now.count() > 0:
            not_now.click()
            time.sleep(0.5)
        return 0

    def read_profile(self, page: Any) -> dict[str, Any]:
        """Read current Wellfound profile, preferences, culture, and resume tabs."""
        page.goto("https://wellfound.com/profile/edit", wait_until="domcontentloaded")
        time.sleep(2.5)
        check_page_safety(page, self.platform)
        self._ensure_logged_in(page)

        data = page.evaluate(
            """() => ({
                url: location.href,
                name: (document.querySelector('#form-input--name')?.value || '').trim(),
                bio: (document.querySelector('#form-input--bio')?.value || '').trim(),
                website: (document.querySelector('#form-input--onlineBioUrl')?.value || '').trim(),
                linkedin: (document.querySelector('#form-input--linkedinUrl')?.value || '').trim(),
                github: (document.querySelector('#form-input--githubUrl')?.value || '').trim(),
                achievements: (document.querySelector('#form-input--whatIveBuilt')?.value || '').trim(),
                primary_role: (document.querySelector('#form-input--primaryRole .select__single-value, [class*="primaryRole"] [class*="singleValue"]')?.innerText || '').trim(),
                chips: [...document.querySelectorAll('form span.styles_component__lTztY, [class*="skill"] span, [class*="chip"]')].map(s => s.innerText.trim()).filter(Boolean),
                page_text_excerpt: (document.body.innerText || '').slice(0, 5000),
            })"""
        )
        if not isinstance(data, dict):
            data = {}

        for sub_key, sub_url in (
            ("preferences_excerpt", "https://wellfound.com/profile/edit/preferences"),
            ("culture_excerpt", "https://wellfound.com/profile/edit/culture"),
            ("resume_excerpt", "https://wellfound.com/profile/edit/resume"),
        ):
            try:
                page.goto(sub_url, wait_until="domcontentloaded")
                time.sleep(1.5)
                check_page_safety(page, self.platform)
                sub_txt = page.evaluate("() => (document.querySelector('main')?.innerText || document.body.innerText || '').slice(0, 2000)")
                data[sub_key] = str(sub_txt or "")
            except CaptchaOrBlockError:
                raise
            except Exception:
                data[sub_key] = ""

        return data

    def fill_profile(
        self,
        page: Any,
        profile_copy: dict[str, Any],
        fields: list[str] | None = None,
        profile: dict[str, Any] | None = None,
        resume_path: Path | None = None,
        exclude_terms: list[str] | None = None,
        answers: dict[str, Any] | None = None,
        config: dict[str, Any] | None = None,
    ) -> tuple[bool, str]:
        """Update Wellfound sections from your profile, answers.yaml and search.roles.

        Roles, preferences and culture answers are written only where the site has none yet,
        and only from what you configured.
        """
        default_fields = [
            "bio",
            "roles",
            "links",
            "skills",
            "experience",
            "education",
            "projects",
            "preferences",
            "culture",
            "resume",
        ]
        target_fields = set(fields or default_fields)
        terms = get_exclude_terms() if exclude_terms is None else exclude_terms
        prof = profile or {}

        bio = str(profile_copy.get("wellfound_bio") or "")[:160]
        target_roles = [str(r).strip() for r in (((config or {}).get("search") or {}).get("roles") or []) if str(r).strip()]
        own = (answers or {}).get("wellfound") or {}
        career_goal = "" if is_fill_me(own.get("career_goal")) else str(own["career_goal"]).strip()[:150]
        listed = own.get("markets")
        listed = [listed] if isinstance(listed, str) else listed if isinstance(listed, list) else []
        markets = [str(m).strip() for m in listed if not is_fill_me(m)]
        desired_skills = ordered_resume_skills(prof, list(profile_copy.get("naukri_skills") or []))
        if not desired_skills:
            desired_skills = [str(s).strip() for s in (profile_copy.get("naukri_skills") or []) if str(s).strip()]

        hits = find_excluded_terms(
            {"bio": bio, "roles": target_roles, "skills": desired_skills, "profile": prof, "own": [career_goal, *markets]},
            terms,
        )
        if hits:
            raise ExcludedTermError(hits, context="WellfoundAdapter.fill_profile")

        updated_parts: list[str] = []
        failed_parts: list[str] = []

        main_fields = {"bio", "roles", "links", "skills", "experience", "education", "projects"}
        if target_fields & main_fields:
            try:
                page.goto("https://wellfound.com/profile/edit", wait_until="domcontentloaded")
                time.sleep(2.5)
                check_page_safety(page, self.platform)
                self._ensure_logged_in(page)

                if "bio" in target_fields and bio:
                    try:
                        name_val = str(prof.get("name") or "").strip()
                        if name_val:
                            name_inp = page.locator("#form-input--name").first
                            if name_inp.count() > 0:
                                name_inp.fill(name_val)
                                name_inp.press("Tab")
                        bio_box = page.locator('#form-input--bio, textarea[name*="bio"], textarea[id*="bio"]').first
                        bio_box.wait_for(state="visible", timeout=6000)
                        bio_box.click()
                        bio_box.fill(bio)
                        bio_box.press("Tab")
                        time.sleep(0.5)
                        self._save_textarea_form(page, "#form-input--bio")
                        updated_parts.append("bio")
                    except Exception as exc:
                        failed_parts.append(f"bio ({exc})")

                if "roles" in target_fields and target_roles:
                    try:
                        wrote = False
                        primary = "#react-select-form-input--primaryRole-input"
                        if self._react_is_empty(page, primary):
                            # The site's list is closed: take your first search role that it offers.
                            wrote = any(self._select_react_option(page, primary, r, exact=True) for r in target_roles)
                        open_to = "#react-select-form-input--roleIds-input"
                        if self._react_is_empty(page, open_to):
                            for open_role in target_roles:
                                wrote = self._select_react_option(page, open_to, open_role, exact=True) or wrote
                        if wrote:
                            updated_parts.append("roles")
                    except Exception as exc:
                        failed_parts.append(f"roles ({exc})")

                if "links" in target_fields:
                    try:
                        for sel, key in (
                            ("#form-input--onlineBioUrl", "portfolio"),
                            ("#form-input--linkedinUrl", "linkedin"),
                            ("#form-input--githubUrl", "github"),
                        ):
                            val = str(prof.get(key) or "").strip()
                            if not val:
                                continue
                            inp = page.locator(sel).first
                            if inp.count() > 0:
                                inp.fill(val)
                                inp.press("Tab")
                                time.sleep(0.2)
                        updated_parts.append("links")
                    except Exception as exc:
                        failed_parts.append(f"links ({exc})")

                if "skills" in target_fields and desired_skills:
                    try:
                        # Scope strictly to 'Your Skills' container so Open-to-roles chips are never modified.
                        snap = page.evaluate(
                            """() => {
                                const inp = document.querySelector('input[placeholder*="Python, React"]');
                                let cur = inp?.parentElement;
                                while (cur && cur.querySelectorAll('span.styles_component__lTztY').length === 0 && cur.tagName !== 'BODY') {
                                    cur = cur.parentElement;
                                }
                                if (!cur) return [];
                                return [...cur.querySelectorAll('span.styles_component__lTztY')]
                                    .map(s => s.innerText.replace(/[×✕]/g, '').trim())
                                    .filter(Boolean);
                            }"""
                        )
                        existing_raw = [str(x).strip() for x in (snap if isinstance(snap, list) else []) if str(x).strip()]
                        removed_sk = 0
                        kept_skills: list[str] = []
                        for chip_txt in existing_raw:
                            if prof and not is_grounded_resume_skill(chip_txt, prof):
                                removed = page.evaluate(
                                    """(targetTxt) => {
                                        const inp = document.querySelector('input[placeholder*="Python, React"]');
                                        let cur = inp?.parentElement;
                                        while (cur && cur.querySelectorAll('span.styles_component__lTztY').length === 0 && cur.tagName !== 'BODY') {
                                            cur = cur.parentElement;
                                        }
                                        if (!cur) return false;
                                        const sp = [...cur.querySelectorAll('span.styles_component__lTztY')]
                                            .find(s => s.innerText.replace(/[×✕]/g, '').trim().toLowerCase() === String(targetTxt).toLowerCase());
                                        if (!sp) return false;
                                        const rm = sp.querySelector('[role="button"], span[class*="close"], svg') || sp;
                                        rm.click();
                                        return true;
                                    }""",
                                    chip_txt,
                                )
                                if removed:
                                    removed_sk += 1
                                    time.sleep(0.35)
                                    continue
                            kept_skills.append(chip_txt)

                        added_sk = 0
                        for sk in desired_skills:
                            if any(skills_match(sk, ex) for ex in kept_skills):
                                continue
                            if self._add_downshift_chip(
                                page,
                                'input[id^="downshift-"][placeholder*="Python"], input[placeholder*="Python, React"]',
                                sk,
                            ):
                                kept_skills.append(sk)
                                added_sk += 1
                        updated_parts.append(f"skills (+{added_sk}, -{removed_sk})")
                    except Exception as exc:
                        failed_parts.append(f"skills ({exc})")

                if "experience" in target_fields and (prof.get("experience") or []):
                    try:
                        exp_entry = (prof.get("experience") or [])[0]
                        exp_title = str(exp_entry.get("role") or exp_entry.get("title") or "").strip()
                        exp_lines = exp_entry.get("highlights") or exp_entry.get("bullets") or []
                        exp_desc = " ".join(str(b).strip() for b in exp_lines if str(b).strip())[:1000]
                        edit_btn = page.locator('a:has-text("Edit"):below(:text("Your work experience"))').first
                        if edit_btn.count() == 0:
                            edit_btn = page.locator('a:has-text("Edit")').first
                        if edit_btn.count() > 0:
                            edit_btn.click()
                        else:
                            page.locator('a:has-text("+ Add work experience")').first.click()
                        time.sleep(0.8)
                        t_inp = page.locator('#form-input--title, input[name="title"]').first
                        if t_inp.count() > 0 and exp_title:
                            t_inp.fill(exp_title)
                        d_inp = page.locator('#form-input--description, textarea[name="description"]').first
                        if d_inp.count() > 0 and exp_desc:
                            d_inp.fill(exp_desc)
                        save_btn = page.locator('button:has-text("Save"):visible').first
                        if save_btn.count() > 0:
                            save_btn.click()
                            time.sleep(1.0)
                        updated_parts.append("experience")
                    except Exception as exc:
                        failed_parts.append(f"experience ({exc})")

                if "education" in target_fields and (prof.get("education") or []):
                    try:
                        page_txt = str(page.evaluate("() => document.body.innerText || ''") or "").lower()
                        for idx_edu, edu_entry in enumerate(prof.get("education") or []):
                            inst = str(edu_entry.get("institution") or "").strip()
                            deg = str(edu_entry.get("degree") or "").strip()
                            _, end_year, end_month = education_span(edu_entry)
                            end_yr = f"{end_month}/{end_year}" if end_month else end_year
                            if not inst:
                                continue
                            if idx_edu == 0 and inst.lower() in page_txt:
                                edu_edit = page.locator('a:has-text("Edit")').last
                                if edu_edit.count() > 0:
                                    edu_edit.scroll_into_view_if_needed(timeout=2000)
                                    edu_edit.click()
                                    time.sleep(0.6)
                                    if "bachelor of science" in deg.lower():
                                        self._select_react_option(page, "#react-select-form-input--degreeType-input", "Bachelor of Science (BS)")
                                    maj = page.locator('input[name="majors[0]"]').first
                                    if maj.count() > 0 and degree_field(deg):
                                        maj.fill(degree_field(deg))
                                    grad = page.locator('input[placeholder="Graduation"]').first
                                    if grad.count() > 0 and end_yr:
                                        grad.fill(end_yr)
                                    save_btn = page.locator('button:has-text("Save"):visible').first
                                    if save_btn.count() > 0:
                                        save_btn.click()
                                        time.sleep(1.2)
                                continue

                            # If resume review modal has the missing school/skills, apply selectively first.
                            self._apply_resume_review_selectively(page, prof, terms)
                            page_txt = str(page.evaluate("() => document.body.innerText || ''") or "").lower()
                            inst_compact = re.sub(r"[.\s]+", "", inst.lower())
                            if inst.lower() not in page_txt and inst_compact not in re.sub(r"[.\s]+", "", page_txt):
                                add_edu = page.locator('a:has-text("+ Add education")').first
                                if add_edu.count() > 0 and add_edu.is_visible(timeout=800):
                                    add_edu.scroll_into_view_if_needed(timeout=2000)
                                    add_edu.click()
                                    time.sleep(0.8)
                                    maj = page.locator('input[name="majors[0]"]').first
                                    # Guard: never overwrite an already-populated entry if + Add education didn't open blank.
                                    if maj.count() > 0 and (maj.input_value() or "").strip():
                                        cancel_btn = page.locator('button:has-text("Cancel"):visible').first
                                        if cancel_btn.count() > 0:
                                            cancel_btn.click()
                                        continue
                                    school_inp = page.locator('input[placeholder="College / University"]').first
                                    if not self._add_downshift_chip(page, 'input[placeholder="College / University"]', inst):
                                        if school_inp.count() > 0:
                                            school_inp.fill(inst)
                                    # Only a degree type your entry names; anything else is left for you.
                                    deg_term = ""
                                    if "bachelor of science" in deg.lower():
                                        deg_term = "Bachelor of Science (BS)"
                                    elif re.search(r"\b(?:xii|12th|high school|senior secondary)\b", deg, re.I):
                                        deg_term = "High School Diploma"
                                    if deg_term:
                                        self._select_react_option(page, "#react-select-form-input--degreeType-input", deg_term)
                                    if maj.count() > 0 and degree_field(deg):
                                        maj.fill(degree_field(deg))
                                    grad = page.locator('input[placeholder="Graduation"]').first
                                    if grad.count() > 0 and end_yr:
                                        grad.fill(end_yr)
                                    save_btn = page.locator('button:has-text("Save"):visible').first
                                    if save_btn.count() > 0:
                                        save_btn.click()
                                        time.sleep(1.2)
                                    else:
                                        cancel_btn = page.locator('button:has-text("Cancel"):visible').first
                                        if cancel_btn.count() > 0:
                                            cancel_btn.click()
                        updated_parts.append("education")
                    except Exception as exc:
                        failed_parts.append(f"education ({exc})")

                if "projects" in target_fields and (prof.get("projects") or []):
                    try:
                        proj = (prof.get("projects") or [])[0]
                        highlights = " ".join(str(h).strip() for h in (proj.get("highlights") or [])[:3] if str(h).strip())
                        certs = " ".join(str(c).strip() for c in (prof.get("certifications") or []) if str(c).strip())
                        built_text = f"Creator of {proj.get('name') or 'my own projects'} — {highlights} Certifications: {certs}".strip()[:980]
                        built_box = page.locator('#form-input--whatIveBuilt, textarea[name="whatIveBuilt"]').first
                        built_box.wait_for(state="visible", timeout=5000)
                        built_box.click()
                        built_box.fill(built_text)
                        built_box.press("Tab")
                        time.sleep(0.5)
                        self._save_textarea_form(page, "#form-input--whatIveBuilt")
                        updated_parts.append("projects")
                    except Exception as exc:
                        failed_parts.append(f"projects ({exc})")

            except Exception as exc:
                if exc.__class__.__name__ == "CaptchaOrBlockError":
                    raise
                failed_parts.append(f"profile/edit ({exc})")

        if "preferences" in target_fields:
            try:
                page.goto("https://wellfound.com/profile/edit/preferences", wait_until="domcontentloaded")
                time.sleep(2.0)
                check_page_safety(page, self.platform)
                self._ensure_logged_in(page)

                wrote = False
                # These two ask about the US, so only your US-specific answers may answer them.
                logistics = (answers or {}).get("logistics") or {}
                for field, key in (
                    ("requireSponsorship", "require_us_visa_sponsorship"),
                    ("usAuthorized", "work_authorization_us"),
                ):
                    value = {"yes": "true", "true": "true", "no": "false", "false": "false"}.get(
                        str(logistics.get(key, "")).strip().lower()
                    )
                    ids = [f"form-input--{field}--{v}" for v in ("true", "false")]
                    if value and not any(
                        page.locator(f"#{i}").count() > 0 and page.locator(f"#{i}").first.is_checked() for i in ids
                    ):
                        self._check_control(page, f"form-input--{field}--{value}")
                        wrote = True
                sal_inp = page.locator("#form-input--expectedSalary").first
                pay = (answers or {}).get("compensation") or {}
                salary = str(pay.get("wellfound_expected_salary_inr") or pay.get("expected_ctc_inr") or "").strip()
                if salary.isdigit() and int(salary) > 0 and sal_inp.count() > 0 and not (sal_inp.input_value() or "").strip():
                    self._select_react_option(page, "#react-select-form-input--currencyCode-input", "Indian Rupees")
                    sal_inp.click()
                    sal_inp.fill(salary)
                    time.sleep(0.4)
                    sal_save = page.locator('form:has(#form-input--expectedSalary) button:has-text("Save"):visible').first
                    if sal_save.count() > 0 and sal_save.is_visible(timeout=800):
                        sal_save.click()
                    else:
                        sal_inp.press("Enter")
                    time.sleep(1.2)
                    wrote = True
                if wrote:
                    updated_parts.append("preferences")
            except Exception as exc:
                if exc.__class__.__name__ == "CaptchaOrBlockError":
                    raise
                failed_parts.append(f"preferences ({exc})")

        if "culture" in target_fields:
            try:
                page.goto("https://wellfound.com/profile/edit/culture", wait_until="domcontentloaded")
                time.sleep(2.0)
                check_page_safety(page, self.platform)
                self._ensure_logged_in(page)

                wrote = False
                crit = page.locator("#form-input--criteria").first
                if career_goal and crit.count() > 0 and not (crit.input_value() or "").strip():
                    crit.fill(career_goal)
                    crit.press("Tab")
                    wrote = True
                techs = [
                    "Javascript" if t == "JavaScript" else t
                    for t in claimed(prof, ["Python", "JavaScript", "SQL", "Node.js"])
                ]
                for input_sel, terms_to_add in (
                    ("#react-select-form-input--11-input", markets),
                    ("#react-select-form-input--13-input", techs),
                ):
                    if terms_to_add and self._react_is_empty(page, input_sel):
                        for term in terms_to_add:
                            wrote = self._select_react_option(page, input_sel, term, exact=True) or wrote
                time.sleep(0.5)
                if wrote:
                    updated_parts.append("culture")
            except Exception as exc:
                if exc.__class__.__name__ == "CaptchaOrBlockError":
                    raise
                failed_parts.append(f"culture ({exc})")

        if "resume" in target_fields and resume_path and Path(resume_path).exists():
            try:
                page.goto("https://wellfound.com/profile/edit/resume", wait_until="domcontentloaded")
                time.sleep(2.0)
                check_page_safety(page, self.platform)
                self._ensure_logged_in(page)
                file_inp = page.locator('input[type="file"]').first
                if file_inp.count() > 0:
                    file_inp.set_input_files(str(resume_path))
                    time.sleep(2.0)
                    updated_parts.append("resume")
            except Exception as exc:
                if exc.__class__.__name__ == "CaptchaOrBlockError":
                    raise
                failed_parts.append(f"resume ({exc})")

        ok = len(updated_parts) > 0 and not failed_parts
        return ok, f"Updated Wellfound sections: {updated_parts}; Failed: {failed_parts}"
