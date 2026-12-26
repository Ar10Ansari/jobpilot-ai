"""LinkedIn discovery (f_E=1,2 & f_AL=true), Easy Apply, profile reader, and profile updater."""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any, Iterator
from urllib.parse import quote_plus

from jobpilot.forms import FormAnswerer, ManualRequiredError, should_tick_checkbox
from jobpilot.logger import get_logger
from jobpilot.matcher import find_excluded_title_term, get_exclude_title_terms
from jobpilot.platforms.base import ApplyResult, JobPosting, PlatformAdapter, upload_through_chooser
from jobpilot.platforms.external_apply import apply_on_external_site
from jobpilot.platforms.linkedin_choices import fill_choice_groups
from jobpilot.safety import check_page_safety
from jobpilot.tailor import TailoredContent, extract_recruiter_email
from jobpilot.tracker import compute_url_hash
from jobpilot.workflow import page_says_job_closed, page_says_you_applied

logger = get_logger("platforms.linkedin")


def build_linkedin_search_url(
    role: str,
    location: str,
    exp_levels: str = "1,2",
    easy_apply: bool = True,
    page_num: int = 1,
) -> str:
    """Build a LinkedIn jobs search URL with entry-level, pagination, and optional Easy Apply filters."""
    url = (
        f"https://www.linkedin.com/jobs/search/"
        f"?keywords={quote_plus(role)}&location={quote_plus(location)}&f_E={quote_plus(exp_levels)}"
    )
    if easy_apply:
        url += "&f_AL=true"
    if page_num > 1:
        url += f"&start={(page_num - 1) * 25}"
    return url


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
        target_candidates = int((config.get("search") or {}).get("target_candidates_per_platform", 25))
        max_pages = max(1, int((config.get("search") or {}).get("max_pages_per_query", 1)))
        known_hashes = set(config.get("_known_url_hashes") or ())

        yielded_count = 0
        seen_urls: set[str] = set()
        seen_card_keys: set[str] = set()

        for role in roles:
            if yielded_count >= target_candidates:
                break
            for location in locations:
                if yielded_count >= target_candidates:
                    break
                ai_search_mode = False
                for page_num in range(1, max_pages + 1):
                    if yielded_count >= target_candidates:
                        break
                    if not ai_search_mode:
                        search_url = build_linkedin_search_url(role, location, exp_levels, easy_apply, page_num=page_num)
                        logger.info("LinkedIn search (p%d): %s | %s -> %s", page_num, role, location, search_url)
                        try:
                            page.goto(search_url, wait_until="domcontentloaded", timeout=30000)
                        except Exception as nav_exc:
                            msg = str(nav_exc)
                            if "ERR_ABORTED" in msg:
                                logger.debug("LinkedIn search redirect aborted initial navigation (%s); continuing...", nav_exc)
                            elif "Timeout" in msg or "timeout" in msg:
                                logger.warning("LinkedIn search navigation timed out (%s); skipping remaining pages for %s | %s", nav_exc, role, location)
                                break
                            else:
                                raise
                        time.sleep(2.5)
                        check_page_safety(page, self.platform)
                        self._ensure_logged_in(page)
                    else:
                        pg_btn = page.locator(f'button:text-is("{page_num}"), button:has-text("Next")').first
                        if pg_btn.count() > 0 and pg_btn.is_visible(timeout=800):
                            pg_btn.click()
                            time.sleep(2.8)
                        else:
                            kw_q = f"{role} {location}".strip() if location.lower() not in role.lower() else role
                            try:
                                page.goto(
                                    f"https://www.linkedin.com/jobs/search-results/?keywords={quote_plus(kw_q)}&start={(page_num - 1) * 25}",
                                    wait_until="domcontentloaded",
                                    timeout=30000,
                                )
                            except Exception as nav_exc:
                                if "Timeout" in str(nav_exc) or "timeout" in str(nav_exc):
                                    logger.warning("LinkedIn AI-search pagination timed out (%s); moving on", nav_exc)
                                    break
                                raise
                            time.sleep(2.8)

                    # Scroll results rail to trigger lazy-loaded LinkedIn job cards beyond the first 10.
                    try:
                        page.evaluate(
                            """() => {
                                const rail = document.querySelector('.jobs-search-results-list, [class*="jobs-search-results-list"], main');
                                if (rail) rail.scrollTop = rail.scrollHeight;
                            }"""
                        )
                        time.sleep(0.8)
                    except Exception:
                        pass

                    card_selectors = [
                        "li.jobs-search-results__list-item",
                        "div.job-card-container",
                        "li[data-occludable-job-id]",
                        "div[data-job-id]",
                        'div[componentkey^="job-card-component-ref-"]',
                    ]
                    if easy_apply:
                        card_selectors.append('div[role="button"]:has-text("Easy Apply")')

                    def _collect_cards() -> list[Any]:
                        for sel in card_selectors:
                            loc = page.locator(sel)
                            cnt = loc.count()
                            if isinstance(cnt, int) and cnt > 0:
                                return [loc.nth(i) for i in range(min(cnt, max_jobs_per_query))]
                        return []

                    cards = _collect_cards()
                    if not cards and "search-results" in (str(getattr(page, "url", "")) or "").lower() and not ai_search_mode:
                        kw_q = f"{role} {location}".strip() if location.lower() not in role.lower() else role
                        ai_url = f"https://www.linkedin.com/jobs/search-results/?keywords={quote_plus(kw_q)}"
                        if page_num > 1:
                            ai_url += f"&start={(page_num - 1) * 25}"
                        logger.info("LinkedIn AI-search fallback (p%d): %s", page_num, ai_url)
                        page.goto(ai_url, wait_until="domcontentloaded")
                        time.sleep(3.2)
                        ai_search_mode = True
                        cards = _collect_cards()

                    logger.info("LinkedIn found %d candidate cards for %s / %s (p%d)", len(cards), role, location, page_num)
                    if not cards:
                        break
                    current_search_url = str(getattr(page, "url", "") or search_url)
                    for idx_c, card in enumerate(cards):
                        if yielded_count >= target_candidates:
                            break
                        if idx_c > 0 and "/jobs/view/" in (str(getattr(page, "url", "")) or "").lower() and current_search_url:
                            try:
                                page.goto(current_search_url, wait_until="domcontentloaded")
                                time.sleep(2.0)
                                cards = _collect_cards()
                                if idx_c >= len(cards):
                                    break
                                card = cards[idx_c]
                            except Exception:
                                pass
                        try:
                            card_lines = [
                                ln.strip()
                                for ln in (card.inner_text(timeout=1500) or "").splitlines()
                                if ln.strip() and not ln.strip().startswith("Selected,")
                            ]
                            card_title = self._first_text(card, ["a.job-card-list__title", "strong"]) or (
                                card_lines[0] if card_lines else ""
                            )
                            excl = find_excluded_title_term(card_title, exclude_title_terms)
                            if excl:
                                logger.info("LinkedIn discovery skipped (role_not_target, matched %r): %s", excl, card_title)
                                continue

                            card_company_hint = (
                                card_lines[2] if len(card_lines) > 2 and card_lines[1] == card_lines[0]
                                else (card_lines[1] if len(card_lines) > 1 else "")
                            )
                            card_key = f"{card_title.lower()}::{card_company_hint.lower()}"
                            if card_title and card_key in seen_card_keys:
                                continue
                            if card_title:
                                seen_card_keys.add(card_key)

                            # Skip pre-known URLs if componentkey or href is already visible on the card
                            ck_attr = card.get_attribute("componentkey")
                            if isinstance(ck_attr, str):
                                m_ck = re.search(r"job-card-component-ref-(\d{7,})", ck_attr)
                                if m_ck:
                                    ck_url = f"https://www.linkedin.com/jobs/view/{m_ck.group(1)}"
                                    if ck_url in seen_urls or compute_url_hash(ck_url) in known_hashes:
                                        continue
                            pre_link = card.locator('a[href*="/jobs/view/"], a[href*="currentJobId="]').first
                            if pre_link.count() > 0:
                                raw_pre = pre_link.get_attribute("href")
                                pre_url = _canonical_linkedin_job_url(raw_pre) if isinstance(raw_pre, str) else ""
                                if pre_url and (pre_url in seen_urls or compute_url_hash(pre_url) in known_hashes):
                                    continue

                            card.scroll_into_view_if_needed(timeout=3000)
                            card.click(timeout=4000)
                            time.sleep(1.2)
                            check_page_safety(page, self.platform)

                            link_el = card.locator('a[href*="/jobs/view/"], a[href*="currentJobId="]').first
                            raw_href = link_el.get_attribute("href") if link_el.count() > 0 else ""
                            href = raw_href if isinstance(raw_href, str) else ""
                            if not href:
                                top_link = page.locator('.job-details-jobs-unified-top-card__job-title a[href*="/jobs/view/"]').first
                                if top_link.count() > 0:
                                    top_href = top_link.get_attribute("href")
                                    href = top_href if isinstance(top_href, str) else ""
                            if not href:
                                page_url = page.url
                                href = page_url if isinstance(page_url, str) else ""
                            job_url = _canonical_linkedin_job_url(href)
                            if not job_url or "/jobs/view/" not in job_url or job_url in seen_urls or compute_url_hash(job_url) in known_hashes:
                                continue

                            sdui_title, sdui_company, sdui_loc, sdui_desc = self._extract_sdui_details(page)
                            raw_title = self._first_text(
                                page,
                                [
                                    ".job-details-jobs-unified-top-card__job-title",
                                    "h1.t-24",
                                    "h2.t-24",
                                    "h1",
                                ],
                            )
                            if raw_title and re.match(r"^\d+\s+notifications?$", raw_title.strip(), re.I):
                                raw_title = ""
                            title = raw_title or sdui_title or card_title
                            excl_full = find_excluded_title_term(title, exclude_title_terms)
                            if excl_full:
                                logger.info("LinkedIn discovery skipped (role_not_target, matched %r): %s", excl_full, title)
                                continue
                            company = (
                                self._first_text(
                                    page,
                                    [
                                        ".job-details-jobs-unified-top-card__company-name",
                                        ".jobs-unified-top-card__company-name",
                                    ],
                                )
                                or sdui_company
                                or self._first_text(card, [".job-card-container__primary-description", ".artdeco-entity-lockup__subtitle"])
                                or card_company_hint
                            )
                            loc_text = (
                                self._first_text(
                                    page,
                                    [
                                        ".job-details-jobs-unified-top-card__primary-description-container",
                                        ".jobs-unified-top-card__bullet",
                                    ],
                                )
                                or sdui_loc
                                or location
                            )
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
                                or sdui_desc
                            )
                            poster_contact = self._first_text(
                                page,
                                [
                                    ".hirer-card__hirer-information",
                                    ".jobs-poster__name",
                                ],
                            )

                            if not title:
                                continue
                            seen_urls.add(job_url)
                            yielded_count += 1
                            yield JobPosting(
                                platform=self.platform,
                                url=job_url,
                                title=title.strip(),
                                company=company.strip(),
                                location=loc_text.strip()[:120],
                                description=description.strip(),
                                recruiter_email=extract_recruiter_email(description, poster_contact),
                            )
                        except Exception as exc:
                            if exc.__class__.__name__ == "CaptchaOrBlockError":
                                raise
                            logger.warning("Failed reading LinkedIn job card: %s", exc)
                            continue

    def _extract_sdui_details(self, page: Any) -> tuple[str, str, str, str]:
        """Extract title, company, location, and description from 2026 LinkedIn SDUI detail view."""
        main_text = self._first_text(page, ["main"])
        if not main_text:
            return "", "", "", ""
        lines = [
            ln.strip()
            for ln in main_text.splitlines()
            if ln.strip() and not re.match(r"^\d+\s+notifications?$", ln.strip(), re.I)
        ]
        desc = ""
        if "\nAbout the job\n" in main_text:
            desc = main_text.split("\nAbout the job\n", 1)[1].strip()
        elif "About the job" in lines:
            idx = lines.index("About the job")
            desc = "\n".join(lines[idx + 1 :]).strip()

        title = ""
        company = ""
        loc = ""
        for idx, ln in enumerate(lines):
            if " · " in ln and idx >= 2:
                title = lines[idx - 1]
                company = lines[idx - 2]
                loc = ln.split(" · ", 1)[0].strip()
                break
        return title, company, loc, desc

    def _first_text(self, root: Any, selectors: list[str]) -> str:
        for sel in selectors:
            try:
                loc = root.locator(sel).first
                cnt = loc.count()
                if not isinstance(cnt, int) or cnt > 0:
                    txt = loc.inner_text(timeout=2000)
                    if isinstance(txt, str) and txt.strip():
                        return txt.strip()
            except Exception:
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
        self._uploaded_cv = ""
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

        easy_apply_btn.click()
        time.sleep(1.5)
        check_page_safety(page, self.platform)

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
                    if not live:
                        self._dismiss_modal(page, modal)
                        return ApplyResult(
                            status="dry_run_ok",
                            notes="Dry run reached LinkedIn Easy Apply final Submit step without submitting",
                        )
                    before = self._submit_proof(page)
                    submit_btn.click()
                    for _wait in range(4):
                        time.sleep(2.0)
                        check_page_safety(page, self.platform)
                        if self._submit_proof(page) - before:
                            return ApplyResult(status="applied", notes="Submitted via LinkedIn Easy Apply")
                    return ApplyResult(
                        status="manual",
                        handoff=False,
                        notes="NOT verified: LinkedIn Easy Apply Submit was clicked but no confirmation was seen. "
                        "Check LinkedIn or your email before applying again.",
                    )

                next_btn = modal.locator(
                    'button:has-text("Next"), button:has-text("Review"), button[aria-label*="Continue"]'
                ).first
                if next_btn.count() > 0 and next_btn.is_visible(timeout=500):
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
        except ManualRequiredError as exc:
            self._dismiss_modal(page, modal)
            return ApplyResult(status="manual", notes=str(exc), missing_question=exc.question)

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

    def _attach_resume(self, modal: Any, resume_path: Path, live: bool) -> None:
        """Upload the CV on the resume step; never go on with a CV that LinkedIn stored earlier.

        LinkedIn keeps earlier uploads and pre-selects one of them. If the upload here fails, or the
        step offers no upload field, Submit would send that older file instead of this job's CV.
        """
        file_inputs = modal.locator('input[type="file"]')
        count = file_inputs.count()
        if not live:
            if count:
                logger.info("[DRY-RUN] Would upload resume %s in LinkedIn Easy Apply modal", resume_path.name)
            return
        uploaded = False
        for idx in range(count):
            try:
                file_inputs.nth(idx).set_input_files(str(resume_path))
                uploaded = True
                logger.info("Uploaded resume %s in LinkedIn Easy Apply modal", resume_path.name)
            except Exception as exc:
                logger.warning("Resume upload failed on LinkedIn file input %d: %s", idx, exc)
        if count and not uploaded:
            raise ManualRequiredError("", "LinkedIn did not take the CV upload; not submitting with an older stored CV")
        if count:
            self._uploaded_cv = resume_path.name
            return
        stored = self._listed_resumes(modal)
        if getattr(self, "_uploaded_cv", "") == resume_path.name and resume_path.name in stored:
            return  # uploaded during this application, so it is the selected one
        # No file field: LinkedIn opens the system file chooser from an "Upload resume" control.
        tailored_cv = re.fullmatch(r"cv_job_\d+\.pdf", resume_path.name, flags=re.IGNORECASE) is not None
        # Being listed does not make a file the selected one: upload even when this name shows.
        if stored and self._upload_resume_by_control(modal, resume_path):
            self._uploaded_cv = resume_path.name
            return
        if stored and set(stored) == {resume_path.name}:
            return  # the only CV on this step
        if stored and tailored_cv:
            # No question to answer, so this becomes an apply-by-hand kit.
            raise ManualRequiredError(
                "", "LinkedIn would send another stored CV, not the one tailored to this job; not submitting"
            )
        # A stored file the candidate uploaded by hand is their own resume and may go out. A CV this
        # engine built for another job ("cv_job_391.pdf") may not: older ones carried AI-written text.
        stale = [s for s in stored if re.fullmatch(r"cv_job_\d+\.pdf", s, flags=re.IGNORECASE) and s != resume_path.name]
        if stale and resume_path.name not in stored:
            raise ManualRequiredError(
                "", f"LinkedIn shows a CV built for another job ({stale[0]}) and no upload field; not submitting with it"
            )
        if stored and resume_path.name not in stored:
            logger.warning("LinkedIn offers no upload field; the application goes out with the stored CV %s", stored[0])

    @staticmethod
    def _listed_resumes(modal: Any) -> list[str]:
        try:
            text = modal.inner_text(timeout=2000)
        except Exception:
            return []
        if not isinstance(text, str):
            return []
        return re.findall(r"[^\s/\\]+\.(?:pdf|docx?)\b", text, flags=re.IGNORECASE)

    def _upload_resume_by_control(self, modal: Any, resume_path: Path) -> bool:
        """True only when this job's CV is listed on the step after the upload."""
        page = getattr(modal, "page", None) or getattr(self, "_apply_page", None)
        if page is None:
            return False
        selector = ':is(dialog[open], [role="dialog"]) :is(button, label)'
        # Right after the step appears the browser can drop its session ("Session with given id not
        # found") while the page's frames are still changing. Uploading the same CV again submits
        # nothing, so settle and try again.
        for attempt in range(1, 4):
            try:
                upload_through_chooser(page, selector, resume_path, text="Upload resume", starts=True)
                break
            except Exception as exc:
                logger.warning("Resume upload through LinkedIn's upload control failed (try %d of 3): %s", attempt, exc)
                time.sleep(3)
                if resume_path.name in self._listed_resumes(modal):
                    break  # the file arrived although the call reported an error
        else:
            return False
        for _ in range(10):
            if resume_path.name in self._listed_resumes(modal):
                radio = modal.locator(f'input[type="radio"][aria-label="{resume_path.name}"]')
                if radio.count() == 1 and not radio.is_checked():
                    radio.check()
                    if not radio.is_checked():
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
            except Exception:
                continue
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
