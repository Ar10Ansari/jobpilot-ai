"""Internshala discovery, Apply modal & external apply, and student/fresher resume creator."""

from __future__ import annotations

import html
import json
import re
import time
from datetime import date
from pathlib import Path
from typing import Any, Iterator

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
    JobPosting,
    PlatformAdapter,
    click_checked,
    evaluate_read,
)
from jobpilot.platforms.external_apply import apply_on_external_site
from jobpilot.roles import non_ai_roles
from jobpilot.safety import check_page_safety
from jobpilot.tailor import TailoredContent, extract_recruiter_email
from jobpilot.tracker import compute_url_hash
from jobpilot.workflow import page_says_you_applied

logger = get_logger("platforms.internshala")


def build_internshala_search_urls(roles: list[str], locations: list[str], page_num: int = 1) -> list[str]:
    """Build Internshala discovery URLs: the AI feeds for AI roles, a feed per role otherwise."""
    urls: list[str] = []
    suffix = f"/page-{page_num}/" if page_num > 1 else "/"
    has_remote = any("remote" in (l or "").lower() for l in locations)
    others = non_ai_roles(roles)
    base_feeds: list[str] = []
    if not others or len(others) < len(roles):
        base_feeds = [
            f"https://internshala.com/jobs/artificial-intelligence-ai-jobs{suffix}",
            f"https://internshala.com/internships/artificial-intelligence-ai-internship{suffix}",
            f"https://internshala.com/jobs/python-django-jobs{suffix}",
        ]
        if has_remote:
            base_feeds.append(f"https://internshala.com/jobs/work-from-home-artificial-intelligence-ai-jobs{suffix}")
    for r in others[:3]:
        slug = re.sub(r"[^a-z0-9]+", "-", r.lower()).strip("-")
        if slug:
            base_feeds.append(f"https://internshala.com/jobs/{slug}-jobs{suffix}")
            base_feeds.append(f"https://internshala.com/internships/{slug}-internship{suffix}")
            if has_remote:
                base_feeds.append(f"https://internshala.com/jobs/work-from-home-{slug}-jobs{suffix}")
    for r in roles[:3]:
        slug = re.sub(r"[^a-z0-9]+", "-", r.lower()).strip("-")
        if slug:
            u = f"https://internshala.com/jobs/{slug}-jobs{suffix}"
            if u not in base_feeds:
                base_feeds.append(u)
    urls.extend(base_feeds)
    return urls


# --- Resume (the Internshala profile) -------------------------------------------------------

INTERNSHALA_PROFILE_FIELDS = ["summary", "skills", "projects", "experience", "links"]
INTERNSHALA_OBJECTIVE_MAX = 300
INTERNSHALA_DESCRIPTION_MAX = 1000
MAX_SKILL_LOOKUPS = 20  # skills searched in Internshala's list in one run
SKILL_RECHECK_DAYS = 30  # a skill the list did not offer is searched again after this long

# Resume skill (normalised) -> the name Internshala's own skill list uses for it.
_SKILL_ALIASES: dict[str, tuple[str, ...]] = {
    "aws s3": ("Amazon S3",),
    "rest apis": ("REST API",),
    "generative ai": ("Generative AI Development",),
    "google gemini api": ("Gemini",),
    "oauth google identity services": ("OAuth",),
    "nlp": ("Natural Language Processing (NLP)",),
    "natural language processing": ("Natural Language Processing (NLP)",),
    "artificial intelligence": ("Artificial intelligence",),
}
_MONTHS = ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec")

_RESUME_JS = """() => {
  const txt = e => e ? String(e.innerText || e.textContent || "").replace(/\\s+/g, " ").trim() : "";
  const shown = e => { if (!e) return false; const r = e.getBoundingClientRect(); return r.width > 0 && r.height > 0; };
  const all = s => Array.from(document.querySelectorAll(s));
  const val = id => { const i = document.getElementById(id); return i ? String(i.value || "").trim() : ""; };
  const field = (row, prefix, id) => { const i = row.querySelector('input[id^="' + prefix + '"][id$="_' + id + '"]:not([id*="feedback"])'); return i ? String(i.value || "").trim() : ""; };
  const jobs = all('#resume-job [id^="experience_container_"]').map(r => { const id = r.id.slice("experience_container_".length); return {
    type: field(r, "experience_type_", id), designation: field(r, "experience_designation_", id),
    organization: field(r, "experience_organization_", id), profile: field(r, "experience_profile_", id),
    start: field(r, "experience_start_date_", id), end: field(r, "experience_end_date_", id),
    ongoing: field(r, "experience_is_on_going_", id) === "1" }; });
  const projects = all('#resume-project [id^="project_container_"]').map(r => { const id = r.id.slice("project_container_".length); return {
    title: val("project_title_" + id), start: val("project_start_date_" + id), end: val("project_end_date_" + id),
    link: val("project_project_link_" + id), ongoing: val("project_is_on_going_" + id) === "1" }; });
  const trainings = all('#resume-training [id^="training_container_"]').map(r => { const id = r.id.slice("training_container_".length); return {
    name: val("training_training_" + id), organization: val("training_experience_organization_" + id),
    start: val("training_start_date_" + id), end: val("training_end_date_" + id), ongoing: val("training_is_on_going_" + id) === "1" }; });
  return {
    url: location.href,
    ready: !!document.getElementById("skills-section") || !!document.getElementById("resume-job"),
    objective: txt(document.querySelector('div[id^="career_objective_"][id$="_description"]')),
    objective_add: shown(document.getElementById("career-objective-form-modal")),
    education: all('#resume-education [id^="education_detail_container_"]').map(r => Array.from(r.querySelectorAll(".line")).map(txt).filter(Boolean).join(" | ")),
    experience: jobs, trainings: trainings, projects: projects,
    skills: all(".prefilled-skills-details-row").map(r => { const i = r.querySelector('input[id="student_skill_name"]'); return (i ? String(i.value || "") : txt(r)).trim(); }).filter(Boolean),
    links: { github: val("work_sample_resume_github"), portfolio: val("work_sample_resume_portfolio") },
    open_modals: all(".modal").filter(m => m.classList.contains("show") && getComputedStyle(m).display !== "none").map(m => m.id),
  };
}"""

_MODAL_OPEN_JS = """(id) => { const m = document.getElementById(id); return !!m && m.classList.contains("show") && getComputedStyle(m).display !== "none"; }"""

_SKILL_OFFERS_JS = """() => Array.from(document.querySelectorAll("ul.ui-autocomplete li.ui-menu-item")).filter(e => { const r = e.getBoundingClientRect(); return r.width > 0 && r.height > 0; }).map(e => String(e.innerText || e.textContent || "").replace(/\\s+/g, " ").trim()).filter(Boolean)"""

_FIELD_VALUE_JS = """(id) => { const e = document.getElementById(id); return e ? String(e.value || "") : null; }"""


def _norm_name(text: Any) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(text or "").lower()).strip()


def _norm_skill(text: Any) -> str:
    """Like _norm_name, but "C++", "C#" and "C" (or ".NET" and "Net") stay different skills."""
    low = str(text or "").lower().replace("+", " plus ").replace("#", " sharp ")
    return _norm_name(re.sub(r"(^|\s)\.(?=\w)", r"\1dot ", low))


def plain_text(value: Any) -> str:
    """What a rich-text field says: its HTML without tags and entities, spaces normalised."""
    text = html.unescape(re.sub(r"<[^>]+>", " ", str(value or "")))
    return re.sub(r"\s+", " ", text).strip()


def skill_names_to_try(skill: str) -> list[str]:
    """The names to look for in Internshala's skill list: the resume's own, its known alias, and it without "(...)"."""
    names = [str(skill).strip(), *_SKILL_ALIASES.get(_norm_name(skill), ())]
    bare = re.sub(r"\s*\([^)]*\)", "", str(skill)).strip()
    if bare:
        names.append(bare)
    out: list[str] = []
    for name in names:
        if name and _norm_skill(name) not in {_norm_skill(n) for n in out}:
            out.append(name)
    return out


def skill_on_resume(skill: str, have: list[str]) -> bool:
    """True when the Internshala resume already lists this skill, under its own name or Internshala's."""
    wanted = {_norm_skill(n) for n in skill_names_to_try(skill)}
    return any(_norm_skill(h) in wanted for h in have)


def resume_skills(profile: dict[str, Any] | None) -> list[str]:
    """Every skill of the profile once. Related skills (NLTK, Text Classification) stay separate."""
    out: list[str] = []
    for skill in (profile or {}).get("skills") or []:
        name = str(skill).strip()
        if name and not skill_on_resume(name, out):
            out.append(name)
    return out


def parse_duration(text: str) -> tuple[str, str, bool]:
    """("YYYY-MM" start, "YYYY-MM" end, still ongoing) from text such as "Apr 2024 - Present"; "" when absent."""
    low = str(text or "").lower()
    found = re.findall(r"\b(" + "|".join(_MONTHS) + r")[a-z]*\.?,?\s+(\d{4})\b", low)
    stamps = [f"{year}-{_MONTHS.index(mon) + 1:02d}" for mon, year in found]
    ongoing = bool(re.search(r"\b(present|current|currently|ongoing|now|till date)\b", low))
    start = stamps[0] if stamps else ""
    end = stamps[1] if len(stamps) > 1 and not ongoing else ""
    return start, end, ongoing


def cut_text(text: str, limit: int) -> str:
    """Text within `limit` characters, cut at the end of a sentence (or a word) rather than mid-word."""
    clean = re.sub(r"\s+", " ", str(text or "")).strip()
    if len(clean) <= limit:
        return clean
    head = clean[:limit]
    stop = max(head.rfind(". "), head.rfind("! "), head.rfind("? "))
    if stop >= limit // 2:
        return head[: stop + 1]
    return head[: head.rfind(" ")].rstrip(" ,;:-") if " " in head else head


def internshala_objective(profile_copy: dict[str, Any] | None, profile: dict[str, Any] | None) -> str:
    """The career objective: the resume's own summary (generated copy only when the profile has none)."""
    source = (profile or {}).get("summary") or (profile_copy or {}).get("naukri_summary") or ""
    return cut_text(str(source), INTERNSHALA_OBJECTIVE_MAX)


def project_description(project: dict[str, Any]) -> str:
    parts: list[str] = []
    for text in [project.get("description"), *(project.get("highlights") or [])]:
        part = str(text or "").strip()
        if part and _norm_name(part) not in {_norm_name(p) for p in parts}:  # the description often repeats a highlight
            parts.append(part)
    return cut_text(" ".join(parts), INTERNSHALA_DESCRIPTION_MAX)


def _with_scheme(link: str) -> str:
    link = str(link or "").strip()
    return link if not link or re.match(r"^https?://", link, re.I) else f"https://{link}"


def github_profile_link(profile: dict[str, Any] | None) -> str:
    """The GitHub profile (not a repository) among the profile's links."""
    for link in (profile or {}).get("links") or []:
        bare = re.sub(r"^https?://(www\.)?", "", str(link).strip(), flags=re.I).strip("/")
        if bare.lower().startswith("github.com/") and bare.count("/") == 1:
            return f"https://{bare}"
    return ""


def project_key(project: dict[str, Any]) -> str:
    """The project's short name: what comes before ":" in "Name: what it is"."""
    name = str(project.get("name") or project.get("title") or "")
    return re.split(r":|\s[-\u2013\u2014]\s|\||\(", name, maxsplit=1)[0].strip()


def project_link(project: dict[str, Any], profile: dict[str, Any] | None) -> str:
    """The project's live link: its own, else the profile link named after it (never a GitHub link)."""
    own = project.get("link") or project.get("url")
    if own:
        return _with_scheme(str(own))
    key = re.sub(r"[^a-z0-9]", "", project_key(project).lower())
    for link in (profile or {}).get("links") or []:
        low = str(link).lower()
        if key and key in re.sub(r"[^a-z0-9]", "", low) and "github.com" not in low and "linkedin.com" not in low:
            return _with_scheme(str(link))
    return ""


def job_profile_label(role: str, highlights: list[Any] | None = None) -> str:
    """Internshala's "Profile" (the kind of work) for a job, taken from the role and what was done."""
    text = f"{role} {' '.join(str(h) for h in (highlights or []))}".lower()
    if re.search(r"\bgenerative\b|\bgenai\b|\bllm\b", text):
        return "Generative AI"
    core = re.sub(r"^\s*freelance\s+", "", str(role or ""), flags=re.I).strip()
    return core or str(role or "").strip()


def load_skill_state(path: Path | None) -> dict[str, str]:
    """Skills Internshala's list did not offer, with the day each was last searched."""
    if not path or not Path(path).exists():
        return {}
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        found = data.get("not_offered") if isinstance(data, dict) else None
        return {str(k): str(v) for k, v in (found or {}).items()}
    except Exception:
        return {}


def save_skill_state(path: Path | None, not_offered: dict[str, str]) -> None:
    if not path:
        return
    try:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps({"not_offered": dict(sorted(not_offered.items()))}, indent=2), encoding="utf-8")
    except OSError as exc:
        logger.warning("Could not save Internshala skill state: %s", exc)


def searched_recently(not_offered: dict[str, str], skill: str, today: date | None = None) -> bool:
    stamp = not_offered.get(_norm_skill(skill))
    if not stamp:
        return False
    try:
        return ((today or date.today()) - date.fromisoformat(stamp[:10])).days < SKILL_RECHECK_DAYS
    except ValueError:
        return False


class InternshalaAdapter(PlatformAdapter):
    platform = "internshala"

    def _is_logged_in(self, page: Any) -> bool:
        url = (page.url or "").lower()
        if "/login" in url or "/registration" in url:
            return False
        login_btn = page.locator('button:text-is("Login"), a:text-is("Login / Register")').first
        if login_btn.count() > 0 and login_btn.is_visible(timeout=400):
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
        target_candidates = int((config.get("search") or {}).get("target_candidates_per_platform", 25))
        max_pages = max(1, int((config.get("search") or {}).get("max_pages_per_query", 2)))
        known_hashes = set(config.get("_known_url_hashes") or ())
        yielded_count = 0
        seen_urls: set[str] = set()

        for page_num in range(1, max_pages + 1):
            if yielded_count >= target_candidates:
                break
            for search_url in build_internshala_search_urls(roles, locations, page_num=page_num):
                if yielded_count >= target_candidates:
                    break
                logger.info("Internshala search (p%d): %s", page_num, search_url)
                page.goto(search_url, wait_until="domcontentloaded")
                time.sleep(2.5)
                check_page_safety(page, self.platform)

                links = page.locator('a[href*="/job/detail/"], a[href*="/internship/detail/"]')
                cnt = links.count()
                if not isinstance(cnt, int) or cnt == 0:
                    continue

                candidates: list[tuple[str, str]] = []
                for idx in range(min(cnt, max_jobs_per_query * 3)):
                    el = links.nth(idx)
                    href = (el.get_attribute("href") or "").split("?")[0]
                    if not href:
                        continue
                    full_url = f"https://internshala.com{href}" if href.startswith("/") else href
                    if full_url in seen_urls or compute_url_hash(full_url) in known_hashes:
                        continue
                    title = (el.inner_text(timeout=600) or "").strip().splitlines()[0].strip() if el.inner_text(timeout=600) else ""
                    if not title or find_excluded_title_term(title, exclude_title_terms) or is_senior_title(title, senior_keywords):
                        continue
                    seen_urls.add(full_url)
                    candidates.append((full_url, title))
                    if len(candidates) >= max_jobs_per_query:
                        break

                for job_url, card_title in candidates:
                    if yielded_count >= target_candidates:
                        break
                    try:
                        page.goto(job_url, wait_until="domcontentloaded")
                        time.sleep(1.5)
                        check_page_safety(page, self.platform)
                        title = self._first_text(page, [".profile", "h1"]) or card_title
                        if find_excluded_title_term(title, exclude_title_terms):
                            continue
                        company = self._first_text(page, [".company_name", "a.link_display_like_text"])
                        loc_text = self._first_text(page, ["#location_names", ".location_link"]) or "India"
                        desc = self._first_text(page, [".internship_details", ".detail_view", "main"])
                        yielded_count += 1
                        yield JobPosting(
                            platform=self.platform,
                            url=job_url,
                            title=title.strip(),
                            company=company.strip(),
                            location=loc_text.strip()[:120],
                            description=desc.strip(),
                            recruiter_email=extract_recruiter_email(desc),
                        )
                    except Exception as exc:
                        if exc.__class__.__name__ == "CaptchaOrBlockError":
                            raise
                        logger.warning("Failed reading Internshala job %s: %s", job_url, exc)
                        continue

    def _first_text(self, page: Any, selectors: list[str]) -> str:
        for sel in selectors:
            try:
                loc = page.locator(sel).first
                if loc.count() > 0:
                    txt = loc.inner_text(timeout=1500).strip()
                    if txt:
                        return txt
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
        page.goto(job["url"], wait_until="domcontentloaded")
        time.sleep(2.0)
        check_page_safety(page, self.platform)

        # Not a plain "already applied" search: popular listings carry the promo line
        # "150+ candidates have already applied", which is about other people.
        if page_says_you_applied(self._first_text(page, ["body"]) or ""):
            return ApplyResult(status="skipped", notes="Already applied on Internshala")

        ext_btn = page.locator('a[target="_blank"][href^="http"]:has-text("Apply"):not([href*="internshala.com"])').first
        if ext_btn.count() > 0 and ext_btn.is_visible(timeout=500):
            return apply_on_external_site(page, ext_btn, job, tailored, form_answerer, resume_path, live=live)

        apply_btn = page.locator('#easy_apply_button, button:has-text("Apply now"), a:has-text("Apply now")').first
        if apply_btn.count() == 0 or not apply_btn.is_visible(timeout=2000):
            return ApplyResult(status="manual", notes="Internshala Apply button not found")

        if not self._is_logged_in(page):
            return ApplyResult(
                status="manual",
                notes="Sign in to Internshala (`python main.py login internshala`) to submit",
            )

        if not live:
            return ApplyResult(status="dry_run_ok", notes="Dry run verified Internshala Apply button")

        apply_btn.click()
        time.sleep(1.5)
        proceed = page.locator('button:has-text("Proceed to application")').first
        if proceed.count() > 0 and proceed.is_visible(timeout=1500):
            proceed.click()
            time.sleep(1.5)

        try:
            textareas = page.locator("#application_form textarea, form textarea")
            for idx in range(min(textareas.count(), 6)):
                ta = textareas.nth(idx)
                if not ta.is_visible(timeout=300) or (ta.input_value(timeout=200) or "").strip():
                    continue
                if idx == 0:
                    ta.fill(tailored.cover_note)
                else:
                    from jobpilot.platforms.external_apply import _field_label

                    q = _field_label(page, ta) or "Assessment question"
                    ta.fill(form_answerer.answer_question(q, job_context=job))

            f_in = page.locator('input[type="file"]').first
            if f_in.count() > 0:
                try:
                    f_in.set_input_files(str(resume_path))
                except Exception:
                    pass

            sub_btn = page.locator('#submit, input[type="submit"][value*="Submit" i], button:has-text("Submit")').first
            if sub_btn.count() == 0 or not sub_btn.is_visible(timeout=1500):
                return ApplyResult(status="manual", notes="Internshala Submit button not found")
            sub_btn.click()
            time.sleep(2.5)
            return ApplyResult(status="applied", notes="Submitted via Internshala Apply")
        except ManualRequiredError as exc:
            return ApplyResult(status="manual", notes=str(exc), missing_question=exc.question)

    def _open_resume_page(self, page: Any) -> None:
        """Open the Internshala resume editor.

        /student/resume can redirect to the job that was last being applied to. The
        header's "Edit Resume" link (/student/interstitial) always lands on the resume.
        """
        page.goto("https://internshala.com/student/resume", wait_until="domcontentloaded")
        time.sleep(2.5)
        if "/student/resume" not in str(page.url or ""):
            page.goto("https://internshala.com/student/interstitial", wait_until="domcontentloaded")
            time.sleep(2.5)

    def _read_resume(self, page: Any, timeout_s: float = 20.0) -> dict[str, Any]:
        """Everything on the resume page as plain values (read from the page's own hidden fields)."""
        waited = 0.0
        data: dict[str, Any] = {}
        while True:
            got = evaluate_read(page, _RESUME_JS)
            data = got if isinstance(got, dict) else {}
            if data.get("ready") or waited >= timeout_s:
                return data
            time.sleep(1.5)
            waited += 1.5

    def read_profile(self, page: Any) -> dict[str, Any]:
        """Read the Internshala resume: objective, education, jobs, trainings, projects, skills and links."""
        self._open_resume_page(page)
        check_page_safety(page, self.platform)
        if not self._is_logged_in(page):
            return {"url": page.url, "logged_in": False, "error": "Not signed in to Internshala; run `python main.py login internshala`."}
        state = self._read_resume(page)
        if not state.get("ready"):
            return {"url": page.url, "logged_in": True, "error": "The Internshala resume page did not open."}
        keys = ("objective", "education", "experience", "trainings", "projects", "skills", "links")
        return {"url": str(state.get("url") or page.url), "logged_in": True, **{k: state.get(k) for k in keys}}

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
        skill_state_path: Path | None = None,
    ) -> tuple[bool, str]:
        """Add to the Internshala resume what profile.json has and the resume still lacks.

        fields: "summary" (career objective), "skills", "projects", "experience", "links" (GitHub
        and project link under work samples). Only missing things are added: an entry that is
        already there is never edited, and nothing is ever deleted. A run on a complete resume
        changes nothing and returns (False, "... already in place ...").
        """
        prof = profile or {}
        terms = get_exclude_terms() if exclude_terms is None else exclude_terms
        target = set(fields or INTERNSHALA_PROFILE_FIELDS)
        objective = internshala_objective(profile_copy, prof)
        skills = resume_skills(prof)
        hits = find_excluded_terms({"summary": objective, "skills": skills, "profile": prof}, terms)
        if hits:
            raise ExcludedTermError(hits, context="InternshalaAdapter.fill_profile")

        self._open_resume_page(page)
        check_page_safety(page, self.platform)
        if not self._is_logged_in(page):
            return False, "Not signed in to Internshala. Run `python main.py login internshala` first."
        state = self._read_resume(page)
        if not state.get("ready"):
            return False, "The Internshala resume page did not open; nothing was changed."

        report: dict[str, list[str]] = {"updated": [], "in_place": [], "skipped": [], "failed": []}
        steps = [
            ("summary", lambda: self._sync_objective(page, state, objective, report)),
            ("skills", lambda: self._sync_skills(page, state, skills, skill_state_path, report)),
            ("projects", lambda: self._sync_projects(page, state, prof, report)),
            ("experience", lambda: self._sync_jobs(page, state, prof, report)),
            ("links", lambda: self._sync_links(page, state, prof, report)),
        ]
        for name, step in steps:
            if name not in target:
                continue
            try:
                step()
            except Exception as exc:
                if exc.__class__.__name__ == "CaptchaOrBlockError":
                    raise
                self._close_modals(page)
                report["failed"].append(f"{name} ({exc})")

        ok = bool(report["updated"]) and not report["failed"]
        return ok, (
            f"Internshala resume: updated {report['updated'] or 'nothing'}; already in place {report['in_place'] or 'nothing'}; "
            f"skipped {report['skipped'] or 'nothing'}; failed {report['failed'] or 'nothing'}"
        )

    # --- modals ---

    def _modal_is_open(self, page: Any, modal_id: str) -> bool:
        return bool(evaluate_read(page, _MODAL_OPEN_JS, modal_id))

    def _wait_modal(self, page: Any, modal_id: str, timeout_s: float = 12.0) -> bool:
        waited = 0.0
        while waited <= timeout_s:
            if self._modal_is_open(page, modal_id):
                return True
            time.sleep(1.0)
            waited += 1.0
        return False

    def _open_modal(self, page: Any, opener: str, modal_id: str) -> None:
        """Click the control that opens a form and wait for that form."""
        if not click_checked(page, opener):
            raise RuntimeError(f"the control {opener} was not found")
        if not self._wait_modal(page, modal_id):
            raise RuntimeError(f"the form #{modal_id} did not open")
        time.sleep(0.8)

    def _close_modals(self, page: Any) -> None:
        """Close every open form without saving it."""
        try:
            for _ in range(3):
                opened = (evaluate_read(page, _RESUME_JS, tries=1) or {}).get("open_modals") or []
                if not opened:
                    return
                modal_id = str(opened[-1])
                if not click_checked(page, f"#{modal_id} .close", unique=False, tries=3):
                    page.keyboard.press("Escape")
                time.sleep(1.5)
        except Exception as exc:
            if exc.__class__.__name__ == "CaptchaOrBlockError":
                raise

    def _submit(self, page: Any, button: str, modal_id: str, wait_s: float = 15.0) -> None:
        """Click a form's Save and wait for the form to close (it stays open on a refused value)."""
        if not click_checked(page, button):
            raise RuntimeError(f"the Save button {button} was not found")
        waited = 0.0
        while waited <= wait_s:
            time.sleep(1.5)
            waited += 1.5
            if not self._modal_is_open(page, modal_id):
                return
        raise RuntimeError("the form did not close after Save (Internshala refused a value)")

    def _write_rich_text(self, page: Any, modal_id: str, field_id: str, text: str) -> None:
        """Type into a form's rich-text box and check the text reached the field behind it."""
        editor = f"#{modal_id} .note-editable"
        if not click_checked(page, editor, unique=False):
            raise RuntimeError("the description box was not found")
        page.locator(editor).first.fill(text)
        page.keyboard.press("End")
        page.keyboard.type(" ")
        page.keyboard.press("Backspace")
        time.sleep(1.0)
        if plain_text(evaluate_read(page, _FIELD_VALUE_JS, field_id)) != re.sub(r"\s+", " ", text).strip():
            raise RuntimeError("the description did not reach the form")

    def _pick_month(self, page: Any, modal_id: str, field_id: str, stamp: str, day: bool = False, rest: str = "") -> None:
        """Choose a month ("YYYY-MM") in a form field's date picker.

        A day picker closes when a day is clicked (`day`: the 1st is taken). A month picker has no
        days: it keeps the choice when it is closed by a click elsewhere, on the label `rest`.
        """
        year, month = stamp.split("-")[:2]
        if not click_checked(page, f"#{modal_id} #{field_id}"):
            raise RuntimeError(f"the date field {field_id} was not found")
        time.sleep(1.2)
        page.locator("#ui-datepicker-div select.ui-datepicker-year").select_option(str(int(year)))
        time.sleep(0.8)
        page.locator("#ui-datepicker-div select.ui-datepicker-month").select_option(str(int(month) - 1))
        time.sleep(0.8)
        # The picker redraws itself after the year changes: make sure the month took.
        if str(page.locator("#ui-datepicker-div select.ui-datepicker-month").input_value()) != str(int(month) - 1):
            raise RuntimeError(f"the month of {stamp} was not taken by the date picker")
        if day:
            if not click_checked(page, "#ui-datepicker-div td a", "1"):
                raise RuntimeError("day 1 was not found in the date picker")
        elif not click_checked(page, f"#{modal_id} {rest}", unique=False):
            raise RuntimeError("the date picker could not be closed")
        time.sleep(1.2)
        # The field then holds "2024-11-01" (a day) or "2025-08" (a month).
        if not str(evaluate_read(page, _FIELD_VALUE_JS, field_id) or "").startswith(f"{year}-{month}"):
            raise RuntimeError(f"the date {stamp} was not taken by {field_id}")

    def _tick(self, page: Any, modal_id: str, box_id: str) -> None:
        """Tick a checkbox of a form through its label (the box itself is hidden)."""
        box = page.locator(f"#{modal_id} #{box_id}")
        if box.is_checked():
            return
        if not click_checked(page, f'#{modal_id} label[for="{box_id}"]', unique=False):
            raise RuntimeError(f"the checkbox {box_id} was not found")
        time.sleep(0.8)
        if not box.is_checked():
            raise RuntimeError(f"the checkbox {box_id} did not tick")

    # --- sections ---

    def _sync_objective(self, page: Any, state: dict[str, Any], objective: str, report: dict[str, list[str]]) -> None:
        if str(state.get("objective") or "").strip():
            report["in_place"].append("career objective")
            return
        if not objective:
            report["skipped"].append("career objective (no summary to write)")
            return
        self._open_modal(page, "#career-objective-form-modal", "career-objective-modal")
        page.locator("#career-objective-modal #career_objective_description").fill(objective)
        self._submit(page, "#career-objective-modal #career-objective-submit", "career-objective-modal")
        if str(self._read_resume(page).get("objective") or "").strip():
            report["updated"].append("career objective")
        else:
            report["failed"].append("career objective (saved, but the resume shows none)")

    def _sync_skills(
        self, page: Any, state: dict[str, Any], skills: list[str], state_path: Path | None, report: dict[str, list[str]]
    ) -> None:
        have = [str(s) for s in state.get("skills") or []]
        missing = [s for s in skills if not skill_on_resume(s, have)]
        not_offered = load_skill_state(state_path)
        to_search = [s for s in missing if not searched_recently(not_offered, s)]
        waiting = to_search[MAX_SKILL_LOOKUPS:]
        added: list[str] = []
        problems = 0
        for skill in to_search[:MAX_SKILL_LOOKUPS]:
            try:
                name = self._add_skill(page, skill, have)
            except Exception as exc:
                if exc.__class__.__name__ == "CaptchaOrBlockError":
                    raise
                self._close_modals(page)
                report["failed"].append(f"skill {skill} ({exc})")
                problems += 1
                if problems >= 3:  # the page is not working: stop rather than try every skill
                    report["skipped"].append("the remaining skills (stopped after 3 failures)")
                    break
                continue
            if name:
                added.append(name)
                have.append(name)
                not_offered.pop(_norm_skill(skill), None)
            else:
                not_offered[_norm_skill(skill)] = date.today().isoformat()
            save_skill_state(state_path, not_offered)
        if added:
            report["updated"].append(f"skills (added {', '.join(added)})")
        elif not problems:
            report["in_place"].append(f"skills ({len(have)} listed)")
        absent = [s for s in missing if _norm_skill(s) in not_offered and not skill_on_resume(s, have)]
        if absent:
            report["skipped"].append(f"skills Internshala's list does not offer: {', '.join(absent)}")
        if waiting:
            report["skipped"].append(f"skills left for the next run ({MAX_SKILL_LOOKUPS} searched per run): {', '.join(waiting)}")

    def _wait_offers(self, page: Any, timeout_s: float = 15.0) -> list[str]:
        """The suggestions for what was typed, once two reads agree ([] = none came; "No match found" is an entry)."""
        previous: list[str] = []
        waited = 0.0
        while waited <= timeout_s:
            time.sleep(1.2)
            waited += 1.2
            offered = [str(o) for o in (evaluate_read(page, _SKILL_OFFERS_JS) or [])]
            if offered and offered == previous:
                return offered
            previous = offered
        return []

    def _add_skill(self, page: Any, skill: str, have: list[str]) -> str:
        """Add one skill if Internshala's list has it under exactly this name.

        Returns the name added, or "" when the list answered and does not have it. Raises when
        the list gave no answer: that says nothing about the skill.
        """
        names = skill_names_to_try(skill)
        wanted = {_norm_skill(n) for n in names}
        for query in names[:2]:
            self._open_modal(page, "#skill-form-modal", "skill-modal")
            box = page.locator("#skill-modal #skill")
            box.fill("")
            if not click_checked(page, "#skill-modal #skill"):
                raise RuntimeError("the skill box was not found")
            box.press_sequentially(query, delay=60)
            offered = self._wait_offers(page)
            if not offered:
                raise RuntimeError("Internshala's skill list did not answer")
            match = next((o for o in offered if _norm_skill(o) in wanted), "")
            if not match:
                self._close_modals(page)
                continue
            picked = click_checked(page, "ul.ui-autocomplete li.ui-menu-item", match)
            time.sleep(3.8)
            self._close_modals(page)
            listed = [str(s) for s in self._read_resume(page).get("skills") or []]
            if picked and any(_norm_skill(s) == _norm_skill(match) for s in listed):
                return match
            raise RuntimeError(f'"{match}" was offered but did not appear on the resume')
        return ""

    def _sync_projects(self, page: Any, state: dict[str, Any], prof: dict[str, Any], report: dict[str, list[str]]) -> None:
        listed = [_norm_name(p.get("title")) for p in state.get("projects") or []]
        for project in prof.get("projects") or []:
            name = str(project.get("name") or project.get("title") or "").strip()
            key = _norm_name(project_key(project))
            if not name:
                continue
            if len(key) < 4:
                key = _norm_name(name)
            if any(key and key in title for title in listed):
                report["in_place"].append(f"project {project_key(project) or name}")
                continue
            start, end, ongoing = parse_duration(str(project.get("duration") or project.get("dates") or ""))
            if not start or not (end or ongoing):
                report["skipped"].append(
                    f"project {project_key(project) or name} (not on Internshala; it needs start and end months and profile.json has none)"
                )
                continue
            self._add_project(page, name, start, end, ongoing, project_description(project), project_link(project, prof))
            now = [_norm_name(p.get("title")) for p in self._read_resume(page).get("projects") or []]
            if any(key in title for title in now):
                report["updated"].append(f"project {project_key(project) or name}")
            else:
                report["failed"].append(f"project {project_key(project) or name} (saved, but the resume does not show it)")

    def _add_project(self, page: Any, title: str, start: str, end: str, ongoing: bool, description: str, link: str) -> None:
        modal = "project-modal"
        self._open_modal(page, "#project-resume", modal)
        if str(evaluate_read(page, _FIELD_VALUE_JS, "other_experiences_title") or "").strip():
            raise RuntimeError("the project form opened with an existing entry: left untouched")
        page.locator(f"#{modal} #other_experiences_title").fill(title)
        self._pick_month(page, modal, "other_experiences_project_start_date", start, rest='label[for="other_experiences_title"]')
        if ongoing:
            self._tick(page, modal, "other_experiences_project_is_on_going")
        else:
            self._pick_month(page, modal, "other_experiences_project_end_date", end, rest='label[for="other_experiences_title"]')
        if description:
            self._write_rich_text(page, modal, "other_experiences_project_description", description)
        if link:
            page.locator(f"#{modal} #other_experiences_project_link").fill(link)
        self._submit(page, f"#{modal} #project-submit", modal)

    def _sync_jobs(self, page: Any, state: dict[str, Any], prof: dict[str, Any], report: dict[str, list[str]]) -> None:
        listed = state.get("experience") or []
        for job in prof.get("experience") or []:
            role = str(job.get("role") or job.get("title") or "").strip()
            company = str(job.get("company") or "").strip()
            if not role:
                continue
            start, end, ongoing = parse_duration(str(job.get("duration") or ""))
            if any(self._same_job(j, role, company, start) for j in listed):
                report["in_place"].append(f"job {role}")
                continue
            if not company:
                report["skipped"].append(f"job {role} (not on Internshala; profile.json names no employer for it)")
                continue
            if not start or not (end or ongoing):
                report["skipped"].append(f"job {role} (not on Internshala; profile.json has no dates for it)")
                continue
            if not re.search(r"freelanc|self[- ]?employed|remote", f"{role} {company}", re.I):
                report["skipped"].append(f"job {role} (not on Internshala; it needs a work location, which profile.json does not give)")
                continue
            highlights = [str(h).strip() for h in (job.get("highlights") or job.get("bullets") or []) if str(h).strip()]
            self._add_job(page, role, company, job_profile_label(role, highlights), start, end, ongoing, cut_text(" ".join(highlights), INTERNSHALA_DESCRIPTION_MAX))
            now = [_norm_name(j.get("designation")) for j in self._read_resume(page).get("experience") or []]
            if _norm_name(role) in now:
                report["updated"].append(f"job {role}")
            else:
                report["failed"].append(f"job {role} (saved, but the resume does not show it)")

    @staticmethod
    def _same_job(entry: dict[str, Any], role: str, company: str, start: str) -> bool:
        """True when a listed job is this one: same title, or the same employer and starting month."""
        title, wanted = _norm_name(entry.get("designation")), _norm_name(role)
        if title and title == wanted:
            return True
        same_employer = bool(company) and _norm_name(entry.get("organization")) == _norm_name(company)
        related = bool(title) and (title in wanted or wanted in title)
        return same_employer and (related or (bool(start) and str(entry.get("start") or "").startswith(start)))

    def _add_job(
        self, page: Any, role: str, company: str, kind: str, start: str, end: str, ongoing: bool, description: str
    ) -> None:
        modal = "internship-job-modal"
        self._open_modal(page, "#job", modal)
        if str(evaluate_read(page, _FIELD_VALUE_JS, "experience_designation") or "").strip():
            raise RuntimeError("the job form opened with an existing entry: left untouched")
        page.locator(f"#{modal} #experience_designation").fill(role)
        page.locator(f"#{modal} #experience_profile").fill(kind)
        page.locator(f"#{modal} #experience_organization").fill(company)
        self._tick(page, modal, "experience_is_work_from_home")
        self._pick_month(page, modal, "experience_start_date", start, day=True)
        if ongoing:
            self._tick(page, modal, "experience_on_going")
        else:
            self._pick_month(page, modal, "experience_end_date", end, day=True)
        if description:
            self._write_rich_text(page, modal, "experience_description", description)
        self._submit(page, f"#{modal} #internship-job-submit", modal)

    def _sync_links(self, page: Any, state: dict[str, Any], prof: dict[str, Any], report: dict[str, list[str]]) -> None:
        projects = prof.get("projects") or []
        wanted = {
            "github": ("to_add_github", github_profile_link(prof)),
            "portfolio": ("to_add_portfolio", project_link(projects[0], prof) if projects else ""),
        }
        current = state.get("links") or {}
        for kind, (chip, url) in wanted.items():
            there = str(current.get(kind) or "").strip()
            if there:
                report["in_place"].append(f"{kind} link ({there})")
                continue
            if not url:
                report["skipped"].append(f"{kind} link (none in profile.json)")
                continue
            self._open_modal(page, "#work-modal", "work-samples-modal")
            self._open_modal(page, f"#work-samples-modal #{chip}", "work-sample-single-modal")
            page.locator("#work-sample-single-modal #link").fill(url)
            if not click_checked(page, "#work-sample-single-modal #work-sample-submit"):
                raise RuntimeError("the work-sample Save button was not found")
            time.sleep(5.0)
            self._close_modals(page)
            if str((self._read_resume(page).get("links") or {}).get(kind) or "").strip():
                report["updated"].append(f"{kind} link ({url})")
            else:
                report["failed"].append(f"{kind} link (saved, but the resume does not show it)")
