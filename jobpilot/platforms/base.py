"""Base interface and shared data structures for job platform adapters."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
import logging
import re
import time
from typing import Any, Callable, Iterator

from jobpilot.forms import FormAnswerer
from jobpilot.tailor import TailoredContent


@dataclass
class JobPosting:
    platform: str
    url: str
    title: str
    company: str = ""
    location: str = ""
    description: str = ""
    recruiter_email: str = ""


@dataclass
class ApplyResult:
    status: str  # "applied", "dry_run_ok", "manual", "failed"
    notes: str = ""
    missing_question: str = ""
    handoff: bool | None = None  # False: the engine must not hand this to the AI agent
    company_url: str = ""  # the employer's own page, once known; the engine saves it in its own column
    keep_tab_open: bool = False  # the form is filled and waits in the browser for the user to finish it
    tab_lost: bool = False  # the browser tab was gone: nothing was tried, so no attempt is counted


class DiscoveryBudget:
    """How much one platform may look at in a run.

    Only postings that pass the free checks (title, seniority, years) use up the target;
    a separate, higher ceiling limits how many pages are opened. The engine puts one in
    config["_discovery_budget"]; `of` builds a plain one for callers that did not.
    """

    def __init__(self, target: int, max_opened: int | None = None, passes: Callable[..., bool] | None = None, first_role: int = 0) -> None:
        self.target = max(1, int(target))
        self.max_opened = max(self.target, int(max_opened or self.target * 3))
        self._passes = passes
        self.first_role = max(0, int(first_role))
        self.next_role = self.first_role  # where the next run should start (index into roles)
        self.opened = 0
        self.good = 0

    @classmethod
    def of(cls, config: dict[str, Any]) -> DiscoveryBudget:
        given = config.get("_discovery_budget")
        if isinstance(given, cls):
            return given
        search = config.get("search") or {}
        return cls(search.get("target_candidates_per_platform", 25), search.get("max_opened_per_platform"))

    @property
    def done(self) -> bool:
        return self.good >= self.target or self.opened >= self.max_opened

    def title_ok(self, title: str) -> bool:
        """Free check on a search card, before its page is opened."""
        return self._passes is None or bool(self._passes(title=title, description=None))

    def count(self, title: str, description: str = "", location: str = "", company: str = "") -> bool:
        """Record one opened posting; True when it passes the free checks."""
        self.opened += 1
        ok = self._passes is None or bool(
            self._passes(title=title, description=description, location=location, company=company)
        )
        self.good += ok
        return ok

    def searches(self, roles: list[str], locations: list[str], max_pages: int) -> Iterator[tuple[int, str, str]]:
        """(page, role, location): page 1 of every role in turn, then page 2, starting at first_role."""
        count = len(roles)
        for page in range(1, max(1, max_pages) + 1):
            for step in range(count):
                index = (self.first_role + step) % count
                for location in locations:
                    if self.done:
                        return
                    self.next_role = (index + 1) % count
                    yield page, roles[index], location


class PlatformAdapter(ABC):
    """Abstract base class for LinkedIn, Naukri, and Wellfound adapters."""

    platform: str = ""

    @abstractmethod
    def discover(
        self,
        page: Any,
        roles: list[str],
        locations: list[str],
        max_jobs_per_query: int,
        config: dict[str, Any],
    ) -> list[JobPosting]:
        """Discover entry-level job postings for role x location combinations."""

    def iter_discover(
        self,
        page: Any,
        roles: list[str],
        locations: list[str],
        max_jobs_per_query: int,
        config: dict[str, Any],
    ) -> Iterator[JobPosting]:
        """Yield discovered job postings incrementally for find->evaluate->apply streaming."""
        yield from self.discover(page, roles, locations, max_jobs_per_query, config)

    @abstractmethod
    def apply(
        self,
        page: Any,
        job: dict[str, Any],
        tailored: TailoredContent,
        form_answerer: FormAnswerer,
        resume_path: Path,
        live: bool = False,
    ) -> ApplyResult:
        """Apply to a job (or dry-run stopping right before final submission).

        A live run asks job["_before_submit"] once, right before the click that can send. Before that it
        sets job["_cv_sent"] = {"kind": "uploaded" | "stored" | "site_profile" | "none", "name": ...}.
        """

    @abstractmethod
    def fill_profile(self, page: Any, profile_copy: dict[str, Any]) -> tuple[bool, str]:
        """Auto-fill platform profile fields, falling back to 'paste manually'."""


_SKILL_EQUIVALENTS: tuple[frozenset[str], ...] = (
    frozenset({"react", "react js", "reactjs"}),
    frozenset({"node", "node js", "nodejs"}),
    frozenset({"next", "next js", "nextjs"}),
    frozenset({"nest", "nest js", "nestjs"}),
    frozenset({"javascript", "js"}),
    frozenset({"typescript", "ts"}),
    frozenset({"postgres", "postgresql"}),
    frozenset({"prisma", "prisma orm"}),
    frozenset({"rag", "retrieval augmented generation", "retrieval augmented generation rag"}),
    frozenset({"genai", "gen ai", "generative ai"}),
    frozenset({"llm", "llms", "llm api", "llm apis", "large language model", "large language models", "large language models llms"}),
    frozenset({"nlp", "natural language processing", "nltk", "text classification", "sentiment analysis", "tf idf"}),
    frozenset({"ai", "artificial intelligence"}),
    frozenset({"oauth", "oauth google identity services", "google oauth"}),
    frozenset({"github", "git", "github actions"}),
)


def _norm_skill_token(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (text or "").lower()).strip()


def _skill_canonical_variants(token: str) -> set[str]:
    norm = _norm_skill_token(token)
    if not norm:
        return set()
    variants = {norm}
    for group in _SKILL_EQUIVALENTS:
        if norm in group:
            variants |= group
    return variants


def is_grounded_resume_skill(skill: str, profile: dict[str, Any] | None) -> bool:
    """Return True only if a skill matches canonical profile.json skills, keywords, or summary AI facts."""
    norm = _norm_skill_token(skill)
    if not norm or norm == "natural langua":
        return False
    prof = profile or {}
    allowed_raw: list[str] = []
    allowed_raw.extend(str(s) for s in (prof.get("skills") or []) if str(s).strip())
    allowed_raw.extend(str(k) for k in (prof.get("keywords") or []) if str(k).strip())
    for proj in prof.get("projects") or []:
        if isinstance(proj, dict):
            allowed_raw.extend(str(t) for t in (proj.get("tech_stack") or []) if str(t).strip())
    summary_text = str(prof.get("summary") or "").lower()
    if "ai engineer" in summary_text or "artificial intelligence" in summary_text:
        allowed_raw.append("Artificial Intelligence")

    allowed_variants: set[str] = set()
    for raw in allowed_raw:
        allowed_variants |= _skill_canonical_variants(raw)

    return bool(_skill_canonical_variants(norm) & allowed_variants)


def skills_match(candidate: str, existing: str) -> bool:
    """Return True when two skill names refer to the same underlying technology."""
    c_vars = _skill_canonical_variants(candidate)
    e_vars = _skill_canonical_variants(existing)
    if c_vars & e_vars:
        return True
    cn = _norm_skill_token(candidate)
    en = _norm_skill_token(existing)
    return bool(cn and en and (cn == en or (len(cn) >= 5 and len(en) >= 5 and (cn in en or en in cn))))


def ordered_resume_skills(
    profile: dict[str, Any] | None,
    extra_recommended: list[str] | None = None,
) -> list[str]:
    """Return deduplicated skills ordered by priority and strictly grounded in the resume profile."""
    prof = profile or {}
    raw_items: list[str] = []
    raw_items.extend(str(s).strip() for s in (prof.get("skills") or []) if str(s).strip())
    for item in extra_recommended or []:
        s = str(item).strip()
        if s and is_grounded_resume_skill(s, prof):
            raw_items.append(s)

    seen_norm: list[str] = []
    ordered: list[str] = []
    for item in raw_items:
        if any(skills_match(item, prev) for prev in seen_norm):
            continue
        seen_norm.append(item)
        ordered.append(item)
    return ordered


# --- Helpers for editing a profile on a live site -------------------------------------------

logger = logging.getLogger(__name__)

_CLICK_PROBE_JS = """(a) => {
  const norm = s => String(s || "").replace(/\\s+/g, " ").trim().toLowerCase();
  const shown = e => { const r = e.getBoundingClientRect(); return r.width > 0 && r.height > 0; };
  let els = Array.from(document.querySelectorAll(a.sel)).filter(shown);
  if (a.text !== null && a.text !== undefined) els = els.filter(e => { const t = norm(e.innerText || e.textContent); return a.starts ? t.startsWith(norm(a.text)) : t === norm(a.text); });
  const el = els[0];
  if (!el) return { found: false, n: 0 };
  el.scrollIntoView({ block: "center", inline: "nearest", behavior: "instant" });
  const r = el.getBoundingClientRect();
  const x = Math.round(r.left + r.width / 2), y = Math.round(r.top + r.height / 2);
  const top = document.elementFromPoint(x, y);
  return { found: true, n: els.length, x: x, y: y, hit: !!top && (top === el || el.contains(top)) };
}"""


def evaluate_read(page: Any, script: str, arg: Any = None, tries: int = 3, pause: float = 2.0) -> Any:
    """Run a script that only reads the page. A read changes nothing, so it is repeated after a hiccup."""
    last: Exception | None = None
    for attempt in range(max(1, tries)):
        try:
            return page.evaluate(script, arg)
        except Exception as exc:
            if exc.__class__.__name__ == "CaptchaOrBlockError":
                raise
            last = exc
            if attempt + 1 < max(1, tries):
                time.sleep(pause)
    assert last is not None
    raise last


def locate_steady(
    page: Any,
    selector: str,
    text: str | None = None,
    *,
    unique: bool = True,
    tries: int = 5,
    settle: float = 0.35,
    starts: bool = False,
) -> dict[str, Any] | None:
    """Find the point to click for `selector`, or None when no single steady element shows.

    The element is scrolled into view, then its centre is read twice: it has to stay put and be
    the top-most element at that point. `text` narrows the match to elements showing exactly
    that text (or, with `starts`, beginning with it); with `unique` (the default) more than one match counts as no match.
    """
    previous: dict[str, Any] | None = None
    for _ in range(max(2, tries)):
        probe = evaluate_read(page, _CLICK_PROBE_JS, {"sel": selector, "text": text, "starts": starts}, tries=2, pause=1.0)
        steady = (
            isinstance(probe, dict)
            and bool(probe.get("found"))
            and bool(probe.get("hit"))
            and (not unique or probe.get("n") == 1)
        )
        if steady and previous and previous.get("x") == probe.get("x") and previous.get("y") == probe.get("y"):
            return probe
        previous = probe if steady else None
        time.sleep(settle)
    return None


def click_checked(
    page: Any,
    selector: str,
    text: str | None = None,
    *,
    unique: bool = True,
    tries: int = 5,
    settle: float = 0.35,
) -> bool:
    """Click the element `selector` names only when the click point really lands on it.

    A locator click scrolls the page and clicks where the element should end up. On a page that
    is still moving, or a slow machine, that point can belong to a neighbouring control (Delete
    sits next to Save and next to "Replace file"). So the point is found with locate_steady and
    that point is clicked: nothing scrolls between the check and the click.

    Returns False when no single steady element was found: nothing was clicked.
    """
    for _ in range(3):
        point = locate_steady(page, selector, text, unique=unique, tries=tries, settle=settle)
        if not point:
            return False
        page.mouse.move(point["x"], point["y"])
        time.sleep(0.2)
        # A page that is still loading can shift in the meantime: look once more, then click at once.
        now = evaluate_read(page, _CLICK_PROBE_JS, {"sel": selector, "text": text, "starts": False}, tries=2, pause=1.0)
        if isinstance(now, dict) and now.get("hit") and (now.get("x"), now.get("y")) == (point["x"], point["y"]):
            page.mouse.click(point["x"], point["y"])
            return True
    return False


def css_quote(value: str) -> str:
    """A string as a double-quoted CSS attribute value."""
    return '"' + str(value).replace("\\", "\\\\").replace('"', '\\"') + '"'


# While a guard is on, a real mouse press or click that does not land on the named control is
# swallowed before the page sees it. Clicks a script makes (input.click()) and file inputs pass.
_CLICK_GUARD_JS = """(a) => {
  if (window.__jobpilotGuardOff) window.__jobpilotGuardOff();
  const norm = s => String(s || "").replace(/\\s+/g, " ").trim().toLowerCase();
  const kinds = ["pointerdown", "mousedown", "pointerup", "mouseup", "click"];
  const allowed = e => {
    const t = e.target && e.target.closest ? e.target : null;
    if (!t) return false;
    if (t.closest('input[type="file"]')) return true;
    const el = t.closest(a.sel);
    if (!el || a.text === null || a.text === undefined) return !!el;
    const shown = norm(el.innerText || el.textContent);
    return a.starts ? shown.startsWith(norm(a.text)) : shown === norm(a.text);
  };
  const guard = e => { if (e.isTrusted && !allowed(e)) { e.preventDefault(); e.stopImmediatePropagation(); } };
  kinds.forEach(k => window.addEventListener(k, guard, true));
  window.__jobpilotGuardOff = () => { kinds.forEach(k => window.removeEventListener(k, guard, true)); delete window.__jobpilotGuardOff; };
  return true;
}"""
_CLICK_GUARD_OFF_JS = """() => { if (window.__jobpilotGuardOff) window.__jobpilotGuardOff(); return true; }"""


def upload_through_chooser(
    page: Any, selector: str, path: Path | str, text: str | None = None, starts: bool = False, timeout: float = 60000
) -> None:
    """Give a file to a control that opens the system file chooser (the page has no file input).

    The browser driver makes this click itself, by selector, so it cannot go through
    click_checked. Instead the control must first be steady, and for the time of the upload the
    page ignores any click that lands elsewhere ("Delete" sits right below "Replace file").
    `text` is the exact text the control shows, or its beginning with starts=True. Raises when the control is not there.
    """
    if not locate_steady(page, selector, text, starts=starts):
        raise RuntimeError(f"the upload control {text or selector} was not found")
    if page.evaluate(_CLICK_GUARD_JS, {"sel": selector, "text": text, "starts": starts}) is not True:
        raise RuntimeError("the page could not be guarded against a stray click: nothing was uploaded")
    target = f"{selector}:has-text({css_quote(text)})" if text else selector
    try:
        if hasattr(type(page), "upload_via_chooser"):  # the opencode browser bridge
            page.upload_via_chooser(target, str(path), timeout=timeout)
        else:  # Playwright
            with page.expect_file_chooser(timeout=timeout) as chooser:
                page.locator(target).first.click()
            chooser.value.set_files(str(path))
    finally:
        try:
            page.evaluate(_CLICK_GUARD_OFF_JS)
        except Exception as exc:  # the upload may have moved to another page: the guard went with the old one
            logger.debug("Click guard not removed: %s", exc)


def mask_phone(text: str) -> str:
    """A phone number with only its country code and last two digits readable (for reports and logs)."""
    raw = str(text or "").strip()
    digits = re.sub(r"\D", "", raw)
    if len(digits) < 6:
        return "(none)" if not digits else "*" * len(digits)
    code = f"+{digits[:-10]} " if raw.startswith("+") and len(digits) > 10 else ""
    return f"{code}{'*' * 8}{digits[-2:]}"


# Only ever declines: "Accept" is never clicked. Looks inside cookie/consent boxes only.
_DECLINE_COOKIES_JS = """() => {
  const boxes = document.querySelectorAll('[data-consent-ui], [id*="cookie" i], [class*="cookie" i], [id*="consent" i], [class*="consent" i], [aria-label*="cookie" i]');
  const decline = /^(reject|reject all|reject non-essential|decline|decline all|(use )?only (necessary|essential)( cookies)?|(use )?(necessary|essential) (cookies )?only|(use )?(necessary|essential) cookies)$/i;
  for (const box of boxes) {
    // A cookie banner, never the page itself or a consent question inside an application form.
    if (box === document.body || box === document.documentElement) continue;
    if (box.closest('form') || box.querySelector('form, input[type="text"], input[type="email"], input[type="file"], textarea')) continue;
    if (!/cookie/i.test(box.innerText || '')) continue;
    for (const el of box.querySelectorAll('button, [role="button"]')) {
      if (el.offsetWidth && decline.test((el.innerText || '').trim())) { el.click(); return true; }
    }
  }
  return false;
}"""


def decline_cookie_banner(page: Any) -> bool:
    """Close a cookie banner that covers the form, keeping only necessary cookies."""
    try:
        return page.evaluate(_DECLINE_COOKIES_JS) is True
    except Exception as exc:
        logger.debug("Cookie banner not checked: %s", exc)
        return False
