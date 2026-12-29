"""Internshala discovery, Apply modal & external apply, and student/fresher resume creator."""

from __future__ import annotations

import html
import json
import re
import time
from datetime import date
from pathlib import Path
from typing import Any, Iterator

from jobpilot.browse_bridge import action_may_have_landed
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
    evaluate_read,
)
from jobpilot.platforms.external_apply import apply_on_external_site
from jobpilot.platforms.submission import confirm_submission, submission_markers, unverified
from jobpilot.profile_facts import project_key, project_link
from jobpilot.roles import non_ai_roles
from jobpilot.safety import (
    CaptchaOrBlockError,
    check_page_safety,
    find_text_captcha,
    is_lost_tab_error,
)
from jobpilot.tailor import TailoredContent, extract_recruiter_email
from jobpilot.tracker import compute_url_hash
from jobpilot.workflow import _body_text, page_says_you_applied

logger = get_logger("platforms.internshala")


def _internshala_page_suffix(page_num: int) -> str:
    return f"/page-{page_num}/" if page_num > 1 else "/"


def _internshala_feed_urls(roles: list[str], locations: list[str], page_num: int = 1) -> list[str]:
    """Internshala's own AI and Python lists; none when no configured role is an AI role."""
    others = non_ai_roles(roles)
    if others and len(others) == len(roles):
        return []
    suffix = _internshala_page_suffix(page_num)
    feeds = [
        f"https://internshala.com/jobs/artificial-intelligence-ai-jobs{suffix}",
        f"https://internshala.com/internships/artificial-intelligence-ai-internship{suffix}",
        f"https://internshala.com/jobs/python-django-jobs{suffix}",
    ]
    if any("remote" in (l or "").lower() for l in locations):
        feeds.append(f"https://internshala.com/jobs/work-from-home-artificial-intelligence-ai-jobs{suffix}")
    return feeds


def _internshala_role_urls(role: str, locations: list[str], page_num: int = 1) -> list[str]:
    """One role's lists. A role that is not an AI role has no feed above, so it gets internships too."""
    slug = re.sub(r"[^a-z0-9]+", "-", role.lower()).strip("-")
    if not slug:
        return []
    suffix = _internshala_page_suffix(page_num)
    urls = [f"https://internshala.com/jobs/{slug}-jobs{suffix}"]
    if non_ai_roles([role]):
        urls.append(f"https://internshala.com/internships/{slug}-internship{suffix}")
        if any("remote" in (l or "").lower() for l in locations):
            urls.append(f"https://internshala.com/jobs/work-from-home-{slug}-jobs{suffix}")
    return urls


def build_internshala_search_urls(roles: list[str], locations: list[str], page_num: int = 1) -> list[str]:
    """Internshala discovery addresses: the AI feeds for AI roles, then the first three roles' own lists."""
    urls = _internshala_feed_urls(roles, locations, page_num)
    for role in roles[:3]:
        urls += [u for u in _internshala_role_urls(role, locations, page_num) if u not in urls]
    return urls

# --- Questions beside a text box (also used by the Indeed and Wellfound adapters) ------------

# Words that only say "write here". They are not a question, wherever they stand.
_NOT_A_QUESTION_RE = re.compile(
    r"(?:"
    r"(?:please )?(?:enter|type|write|add|provide|give)(?: in)?(?: (?:your|the|some|an?|any))?"
    r"(?: (?:text|answers?|response|reply|message|description|details|something|here|below))*|"
    r"(?:your |the )?(?:answer|response|text|message)(?: (?:here|below))?|"
    r"(?:please )?(?:select|choose|pick)(?: (?:an?|one|your|the))?(?: (?:option|answer|value))?|"
    r"(?:(?:additional|assessment|screening|custom|dropdown|employer|other) )?questions?(?: \d+)?(?: of \d+)?|"
    r"optional|required|this field is required|"
    r"(?:max(?:imum)?|min(?:imum)?)\.? ?\d+ (?:characters?|words?)|"
    r"\d+ ?(?:/|of) ?\d+(?: (?:characters?|words?))?|"
    r"\d+ (?:characters?|words?)(?: (?:left|remaining))?|"
    r"q?\d*"
    r")[\s.:*()\u2026-]*",
    re.I,
)
# A sample answer in a placeholder, not the name of the field.
_SAMPLE_RE = re.compile(r"e\.? ?g\b|ex\b|example\b|https?:|www\.|\d", re.I)

# What names a box: its label, its attributes, and the text above it, one list of lines per
# surrounding block, smallest first. Text above an earlier box belongs to that box, and text on
# another control's label to that control.
_BOX_TEXT_JS = r"""el => {
  const clean = s => (s || '').replace(/\s+/g, ' ').trim();
  const shown = e => !!(e.offsetWidth || e.offsetHeight || e.getClientRects().length);
  const byId = clean((el.getAttribute('aria-labelledby') || '').split(/\s+/)
    .map(id => { const e = id && document.getElementById(id); return e ? e.innerText : ''; }).join(' '));
  const label = clean([...(el.labels || [])].map(l => l.innerText).join(' '));
  const isControl = e => e.matches('textarea, select, [contenteditable="true"], input:not([type="hidden"])') && shown(e);
  const ofOther = e => { const l = e.closest('label'); return !!l && !!l.control && l.control !== el; };
  const above = [];
  let block = el.parentElement;
  for (let depth = 0; block && block !== document.body && depth < 7; depth++, block = block.parentElement) {
    const walker = document.createTreeWalker(block, NodeFilter.SHOW_ELEMENT | NodeFilter.SHOW_TEXT);
    let text = '', otherBox = false;
    for (let n = walker.nextNode(); n && n !== el; n = walker.nextNode()) {
      if (n.nodeType === 1) {
        if (isControl(n)) { text = ''; otherBox = true; }
        else if (!/^(inline|contents)/.test(getComputedStyle(n).display) || n.tagName === 'BR') text += '\n';
        continue;
      }
      const on = n.parentElement;
      if (shown(on) && !ofOther(on) && !on.closest('button, script, style, option, textarea, [contenteditable="true"]')) {
        text += n.nodeValue.replace(/\s+/g, ' ');
      }
    }
    above.push(text.split('\n').map(clean).filter(Boolean));
    if (otherBox) break;  // further out there is only the text of other boxes
  }
  return {label: byId || label, aria: clean(el.getAttribute('aria-label')),
          placeholder: clean(el.getAttribute('placeholder')), above: above};
}"""


class UnclearQuestionError(ManualRequiredError):
    """A box whose question cannot be read or told apart. Only a person can answer it."""

    def __init__(self, reason: str) -> None:
        super().__init__("", reason)

    def __str__(self) -> str:
        return self.reason  # there is no question to show

    def result(self, site: str) -> ApplyResult:
        # No hand-off: the AI agent would answer the same unknown question.
        return ApplyResult(status="manual", notes=f"{site}: {self.reason}", handoff=False)


def _question_text(value: Any) -> str:
    """`value` as a question, or "" when it only says "write here"."""
    text = re.sub(r"\s+", " ", value).strip().rstrip("* ").strip() if isinstance(value, str) else ""
    return "" if _NOT_A_QUESTION_RE.fullmatch(text) else text


def box_question(root: Any, box: Any) -> str:
    """The question a form control asks, or "" when none can be read."""
    try:
        read = box.evaluate(_BOX_TEXT_JS)
    except Exception as exc:
        if is_lost_tab_error(exc):
            raise
        logger.debug("Text around a form box not read: %s", exc)
        read = None
    data = read if isinstance(read, dict) else _box_attributes(root, box)
    named = _question_text(data.get("label")) or _question_text(data.get("aria"))
    if named:
        return named
    above = ""
    for lines in data.get("above") or []:
        above = " ".join(line for line in lines if _question_text(line))
        if above:
            break
    placeholder = _question_text(data.get("placeholder"))
    if placeholder and "?" not in above and not _SAMPLE_RE.match(placeholder):
        return placeholder
    return above[-500:].rstrip("* ").strip()


def _box_attributes(root: Any, box: Any) -> dict[str, Any]:
    """The label and attributes alone, for when the page script cannot run."""
    data: dict[str, Any] = {}
    try:
        for key, attr in (("aria", "aria-label"), ("placeholder", "placeholder")):
            data[key] = box.get_attribute(attr)
        el_id = box.get_attribute("id")
        if isinstance(el_id, str) and el_id.strip():
            label = root.locator(f'label[for="{el_id.strip()}"]').first
            if label.count() > 0:
                data["label"] = label.inner_text(timeout=500)
    except Exception as exc:
        if is_lost_tab_error(exc):
            raise
        logger.debug("Form box label not read: %s", exc)
    return data


def claim_question(question: str, asked: set[str], kind: str = "text box") -> str:
    """Return `question`, after making sure that it was read and that only one box here asks it."""
    if not question:
        raise UnclearQuestionError(f"the question for a {kind} on the form could not be read; nothing was sent")
    key = question.lower()
    if key in asked:
        raise UnclearQuestionError(
            f"two boxes on the form carry the same text ({question[:120]!r}), so what each one asks is unknown; "
            "nothing was sent"
        )
    asked.add(key)
    return question


class BoxNotFilledError(UnclearQuestionError):
    """The page did not take an answer. The answer is known, so this is not a missing question."""


def fill_box(box: Any, value: str, question: str) -> None:
    """Type into a box, and stop when it stays empty: Submit must not follow a box that refused its answer."""
    problem = f"the box did not take the answer for: {question[:200]}; nothing was sent"
    try:
        box.fill(value)
        kept = box.input_value()
    except Exception as exc:
        if is_lost_tab_error(exc):
            raise
        logger.warning("Form box not filled: %s", exc)
        raise BoxNotFilledError(problem) from exc
    if str(value).strip() and isinstance(kept, str) and not kept.strip():
        raise BoxNotFilledError(problem)


def number_only(box: Any) -> dict[str, bool]:
    """The extra argument for answer_question when the box takes nothing but a number."""
    kind = box.get_attribute("type")
    return {"numeric_only": True} if isinstance(kind, str) and kind.strip().lower() == "number" else {}


# --- Which CV goes out: job["_cv_sent"] = {"kind", "name"}, read by the check before Submit -------

_FILE_NAME_RE = re.compile(r"\S.*?\.(?:pdf|docx?)\b", re.I)
_BEFORE_NAME_RE = re.compile(r"^(?:(?:(?:de)?select(?:ed)?|upload(?:ed)?|resume|cv)\b[:\s]+)+", re.I)
_ABOUT_FILE_BOX_JS = """e => [e.name, e.id, e.getAttribute('aria-label'), e.accept,
  ...[...(e.labels || [])].map(l => l.innerText)].filter(Boolean).join(' ')"""
# A box for something else, unless it names the CV too ("CV or portfolio").
_OTHER_FILE_RE = re.compile(r"cover|photo|picture|portfolio|certificat|transcript|sample|^\W*image/[\w*, /.-]+$", re.I)
_CV_FILE_RE = re.compile(r"resume|r\u00e9sum\u00e9|curriculum|\bcv\b", re.I)
# The browser's own file box shows the name itself, so it is not in the text of the page.
_SHOWS_FILE_JS = """(e, name) => { const r = e.getBoundingClientRect(), st = getComputedStyle(e);
  return !e.disabled && r.width > 1 && r.height > 1 && st.visibility !== 'hidden' && Number(st.opacity) !== 0
    && [...(e.files || [])].some(f => f.name === name); }"""


def clean_file_name(name: str) -> str:
    return _BEFORE_NAME_RE.sub("", " ".join(name.split()))


def names_in_text(text: str) -> list[str]:
    """The names of the CV files in a page's text, in full: "old resume.pdf" is not "resume.pdf"."""
    return [clean_file_name(name) for line in text.splitlines() for name in _FILE_NAME_RE.findall(line)]


def shown_text(root: Any) -> str:
    try:
        text = root.inner_text(timeout=2000)
    except Exception as exc:
        if is_lost_tab_error(exc):
            raise
        return ""
    return text if isinstance(text, str) else ""


def file_names(root: Any) -> list[str]:
    return names_in_text(shown_text(root))


def cv_file_box(root: Any) -> Any | None:
    """The file box that takes the CV, or None when the form offers none."""
    boxes = root.locator('input[type="file"]')
    count = boxes.count()
    for box in [boxes.nth(i) for i in range(count if isinstance(count, int) else 0)]:
        try:
            about = box.evaluate(_ABOUT_FILE_BOX_JS)
        except Exception as exc:
            if is_lost_tab_error(exc):
                raise
            about = ""
        if not isinstance(about, str) or _CV_FILE_RE.search(about) or not _OTHER_FILE_RE.search(about):
            return box
    return None


def shows_uploaded_cv(root: Any, box: Any, name: str) -> bool:
    """Wait until the page shows the name of the file it was given."""
    for attempt in range(10):
        if attempt:
            time.sleep(1.0)
        if clean_file_name(name) in file_names(root):
            return True
        try:
            if box.evaluate(_SHOWS_FILE_JS, name) is True:
                return True
        except Exception as exc:  # a box can be redrawn once it has the file: the text decides
            if is_lost_tab_error(exc):
                raise
    return False


def attach_cv(root: Any, text_root: Any, resume_path: Path) -> dict[str, str]:
    """Upload the CV and say which one goes out. An upload the page does not show stops the application.

    root holds the form's controls, text_root its text. Without a file box the site sends a CV it
    already has: "stored" when the only name it shows is this file's, else the profile's CV.
    """
    box = cv_file_box(root)
    if box is None:
        names = set(file_names(text_root))
        if names == {clean_file_name(resume_path.name)}:
            return {"kind": "stored", "name": resume_path.name}
        return {"kind": "site_profile", "name": names.pop() if len(names) == 1 else ""}
    try:
        box.set_input_files(str(resume_path))
    except Exception as exc:
        if is_lost_tab_error(exc):
            raise
        logger.warning("Resume upload failed: %s", exc)
        raise BoxNotFilledError("the form did not take the CV file; nothing was sent") from exc
    if not shows_uploaded_cv(text_root, box, resume_path.name):
        raise BoxNotFilledError("the form does not show the CV file after the upload; nothing was sent")
    return {"kind": "uploaded", "name": str(resume_path)}


# The names of the visible required controls still empty. A number box holding letters counts too:
# its value reads as empty. Radio buttons and checkboxes are often drawn by their label.
_EMPTY_REQUIRED_JS = r"""(el) => {
  const root = el && el.querySelectorAll ? el : document;
  const clean = s => (s || '').replace(/\s+/g, ' ').trim();
  const shown = e => {
    if (!e) return false;
    const r = e.getBoundingClientRect(), st = getComputedStyle(e);
    return r.width > 1 && r.height > 1 && st.visibility !== 'hidden' && Number(st.opacity) !== 0;
  };
  const must = e => e.required || e.getAttribute('aria-required') === 'true';
  const labelText = l => {  // without the text of the options of a dropdown inside the label
    const copy = l.cloneNode(true);
    copy.querySelectorAll('select, textarea').forEach(c => c.remove());
    return copy.textContent;
  };
  const name = e => clean([...(e.labels || [])].map(labelText).join(' ')) || clean(e.getAttribute('aria-label'))
    || clean(e.getAttribute('placeholder')) || clean(e.name) || 'a box without a name';
  const skip = ['hidden', 'file', 'search', 'submit', 'button', 'image', 'reset'];
  const out = [], groups = new Set();
  for (const e of root.querySelectorAll('input, select, textarea')) {
    if (e.disabled || e.readOnly || skip.includes(e.type)) continue;
    if (e.type === 'radio' || e.type === 'checkbox') {
      if (![e, ...(e.labels || []), e.parentElement].some(shown)) continue;
      if (e.type === 'checkbox') { if (must(e) && !e.checked) out.push(name(e)); continue; }
      const box = e.closest('fieldset, [role="radiogroup"]');
      const members = [...root.querySelectorAll('input[type="radio"]')]
        .filter(o => o === e || (e.name ? o.name === e.name && o.form === e.form : box && box.contains(o)));
      if (groups.has(e)) continue;
      members.forEach(o => groups.add(o));
      if (members.some(o => o.checked) || !(members.some(must) || (box && must(box)))) continue;
      const legend = box && box.querySelector('legend');
      out.push(clean(legend && legend.innerText) || clean(box && box.getAttribute('aria-label')) || name(e));
      continue;
    }
    if (!shown(e) || e.getAttribute('aria-hidden') === 'true') continue;
    // A picker shows its choice next to the input, which stays empty.
    if (e.tagName === 'INPUT' && (e.getAttribute('role') === 'combobox' || e.id.startsWith('react-select-'))) continue;
    const option = e.tagName === 'SELECT' && e.selectedIndex === 0 ? clean(e.options[0].text) : '';
    const empty = !clean(e.value) || /^\W*(?:please )?(?:select|choose)\b/i.test(option);
    if (empty && (must(e) || (e.validity && e.validity.badInput))) out.push(name(e));
  }
  return out;
}"""


def require_no_empty_box(root: Any) -> None:
    """Call before Submit with the page or the form: raises when a visible required box is still empty."""
    try:
        empty = root.evaluate(_EMPTY_REQUIRED_JS)
    except Exception as exc:
        if is_lost_tab_error(exc):
            raise
        raise BoxNotFilledError("the form could not be checked before Submit; nothing was sent") from exc
    if isinstance(empty, list) and empty:
        names = "; ".join(str(name)[:120] for name in empty[:3])
        raise BoxNotFilledError(f"a required box is still empty: {names}; nothing was sent")


def stopped_before_submit(job: dict[str, Any]) -> ApplyResult | None:
    """Ask the engine's optional last check. A result means: do not click Submit.

    Call it directly before the click, after every other check: passing uses up your approval.
    """
    hook = job.get("_before_submit")
    if not callable(hook):
        return None
    try:
        reasons = hook() or []
    except Exception as exc:
        # A check that cannot run has not said yes, and nothing has been sent so far.
        logger.warning("The check before Submit failed: %s", exc)
        reasons = ["the last check could not run"]
    text = reasons if isinstance(reasons, str) else "; ".join(str(reason) for reason in reasons)
    return ApplyResult(status="manual", handoff=False, notes=f"Stopped before Submit: {text}") if reasons else None


# --- The site's own limit on applications ---------------------------------------------------------

_LIMIT_START = r"^\W*(?:(?:error|sorry|oops|429)\W+)*"
_LIMIT_RE = re.compile(
    r"\byou(?:['\u2019]ve| have)?\b.{0,40}\b(?:reached|exceeded|hit|exhausted|crossed|used (?:up|all)|run out of)\b"
    r".{0,60}\b(?:limit|quota|maximum|applications?)\b"
    r"|\byour\b.{0,40}\b(?:limit|quota)\b.{0,30}\b(?:reached|exceeded|exhausted|expired|crossed|over)\b",
    re.I,
)
_LIMIT_ABOUT_RE = re.compile(r"\bappl|\bsubmissions?\b|\brequests?\b|\btoday|\btomorrow\b|\bdaily\b|\b24 hours\b", re.I)
_CLEAR_LIMIT_RE = re.compile(
    r"\byou(?:['\u2019]ve| have)? (?:applied|apply|sent|submitted)\b.{0,20}\btoo many\b"
    r"|\bwe limit (?:the number of |your )?(?:daily |easy apply )?(?:submissions|applications)\b"
    rf"|{_LIMIT_START}(?:the )?(?:(?:daily|weekly|today['\u2019]s|easy|apply|job|applications?|maximum) )+(?:limit|quota)\b"
    r".{0,30}\b(?:reached|exceeded|exhausted|expired|hit|over)\b"
    rf"|{_LIMIT_START}too many (?:job )?(?:applications|requests|attempts)\b",
    re.I,
)


def limit_message(page: Any) -> str:
    """The sentence in which the site says that no more applications are taken now, or ""."""
    for line in _body_text(page).splitlines():
        for sentence in re.findall(r"[^.!?]+[.!?]*", line):
            text = " ".join(sentence.split())
            if len(text) > 200 or text.endswith("?"):
                continue
            if _CLEAR_LIMIT_RE.search(text) or (_LIMIT_RE.search(text) and _LIMIT_ABOUT_RE.search(text)):
                return text[:150]
    return ""


def limit_result(page: Any, site: str) -> ApplyResult | None:
    """Before a click. The engine reads "daily limit" in the notes and leaves the site alone for the day."""
    said = limit_message(page)
    if not said:
        return None
    return ApplyResult(status="manual", handoff=False, notes=f'{site} daily limit: the site says "{said}"; nothing was sent')


def limit_after_click(page: Any, label: str) -> ApplyResult | None:
    """After the final click. It may have gone through all the same, so only the user can clear it."""
    said = limit_message(page)
    return unverified(label, f'the site answered with a daily limit message ("{said}")') if said else None


# --- The clicks -----------------------------------------------------------------------------------


def require_no_captcha(page: Any, platform: str) -> None:
    """Raise while the page shows any CAPTCHA, also one that asks for the characters in a picture."""
    check_page_safety(page, platform)
    reason = find_text_captcha(page)
    if reason:
        raise CaptchaOrBlockError(platform=platform or "unknown", reason=reason, url=str(getattr(page, "url", "")))


# These five sites are known, so plain rules do here: a label that promises to send, and an Apply
# button standing in a form together with boxes to fill in.
_LABEL_JS = "e => [e.innerText, e.getAttribute('aria-label'), e.value].filter(Boolean).join(' | ')"
_SENDING_LABEL_RE = re.compile(r"\b(?:submit|send|confirm|finish|complete|done)\b", re.I)
_IN_A_FORM_JS = r"""e => { const form = e.form || e.closest('form');
  return !!form && [...form.elements].some(b => b.tagName !== 'BUTTON' && b.getBoundingClientRect().width > 0
    && !/^(hidden|submit|button|image|reset|search)$/.test(b.type)); }"""


def require_step_button(button: Any) -> None:
    """Next, Continue, Review: such a click comes without the last check, so it must not be able to send."""
    label = button.evaluate(_LABEL_JS)
    if isinstance(label, str) and _SENDING_LABEL_RE.search(label):
        raise UnclearQuestionError("the button for the next step may send the application; nothing was sent")


def open_form(page: Any, job: dict[str, Any], button: Any, *, site: str, wait: float = 1.5) -> ApplyResult | None:
    """Click the Apply button that opens the form, also in a dry run. A result means: go no further."""
    if button.evaluate(_IN_A_FORM_JS) is True:
        return ApplyResult(
            status="manual", handoff=False, notes=f"{site}: the Apply button may send the form at once; nothing was sent"
        )
    before = submission_markers(page, job)
    button.click()
    time.sleep(wait)
    require_no_captcha(page, str(job.get("platform") or site.lower()))
    if submission_markers(page, job) - before:
        return unverified(f"{site} Apply", "the site showed it as sent at once, before any form")
    return limit_result(page, site)


def submit_and_confirm(page: Any, job: dict[str, Any], button: Any, *, label: str, badge: str = "") -> ApplyResult:
    """The one final click of a live run: last checks, the click, then what the site says about it."""
    before = submission_markers(page, job, badge)
    require_no_captcha(page, str(job.get("platform") or ""))  # it may have come while the form was filled
    stopped = limit_result(page, label) or stopped_before_submit(job)
    if stopped is not None:
        return stopped
    try:
        button.click()
    except Exception as exc:
        if not action_may_have_landed(exc):
            raise  # the click never started, so nothing was sent
        logger.warning("%s: the browser gave no answer to the final click; reading the page", label)
    for _ in range(3):  # before confirm_submission leaves the page; nothing in here raises
        time.sleep(1.0)
        if submission_markers(page, job, badge) - before:
            break
        limited = limit_after_click(page, label)
        if limited is not None:
            return limited
    return confirm_submission(page, job, before, label=label, badge=badge)


# Internshala's cover letter box. A first box asking anything else gets its own answer.
_COVER_BOX_RE = re.compile(r"cover letter|hired for this|why should you|why should we|about yourself|introduce", re.I)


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
    """("YYYY-MM" start, "YYYY-MM" end, still ongoing) from text such as "Jan 2021 - Present"; "" when absent."""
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


def github_profile_link(profile: dict[str, Any] | None) -> str:
    """The GitHub profile (not a repository) among the profile's links."""
    for link in (profile or {}).get("links") or []:
        bare = re.sub(r"^https?://(www\.)?", "", str(link).strip(), flags=re.I).strip("/")
        if bare.lower().startswith("github.com/") and bare.count("/") == 1:
            return f"https://{bare}"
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
        max_pages = max(1, int((config.get("search") or {}).get("max_pages_per_query", 2)))
        known_hashes = set(config.get("_known_url_hashes") or ())
        budget = DiscoveryBudget.of(config)
        seen_urls: set[str] = set()
        ended: set[str] = set()  # lists that had no more jobs on an earlier page

        for page_num, first_page_url, search_url in self._search_pages(budget, roles, locations, max_pages):
            if budget.done:
                break
            if first_page_url in ended:
                continue
            logger.info("Internshala search (p%d): %s", page_num, search_url)
            page.goto(search_url, wait_until="domcontentloaded")
            time.sleep(2.5)
            check_page_safety(page, self.platform)

            links = page.locator('a[href*="/job/detail/"], a[href*="/internship/detail/"]')
            cnt = links.count()
            if not isinstance(cnt, int) or cnt == 0:
                ended.add(first_page_url)
                continue

            candidates: list[tuple[str, str]] = []
            for idx in range(min(cnt, 120)):
                el = links.nth(idx)
                href = (el.get_attribute("href") or "").split("?")[0]
                if not href:
                    continue
                full_url = f"https://internshala.com{href}" if href.startswith("/") else href
                if full_url in seen_urls or compute_url_hash(full_url) in known_hashes:
                    continue
                title = next((ln.strip() for ln in (el.inner_text(timeout=600) or "").splitlines() if ln.strip()), "")
                if not title or find_excluded_title_term(title, exclude_title_terms) or is_senior_title(title, senior_keywords):
                    continue
                seen_urls.add(full_url)
                if not budget.title_ok(title):
                    continue
                candidates.append((full_url, title))
                if len(candidates) >= max_jobs_per_query:
                    break

            for job_url, card_title in candidates:
                if budget.done:
                    break
                try:
                    page.goto(job_url, wait_until="domcontentloaded")
                    time.sleep(1.5)
                    check_page_safety(page, self.platform)
                    title = self._first_text(page, [".profile", "h1"]) or card_title
                    if find_excluded_title_term(title, exclude_title_terms):
                        budget.opened += 1
                        continue
                    company = self._first_text(page, [".company_name", "a.link_display_like_text"])
                    loc_text = self._first_text(page, ["#location_names", ".location_link"]) or "India"
                    desc = self._first_text(page, [".internship_details", ".detail_view", "main"])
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
                    logger.warning("Failed reading Internshala job %s: %s", job_url, exc)
                    continue
                yield posting

    @staticmethod
    def _search_pages(
        budget: DiscoveryBudget, roles: list[str], locations: list[str], max_pages: int
    ) -> Iterator[tuple[int, str, str]]:
        """(page, that list's first page, address): Internshala's own lists, then every role in turn."""
        used: set[str] = set()

        def fresh(pairs: list[tuple[str, str]], page_num: int) -> Iterator[tuple[int, str, str]]:
            for first, url in pairs:
                if url and url not in used:
                    used.add(url)
                    yield page_num, first, url

        def feeds(page_num: int) -> list[tuple[str, str]]:
            return list(zip(_internshala_feed_urls(roles, locations), _internshala_feed_urls(roles, locations, page_num)))

        yield from fresh(feeds(1), 1)
        last_page = 1
        # Role lists are for all of India, so the locations do not multiply them.
        for page_num, role, _ in budget.searches(roles, [""], max_pages):
            if page_num != last_page:
                last_page = page_num
                yield from fresh(feeds(page_num), page_num)
            pairs = zip(_internshala_role_urls(role, locations), _internshala_role_urls(role, locations, page_num))
            yield from fresh(list(pairs), page_num)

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

        # Not a plain "already applied" search: popular listings carry the promo line
        # "150+ candidates have already applied", which is about other people.
        if page_says_you_applied(self._first_text(page, ["body"]) or ""):
            return ApplyResult(status="skipped", notes="Already applied on Internshala")
        limited = limit_result(page, "Internshala")
        if limited is not None:
            return limited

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

        stopped = open_form(page, job, apply_btn, site="Internshala")
        if stopped is not None:
            return stopped
        proceed = page.locator('button:has-text("Proceed to application")').first
        try:
            if proceed.count() > 0 and proceed.is_visible(timeout=1500):
                require_step_button(proceed)
                proceed.click()
                time.sleep(1.5)

            asked: set[str] = set()
            textareas = page.locator("#application_form textarea, form textarea")
            for idx in range(textareas.count()):
                ta = textareas.nth(idx)
                if not ta.is_visible(timeout=300) or (ta.input_value(timeout=200) or "").strip():
                    continue
                question = box_question(page, ta)
                if idx == 0 and ("?" not in question or _COVER_BOX_RE.search(question)):
                    fill_box(ta, tailored.cover_note, question or "cover letter")
                else:
                    claim_question(question, asked)
                    fill_box(ta, form_answerer.answer_question(question, job_context=job), question)

            cv = attach_cv(page, page.locator("body").first, resume_path)
            sub_btn = page.locator('#submit, input[type="submit"][value*="Submit" i], button:has-text("Submit")').first
            if sub_btn.count() == 0 or not sub_btn.is_visible(timeout=1500):
                return ApplyResult(status="manual", notes="Internshala Submit button not found")
            require_no_empty_box(page)
            job["_cv_sent"] = cv
            return submit_and_confirm(page, job, sub_btn, label="Internshala Apply")
        except UnclearQuestionError as exc:
            return exc.result("Internshala Apply")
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
