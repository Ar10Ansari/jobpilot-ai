"""Universal external company-site, careers directory, Google Forms, and ATS form engine."""

from __future__ import annotations

import re
import time
from functools import partial
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urljoin, urlparse

from jobpilot.browse_bridge import action_may_have_landed
from jobpilot.forms import FormAnswerer, ManualRequiredError, should_tick_checkbox
from jobpilot.logger import get_logger
from jobpilot.platforms.base import ApplyResult, TailoredContent, decline_cookie_banner
from jobpilot.platforms.submission import _NOT_A_CONFIRMATION_RE
from jobpilot.safety import (
    CaptchaOrBlockError,
    SubmitGate,
    SubmitStop,
    SubmitStopped,
    captcha_to_solve,
    check_page_safety,
    click_sends,
    cv_was_dropped,
    facts_of,
    is_lost_tab_error,
    is_sum_check,
    page_and_frames,
    read_control,
    shows_a_form,
    tab_is_gone,
)
from jobpilot.workflow import page_says_job_closed, page_says_you_applied

logger = get_logger("external_apply")

_LOGIN_WALL_PHRASES = (
    "sign in to apply",
    "log in to apply",
    "login to apply",
    "create an account",
    "create account",
    "already have an account",
    "register to apply",
    "forgot your password",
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
    "we will get back to you",
    "application submitted successfully",
    "applied successfully",
    "your application has been successfully submitted",
    "your application was submitted",
    "we've received your application",
    "we\u2019ve received your application",
    "thank you for your application",
    "thanks for your application",
    "thank you for submitting your application",
    "your response has been submitted",
    "your submission has been received",
)


def _confirmations(text: str) -> set[str]:
    """The sentences on a page that say an application was received.

    "Once your application has been submitted ..." and "could not be successfully submitted"
    carry the same words and confirm nothing, so what stands before the wording is checked too.
    """
    found: set[str] = set()
    for line in (text or "").lower().splitlines():
        for sentence in re.findall(r"[^.!?]+[.!?]*", line):
            clean = " ".join(sentence.split())
            at = min((clean.find(p) for p in _CONFIRMATION_PHRASES if p in clean), default=-1)
            if at >= 0 and not clean.endswith("?") and not _NOT_A_CONFIRMATION_RE.search(clean[:at]):
                found.add(clean)
    return found


_NON_APPLICATION_BTN_RE = re.compile(
    r"\b(get a free quote|request a quote|free quote|sign\s*up|subscribe|newsletter|book\s+a\s+demo|request\s+demo|contact\s+sales)\b",
    re.I,
)

_CLOSED_JOB_PHRASES = (
    "we are no longer accepting",
    "no longer accepting new profiles",
    "no longer accepting applications",
    "this job is no longer available",
    "position has been closed",
    "job has expired",
    "posting has expired",
)

_NOISE_FIELD_WORDS = (
    "newsletter",
    "subscribe",
    "search",
    "cookie",
    "coupon",
    "promo",
    "honeypot",
    "g-recaptcha",
    "captcha",
    "iti-0__search",
    "nickname_hp",
    "image text",
    "characters shown",
    "text shown",
)


_NEXT_RE = re.compile(r"^\s*(?:next(?: step)?|continue|proceed|save (?:and|&) (?:next|continue))\b[\s>\u2192\u00bb]*$", re.I)
_FINAL_WORD_RE = re.compile(r"\bsubmit\b|send application", re.I)
_BARE_SUBMIT_RE = re.compile(
    r"^\s*(?:apply(?: now)?(?: (?:for|to) (?:this|the) (?:job|position|role|opening))?|"
    r"(?:send|submit)(?: (?:my |your |the )?application)?|finish|i(?:'|\u2019)?m interested)\s*$",
    re.I,
)
_APPLY_CTA_RE = re.compile(
    r"^\s*(?:apply(?: (?:now|manually|online|here))?|apply (?:for|to) .{0,40}|i(?:'|\u2019)?m interested)[\s>\u2192\u00bb]*$",
    re.I,
)
_STRONG_CTA = (
    'button:has-text("Apply Manually"), a:has-text("Apply Manually"), '
    'button:has-text("Apply Now"), a:has-text("Apply Now"), '
    'button:has-text("Apply for this job"), a:has-text("Apply for this job"), '
    'button:has-text("Apply for This Job"), a:has-text("Apply for This Job"), '
    'button:has-text("Apply for this position"), a:has-text("Apply for this position"), '
    'button:has-text("I\'m interested"), a:has-text("I\'m interested"), '
    'lyte-button:has-text("I\'m interested") button, lyte-button:has-text("Apply Now") button'
)
_ANY_CTA = 'a:has-text("Apply"), button:has-text("Apply"):not([type="submit"])'


def _btn_text(el: Any) -> str:
    for read in (lambda: el.inner_text(timeout=200), lambda: el.get_attribute("value")):
        try:
            txt = read()
        except Exception:
            continue
        if isinstance(txt, str) and txt.strip():
            return re.sub(r"\s+", " ", txt).strip()
    return ""


def _visible_matches(loc: Any) -> Any:
    for i in range(min(_safe_count(loc), 15)):
        try:
            el = loc.first if i == 0 else loc.nth(i)
            if el.is_visible(timeout=300):
                yield el
        except Exception:
            continue


def _is_mail_link(el: Any) -> bool:
    try:
        href = el.get_attribute("href")
    except Exception:
        return False
    return isinstance(href, str) and href.strip().lower().startswith("mailto:")


def _find_cta(page: Any, selector: str) -> Any | None:
    """The first visible Apply link or button that opens something and cannot send a form."""
    for el in _visible_matches(page.locator(selector)):
        text = _btn_text(el)
        if text and not _APPLY_CTA_RE.search(text):
            continue
        if not _is_mail_link(el) and not click_sends(page, el):
            return el
    return None


_FORM_MARKS = 'input[type="file"], input[type="email"], form textarea:not([name*="captcha"])'


def _wait_for_content(page: Any) -> None:
    """Give JS pages and late ATS frames up to about 15s to show something to act on.

    A search box or a newsletter field is there long before the form is, so other fields
    only end the wait after a few seconds.
    """
    fields = 'input:not([type="hidden"]):not([type="search"]), textarea, [role="listitem"]'
    for poll in range(30):
        contexts = page_and_frames(page)
        if any(_safe_count(c.locator(_FORM_MARKS + ', [role="listitem"] [role="heading"]')) > 0 for c in contexts):
            return
        if poll >= 8 and any(_safe_count(c.locator(fields)) > 0 for c in contexts):
            return
        if _find_cta(page, f"{_STRONG_CTA}, {_ANY_CTA}") is not None:
            return
        time.sleep(0.5)


def _find_submit(root: Any, filled: int) -> Any | None:
    """The final Submit control of the form; Next and Continue are never one."""
    specific = (
        'lyte-button:has-text("Submit Application") button:visible, '
        'button#btn-submit:visible, '
        'button.template-btn-submit:visible, '
        'button#submit-id-submit:visible, '
        'button[type="submit"]:has-text("Submit"):visible, '
        'button:has-text("Submit application"):visible, '
        'button:has-text("Submit Application"):visible, '
        'button:has-text("Send application"):visible, '
        'button[type="submit"]:not(:has-text("similar jobs")):visible, '
        'input[type="submit"]:visible'
    )
    for el in _visible_matches(root.locator(specific)):
        if not _NEXT_RE.search(_btn_text(el)):
            return el
    if filled:
        broad = ", ".join(
            f'{tag}:has-text("{word}"):visible'
            for tag in ("button", '[role="button"]')
            for word in ("Apply", "Send", "Submit", "Finish", "interested")
        ) + ', input[type="button"]:visible'
        for el in _visible_matches(root.locator(broad)):
            if _BARE_SUBMIT_RE.search(_btn_text(el)):
                return el
    return None


def _find_next(root: Any) -> Any | None:
    loc = root.locator(
        'button:has-text("Next"):visible, button:has-text("Continue"):visible, button:has-text("Proceed"):visible, '
        '[role="button"]:has-text("Next"):visible, [role="button"]:has-text("Continue"):visible, '
        '[role="button"]:has-text("Proceed"):visible, '
        'input[type="submit"][value*="Next" i]:visible, input[type="submit"][value*="Continue" i]:visible, '
        'input[type="submit"][value*="Proceed" i]:visible, input[type="button"][value*="Next" i]:visible, '
        'input[type="button"][value*="Continue" i]:visible'
    )
    return next((el for el in _visible_matches(loc) if _NEXT_RE.search(_btn_text(el))), None)


def _outside_the_form(page: Any, find: Any) -> Any | None:
    """A button of the form that stands elsewhere on the page, never one that belongs to another form."""
    el = find(page)
    return el if el is not None and read_control(el).get("form") in ("", "filled") else None


def form_is_gone(page: Any) -> bool:
    """After a step: neither a box nor a button to go on or send is left. A slow step gets a few seconds."""
    for wait in (1.0, 2.0, 3.0, 0.0):
        if shows_a_form(page) or any(_find_submit(c, 1) or _find_next(c) for c in page_and_frames(page)):
            return False
        time.sleep(wait)
    return True


def _sent_by_a_step(page: Any, before: set[str]) -> str:
    """What says that a step button sent the application after all, or ''.

    before: the confirmations the page showed before the click.
    """
    if set().union(*(_confirmations(_body_text_lower(c)) for c in page_and_frames(page))) - before:
        return "a confirmation"
    return "no form any more" if form_is_gone(page) else ""


def _step_signature(ctx_obj: Any) -> str:
    return f"{_body_text_lower(ctx_obj)}|{_safe_count(ctx_obj.locator('input, textarea, select'))}"


def _is_non_application_form(button_text: str, form_text: str = "") -> bool:
    """Return True if a form appears to be a sales/quote/newsletter form rather than a job application."""
    combined = f"{button_text}\n{form_text}".lower()
    if _NON_APPLICATION_BTN_RE.search(button_text or ""):
        return True
    if _NON_APPLICATION_BTN_RE.search(combined) and not any(
        w in combined for w in ("resume", "cv", "cover letter", "job application", "apply now", "work experience", "linkedin", "position")
    ):
        return True
    return False


def _decode_safety_redirect(url: str) -> str:
    """Decode LinkedIn /safety/go/?url=... wrapper if present."""
    raw = (url or "").strip()
    if "/safety/go" in raw.lower():
        try:
            qs = parse_qs(urlparse(raw).query)
            if qs.get("url"):
                return str(qs["url"][0]).strip()
        except Exception:
            pass
    return raw


def _safe_count(loc: Any) -> int:
    try:
        cnt = loc.count()
        return cnt if isinstance(cnt, int) else 0
    except Exception:
        return 0


def _body_text_lower(page: Any) -> str:
    try:
        return (page.locator("body").first.inner_text(timeout=2000) or "").lower()
    except Exception:
        return ""


def _read_body_lower(page: Any) -> str | None:
    """The page's text in lower case, or None when it could not be read.

    Around Submit the difference matters: an unreadable page is neither "no confirmation"
    nor a blank baseline against which every word on the page would look new.
    """
    try:
        return (page.locator("body").first.inner_text(timeout=2000) or "").lower()
    except Exception:
        return None


_NOT_VERIFIED_EXTERNAL = (
    "NOT verified: Submit was clicked on the external site but {why}. "
    "Check your email or the site before applying again. ({url})"
)
_NOT_VERIFIED_STEP = "NOT verified: {why}. Check your email or the site before applying again. ({url})"


_LOGIN_URL_TOKENS = (
    "/login", "/signin", "/sign-in", "/sign_in", "/auth/", "/sso/", "authkit.app", "/account/create",
    "/register", "/signup", "/sign-up", "/sign_up",
)
# Sign-in services, and hosts that only ever show a sign-in page.
_LOGIN_HOST_RE = re.compile(
    r"^(?:accounts?|login|signin|sign-in|auth|sso|idp|identity)\.|\.(?:okta|auth0|onelogin)\.com$|^login\.microsoftonline\.com$"
)
# Application systems where every applicant needs an account before the form opens.
_ACCOUNT_ATS_HOSTS = ("myworkdayjobs.com", "myworkday.com", "myworkdaysite.com", "oraclecloud.com", "taleo.net", "sapsf.com")
# A "submit" button with one of these labels belongs to a sign-in or sign-up form, not an application.
_ACCOUNT_BTN_RE = re.compile(
    r"\b(?:sign\s*in|log\s*in|login|sign\s*up|signup|register|create (?:an? |my )?account|send (?:otp|code)|verify (?:otp|email))\b",
    re.I,
)


def _has_visible_password(frame: Any) -> bool:
    try:
        loc = frame.locator('input[type="password"]')
        for idx in range(min(_safe_count(loc), 5)):  # the first one may be a hidden header login
            if loc.nth(idx).is_visible(timeout=300) is True:
                return True
    except Exception:
        pass
    return False


_VALIDATION_ERROR_PHRASES = ("is required", "please enter", "invalid ", "field is required", "cannot be empty")
_SERVER_ERROR_PHRASES = (
    "something went wrong", "try again later", "an error occurred", "unexpected error", "internal server error",
    "session has expired", "session expired",
)


def _looks_like_login_page(page: Any) -> bool:
    """True for sign-in / account-creation pages. The agent never types into these.

    A login form has inputs and a submit button, so it would otherwise pass for an
    application form; a visible password field or an auth URL gives it away.
    """
    url_l = str(getattr(page, "url", "") or "").lower()
    if any(tok in url_l for tok in _LOGIN_URL_TOKENS) or _LOGIN_HOST_RE.search(urlparse(url_l).hostname or ""):
        return True
    # Embedded ATS logins live in an iframe, so look in every frame.
    frames = [page]
    try:
        frames += [f for f in list(getattr(page, "frames", None) or []) if f is not page][:8]
    except Exception:
        pass
    return any(_has_visible_password(f) for f in frames)


def _still_at_login(page: Any) -> bool:
    """A login page that does not pass by itself. With a saved session, a sign-in address only
    forwards to the form, so an address without a password field gets a few seconds."""
    for _ in range(4):
        if not _looks_like_login_page(page):
            return False
        if any(_has_visible_password(c) for c in page_and_frames(page)[:9]):
            return True
        time.sleep(1.0)
    return _looks_like_login_page(page)


def _login_result(url: str) -> ApplyResult:
    # The address is kept so that you can sign in there once; the engine never does it for you.
    from jobpilot.ai_browser_agent import employer_url

    return ApplyResult(
        status="manual", notes=f"External site requires login/account creation: {url}", company_url=employer_url(url)
    )


_EMAIL_APPLY_RE = re.compile(
    r"(?:\b(?:send|e-?mail|share|submit|forward|mail|drop)\b[^.\n]{0,80}\b(?:cv|resume|r\u00e9sum\u00e9|application|profile)s?\b|"
    r"\bapply (?:by|via|through) e-?mail\b|\bto apply\b)[^\n]{0,120}?\b([a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,})\b",
    re.I,
)


def _no_form_note(page: Any) -> str:
    """Why this page has no form to fill, in words that say what to do about it."""
    url = str(getattr(page, "url", "") or "")
    host = (urlparse(url).hostname or "").lower()
    if any(host == h or host.endswith("." + h) for h in _ACCOUNT_ATS_HOSTS):
        return f"External site requires login/account creation: {url}"
    mail = _EMAIL_APPLY_RE.search(_body_text_lower(page))
    if mail:
        return f"Apply by email: this page has no form and asks for your CV at {mail.group(1)}; nothing was sent ({url})"
    return f"External site has no recognizable direct application form ({url})"


def _has_already_applied_marker(page: Any) -> bool:
    """True when the page shows an 'Already applied' button/badge (e.g. Internshala)."""
    marker = page.locator(
        # Exact text only: a promo link such as "150+ candidates have already applied" is not a badge.
        'button:text-is("Already applied"), a:text-is("Already applied"), '
        'span:text-is("Already applied"), div:text-is("Already applied")'
    ).first
    try:
        return _safe_count(marker) > 0 and bool(marker.is_visible(timeout=500))
    except Exception:
        return False


def _is_noise_field(label: str) -> bool:
    ll = (label or "").lower()
    return any(w in ll for w in _NOISE_FIELD_WORDS)


def _is_required_field(el: Any) -> bool:
    try:
        if el.get_attribute("required") is not None:
            return True
        if (el.get_attribute("aria-required") or "").lower() == "true":
            return True
    except Exception:
        pass
    return False


def _clean_label_text(raw: str) -> str:
    txt = re.sub(r"\s+", " ", (raw or "").replace("\xa0", " ")).strip()
    txt = re.sub(r"\s*\*\s*$", "", txt).strip()
    return txt


# Placeholders that only say "this is a text box". The question is next to the box.
_EMPTY_LABEL_RE = re.compile(
    r"^\W*(?:please\s+)?(?:enter|type|write|add|input|provide|start typing)?\s*(?:(?:in|your|the|a|an|some)\s+)*"
    r"(?:text|responses?|answers?|repl(?:y|ies)|values?|something|here|typing)?(?:\s+(?:here|below|text))*\W*$"
    r"|^search country with dial code$|^(?:e\.?g\.?|ex(?:ample)?)\b.*$|^(?:https?://|www\.).*$|^select(?: an? option)?\W*$",
    re.I,
)
# Field names made up by the form builder: they say nothing about the question.
_MADE_UP_NAME_RE = re.compile(
    r"^(?:(?:text|textarea|input|field|question|answer|response|custom|item|entry|card|control|q|f)s?[\W_]*)*[\W\d_]*$|[0-9a-f]{8}|\d{3,}", re.I
)
_NEARBY_TEXT_JS = """el => {
  for (let p = el.parentElement, i = 0; p && i < 6; p = p.parentElement, i++) {
    const t = (p.innerText || '').replace(/\\s+/g, ' ').trim();
    if (t.length > 3) return t.slice(0, 300);
  }
  return '';
}"""


def _is_empty_label(text: str) -> bool:
    return not (text or "").strip() or bool(_EMPTY_LABEL_RE.search(text.strip()))


def _nearby_text(el: Any) -> str:
    try:
        text = el.evaluate(_NEARBY_TEXT_JS)
    except Exception:
        return ""
    return text if isinstance(text, str) else ""


def _field_label(page: Any, el: Any) -> str:
    """The question a field asks: its <label>, attributes, the text beside it, or a telling name.

    "" when none of these holds a real question, so that callers stop instead of guessing.
    """
    try:
        el_id = el.get_attribute("id") or ""
        if el_id and el_id != "inputId":
            lbl = page.locator(f'label[for="{el_id}"]').first
            if _safe_count(lbl) > 0:
                txt = _clean_label_text(lbl.inner_text(timeout=500))
                if not _is_empty_label(txt):
                    return txt
    except Exception:
        pass

    for attr in ("aria-label", "placeholder"):
        try:
            val = _clean_label_text(el.get_attribute(attr) or "")
            if not _is_empty_label(val):
                return val
        except Exception:
            continue

    # Deep DOM inspection: handles Zoho Recruit (crux-*/lyte-input/prev sibling), React divs, table rows, Google Forms.
    try:
        dom_lbl = el.evaluate(
            """el => {
                const clean = s => (s || '').replace(/\\s+/g, ' ').replace(/\\*\\s*$/, '').trim();
                const generic = /^\\W*(please )?(enter|type|write|add)?\\s*((in|your|the|a|some) )*(text|response|answer|reply|value|something|here)?( (here|below))*\\W*$/i;
                const long = s => s.length > (/[?:]\\s*$/.test(s) ? 400 : 140);  // a real question may be long
                const bad = s => !s || long(s) || /^-?none-?$/i.test(s) || /^select/i.test(s) || generic.test(s)
                    || /^\\d+\\s*(\\/|of)\\s*\\d+/.test(s) || /^(\\d+ )?characters?\\b/i.test(s);
                const box = !/^(radio|checkbox)$/i.test(el.type || '');
                const by = (el.getAttribute && el.getAttribute('aria-labelledby') || '').trim();
                if (by) {
                    const t = clean(by.split(/\\s+/).map(i => (document.getElementById(i) || {}).innerText || '').join(' '));
                    if (!bad(t)) return t;
                }
                const wrap = el.closest && el.closest('label');
                if (wrap) {
                    const t = clean(wrap.innerText);
                    if (!bad(t)) return t;
                }
                const listItem = el.closest && el.closest('[role="listitem"]');
                if (listItem) {
                    const h = listItem.querySelector('[role="heading"]');
                    if (h && !bad(clean(h.innerText))) return clean(h.innerText);
                }
                const fs = el.closest && el.closest('fieldset');
                // The legend of a group of several boxes ("Personal details") is no box's own question.
                const boxes = 'textarea, select, input:not([type="hidden"]):not([type="radio"]):not([type="checkbox"])';
                if (fs && !(box && fs.querySelectorAll(boxes).length > 1)) {
                    const leg = fs.querySelector('legend');
                    if (leg && !bad(clean(leg.innerText))) return clean(leg.innerText);
                }
                const tr = el.closest && el.closest('tr');
                if (tr) {
                    const th = tr.querySelector('th, td:first-child');
                    if (th && th !== el.closest('td') && !bad(clean(th.innerText))) return clean(th.innerText);
                }
                // A label tied to another box, or text beyond another box, belongs to that one.
                const others = l => {
                    const to = l.htmlFor && l.htmlFor !== 'inputId' && l.htmlFor !== el.id && document.getElementById(l.htmlFor);
                    return !!to || !!l.querySelector(boxes);
                };
                let cur = el;
                // Text outside the form (the page heading, the job's title) is no question of this box.
                for (let depth = 0; depth < 6 && cur && !/^(FORM|BODY|HTML)$/.test(cur.tagName); depth++) {
                    const alone = cur.querySelectorAll(boxes).length <= 1;
                    const labels = Array.from(cur.querySelectorAll('label, [class*="label" i], .crc-form-label'))
                        .filter(l => !l.contains(el) && !bad(clean(l.innerText)) && (alone || !others(l)))
                        .map(l => clean(l.innerText));
                    if (labels.length && (alone || new Set(labels).size === 1)) return labels[0];
                    let sib = cur.previousElementSibling;
                    for (let s = 0; s < 2 && sib && !sib.matches(boxes) && !others(sib); s++) {
                        const st = clean(sib.innerText);
                        if (!bad(st) && !st.includes('\\n')) return st;
                        if (!bad(st)) {
                            const line0 = clean(st.split('\\n').pop() || '');
                            if (!bad(line0)) return line0;
                        }
                        sib = sib.previousElementSibling;
                    }
                    cur = cur.parentElement;
                }
                return '';
            }"""
        )
        if isinstance(dom_lbl, str) and not _is_empty_label(_clean_label_text(dom_lbl)):
            return _clean_label_text(dom_lbl)
    except Exception:
        pass

    try:
        name_attr = (el.get_attribute("name") or "").strip()
        if name_attr and not re.match(r"^rec-form_\d+$", name_attr):
            if name_attr.startswith("form_fields[") and name_attr.endswith("]"):
                name_attr = name_attr[12:-1]
            inner = re.findall(r"\[([^\[\]]+)\]", name_attr)
            name_attr = inner[-1] if inner else name_attr  # "candidate[email]" asks for the email
            if not _MADE_UP_NAME_RE.search(name_attr):
                return _clean_label_text(name_attr.replace("_", " "))
    except Exception:
        pass
    return ""


def _marked(ctx: Any, form: Any) -> Any:
    """The same form, found by a mark: it stays the form when its file box makes way for the file's name."""
    try:
        marked = form.evaluate(
            """el => {
                document.querySelectorAll('[data-jp-form]').forEach(e => e.removeAttribute('data-jp-form'));
                el.setAttribute('data-jp-form', '1');
                return true;
            }"""
        )
    except Exception:
        return form
    return ctx.locator('[data-jp-form="1"]').first if marked is True else form


def _select_application_root(ext_page: Any) -> tuple[Any, Any]:
    """Return (form_root, lookup_context) checking main document and embedded ATS iframes."""
    candidates: list[Any] = []
    frames = getattr(ext_page, "frames", None)
    if isinstance(frames, (list, tuple)):
        ats_hosts = ("greenhouse", "lever.co", "ashby", "zohorecruit", "smartrecruiters", "workable", "docs.google.com", "typeform")
        for fr in frames:
            if fr is ext_page:
                continue
            furl = (getattr(fr, "url", "") or "").lower()
            if any(h in furl for h in ats_hosts):
                candidates.append(fr)
        for fr in frames:
            if fr is not ext_page and fr not in candidates:
                candidates.append(fr)
    candidates.append(ext_page)

    # The form that takes a CV first, wherever it is: a newsletter box in an iframe also has an
    # email field, and must not win from the real form on the page.
    for sel in ('form:has(input[type="file"])', 'form:has(input[type="email"]):not(:has-text("newsletter"))'):
        for ctx_obj in candidates:
            try:
                cand = ctx_obj.locator(sel).first
                if _safe_count(cand) > 0:
                    return _marked(ctx_obj, cand), ctx_obj
            except Exception:
                continue
    controls = 'input[type="file"], input[type="email"], input[type="submit"], button[type="submit"]'
    for ctx_obj in candidates:
        try:
            if ctx_obj is not ext_page and _safe_count(ctx_obj.locator(controls)) > 0:
                return ctx_obj, ctx_obj
        except Exception:
            continue
    return ext_page, ext_page


def _form_contexts(ext_page: Any, label_ctx: Any) -> list[Any]:
    return [ext_page] if label_ctx is ext_page else [ext_page, label_ctx]


def _captcha_outcome(
    ext_page: Any, gate: SubmitGate, filled: int, state: dict[str, Any] | None
) -> tuple[bool, str, str]:
    """A CAPTCHA was seen: the form is as far as it may go, the check and Submit are the user's."""
    from jobpilot.ai_browser_agent import CAPTCHA_FORM_NOTE

    if filled == 0:
        return False, f"External site has CAPTCHA/anti-bot check ({gate.captcha}): {ext_page.url}", ""
    if _looks_like_login_page(ext_page):
        return False, f"External site requires login/account creation: {ext_page.url}", ""
    if not gate.live:
        return True, f"Dry run filled {filled} field(s); stopped before the CAPTCHA and Submit ({ext_page.url})", ""
    if state is not None:
        state["keep_open"] = True
    return False, CAPTCHA_FORM_NOTE.format(url=ext_page.url), ""


def _stopped_before_submit(
    stop: SubmitStop, ext_page: Any, gate: SubmitGate, filled: int, what: str, state: dict[str, Any] | None
) -> tuple[bool, str, str]:
    """The result when the gate keeps Submit from being clicked."""
    if stop.kind == "captcha":
        return _captcha_outcome(ext_page, gate, filled, state)
    if stop.kind == "dry_run" and not filled:
        note = f"The form was not reached: no field was filled in; stopped before a button that sends something ({ext_page.url})"
        return False, note, ""
    if stop.kind == "dry_run":
        return True, f"Dry run filled {filled} {what}; stopped before Submit ({ext_page.url})", ""
    if stop.kind == "refused":
        return False, stop.reason, ""
    if stop.kind in ("field", "form"):
        return False, f"The external form was left alone: {stop.reason}; nothing was sent ({ext_page.url})", ""
    if stop.kind == "slipped":
        return False, _NOT_VERIFIED_STEP.format(why=stop.reason, url=ext_page.url), ""
    if stop.kind == "repeated":
        return False, f"The external form did not move on: {stop.reason} ({ext_page.url})", ""
    return False, _NOT_VERIFIED_EXTERNAL.format(why=stop.reason, url=ext_page.url), ""


def _gate_for(job: dict[str, Any], live: bool, state: dict[str, Any] | None) -> SubmitGate:
    """One gate for the whole visit, so a CAPTCHA or a click on an earlier page still counts."""
    if state is None:
        return SubmitGate(job, live)
    return state.setdefault("gate", SubmitGate(job, live))


def _handle_google_form(
    ext_page: Any,
    job: dict[str, Any],
    tailored: TailoredContent,
    form_answerer: FormAnswerer,
    resume_path: Path,
    submit: bool = True,
    state: dict[str, Any] | None = None,
) -> tuple[bool, str, str]:
    """Fill Google Forms questions strictly via FormAnswerer and submit if completely answered."""
    gate = _gate_for(job, submit, state)
    job = facts_of(job)
    items = ext_page.locator('[role="listitem"]')
    cnt = _safe_count(items)
    if cnt == 0:
        return False, f"Google Form had no questions ({ext_page.url})", ""

    filled = 0
    for idx in range(min(cnt, 30)):
        item = items.nth(idx)
        try:
            q_head = item.locator('[role="heading"]').first
            q_text = _clean_label_text(q_head.inner_text(timeout=400)) if _safe_count(q_head) > 0 else ""
        except Exception:
            q_text = ""
        if not q_text:
            continue

        # 1. File upload question on Google Forms requires interactive Drive picker (unsupported anonymously)
        try:
            item_txt = (item.inner_text(timeout=300) or "").lower()
            if "add file" in item_txt or _safe_count(item.locator('input[type="file"]')) > 0:
                f_in = item.locator('input[type="file"]').first
                if _safe_count(f_in) > 0:
                    gate.choose_file(ext_page, f_in, resume_path)
                    filled += 1
                elif "*" in (q_head.inner_text(timeout=200) if _safe_count(q_head) > 0 else ""):
                    raise ManualRequiredError(q_text, "Google Form file upload requires Google Drive picker")
                continue
        except (ManualRequiredError, SubmitStopped):
            raise
        except Exception:
            pass

        # 2. Text / textarea
        txt_inp = item.locator('input:not([type="hidden"]), textarea').first
        if _safe_count(txt_inp) > 0 and txt_inp.is_visible(timeout=200):
            if any(k in q_text.lower() for k in ("cover", "why ", "about yourself", "summary")):
                ans = tailored.cover_note
            else:
                ans = form_answerer.answer_question(q_text, options=None, job_context=job)
            txt_inp.fill(ans)
            filled += 1
            continue

        # 3. Radio group ([role="radio"])
        radios = item.locator('[role="radio"]')
        if _safe_count(radios) > 0:
            opts = [
                _clean_label_text(radios.nth(j).get_attribute("aria-label") or radios.nth(j).inner_text(timeout=200))
                for j in range(_safe_count(radios))
            ]
            opts = [o for o in opts if o]
            ans = form_answerer.answer_question(q_text, options=opts, job_context=job)
            for j in range(_safe_count(radios)):
                cand = _clean_label_text(radios.nth(j).get_attribute("aria-label") or radios.nth(j).inner_text(timeout=200))
                if cand.lower() == ans.lower():
                    gate.click(ext_page, radios.nth(j), field=True)
                    filled += 1
                    break
            continue

        # 4. Dropdown ([role="listbox"])
        lb = item.locator('[role="listbox"]').first
        if _safe_count(lb) > 0 and lb.is_visible(timeout=200):
            gate.click(ext_page, lb, field=True)
            time.sleep(0.5)
            opts_els = ext_page.locator('div[role="option"]:visible')
            opts = [
                _clean_label_text(opts_els.nth(j).inner_text(timeout=200))
                for j in range(_safe_count(opts_els))
            ]
            opts = [o for o in opts if o and o.lower() != "choose"]
            if opts:
                ans = form_answerer.answer_question(q_text, options=opts, job_context=job)
                for j in range(_safe_count(opts_els)):
                    if _clean_label_text(opts_els.nth(j).inner_text(timeout=200)).lower() == ans.lower():
                        gate.click(ext_page, opts_els.nth(j), field=True)
                        filled += 1
                        break
            else:
                ext_page.keyboard.press("Escape")

    if gate.saw(captcha_to_solve(ext_page)):
        return _captcha_outcome(ext_page, gate, filled, state)
    if filled == 0:
        return False, f"Google Form fields could not be filled ({ext_page.url})", ""

    sub = ext_page.locator('[role="button"]:has-text("Submit"), button[type="submit"]:has-text("Submit")').last
    if _safe_count(sub) == 0 or not sub.is_visible(timeout=1000):
        return False, f"Google Form Submit button not found ({ext_page.url})", ""
    before_t = _read_body_lower(ext_page)
    if submit and before_t is None:
        return False, f"Google Form could not be read just before Submit, so nothing was sent ({ext_page.url})", ""
    try:
        gate.click(ext_page, sub, final=True)
    except SubmitStopped as stopped:
        return _stopped_before_submit(stopped.stop, ext_page, gate, filled, "Google Form question(s)", state)
    after_t = None
    for _ in range(4):  # the answer page can take a few seconds
        time.sleep(2.5)
        after_t = _read_body_lower(ext_page)
        if after_t is not None and (_confirmations(after_t) - _confirmations(before_t) or _google_form_receipt(ext_page)):
            return True, f"Submitted Google Form ({ext_page.url})", ""
    if after_t is None:
        return False, _NOT_VERIFIED_EXTERNAL.format(why="the page could not be read afterwards", url=ext_page.url), ""
    return False, _NOT_VERIFIED_EXTERNAL.format(why="no confirmation was seen", url=ext_page.url), ""


def _google_form_receipt(page: Any) -> bool:
    """Google's own page after a sent form, also when the owner replaced its standard sentence.

    That page offers "Submit another response" or "Edit your response" and asks nothing more.
    """
    if "formresponse" not in str(getattr(page, "url", "") or "").lower():
        return False
    links = page.locator('a[href*="usp=form_confirm"], a[href*="edit2="], a:has-text("Submit another response")')
    return _safe_count(links) > 0 and _safe_count(page.locator('[role="listitem"]')) == 0


def _radio_group_question(r_el: Any, option_texts: list[str], gname: str) -> str:
    """Extract the question label for a native radio group without picking up Yes/No option labels."""
    opt_set = {re.sub(r"\s+", " ", o or "").strip().lower() for o in option_texts if o}
    try:
        dom_q = r_el.evaluate(
            """(el, opts) => {
                const clean = s => (s || '').replace(/\\s+/g, ' ').replace(/\\*\\s*$/, '').trim();
                const isOpt = s => opts.includes((s || '').toLowerCase());
                const bad = s => !s || s.length > 160 || isOpt(s);
                const rg = el.closest && el.closest('[role="radiogroup"]');
                if (rg) {
                    const al = clean(rg.getAttribute('aria-label') || '');
                    if (!bad(al)) return al;
                }
                const fs = el.closest && el.closest('fieldset');
                if (fs) {
                    const leg = fs.querySelector('legend');
                    if (leg && !bad(clean(leg.innerText))) return clean(leg.innerText);
                }
                let cur = el.parentElement;
                for (let depth = 0; depth < 6 && cur; depth++) {
                    const lbl = cur.querySelector && cur.querySelector('legend, [class*="question"], [class*="label" i], h3, h4, p, span');
                    if (lbl && !lbl.contains(el)) {
                        const t = clean(lbl.innerText);
                        if (!bad(t)) return t;
                    }
                    let sib = cur.previousElementSibling;
                    for (let s = 0; s < 2 && sib; s++) {
                        const st = clean(sib.innerText);
                        if (!bad(st)) return st;
                        sib = sib.previousElementSibling;
                    }
                    cur = cur.parentElement;
                }
                return '';
            }""",
            list(opt_set),
        )
        if isinstance(dom_q, str):
            q = _clean_label_text(dom_q)
            if q and q.lower() not in opt_set:
                return q
    except Exception:
        pass
    return gname.replace("_", " ").strip()


def _check_radio(r_el: Any, lbl_el: Any | None, page: Any = None, gate: SubmitGate | None = None) -> None:
    """Select a radio option without hanging 30s on styled/hidden inputs."""
    if lbl_el is not None:
        try:
            (gate or SubmitGate(None, False)).click(page, lbl_el, how=lambda: lbl_el.click(timeout=3000), field=True)
        except SubmitStopped:
            raise
        except Exception:
            pass
    try:
        if r_el.is_checked():
            return
    except Exception:
        pass
    try:
        (gate or SubmitGate(None, False)).click(page, r_el, how=lambda: r_el.check(timeout=3000), field=True)
    except SubmitStopped:
        raise
    except Exception:
        # Custom-styled radios hide the real input behind the label.
        (gate or SubmitGate(None, False)).click(page, r_el, how=lambda: r_el.check(force=True, timeout=3000), field=True)


def _fill_radio_groups(
    root: Any,
    label_ctx: Any,
    job: dict[str, Any],
    form_answerer: FormAnswerer,
    gate: SubmitGate | None = None,
) -> int:
    """Fill native radio groups (input[type='radio']) using FormAnswerer."""
    radios = root.locator('input[type="radio"]')
    total = _safe_count(radios)
    if total == 0:
        return 0

    groups: dict[str, list[Any]] = {}
    for i in range(min(total, 40)):
        r = radios.nth(i)
        try:
            gname = (r.get_attribute("name") or f"radio_{i}").strip()
        except Exception:
            gname = f"radio_{i}"
        groups.setdefault(gname, []).append(r)

    filled = 0
    for gname, members in groups.items():
        try:
            if any(m.is_checked() for m in members):
                continue
        except Exception:
            pass
        # Skip groups living in a hidden modal (e.g. Internshala detail page for an
        # already-applied job keeps the unanswered form in DOM): clicking their
        # labels only times out.
        try:
            if not any(m.is_visible(timeout=200) for m in members):
                continue
        except Exception:
            pass
        opt_pairs: list[tuple[Any, Any | None, str]] = []
        q_label = ""
        for r in members:
            try:
                r_id = r.get_attribute("id") or ""
                lbl_el = None
                opt_txt = ""
                if r_id:
                    cand_lbl = label_ctx.locator(f'label[for="{r_id}"]').first
                    if _safe_count(cand_lbl) > 0:
                        lbl_el = cand_lbl
                        opt_txt = _clean_label_text(cand_lbl.inner_text(timeout=300))
                if not opt_txt:
                    opt_txt = _clean_label_text(r.get_attribute("value") or "")
                if opt_txt:
                    opt_pairs.append((r, lbl_el, opt_txt))
            except Exception:
                continue

        if not opt_pairs:
            continue
        q_label = _radio_group_question(members[0], [o[2] for o in opt_pairs], gname)
        req = any(_is_required_field(m) for m in members)
        try:
            ans = form_answerer.answer_question(q_label, options=[o[2] for o in opt_pairs], job_context=job)
        except ManualRequiredError:
            if req:
                raise
            continue
        for r_el, lbl_el, txt in opt_pairs:
            if txt.lower() == ans.strip().lower():
                _check_radio(r_el, lbl_el, label_ctx, gate)
                filled += 1
                break
    return filled


def _fill_custom_dropdowns(
    root: Any,
    label_ctx: Any,
    job: dict[str, Any],
    form_answerer: FormAnswerer,
    gate: SubmitGate | None = None,
) -> int:
    """Fill Zoho Recruit <lyte-dropdown> or React-Select / ARIA [role='combobox'] dropdowns."""
    filled = 0
    gate = gate or SubmitGate(None, False)
    dds = root.locator("lyte-dropdown")
    dd_cnt = _safe_count(dds)
    for i in range(min(dd_cnt, 15)):
        dd = dds.nth(i)
        try:
            if not dd.is_visible(timeout=200):
                continue
            cur_txt = _clean_label_text(dd.inner_text(timeout=200))
            if cur_txt and cur_txt.lower() not in ("-none-", "none", "select", "--select--", ""):
                continue
            label = _field_label(label_ctx, dd)
            if not label or _is_noise_field(label):
                continue
            gate.click(label_ctx, dd, field=True)
            time.sleep(0.5)
            opts_loc = label_ctx.locator("lyte-drop-item:visible, lyte-menu-item:visible, [role='option']:visible")
            opts = [
                _clean_label_text(opts_loc.nth(j).inner_text(timeout=200))
                for j in range(min(_safe_count(opts_loc), 40))
            ]
            opts = [o for o in opts if o and o.lower() not in ("-none-", "select")]
            if not opts:
                continue
            ans = form_answerer.answer_question(label, options=opts, job_context=job)
            for j in range(min(_safe_count(opts_loc), 40)):
                if _clean_label_text(opts_loc.nth(j).inner_text(timeout=200)).lower() == ans.strip().lower():
                    gate.click(label_ctx, opts_loc.nth(j), field=True)
                    filled += 1
                    time.sleep(0.3)
                    break
        except SubmitStopped:
            raise
        except ManualRequiredError:
            if _is_required_field(dd):
                raise
            continue
        except Exception:
            continue

    # Handle React-Select / Greenhouse / Ashby / Lever [role="combobox"] widgets.
    cbs = root.locator('[role="combobox"]')
    cb_cnt = _safe_count(cbs)
    for i in range(min(cb_cnt, 12)):
        cb = cbs.nth(i)
        try:
            if not cb.is_visible(timeout=200):
                continue
            cb_id = (cb.get_attribute("id") or "").strip()
            cb_type = (cb.get_attribute("type") or "").strip().lower()
            if "iti-" in cb_id or cb_type == "search":
                continue
            cur_val = (cb.input_value(timeout=200) or "").strip() if hasattr(cb, "input_value") else ""
            if cur_val:
                continue
            label = _field_label(label_ctx, cb) or cb_id.replace("-", " ").replace("_", " ").strip()
            if not label or _is_noise_field(label):
                continue
            if cb_id == "candidate-location" or "location" in label.lower():
                ans = form_answerer.answer_question(label, options=None, job_context=job)
                cb.fill(ans)
                time.sleep(0.8)
                opt_loc = label_ctx.locator('[role="option"]:visible, [class*="select__option"]:visible').first
                if _safe_count(opt_loc) > 0 and opt_loc.is_visible(timeout=400):
                    gate.click(label_ctx, opt_loc, field=True)
                    filled += 1
                continue
            gate.click(label_ctx, cb, field=True)
            time.sleep(0.4)
            opts_loc = label_ctx.locator('[role="option"]:visible, [class*="select__option"]:visible')
            opts = [
                _clean_label_text(opts_loc.nth(j).inner_text(timeout=200))
                for j in range(min(_safe_count(opts_loc), 40))
            ]
            opts = [o for o in opts if o]
            if not opts:
                ans = form_answerer.answer_question(label, options=None, job_context=job)
                cb.fill(ans)
                time.sleep(0.6)
                opts_loc = label_ctx.locator('[role="option"]:visible, [class*="select__option"]:visible')
                opts = [_clean_label_text(opts_loc.nth(j).inner_text(timeout=200)) for j in range(min(_safe_count(opts_loc), 40))]
                opts = [o for o in opts if o]
            if not opts:
                continue
            ans = form_answerer.answer_question(label, options=opts, job_context=job)
            for j in range(min(_safe_count(opts_loc), 40)):
                if _clean_label_text(opts_loc.nth(j).inner_text(timeout=200)).lower() == ans.strip().lower():
                    gate.click(label_ctx, opts_loc.nth(j), field=True)
                    filled += 1
                    time.sleep(0.2)
                    break
        except SubmitStopped:
            raise
        except ManualRequiredError:
            if _is_required_field(cb):
                raise
            continue
        except Exception:
            continue
    return filled


# Asked twice on purpose ("Email" and again "Email"): the same answer fits both.
_OWN_CONTACT_LABEL_RE = re.compile(r"^(?:confirm |re-?enter |your )?(?:e-?mail|phone|mobile|(?:first|last|full) name|name)\b")


def _is_textarea(el: Any) -> bool:
    try:
        return el.evaluate("e => e.tagName === 'TEXTAREA'") is True
    except Exception:
        return False


def _fill_external_form(
    ext_page: Any,
    job: dict[str, Any],
    tailored: TailoredContent,
    form_answerer: FormAnswerer,
    resume_path: Path,
    submit: bool = True,
    state: dict[str, Any] | None = None,
) -> tuple[bool, str, str]:
    """Fill visible form fields (standard, Zoho, Google Forms, multi-step) and submit cleanly."""
    state = {} if state is None else state
    gate = _gate_for(job, submit, state)

    def go_on() -> tuple[bool, str, str]:
        return _fill_external_form(ext_page, job, tailored, form_answerer, resume_path, submit=submit, state=state)

    try:
        return _fill_step(ext_page, facts_of(job), tailored, form_answerer, resume_path, submit, state, gate, go_on)
    except SubmitStopped as stopped:  # an option or a list of the form tried to send it
        return _stopped_before_submit(stopped.stop, ext_page, gate, 0, "field(s)", state)


def _fill_step(
    ext_page: Any, job: dict[str, Any], tailored: TailoredContent, form_answerer: FormAnswerer, resume_path: Path,
    submit: bool, state: dict[str, Any], gate: SubmitGate, go_on: Any,
) -> tuple[bool, str, str]:
    """Fill what the form shows, up to and including the click that sends it."""
    url_l = (ext_page.url or "").lower()
    if "docs.google.com/forms" in url_l or _safe_count(ext_page.locator('[role="listitem"]:has([role="heading"])')) >= 2:
        return _handle_google_form(ext_page, job, tailored, form_answerer, resume_path, submit=submit, state=state)

    root, label_ctx = _select_application_root(ext_page)
    contexts = _form_contexts(ext_page, label_ctx)
    gate.form_frames = tuple(contexts[1:])

    # Check if detected root form is actually a sales quote or newsletter form.
    try:
        submit_preview = root.locator('button[type="submit"], input[type="submit"], lyte-button:has-text("Submit")').first
        btn_txt = _clean_label_text(submit_preview.inner_text(timeout=200) or submit_preview.get_attribute("value") or "") if _safe_count(submit_preview) > 0 else ""
        root_txt = _clean_label_text(root.inner_text(timeout=300) or "")
        if _is_non_application_form(btn_txt, root_txt):
            return False, _no_form_note(ext_page), ""
    except Exception:
        pass

    filled_count = 0
    submit_btn = None

    for _step in range(8):
        asked: set[str] = set()  # the questions answered on this step
        file_inputs = root.locator('input[type="file"]')
        for i in range(min(_safe_count(file_inputs), 2)):
            if i >= _safe_count(file_inputs):  # the page took the box away after the CV went into the one before
                break
            box, said, address = file_inputs.nth(i), _body_text_lower(ext_page), str(ext_page.url or "").lower()
            said = said and f"{said}\n{_body_text_lower(label_ctx)}"
            try:
                sent = gate.choose_file(label_ctx, box, resume_path)
                time.sleep(0.6)
            except SubmitStopped as stopped:  # choosing the file would have sent the form
                return _stopped_before_submit(stopped.stop, ext_page, gate, filled_count + 1, "field(s)", state)
            except Exception:
                continue
            if sent and not said:  # without knowing what the page said before, no wording is proof
                return False, _NOT_VERIFIED_EXTERNAL.format(why="the page could not be read before", url=ext_page.url), ""
            if sent:
                return _after_final_click(ext_page, label_ctx, gate, (said, address), box, "", go_on, state)
            if gate.live and cv_was_dropped(label_ctx, resume_path.name):
                return False, _CV_REFUSED.format(url=ext_page.url), ""
            filled_count += 1
        if filled_count and root is not label_ctx and _safe_count(root) == 0:  # the page drew its form anew after the upload
            root, label_ctx = _select_application_root(ext_page)
            contexts = _form_contexts(ext_page, label_ctx)
            gate.form_frames = tuple(contexts[1:])

        selects = root.locator("select")
        has_country_code_sel = False
        for i in range(min(_safe_count(selects), 15)):
            sel = selects.nth(i)
            try:
                if not sel.is_visible(timeout=300):
                    continue
                opt_els = sel.locator("option")
                options = [opt_els.nth(j).inner_text().strip() for j in range(opt_els.count())]
                options = [o for o in options if o and not o.lower().startswith("select")]
                if not options:
                    continue
                label = _field_label(label_ctx, sel)
                if not label and _is_required_field(sel):
                    raise ManualRequiredError("", f"A list on the form has no readable question (text near it: {_nearby_text(sel)!r})")
                if not label or _is_noise_field(label):
                    continue
                if "country code" in label.lower() or "code" in label.lower() and any("+91" in o for o in options):
                    has_country_code_sel = True
                ans = form_answerer.answer_question(label, options=options, job_context=job)
                gate.click(label_ctx, sel, how=partial(sel.select_option, label=ans), field=True)
                filled_count += 1
            except SubmitStopped:
                raise
            except ManualRequiredError:
                if _is_required_field(sel):
                    raise
                continue
            except Exception:
                continue

        filled_count += _fill_custom_dropdowns(root, label_ctx, job, form_answerer, gate)

        inputs = root.locator(
            'input:not([type="hidden"]):not([type="file"]):not([type="submit"]):not([type="button"]):not([type="checkbox"]):not([type="radio"]):not([type="password"]), textarea'
        )
        for i in range(min(_safe_count(inputs), 30)):
            el = inputs.nth(i)
            try:
                if not el.is_visible(timeout=300):
                    continue
                current_val = (el.input_value(timeout=300) or "").strip()
                if current_val:
                    continue
            except Exception:
                continue

            el_id_chk = (el.get_attribute("id") or "").lower()
            el_name_chk = (el.get_attribute("name") or "").lower()
            el_role_chk = (el.get_attribute("role") or "").lower()
            if (
                el_role_chk == "combobox"
                or el_name_chk.startswith("nickname_hp")
                or "iti-" in el_id_chk
                or "g-recaptcha" in el_id_chk
                or "g-recaptcha" in el_name_chk
            ):
                continue
            label = _field_label(label_ctx, el)
            if not label:
                # Without its question a box is never filled; when it has to be filled, the form stops here.
                if _is_required_field(el) or _is_textarea(el):
                    raise ManualRequiredError("", f"A box on the form has no readable question (text near it: {_nearby_text(el)!r})")
                continue
            if _is_noise_field(label) or is_sum_check(label):
                continue
            label_l = label.lower()
            if label_l in asked and not _OWN_CONTACT_LABEL_RE.search(label_l):
                # Two boxes, one label: the real questions were not read, and one answer is wrong.
                raise ManualRequiredError(label, "Several boxes on the form have the same label, so nothing was submitted")
            asked.add(label_l)

            if any(k in label_l for k in ("cover letter", "why do you want", "additional information", "summary", "note")):
                ans = tailored.cover_note
            else:
                q_label = label
                if has_country_code_sel and any(k in label_l for k in ("phone", "mobile", "whatsapp")) and "without country" not in label_l:
                    q_label = f"{label} (without country code)"
                el_type = (el.get_attribute("type") or "").lower()
                try:
                    ans = form_answerer.answer_question(q_label, options=None, job_context=job, numeric_only=(el_type == "number"))
                except ManualRequiredError:
                    if _is_required_field(el):
                        raise
                    continue
                except Exception:
                    if _is_required_field(el):
                        raise
                    continue

            try:
                el.fill(ans)
                filled_count += 1
            except Exception:
                continue

        filled_count += _fill_radio_groups(root, label_ctx, job, form_answerer, gate)

        checkboxes = root.locator('input[type="checkbox"]')
        for i in range(min(_safe_count(checkboxes), 10)):
            cb = checkboxes.nth(i)
            try:
                if not cb.is_visible(timeout=200) or cb.is_checked():
                    continue
                label = _field_label(label_ctx, cb)
                if should_tick_checkbox(label, _is_required_field(cb), form_answerer):
                    gate.click(label_ctx, cb, how=cb.check, field=True)
                    filled_count += 1
            except (ManualRequiredError, SubmitStopped):
                raise
            except Exception:
                continue

        gate.saw(captcha_to_solve(*contexts))
        submit_btn = _find_submit(root, filled_count)
        if submit_btn is None and filled_count:
            submit_btn = _outside_the_form(label_ctx, lambda ctx: _find_submit(ctx, filled_count))
        if gate.captcha:
            break  # the rest is yours: neither the CAPTCHA nor any button after it is touched
        if submit_btn is not None and _FINAL_WORD_RE.search(_btn_text(submit_btn)):
            break

        next_btn = _find_next(root) or _outside_the_form(label_ctx, _find_next)
        if next_btn is None:
            break
        try:
            if next_btn.is_disabled(timeout=500) is True:
                submit_btn = None
                break
        except Exception:
            pass
        if gate.passed or click_sends(ext_page, next_btn, filled=filled_count > 0):
            # Nothing on the page says that another step follows, or this form is approved already.
            submit_btn = submit_btn or next_btn
            break
        submit_btn = None  # a page with a next step is not the last one
        confirmed = _confirmations(_body_text_lower(ext_page)) | _confirmations(_body_text_lower(label_ctx))
        before_step = _step_signature(label_ctx)
        before = _page_before(ext_page, label_ctx)
        if submit and before is None:
            return False, _UNREADABLE_BEFORE.format(url=ext_page.url), ""
        try:
            gate.click(ext_page, next_btn, filled=filled_count > 0)
        except SubmitStopped as stopped:
            return _stopped_before_submit(stopped.stop, ext_page, gate, filled_count, "field(s)", state)
        if gate.clicked:  # the button tried to send, the last check said yes, and it was pressed
            return _after_final_click(ext_page, label_ctx, gate, before or ("", ""), next_btn, "", go_on, state)
        time.sleep(1.5)
        sent = _sent_by_a_step(ext_page, confirmed)
        if sent:
            gate.clicked = True
            why = f"a step button was pressed and the page then showed {sent}"
            return False, _NOT_VERIFIED_STEP.format(why=why, url=ext_page.url), ""
        gate.saw(check_page_safety(ext_page, "external", widget_ok=True))
        if before_step.split("|")[0] and _step_signature(label_ctx) == before_step:
            break  # Next did nothing
        if _safe_count(root) == 0:  # the form was known by a box that this step does not have
            root, label_ctx = _select_application_root(ext_page)
            contexts = _form_contexts(ext_page, label_ctx)
            gate.form_frames = tuple(contexts[1:])

    if gate.captcha:
        return _captcha_outcome(ext_page, gate, filled_count, state)

    if filled_count == 0 and _safe_count(root.locator('input[type="file"]')) == 0:
        return False, _no_form_note(ext_page), ""

    if submit_btn is None or not submit_btn.is_visible(timeout=1000):
        return False, f"External site Submit button not found ({ext_page.url})", ""

    try:
        sub_txt = _clean_label_text(submit_btn.inner_text(timeout=200) or submit_btn.get_attribute("value") or "")
        if _is_non_application_form(sub_txt):
            return False, _no_form_note(ext_page), ""
        if _ACCOUNT_BTN_RE.search(sub_txt):
            return False, f"External site requires login/account creation: {ext_page.url}", ""
    except Exception:
        pass

    # Next/Continue clicks above may have led to a sign-in or sign-up step: check again.
    if _looks_like_login_page(ext_page):
        return False, f"External site requires login/account creation: {ext_page.url}", ""

    before = _page_before(ext_page, label_ctx)
    if submit and before is None:
        # Without a baseline every word on the page would look new after the click: do not click.
        return False, _UNREADABLE_BEFORE.format(url=ext_page.url), ""
    if gate.cv["kind"] == "uploaded" and any(cv_was_dropped(ctx, resume_path.name) for ctx in contexts):
        return False, _CV_REFUSED.format(url=ext_page.url), ""
    unanswered = ""
    try:
        gate.click(ext_page, submit_btn, final=True)
    except SubmitStopped as stopped:
        return _stopped_before_submit(stopped.stop, ext_page, gate, filled_count, "field(s)", state)
    except Exception as exc:
        if not action_may_have_landed(exc):
            raise
        # The browser gave no answer, yet the click may have gone through: check the page as
        # usual, and below accept only real proof (new confirmation wording or address).
        unanswered = str(exc).splitlines()[0][:120]
        logger.warning("Submit click on %s got no answer from the browser; checking the page", ext_page.url)
    return _after_final_click(ext_page, label_ctx, gate, before or ("", ""), submit_btn, unanswered, go_on, state)


_UNREADABLE_BEFORE = "External site error: the page could not be read just before Submit, so nothing was sent ({url})"
_CV_REFUSED = "The external form did not take the CV; nothing was sent ({url})"


def _page_before(ext_page: Any, label_ctx: Any) -> tuple[str, str] | None:
    """(text, address) before a click, or None when the page cannot be read."""
    parts = (_read_body_lower(ext_page), _read_body_lower(label_ctx))
    return None if None in parts else ("\n".join(part or "" for part in parts), (ext_page.url or "").lower())


def _next_steps(go_on: Any, ext_page: Any, gate: SubmitGate, state: dict[str, Any] | None) -> tuple[bool, str, str]:
    """The approved form shows another step: fill it in too. Applied only with proof, as always."""
    if state is not None:
        state["steps"] = state.get("steps", 0) + 1
    missing = ""
    try:
        if state is None or state["steps"] > 10:
            ok, note = False, "the form has more steps than expected"
        else:
            ok, note, missing = go_on()
    except ManualRequiredError as exc:
        ok, note, missing = False, str(exc), exc.question
    if ok or "NOT verified" in note or (state or {}).get("keep_open"):
        return ok, note, missing
    if gate.sent:
        gate.clicked = True
        return False, _NOT_VERIFIED_STEP.format(why=f"a step of the form was sent, but not its end: {note}", url=ext_page.url), ""
    return False, f"Nothing was sent, the form has more steps: {note}", missing


def _after_final_click(
    ext_page: Any, label_ctx: Any, gate: SubmitGate, before: tuple[str, str], submit_btn: Any, unanswered: str,
    go_on: Any, state: dict[str, Any] | None,
) -> tuple[bool, str, str]:
    """What the page says after the click that sent, or may have sent, the form."""
    before_text, before_url_l = before
    time.sleep(3.0)

    try:
        check_page_safety(ext_page, "external")
    except CaptchaOrBlockError as exc:
        # Submit was clicked, so the application may be in. The tab stays open for you to look.
        if state is not None:
            state["keep_open"] = True
        why = f"a CAPTCHA or safety check appeared after the click ({exc.reason})"
        return False, _NOT_VERIFIED_EXTERNAL.format(why=why, url=ext_page.url), ""

    after_parts = (_read_body_lower(ext_page), _read_body_lower(label_ctx))
    unreadable = None in after_parts  # not the same as "no confirmation shown"
    after_text = "\n".join(part or "" for part in after_parts)
    after_url_l = (ext_page.url or "").lower()
    if not _confirmations(after_text) - _confirmations(before_text) and not _looks_like_login_page(ext_page) and gate.moved_on(ext_page):
        return _next_steps(go_on, ext_page, gate, state)
    has_error = any(after_text.count(err) > before_text.count(err) for err in _VALIDATION_ERROR_PHRASES)
    if any(after_text.count(err) > before_text.count(err) for err in _SERVER_ERROR_PHRASES):
        return False, _NOT_VERIFIED_EXTERNAL.format(why="the site showed an error after Submit", url=ext_page.url), ""

    if not has_error and _confirmations(after_text) - _confirmations(before_text):
        return True, f"Submitted on external site ({ext_page.url})", ""

    if any(tok in after_url_l for tok in ("/login", "/signin", "/onboard", "/password", "/auth/", "authkit.app")) or (
        any(p in after_text and p not in before_text for p in _LOGIN_WALL_PHRASES)
    ):
        why = "the site then asked you to sign in or create an account (requires login)"
        return False, _NOT_VERIFIED_EXTERNAL.format(why=why, url=ext_page.url), ""

    if has_error and not (unanswered or unreadable) and after_url_l == before_url_l and _still_shows(submit_btn):
        # The same form is still there with new error messages: the site refused it, nothing was sent.
        gate.not_accepted()
        return False, f"The external form was not accepted: {_new_error(before_text, after_text)} ({ext_page.url})", ""
    why = (
        "the browser gave no answer and no confirmation was seen" if unanswered
        else "the page could not be read afterwards" if unreadable
        else "no confirmation was seen"
    )
    return False, _NOT_VERIFIED_EXTERNAL.format(why=why, url=ext_page.url), ""


def _still_shows(button: Any) -> bool:
    try:
        return button.is_visible(timeout=500) is True
    except Exception:
        return False


def _new_error(before: str, after: str) -> str:
    known = set(before.splitlines())
    for line in after.splitlines():
        if line not in known and any(p in line for p in _VALIDATION_ERROR_PHRASES):
            return line.strip()[:160]
    return "it shows an error"


def _follow_linkedin_continue_modal(ext_page: Any, opened_new_tab: bool, gate: SubmitGate) -> tuple[Any, bool]:
    """Handle LinkedIn's 'Share your profile?' modal Continue anchor or /safety/go/ interstitial."""
    url_l = (ext_page.url or "").lower()
    if "linkedin.com" not in url_l:
        return ext_page, opened_new_tab

    # Check /safety/go/?url=... redirect page first
    if "/safety/go" in url_l:
        decoded = _decode_safety_redirect(ext_page.url)
        if decoded and decoded != ext_page.url:
            ext_page.goto(decoded, wait_until="domcontentloaded")
            time.sleep(2.0)
            return ext_page, opened_new_tab

    # Check modal 'Continue' button / link
    cont = ext_page.locator(
        'div[role="dialog"] a:has-text("Continue"), dialog[open] a:has-text("Continue"), '
        'a[href*="/safety/go/"]:has-text("Continue"), button:has-text("Continue"):visible'
    ).first
    if _safe_count(cont) > 0 and cont.is_visible(timeout=1200):
        href = cont.get_attribute("href") or ""
        decoded = _decode_safety_redirect(href) if isinstance(href, str) and href else ""
        ctx = getattr(ext_page, "context", None)
        clicked = False
        if ctx is not None and hasattr(ctx, "expect_page"):
            try:
                with ctx.expect_page(timeout=5000) as p2:
                    gate.click(ext_page, cont, board=True)
                    clicked = True
                nt = p2.value
                try:
                    nt.wait_for_load_state("domcontentloaded", timeout=10000)
                except Exception:
                    pass
                time.sleep(2.0)
                if "linkedin.com/safety/go" in (nt.url or "").lower() and decoded:
                    nt.goto(decoded, wait_until="domcontentloaded")
                    time.sleep(2.0)
                return nt, True
            except Exception:
                pass
        if decoded and "linkedin.com" not in decoded.lower():
            if ctx is not None and hasattr(ctx, "new_page"):
                nt = ctx.new_page()
                nt.goto(decoded, wait_until="domcontentloaded")
                time.sleep(2.0)
                return nt, True
            ext_page.goto(decoded, wait_until="domcontentloaded")
            time.sleep(2.0)
            return ext_page, opened_new_tab
        try:
            if not clicked:
                gate.click(ext_page, cont, board=True)
            time.sleep(2.0)
        except Exception:
            pass
    return ext_page, opened_new_tab


_TITLE_FILLER = frozenset(
    "the and for with of in at a an to on or job jobs role position opening openings vacancy urgent hiring remote hybrid onsite "
    "india fresher freshers full time part apply now view details".split()
)
_TITLE_ALIASES = (
    (r"\bartificial intelligence\b", "ai"), (r"\bmachine learning\b", "ml"), (r"\b(?:generative|gen)[\s-]*ai\b", "genai"),
    (r"\bfull[\s-]+stack\b", "fullstack"), (r"\bfront[\s-]+end\b", "frontend"), (r"\bback[\s-]+end\b", "backend"),
    (r"\b(?:jr|jnr)\b", "junior"), (r"\b(?:sr|snr)\b", "senior"),
)


def _title_words(text: str) -> set[str]:
    low = (text or "").lower()
    for pattern, word in _TITLE_ALIASES:
        low = re.sub(pattern, word, low)
    return {w for w in re.split(r"[^a-z0-9+#]+", low) if len(w) >= 2 and w not in _TITLE_FILLER and not w.isdigit()}


def _title_match(wanted: set[str], text: str) -> float:
    return len(wanted & _title_words(text)) / len(wanted) if wanted else 0.0


_MIN_TITLE_MATCH = 0.6

# Every Apply, View or title link on a list of openings, with the opening it belongs to.
_OPENINGS_JS = """() => {
  const norm = s => String(s || '').replace(/\\s+/g, ' ').trim();
  const shown = e => { const r = e.getBoundingClientRect(); return r.width > 0 && r.height > 0; };
  const rowSel = 'tr, li, article, details, [class*="job" i], [class*="position" i], [class*="opening" i], [class*="vacanc" i], [class*="career" i], [class*="card" i], [class*="accordion" i]';
  const heads = 'h1, h2, h3, h4, h5, h6, summary, [class*="title" i], strong';
  document.querySelectorAll('[data-jp-open]').forEach(e => e.removeAttribute('data-jp-open'));
  const out = [];
  for (const el of document.querySelectorAll('a[href], button, [role="button"], summary')) {
    if (out.length >= 150) break;
    const href = el.getAttribute('href') || '';
    if (!shown(el) || /^(mailto|tel):/i.test(href) || el.closest('nav, header, footer')) continue;
    const text = norm(el.innerText || el.getAttribute('aria-label'));
    if (!text || text.length > 160) continue;
    let row = null;
    for (let p = el.parentElement, i = 0; p && i < 8 && p !== document.body; p = p.parentElement, i++) {
      if (!p.matches(rowSel)) continue;
      const len = norm(p.innerText).length;
      if (len > 3000) break;
      const others = p.querySelectorAll(heads).length;
      if (row && others > 1) break;            // now it is the whole list
      if (others || len > text.length + 5) row = p;
      if (others) break;
    }
    const head = row && row.querySelector(heads);
    el.setAttribute('data-jp-open', String(out.length));
    out.push({ i: out.length, text, href: el.href || href, row: row ? norm(row.innerText).slice(0, 600) : '', head: head ? norm(head.innerText).slice(0, 160) : '' });
  }
  const h1 = Array.from(document.querySelectorAll('h1')).filter(shown).map(e => norm(e.innerText)).join(' | ');
  return { openings: out, h1 };
}"""
_OPEN_WORD_RE = re.compile(r"\b(?:apply|view|details?|read more|learn more|know more|see (?:more|job|role)|open)\b", re.I)


def _scan_openings(page: Any) -> tuple[list[dict[str, Any]], str] | None:
    """(controls, page heading) of a careers page, or None when it cannot be scanned."""
    try:
        got = page.evaluate(_OPENINGS_JS)
    except Exception:
        return None
    if not isinstance(got, dict) or not isinstance(got.get("openings"), list):
        return None
    return got["openings"], str(got.get("h1") or "")


def _pick_opening(controls: list[dict[str, Any]], title: str) -> int | None:
    """The control that opens the listed job with this title; None when none, or more than one, fits."""
    wanted = _title_words(title)
    best: list[tuple[tuple[float, float, int], str, int]] = []
    for c in controls:
        text, head = str(c.get("text") or ""), str(c.get("head") or "")
        name = text if _title_match(wanted, text) >= _MIN_TITLE_MATCH else head or str(c.get("row") or "")[:160]
        match = _title_match(wanted, name)
        words = _title_words(name)
        if match < _MIN_TITLE_MATCH or not words or not (name == text or _OPEN_WORD_RE.search(text)):
            continue
        if {"senior", "lead", "principal", "staff", "manager"} & words - wanted:
            continue  # "Senior AI Engineer" is another job than "AI Engineer"
        rank = 2 if _APPLY_CTA_RE.search(text) else 1
        best.append(((match, len(wanted & words) / len(words), rank), " ".join(sorted(words)), int(c["i"])))
    if not best:
        return None
    best.sort(key=lambda b: b[0], reverse=True)
    top = best[0]
    if any(b[0][:2] == top[0][:2] and b[1] != top[1] for b in best[1:]):
        return None  # two different openings fit equally well: never guess which one to apply to
    return top[2]


def _opening_for_job(page: Any, job: dict[str, Any]) -> tuple[Any | None, bool]:
    """(control that opens this job, whether the page lists several openings).

    On such a list the first Apply button is usually another job's, so it is not used.
    """
    scan = _scan_openings(page)
    title = str(job.get("title") or "")
    if scan is None or not title:
        return None, False
    controls, heading = scan
    if _title_match(_title_words(title), heading) >= _MIN_TITLE_MATCH:
        return None, False  # already on the job's own page
    apply_rows = {str(c.get("head") or c.get("row") or "") for c in controls if _APPLY_CTA_RE.search(str(c.get("text") or ""))}
    index = _pick_opening(controls, title)
    several = len(apply_rows - {""}) > 1
    return (page.locator(f'[data-jp-open="{index}"]').first if index is not None else None), several


def _find_job_link_on_careers_page(ext_page: Any, job: dict[str, Any]) -> Any | None:
    """When landing on a company /careers table or list, find the matching job row's Apply link."""
    wanted = _title_words(str(job.get("title") or ""))
    rows = ext_page.locator("tr, div[class*='job' i], li[class*='job' i], article")
    best_btn = None
    best_score = 0.0
    for idx in range(min(_safe_count(rows), 40)):
        row = rows.nth(idx)
        try:
            txt = (row.inner_text(timeout=200) or "").lower()
        except Exception:
            continue
        if "apply" not in txt and "view" not in txt:
            continue
        score = _title_match(wanted, txt)
        if score >= _MIN_TITLE_MATCH and score > best_score:
            cand = row.locator('a:has-text("Apply"), button:has-text("Apply"), a[href*="forms"], a[href*="apply" i]').first
            if _safe_count(cand) > 0:
                best_score = score
                best_btn = cand
    return best_btn


def _click_cta(page: Any, cta: Any, gate: SubmitGate) -> Any | None:
    """Click an Apply or View link and return the tab it opened, if any.

    A link that something covers (a banner, a chat bubble) is opened by its address instead.
    """
    ctx = getattr(page, "context", None)
    clicked = False
    try:
        if ctx is not None and hasattr(ctx, "expect_page"):
            with ctx.expect_page(timeout=4000) as p_info:
                gate.click(page, cta, opener=True)
                clicked = True
            return p_info.value
        gate.click(page, cta, opener=True)
    except SubmitStopped:
        raise
    except Exception as exc:
        if clicked:
            return None  # the click worked; it just opened no new tab
        if is_lost_tab_error(exc):
            raise
        logger.debug("The Apply link could not be clicked: %s", exc)
        href = cta.get_attribute("href")
        address = urljoin(str(page.url or ""), href) if isinstance(href, str) and href.strip() else ""
        if address.lower().startswith(("http://", "https://")) and not href.startswith("#"):
            page.goto(address, wait_until="domcontentloaded")
    return None


def _advance_past_redirect_or_landing(
    ext_page: Any, job: dict[str, Any] | None = None, gate: SubmitGate | None = None
) -> tuple[Any, bool]:
    """Wait through redirects, LinkedIn 'Continue' modal, Zoho/ATS landing buttons, and careers tables."""
    gate = gate or SubmitGate(job, False)
    ext_page, li_new_tab = _follow_linkedin_continue_modal(ext_page, False, gate)

    url_l = (ext_page.url or "").lower()
    if "naukri.com/myapply/showacp" in url_l:
        for _ in range(12):
            time.sleep(0.5)
            if "naukri.com/myapply" not in (ext_page.url or "").lower():
                break

    _wait_for_content(ext_page)
    searched_rows = False
    pressed: set[tuple[str, str, str]] = set()
    waited = False
    # Imported here: ai_browser_agent imports this package.
    from jobpilot.ai_browser_agent import _ONE_CLICK_APPLY_HOSTS

    for _hop in range(4):  # a list of openings, the job's page, its Apply link, an intro page
        strong = _find_cta(ext_page, _STRONG_CTA)
        has_app_form = (
            "docs.google.com/forms" in (ext_page.url or "").lower()
            or (strong is None and _safe_count(ext_page.locator('form input[type="file"]')) > 0)
            or (strong is None and _safe_count(ext_page.locator('form:has(input[type="email"]):not(:has-text("newsletter"))')) > 0)
            or any(_safe_count(f.locator('input[type="file"]')) > 0 for f in page_and_frames(ext_page)[1:])
        )
        if has_app_form:
            # Check if visible form is actually just a non-application sales quote / newsletter box
            try:
                sub = ext_page.locator('button[type="submit"], input[type="submit"]').first
                sub_txt = _clean_label_text(sub.inner_text(timeout=200) or "") if _safe_count(sub) > 0 else ""
                if not _is_non_application_form(sub_txt):
                    break
            except Exception:
                break

        host = (urlparse(str(ext_page.url or "")).hostname or "").lower()
        if any(host == h or host.endswith("." + h) for h in _ONE_CLICK_APPLY_HOSTS):
            break  # there the Apply button itself sends the application
        opening, several = _opening_for_job(ext_page, job) if job else (None, False)
        if opening is not None and click_sends(ext_page, opening):
            opening = None  # the button of a form sends it, it opens nothing
        cta = opening if several else strong
        if cta is None and not several and _safe_count(ext_page.locator('input[type="file"], input[type="email"]')) == 0:
            cta = _find_cta(ext_page, _ANY_CTA)
        if cta is None:
            cta = opening
        if cta is None and job and not several and not searched_rows:
            searched_rows = True
            cta = _find_job_link_on_careers_page(ext_page, job)
            if cta is not None and click_sends(ext_page, cta):
                cta = None
        if cta is not None and cta is not strong and not cta.is_visible(timeout=1000):
            cta = None
        if cta is None:
            break
        # Never press the same button of an unchanged page twice: it may have sent something.
        press = (str(ext_page.url or ""), _btn_text(cta), _body_text_lower(ext_page))
        if press in pressed:
            if waited:
                break
            waited = True
            time.sleep(4.0)  # the next page may just be slow
            continue
        pressed.add(press)

        confirmed = _confirmations(press[2])
        try:
            new_tab = _click_cta(ext_page, cta, gate)
        except SubmitStopped as stopped:
            if stopped.stop.kind not in ("form", "repeated", "clicked"):
                raise
            break  # the button belongs to a form on this page, which is filled in next
        if gate.clicked and not gate.moved_on(ext_page):
            break  # it sent something, with your yes: the caller looks for the receipt
        if new_tab is not None:
            try:
                new_tab.wait_for_load_state("domcontentloaded", timeout=8000)
            except Exception:
                pass
            time.sleep(1.5)
            if li_new_tab and new_tab is not ext_page:
                try:
                    ext_page.close()
                except Exception:
                    pass
            ext_page, li_new_tab = new_tab, True
        time.sleep(0.5)
        if _confirmations(_body_text_lower(ext_page)) - confirmed and not shows_a_form(ext_page):
            gate.clicked = True  # the Apply button of the landing page sent something by itself
            break
        try:
            gate.saw(check_page_safety(ext_page, "external", widget_ok=True))
        except CaptchaOrBlockError:
            break  # the caller checks this page again and stops there
        _wait_for_content(ext_page)
        if _looks_like_login_page(ext_page):
            break

    return ext_page, li_new_tab


def _agent_on_form_page(
    form_answerer: Any,
    ext_page: Any,
    job: dict[str, Any],
    tailored: TailoredContent,
    resume_path: Path,
    live: bool,
    fallback: ApplyResult,
    gate: SubmitGate,
) -> ApplyResult:
    """Let the AI browser agent finish on the form's own page. Only call when nothing was submitted."""
    from jobpilot.ai_browser_agent import AIBrowserAgent

    agent = getattr(form_answerer, "page_agent", None)
    if not isinstance(agent, AIBrowserAgent) or _looks_like_login_page(ext_page):
        return fallback
    agent.answers = form_answerer.answers
    # Under "defer" AI-written answers need your approval, so the agent only fills.
    act_live = live and getattr(form_answerer, "ai_policy", "allow") != "defer"
    agent.captcha_before = gate.captcha
    agent.gate_before = gate
    try:
        result, _ = agent.apply_on_page(ext_page, job, tailored, resume_path, live=act_live, navigate_to_url=False)
    except CaptchaOrBlockError as exc:
        return ApplyResult(status="manual", notes=f"External site has CAPTCHA/anti-bot check ({exc.reason}): {ext_page.url}", handoff=False)
    except Exception as exc:
        logger.warning("AI browser agent failed on the external form: %s", exc)
        return fallback
    # The caller speaks for the whole application, so it has to know what the agent did.
    gate.follow(agent._gate)
    gate.clicked = agent._gate.clicked
    result.handoff = False
    return result


def _look_for_receipt(ext_page: Any) -> ApplyResult:
    """An earlier run clicked Submit here without seeing a confirmation: look for one, send nothing."""
    url = str(ext_page.url or "")
    body = _body_text_lower(ext_page)
    # A page that still has a form to fill is an invitation ("thank you for applying, now ..."), no receipt.
    receipt = _confirmations(body) and _safe_count(ext_page.locator(_FORM_MARKS)) == 0
    if page_says_you_applied(body) or _has_already_applied_marker(ext_page) or receipt:
        return ApplyResult(status="applied", notes=f"Submitted on external site in an earlier run; the site confirms it ({url})")
    return ApplyResult(
        status="manual",
        notes=_NOT_VERIFIED_EXTERNAL.format(why="that was an earlier run and the site shows no confirmation", url=url),
    )


def _only_a_captcha(ext_page: Any, captcha: Any) -> bool:
    """A page that is nothing but the check itself: there is no form to fill, so stop at once."""
    controls = 'input:not([type="hidden"]), textarea:not([name*="captcha"]), select, a[href], button'
    return isinstance(captcha, str) and bool(captcha) and not any(_safe_count(c.locator(controls)) for c in page_and_frames(ext_page))


def apply_on_external_site(
    page: Any,
    trigger_btn: Any,
    job: dict[str, Any],
    tailored: TailoredContent,
    form_answerer: FormAnswerer,
    resume_path: Path,
    live: bool = False,
) -> ApplyResult:
    """_apply_on_external_site, with the employer's address on whatever the outcome is."""
    from jobpilot.ai_browser_agent import employer_url

    state: dict[str, Any] = {"keep_open": False, "url": ""}
    try:
        result = _apply_on_external_site(page, trigger_btn, job, tailored, form_answerer, resume_path, live, state)
    except (KeyboardInterrupt, SystemExit):
        if "gate" in state:
            state["gate"].nothing_went()
        raise
    if not result.company_url:
        result.company_url = employer_url(state["url"])
    if "not verified" in (result.notes or "").lower():
        result.handoff = False
    elif result.status != "applied" and "gate" in state:
        state["gate"].nothing_went()
    return result


def _apply_on_external_site(
    page: Any,
    trigger_btn: Any,
    job: dict[str, Any],
    tailored: TailoredContent,
    form_answerer: FormAnswerer,
    resume_path: Path,
    live: bool,
    state: dict[str, Any],
) -> ApplyResult:
    """Open an external company/ATS link safely, fill multi-mode forms, and submit only with confirmation.

    Dry runs (live=False) open the site and fill the form exactly as a live run would,
    then stop before the final Submit click, so the first-run dry run really tests the form.
    """
    from jobpilot.ai_browser_agent import may_already_be_sent

    ext_page = None
    opened_new_tab = False
    original_url = page.url
    gate = _gate_for(job, live, state)

    def done(result: ApplyResult, try_agent: bool = False) -> ApplyResult:
        if state["keep_open"] and live:
            result.keep_tab_open, result.handoff = True, False
            return result
        if gate.cv_may_be_all() and result.status != "applied" and "not verified" not in result.notes.lower():
            why = f"a part of the form was sent, but not its end: {result.notes}"
            return ApplyResult(status="manual", handoff=False, notes=_NOT_VERIFIED_STEP.format(why=why, url=ext_page.url))
        # Nothing opened and nothing navigated: the engine may still try on the job page.
        if ext_page is page and page.url == original_url and not gate.clicked:
            return result
        result.handoff = False
        if try_agent and not gate.clicked:
            result = _agent_on_form_page(
                form_answerer, ext_page, job, tailored, resume_path, live, result, gate
            )
        state["keep_open"] = result.keep_tab_open  # the agent may have left the form filled for you
        return result

    try:
        trig_href = ""
        try:
            raw_h = trigger_btn.get_attribute("href")
            if isinstance(raw_h, str):
                trig_href = raw_h.strip()
        except Exception:
            pass
        ctx = getattr(page, "context", None)
        if ctx is not None and hasattr(ctx, "expect_page"):
            try:
                with ctx.expect_page(timeout=5000) as page_info:
                    trigger_btn.click()
                ext_page = page_info.value
                opened_new_tab = True
            except Exception:
                ext_page = page
        else:
            trigger_btn.click()
            ext_page = page

        if ext_page is page and trig_href and "/safety/go/" in trig_href.lower():
            decoded_trig = _decode_safety_redirect(trig_href)
            if decoded_trig and "linkedin.com" not in decoded_trig.lower() and ctx is not None and hasattr(ctx, "new_page"):
                ext_page = ctx.new_page()
                ext_page.goto(decoded_trig, wait_until="domcontentloaded")
                opened_new_tab = True

        try:
            ext_page.wait_for_load_state("domcontentloaded", timeout=10000)
        except Exception:
            pass
        time.sleep(2.0)

        captcha = check_page_safety(ext_page, "external", widget_ok=True)
        if _only_a_captcha(ext_page, captcha):
            raise CaptchaOrBlockError("external", captcha, str(ext_page.url or ""))
        gate.saw(captcha)
        if may_already_be_sent(job):
            return done(_look_for_receipt(ext_page))

        ext_page, extra_tab = _advance_past_redirect_or_landing(ext_page, job=job, gate=gate)
        if extra_tab:
            opened_new_tab = True
        if gate.passed and gate.clicked and _confirmations(_body_text_lower(ext_page)):
            return done(ApplyResult(status="applied", notes=f"Submitted on external site ({ext_page.url})"))
        if gate.clicked:
            why = "an Apply button was pressed that sent something, and nothing on the page confirms an application"
            return done(ApplyResult(status="manual", notes=_NOT_VERIFIED_STEP.format(why=why, url=ext_page.url)))

        gate.saw(check_page_safety(ext_page, "external", widget_ok=True))
        decline_cookie_banner(ext_page)
        if _still_at_login(ext_page):
            return _login_result(str(ext_page.url or ""))
        body = _body_text_lower(ext_page)
        if page_says_you_applied(body) or _has_already_applied_marker(ext_page):
            return ApplyResult(
                status="skipped",
                notes=f"Already applied on external site ({ext_page.url})",
            )
        if page_says_job_closed(body, _CLOSED_JOB_PHRASES):
            return ApplyResult(
                status="skipped",
                notes=f"External job posting is closed / no longer accepting applications ({ext_page.url})",
            )
        frames = getattr(ext_page, "frames", None)
        has_iframe_form = isinstance(frames, (list, tuple)) and len(frames) > 1
        has_form = has_iframe_form or _safe_count(ext_page.locator('input[type="file"], form input, form textarea, [role="listitem"]')) > 0
        if any(phrase in body for phrase in _LOGIN_WALL_PHRASES) and not has_form:
            return _login_result(str(ext_page.url or ""))

        submitted, notes, missing_q = _fill_external_form(
            ext_page, job, tailored, form_answerer, resume_path, submit=live, state=state
        )
        if submitted:
            return ApplyResult(status="applied" if live else "dry_run_ok", notes=notes, handoff=False)
        if "requires login" in notes.lower() and not gate.clicked:
            return _login_result(str(ext_page.url or ""))
        hand_over = ("captcha", "requires login", "not verified", "apply by email", "stopped before submit")
        blocked = any(t in notes.lower() for t in hand_over)
        return done(ApplyResult(status="manual", notes=notes, missing_question=missing_q), not blocked and not missing_q)

    except SubmitStopped as stopped:  # the Apply button of the landing page itself sends
        ok, notes, _ = _stopped_before_submit(stopped.stop, ext_page, gate, 0, "field(s)", state)
        return done(ApplyResult(status="dry_run_ok" if ok else "manual", notes=notes, handoff=False))
    except ManualRequiredError as exc:
        return done(ApplyResult(status="manual", notes=str(exc), missing_question=exc.question))
    except CaptchaOrBlockError as exc:
        where = f"({exc.reason}): {exc.url}" if exc.url else f"({exc.reason})"
        return ApplyResult(status="manual", notes=f"External site has CAPTCHA/anti-bot check {where}", handoff=False)
    except Exception as exc:
        logger.warning("External apply failed for %s: %s", job.get("url"), exc)
        if live and (gate.clicked or action_may_have_landed(exc)):
            return ApplyResult(
                status="manual",
                handoff=False,
                notes="NOT verified: a click on the external site got no answer from the browser and may have gone "
                "through. Check your email or the site before applying again.",
            )
        if is_lost_tab_error(exc) or tab_is_gone(ext_page if ext_page is not None else page):
            return ApplyResult(status="manual", notes=f"External site error: the browser tab was lost ({exc})", handoff=False, tab_lost=True)
        return done(ApplyResult(status="manual", notes=f"External site error: {exc}"), ext_page is not None)
    finally:
        if ext_page is not None:
            state["url"] = str(getattr(ext_page, "url", "") or "")
        if state["keep_open"] and live:
            pass  # the filled form waits in its tab for the user
        elif opened_new_tab and ext_page is not None:
            gate.cv_may_be_all()  # looked at while the tab is still there
            try:
                ext_page.close()
            except Exception:
                pass
        elif ext_page is page and page.url != original_url:
            try:
                page.goto(original_url, wait_until="domcontentloaded")
            except Exception:
                pass
