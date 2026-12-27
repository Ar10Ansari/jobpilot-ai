"""Universal external company-site, careers directory, Google Forms, and ATS form engine."""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from jobpilot.browse_bridge import action_may_have_landed
from jobpilot.forms import FormAnswerer, ManualRequiredError, should_tick_checkbox
from jobpilot.logger import get_logger
from jobpilot.platforms.base import ApplyResult, TailoredContent, decline_cookie_banner
from jobpilot.safety import CaptchaOrBlockError, check_page_safety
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
)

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
)


_NEXT_RE = re.compile(r"^\s*(?:next(?: step)?|continue|proceed|save (?:and|&) (?:next|continue))\b[\s>\u2192\u00bb]*$", re.I)
_FINAL_WORD_RE = re.compile(r"\bsubmit\b|send application", re.I)
_BARE_SUBMIT_RE = re.compile(
    r"^\s*(?:apply(?: now)?|send(?: (?:my )?application)?|submit(?: (?:my |your )?application)?|finish)\s*$", re.I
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


def _find_cta(page: Any, selector: str) -> Any | None:
    """The first visible Apply link or button that does not belong to a fillable form."""
    for el in _visible_matches(page.locator(selector)):
        text = _btn_text(el)
        if text and not _APPLY_CTA_RE.search(text):
            continue
        try:
            if el.evaluate("e => !!(e.type === 'submit' && e.form && e.form.querySelector('input:not([type=hidden]),textarea,select'))") is True:
                continue
        except Exception:
            pass
        return el
    return None


def _wait_for_content(page: Any) -> None:
    """Give JS pages and late ATS frames up to about 15s to show something to act on."""
    fields = 'input:not([type="hidden"]):not([type="search"]), textarea, [role="listitem"]'
    for _ in range(30):
        frames = getattr(page, "frames", None)
        contexts = [page] + (list(frames) if isinstance(frames, (list, tuple)) else [])
        if any(_safe_count(c.locator(fields)) > 0 for c in contexts):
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
            for word in ("Apply", "Send", "Submit", "Finish")
        ) + ', input[type="button"]:visible'
        for el in _visible_matches(root.locator(broad)):
            if _BARE_SUBMIT_RE.search(_btn_text(el)):
                return el
    return None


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


_LOGIN_URL_TOKENS = (
    "/login", "/signin", "/sign-in", "/sign_in", "/auth/", "/sso/", "authkit.app", "/account/create",
    "/register", "/signup", "/sign-up", "/sign_up",
)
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
    if any(tok in url_l for tok in _LOGIN_URL_TOKENS):
        return True
    # Embedded ATS logins live in an iframe, so look in every frame.
    frames = [page]
    try:
        frames += [f for f in list(getattr(page, "frames", None) or []) if f is not page][:8]
    except Exception:
        pass
    return any(_has_visible_password(f) for f in frames)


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


def _field_label(page: Any, el: Any) -> str:
    """Extract a human-readable label via <label>, attributes, DOM siblings/ancestors, or fallback name."""
    try:
        el_id = el.get_attribute("id") or ""
        if el_id and el_id != "inputId":
            lbl = page.locator(f'label[for="{el_id}"]').first
            if _safe_count(lbl) > 0:
                txt = _clean_label_text(lbl.inner_text(timeout=500))
                if txt:
                    return txt
    except Exception:
        pass

    for attr in ("aria-label", "placeholder"):
        try:
            val = _clean_label_text(el.get_attribute(attr) or "")
            if val and val.lower() not in ("your answer", "search country with dial code"):
                return val
        except Exception:
            continue

    # Deep DOM inspection: handles Zoho Recruit (crux-*/lyte-input/prev sibling), React divs, table rows, Google Forms.
    try:
        dom_lbl = el.evaluate(
            """el => {
                const clean = s => (s || '').replace(/\\s+/g, ' ').replace(/\\*\\s*$/, '').trim();
                const bad = s => !s || s.length > 140 || /^-?none-?$/i.test(s) || /^select/i.test(s) || /^your answer$/i.test(s);
                const listItem = el.closest && el.closest('[role="listitem"]');
                if (listItem) {
                    const h = listItem.querySelector('[role="heading"]');
                    if (h && !bad(clean(h.innerText))) return clean(h.innerText);
                }
                const fs = el.closest && el.closest('fieldset');
                if (fs) {
                    const leg = fs.querySelector('legend');
                    if (leg && !bad(clean(leg.innerText))) return clean(leg.innerText);
                }
                const tr = el.closest && el.closest('tr');
                if (tr) {
                    const th = tr.querySelector('th, td:first-child');
                    if (th && th !== el.closest('td') && !bad(clean(th.innerText))) return clean(th.innerText);
                }
                let cur = el;
                for (let depth = 0; depth < 6 && cur; depth++) {
                    const lbl = cur.querySelector && cur.querySelector('label, [class*="label" i], [class*="Label"], .crc-form-label');
                    if (lbl && !lbl.contains(el)) {
                        const t = clean(lbl.innerText);
                        if (!bad(t)) return t;
                    }
                    let sib = cur.previousElementSibling;
                    for (let s = 0; s < 2 && sib; s++) {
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
        if isinstance(dom_lbl, str) and dom_lbl.strip():
            return _clean_label_text(dom_lbl)
    except Exception:
        pass

    try:
        name_attr = (el.get_attribute("name") or "").strip()
        if name_attr and not re.match(r"^rec-form_\d+$", name_attr):
            if name_attr.startswith("form_fields[") and name_attr.endswith("]"):
                name_attr = name_attr[12:-1]
            return _clean_label_text(name_attr.replace("_", " "))
    except Exception:
        pass
    return ""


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

    for ctx_obj in candidates:
        for sel in ('form:has(input[type="file"])', 'form:has(input[type="email"]):not(:has-text("newsletter"))'):
            try:
                cand = ctx_obj.locator(sel).first
                if _safe_count(cand) > 0:
                    return cand, ctx_obj
            except Exception:
                continue
        try:
            if ctx_obj is not ext_page and _safe_count(ctx_obj.locator('input[type="file"], input[type="email"], input[type="submit"], button[type="submit"]')) > 0:
                return ctx_obj, ctx_obj
        except Exception:
            continue
    return ext_page, ext_page


def _has_image_or_text_captcha(root: Any, page: Any) -> str | None:
    """Detect non-iframe image/text CAPTCHAs without solving or bypassing."""
    combined_body = f"{_body_text_lower(page)}\n{_body_text_lower(root)}"
    for phrase in ("type below image text", "enter the characters", "enter captcha", "type the text shown"):
        if phrase in combined_body:
            return f"Image/text CAPTCHA detected ('{phrase}')"
    for ctx_obj in (root, page):
        for sel in (
            'input[placeholder*="captcha" i]',
            'input[placeholder*="image text" i]',
            'input[name*="captcha" i]',
            'img[src*="captcha" i]',
        ):
            try:
                loc = ctx_obj.locator(sel).first
                if _safe_count(loc) > 0 and loc.is_visible(timeout=200):
                    return f"Visible CAPTCHA element matched '{sel}'"
            except Exception:
                continue
    return None


def _handle_google_form(
    ext_page: Any,
    job: dict[str, Any],
    tailored: TailoredContent,
    form_answerer: FormAnswerer,
    resume_path: Path,
    submit: bool = True,
    state: dict[str, bool] | None = None,
) -> tuple[bool, str, str]:
    """Fill Google Forms questions strictly via FormAnswerer and submit if completely answered."""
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
                    f_in.set_input_files(str(resume_path))
                    filled += 1
                elif "*" in (q_head.inner_text(timeout=200) if _safe_count(q_head) > 0 else ""):
                    raise ManualRequiredError(q_text, "Google Form file upload requires Google Drive picker")
                continue
        except ManualRequiredError:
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
                    radios.nth(j).click()
                    filled += 1
                    break
            continue

        # 4. Dropdown ([role="listbox"])
        lb = item.locator('[role="listbox"]').first
        if _safe_count(lb) > 0 and lb.is_visible(timeout=200):
            lb.click()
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
                        opts_els.nth(j).click()
                        filled += 1
                        break
            else:
                ext_page.keyboard.press("Escape")

    if filled == 0:
        return False, f"Google Form fields could not be filled ({ext_page.url})", ""

    sub = ext_page.locator('[role="button"]:has-text("Submit"), button[type="submit"]:has-text("Submit")').last
    if _safe_count(sub) == 0 or not sub.is_visible(timeout=1000):
        return False, f"Google Form Submit button not found ({ext_page.url})", ""
    if not submit:
        return True, f"Dry run filled {filled} Google Form question(s); stopped before Submit ({ext_page.url})", ""
    before_t = _read_body_lower(ext_page)
    if before_t is None:
        return False, f"Google Form could not be read just before Submit, so nothing was sent ({ext_page.url})", ""
    if state is not None:
        state["clicked"] = True
    sub.click()
    time.sleep(2.5)
    after_t = _read_body_lower(ext_page)
    if after_t is None:
        return False, _NOT_VERIFIED_EXTERNAL.format(why="the page could not be read afterwards", url=ext_page.url), ""
    if any(after_t.count(p) > before_t.count(p) for p in _CONFIRMATION_PHRASES):
        return True, f"Submitted Google Form ({ext_page.url})", ""
    return False, _NOT_VERIFIED_EXTERNAL.format(why="no confirmation was seen", url=ext_page.url), ""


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


def _check_radio(r_el: Any, lbl_el: Any | None) -> None:
    """Select a radio option without hanging 30s on styled/hidden inputs."""
    if lbl_el is not None:
        try:
            lbl_el.click(timeout=3000)
        except Exception:
            pass
    try:
        if r_el.is_checked():
            return
    except Exception:
        pass
    try:
        r_el.check(timeout=3000)
    except Exception:
        # Custom-styled radios hide the real input behind the label.
        r_el.check(force=True, timeout=3000)


def _fill_radio_groups(
    root: Any,
    label_ctx: Any,
    job: dict[str, Any],
    form_answerer: FormAnswerer,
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
                _check_radio(r_el, lbl_el)
                filled += 1
                break
    return filled


def _fill_custom_dropdowns(
    root: Any,
    label_ctx: Any,
    job: dict[str, Any],
    form_answerer: FormAnswerer,
) -> int:
    """Fill Zoho Recruit <lyte-dropdown> or React-Select / ARIA [role='combobox'] dropdowns."""
    filled = 0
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
            dd.click()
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
                    opts_loc.nth(j).click()
                    filled += 1
                    time.sleep(0.3)
                    break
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
                    opt_loc.click()
                    filled += 1
                continue
            cb.click()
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
                    opts_loc.nth(j).click()
                    filled += 1
                    time.sleep(0.2)
                    break
        except ManualRequiredError:
            if _is_required_field(cb):
                raise
            continue
        except Exception:
            continue
    return filled


def _fill_external_form(
    ext_page: Any,
    job: dict[str, Any],
    tailored: TailoredContent,
    form_answerer: FormAnswerer,
    resume_path: Path,
    submit: bool = True,
    state: dict[str, bool] | None = None,
) -> tuple[bool, str, str]:
    """Fill visible form fields (standard, Zoho, Google Forms, multi-step) and submit cleanly."""
    url_l = (ext_page.url or "").lower()
    if "docs.google.com/forms" in url_l or _safe_count(ext_page.locator('[role="listitem"]:has([role="heading"])')) >= 2:
        return _handle_google_form(ext_page, job, tailored, form_answerer, resume_path, submit=submit, state=state)

    root, label_ctx = _select_application_root(ext_page)

    cap_reason = _has_image_or_text_captcha(label_ctx, ext_page)
    if cap_reason:
        return False, f"External site has CAPTCHA/anti-bot check ({cap_reason}): {ext_page.url}", ""

    # Check if detected root form is actually a sales quote or newsletter form.
    try:
        submit_preview = root.locator('button[type="submit"], input[type="submit"], lyte-button:has-text("Submit")').first
        btn_txt = _clean_label_text(submit_preview.inner_text(timeout=200) or submit_preview.get_attribute("value") or "") if _safe_count(submit_preview) > 0 else ""
        root_txt = _clean_label_text(root.inner_text(timeout=300) or "")
        if _is_non_application_form(btn_txt, root_txt):
            return False, f"External site has no recognizable direct application form ({ext_page.url})", ""
    except Exception:
        pass

    filled_count = 0
    submit_btn = None

    for _step in range(8):
        file_inputs = root.locator('input[type="file"]')
        for i in range(min(_safe_count(file_inputs), 2)):
            try:
                file_inputs.nth(i).set_input_files(str(resume_path))
                time.sleep(0.6)
                filled_count += 1
            except Exception:
                continue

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
                label = _field_label(label_ctx, sel) or "Select option"
                if _is_noise_field(label):
                    continue
                if "country code" in label.lower() or "code" in label.lower() and any("+91" in o for o in options):
                    has_country_code_sel = True
                ans = form_answerer.answer_question(label, options=options, job_context=job)
                sel.select_option(label=ans)
                filled_count += 1
            except ManualRequiredError:
                if _is_required_field(sel):
                    raise
                continue
            except Exception:
                continue

        filled_count += _fill_custom_dropdowns(root, label_ctx, job, form_answerer)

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
            if not label or _is_noise_field(label):
                continue
            label_l = label.lower()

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

        filled_count += _fill_radio_groups(root, label_ctx, job, form_answerer)

        checkboxes = root.locator('input[type="checkbox"]')
        for i in range(min(_safe_count(checkboxes), 10)):
            cb = checkboxes.nth(i)
            try:
                if not cb.is_visible(timeout=200) or cb.is_checked():
                    continue
                label = _field_label(label_ctx, cb)
                if should_tick_checkbox(label, _is_required_field(cb), form_answerer):
                    cb.check()
                    filled_count += 1
            except ManualRequiredError:
                raise
            except Exception:
                continue

        submit_btn = _find_submit(root, filled_count)
        if submit_btn is not None and _FINAL_WORD_RE.search(_btn_text(submit_btn)):
            break

        next_loc = root.locator(
            'button:has-text("Next"):visible, button:has-text("Continue"):visible, button:has-text("Proceed"):visible, '
            '[role="button"]:has-text("Next"):visible, [role="button"]:has-text("Continue"):visible, '
            'input[type="submit"][value*="Next" i]:visible, input[type="submit"][value*="Continue" i]:visible'
        )
        next_btn = next((el for el in _visible_matches(next_loc) if _NEXT_RE.search(_btn_text(el))), None)
        if next_btn is None:
            break
        submit_btn = None  # a page with Next is not the last one
        try:
            if next_btn.is_disabled(timeout=500) is True:
                break
        except Exception:
            pass
        before_step = _step_signature(label_ctx)
        next_btn.click()
        time.sleep(1.5)
        check_page_safety(ext_page, "external")
        if before_step.split("|")[0] and _step_signature(label_ctx) == before_step:
            break  # Next did nothing

    if filled_count == 0 and _safe_count(root.locator('input[type="file"]')) == 0:
        return False, f"External site has no recognizable direct application form ({ext_page.url})", ""

    if submit_btn is None or not submit_btn.is_visible(timeout=1000):
        return False, f"External site Submit button not found ({ext_page.url})", ""

    try:
        sub_txt = _clean_label_text(submit_btn.inner_text(timeout=200) or submit_btn.get_attribute("value") or "")
        if _is_non_application_form(sub_txt):
            return False, f"External site has no recognizable direct application form ({ext_page.url})", ""
        if _ACCOUNT_BTN_RE.search(sub_txt):
            return False, f"External site requires login/account creation: {ext_page.url}", ""
    except Exception:
        pass

    # Next/Continue clicks above may have led to a sign-in or sign-up step: check again.
    if _looks_like_login_page(ext_page):
        return False, f"External site requires login/account creation: {ext_page.url}", ""

    if not submit:
        return True, f"Dry run filled {filled_count} field(s); stopped before Submit ({ext_page.url})", ""

    # Snapshot first: only wording and errors that appear because of the click count.
    before_parts = (_read_body_lower(ext_page), _read_body_lower(label_ctx))
    if None in before_parts:
        # Without a baseline every word on the page would look new after the click: do not click.
        return False, f"External site error: the page could not be read just before Submit, so nothing was sent ({ext_page.url})", ""
    before_text = "\n".join(part or "" for part in before_parts)
    unanswered = ""
    if state is not None:
        state["clicked"] = True
    try:
        submit_btn.click()
    except Exception as exc:
        if not action_may_have_landed(exc):
            if state is not None:
                state["clicked"] = False  # the click never happened
            raise
        # The browser gave no answer, yet the click may have gone through: check the page as
        # usual, and below accept only real proof (new confirmation wording or address).
        unanswered = str(exc).splitlines()[0][:120]
        logger.warning("Submit click on %s got no answer from the browser; checking the page", ext_page.url)
    time.sleep(3.0)

    try:
        check_page_safety(ext_page, "external")
    except CaptchaOrBlockError as exc:
        return False, f"External site triggered CAPTCHA after submit ({exc.reason}): {ext_page.url}", ""

    after_parts = (_read_body_lower(ext_page), _read_body_lower(label_ctx))
    unreadable = None in after_parts  # not the same as "no confirmation shown"
    after_text = "\n".join(part or "" for part in after_parts)
    after_url_l = (ext_page.url or "").lower()
    has_error = any(after_text.count(err) > before_text.count(err) for err in _VALIDATION_ERROR_PHRASES)
    if any(after_text.count(err) > before_text.count(err) for err in _SERVER_ERROR_PHRASES):
        return False, f"External site showed an error after Submit; application not confirmed ({ext_page.url})", ""

    if not has_error and any(p in after_text and p not in before_text for p in _CONFIRMATION_PHRASES):
        return True, f"Submitted on external site ({ext_page.url})", ""

    if any(tok in after_url_l for tok in ("/login", "/signin", "/onboard", "/password", "/auth/", "authkit.app")) or (
        any(p in after_text for p in _LOGIN_WALL_PHRASES) and not any(p in after_text for p in _CONFIRMATION_PHRASES)
    ):
        return False, f"External site requires login/onboarding instead of submitting ({ext_page.url})", ""

    if has_error and not (unanswered or unreadable):
        return False, f"External form filled but confirmation not detected ({ext_page.url})", ""
    why = (
        "the browser gave no answer and no confirmation was seen" if unanswered
        else "the page could not be read afterwards" if unreadable
        else "no confirmation was seen"
    )
    return False, _NOT_VERIFIED_EXTERNAL.format(why=why, url=ext_page.url), ""


def _follow_linkedin_continue_modal(ext_page: Any, opened_new_tab: bool) -> tuple[Any, bool]:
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
        if ctx is not None and hasattr(ctx, "expect_page"):
            try:
                with ctx.expect_page(timeout=5000) as p2:
                    cont.click()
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
            cont.click()
            time.sleep(2.0)
        except Exception:
            pass
    return ext_page, opened_new_tab


def _find_job_link_on_careers_page(ext_page: Any, job: dict[str, Any]) -> Any | None:
    """When landing on a company /careers table or list, find the matching job row's Apply link."""
    title_words = {
        w.lower()
        for w in re.split(r"[^a-zA-Z0-9]+", str(job.get("title") or ""))
        if len(w) >= 3 and w.lower() not in ("the", "and", "for", "with", "intern", "developer", "engineer")
    }
    rows = ext_page.locator("tr, div[class*='job' i], li[class*='job' i], article")
    best_btn = None
    best_score = 0
    for idx in range(min(_safe_count(rows), 40)):
        row = rows.nth(idx)
        try:
            txt = (row.inner_text(timeout=200) or "").lower()
        except Exception:
            continue
        if "apply" not in txt and "view" not in txt:
            continue
        score = sum(1 for w in title_words if w in txt)
        if score == 0 and "ai" in txt and "ai" in str(job.get("title") or "").lower():
            score = 1
        if score > best_score:
            cand = row.locator('a:has-text("Apply"), button:has-text("Apply"), a[href*="forms"], a[href*="apply" i]').first
            if _safe_count(cand) > 0:
                best_score = score
                best_btn = cand
    return best_btn if best_score > 0 else None


def _advance_past_redirect_or_landing(ext_page: Any, job: dict[str, Any] | None = None) -> tuple[Any, bool]:
    """Wait through redirects, LinkedIn 'Continue' modal, Zoho/ATS landing buttons, and careers tables."""
    ext_page, li_new_tab = _follow_linkedin_continue_modal(ext_page, False)

    url_l = (ext_page.url or "").lower()
    if "naukri.com/myapply/showacp" in url_l:
        for _ in range(12):
            time.sleep(0.5)
            if "naukri.com/myapply" not in (ext_page.url or "").lower():
                break

    _wait_for_content(ext_page)
    searched_rows = False
    # Imported here: ai_browser_agent imports this package.
    from jobpilot.ai_browser_agent import _ONE_CLICK_APPLY_HOSTS

    for _hop in range(3):
        strong = _find_cta(ext_page, _STRONG_CTA)
        has_app_form = (
            "docs.google.com/forms" in (ext_page.url or "").lower()
            or (strong is None and _safe_count(ext_page.locator('form input[type="file"]')) > 0)
            or (strong is None and _safe_count(ext_page.locator('form:has(input[type="email"]):not(:has-text("newsletter"))')) > 0)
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
        cta = strong
        if cta is None and _safe_count(ext_page.locator('input[type="file"], input[type="email"]')) == 0:
            cta = _find_cta(ext_page, _ANY_CTA)
        if cta is None and job and not searched_rows:
            searched_rows = True
            cta = _find_job_link_on_careers_page(ext_page, job)
            if cta is not None and not cta.is_visible(timeout=1000):
                cta = None
        if cta is None:
            break

        ctx = getattr(ext_page, "context", None)
        if ctx is not None and hasattr(ctx, "expect_page"):
            try:
                with ctx.expect_page(timeout=4000) as p_info:
                    cta.click()
                new_tab = p_info.value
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
            except Exception:
                pass
        else:
            cta.click()
        time.sleep(0.5)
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
) -> ApplyResult:
    """Let the AI browser agent finish on the form's own page. Only call when nothing was submitted."""
    from jobpilot.ai_browser_agent import AIBrowserAgent

    agent = getattr(form_answerer, "page_agent", None)
    if not isinstance(agent, AIBrowserAgent) or _looks_like_login_page(ext_page):
        return fallback
    agent.answers = form_answerer.answers
    # Under "defer" AI-written answers need your approval, so the agent only fills.
    act_live = live and getattr(form_answerer, "ai_policy", "allow") != "defer"
    try:
        result, _ = agent.apply_on_page(ext_page, job, tailored, resume_path, live=act_live, navigate_to_url=False)
    except CaptchaOrBlockError as exc:
        return ApplyResult(status="manual", notes=f"External site has CAPTCHA/anti-bot check ({exc.reason}): {ext_page.url}", handoff=False)
    except Exception as exc:
        logger.warning("AI browser agent failed on the external form: %s", exc)
        return fallback
    result.handoff = False
    return result


def apply_on_external_site(
    page: Any,
    trigger_btn: Any,
    job: dict[str, Any],
    tailored: TailoredContent,
    form_answerer: FormAnswerer,
    resume_path: Path,
    live: bool = False,
) -> ApplyResult:
    """Open an external company/ATS link safely, fill multi-mode forms, and submit only with confirmation.

    Dry runs (live=False) open the site and fill the form exactly as a live run would,
    then stop before the final Submit click, so the first-run dry run really tests the form.
    """
    ext_page = None
    opened_new_tab = False
    original_url = page.url
    state = {"clicked": False}

    def done(result: ApplyResult, try_agent: bool = False) -> ApplyResult:
        # Nothing opened and nothing navigated: the engine may still try on the job page.
        if ext_page is page and page.url == original_url and not state["clicked"]:
            return result
        result.handoff = False
        if try_agent and not state["clicked"]:
            return _agent_on_form_page(form_answerer, ext_page, job, tailored, resume_path, live, result)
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

        try:
            check_page_safety(ext_page, "external")
        except CaptchaOrBlockError as exc:
            return ApplyResult(
                status="manual",
                notes=f"External site has CAPTCHA/anti-bot check ({exc.reason}): {ext_page.url}",
            )

        ext_page, extra_tab = _advance_past_redirect_or_landing(ext_page, job=job)
        if extra_tab:
            opened_new_tab = True

        try:
            check_page_safety(ext_page, "external")
        except CaptchaOrBlockError as exc:
            return ApplyResult(
                status="manual",
                notes=f"External site has CAPTCHA/anti-bot check ({exc.reason}): {ext_page.url}",
            )

        decline_cookie_banner(ext_page)
        body = _body_text_lower(ext_page)
        if _looks_like_login_page(ext_page):
            return ApplyResult(
                status="manual",
                notes=f"External site requires login/account creation: {ext_page.url}",
            )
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
            return ApplyResult(
                status="manual",
                notes=f"External site requires login/account creation: {ext_page.url}",
            )

        submitted, notes, missing_q = _fill_external_form(
            ext_page, job, tailored, form_answerer, resume_path, submit=live, state=state
        )
        if submitted:
            return ApplyResult(status="applied" if live else "dry_run_ok", notes=notes, handoff=False)
        blocked = any(t in notes.lower() for t in ("captcha", "requires login", "not verified"))
        return done(ApplyResult(status="manual", notes=notes, missing_question=missing_q), not blocked and not missing_q)

    except ManualRequiredError as exc:
        return done(ApplyResult(status="manual", notes=str(exc), missing_question=exc.question))
    except CaptchaOrBlockError as exc:
        return ApplyResult(status="manual", notes=f"External site has CAPTCHA/anti-bot check ({exc.reason})", handoff=False)
    except Exception as exc:
        logger.warning("External apply failed for %s: %s", job.get("url"), exc)
        if live and (state["clicked"] or action_may_have_landed(exc)):
            return ApplyResult(
                status="manual",
                handoff=False,
                notes="NOT verified: a click on the external site got no answer from the browser and may have gone "
                "through. Check your email or the site before applying again.",
            )
        return done(ApplyResult(status="manual", notes=f"External site error: {exc}"), ext_page is not None)
    finally:
        if opened_new_tab and ext_page is not None:
            try:
                ext_page.close()
            except Exception:
                pass
        elif ext_page is page and page.url != original_url:
            try:
                page.goto(original_url, wait_until="domcontentloaded")
            except Exception:
                pass
