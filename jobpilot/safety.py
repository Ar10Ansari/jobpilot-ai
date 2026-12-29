"""Safety checks: captcha/restriction detection, active hours, and random delays."""

from __future__ import annotations

import random
import re
import time
from datetime import datetime, timedelta, timezone, tzinfo
from datetime import time as dt_time
from typing import Any, NamedTuple
from urllib.parse import unquote_plus, urlparse
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from jobpilot.browse_bridge import BrowseFrame, BrowsePage, action_may_have_landed, js, js_function
from jobpilot.logger import get_logger

logger = get_logger("safety")


class CaptchaOrBlockError(RuntimeError):
    """Raised immediately when a captcha, human check, or account restriction is detected."""

    def __init__(self, platform: str, reason: str, url: str = "") -> None:
        self.platform = platform
        self.reason = reason
        self.url = url
        super().__init__(f"[{platform}] Safety stop triggered ({reason}) at {url}")


_URL_TRIGGERS = (
    "/checkpoint/challenge",
    "/checkpoint/lg/",
    "challenge-platform",
    "captcha",
    "arkose",
    "account-restricted",
    "/restricted",
)

_TEXT_TRIGGERS = (
    "verify you are human",
    "verify that you are human",
    "complete the security check",
    "quick security check",
    "let's do a quick security check",
    "are you a robot",
    "i am not a robot",
    "unusual activity",
    "unusual traffic from your",
    "detected unusual traffic",
    "your account has been restricted",
    "account is temporarily restricted",
    "account has been temporarily restricted",
    "we've restricted your account",
    "suspicious activity detected",
    "checking your browser before accessing",
    "just a moment...",
)

_CAPTCHA_SELECTORS = (
    'iframe[src*="captcha"]',
    'iframe[src*="recaptcha"]',
    'iframe[src*="hcaptcha"]',
    'iframe[src*="turnstile"]',
    'iframe[src*="challenges.cloudflare.com"]',
    'iframe[src*="arkoselabs"]',
    "#captcha-internal",
    ".g-recaptcha",
    ".h-captcha",
    ".cf-turnstile",
    ".frc-captcha",
    '[class^="geetest_"]',
    "altcha-widget",
    ".mtcaptcha",
    "#px-captcha",
)


# What each CAPTCHA element on the page is. A reCAPTCHA badge, a widget set to size=invisible and
# an iframe parked off screen ask nothing of anyone; a checkbox or an opened challenge does.
_CAPTCHA_SCAN_JS = """(selectors) => {
  const shown = el => {
    const r = el.getBoundingClientRect();
    if (r.width < 2 || r.height < 2) return false;
    if (r.bottom + window.scrollY <= 0 || r.right + window.scrollX <= 0) return false;
    if (window.getComputedStyle(el).visibility === 'hidden') return false;
    for (let p = el; p && p !== document.documentElement; p = p.parentElement) {
      const st = window.getComputedStyle(p);
      if (st.display === 'none' || Number(st.opacity) === 0) return false;
    }
    return true;
  };
  const passive = el => {
    const src = String(el.getAttribute('src') || '');
    if (/[?&#]size=invisible|frame=checkbox-invisible/i.test(src)) return true;
    // The challenge window is appended to the page on its own, never inside a badge.
    if (el.closest('.grecaptcha-badge, [data-size="invisible"]')) return true;
    if (el.querySelector && el.querySelector('.grecaptcha-badge')) return true;
    // An invisible reCAPTCHA is bound to the form's own Submit button.
    return ['BUTTON', 'INPUT', 'A'].includes(el.tagName);
  };
  const roots = [];
  const walk = r => { roots.push(r); r.querySelectorAll('*').forEach(e => {
    if (e.shadowRoot) walk(e.shadowRoot);
    if (e.tagName === 'IFRAME' && !/captcha|turnstile/i.test(e.src) && shown(e)) {
      try { if (e.contentDocument) walk(e.contentDocument); } catch (_) { /* another site's frame */ }
    }
  }); };
  walk(document);
  const all = sel => roots.flatMap(r => Array.from(r.querySelectorAll(sel)));
  const out = [];
  for (const sel of selectors) {
    for (const el of all(sel)) {
      if (passive(el) || !shown(el)) continue;
      const src = String(el.getAttribute('src') || '');
      const open = /\\/bframe|frame=challenge|arkoselabs|funcaptcha/i.test(src) || el.id === 'captcha-internal';
      out.push({ sel, kind: open ? 'challenge' : 'widget' });
    }
  }
  // A widget nobody listed yet: something named after a CAPTCHA that has a part to act on.
  const names = ['captcha', 'turnstile', 'geetest'];
  for (const el of all(names.flatMap(n => [`[class*="${n}" i]`, `[id*="${n}" i]`]).join(', '))) {
    if (/^(HTML|BODY|MAIN|FORM|TEXTAREA|LABEL)$/.test(el.tagName) || passive(el) || !shown(el)) continue;
    if (el.querySelector('input[type="email"], input[type="file"], input[type="tel"], select, [type="submit"]')) continue;
    const parts = 'iframe, canvas, img, button, [role="button"], [role="checkbox"], [role="slider"], input:not([type="hidden"])';
    if (Array.from(el.querySelectorAll(parts)).some(shown)) out.push({ sel: 'an element named after a CAPTCHA', kind: 'widget' });
  }
  // The widget itself may sit in a closed shadow root. Its answer field is in the page: still empty
  // beside a visible box without any text of its own, the check waits for a person.
  const answer = /^(cf-turnstile-response|g-recaptcha-response|h-captcha-response|frc-captcha-(solution|response)|altcha|.*captcha.*(response|token|solution))/i;
  const blank = e => {
    if (!e || /^(FORM|BODY|HTML|MAIN|INPUT|TEXTAREA|SELECT|BUTTON|IMG|HR|BR)$/.test(e.tagName) || passive(e) || !shown(e)) return false;
    const r = e.getBoundingClientRect();
    return r.width >= 100 && r.height >= 30 && !(e.innerText || '').trim()
      && !Array.from(e.querySelectorAll('input, select, textarea, button, img')).some(shown);
  };
  for (const el of all('input, textarea')) {
    if (!answer.test(el.getAttribute('name') || '') || String(el.value || '').trim()) continue;
    if (el.closest('.grecaptcha-badge, [data-size="invisible"]')) continue;
    const beside = way => {
      let e = el[way];
      while (e && (/^(SCRIPT|STYLE|TEMPLATE)$/.test(e.tagName) || e.type === 'hidden')) e = e[way];
      return e;
    };
    if ([el.parentElement, beside('previousElementSibling'), beside('nextElementSibling')].some(blank)) {
      out.push({ sel: `an unanswered ${el.getAttribute('name')}`, kind: 'widget' });
    }
  }
  return { captchas: out };
}"""

# The browser's own words for a tab that no longer exists.
_LOST_TAB_RE = re.compile(
    r"isn'?t a browse tab|no tab has the id|(?:page|tab|context|browser) has been closed|\btab\b.{0,40}\bis gone\b", re.I
)


def is_lost_tab_error(exc: object) -> bool:
    return bool(_LOST_TAB_RE.search(str(exc)))


def tab_is_gone(page: Any) -> bool:
    """True only when the browser says this tab no longer exists; a slow or blank page is not gone."""
    try:
        if page.is_closed() is True:
            return True
    except Exception:
        pass
    try:
        page.evaluate("() => 1")
    except Exception as exc:
        return is_lost_tab_error(exc)
    return False


def find_captcha(ctx: Any) -> tuple[str, str] | None:
    """(kind, selector) of the CAPTCHA shown on a page or in a frame, or None.

    kind is "challenge" (an opened puzzle) or "widget" (a checkbox waiting in a form).
    Badges and invisible or hidden ones are not reported. Nothing on the page is touched.
    """
    found: Any = None
    try:
        scan = ctx.evaluate(_CAPTCHA_SCAN_JS, list(_CAPTCHA_SELECTORS))
        found = scan.get("captchas") if isinstance(scan, dict) else None
    except Exception:
        pass
    if isinstance(found, list):
        found.sort(key=lambda item: item.get("kind") != "challenge")
        return (str(found[0]["kind"]), str(found[0]["sel"])) if found else None
    # The page could not be scanned: any visible CAPTCHA element counts, to be on the safe side.
    for selector in _CAPTCHA_SELECTORS:
        try:
            if ctx.locator(selector).first.is_visible(timeout=300) is True:
                return "widget", selector
        except Exception:
            continue
    return None


_TEXT_CAPTCHA_PHRASES = ("type below image text", "enter the characters", "enter captcha", "type the text shown")
# A small sum as the question of a box: "What is 3 + 4?", "3 x 4 =". Not "10+2 percentage" or "2020-24".
_SUM = r"\b\d{1,2}\s*(?:[+*\u00d7\u00f7\u2212\u2013x-]|plus|minus|times)\s*\d{1,2}\b"
_SUM_QUESTION = (
    r"(?:(?:what(?:'s|\u2019s| is)|solve|calculate|compute|how much is|answer)[\s:]*(?:the )?(?:sum|result|answer|value)?(?: of)?[\s:]*"
    r"|\b(?:captcha|human)\b[^\d]{0,30})"
    + _SUM + r"\s*(?:[=?:*)]|$)|" + _SUM + r"\s*=|^\W*" + _SUM + r"\s*\?"
)


def is_sum_check(label: str) -> bool:
    """The question of a box is a small sum, which only checks for a person."""
    return bool(re.search(_SUM_QUESTION, label or "", re.I))


# Checks drawn by the site itself: a small sum, a code from a picture, "I'm not a robot", "slide to verify".
_DRAWN_CAPTCHA_JS = r"""(sum) => {
  const roots = [];
  const walk = r => { roots.push(r); r.querySelectorAll('*').forEach(e => { if (e.shadowRoot) walk(e.shadowRoot); }); };
  walk(document);
  const all = sel => roots.flatMap(r => Array.from(r.querySelectorAll(sel)));
  const up = e => e.parentElement || (e.getRootNode().host || null);
  const typed = 'input:not([type=hidden]):not([type=submit]):not([type=button]):not([type=checkbox]):not([type=radio]):not([type=image]), textarea, select';
  const isSum = new RegExp(sum, 'i');
  const codeWord = /\b(security|verification|verify|captcha|validation|confirmation|access|human|image|picture)[ _-]?(check|code|text)\b|\b(enter|type)\b.{0,20}\b(code|characters?|letters|digits|numbers|text)\b/i;
  // A code that was sent to you is no picture code.
  const sentCode = /\b(we|code|otp|pin)\b.{0,30}\b(sent|e-?mailed|texted)\b|\bone[- ]time\b|\botp\b|\bcheck your (e-?mail|inbox|phone)\b|\b(e-?mail|sms) (verification )?code\b/i;
  const shown = e => { const r = e.getBoundingClientRect(); return r.width > 1 && r.height > 1 && getComputedStyle(e).visibility !== 'hidden'; };
  const asks = /\b(type|enter|write|copy)\b.{0,30}\b(characters?|letters|digits|numbers|code|text|word)\b.{0,30}\b(image|picture|shown|see)\b|\b(code|characters|letters|text) (shown |seen )?(in|from|on) the (image|picture)\b|\bcode shown in (the )?(image|picture)\b/i;
  for (const e of all('input')) {
    if (!shown(e) || /^(hidden|submit|button|checkbox|radio|file|image)$/.test(e.type)) continue;
    const parts = [e.placeholder, e.getAttribute('aria-label'), ...Array.from(e.labels || []).map(l => l.innerText)].map(s => s || '');
    const said = parts.join(' | ');
    if (asks.test(said)) return 'a code from a picture';
    // What stands around this box and no other, and a picture as large as a drawn code in it.
    let near = '', drawn = false;
    for (let p = up(e), i = 0; p && i < 4 && !/^(BODY|HTML)$/.test(p.tagName) && p.querySelectorAll(typed).length <= 1; p = up(p), i++) near = p.innerText || near;
    for (let p = up(e), i = 0; p && i < 3 && !drawn; p = up(p), i++) {
      // In a larger group only the picture right before or after the box or its label belongs to it.
      const alone = p.querySelectorAll(typed).length <= 1 && !/^(BODY|HTML)$/.test(p.tagName);
      const own = Array.from(e.labels || []).concat(e);
      const sides = own.flatMap(o => [o.previousElementSibling, o.nextElementSibling]).filter(Boolean);
      const pictures = (alone ? [p] : sides).flatMap(b => (b.matches('canvas, img, svg') ? [b] : []).concat(Array.from(b.querySelectorAll('canvas, img, svg'))));
      drawn = pictures.some(c => { const r = c.getBoundingClientRect(); return shown(c) && r.width >= 50 && r.width <= 400 && r.height >= 18 && r.height <= 160; });
    }
    const empty = !String(e.value || '').trim(), before = e.previousSibling ? String(e.previousSibling.textContent || '') : '';
    if (empty && [...parts, near.length < 120 ? near : '', before].some(s => isSum.test(s.trim()))) return 'a small sum';
    if (sentCode.test(said + ' ' + near) || e.autocomplete === 'one-time-code') continue;
    if (/kaptcha|securimage|verify_?code/i.test(e.name + ' ' + e.id)) return 'a code from a picture';
    if (empty && drawn && codeWord.test(`${said} | ${near.length < 200 ? near : ''} | ${before}`)) return 'a code from a picture';
  }
  const says = (e, sayings, most) => {
    for (let p = e, i = 0; p && i < 4; p = up(p), i++) {
      const text = `${p.innerText || ''} ${p.getAttribute('aria-label') || ''}`.trim();
      if (text.length > most) return false;
      if (shown(p) && sayings.test(text)) return true;
    }
    return false;
  };
  const human = /\bnot a (ro)?bot\b|\bi(['\u2019]| a)m (a )?human\b|\bverify (that )?(you are|you're) (a )?human\b/i;
  const slide = /\b(slide|drag|swipe)\b.{0,30}\b(to|into)\b.{0,30}\b(verify|unlock|puzzle|prove|human|confirm|right|place)\b|\bslid(e|er|ing) verification\b/i;
  for (const e of all('[role="slider"], input[type="range"], [draggable="true"], [class*="slide" i], [class*="slider" i], [class*="drag" i]')) {
    if (shown(e) && says(e, slide, 120)) return 'a slider to verify';
  }
  for (const e of all('[role="button"], button')) if (shown(e) && says(e, human, 60)) return "an 'I am not a robot' box";
  for (const e of all('[role="checkbox"], input[type="checkbox"]')) {
    if (e.checked || e.getAttribute('aria-checked') === 'true') continue;
    if (says(e, human, 160)) return "an 'I am not a robot' box";
  }
  return '';
}"""
_TEXT_CAPTCHA_SELECTORS = (
    'input[placeholder*="captcha" i]',
    'input[placeholder*="image text" i]',
    'input[name*="captcha" i]',
    'img[src*="captcha" i]',
    'img[src*="kaptcha" i]',
    'img[src*="securimage" i]',
)


def find_text_captcha(ctx: Any) -> str:
    """An "enter the characters in the picture" check on a page or in a frame, or ''. Nothing is touched."""
    try:
        body = str(ctx.locator("body").first.inner_text(timeout=2000) or "").lower()
    except Exception:
        body = ""
    for phrase in _TEXT_CAPTCHA_PHRASES:
        if phrase in body:
            return f"Image/text CAPTCHA detected ('{phrase}')"
    for selector in _TEXT_CAPTCHA_SELECTORS:
        try:
            if ctx.locator(selector).first.is_visible(timeout=200) is True:
                return f"Visible CAPTCHA element matched '{selector}'"
        except Exception:
            continue
    try:
        drawn = ctx.evaluate(_DRAWN_CAPTCHA_JS, _SUM_QUESTION)
    except Exception:
        drawn = ""
    return f"CAPTCHA detected: {drawn}" if isinstance(drawn, str) and drawn else ""


def captcha_to_solve(*contexts: Any) -> str:
    """The CAPTCHA only the user may solve before this form can be sent, or ''. Badges do not count."""
    for ctx in contexts:
        found = find_captcha(ctx)
        if found:
            return f"Visible captcha element matched '{found[1]}'"
    return next((reason for reason in map(find_text_captcha, contexts) if reason), "")


# --- which controls send a form ----------------------------------------------------------------

# What a clickable element is, and what the page around it shows. The label alone is not enough: a
# <button> without a type inside a form submits it whatever it says.
#   field    it is itself something to fill in (an option, a radio, a list), never a button
#   tool     a button that only serves one box (option list, date picker, upload, add row)
#   submits  the browser itself sends a form on this click
#   form     its <form>: "filled", "fields", "search", "none" (nothing to fill in) or "" (no form)
#   boxes    how many boxes of its own the page shows: not search, newsletter, login or cookies
#   filled   something was typed or attached in one of them
#   step     the page itself shows that more steps follow this one
#   text     everything it says, without its name attribute
CONTROL_FACTS_JS = r"""
const attr = (e, name) => (e.getAttribute(name) || '').trim();
const typeOf = e => attr(e, 'type').toLowerCase();
const shown = e => {
  const r = e.getBoundingClientRect();
  return r.width > 0 && r.height > 0 && window.getComputedStyle(e).visibility !== 'hidden';
};
const once = make => { let got; return () => got || (got = make()); };
const allRoots = once(() => {
  const found = [];
  const walk = r => { found.push(r); r.querySelectorAll('*').forEach(e => { if (e.shadowRoot) walk(e.shadowRoot); }); };
  walk(document);
  return found;
});
const deep = sel => allRoots().flatMap(r => Array.from(r.querySelectorAll(sel)));
const BUTTONS = 'button, [role="button"], input[type="submit"], input[type="button"], input[type="image"]';
const FIELD_ROLES = '[role="textbox"], [role="combobox"], [role="listbox"], [role="radio"], [role="checkbox"], [role="spinbutton"]';
const FIELDS = 'input, textarea, select, [contenteditable=""], [contenteditable="true"], ' + FIELD_ROLES;
const about = e => ['type', 'name', 'id', 'placeholder', 'aria-label'].map(n => attr(e, n)).join(' ');
// "search" as a word or camelCase part: "research_interests" is a question, not a search box.
const isSearch = e => /(^|[^a-z])(search|keyword)/i.test(about(e)) || /[a-z](Search|Keyword)/.test(about(e)) || !!e.closest('[role="search"]');
const isField = e => {
  if (e.tagName === 'INPUT' && /^(hidden|submit|image|button|reset)$/.test(typeOf(e))) return false;
  if (attr(e, 'role') === 'switch') return false;  // a setting ("Set alert"), not a question
  // The real input of a styled upload box, radio or checkbox is often invisible; what it sits in is not.
  return shown(e) || (/^(file|radio|checkbox)$/.test(typeOf(e)) && !!e.parentElement && shown(e.parentElement));
};
const isTick = e => /^(checkbox|radio)$/.test(typeOf(e)) || /^(checkbox|radio)$/.test(attr(e, 'role'));
const isStrong = e => e.tagName === 'TEXTAREA' || /^(file|email|tel)$/.test(typeOf(e));
const isText = e => e.tagName !== 'SELECT' && !isTick(e) && typeOf(e) !== 'file';
const hasValue = e => e.tagName !== 'SELECT' && !isTick(e) && !!String(e.value || (e.files && e.files.length) || '').trim();
const fieldsIn = box => Array.from(box.querySelectorAll(FIELDS)).filter(isField);
const areaOf = e => {  // its form, or the smallest box around it that also has a button
  const owner = e.form || e.closest('form');
  if (owner) return owner;
  let p = e.parentElement;
  for (let i = 0; p && i < 4; p = p.parentElement, i++) if (p.querySelector(BUTTONS)) return p;
  return e.parentElement || e;
};
const sayings = area => Array.from(area.querySelectorAll(BUTTONS + ', a')).map(b => `${b.innerText || b.value || ''}`.trim()).filter(Boolean);
const APPLYISH = /\b(apply|application|applic\w*|cv|resume|cover letter|candida\w*|interested)\b/i;
// A chat window, a "was this helpful" box or "send this job to a friend" is no application form.
const isAside = (e, area, all) => !all.some(f => typeOf(f) === 'file' || typeOf(f) === 'tel') && all.filter(isText).length <= 2
  && !(area.tagName !== 'BODY' && sayings(area).some(s => APPLYISH.test(s)))
  && !/\b(cover letter|resume|cv|candida\w*)\b/i.test(`${about(e)} ${area.innerText || ''}`)
  && ((/\b(refer|friend|colleague)\b/i.test(`${about(e)} ${area.innerText || ''}`))
    || (!all.some(f => typeOf(f) === 'email') && (/\b(chat|feedback|helpful|message us|ask us)\b/i.test(`${about(e)} ${area.innerText || ''}`)
      || (window !== window.parent && all.length === 1 && /\bmessage\b/i.test(about(e))))));
const isOwn = e => {
  if (!isField(e) || isSearch(e)) return false;
  const area = areaOf(e), all = fieldsIn(area), text = area.innerText || '';
  const typed = all.filter(isText);
  if (all.some(isSearch) && !all.some(isStrong) && (!isText(e) || /location|city|where|place/i.test(about(e)))) return false;
  const passwords = typed.filter(f => typeOf(f) === 'password').length;
  if (passwords && typed.length - passwords <= 1 && !all.some(f => typeOf(f) === 'file')) return false;
  if (isAside(e, area, all)) return false;
  // What a tick box says ("Subscribe to job alerts") does not make the form a newsletter.
  const ticks = all.filter(isTick).map(t => ((t.closest('label') || {}).innerText || '')).filter(Boolean);
  const rest = ticks.reduce((t, label) => t.replace(label, ' '), text);
  if (typed.length <= 1 && !all.some(f => f.tagName === 'TEXTAREA' || typeOf(f) === 'file')
    && /newsletter|subscribe|job alert/i.test(rest) && !APPLYISH.test(text)) return false;
  if (isTick(e)) {
    const banner = e.closest('[id*="cookie" i], [class*="cookie" i], [id*="onetrust" i]');
    if (banner && !/^(HTML|BODY|MAIN|FORM)$/.test(banner.tagName)) return false;
  }
  return isText(e) || typeOf(e) === 'file' || !!area.closest('form') || !e.closest('nav, header, footer');
};
const ownBoxes = once(() => deep(FIELDS).filter(isOwn));
const ownerOf = el => el.form || el.closest('form');
const isTool = el => {
  const says = `${el.innerText || el.value || ''} ${attr(el, 'aria-label')}`.replace(/\s+/g, ' ').trim();
  if (/^(listbox|grid|tree)$/.test(attr(el, 'aria-haspopup'))) return true;
  if (el.closest('[role="grid"], [role="listbox"], [class*="calendar" i], [class*="datepicker" i]')) return true;
  // Option buttons: a radio group, or a group where every button shows whether it is chosen.
  const group = !nativeSubmit(el) && el.closest('[role="radiogroup"], [role="group"], fieldset');
  const options = group ? Array.from(group.querySelectorAll(BUTTONS)) : [];
  if (options.length > 1 && (attr(group, 'role') === 'radiogroup'
    || options.every(b => attr(b, 'role') === 'radio' || b.hasAttribute('aria-pressed') || b.hasAttribute('aria-checked')))) return true;
  if (/^(yes|no)$/i.test(says) && el.parentElement && !/\b(submit|send|apply|applic\w*)\b/i.test(areaOf(el).innerText || '')) {
    const pair = Array.from(el.parentElement.querySelectorAll(BUTTONS)).map(b => (b.innerText || '').trim().toLowerCase());
    if (pair.length === 2 && pair.includes('yes') && pair.includes('no')) return true;
  }
  if (nativeSubmit(el)) return false;
  if (/^\W*apply (all |these )?filters?\W*$/i.test(says)) return true;
  if (/^[^a-z]*(add)?( another| more)?( (a|an|another|more))?( (education|experience|job|role|position|row|file|skill|link|url|language|reference|certificat\w*|project|entry|item|school|degree|document|attachment|cv|resume))?[^a-z]*$/i.test(says)
    && /^\W*add\b|^\W*\+\W*$/i.test(says)) return true;
  // Once a file is attached, "Upload" may be what sends it.
  return !ownBoxes().some(b => b.files && b.files.length)
    && /^\W*(upload|attach|choose|select|browse|replace)( (a|your|the|my))?( (file|files|cv|resume|r\u00e9sum\u00e9|document|photo|cover letter))?( file)?\W*$/i.test(says);
};
const nativeSubmit = el => (el.tagName === 'BUTTON' && (typeOf(el) === 'submit' || (!!el.form && !/^(button|reset)$/.test(typeOf(el)))))
  || (el.tagName === 'INPUT' && /^(submit|image)$/.test(typeOf(el)));
const moreSteps = el => {
  // A count is read from the form itself or from a step bar, never from a CV preview or a job list.
  const owner = ownerOf(el), scope = el.closest('[role="dialog"], dialog') || owner || document;
  const inBar = '[class*="step" i], [class*="wizard" i], [class*="progress" i]';
  const bars = deep('[role="progressbar"], progress').filter(shown);
  const text = [(scope === document ? document.body : scope).innerText || '', ...deep(inBar).filter(shown).map(b => b.innerText || ''),
    ...bars.map(b => `${attr(b, 'aria-label')} ${attr(b, 'aria-valuetext')}`)].join('\n');
  const counts = new Map();
  for (const re of [/\b(?:step|section|part|stage)\s*:?\s*(\d{1,2})\s*(?:of|\/|out of)\s*(\d{1,2})\b/gi, /\b(\d{1,2})\s*(?:of|\/)\s*(\d{1,2})\s+steps?\b/gi]) {
    for (const m of text.matchAll(re)) counts.set(`${+m[1]}/${+m[2]}`, +m[1] < +m[2]);
  }
  // "Step 1 of 3" and "Step 2 of 3" on one page describe something (the hiring process), not this form.
  if (counts.size) return counts.size === 1 && Array.from(counts.values())[0];
  // The signs below are weaker: they never make the only button of a form a step when it submits the form.
  const others = Array.from(scope.querySelectorAll(BUTTONS))
    .filter(b => b !== el && shown(b) && !b.closest('nav, header, footer') && !isTool(b));
  if (!others.length && nativeSubmit(el)) return false;
  const now = deep('[aria-current="step"]').concat(deep(inBar).flatMap(b => Array.from(b.querySelectorAll('.active, .current'))));
  const hiring = /interview|offer|assess|screening|onboard|hired|decision/i;
  if (now.some(e => {
    const next = e.nextElementSibling;
    return shown(e) && next && shown(next) && (next.innerText || '').trim() && !hiring.test((e.parentElement || e).innerText || '');
  })) return true;
  if (!others.length) return false;
  if (bars.some(b => /step|application|form/i.test(attr(b, 'aria-label'))
    && Number(attr(b, 'aria-valuenow') || b.value || 0) < Number(attr(b, 'aria-valuemax') || b.max || 100))) return true;
  const section = e => e.closest('section, fieldset, details, [class*="section" i]');
  return ownBoxes().some(b => !isTick(b) && !String(b.value || '').trim() && ownerOf(b) === owner && section(b) && section(b) !== section(el)
    && !!(el.compareDocumentPosition(b) & Node.DOCUMENT_POSITION_FOLLOWING));
};
const controlFacts = el => {
  const tag = el.tagName, type = typeOf(el), role = attr(el, 'role').toLowerCase();
  const button = tag === 'BUTTON' || role === 'button' || (tag === 'INPUT' && /^(submit|image|button|reset)$/.test(type));
  if (/^(combobox|listbox|textbox|radio|checkbox|switch|option|menuitemradio|menuitemcheckbox|spinbutton)$/.test(role)
    || (!button && (/^(INPUT|TEXTAREA|SELECT|OPTION|LABEL)$/.test(tag) || /^LYTE-(DROP|MENU)/.test(tag)
      || /select__(option|control)/.test(attr(el, 'class'))))) return { field: true };
  const owner = ownerOf(el), submits = nativeSubmit(el);
  let form = '';
  if (owner) {
    const all = fieldsIn(owner), own = all.filter(e => !isSearch(e));
    form = own.some(hasValue) ? 'filled' : own.length ? 'fields' : all.length ? 'search' : 'none';
  }
  const said = [el.innerText, tag === 'INPUT' ? el.value : '', attr(el, 'aria-label'), attr(el, 'title'), attr(el, 'alt')];
  const text = Array.from(new Set(said.map(s => String(s || '').trim()).filter(Boolean))).join(' | ').slice(0, 200);
  const href = tag === 'A' ? attr(el, 'href') : '';
  const link = !!href && !/^(#|javascript:|mailto:|tel:)/i.test(href)
    && String(el.href).split('#')[0] !== location.href.split('#')[0];
  return { submits, form, link, text, tool: isTool(el), boxes: ownBoxes().length, filled: ownBoxes().some(hasValue), step: moreSteps(el) };
};"""

_CONTROL_JS = f"""el => {{
  {CONTROL_FACTS_JS}
  return {{ tag: el.tagName.toLowerCase(), type: (el.getAttribute('type') || el.getAttribute('role') || '').toLowerCase(),
    ...controlFacts(el) }};
}}"""
_OWN_BOXES_JS = f"""() => {{
  {CONTROL_FACTS_JS}
  return ownBoxes().length;
}}"""
# What tells one state of a page from the next: its boxes and what is in them, or else its text.
_PAGE_STATE_JS = f"""() => {{
  {CONTROL_FACTS_JS}
  const boxes = ownBoxes().map(b => about(b) + '=' + (isTick(b) ? b.checked : b.files ? b.files.length : b.value || ''));
  const text = document.body ? document.body.innerText : '';
  const step = (text.match(/\\b(step|section|part|stage)\\s*:?\\s*\\d+/i) || [''])[0];
  return location.href.split('#')[0] + '|' + (boxes.length ? boxes.join('|') + '|' + step : text);
}}"""

# Words that send a form, in the languages application systems offer. Longer words may follow the
# stem ("Bewerbung absenden", "Enviar candidatura").
_COMMIT_RE = re.compile(
    r"\b(?:submit|send|finish|finali[sz]e|complete|confirm|done|hand in|"
    r"absenden|abschicken|senden|einreichen|\u00fcbermitteln|abschlie\u00dfen|fertigstellen|best\u00e4tigen|"
    r"envoyer|soumettre|valider|terminer|confirmer|transmettre|"
    r"enviar|presentar|finalizar|confirmar|submeter|concluir|"
    r"invia|inviare|inoltra|conferma|"
    r"verzenden|versturen|verstuur|indienen|bevestigen|afronden|"
    r"indsend|send ind|skicka|l\u00e4mna in|send inn|bekr\u00e6ft|bekr\u00e4fta|bekreft|"
    r"wy\u015blij|z\u0142\u00f3\u017c|odeslat|g\u00f6nder|tamamla|"
    r"\u043e\u0442\u043f\u0440\u0430\u0432\u0438\u0442\u044c|\u043f\u043e\u0434\u0430\u0442\u044c)\b"
    # Scripts where word borders are not marked, or where a vowel sign is no letter to \b.
    r"|\u0938\u092c\u092e\u093f\u091f|\u091c\u092e\u093e \u0915\u0930|\u092d\u0947\u091c"
    r"|\u9001\u4fe1|\u63d0\u51fa|\u63d0\u4ea4"
    r"|\u53d1\u9001|\u78ba\u5b9a|\u786e\u5b9a|\uc81c\ucd9c|\ubcf4\ub0b4\uae30|\u0625\u0631\u0633\u0627\u0644",
    re.I,
)
# Words that open a form on a job page and send it on a form page.
_APPLY_RE = re.compile(
    r"\b(?:apply|i(?:'|\u2019)?m interested|i am interested|bewerben|postuler|candidater|"
    r"postular(?:me)?|aplicar|inscribirme|"
    r"candidatar(?:-se|-me)?|candidati|candidarsi|solliciteren|ans\u00f8g|ans\u00f6k|s\u00f8k|aplikuj|ba\u015fvur|"
    r"\u043e\u0442\u043a\u043b\u0438\u043a\u043d\u0443\u0442\u044c\u0441\u044f)\b"
    r"|\u0906\u0935\u0947\u0926\u0928|\u5fdc\u52df|\u7533\u8bf7|\u7533\u8acb|\u6295\u9012|\uc9c0\uc6d0\ud558\uae30",
    re.I,
)
_SEND_APPLICATION_RE = re.compile(r"\b(?:send|submit) (?:(?:my|your|the|this) )?(?:job )?application\b", re.I)
_APPLY_FILTERS_RE = re.compile(r"\bapply (?:all |these )?filters?\b", re.I)
# Steps inside a form. The label alone proves nothing: the page must also show that more steps follow.
_STEP_RE = re.compile(
    r"^\W*(?:next|continue|proceed|save(?!.*applic)|back|previous|prev|go back|skip|review|preview|"
    r"weiter|n\u00e4chste[rs]?|zur\u00fcck|speichern|abbrechen|suivant|continuer|retour|pr\u00e9c\u00e9dent|"
    r"enregistrer|annuler|"
    r"siguiente|continuar|atr\u00e1s|volver|guardar|cancelar|pr\u00f3ximo|avan\u00e7ar|voltar|salvar|"
    r"avanti|continua|indietro|salva|annulla|volgende|doorgaan|terug|opslaan|annuleren|"
    r"n\u00e6ste|forts\u00e6t|tilbage|n\u00e4sta|forts\u00e4tt|tillbaka|neste|fortsett|"
    r"dalej|wstecz|zapisz|devam|ileri|geri|"
    r"\u0434\u0430\u043b\u0435\u0435|\u043d\u0430\u0437\u0430\u0434)\b"
    r"|^\W*(?:\u0906\u0917\u0947|\u0905\u0917\u0932\u093e|\u6b21\u3078|\u623b\u308b"
    r"|\u4e0b\u4e00\u6b65|\u4e0a\u4e00\u6b65|\u4fdd\u5b58|\ub2e4\uc74c|\uc774\uc804)",
    re.I,
)


def read_control(element: Any) -> dict[str, Any]:
    """What a located element is (see CONTROL_FACTS_JS); {} when the page does not say."""
    try:
        facts = element.evaluate(_CONTROL_JS)
    except Exception:
        return {}
    return facts if isinstance(facts, dict) else {}


def control_sends_form(control: dict[str, Any], *, has_fields: bool = False, filled: bool = False) -> bool:
    """Whether a click on this control may send an application.

    Where there is a form to fill, every control is taken for its final button except a link to
    another address, a control of one box, and a step while the page shows that more steps follow.

    has_fields: a frame of the page has boxes to fill in. filled: something was filled in on the way here.
    """
    if control.get("field"):
        return False
    text = str(control.get("text") or f"{control.get('label') or ''} | {control.get('value') or ''}")
    if _SEND_APPLICATION_RE.search(text):
        return True
    filled = filled or control.get("filled") is True or control.get("form") == "filled"
    if control.get("link"):
        in_form = filled or control.get("form") == "fields"
        return in_form and bool(_COMMIT_RE.search(text) or _APPLY_RE.search(text))
    if control.get("form") == "search":
        return False
    if not (has_fields or filled or control.get("boxes") or control.get("form") == "fields"):
        return False  # nothing to send here: on a job page, Apply opens the form
    if _COMMIT_RE.search(text) or _APPLY_RE.search(text) and not _APPLY_FILTERS_RE.search(text):
        return True
    if any(_STEP_RE.search(part.strip()) for part in re.split(r"[|\n\r]+", text)):
        return control.get("step") is not True
    return control.get("tool") is not True


_CAPTCHA_FRAME_RE = re.compile(r"captcha|challenges\.cloudflare|turnstile|arkoselabs|geetest", re.I)


def page_and_frames(page: Any) -> list[Any]:
    """The page and its iframes: many application forms live in one."""
    try:
        frames = getattr(page, "frames", None)
    except Exception:  # listing the frames asks the browser, which may not answer
        frames = None
    return [page] + ([f for f in frames if f is not page] if isinstance(frames, (list, tuple)) else [])


def _frame_shows(frame: Any) -> bool:
    try:
        return frame.frame_element().is_visible() is not False
    except Exception:  # not every driver can say; then it counts
        return True


def shows_a_form(page: Any) -> bool:
    """The page or a visible frame has a box of its own to fill in. A page that cannot be read counts as one."""
    main = getattr(page, "main_frame", None)
    for ctx in page_and_frames(page):
        if ctx is main or (ctx is not page and _CAPTCHA_FRAME_RE.search(str(getattr(ctx, "url", "") or ""))):
            continue
        try:
            boxes = ctx.evaluate(_OWN_BOXES_JS)
            if isinstance(boxes, int) and boxes > 0 and (ctx is page or _frame_shows(ctx)):
                return True
        except Exception as exc:
            logger.debug("The boxes of a page could not be read: %s", exc)
            if ctx is page:
                return True
    return False


def click_sends(page: Any, element: Any, filled: bool = False) -> bool:
    """Whether a click on a located element may send an application, judged from the page as it is now."""
    return control_sends_form(read_control(element), has_fields=shows_a_form(page), filled=filled)


# --- the send lock -----------------------------------------------------------------------------

# Requests to these measure visits; none of them takes applications.
_ANALYTICS = (
    r"(^|\.)(google-analytics|googletagmanager|doubleclick|analytics\.google|clarity|hotjar|segment|mixpanel|amplitude|sentry|"
    r"datadoghq|browser-intake-[a-z0-9-]+|newrelic|nr-data|fullstory|heap|heapanalytics|bugsnag|posthog|matomo|facebook|"
    r"bat\.bing)\.(com|net|io|ms|eu)$"
)
# Runs in the page's own world. While it is on, nothing can leave the page: no form, no POST and no
# address that carries what was typed. It also covers same-site frames and the windows the page opens.
# mode "step": as said. "field": the saving of one answer may go out, so a request passes with at most
# one typed value in it; forms never do. "file": the CV of an approved application is chosen, so
# requests may go out; forms and new pages never do.
#   ups      requests other than GET let out in mode "file"
#   slipped  requests that went out past the guard (see slipped())
#   sends    what was tried and looks like an application      quiet  held back, may be ordinary loading
#   foreign  visible frames of other sites, which need a lock of their own
_LOCK_JS = r"""(opts) => {
  const KEY = '__jpSendLock';
  const norm = s => String(s).toLowerCase().replace(/\s+/g, ' ').trim();
  const S = window[KEY] || { words: new Set(), wins: new Set(), kids: [] };
  Object.assign(S, { on: true, block: opts.block, mode: opts.mode, sends: [], quiet: 0, ups: 0, id: opts.id });
  S.seen = S.seen || new Set();
  S.min = S.mode === 'file' ? Infinity : S.mode === 'field' ? 2 : 1;
  opts.typed.forEach(t => S.words.add(t));
  const tag = o => Object.prototype.toString.call(o).slice(8, -1);
  const collect = w => {
    const walk = root => root.querySelectorAll('*').forEach(e => {
      if (e.shadowRoot) walk(e.shadowRoot);
      const text = e.tagName === 'TEXTAREA' || e.isContentEditable
        || (e.tagName === 'INPUT' && !/^(hidden|submit|button|image|reset|checkbox|radio|file|search|password)$/.test(e.type));
      if (!text || /search|keyword|csrf|token/i.test(`${e.name || ''} ${e.id || ''}`) || e.name === 'q') return;
      const value = norm(e.isContentEditable ? e.innerText : e.value);
      if (value.length > 2 && value.length < 5000) S.words.add(value);
    });
    try { walk(w.document); } catch (_) { /* another site's frame */ }
  };
  const hits = raw => {
    S.wins.forEach(collect);
    const forms = [norm(raw)];
    try { forms.push(norm(decodeURIComponent(String(raw).replace(/\+/g, ' ')))); } catch (_) { /* not encoded */ }
    forms.push(norm(String(raw).replace(/\\n/g, ' ').replace(/\\u([0-9a-f]{4})/gi, (_, c) => String.fromCharCode(parseInt(c, 16))).replace(/\\(.)/g, '$1')));
    // The longest first, each cut out once found: "asha" within "asha@example.com" is no second value.
    const words = Array.from(S.words).sort((a, b) => b.length - a.length);
    return Math.max(...forms.map(f => words.filter(word => f.includes(word) && ((f = f.split(word).join('\n')), true)).length));
  };
  const ANALYTICS = new RegExp(opts.analytics, 'i');
  // The text of a body, or null when it cannot be read here: then it may hold the application.
  const read = b => {
    if (b === null || b === undefined) return '';
    const kind = tag(b);
    if (kind === 'String' || kind === 'URLSearchParams') return String(b);
    if (kind === 'FormData') {
      const parts = [];
      for (const [k, v] of b.entries()) { if (typeof v !== 'string') { if (v.size) return null; } else parts.push(`${k}=${v}`); }
      return parts.join('&');
    }
    try {
      if (kind === 'ArrayBuffer' || ArrayBuffer.isView(b)) return new TextDecoder().decode(b);
      if (kind === 'Blob') {
        const url = URL.createObjectURL(b), x = new XMLHttpRequest();
        S.pass = true;
        try { x.open('GET', url, false); x.send(); } finally { S.pass = false; URL.revokeObjectURL(url); }
        return x.responseText;
      }
    } catch (_) { /* unreadable */ }
    return null;
  };
  const plain = (w, url) => { try { return new URL(url, w.location.href).href.split('#')[0]; } catch (_) { return String(url); } };
  const host = (w, url) => { try { return new URL(url, w.location.href).hostname; } catch (_) { return ''; } };
  // 0: let it go. 1: hold it back. 2: it tried to send.
  const judge = (w, method, url, body, how) => {
    if (!S.pass) S.seen.add(plain(w, url));
    if (!S.on || S.pass) return 0;
    let verdict;
    if (/^(GET|HEAD)$/i.test(method)) {
      if (ANALYTICS.test(host(w, url))) return 0;
      verdict = hits(url) >= S.min ? 2 : 0;
    } else if (S.mode === 'file') { verdict = 0; if (!ANALYTICS.test(host(w, url))) S.ups++; }
    else if (S.mode !== 'step') {
      const text = read(body);
      verdict = text === null || hits(`${url} ${text}`) >= S.min ? 2 : 0;
    } else if (ANALYTICS.test(host(w, url))) verdict = 1;
    else {
      const text = read(body);
      verdict = text === null || hits(`${url} ${text}`) ? 2 : 1;
      if (verdict === 1 && !/^(beacon|socket)$/.test(how)) S.quiet++;
    }
    if (verdict === 2) S.sends.push(how);
    return S.block ? verdict : 0;
  };
  const stop = () => new DOMException('The network is not available', 'NetworkError');
  // Page code that kept its own fetch or send from before the guard goes past it, and so do pictures
  // written into the page as text. The browser lists what was requested, also those.
  S.logs = S.logs || new Map();
  const watch = w => {
    if (S.logs.has(w)) return;
    const log = { got: [], from: 0, old: false, known: new Set(w.performance.getEntriesByType('resource').map(e => e.name.split(/[?#]/)[0])) };
    log.look = new w.PerformanceObserver(list => log.got.push(...list.getEntries()));
    log.look.observe({ type: 'resource', buffered: false });
    S.logs.set(w, log);
  };
  const take = log => { log.got.push(...log.look.takeRecords()); const got = log.got; log.got = []; return got; };
  S.slipped = () => {
    let count = 0;
    S.logs.forEach((log, w) => {
      for (const e of take(log)) {
        const name = e.name.split('#')[0], path = name.split('?')[0];
        if (e.startTime >= log.from && !S.seen.has(name) && !/^(blob|data):/.test(name) && !ANALYTICS.test(host(w, name))) {
          // The list does not say GET or POST: an unknown call that was not made before counts as sending.
          const call = S.mode !== 'field' && log.old && !log.known.has(path) && /^(fetch|xmlhttprequest|beacon)$/.test(e.initiatorType)
            && !/\.(js|mjs|css|json|png|jpe?g|gif|svg|webp|ico|woff2?|ttf|wasm)$/i.test(path);
          if (call || hits(name) >= S.min) count++;
        }
        log.known.add(path);
      }
    });
    return count;
  };
  const guard = w => {
    S.wins.add(w);
    collect(w);
    try { watch(w); } catch (_) { /* no such list here */ }
    if (w[KEY]) return;
    Object.defineProperty(w, KEY, { value: S, enumerable: false });
    const wrap = (holder, name, make) => { if (holder && holder[name]) holder[name] = make(holder[name]); };
    wrap(w, 'fetch', real => function (input, init) {
      const asked = input && typeof input === 'object' && 'url' in input;
      const method = (init && init.method) || (asked && input.method) || 'GET';
      const body = init && init.body !== undefined ? init.body : asked && input.body ? {} : null;
      const verdict = judge(w, method, asked ? input.url : String(input), body, 'fetch');
      if (verdict === 2) throw stop();  // thrown at once, so the page does not go on as if it was sent
      return verdict ? Promise.reject(new w.TypeError('Failed to fetch')) : real.apply(this, arguments);
    });
    const X = w.XMLHttpRequest.prototype, asked = new WeakMap();
    wrap(X, 'open', real => function (method, url) { asked.set(this, [method, url]); return real.apply(this, arguments); });
    wrap(X, 'send', real => function (body) {
      const [method, url] = asked.get(this) || ['GET', ''];
      const verdict = judge(w, method, String(url), body, 'request');
      if (verdict === 2) throw stop();
      if (!verdict) return real.apply(this, arguments);
      setTimeout(() => ['error', 'loadend'].forEach(n => this.dispatchEvent(new w.ProgressEvent(n))), 0);
    });
    wrap(w.Navigator.prototype, 'sendBeacon', real => function (url, body) {
      const verdict = judge(w, 'POST', String(url), body, 'beacon');
      if (verdict === 2) throw stop();
      return verdict ? true : real.apply(this, arguments);
    });
    wrap(w.WebSocket && w.WebSocket.prototype, 'send', real => function (body) {
      const verdict = judge(w, 'SOCKET', this.url, body, 'socket');
      if (verdict === 2) throw stop();
      if (!verdict) return real.apply(this, arguments);
    });
    // The addresses that are requested as soon as they are set: pictures, scripts, frames and style sheets.
    const loads = { HTMLImageElement: ['src', 'srcset'], HTMLScriptElement: ['src'], HTMLIFrameElement: ['src'], HTMLLinkElement: ['href'] };
    for (const [name, props] of Object.entries(loads)) for (const prop of props) {
      const real = Object.getOwnPropertyDescriptor(w[name].prototype, prop);
      Object.defineProperty(w[name].prototype, prop, { ...real, set(url) { if (judge(w, 'GET', String(url), null, 'address')) throw stop(); real.set.call(this, url); } });
    }
    wrap(w.Element.prototype, 'setAttribute', real => function (name, value) {
      if (/^(IMG|SCRIPT|IFRAME|LINK)$/.test(this.tagName) && /^(src|srcset|href)$/i.test(name) && judge(w, 'GET', String(value), null, 'address')) throw stop();
      return real.apply(this, arguments);
    });
    // A form without anything typed in it that only opens an address is a link.
    const formJudge = (form, by) => {
      if (!S.on) return 0;
      const method = (by && by.getAttribute('formmethod')) || form.getAttribute('method') || 'get';
      if (/^dialog$/i.test(method)) return 0;
      let data;
      try { data = new w.FormData(form); } catch (_) { data = {}; }
      const text = read(data);
      const sends = S.mode !== 'step' || !/^get$/i.test(method) || text === null || hits(text) > 0;
      if (sends) S.sends.push('form');
      return sends && S.block ? 2 : 0;
    };
    wrap(w.HTMLFormElement.prototype, 'submit', real => function () {
      if (formJudge(this)) throw stop();
      return real.apply(this, arguments);
    });
    w.addEventListener('submit', ev => {
      const form = ev.target;
      if (!S.on || !ev.cancelable || !form || form.tagName !== 'FORM') return;
      if (S.mode !== 'step' && S.block) {  // a choice never sends the form, whoever would do it
        S.sends.push('form');
        ev.preventDefault();
        ev.stopImmediatePropagation();
        return;
      }
      // The browser never sends it. Whether it would have is known once the page's own code has run.
      const before = S.sends.length, inline = form.onsubmit, by = ev.submitter;
      let own = false;
      if (S.block) ev.preventDefault();
      Object.defineProperty(ev, 'preventDefault', { value: () => { own = true; w.Event.prototype.preventDefault.call(ev); } });
      Object.defineProperty(ev, 'defaultPrevented', { get: () => own });
      if (inline) form.onsubmit = function (e) { const r = inline.call(this, e); if (r === false) own = true; return r; };
      setTimeout(() => {
        if (inline) form.onsubmit = inline;
        if (own || S.sends.length > before) return;
        if (!formJudge(form, by) && S.block) { S.pass = true; try { HTMLFormElement.prototype.submit.call(form); } finally { S.pass = false; } }
      }, 0);
    }, true);
    wrap(w, 'open', real => function (url) {
      if (url && judge(w, 'GET', String(url), null, 'window')) throw stop();
      const opened = real.apply(this, arguments);
      if (opened) S.kids.push(opened);
      return opened;
    });
    w.addEventListener('click', ev => {
      const link = ev.target && ev.target.closest && ev.target.closest('a[href]');
      if (S.on && link && /^https?:/i.test(link.href) && judge(w, 'GET', link.href, null, 'link')) ev.preventDefault();
    }, true);
    w.addEventListener('click', ev => { if (S.on && S.block && S.sends.length) ev.preventDefault(); });
    if (w.navigation) w.navigation.addEventListener('navigate', ev => {
      if (!S.on || S.pass || ev.hashChange) return;
      if (ev.formData) S.sends.push('form');
      const leaves = S.mode === 'file' && w === w.parent && !ev.destination.sameDocument;
      if (leaves) S.sends.push('address');
      const send = ev.formData || S.sends.length || judge(w, 'GET', ev.destination.url, null, 'address');
      if (S.block && send && ev.cancelable && !(ev.destination.sameDocument && !ev.formData)) ev.preventDefault();
    });
    w.document.addEventListener('load', scan, true);
  };
  const within = w => {
    try { guard(w); } catch (_) { return; }
    for (let i = 0; i < w.frames.length; i++) within(w.frames[i]);
  };
  const scan = () => { if (S.on) { within(window); S.kids.forEach(within); } };
  scan();
  // Only what is requested from now on counts. A frame that comes later is judged by its addresses alone:
  // what it loads for itself is not known here.
  S.logs.forEach((log, w) => { try { take(log).forEach(e => log.known.add(e.name.split(/[?#]/)[0])); log.old = true; log.from = w.performance.now(); } catch (_) { /* gone */ } });
  clearInterval(S.timer);
  S.timer = setInterval(scan, 20);
  let foreign = 0;
  document.querySelectorAll('iframe').forEach(f => {
    f.removeAttribute('data-jp-lock');
    let same = false;
    try { same = !!f.contentWindow.document; } catch (_) { /* another site's */ }
    const r = f.getBoundingClientRect();
    if (!same && r.width > 1 && r.height > 1 && !/captcha|turnstile|challenges\.cloudflare|arkoselabs/i.test(f.src)) f.setAttribute('data-jp-lock', foreign++);
  });
  return { ok: window[KEY] === S && !!window.navigation, foreign, typed: Array.from(S.words) };
}"""
_LOCK_READ_JS = """() => {
  const S = window.__jpSendLock;
  let slipped = 0;
  try { slipped = S && S.slipped ? S.slipped() : 0; } catch (_) { /* a frame is gone */ }
  return { id: S ? S.id : '', sends: S ? S.sends.length : 0, quiet: S ? S.quiet : 0, ups: S ? S.ups : 0, slipped, typed: S ? Array.from(S.words) : [] };
}"""
_LOCK_OFF_JS = "() => { const S = window.__jpSendLock; if (S) { S.on = false; clearInterval(S.timer); } return true; }"
# Which boxes there are, not what is in them: a new step has others.
_BOXES_JS = f"""() => {{
  {CONTROL_FACTS_JS}
  const boxes = ownBoxes().filter(shown).map(about);
  const step = ((document.body ? document.body.innerText : '').match(/\\b(step|section|part|stage)\\s*:?\\s*\\d+/i) || [''])[0];
  return boxes.length ? boxes.join('|') + '|' + step : '';
}}"""
# The form a button or box belongs to, marked so that it is known again afterwards.
_MARK_JS = """el => {
  const form = el.form || el.closest('form, dialog, [role="dialog"]');
  (form || document.body).setAttribute('data-jp-in', '%s');
  return form ? 'form' : 'page';
}"""
_CHOSEN_JS = "el => ['input', 'change'].forEach(name => el.dispatchEvent(new Event(name, { bubbles: true })))"
_FILE_BOX_JS = f"""() => {{
  {CONTROL_FACTS_JS}
  return deep('input[type="file"]').length > 0;
}}"""
# What the buttons say that could send or continue a form, also those that are still disabled.
_FORM_BUTTONS_JS = f"""() => {{
  {CONTROL_FACTS_JS}
  return deep(BUTTONS + ', a').filter(b => shown(b) && !b.closest('nav, header') && !isTool(b))
    .filter(b => b.tagName !== 'A' || !/^https?:/i.test(attr(b, 'href')))
    .map(b => `${{nativeSubmit(b) ? 'submit' : ''}} | ${{b.innerText || b.value || attr(b, 'aria-label')}}`.replace(/\\s+/g, ' ').trim());
}}"""
_ONLY_FILES_JS = f"""() => {{
  {CONTROL_FACTS_JS}
  return ownBoxes().every(b => typeOf(b) === 'file');
}}"""
_EMPTY_BOX_JS = f"""() => {{
  {CONTROL_FACTS_JS}
  return ownBoxes().some(b => isText(b) && !String(b.value || b.innerText || '').trim());
}}"""
# Words of a button that has another purpose than this form.
_OTHER_BUTTON_RE = re.compile(r"\|\W*(?:back|previous|cancel|save (?:this )?job)\b|\bmessage\b|\bchat\b|\b(?:with|via) (?:linkedin|indeed|google|xing)\b", re.I)
LOCK_SECONDS = 2.2  # a page may send a moment after the click
_FIELD_SECONDS = 0.3


def _page_of(ctx: Any) -> Any:
    if isinstance(ctx, BrowseFrame):
        return ctx._page
    if isinstance(ctx, BrowsePage) or hasattr(ctx, "main_frame"):
        return ctx
    return getattr(ctx, "page", None) or ctx


def _pause(page: Any, seconds: float) -> None:
    try:
        page.wait_for_timeout(int(seconds * 1000))
    except Exception:  # the tab moved on; the time still has to pass
        time.sleep(seconds)


def box_names(page: Any) -> tuple[str, ...]:
    """The boxes to fill in, page and frames; empty when there are none."""
    found = []
    for ctx in page_and_frames(page):
        try:
            names = ctx.evaluate(_BOXES_JS)
        except Exception:
            continue
        if isinstance(names, str) and names and names not in found:
            found.append(names)
    return tuple(found)


class SendLock:
    """Keeps a page from sending anything, however its buttons look.

    Two layers: a guard in the page itself (all there is in the browse bridge, which cannot hold back
    requests), and in a Playwright browser also a route that sees every request of every tab.

    What the guard alone cannot hold back: a request by page code that kept its own fetch, send or
    sendBeacon from before the guard was set, or that writes an address into the page as HTML or CSS.
    Those are found afterwards in the browser's list of requests and reported as "slipped", so the job
    ends as NOT verified. Not even seen are: a request made or answered after the watch ended, one just
    before the page is left or made by the page that comes next, one by a worker, and an address with the
    typed values in coded form. There the first lock, the words and the place of the button, is the only one.
    """

    def __init__(self) -> None:
        self.typed: set[str] = set()  # what was typed so far, also on earlier pages
        self._ids = 0
        self._routed: Any = None
        self._sends = self._quiet = 0
        self.ups = 0  # uploads let out while a CV was chosen
        self.slipped = 0  # requests that went past the guard, as the last read() found them

    @staticmethod
    def _run(page: Any, code: str, arg: Any = None, frame: int | None = None) -> Any:
        """Run code in the page's own world; browse reads pages from a world of its own."""
        if not isinstance(page, BrowsePage):
            return page.evaluate(code, arg)
        if frame is None:
            return page._run(f"return await page.evaluate({js_function(code)}, {js(arg)}, false);")
        call = f"() => ({js_function(code)})({js(arg)})"
        where = js(f'iframe[data-jp-lock="{frame}"]')
        return page._run(f"return (await browse.eval({{expression: {js(call)}, world: 'main', frame: {where}}})).value;")

    def _everywhere(self, page: Any, code: str, arg: Any, foreign: int) -> list[Any]:
        got = [self._run(page, code, arg)]
        if isinstance(page, BrowsePage):
            return got + [self._run(page, code, arg, frame=i) for i in range(foreign)]
        main = getattr(page, "main_frame", None)
        for ctx in page_and_frames(page)[1:]:
            if ctx is main or _CAPTCHA_FRAME_RE.search(str(ctx.url or "")):
                continue
            try:
                got.append(ctx.evaluate(code, arg))
            except Exception as exc:  # a frame that is loading or gone: the route watches it
                logger.debug("A frame could not be read: %s", exc)
        return got

    def on(self, page: Any, block: bool = True, mode: str = "step") -> bool:
        """Shut the page. False when that is not certain. block=False only notes what is sent.

        mode: "step", "field" or "file", see _LOCK_JS.
        """
        self._ids += 1
        self._sends = self._quiet = self.slipped = self.ups = 0
        self._mode = mode
        arg = {"block": block, "mode": mode, "id": str(self._ids), "typed": sorted(self.typed), "analytics": _ANALYTICS}
        try:
            first = self._run(page, _LOCK_JS, arg)
            if not (isinstance(first, dict) and first.get("ok") is True):
                return False
            self._foreign = int(first.get("foreign") or 0)
            got = self._everywhere(page, _LOCK_JS, arg, self._foreign) if self._foreign or not isinstance(page, BrowsePage) else [first]
            if not all(isinstance(g, dict) and g.get("ok") is True for g in got):
                return False
            self.typed.update(word for g in got for word in g.get("typed") or [])
            if block and not isinstance(page, BrowsePage):
                page.context.route("**/*", self._hold)
                self._routed = page.context
        except Exception as exc:
            logger.debug("The send lock could not be set: %s", exc)
            return False
        return True

    def _hits(self, text: str) -> int:
        """How many typed values a text holds; each part of it counts for one."""
        text, found = " ".join(f"{text} {unquote_plus(text)}".lower().split()), 0
        for word in sorted(self.typed, key=len, reverse=True):
            if word in text:
                text, found = text.replace(word, "\n"), found + 1
        return found

    def _hold(self, route: Any) -> None:
        request, step = route.request, self._mode == "step"
        moves = request.is_navigation_request()
        measures = re.search(_ANALYTICS, urlparse(request.url).hostname or "")
        chosen = self._mode == "file"
        if request.method in ("GET", "HEAD"):
            leaves = moves and chosen and request.frame.parent_frame is None
            if not leaves and (measures or chosen or self._hits(request.url) < (1 if step else 2)):
                return route.fallback()
            self._sends += 1
        elif not step and not moves:
            try:
                body = request.post_data or ""
            except Exception:  # a file
                body = None
            if chosen or body is not None and self._hits(f"{request.url} {body}") < 2:
                return route.fallback()
            self._sends += 1
        elif not measures:
            try:
                body = request.post_data or ""
            except Exception:  # a file or other binary data
                body = None
            if body is None or self._hits(body) or moves:
                self._sends += 1
            elif request.resource_type != "ping":
                self._quiet += 1
        return route.abort("aborted")

    def read(self, page: Any) -> tuple[int, int, bool]:
        """(sends tried, requests held back that may be ordinary, whether the page is still the same one)."""
        sends, quiet, same, self.slipped, self.ups = self._sends, self._quiet, False, 0, 0
        try:
            got = [g for g in self._everywhere(page, _LOCK_READ_JS, None, self._foreign) if isinstance(g, dict)]
        except Exception:
            got = []
        for i, state in enumerate(got):
            if state.get("id") == str(self._ids):
                same = same or i == 0
                sends, quiet = sends + int(state["sends"]), quiet + int(state["quiet"])
                self.ups += int(state.get("ups") or 0)
                if self._routed is None or self._mode == "file":  # else the route has seen, and held back, each of them
                    self.slipped += int(state.get("slipped") or 0)
                self.typed.update(state["typed"])
        return sends, quiet, same

    def unroute(self) -> None:
        if self._routed is not None:
            try:
                self._routed.unroute("**/*", self._hold)
            except Exception as exc:
                logger.debug("The request lock could not be taken off: %s", exc)
            self._routed = None

    def off(self, page: Any) -> None:
        self.unroute()
        try:
            self._everywhere(page, _LOCK_OFF_JS, None, getattr(self, "_foreign", 0))
        except Exception as exc:
            logger.debug("The send lock could not be taken off: %s", exc)


# --- the last gate before a final click --------------------------------------------------------

class SubmitStop(NamedTuple):
    kind: str  # "clicked", "captcha", "dry_run", "refused", "repeated", "field", "form" or "slipped"
    reason: str


class SubmitStopped(RuntimeError):
    """The click was not made, or could send nothing. stop says why."""

    def __init__(self, stop: SubmitStop) -> None:
        self.stop = stop
        super().__init__(stop.reason)


class SubmitGate:
    """Every click on an employer's page goes through click(), in every path.

    First lock: what a button says and where it stands. Second lock: until the gate has passed, a click
    is made while the page cannot send; one that tried to is the final one. One gate serves one
    application: once passed, the later steps of the same form need no second yes. After a button that
    says Submit, Send, Apply or Finish nothing more is filled in or pressed on another page or form.
    """

    def __init__(self, job: dict[str, Any] | None, live: bool, captcha: str = "") -> None:
        self.job = job or {}
        self.live = live
        self.captcha = captcha
        self.clicked = False  # a final button was clicked and what followed is not known yet
        self.passed = False  # the last check said yes
        self.sent = False  # something was, or may have been, sent
        self.asked = False  # the last check said yes before the CV was chosen
        self._cv_went = False  # a request went out when the CV was chosen
        self._looked = False  # the page was read to see whether that CV was the whole application
        self._page: Any = None  # the page it was on
        self.cv = {"kind": "none", "name": ""}  # the CV this form really got, for the last check
        self.form_frames: tuple[Any, ...] = ()  # the frame the form is in, checked for a CAPTCHA too
        self.pressed: set[str] = set()  # the buttons pressed, each with the page as it was
        self.lock = SendLock()
        self.cv_later = False  # the yes was used on a step before the form asked for a CV
        self.file_seen = False  # the form had a box for a file
        self._contexts: tuple[Any, ...] = ()  # the page and its frames at the final button
        self._before: tuple[str, ...] = ()  # the boxes at the final click
        self._address = ""  # the page of the final click
        self._step = False  # the page showed that more steps follow the button pressed last
        self._goes_on = self._own_form = False  # may another step follow it, and only in the same form
        self._mark = (0, "")  # the form of the control used last, see _MARK_JS
        self._unknown = (False, False)  # was anything sent before it, and is the page watched

    def follow(self, earlier: SubmitGate) -> None:
        """Go on with the application another gate began."""
        self.cv, self.pressed, self.lock = earlier.cv, earlier.pressed, earlier.lock
        self.passed, self.sent, self.asked = earlier.passed, earlier.sent, earlier.asked
        self._cv_went, self._page, self._looked = earlier._cv_went, earlier._page, earlier._looked
        self.cv_later, self.file_seen = earlier.cv_later, earlier.file_seen

    def click(
        self, page: Any, element: Any, *, how: Any = None, final: bool = False, filled: bool = False,
        field: bool = False, handoff: bool = False, opener: bool = False, board: bool = False,
    ) -> Any:
        """Click, or raise SubmitStopped when that may send an application that must not go out now.

        final: the caller knows this is the final button. how: the click itself, when it is more than
        element.click(). filled: something was filled in on the way here. field: it was found as a
        list, an option or a label, which decides only when the page does not say what it is.
        handoff: a job board's own button that opens the company's site. board: a page of a job board.
        opener: it should open the form, so it may not send one that is not filled in yet.
        """
        page, act = _page_of(page), how or element.click
        control = read_control(element) or {"field": field}
        is_field, form_here = bool(control.get("field")), shows_a_form(page)
        final = final or (not handoff and control_sends_form(control, has_fields=form_here, filled=filled))
        text, self._step = str(control.get("text") or ""), control.get("step") is True
        self._mark_form(element)
        small = is_field or bool(control.get("tool") or control.get("link"))
        if self.passed or final:
            return self._send(page, act, text, final or not small)
        if not is_field and not control.get("link"):
            self._press_once(page, text)
        if handoff or board:
            return act()
        if not self.lock.on(page, mode="field" if is_field else "step"):
            self.lock.off(page)
            return self._send(page, act, text, True) if form_here and not is_field else act()
        return self._try(page, act, text, is_field, opener)

    def _try(self, page: Any, act: Any, text: str, is_field: bool, opener: bool) -> Any:
        """The click while nothing can leave the page."""
        before, address, tabs = box_names(page), str(getattr(page, "url", "")), self._tabs(page)
        error, result = None, None
        try:
            result = act()
        except Exception as exc:
            error = exc
        opened = [tab for tab in self._tabs(page) if tab not in tabs]
        expecting = getattr(page, "_expecting", None) if isinstance(page, BrowsePage) else None
        if expecting is not None and expecting.popup_tab:
            opened = [expecting.value]
        watched = [tab for tab in opened if isinstance(tab, BrowsePage) and self._lock_too(tab)]
        _pause(page, _FIELD_SECONDS if is_field else LOCK_SECONDS)
        sends, quiet, same = self.lock.read(page)
        slipped = self.lock.slipped
        for tab in watched:
            more, held, _same = self.lock.read(tab)
            sends, quiet, slipped = sends + more, quiet + held, slipped + self.lock.slipped
        if slipped:
            self._may_be_sent(page, "a request with your answers, or one of unknown kind, went out at this click")
        moved = bool(opened) or not same or str(getattr(page, "url", "")) != address or box_names(page) != before
        # All the button did was a request that was held back: that request was its purpose.
        if not sends and not (quiet and not moved and not is_field):
            for tab in [page, *watched]:
                self.lock.off(tab)
            if quiet and (opened or not same):
                self._load_again(opened[-1] if opened else page)
            if error is not None:
                raise error
            if is_field and self._form_left(page, before):
                self._may_be_sent(page, "after a choice the form was gone")
            return result
        if is_field or (opener and before):
            self.lock.off(page)
            if is_field:
                raise SubmitStopped(SubmitStop("field", "choosing an answer would have sent the form, or several answers at once, and that was held back"))
            raise SubmitStopped(SubmitStop("form", "the button sends the form on this page"))
        for tab in opened:  # it belongs to the click that was held back
            try:
                tab.close()
            except Exception:
                pass
        if isinstance(page, BrowsePage) and expecting is not None:
            expecting.popup_tab, expecting._value = "", None
        return self._send(page, act, text, True)

    def choose_file(self, page: Any, element: Any, path: Any, how: Any = None) -> bool:
        """Put the CV into a file box. Some pages send it at once, some even as the application itself.

        So in a dry run the file is not chosen at all, and otherwise the last check is asked before the file is chosen.
        True when choosing the file was the final click.
        """
        ctx, page, act = page, _page_of(page), how or (lambda: element.set_input_files(str(path)))
        before, address, said, had = box_names(page), self._where(page), self._receipts(ctx, page), self.cv
        self._step = False
        self._mark_form(element)
        self.file_seen = True
        # The CV went out when it was chosen before: choosing it again would send it twice.
        if not self.live or self._cv_went:
            return False
        self.cv = {"kind": "uploaded", "name": str(path)}
        reasons = self._cv_again() if self.passed or self.asked else self._last_check()
        if reasons:
            self.cv = had
            raise SubmitStopped(SubmitStop("refused", "Stopped before Submit: " + "; ".join(reasons)))
        self.asked, self._page = True, page
        locked, sends = self.lock.on(page, mode="file"), 0
        if not locked:
            self.lock.off(page)
        error: Exception | None = None
        try:
            act()
        except Exception as exc:
            error = exc
        went, same = 0, True
        if locked:
            _pause(page, LOCK_SECONDS)
            sends, _quiet, same = self.lock.read(page)
            went = self.lock.ups + self.lock.slipped
        if error is not None and not (sends or went):
            # The browser may only have lost its answer: what counts is what became of the file.
            has_file = self._has_file(element)
            if has_file is False and same:
                self.lock.off(page)
                self.cv = had
                raise error
            if has_file is not True:
                self._may_be_sent(page, "the browser gave no answer when the CV was chosen")
        self._cv_went = self._cv_went or bool(went)
        if sends:
            if self._empty_box(ctx):
                self.lock.unroute()
                raise SubmitStopped(SubmitStop("form", "choosing the CV sends the form, and other boxes are still empty"))
            if went:  # the file is out already; only what followed it, such as a new page, was held back
                self.lock.off(page)
                self.clicked = self.passed = self.sent = True
                return True
            # The box has the file by now, and putting in the same one again would tell the page nothing.
            self._send(page, lambda: element.evaluate(_CHOSEN_JS), "", True)
            return True
        self.lock.off(page)
        # An address that only changed within the page (a draft was saved) is no other page.
        left = before and self._where(page) != address and not (locked and same)
        if left or self._form_left(page, before) or (self._no_button(page) and self._receipts(ctx, page) - said):
            self.clicked = self.passed = self.sent = True
            return True
        return False

    @staticmethod
    def _has_file(element: Any) -> bool | None:
        """Whether the file box holds a file; None when that cannot be read."""
        try:
            has = element.evaluate("el => !!(el.files && el.files.length)")
        except Exception:
            return None
        return has if isinstance(has, bool) else None

    @staticmethod
    def _no_button(page: Any) -> bool | None:
        """None of the page's buttons could send or continue a form. None when the page cannot be read."""
        read = False
        for ctx in page_and_frames(page):
            try:
                buttons = ctx.evaluate(_FORM_BUTTONS_JS)
            except Exception:
                continue
            for says in buttons if isinstance(buttons, list) else []:
                sends = says.startswith("submit") or any(w.search(says.strip(" |")) for w in (_COMMIT_RE, _APPLY_RE, _STEP_RE))
                if sends and not _OTHER_BUTTON_RE.search(says):
                    return False
            read = read or isinstance(buttons, list)
        return read or None

    def cv_may_be_all(self) -> bool:
        """Whether something was, or may have been, sent, now that the attempt ends.

        The CV alone may have been the application where the page asks for nothing else, or where a request
        went out and the page shows no button to send, or cannot be read any more.
        """
        if self.asked and not (self.sent or self._looked) and self.cv["kind"] == "uploaded" and self._page is not None:
            no_button = self._no_button(self._page)
            self.sent = self._only_files(self._page) or (self._cv_went and no_button is not False)
            self._looked = no_button is not None  # a tab that is closed later cannot change what was seen
        return self.sent

    @staticmethod
    def _only_files(page: Any) -> bool:
        found = []
        for ctx in page_and_frames(page):
            try:
                found.append(ctx.evaluate(_ONLY_FILES_JS))
            except Exception:
                continue
        return bool(found) and all(only is True for only in found)

    @staticmethod
    def _empty_box(ctx: Any) -> bool:
        try:
            return ctx.evaluate(_EMPTY_BOX_JS) is not False
        except Exception:
            return True

    @staticmethod
    def _receipts(*contexts: Any) -> set[str]:
        """The sentences that say an application was received."""
        from jobpilot.platforms.external_apply import _body_text_lower, _confirmations

        return set().union(*(_confirmations(_body_text_lower(ctx) or "") for ctx in contexts))

    def _may_be_sent(self, page: Any, why: str) -> None:
        self.lock.off(page)
        self.clicked = self.sent = True
        raise SubmitStopped(SubmitStop("slipped", why))

    def _mark_form(self, element: Any) -> None:
        number = self._mark[0] + 1
        try:
            kind = element.evaluate(_MARK_JS % number)
        except Exception:
            kind = ""
        self._mark = (number, kind if isinstance(kind, str) else "")

    def _form_there(self, page: Any) -> bool:
        """The marked form, or the page itself for a control outside any form, is still shown."""
        look = f"""() => !!document.querySelector('[data-jp-in="{self._mark[0]}"]')"""
        for ctx in page_and_frames(page):
            try:
                if ctx.evaluate(look) is True:
                    return True
            except Exception:
                continue
        return False

    def _form_left(self, page: Any, before: tuple[str, ...]) -> bool:
        """The form and every box to fill in are gone. A page that is only redrawing gets a moment."""
        if not before or not self._mark[1]:
            return False
        for _ in range(3):
            if box_names(page) or self._form_there(page):
                return False
            _pause(page, 0.5)
        return True

    @staticmethod
    def _where(page: Any) -> str:
        return str(getattr(page, "url", "") or "").split("#")[0]

    def _lock_too(self, tab: Any) -> bool:
        """browse: the lock of a tab the click opened, under the same number as the first page's."""
        foreign, self.lock._ids = self.lock._foreign, self.lock._ids - 1
        locked = self.lock.on(tab)
        self.lock._foreign = foreign
        return locked

    @staticmethod
    def _tabs(page: Any) -> list[Any]:
        tabs = None if isinstance(page, BrowsePage) else getattr(getattr(page, "context", None), "pages", None)
        return list(tabs) if isinstance(tabs, (list, tuple)) else []

    @staticmethod
    def _load_again(page: Any) -> None:
        """A new page whose own loading was held back is loaded once more, now without the lock."""
        try:
            page.reload(wait_until="domcontentloaded")
        except Exception as exc:
            logger.debug("The new page could not be loaded again: %s", exc)

    def _send(self, page: Any, act: Any, text: str, final: bool) -> Any:
        """The click that may send. The first one needs the last check, the later ones of a form do not."""
        if final:
            stop = self.stop(*(ctx for ctx in page_and_frames(page) if ctx is page or _frame_shows(ctx)), *self.form_frames)
            if stop is not None:
                if stop.kind == "captcha":
                    self.lock.off(page)  # you solve it and press the button yourself
                self.lock.unroute()  # what the page itself holds back stays held back
                raise SubmitStopped(stop)
            self._press_once(page, text, check=self.passed)
            self.clicked = self.passed = True
            self._before, self._address = box_names(page), self._where(page)
            self._own_form = bool(_COMMIT_RE.search(text) or _APPLY_RE.search(text) or _SEND_APPLICATION_RE.search(text))
            is_step = any(_STEP_RE.search(part.strip()) for part in re.split(r"[|\n\r]+", text))
            self._goes_on = self._step or (is_step and not self._own_form)
        self.lock.off(page)
        watching = final and self.lock.on(page, block=False)
        sent_before = self.sent
        self.sent = self.sent or final
        try:
            result = act()
        except Exception as exc:
            if final and not action_may_have_landed(exc):
                self.clicked, self.sent = False, sent_before  # the click never happened
            raise
        self._unknown = (sent_before, watching)
        return result

    def moved_on(self, page: Any) -> bool:
        """After a final click: does the page show a next step to fill in? Then the same form goes on.

        Only after a Next, Continue or Save button, or where the page counted its steps, and only at the
        same address or in the same form. After Submit wording it has to be the very same form: whatever
        else the site shows then, a contact form or another job, is not this application.
        """
        if not self.passed or not self.clicked or not self._goes_on:
            return False
        for _ in range(4):
            now = box_names(page)
            if now != self._before:
                break
            _pause(page, 0.5)
        if not now or now == self._before:
            return False
        same_form = self._mark[1] == "form" and self._form_there(page)
        if not same_form and (self._own_form or self._where(page) != self._address):
            return False
        sent_before, watching = self._unknown
        if watching and not sent_before:
            sends, quiet, same = self.lock.read(page)
            self.sent = not same or bool(sends or quiet or self.lock.slipped)
        self.clicked = False
        return True

    def not_accepted(self) -> None:
        """The site refused the last click with errors on the same form: only earlier steps count as sent."""
        self.sent = self._unknown[0]

    def nothing_went(self) -> None:
        """The attempt ends and it is certain that nothing was sent: the place of today is given back."""
        if (self.passed or self.asked) and not (self.cv_may_be_all() or self.clicked):
            give_back = getattr(self.job.get("_before_submit"), "not_sent", None)
            if callable(give_back):
                give_back()
            self.passed = self.asked = False

    def _press_once(self, page: Any, text: str, check: bool = True) -> None:
        """A button that changed nothing is not pressed again: it may have sent something."""
        try:
            state = page.evaluate(_PAGE_STATE_JS)
        except Exception:
            state = None
        if not isinstance(state, str):
            return
        press = f"{text}|{state}"
        if check and press in self.pressed:
            raise SubmitStopped(SubmitStop("repeated", f"'{text[:60]}' was pressed before and changed nothing"))
        self.pressed.add(press)

    def saw(self, captcha: Any) -> str:
        """Remember a CAPTCHA the page showed; returns the one that keeps the gate shut, or ''."""
        if isinstance(captcha, str) and captcha:
            self.captcha = captcha
        return self.captcha

    def stop(self, *contexts: Any) -> SubmitStop | None:
        """Why the final click must not happen now, or None. contexts: the page and its frames."""
        if self.clicked:
            return SubmitStop("clicked", "a final button was clicked before")
        shown = [c for c in contexts if not _CAPTCHA_FRAME_RE.search(str(getattr(c, "url", "") or "")) or c is contexts[0]]
        if self.saw(captcha_to_solve(*shown)):
            return SubmitStop("captcha", self.captcha)
        if not self.live:
            return SubmitStop("dry_run", "a dry run never sends anything")
        self._contexts = contexts
        if self.passed:
            reasons = self._last_cv_check()
        else:  # asked: the yes is used, but the CV and what was filled in since then are looked at once more
            reasons = self._cv_again() if self.asked else self._last_check()
        return SubmitStop("refused", "Stopped before Submit: " + "; ".join(reasons)) if reasons else None

    def _look_for_file_box(self) -> bool:
        for ctx in self._contexts:
            try:
                self.file_seen = self.file_seen or ctx.evaluate(_FILE_BOX_JS) is True
            except Exception:
                continue
        return self.file_seen

    def _last_cv_check(self) -> list[str]:
        """A form that got your yes before it asked for a CV: is it the CV you saw, now that it ends?"""
        if not self.cv_later or self.cv["kind"] == "none" and self._step and not self._look_for_file_box():
            return []
        if self.cv["kind"] == "none" and not self._look_for_file_box():
            self.job["_cv_sent"] = dict(self.cv)  # it never asked for one: recorded as "No CV"
            return []
        return self._cv_again()

    def _cv_again(self) -> list[str]:
        self.job["_cv_sent"] = dict(self.cv)
        check = getattr(self.job.get("_before_submit"), "check_cv", None)
        return [str(reason) for reason in (check() or [])] if callable(check) else []

    def _last_check(self) -> list[str]:
        check = self.job.get("_before_submit")
        if check is None:
            return []
        self.cv_later = self.cv["kind"] == "none" and self._step and not self._look_for_file_box()
        self.job["_cv_sent"] = {"kind": "later", "name": ""} if self.cv_later else dict(self.cv)
        try:
            reasons = check() or []
            return [reasons] if isinstance(reasons, str) else [str(reason) for reason in reasons]
        except Exception as exc:  # a check that cannot run has not passed
            logger.warning("The last check before Submit failed: %s", exc)
            return [f"the last check could not be run ({str(exc)[:120]})"]


_CV_LOST_JS = r"""(name) => {
  const boxes = Array.from(document.querySelectorAll('input[type="file"]'));
  if (!boxes.length || boxes.some(b => b.files && b.files.length)) return false;
  const squeeze = s => String(s || '').toLowerCase().replace(/[^a-z0-9]/g, '');
  const text = squeeze(document.body.innerText);
  return !text.includes(squeeze(name.replace(/\.[^.]+$/, '')).slice(0, 10));
}"""


def cv_was_dropped(ctx: Any, name: str) -> bool:
    """The page has a file box, but it is empty and the page does not name the file: it refused the CV."""
    try:
        return ctx.evaluate(_CV_LOST_JS, name) is True
    except Exception:
        return False


def facts_of(job: dict[str, Any] | None) -> dict[str, Any]:
    """The job without the engine's private entries, for code that writes it into a prompt."""
    return {key: value for key, value in (job or {}).items() if not callable(value) and not key.startswith("_")}


def detect_captcha_or_block(url: str, title: str, body_text: str) -> str | None:
    """Inspect URL, title, and page text for captcha or account restriction markers."""
    url_l = (url or "").lower()
    title_l = (title or "").lower()
    body_l = (body_text or "").lower()

    for token in _URL_TRIGGERS:
        if token in url_l:
            return f"URL matched safety trigger '{token}'"

    combined = f"{title_l}\n{body_l}"
    for phrase in _TEXT_TRIGGERS:
        if phrase in combined:
            return f"Page text matched safety trigger '{phrase}'"

    return None


def check_page_safety(page: Any, platform: str = "", widget_ok: bool = False) -> str:
    """Raise when the page is blocked, asks for a human check, or shows a CAPTCHA.

    widget_ok is for employers' own application forms only: there a CAPTCHA checkbox waiting in
    the form is left to the user, so it is returned as a reason instead of raised. An opened
    challenge, a block page and an account restriction always raise.
    """
    url = ""
    title = ""
    body_text = ""
    try:
        url = page.url or ""
    except Exception:
        pass
    try:
        title = page.title() or ""
    except Exception:
        pass
    try:
        body_text = page.locator("body").inner_text(timeout=2000)[:5000]
    except Exception:
        pass

    reason = detect_captcha_or_block(url, title, body_text)
    if reason:
        logger.critical("SAFETY STOP [%s]: %s (url=%s)", platform, reason, url)
        raise CaptchaOrBlockError(platform=platform or "unknown", reason=reason, url=url)

    captcha = find_captcha(page)
    if captcha is None:
        return ""
    kind, selector = captcha
    reason = f"Visible captcha element matched '{selector}'"
    if widget_ok and kind == "widget":
        return reason
    logger.critical("SAFETY STOP [%s]: %s (url=%s)", platform, reason, url)
    raise CaptchaOrBlockError(platform=platform or "unknown", reason=reason, url=url)


def _parse_hhmm(value: str) -> dt_time:
    parts = value.strip().split(":")
    return dt_time(hour=int(parts[0]), minute=int(parts[1]))


def _resolve_tz(tz_name: str) -> tzinfo | None:
    try:
        return ZoneInfo(tz_name)
    except ZoneInfoNotFoundError:
        if tz_name == "Asia/Kolkata":
            return timezone(timedelta(hours=5, minutes=30), name="IST")
        return datetime.now().astimezone().tzinfo


def is_within_active_hours(config: dict[str, Any], now: datetime | None = None) -> bool:
    """Return True if current local time is within configured active_hours."""
    ah = ((config or {}).get("safety") or {}).get("active_hours") or {}
    start_str = ah.get("start")
    end_str = ah.get("end")
    if not start_str or not end_str:
        return True

    tz_name = ah.get("timezone", "Asia/Kolkata")
    tz = _resolve_tz(tz_name)
    current = (now or datetime.now(tz)).astimezone(tz).time()
    start_t = _parse_hhmm(start_str)
    end_t = _parse_hhmm(end_str)

    if start_t <= end_t:
        return start_t <= current <= end_t
    # Overnight window (e.g. 22:00 to 06:00).
    return current >= start_t or current <= end_t


def random_delay(min_seconds: float = 25.0, max_seconds: float = 75.0) -> float:
    """Sleep for a randomized duration between min_seconds and max_seconds."""
    low = max(0.0, float(min_seconds))
    high = max(low, float(max_seconds))
    delay = random.uniform(low, high)
    logger.info("Sleeping %.1f seconds before next application...", delay)
    time.sleep(delay)
    return delay
