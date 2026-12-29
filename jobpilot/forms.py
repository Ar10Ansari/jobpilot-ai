"""Application form question mapper using data/answers.yaml (including custom_questions) and Gemini."""

from __future__ import annotations

import json
import math
import re
from typing import Any

from pydantic import BaseModel

from jobpilot.config import first_filled, get_exclude_terms, is_fill_me
from jobpilot.document_checks import check_posting
from jobpilot.gemini_client import (
    ExcludedTermError,
    GeminiAPIError,
    GeminiClient,
    call_json_checked,
    find_excluded_terms,
)
from jobpilot.logger import get_logger
from jobpilot.matcher import uses_ai_wording
from jobpilot.profile_facts import degree_field, education_years, project_link
from jobpilot.question_reader import (
    PERMISSION_KEYS,
    Reading,
    about_the_us,
    job_country,
    means_the_jobs_country,
    places_in,
    plain_words,
    question_core,
    read_question,
    read_residence,
)
from jobpilot.question_reader import words as _words

logger = get_logger("forms")


class ManualRequiredError(Exception):
    """Raised when a question cannot be answered safely without guessing."""

    def __init__(self, question: str, reason: str, options: list[str] | None = None) -> None:
        self.question = question
        self.reason = reason
        self.options = list(options or [])  # the form's own choices, so a saved answer can be checked against them
        super().__init__(f"{reason} (question: {question!r})")


class FreeTextAnswer(BaseModel):
    answer: str
    can_answer_from_profile: bool
    reason: str = ""


class ChoiceAnswer(BaseModel):
    index: int  # -1 when the facts do not settle it
    evidence: str = ""


# Questions only your own saved answer may settle; never sent to the model.
_SENSITIVE_RE = re.compile(
    r"\b(?:gender|sex|race|ethnicity|disab\w*|veteran|religion|caste|marital|pronouns?|date\s+of\s+birth|d\.?o\.?b|birth\w*|"
    r"age|bond|agreement|agree|commit\w*|consent|lock[\s-]*in|pan\s+card|aadhaar|passport|ssn|government\s+id|"
    r"salary|[ec]?ctc|compensation|stipend|package|clearance|shifts?|days?\s+(?:a|per)\s+week|\d[\s-]*days?|weekends?|commut\w*|"
    r"interview|previously|former\w*|ever\s+(?:worked|been|applied)|worked\s+(?:here|for\s+us)|"
    r"currently\s+(?:employed|working))\b",
    re.I,
)
_EXPERIENCE_CLAIM_RE = re.compile(
    r"\b(?:experience[d]?|familiar\w*|exposure|proficien\w*|knowledge|worked\s+(?:with|on)|used|built|expertise|skill\w*)\b",
    re.I,
)
_MANUAL_CLAIM_RE = re.compile(r"\b(?:years?|yrs?|months?|professional\w*|production|commercial\w*)\b", re.I)


def is_sensitive_question(question: str) -> bool:
    return bool(_SENSITIVE_RE.search(question or ""))


# Saved location and permission facts are about India. A question naming another country is not answered by them.
_FOREIGN_RE = re.compile(
    r"(?<![A-Za-z])(?:US|U\.S\.?(?:A\.?)?|USA|UK|U\.K\.?|EU|UAE|H-?1B)(?![A-Za-z])|"
    r"(?i:\b(?:united\s+(?:states|kingdom|arab)|america|britain|england|canada|europe(?:an)?|germany|france|netherlands|"
    r"ireland|spain|italy|poland|sweden|switzerland|australia|new\s+zealand|singapore|dubai|saudi|qatar|japan|china|"
    r"israel|brazil|mexico|philippines|green\s*card|london|new\s+york|san\s+francisco|berlin|toronto)\b)"
)
_PERMISSION_RE = re.compile(r"authori[sz]|visa|sponsor|citizen|permit|eligib|right\s+to\s+work|relocat|on-?site|hybrid|remote", re.I)
_AUTH_IN_RE = re.compile(r"(?i:authori[sz]ed|eligible|right|permit\w*)\b.*?\b(?i:in)\s+(?:(?i:the)\s+)?([A-Z][a-z]+)")


def _names_other_country(question: str) -> bool:
    if _FOREIGN_RE.search(question):
        return True
    m = _AUTH_IN_RE.search(question)
    return bool(m and m.group(1) not in ("India", "This", "That", "Which", "Our", "Your", "Country"))


# Words a page shows when the real question could not be read. Nothing can be answered from them.
_PLACEHOLDER_RE = re.compile(
    r"(?:please )?(?:enter|type|write|add|input|start typing)(?: (?:your|the|a|some))?(?: (?:text|response|answer|question|here))*|"
    r"(?:your )?(?:answer|response|text)(?: here)?|(?:(?:assessment|additional|custom|screening) )?question(?: \d+)?|additional info|"
    r"(?:please )?(?:select|choose)(?: (?:an? )?(?:option|answer|one))?"
)
UNREADABLE_REASON = "The question could not be read from the page (only a placeholder was seen)"


def is_placeholder_question(question: str) -> bool:
    key = normalize_question_key(question)
    return not key or bool(_PLACEHOLDER_RE.fullmatch(key))


# A question about how long, which only a saved figure may answer; never an essay.
_DURATION_RE = re.compile(
    r"\bhow\s+(?:many|much)\s+(?:\w+\s+){0,3}(?:years?|yrs?|months?|experience)\b|"
    r"\b(?:years?|yrs?|months?)\s*(?:\(s\)\s*)?(?:of|in|with)\b[^.?]*\bexperience\b|\bexperience\b[^.?]{0,60}\b(?:in\s+)?(?:years|yrs|months)\b|"
    r"\b(?:number\s+of|total)\s+(?:years|yrs|months)\b|\bhow\s+long\s+have\s+you\b",
    re.I,
)
_YES_NO_RE = re.compile(r"^\W*(?:do(?!\s+not\b)|does|did|have|has|are|is|was|were|can|could|will|would|should)\b", re.I)


def _number(value: Any) -> float | None:
    text = re.sub(r"(?<=\d),(?=\d)", "", str(value if value is not None else "").strip())
    return float(text) if re.fullmatch(r"\d+(?:\.\d+)?", text) else None


def _range_bounds(option: str, default_unit: str = "") -> tuple[float, float] | None:
    """The numbers an option covers: '0-1' (0, 1), '3+ years' (3, inf). Months are turned into years.

    A strict end ("less than 1") is moved in by a hair, so 1 itself does not fit.
    """
    text = re.sub(r"(?<=\d),(?=\d)", "", (option or "").lower().replace("\u2013", "-").replace("\u2014", "-"))
    text = re.sub(r"(\d+(?:\.\d+)?)\s*k\b", lambda m: f"{float(m.group(1)) * 1000:g}", text)
    text = re.sub(r"\b(?:a|one)\s+(?=year|month)", "1 ", text)
    text = re.sub(r"\bno\s+less\s+than\b", "at least", re.sub(r"\bno\s+more\s+than\b", "up to", text))
    found = re.findall(r"(\d+(?:\.\d+)?)\s*(years?\b|yrs?\b|months?\b|mos?\b)?", text)
    if not found:
        return (0.0, 0.0) if re.search(r"\bfresher\b|\bno\s+(?:prior\s+)?experience\b", text) else None
    unit = default_unit
    numbers: list[float] = []
    for amount, own_unit in reversed(found):  # "6 - 12 months": the first number takes the unit of the second
        unit = own_unit or unit
        numbers.insert(0, float(amount) / (12 if unit.startswith("mo") else 1))
    if len(numbers) == 2 and re.search(r"\d[^\d]*(?:-|\bto\b|\band\b)[^\d]*\d", text):
        strict_start = re.search(r"^\W*(?:more\s+than|over|above)\b", text)
        strict_end = re.search(r"\d[^\d]*\b(?:less\s+than|under|below)\b[^\d]*\d", text)
        return (numbers[0] + (1e-9 if strict_start else 0), numbers[1] - (1e-9 if strict_end else 0))
    if len(numbers) != 1:
        return None
    n = numbers[0]
    if re.search(r"\b(?:less\s+than|below|under)\b|<(?!\s*=)", text):
        return (0.0, n - 1e-9)
    if re.search(r"\bup\s*to\b|<\s*=|\bor\s+(?:less|fewer|below)\b", text):
        return (0.0, n)
    if re.search(r"\b(?:more\s+than|over|above)\s+\S*\d|>(?!\s*=)", text):
        return (n + 1e-9, math.inf)
    if re.search(r"\d(?:\s*(?:years?|yrs?|months?|lpa|lakhs?|lacs?))?\s*(?:\+|(?:and|&|or)\s+(?:above|more|over))|\bat\s+least\b|>\s*=", text):
        return (n, math.inf)
    return (n, n)


_RANGE_WORDS = _words(
    "a one year years yr yrs month months mo mos day days to less than more over above below under up upto at least and or fewer "
    "between fresher freshers no prior experience exp of lpa lakh lakhs lac lacs inr rs rupees k per annum p pa ctc"
)


def _pick_range(value: float, options: list[str], default_unit: str = "") -> str | None:
    """The option whose range holds the number; where two touch, the lower one, which claims less.

    An option that says more than a range ("0-1 years in a bank") is never picked.
    """
    fits = []
    for option in options:
        if not set(re.findall(r"[^\W\d_]+", re.sub(r"(\d)(?=[a-z])", r"\1 ", option.lower()))) <= _RANGE_WORDS:
            continue
        bounds = _range_bounds(option, default_unit)
        if bounds and bounds[0] <= value <= bounds[1]:
            fits.append((bounds[1], -bounds[0], option.strip()))
    return min(fits, key=lambda f: f[:2])[2] if fits else None


# Your present job is not settled by your resume: only an answer you saved may say.
_PRESENT_JOB_RE = re.compile(
    r"\b(?:currently|presently|still|at\s+present)\s+(?:employed|working(?!\s+(?:on|with)\b))|"
    r"\b(?:employed|working)\s+(?:currently|presently|now|at\s+present|at\s+the\s+moment)\b|^\W*are\s+you\s+(?:employed|working)\W*$|"
    r"\bemployment\s+status\b|\b(?:current|present)\W+(?:(?:(?:or|and)\W+)?(?:previous|past|former|last|"
    r"recent)\W+)?(?:employ(?:er|ment)|company|organi[sz]ation|"
    r"(?:job\s*)?(?:title|role|position)|designation|occupation)\b|"
    r"\b(?:currently|presently)\s+(?:unemployed|work(?=\s+(?:here|for|at|in)\b))|\bare\s+you\s+(?:unemployed|"
    r"an?\s+employee)\b|"
    r"\bare\s+you\s+(?:\w+\s+){0,3}(?:freelanc\w*|self[\s-]*employed)\b",
    re.I,
)

# ---- Your present job. A question is answered only when every word in it is one of these plain words, so a
# condition nobody listed ("in the insurance industry", "by a competitor") always goes to you.
_JOB_WORDS = _words(
    "a am an and any are as at be below by current currently do enter field following for from give have "
    "i if in indicate is "
    "kindly list m me mention moment my now of optional or please present presently provide required "
    "right s select choose "
    "specify state tell the to type what which who whats with you your yes no y n"
)
_EMPLOYED_WORDS = _JOB_WORDS | _words(
    "active actively anywhere company companies employed employee employer employment firm full fulltime "
    "gainfully hold job "
    "organisation organization permanent permanently salaried situation status time work working professional"
)
_TITLE_WORDS = _JOB_WORDS | _words("designation job occupation position professional role title work")
_EMPLOYER_WORDS = _JOB_WORDS | _words(
    "company employed employer firm name organisation organization work working workplace"
)
_SINCE_WORDS = _TITLE_WORDS | _EMPLOYER_WORDS | _words(
    "date did employment join joined joining start started starting since when"
)
_COMMENT_WORDS = _EMPLOYED_WORDS | _words("not so other")

_STATUS_RE = re.compile(
    r"\bemployment (?:status|situation)\b|\b(?:current|present) (?:job|working|professional) status\b|"
    r"^(?:your )?current employment$"
)
_EMPLOYED_RE = re.compile(
    r"\b(?:currently|presently|now) (?:employed|working)\b|\b(?:employed|working) (?:currently|presently|now|"
    r"at present|at the moment)\b|"
    r"\bare you (?:\w+ )?(?:employed|working)\b|\b(?:are|am) (?:you|i) (?:\w+ )?in (?:\w+ ){0,3}(?:employment|job)\b|"
    r"\bdo you (?:\w+ )?work full ?time\b|\bare you (?:\w+ )?an? (?:full ?time|permanent|salaried) employee\b|"
    r"^(?:\w+ )?do you (?:\w+ )?(?:have|hold) (?:\w+ ){0,4}(?:job|employer|employment)\b|"
    r"^(?:\w+ )?do you (?:\w+ )?work (?:for|at|with) (?:\w+ )?(?:company|employer|organi[sz]ation|firm)\b"
)
_TITLE_RE = re.compile(r"\b(?:current|present) (?:\w+ ){0,2}(?:title|designation|role|position|occupation)\b")
_EMPLOYER_RE = re.compile(
    r"\b(?:current|present) (?:\w+ )?(?:employer|company|organi[sz]ation|firm|workplace)\b|"
    r"\bwho (?:do|are) you (?:currently |presently )?(?:work for|working for|employed by)\b"
)
_SINCE_RE = re.compile(
    r"\b(?:since when|when did you (?:start|join)|(?:start|starting|joining|join) date|date (?:of joining|"
    r"started|joined))\b"
)
_PRESENT_WORK_RE = re.compile(
    r"\b(?:current|present) (?:\w+ )?(?:job|role|position|employer|company|organi[sz]ation|employment)\b"
)
_SELF_EMPLOYED = r"(?:freelanc(?:e|er|ers|ing)|self employed|self employment)"
_SELF_EMPLOYED_RE = re.compile(rf"\b{_SELF_EMPLOYED}\b")
_IS_FREELANCER_RE = re.compile(
    rf"^(?:are you|do you|i am|i) (?:currently |presently )?(?:work |working |"
    rf"employed )?(?:as )?(?:an? )?{_SELF_EMPLOYED}(?: (?:currently|presently|now))?(?: yes no)?$"
)
# Only "this role": "this company" may be the one you apply to.
_THIS_ENTRY_RE = re.compile(
    r"^(?:i (?:am |m )?)?(?:currently|presently|still) (?:work|working) (?:in|at|on) this (?:role|job|"
    r"position)(?: yes no)?$|"
    r"^this is my (?:current|present) (?:role|job|position)(?: yes no)?$"
)
_COMMENT_RE = re.compile(
    r"\b(?:if (?:yes|no|not|so|other) )?(?:please |kindly )?(?:explain|elaborate|describe|comments?|"
    r"(?:give |provide |add |share )?(?:more |further |additional )?(?:details|comments?))\b(?: (?:here|below|"
    r"briefly|why|further|more)\b)*"
)
# "Current or most recent employer", "Most recent job title": you have a current one, so that is the one meant.
_OR_LAST_RE = re.compile(
    r"\b(current|present) (?:or )?(?:most recent|last|latest)\b|\b(?:most recent|last|latest) (?:or )?(current|"
    r"present)\b|\b(?:most recent|latest)(?= (?:job|title|role|position|designation|employer|company)\b)"
)
# Who employs you, asked about named others. Those are never plain questions about your present job.
_EMPLOYED_BY_RE = re.compile(
    r"\b(?:employed|employees?|worked|currently working|do\s+you\s+work|(?:relatives?|family|"
    r"friends?)\s+(?:\w+\s+){0,2}work(?:s|ing)?)\s+(?:\w+\s+){0,2}?(?:by|with|at|for|of)\s+(?:\w+\s+){0,3}?"
    r"(?:competitors?|competing|our|us|this\s+(?:company|organi[sz]ation|firm|employer|group))\b",
    re.I,
)
_EMPLOYMENT_KEYS = {
    "status": "employment_status", "employed": "currently_employed", "title": "current_title",
    "employer": "current_employer", "since": "current_since",
}
_YES_NO_WORDS_RE = re.compile(r"\b(?:yes|y) (?:or )?(?:no|n)\b")


def _job_question_key(question: str) -> str:
    """The question in plain lower-case words: 'currentEmployer' and 'Current employer*' are the same."""
    key = normalize_question_key(re.sub(r"([a-z])([A-Z])", r"\1 \2", question or ""))
    return _OR_LAST_RE.sub(lambda m: m.group(1) or m.group(2) or "current", key)


def _employment_topic(question: str) -> str:
    """What a plain question about your present job asks for; '' when it is about something else or adds a condition.

    'status', 'employed', 'title', 'employer', 'since', 'freelance' (is that what you do), 'entry' (the job
    just filled in is your present one) or 'comment' (the explanation box of the employment question).
    """
    key = _job_question_key(question)
    if _THIS_ENTRY_RE.match(key):
        return "entry"
    if _IS_FREELANCER_RE.match(key):
        return "freelance"
    plain = _COMMENT_RE.sub(" ", key)
    commented = plain != key
    key = " ".join(plain.split())
    words = set(key.split())
    if commented and words <= _COMMENT_WORDS and (_STATUS_RE.search(key) or "employed" in words):
        return "comment"
    if commented:
        return ""
    if words <= _SINCE_WORDS and _SINCE_RE.search(key) and _PRESENT_WORK_RE.search(key):
        return "since"
    if words <= _EMPLOYED_WORDS:
        if _STATUS_RE.search(key):
            return "status"
        if _EMPLOYED_RE.search(key) and not re.match(r"(?:who|what|which)\b", key):
            return "employed"
    if _YES_NO_RE.match(key):
        return ""  # "Is your current role ...?" is not a request for the title
    if words <= _TITLE_WORDS and _TITLE_RE.search(key):
        return "title"
    return "employer" if words <= _EMPLOYER_WORDS and _EMPLOYER_RE.search(key) else ""


def _equal_option(value: str, options: list[str]) -> str | None:
    """The option with the same words; 'Senior X' or 'X Lead' is another job than 'X'."""
    wanted = sorted(normalize_question_key(value).split())
    return next((o for o in options if wanted and sorted(normalize_question_key(o).split()) == wanted), None)


_FREELANCE_OPTION_RE = re.compile(
    rf"(?:yes )?(?:i am )?(?:currently )?(?:an? )?{_SELF_EMPLOYED}(?: (?:or |and )?(?:{_SELF_EMPLOYED}|contract(?:or)?|independent contractor|consultant))*"
    r"(?: work(?:er)?| professional)?(?: currently)?"
)


def _freelance_option(options: list[str]) -> str | None:
    """The option for freelance or self-employed work that says nothing more about it."""
    fits = [(o, k) for o, k in ((o, normalize_question_key(o)) for o in options) if _FREELANCE_OPTION_RE.fullmatch(k)]
    return next((o for o, k in fits if "freelanc" in k), fits[0][0] if fits else None)


def _yes_no_option(value: str, options: list[str]) -> str | None:
    """The bare Yes or No, also as 'No, not currently employed'; never one that adds a fact ('No, a student')."""
    now = r"(?: (?:currently|presently))?(?: (?:employed|working))?(?: (?:currently|presently))?"
    if value.strip().lower() in ("yes", "true"):
        wanted = rf"yes(?: i am)?{now}"
    else:
        wanted = rf"no(?:(?: i am)? not{now})?"
    return next((o for o in options if re.fullmatch(wanted, normalize_question_key(o))), None)


# Who you are, which a model must never write about.
_IDENTITY_RE = re.compile(
    r"\b(?:gender|sex|race(?!\s+condition)|ethnicity|religion|caste|marital|pronouns?|disabilit\w*|veteran|date\s+of\s+birth|"
    r"d\.?o\.?b|birth\s*date|(?:your|current)\s+age)\b|^\W*age\W*$",
    re.I,
)

_PLAIN_CONSENT_RE = re.compile(r"\b(?:privacy|terms|personal\s+(?:data|information)|data\s+(?:processing|protection)|gdpr)\b", re.I)
_CLAIM_BOX_RE = re.compile(
    r"\b(?:years?|experience[d]?|bond|lock[\s-]*in|service\s+agreement|authori[sz]\w*|eligib\w*|citizen\w*|visa|sponsor\w*|"
    r"relocat\w*|degree|graduat\w*|certif\w*|skill\w*|proficien\w*|salary|ctc|notice\s+period|shifts?|criminal|convict\w*|"
    r"\d+\+?|i\s+(?:am|have|hold|possess|will|can)|marketing|newsletter|promotion\w*)\b",
    re.I,
)
_ROBOT_RE = re.compile(r"\b(?:not\s+a\s+robot|(?:am|are)\s+(?:a\s+)?human|verify\s+(?:that\s+)?you(?:'re|\s+are)|captcha)\b", re.I)
ROBOT_CHECK_REASON = "CAPTCHA/anti-bot check: a robot-check box is yours to tick"


def is_plain_consent(label: str) -> bool:
    """A privacy or terms consent that claims nothing about you."""
    return bool(_PLAIN_CONSENT_RE.search(label or "") and not _CLAIM_BOX_RE.search(label or ""))


_CONSENT_RE = re.compile(
    r"\b(?:privacy|personal\s+(?:data|information)|your\s+data|my\s+data|data\s+(?:processing|protection|will\s+be)|gdpr|"
    r"recruitment\s+(?:marketing|policy|messages?)|recruit(?:ing|ment)\s+team|talent\s+(?:pool|community)|"
    r"(?:future|other)\s+(?:job\s+)?(?:opportunities|openings|roles))\b",
    re.I,
)
# Anything that states a fact about you, binds you or allows more than data and recruitment messages.
_NOT_CONSENT_RE = re.compile(
    r"\b(?:years?|experienced?|bond|lock[\s-]*in|service\s+agreement|authori[sz]\w*|eligib\w*|citizen\w*|visa|sponsor\w*|"
    r"relocat\w*|degree|graduat\w*|skill\w*|proficien\w*|salary|ctc|notice\s+period|shifts?|night|criminal|convict\w*|"
    r"background|screening|credit|reference\s+checks?|medical|polygraph|recording|verif\w*|current(?:ly)?\s+(?:employer|workplace|working)|"
    r"drug|non[\s-]?compete|arbitration|fee|payment|deposit|penalty|confirm\w*|declar\w*|certify|attest|true|accurate|"
    r"information[^.]{0,30}\bcorrect|i\s+(?:am|have|will|can)(?!\s+read)|available|based\s+in|at\s+least|willing|join(?!\s+(?:our|the)\s+talent)|"
    r"work\s+(?:from|in)|probation|unpaid|internship|terms\s+of\s+(?:the\s+)?(?:offer|employment)|training|waiv\w*|class\s+action|"
    r"sale|sell\w*|third[\s-]part\w*|(?<!recruitment\s)marketing|newsletter|promotion\w*|products|sensitive|disab\w*|gender|ethnic\w*)\b",
    re.I,
)


def is_consent_box(label: str) -> bool:
    """Agreeing to data processing or recruitment messages, and nothing else."""
    text = label or ""
    return bool(_CONSENT_RE.search(text) and not _NOT_CONSENT_RE.search(text))


def _plain(job: dict[str, Any] | None) -> dict[str, Any]:
    """The job as text for a prompt: without the engine's own entries, such as the check before Submit."""
    facts = {key: value for key, value in (job or {}).items() if not str(key).startswith("_") and not callable(value)}
    if isinstance(facts.get("description"), str):
        facts["description"] = check_posting(facts["description"])[0]
    return facts


def should_tick_checkbox(label: str, required: bool, form_answerer: Any) -> bool:
    """Tick plain consent or your own saved yes. Claims and required boxes otherwise go to you."""
    if _ROBOT_RE.search(label or ""):
        raise ManualRequiredError("", ROBOT_CHECK_REASON)
    # A voluntary request (disability accommodation and the like) is left as it is: unticked claims nothing.
    if re.search(r"\bvoluntary\b|request\s+(?:a\s+)?reasonable\s+accommodation", label or "", re.I):
        return False
    answers = getattr(form_answerer, "answers", None)
    saved_consent = (answers.get("logistics") or {}).get("tick_data_and_recruitment_consent") if isinstance(answers, dict) else None
    if str(saved_consent or "").strip().lower() == "yes" and is_consent_box(label):
        return True  # your standing yes to data use and recruitment contact
    if is_plain_consent(label) and not _NOT_CONSENT_RE.search(label or ""):
        # An agreement your standing yes does not cover: on an approved application you must have seen it.
        if getattr(form_answerer, "approved_only", False) is True:
            form_answerer.require_yes(label, "Yes", ["Yes", "No"])
        return True
    lookup = getattr(form_answerer, "_lookup_custom_question", None)
    saved = lookup(label) if lookup and label else None
    if isinstance(saved, str):
        return saved.strip().lower().startswith("yes")
    if _employment_topic(label) == "entry" and lookup and form_answerer.can_answer(label) is True:
        return True  # "I am currently working in this role", on the only job you have
    if required or _CLAIM_BOX_RE.search(label or ""):
        raise ManualRequiredError(label, "This checkbox states something only you can confirm")
    return False


_SYSTEM_INSTRUCTION = (
    "You fill job application free-text questions strictly using the provided candidate profile and answers. "
    "For open-ended questions (e.g. what the candidate is building or learning, technical challenges, projects, "
    "initiative, motivation, or portfolio), synthesize a concise, authentic answer from the candidate's real "
    "projects, certifications, skills, education, links, and confirmed availability/logistics. "
    "NEVER fabricate years of experience, salary figures, phone numbers, URLs, employers, or skills. "
    "Only set can_answer_from_profile=false if the question asks for a missing specific fact or number (like passport ID, "
    "untracked years with a specific framework, Kaggle rank, or undisclosed compensation)."
)


_SKILL_FAMILIARITY_RE = re.compile(
    r"^\W*(?:are\s+you\s+(?:familiar|comfortable|experienced|proficient)\s+with|"
    r"do\s+you\s+have\s+(?:hands-on\s+|working\s+)?(?:knowledge\s*/\s*experience|knowledge|experience)\s+(?:of|with|in))\s+(.+?)[\?\.\!]*$",
    re.I,
)

_ESSAY_QUESTION_RE = re.compile(
    r"\b(explain|describe|tell\s+us|strongest\s+project|challenge|initiative|building|learning|no\s+one\s+asked|why\s+(?:are\s+you|do\s+you|should|this)|what\s+interests\s+you)\b",
    re.I,
)


def _is_essay(question: str) -> bool:
    """A request to write something. "How many years ... in Machine Learning" is not one, whatever words it holds."""
    return bool(_ESSAY_QUESTION_RE.search(question) and not _DURATION_RE.search(question))


# A question about one of your saved facts that was not understood as a whole. No rule and no AI may answer it.
_ABOUT_A_FACT_RE = re.compile(
    r"\b(?:father|mother|parents?|spouse|guardian|nominee|emergency|referees?|references?|referrer)\b|"
    r"\b(?:full|first|last|middle|maiden|family)\s*name\b|\be-?mail\s*(?:address|id)?\W*$|\be-?mail\s+(?:address|id)\b|"
    r"\b(?:phone|whatsapp)\s*(?:no\b|number|code|\W*$)|\b(?:mobile|contact)\s*(?:no\b|number|\W*$)|"
    r"\b(?:linkedin|portfolio|github)\s+(?:profile|url|link|id)\b|\b(?:city|province|home\s?town|country|location|address)\b|"
    r"\b(?:which|what|preferred|home|native|current|permanent)\s+state\b(?!\s+of\b)|"
    r"\brelocat\w*|\bon-?site\b|\bin-?office\b|\b(?:work\w*\s+from|our|your|the)\s+(?:\w+\s+)?office\b|\bremote(?:ly)?\b|\bhybrid\b|"
    r"\bwork(?:ing)?\s+from\s+home\b|\bvisa\b|\bsponsor\w*|\b(?:authori[sz]\w+|eligible|permitted|allowed|right)\s+to\s+work\b|"
    r"\bnotice\b|\bjoining\b|\b(?:start|join)\s+(?:date|immediately)\b|\bavailab\w*|\bjoin\s+(?:us\s+)?(?:in|by|on|before|within|after)\b|\bstart\s+(?:\w+\s+)?(?:within|after)\b|"
    r"\bbatch\b|\bpass(?:ing|ed)?[\s-]*(?:out|year)\b|\byear\s+of\s+passing\b|\bgraduation\s+(?:year|date|status)\b|"
    r"\b(?:completed|complete|finish(?:ed)?)\s+(?:your\s+)?(?:graduation|degree|schooling)\b|"
    r"\b(?:qualification|degree|diploma|ph\.?d|bachelor\w*|master'?s|university|college|school)\b|\b(?:cgpa|gpa|percentage|marks)\b|"
    r"\bcourses?(?:\s+name)?\W*$|\b(?:salary|[ec]?ctc|compensation|remuneration|crores?)\b|\bfresher\b|\brecent\s+graduate\b|"
    r"\b(?:job|position)\s+title\b|^\W*(?:position|designation)\W*$|\bstate\s*/|"
    r"\bhow\s+(?:did|do)\s+you\s+(?:hear|know|learn|find\s+out)\s+about\b|"
    r"\bwork\s+(?:authori[sz]ation|permit|visa)\b|\bcitizen\w*|\b(?:did|will)\s+you\s+graduate\b|\bpost[\s-]*graduat\w*|%|\bpercent\b|\bhave\s+you\s+applied\b|"
    r"\b(?:reside|residing|living|based|located)\s+in\b",
    re.I,
)
# Asks for writing, not for one fact.
_OPEN_TEXT_RE = re.compile(
    r"^\W*(?:why|how\s+(?:would|have|will|can)\s+you|how\s+do\s+you(?!\s+(?:know|hear|learn|find\s+out)\s+about)|"
    r"tell\s+(?:us|me)\s+(?:about|how|why)|what\s+(?:excites|interests|motivates)|share\s+(?:a|an|links?)\b|in\s+your\s+own\s+words)\b|"
    r"^\W*what\b.*\band\s+(?:can|do|are|will|why|how)\b",
    re.I | re.S,
)


# A bare label ("End date", "Name", "Company website") asks for one fact, unless it names something to write.
_ASKS_IN_WORDS_RE = re.compile(
    r"\?|\b(?:what|which|who|why|how|when|where|describe|explain|tell|share|list|mention|anything|give|write|provide|upload|please|do|are|have|can)\b|"
    r"\b(?:cover|letter|summary|about|note|message|bio|motivation|pitch|introduction|skills?|stack|experience|projects?|comments?|information|"
    r"details|strengths?|achievements?|interests?|hobbies)\b",
    re.I,
)


def _is_bare_label(question: str) -> bool:
    return len(question.split()) <= 6 and not _ASKS_IN_WORDS_RE.search(question)


def normalize_question_key(question: str) -> str:
    """A question as plain words, for finding and storing its saved answer. "C++", "C#" and "C" stay three questions."""
    text = (question or "").lower()
    text = re.sub(r"\bc\+\+", "c plus plus", re.sub(r"\bc#", "c sharp", re.sub(r"(?<=\d)\s*\+", " plus", text.replace("%", " percent "))))
    if re.search(r"[a-z]", text):  # "Email (father's, in Hindi)" is not "Email"
        text = "".join(c if c.isascii() or not c.isalpha() else " foreign " for c in text)
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]+", " ", text)).strip()


_LEAD_IN_RE = re.compile(
    r"^(?:please )?(?:(?:(?:(?<=please )state|state(?= your | the ))|select|specify|enter|provide|mention|choose|indicate|confirm|share|give|tell us|what is|what s|whats) )?(?:your |the )?"
)


def _question_core(question: str) -> str:
    """'Please state your gender:' and 'Gender' are the same question."""
    return _LEAD_IN_RE.sub("", normalize_question_key(question), count=1)


# The keys read_question gives that are worked out from saved facts, so no answer is stored under them.
_WORKED_OUT = frozenset({"works_without_sponsorship", "us_work_authorization", "us_work_without_sponsorship",
                         "accept_service_agreement_up_to_years", "notice_period_months", "available_within"})
_SKILL_YEARS = {"python": "python_years", "sql": "sql_years", "ml": "ml_years", "machine learning": "ml_years"}


def map_question_to_yaml_key(question: str) -> tuple[str, str] | None:
    """(section, key) in answers.yaml, when the whole question asks for that saved fact and nothing else."""
    employment_key = _EMPLOYMENT_KEYS.get(_employment_topic(question))
    if employment_key:
        return "experience", employment_key
    reading = read_question(question)
    if reading is None or reading.section == "job" or reading.key in _WORKED_OUT or (reading.yes_no and reading.key.endswith(("_url", "skill_years"))):
        return None
    if reading.key == "graduated" and reading.years:
        return None  # "from the 2025 batch?" is another question than "have you graduated?"
    if reading.skill:
        key = _SKILL_YEARS.get(reading.skill) if reading.key == "skill_years" else None
        return ("experience", key) if key else None
    return reading.section, reading.key


# The section of answers.yaml that says which saved answers are the words of one form's option, and of which list.
CHOSEN = "chosen_from_options"


def note_choice(answers: dict[str, Any], question: str, answer: str, options: list[str] | None) -> bool:
    """Remember that this answer is one form's option ("15 Days or less"), so it is not taken for the fact itself."""
    key, given = normalize_question_key(question), answer.strip().lower()
    chosen = given in {str(o).strip().lower() for o in options or []} and given not in ("yes", "no") and _number(given) is None
    section = answers.get(CHOSEN) if isinstance(answers.get(CHOSEN), dict) else {}
    section = {k: v for k, v in section.items() if k != key} | ({key: [str(o) for o in options or []]} if chosen else {})
    if section:
        answers[CHOSEN] = section
    else:
        answers.pop(CHOSEN, None)
    return chosen


def save_manual_answer(
    answers: dict[str, Any], question: str, answer_value: str, options: list[str] | None = None
) -> dict[str, Any]:
    """Store a user-supplied answer back into the answers structure for future runs.

    An answer to one question never replaces a fact you already saved: "70000" for "expected salary per
    month" is not your yearly figure, and "Yes" is not a number of years. Those stay with their question.
    """
    mapped = map_question_to_yaml_key(question)
    reading = read_question(question)
    if reading is not None and reading.places:
        mapped = None  # "Yes" to moving to one city is not a yes to every city
    clean_val = answer_value.strip()
    if note_choice(answers, question, clean_val, options):
        mapped = None  # the words of one form's list are not the fact
    if mapped is not None:
        sec, key = mapped
        section = answers.get(sec)
        already_saved = isinstance(section, dict) and not is_fill_me(section.get(key))
        odd_pay = sec == "compensation" and not _is_plain_yearly_pay(question)
        yes_no = clean_val.lower() in ("yes", "no")
        # "Freelancing" is no yes or no, and "Yes" is no status, title or employer.
        odd_job = key in _EMPLOYMENT_KEYS.values() and yes_no != (key == "currently_employed")
        if already_saved or odd_pay or odd_job or (key.endswith("_years") and _number(clean_val) is None):
            mapped = None
    if mapped is not None:
        answers.setdefault(sec, {})
        answers[sec][key] = clean_val
    else:
        norm_q = normalize_question_key(question)
        answers.setdefault("custom_questions", {})
        answers["custom_questions"][norm_q] = clean_val
    return answers


def _is_numeric_value(value: str) -> bool:
    """Return True if value represents a pure number (int or decimal)."""
    return bool(re.fullmatch(r"\d+(\.\d+)?", (value or "").strip()))


def _requires_numeric_ctc(question: str) -> bool:
    """Detect when a question prompt explicitly asks for a numeric CTC value."""
    return bool(
        re.search(
            r"\b(numeric|number|digits|figures|decimal|whole\s*number|enter\s*amount|in\s*lpa|in\s*inr|per\s*annum\s*\(in)\b",
            question or "",
            re.I,
        )
    )


_FOREIGN_PAY_RE = re.compile(
    r"\b(?:usd|eur|euros?|gbp|pounds?|dollars?|aed|dirhams?|sgd|cad|aud|chf|jpy|yen|sar|riyals?)\b|[$\u20ac\u00a3\u00a5]", re.I
)
_RUPEE_RE = re.compile(r"\b(?:inr|rupees?|rs|lpa|lakhs?|lacs?)\b|\u20b9", re.I)
_LAKH_RE = re.compile(r"\b(?:lpa|lakhs?|lacs?)\b", re.I)
_MONTHLY_RE = re.compile(r"\bmonthly\b|(?:\bper|\ba|\beach|\bevery|/)\s*month\b|\bp\.?m\b", re.I)
_YEARLY_RE = re.compile(r"\b(?:yearly|annual(?:ly)?|annum|lpa|p\.?a)\b|(?:\bper|\ba|/)\s*year\b", re.I)
# Pay these words ask for needs tax, hours or a base you did not save, so no plain sum gives it.
_UNKNOWN_PAY_RE = re.compile(
    r"\bin[\s-]*hand\b|\btake[\s-]*home\b|\bnet\b|\bhour(?:ly)?\b|\bdaily\b|\bweekly\b|(?:\bper|/)\s*(?:day|week)\b|"
    r"\bfixed\b|\bbase\b|\bvariable\b|\bfortnight\w*|\bquarter\w*|\bhike\b|\bincrement\b|\bpercent\w*|%|\bthousands?\b",
    re.I,
)


def _names_money(text: str) -> bool:
    return bool(_FOREIGN_PAY_RE.search(text) or _RUPEE_RE.search(text))


def _pay_key(key: str) -> tuple[str, str]:
    return "compensation", f"{key.rsplit('_', 1)[0]}_lpa"


def _is_plain_yearly_pay(question: str) -> bool:
    return not (
        _MONTHLY_RE.search(question)
        or _UNKNOWN_PAY_RE.search(question)
        or (_FOREIGN_PAY_RE.search(question) and not _RUPEE_RE.search(question))
    )


def _plain_number(value: float) -> str:
    return f"{round(value, 2):.2f}".rstrip("0").rstrip(".")


def _unsupported(text: str, profile: dict[str, Any]) -> list[str]:
    from jobpilot.tailor import unsupported_claims

    extra = re.findall(r"significantly|production[\s-]grade|went above and beyond|worked closely with", text, re.I)
    number = r"\b(?:\d+\+?|one|two|three|four|five)\s*(?:\+\s*)?(?:years?|yrs?|months?)\b[^.]{0,40}\bexperience"
    extra += re.findall(number + r"|\bled a team\b|\bmanaged a team\b", text, re.I)
    own = str(profile).lower()
    return sorted(set(unsupported_claims(text, profile)) | {e.lower() for e in extra if e.lower() not in own})


_SUBJECT_WORDS = _words(
    "accounting administration ai analytics and application applications artificial arts biology "
    "biotechnology business "
    "chemical chemistry civil commerce communication communications computer computing cs cse cyber data design ece "
    "economics eee electrical electronics engineering english finance humanities information intelligence it "
    "journalism learning machine management marketing math mathematics maths mechanical media network "
    "networking physics "
    "psychology science sciences security software statistics studies system systems technology telecommunication "
    "telecommunications"
)
_RELATED_FIELD_RE = re.compile(
    r"(?:(?:an?|any|other|another|closely)\s+)*(?:(?:related|equivalent|similar|relevant|technical|allied)\s*)?"
    r"(?:field|discipline|subject|stream|area|branch|equivalent|related)?(?:\s+of\s+study)?"
)


def _is_field_of_study(piece: str) -> bool:
    """A subject or 'a related field' and nothing more. Unknown words count as a condition."""
    return bool(_RELATED_FIELD_RE.fullmatch(piece)) or set(re.findall(r"[^\s&]+", piece)) <= _SUBJECT_WORDS


# ---- options: only one that means the same as the saved answer

_AID = r"(?:a )?(?:visa |work visa |employment )?sponsorship"
_MAY = r"(?:legally )?(?:authorized|eligible|permitted|allowed|entitled)(?: to work)?(?: in (?:the )?{country})?"
_MAY_NOUN = r"(?:the )?(?:legal )?(?:right|authorization|permission)(?: to work)?(?: in (?:the )?{country})?"
_MOVE = r"(?: (?:to )?(?:relocate|relocation|relocating|move))?(?: for (?:this|the) (?:role|job|position))?"
_GRADUATION = r"(?:my |the )?(?:graduation|degree|bachelors degree|bachelor s degree|education)"


def _may_work(country: str) -> tuple[str, str]:
    may, noun = _MAY.format(country=country), _MAY_NOUN.format(country=country)
    return rf"(?:i am )?{may}|i have (?:{noun}|work authorization)", rf"(?:i am )?not {may}|i do not have {noun}"


def _at_ease(how: str) -> tuple[str, str]:
    ready = rf"(?:comfortable|willing|open|okay|ok|fine|happy)(?: (?:with|to) (?:this|it|that)|(?: (?:with|to))?(?: work(?:ing)?)? {how}(?: work)?)?"
    return rf"(?:i am )?{ready}|i can(?: work {how})?", rf"(?:i am )?not {ready}|i can not(?: work {how})?"


_NEEDS_AID = (
    rf"(?:i )?(?:(?:will|do|would) )?(?:require|need)(?: {_AID})?|(?:{_AID} (?:is )?)?(?:required|needed)",
    rf"(?:i )?(?:do|will|would) not (?:require|need)(?: {_AID}| it)?(?: now or in (?:the )?future| in (?:the )?future)?|"
    rf"(?:{_AID} (?:is )?)?not (?:required|needed)",
)
_NO_AID = (rf"i can work without {_AID}|i do not (?:require|need) {_AID}", rf"i (?:(?:will|do) )?(?:require|need) {_AID}")
# How a form may word a plain Yes and a plain No, for each saved fact. Whole phrases only: an option with
# one more word ("... with assistance") says something else, and is never taken for a bare Yes.
_SAID: dict[str, tuple[str, str]] = {
    "work_authorization_india": _may_work("india"), "us_work_authorization": _may_work("usa"),
    "require_visa_sponsorship": _NEEDS_AID, "us_visa_sponsorship_needed": _NEEDS_AID,
    "works_without_sponsorship": _NO_AID, "us_work_without_sponsorship": _NO_AID,
    "willing_to_relocate": (
        rf"(?:i am )?(?:willing|open|ready|able|happy){_MOVE}|i (?:can|will|would) relocate",
        rf"(?:i am )?not (?:willing|open|ready|able){_MOVE}|i (?:can|will|would) not relocate",
    ),
    "comfortable_remote": _at_ease(r"(?:remote|remotely|from home)"), "comfortable_hybrid": _at_ease(r"(?:in )?(?:a )?hybrid"),
    "comfortable_onsite": _at_ease(r"(?:onsite|(?:from|in) (?:the )?office)"),
    "graduated": (
        rf"(?:i (?:have )?)?(?:already )?(?:completed|graduated|finished)(?: {_GRADUATION})?|(?:i am )?(?:a )?graduate|{_GRADUATION} (?:is )?completed",
        rf"(?:i have )?not (?:yet )?(?:completed|graduated|finished)(?: {_GRADUATION})?(?: yet)?",
    ),
    "is_fresher": (r"(?:i am )?(?:a )?fresher", r"(?:i am )?not (?:a )?fresher"),
    "available_immediately": (r"(?:i am )?(?:available )?immediately|(?:i can )?(?:join|start) immediately|i am available", r"(?:i am )?not available immediately"),
    "serving_notice_period": (r"(?:i am )?(?:currently )?serving(?: notice(?: period)?)?", r"(?:i am )?not (?:currently )?serving(?: (?:any )?notice(?: period)?)?"),
}
# "Yes, I am" repeats "Are you ...?", but "Yes, I will" does not answer "Have you ...?".
_ECHO = {"are": "am", "do": "do", "did": "did", "have": "have", "can": "can", "could": "could", "will": "will", "would": "would"}
_FINISHED_BY_RE = re.compile(r"yes (?:already )?(?:completed?|graduated)(?: in)? (\d{4}) or (?:earlier|before)")
_AT_ONCE = frozenset({"immediate", "immediately", "immediate joiner", "immediately available", "available immediately", "0 days", "0 day", "asap", "now",
                      "immediate joining", "immediate start", "immediate 0 days", "immediately 0 days", "can join immediately", "i can join immediately",
                      "ready to join immediately", "no notice period"})
_BARE_BACHELOR = r"(?:bachelors?(?: s)?(?: degree| level)?|undergraduate degree)"
_DEGREE_KINDS = {  # the same degree, written out or short
    "science": r"bachelors?(?: s)?(?: degree)? (?:of|in) science|b ?sc|b ?s", "arts": r"bachelors?(?: s)?(?: degree)? (?:of|in) arts|b ?a",
    "commerce": r"bachelors?(?: s)?(?: degree)? (?:of|in) commerce|b ?com",
    "technology": r"bachelors?(?: s)?(?: degree)? (?:of|in) (?:technology|engineering)|b ?tech|b ?e",
    "business": r"bachelors?(?: s)?(?: degree)? (?:of|in) business administration|bba",
    "applications": r"bachelors?(?: s)?(?: degree)? (?:of|in) computer applications?|bca",
}
_BACHELOR_RE = re.compile(r"\bbachelors?\b|\b(?:bs|bsc|ba|btech|be|bcom|bba|bca)\b|\bb (?:sc|tech|com|e|a|s)\b|\bundergraduate degree\b")


def _only(found: list[str]) -> str | None:
    return found[0] if len(found) == 1 else None


def _yes_no_match(value: str, options: list[str], graduation_year: str, question: str, key: str) -> str | None:
    """The bare Yes or No, else the only option that merely repeats it, in words known for this question."""
    short = {"yes": ("yes", "true", "y"), "no": ("no", "false", "n")}[value]
    keys = {o: plain_words(o) for o in options}
    bare = next((o for word in short for o in options if keys[o] == word), None)
    if bare is not None:
        return bare
    echo = _ECHO.get((question_core(question).split() or [""])[0])
    phrases = [rf"i {echo}" + (" not" if value == "no" else "")] if echo else []
    if key in _SAID:
        phrases.append(_SAID[key][value == "no"])
    if value == "no" and key.endswith(("visa_sponsorship", "visa_sponsorship_needed")):
        phrases.append(rf"no {_AID}(?: (?:is )?(?:required|needed))?")

    def fits(said: str) -> bool:
        said = re.sub(r"\bi m\b", "i am", re.sub(r"\b(?:cannot|can t)\b", "can not", said.replace("won t", "will not")))
        said = re.sub(r"\b(have|is|are|did|would|could)n t\b", r"\1 not", said)
        by = _FINISHED_BY_RE.fullmatch(said)
        if by:
            return value == "yes" and key in ("", "graduated") and bool(graduation_year) and int(graduation_year) <= int(by.group(1))
        return any(re.fullmatch(rf"(?:{value} )?(?:{p})", said) for p in phrases)

    if value == "yes":  # "no sponsorship required" never means yes
        return _only([o for o in options if not keys[o].startswith("no ") and fits(keys[o])])
    return _only([o for o in options if not keys[o].startswith("yes ") and not (
        key.endswith(("visa_sponsorship", "visa_sponsorship_needed")) and keys[o] in ("required", "needed")) and fits(keys[o])])


def _degree_match(value: str, options: list[str], finished: bool) -> str | None:
    """The option for the same kind of bachelor's degree, finished; a bare "Bachelor's" only when it is the only one."""
    honours = r"\b(?:honou?rs?|hons)\b"
    with_honours = bool(re.search(honours, value))

    def said(text: str) -> str:
        return " ".join(re.sub(honours, " ", text).split()) if with_honours else text

    own = said(value)
    kind = next((k for k, names in _DEGREE_KINDS.items() if re.search(rf"\b(?:{names})\b", own)), "")
    name = rf"(?:{_DEGREE_KINDS[kind]})" if kind else _BARE_BACHELOR
    subject = " ".join(re.sub(rf"\b(?:{name}|{_BARE_BACHELOR})\b", " ", own).split())
    subject = re.sub(r"^(?:in|of) ", "", subject)
    about = rf"(?: (?:in )?{re.escape(subject)})" if subject else r"(?!)"
    end = r"(?: degree)?(?: completed)?(?: or equivalent)?"
    unfinished = re.compile(r"\b(?:pursuing|currently|enrolled|incomplete|ongoing|dropout|not)\b")
    keys = [(o, said(plain_words(o))) for o in options]
    bachelors = [(o, k) for o, k in keys if _BACHELOR_RE.search(k) and not unfinished.search(k) and not re.search(honours, k)]

    def those(pattern: str) -> str | None:
        return _only([o for o, k in bachelors if re.fullmatch(rf"(?:completed )?(?:{pattern}){end}", k)])

    named = rf"(?:{_BARE_BACHELOR} )?{name}(?: {name})*"
    exact = those(rf"{named}{about}|{_BARE_BACHELOR}{about}") or (those(named) if kind else None)
    if exact or not finished:
        return exact or (those(_BARE_BACHELOR) if len(bachelors) == 1 else None)
    if bachelors:
        return those(_BARE_BACHELOR) if len(bachelors) == 1 else None
    # On an Indian list "Graduate" is a finished bachelor's degree; elsewhere it can mean a master's.
    names = {k for _, k in keys}
    indian = any(re.search(r"\b(?:post ?graduate|post graduation|pg|10th|12th|hsc|ssc)\b", k) for k in names)
    if not indian or any(re.search(r"\bunder ?graduat", k) for k in names):
        return None
    return _only([o for o, k in keys if re.fullmatch(r"graduat(?:e|ion|ed)(?: completed)?", k)])


# ---- options about when you can join, counted in days from 0

_LONG = r"(?P<{0}>\d+|a|one|two|three|four|six)"
_UNIT = r"(?: ?(?P<{0}>days?|weeks?|months))"
_JOIN_IN_RE = re.compile(
    r"(?:(?:i )?(?:can )?(?:join|start) |available (?:to (?:join|start) )?)?(?:"
    rf"(?P<up>in less than|less than|under|below|within|up ?to|not more than|maximum|max) {_LONG.format('n1')}{_UNIT.format('u1')}?|"
    rf"{_LONG.format('n2')}{_UNIT.format('u2')}? (?P<less>or (?:less|earlier|sooner|below|fewer))|"
    rf"(?:immediate(?:ly)? (?:or |and )?)?{_LONG.format('n3')}{_UNIT.format('u3')}? to {_LONG.format('n4')}{_UNIT.format('u4')}?|"
    rf"immediate(?:ly)? (?:to |or )?(?:within )?{_LONG.format('n5')}{_UNIT.format('u5')}|"
    rf"(?P<over>more than|over|above) {_LONG.format('n6')}{_UNIT.format('u6')}?|"
    rf"{_LONG.format('n7')}{_UNIT.format('u7')}? (?P<plus>plus|(?:and|or) (?:above|more))|"
    rf"(?:in |after )?{_LONG.format('n8')}{_UNIT.format('u8')}?"
    r")(?: notice(?: period)?| of notice)?"
)
_COUNTS = {"a": 1, "one": 1, "two": 2, "three": 3, "four": 4, "six": 6}


def _join_days(option: str, unit: str = "") -> tuple[float, float] | None:
    """The days an option allows: "15 days or less" (0, 15), "1 month" (30, 30). None when it says anything else."""
    text = re.sub(r"<\s*=|\u2264|\bless than or equal to\b", " up to ", option, flags=re.I)
    text = re.sub(r"(\d)\s*(?=(?:days?|weeks?|months?)\b)", r"\1 ", re.sub(r"<", " less than ", re.sub(r">(?!\s*=)", " more than ", text)), flags=re.I)
    m = _JOIN_IN_RE.fullmatch(plain_words(text))
    if not m:
        return None
    said = m.groupdict()

    def days(n: str, borrowed: str = "") -> float | None:
        size = {"d": 1, "w": 7, "m": 30}.get((said[f"u{n}"] or borrowed or unit)[:1])
        return None if size is None else size * (_COUNTS.get(said[f"n{n}"]) or int(said[f"n{n}"]))

    n = next(i for i in "12345678" if said[f"n{i}"])
    if n == "3":
        low, high = days("3", said["u4"] or ""), days("4")
    elif n in "125":
        low, high = 0, days(n)
        if high is not None and (said["up"] or "").endswith(("less than", "under", "below")):
            high -= 0.5
    elif n in "67":
        low, high = days(n), math.inf
        if low is not None and said["over"]:
            low += 0.5
    else:
        low = high = days(n)
    return None if low is None or high is None else (low, high)


def _join_option(days: float, options: list[str], unit: str = "") -> str | None:
    """The option that holds this many days of notice, the shortest one first."""
    fits = [(b[1], -b[0], o) for o in options if (b := _join_days(o, unit)) and b[0] <= days <= b[1]]
    return min(fits)[2] if fits else None


def match_option(
    value: str, options: list[str], facts: str = "", graduation_year: str = "", question: str = "", key: str = "", finished: bool = False
) -> str | None:
    """The option equal in meaning to `value`; None when none is, or when it cannot be told which.

    An option may add only words from `facts` ("Mysuru, Karnataka" for the city), never a condition.
    `question` and `key` (its saved fact) say in which words a plain Yes or No may be repeated.
    """
    options = list(dict.fromkeys(o.strip() for o in options if o and o.strip()))
    wanted = plain_words(value)
    same = next((o for o in options if o.lower() == value.strip().lower()), None) or next(
        (o for o in options if wanted and plain_words(o) == wanted), None)
    if same is not None:
        return same
    if wanted in ("yes", "true", "y"):
        return _yes_no_match("yes", options, graduation_year, question, key)
    if wanted in ("no", "false", "n"):
        return _yes_no_match("no", options, graduation_year, question, key)
    if value.strip().startswith("+"):
        return _only([o for o in options if re.search(rf"{re.escape(value.strip())}(?!\d)", o)])
    amount = _number(value)
    if amount is not None:
        with_unit = [o for o in options if re.fullmatch(rf"{re.escape(value.strip())} (?:years|months|days?|mo)", plain_words(o))]
        return _only(with_unit) or _pick_range(amount, [o for o in options if _LAKH_RE.search(o) or re.search(r"year|yr|fresher", o, re.I)])
    if wanted in ("immediate", "immediately"):
        return next((o for o in options if plain_words(o) in _AT_ONCE), None)
    if _BACHELOR_RE.search(wanted):
        return _degree_match(wanted, options, finished)
    wanted = _place(wanted)
    allowed = set(wanted.split()) | set(_place(facts).split())
    return _only([o for o in options if wanted and f" {wanted} " in f" {_place(o)} " and set(_place(o).split()) <= allowed])


_SAME_PLACE = {"bangalore": "bengaluru", "gurgaon": "gurugram", "mysore": "mysuru", "cochin": "kochi", "trivandrum": "thiruvananthapuram",
               "mangalore": "mangaluru", "vizag": "visakhapatnam", "bharat": "india"}
_NCR = frozenset({"delhi", "noida", "greater noida", "gurugram", "faridabad", "ghaziabad"})


def _place(name: str) -> str:
    return " ".join(_SAME_PLACE.get(word, word) for word in plain_words(name).split())


class FormAnswerer:
    """Resolves application form fields from answers.yaml and profile.json."""

    def __init__(
        self,
        answers: dict[str, Any],
        profile: dict[str, Any] | None = None,
        gemini: GeminiClient | None = None,
        exclude_terms: list[str] | None = None,
        roles: list[str] | None = None,
    ) -> None:
        self.roles = roles  # search.roles, for the wording of composed answers
        self.answers = answers or {}
        self.profile = profile or {}
        self.gemini = gemini
        self.exclude_terms = exclude_terms if exclude_terms is not None else get_exclude_terms()
        # Review-lane support. ai_policy "allow" writes AI free-text answers (legacy);
        # "defer" refuses them so the engine can route the job to the review lane.
        self.ai_policy: str = "allow"
        self.ai_answers: list[dict[str, str]] = []  # AI-written answers used for the current job
        self.ai_deferred: list[str] = []  # questions that needed an AI answer under "defer"
        self.approved_answers: dict[str, str] = {}  # answers you approved for this job

    def begin_job(self, ai_policy: str = "allow", approved_answers: dict[str, str] | None = None) -> None:
        """Reset per-job review tracking before filling a new application."""
        self.ai_policy = ai_policy
        self.ai_answers = []
        self.ai_deferred = []
        self.approved_answers = {k.strip().lower(): v for k, v in (approved_answers or {}).items()}

    def _option(self, question: str, value: str, options: list[str], reading: Reading | None = None, facts: str = "") -> str | None:
        """The option that means the same as this answer to this question."""
        reading = reading or read_question(question)
        key = "" if reading is None else "batch" if reading.key == "graduated" and reading.years else reading.key
        finished = str(self._get_answer_value("education", "graduated") or "").lower() == "yes"
        return match_option(value, options, facts, self._graduation_year(), question, key, finished)

    def _fit(self, question: str, value: str, options: list[str], reading: Reading | None = None) -> str:
        """The value itself, or the option that means the same; otherwise it is yours to choose."""
        picked = self._option(question, value, options, reading) if options else value
        if picked is None:
            raise ManualRequiredError(question, f"Your saved answer '{value}' did not clearly match options {options}")
        return picked

    def _graduation_year(self) -> str:
        saved = str((self.answers.get("education") or {}).get("graduation_year") or "")
        found = re.search(r"\b(?:19|20)\d{2}\b", saved)
        if found:
            return found.group(0)
        first = next((e for e in (self.profile.get("education") or []) if isinstance(e, dict)), {})
        return education_years(first)[1]

    def _home(self) -> tuple[str, set[str]]:
        """Your city, and the state and country it is in."""
        personal = self.answers.get("personal") or {}
        parts = [p.strip() for p in str(self.profile.get("location") or "").split(",") if not is_fill_me(p)]
        city = personal.get("city")
        city = str(parts[0] if is_fill_me(city) and parts else "" if is_fill_me(city) else city).strip()
        return city, {_place(p) for p in [*parts[1:], *(str(personal.get(k) or "") for k in ("state", "country"))] if p}

    def _own_fact_answer(self, question: str, options: list[str], reading: Reading | None = None, in_usd: bool = False) -> str | None:
        """US permission, dollar pay, skill years, date of birth, marks and service agreements, only as saved."""
        reading = reading or read_question(question)
        if reading is None:
            return None
        value = ""
        q = question.lower()

        def saved(section: str, key: str) -> str:
            found = (self.answers.get(section) or {}).get(key)
            return "" if is_fill_me(found) else str(found).strip()

        if reading.key.startswith("us_"):
            if saved("logistics", "us_visa_sponsorship_needed") == "Yes":
                value = "Yes" if reading.key == "us_visa_sponsorship_needed" else "No"
        elif reading.key.startswith("expected_ctc") and (in_usd or re.search(r"\busd\b|\$|dollar", q)):
            value = saved("compensation", "expected_usd")
            yearly = _number(value)
            if _UNKNOWN_PAY_RE.search(q) or _MONTHLY_RE.search(q) and (yearly is None or _YEARLY_RE.search(q)):
                raise ManualRequiredError(question=question, reason="Your saved USD pay is a yearly figure; this asks for another kind")
            if value and yearly is not None and _MONTHLY_RE.search(q):
                value = _plain_number(round(yearly / 12))
        elif reading.key == "skill_years":
            skills = {plain_words(str(x)) for x in (self.profile.get("skills") or [])}
            key = _SKILL_YEARS.get(reading.skill)
            value = saved("experience", key or f"{reading.skill.replace(' ', '_')}_years")
            if not value and not key and reading.skill in skills and reading.skill != "deep learning":  # a field of study, not a tool
                value = saved("experience", "tool_years")
            if reading.yes_no:  # "Do you have 1+ years of experience in Python?"
                years = _number(value)
                if years is None:
                    return None
                enough = years > reading.years[0] if reading.kind == "more" else years >= reading.years[0]
                return self._fit(question, "Yes" if enough else "No", options, reading)
            if value and options:
                return self._years_option(value, options, q)
        elif reading.key in ("date_of_birth", "tenth_percentage", "twelfth_percentage", "graduation_cgpa"):
            value = saved(reading.section, reading.key)
        elif reading.key == "accept_service_agreement_up_to_years":
            limit = _number(saved("logistics", reading.key))
            value = "Yes" if limit is not None and reading.years[0] <= limit else ""
        if not value:
            return None
        return self._option(question, value, options, reading) if options else value

    def _start_days(self, key: str = "notice_period") -> float | None:
        """The days until you can start: your notice, or 0 when you saved that you can start at once."""
        saved = self.answers.get("availability") or {}
        at_once = plain_words(str(saved.get(key) or "")) in _AT_ONCE
        days = _number(saved.get("notice_period_days")) if key != "earliest_start_date" else None
        return days if days is not None else 0.0 if at_once else None

    def _years_option(self, years: str, options: list[str], question: str) -> str | None:
        """The option that holds this many years, such as '1-3 years' for 2."""
        number = _number(years)
        months = re.search(r"\bmonths?\b", question, re.I) and not re.search(r"\b(?:years?|yrs?)\b", question, re.I)
        picked = None if number is None else _pick_range(number, options, "months" if months else "")
        return picked or match_option(years, options)

    def _saved_years(self, key: str) -> str:
        """Saved full-time or freelance years. An answers.yaml without the full-time figure uses the old total."""
        section = self.answers.get("experience") or {}
        value = section.get(key)
        if is_fill_me(value) and key == "full_time_years":
            value = section.get("total_years")
        return "" if is_fill_me(value) else str(value).strip()

    def _experience_answer(
        self, question: str, reading: Reading, options: list[str], job_context: dict[str, Any] | None, numeric_only: bool
    ) -> str | None:
        """Full-time and freelance years are two facts. Which one is asked decides the answer.

        When no kind is named, a box for words gets both. One number is the freelance figure for a
        creative job and the full-time figure for every other or unclear job.
        """
        key, kind = reading.key, reading.kind
        full_time, freelance = self._saved_years("full_time_years"), self._saved_years("freelance_years")
        if reading.skill:  # no full-time work at all means none with any one skill either
            if _number(full_time) != 0:
                return None
            return self._years_option("0", options, question) if options else "0"
        if not freelance and not kind and not reading.yes_no:
            return None  # only one figure is saved: the plain map answers with it
        wanted = {"full_time": full_time, "freelance": freelance}
        if (kind in wanted and not wanted[kind]) or (kind not in wanted and not full_time) or (kind == "both" and not freelance):
            raise ManualRequiredError(question, f"Answer 'experience.{key}' is not saved in data/answers.yaml")
        if reading.yes_no:
            years = _number(wanted.get(kind, ""))
            if years is None:
                raise ManualRequiredError(question, "Whether your experience counts here is yours to say")
            return self._fit(question, "Yes" if years > 0 else "No", options)
        if re.search(r"\badditional\s+months?\b", question, re.I):
            return self._years_option("0", options, question) if options else "0"  # the saved years are whole
        if kind == "both":
            both = (_number(full_time), _number(freelance))
            if None in both:
                raise ManualRequiredError(question, "The saved years of experience are not plain numbers")
            years = _plain_number(sum(both))
        elif kind:
            years = wanted[kind]
        else:
            from jobpilot.matcher import is_creative_job

            job = job_context or {}
            creative = is_creative_job(str(job.get("title") or ""), str(job.get("description") or ""))
            years = freelance if creative else full_time
        if options:
            return self._years_option(years, options, question)
        spoken = plain_words(question)
        if kind not in wanted and not numeric_only and not re.search(r"\b(?:years|months|number|numeric|digits?)\b", spoken):
            unit = "year" if full_time == "1" else "years"
            return f"{full_time} {unit} full-time, about {freelance} {'year' if freelance == '1' else 'years'} freelance"
        if "months" in spoken.split() and "years" not in spoken.split() and _number(years) is not None:
            return _plain_number(_number(years) * 12)
        return years

    def _work_place_answer(self, question: str, reading: Reading, options: list[str]) -> str | None:
        """On-site work in a named city: your home, or a city you saved as preferred. Anywhere else is yours to say."""
        if reading.key != "comfortable_onsite" or not reading.places:
            return None
        saved = self.answers.get("logistics") or {}
        home = _place(self._home()[0])
        near = {_place(p) for p in places_in(plain_words(str(saved.get("preferred_locations") or "")))} | {home}
        near |= {_place(c) for c in str(saved.get("onsite_ok_cities") or "").split(",") if c.strip()}
        near |= _NCR if "ncr" in near else frozenset()
        needs = ["comfortable_onsite"] + (["willing_to_relocate"] if any(_place(p) != home for p in reading.places) else [])
        words = [str(saved.get(k) or "").strip().lower() for k in needs]
        if not {_place(p) for p in reading.places} <= near or not set(words) <= {"yes", "no"}:
            raise ManualRequiredError(question, "Working on-site in this city is not something you saved")
        return self._fit(question, "Yes" if set(words) == {"yes"} else "No", options)

    def _graduated_in(self, question: str, reading: Reading, options: list[str]) -> str:
        """'From the 2025 batch?' is Yes only when that is the year you finished."""
        year = self._graduation_year()
        done = str(self._get_answer_value("education", "graduated") or "").lower() == "yes"
        fresher = reading.kind != "fresher" or str(self._get_answer_value("experience", "is_fresher") or "").lower() == "yes"
        if not year or not done or not fresher:
            raise ManualRequiredError(question, "Your graduation year does not settle this")
        return self._fit(question, "Yes" if int(year) in reading.years else "No", options)

    def _pay_answer(self, question: str, key: str, options: list[str]) -> str | None:
        """Saved yearly pay in the period and unit asked, by plain sums in rupees; None leaves it to the map."""
        def stop(why: str) -> ManualRequiredError:
            return ManualRequiredError(question, why)

        plain = plain_words(question)
        if re.search(r"\b(?:current|present)\b", plain) and re.search(r"\b(?:expect\w*|desired|requirements?)\b", plain):
            raise stop("Asks for current and expected pay in one box")
        if _YES_NO_RE.match(question_core(question)):
            raise stop("A yes/no question about pay is yours to answer")
        if _FOREIGN_PAY_RE.search(question) and not _RUPEE_RE.search(question):
            raise stop("Your saved pay is in rupees, not the currency asked for")
        which = key.rsplit("_", 1)[0]
        section = self.answers.get("compensation") or {}
        lakhs, rupees = _number(section.get(f"{which}_lpa")), _number(section.get(f"{which}_inr"))
        if lakhs is None and rupees is None:
            if _MONTHLY_RE.search(question) and re.search(r"\d", f"{section.get(f'{which}_lpa')} {section.get(f'{which}_inr')}"):
                raise stop("Your saved pay is a yearly range, not one figure to convert")
            if _UNKNOWN_PAY_RE.search(question):
                raise stop("Your saved pay does not answer this kind of pay question")
            return None  # missing or "Negotiable"
        rupees = lakhs * 100000 if rupees is None else rupees
        lakhs = rupees / 100000 if lakhs is None else lakhs
        monthly = bool(_MONTHLY_RE.search(question))
        if rupees and (_UNKNOWN_PAY_RE.search(question) or (monthly and _YEARLY_RE.search(question))):
            raise stop("Your saved pay is one yearly figure; this asks for another kind")
        if monthly:
            rupees, lakhs = round(rupees / 12), lakhs / 12
        in_lakhs = bool(_LAKH_RE.search(question)) or (key.endswith("_lpa") and not monthly)
        if not options:
            return _plain_number(lakhs if in_lakhs else rupees)
        # Options may be in lakhs ("6 - 9 LPA") or whole rupees ("50,000 - 75,000"), whatever the question says.
        amounts = [b for o in options for b in (_range_bounds(o) or ()) if b != math.inf]
        big = any(b >= 1000 for b in amounts)
        if monthly and rupees and not big and not in_lakhs:
            raise stop(f"The unit of the monthly pay options is unclear: {options}")
        if big:
            picked = _pick_range(rupees, options)
        else:
            picked = match_option(_plain_number(lakhs), options) or _pick_range(lakhs, options)
        if picked is None:
            raise stop(f"Your saved pay did not clearly match options {options}")
        return picked

    def _saved_job(self, key: str) -> str:
        value = (self.answers.get("experience") or {}).get(key)
        return "" if is_fill_me(value) else str(value).strip()

    def _only_present_freelance_work(self) -> bool:
        """Every job on your resume is freelance work you still do, so "this role" can only be that one."""
        jobs = [e for e in (self.profile.get("experience") or []) if isinstance(e, dict)]
        return bool(jobs) and all(
            any(_SELF_EMPLOYED_RE.search(normalize_question_key(str(e.get(k)))) for k in ("role", "title", "company"))
            and re.search(r"\b(?:present|current|ongoing|now)\b", str(e.get("duration") or ""), re.I)
            for e in jobs
        )

    def _employment_answer(self, question: str, options: list[str], numeric_only: bool) -> str | None:
        """Your present job, only from the 'experience' answers you saved; None when the question is another one."""
        topic = _employment_topic(question)
        if not topic:
            return None
        status = self._saved_job("employment_status")
        freelancer = bool(_SELF_EMPLOYED_RE.search(normalize_question_key(status)))
        yes_no = self._saved_job("currently_employed")
        value: str | None = None
        if topic in ("entry", "freelance"):
            known = freelancer and (topic == "freelance" or self._only_present_freelance_work())
            value = "Yes" if known else None
            picked = _yes_no_option("Yes", options) if known else None
        elif topic in ("status", "employed", "comment"):
            picked = _freelance_option(options) if freelancer else _equal_option(status, options)
            if picked is None and yes_no.lower() in ("yes", "no"):
                picked = _yes_no_option(yes_no, options)
            wants_yes_no = topic == "employed" and _YES_NO_WORDS_RE.search(_job_question_key(question))
            value = yes_no if wants_yes_no else status or (yes_no if topic == "employed" else "")
        else:
            value = self._saved_job(_EMPLOYMENT_KEYS[topic])
            picked = _equal_option(value, options)
            if picked is None and topic == "employer" and _SELF_EMPLOYED_RE.search(normalize_question_key(value)):
                picked = _freelance_option(options)
        answer = picked if options else value
        if not answer:
            why = f"Your saved present job did not clearly match options {options}" if options and value else (
                "Your current job is not saved in data/answers.yaml; only you can say")
            raise ManualRequiredError(question, why)
        if numeric_only and _number(answer) is None:
            raise ManualRequiredError(question, "The box takes a number, but the question is about your present job")
        return answer

    def _bachelor_answer(self, question: str) -> str | None:
        """'Do you have a Bachelor's degree?' is Yes when your finished degree is one. Any extra condition is yours."""
        m = re.match(
            r"\W*(?:do\s+you\s+(?:have|hold|possess)|have\s+you\s+(?:completed|earned|obtained|received|finished|got)|"
            r"did\s+you\s+(?:complete|earn|finish))\s+(?:at\s+least\s+)?(?:an?\s+|your\s+|the\s+following\s+level\s+of\s+education\W+)?"
            r"(?:completed\s+)?(?:bachelor\W?s?\W?|undergraduate)(?:\s+degree)?\b(.*)$",
            question,
            re.I | re.S,
        )
        if not m:
            return None
        listed = [str(e.get("degree") or "") for e in (self.profile.get("education") or []) if isinstance(e, dict)]
        listed.append(str((self.answers.get("education") or {}).get("highest_degree") or ""))
        degrees = " ".join(d for d in listed if re.search(r"\bbachelor|\bb\.?\s?(?:s|sc|tech|e|a|com)\b", d, re.I)).lower()
        if not degrees or str(self._get_answer_value("education", "graduated") or "").lower() != "yes":
            return None
        rest = re.sub(r"\bor\s+(?:an?\s+)?(?:higher|above|equivalent)(?:\s+degree)?\b|\bdegree\b", " ", m.group(1).lower())
        rest = rest.strip(" ?.*:'\u2019)(")
        if not rest:
            return "Yes"
        field = re.match(r"(?:in|of)\s+(.+)", rest)
        if not field:
            return None
        names = [n.strip(" ?.*()") for n in re.split(r",|/|\bor\b", field.group(1)) if n.strip(" ?.*()")]
        if not all(_is_field_of_study(n) for n in names):
            return None  # "with 70%", "and 3+ years", "from a Tier 1 college": more than the saved degree says
        any_field = r"any\s+(?:field|discipline|stream)"
        fits = any(re.search(rf"\b{re.escape(n)}\b", degrees) or re.fullmatch(any_field, n) for n in names)
        return "Yes" if fits else None

    def _accepts_office_city(self, question: str) -> bool:
        """"Are you okay working from our <city> office?" Yes, for cities listed in logistics.onsite_ok_cities.

        Relocating and on-site work must also be saved as fine. Narrow on purpose: nothing about already living there, shifts, weekends, bonds, pay or six-day weeks.
        """
        q = question.lower()
        saved = self.answers.get("logistics") or {}
        cities = [c.strip().lower() for c in str(saved.get("onsite_ok_cities") or "").split(",") if c.strip()]
        if not (any(re.search(rf"\b{re.escape(c)}\b", q) for c in cities) and re.search(r"office|on-?site|relocat", q) and re.search(r"\b(okay|ok|comfortable|willing|able|open)\b", q)):
            return False
        if re.search(r"current|resid|living|already|based|night|shift|weekend|saturday|\b6\s*days|bond|unpaid|own (cost|expense)|without", q):
            return False
        return all(str(saved.get(k, "")).strip().lower() == "yes" for k in ("willing_to_relocate", "comfortable_onsite"))

    def _lookup_custom_question(self, question: str) -> str | None:
        custom = self.answers.get("custom_questions") or {}
        if not isinstance(custom, dict):
            return None
        norm = normalize_question_key(question)
        for k, v in custom.items():
            if normalize_question_key(str(k)) == norm and not is_fill_me(v):
                return str(v).strip()
        core = _question_core(question)
        for k, v in custom.items():
            if core and _question_core(str(k)) == core and not is_fill_me(v):
                return str(v).strip()
        return None

    def _get_answer_value(self, section: str, key: str, job_context: dict[str, Any] | None = None) -> Any:
        val = (self.answers.get(section) or {}).get(key)
        if not is_fill_me(val):
            return str(val).strip()

        edu_list = self.profile.get("education") or []
        edu0 = edu_list[0] if edu_list and isinstance(edu_list[0], dict) else {}
        certs = self.profile.get("certifications") or []
        links = [str(x).strip() for x in (self.profile.get("links") or []) if str(x).strip()]
        gh_link = next((x for x in links if "github.com" in x.lower() and x.lower().count("/") <= 2), None)
        li_link = next((x for x in links if "linkedin.com" in x.lower()), None)

        raw_phone = first_filled((self.answers.get("personal") or {}).get("phone"), self.profile.get("phone"))
        local_phone = None
        country_code = None
        if not is_fill_me(raw_phone):
            digits = re.sub(r"\D", "", str(raw_phone))
            if len(digits) >= 10:
                local_phone = digits[-10:]
            if str(raw_phone).strip().startswith("+91") or (digits.startswith("91") and len(digits) > 10):
                country_code = "+91"

        avail_sec = self.answers.get("availability") or {}
        serving_notice = None
        if str(avail_sec.get("available_immediately") or "").strip().lower() == "yes" or str(avail_sec.get("notice_period_days") or "").strip() == "0":
            serving_notice = "No"

        deg0 = str(first_filled(edu0.get("degree"), (self.answers.get("education") or {}).get("highest_degree")) or "")
        yr0 = str(first_filled((self.answers.get("education") or {}).get("graduation_year"), edu0.get("year")) or "")
        graduated_val = "Yes" if re.search(r"\b20(?:1\d|2[0-5])\b", yr0) else None
        branch_val = degree_field(deg0) or None
        plat_source = str((job_context or {}).get("platform") or "").strip() or None

        profile_fallbacks = {
            ("personal", "full_name"): self.profile.get("name"),
            ("personal", "email"): self.profile.get("email"),
            ("personal", "phone"): self.profile.get("phone"),
            ("personal", "phone_local"): local_phone,
            ("personal", "country_code"): country_code,
            ("personal", "city"): self.profile.get("location"),
            ("personal", "github_url"): f"https://{gh_link}" if gh_link and not gh_link.startswith("http") else gh_link,
            ("personal", "linkedin_url"): f"https://{li_link}" if li_link and not li_link.startswith("http") else li_link,
            ("availability", "serving_notice_period"): serving_notice,
            ("education", "institution"): edu0.get("institution"),
            ("education", "highest_degree"): edu0.get("degree"),
            ("education", "branch_of_study"): branch_val,
            ("education", "graduated"): graduated_val,
            ("education", "certifications"): "; ".join(str(c) for c in certs if str(c).strip()) if certs else None,
            ("logistics", "application_source"): plat_source or "Job Board",
        }
        fb = profile_fallbacks.get((section, key))
        if not is_fill_me(fb):
            return str(fb).strip()
        return val

    def _grounded_skill_match(self, question: str) -> str | None:
        """If question asks familiarity with a skill (or list) present in profile['skills'], return matched skill(s)."""
        m = _SKILL_FAMILIARITY_RE.match(question or "")
        if not m:
            return None
        raw_skill = re.sub(r"\b(programming|language|framework|library|tools?)\b", "", m.group(1), flags=re.I).strip(" ,.-")
        if not raw_skill:
            return None
        from jobpilot.platforms.base import is_grounded_resume_skill

        if is_grounded_resume_skill(raw_skill, self.profile):
            return raw_skill
        parts = [p.strip() for p in re.split(r"[,/&]|\band\b|\bor\b", raw_skill, flags=re.I) if p.strip()]
        matched = [p for p in parts if is_grounded_resume_skill(p, self.profile)]
        any_one = re.search(r"\bor\b", raw_skill, re.I)
        if matched and (any_one or len(matched) == len(parts)):
            return ", ".join(matched)
        if len(parts) > 1:
            raise ManualRequiredError(question=question, reason="Not every listed skill is in your profile")
        return None

    def _residence_answer(self, question: str, options: list[str]) -> str | None:
        """'Are you based in ...?' from your saved home. None when it is another question or names an unknown place."""
        places = {_place(p) for p in read_residence(question)}
        city, wider = self._home()
        if not places or not city:
            return None
        home = _place(city)
        inside = home in places or bool(wider & places) or (home in _NCR and bool(places & {"ncr", "delhi ncr"}))
        if options:
            return self._fit(question, "Yes" if inside else "No", options)
        return city if inside else f"Currently residing in {city}"

    def _mapped_answer(
        self,
        q: str,
        mapped_pair: tuple[str, str],
        options: list[str],
        job_context: dict[str, Any] | None,
        numeric_only: bool,
    ) -> str:
        """The answers.yaml value for a recognised question, in the form's own wording."""
        section, key = mapped_pair
        if section == "compensation":
            pay = self._pay_answer(q, key, options)
            if pay is not None:
                return pay
        if numeric_only and key == "notice_period":
            key = "notice_period_days"
        if options and key in ("notice_period", "notice_period_days", "earliest_start_date"):
            days = self._start_days(key)
            at_once = next((o for o in options if days == 0 and plain_words(o) in _AT_ONCE), None)
            in_days = at_once or (_join_option(days, options, "days" if key.endswith("_days") else "") if days is not None else None)
            if in_days:
                return in_days
        val = self._get_answer_value(section, key, job_context=job_context)
        if is_fill_me(val) and key == "expected_ctc_inr":
            lpa = str(self._get_answer_value(section, "expected_ctc_lpa") or "")
            if lpa.lower() == "negotiable":
                val = lpa
        if is_fill_me(val):
            raise ManualRequiredError(
                question=q,
                reason=f"Answer '{section}.{key}' is marked FILL_ME in data/answers.yaml",
            )
        val_str = str(val).strip()
        if (
            section == "compensation"
            and key in ("expected_ctc_lpa", "expected_ctc_inr")
            and (numeric_only or _requires_numeric_ctc(q))
            and not _is_numeric_value(val_str)
        ):
            raise ManualRequiredError(
                question=q,
                reason="numeric expected CTC required",
            )
        if options:
            fit = self._years_option(val_str, options, q) if key.endswith("_years") else None
            personal = self.answers.get("personal") or {}
            facts = {"city": f"{personal.get('state')} {personal.get('country')} {self.profile.get('location')}",
                     "application_source": "com jobs job portal website board site app"}.get(key, "")
            matched_opt = fit or self._option(q, val_str, options, facts=facts)
            if matched_opt is None and key in ("application_source", "institution"):
                fb_list = (
                    ("Job Board", "Online Job Portal", "Job Portal", "Other")
                    if key == "application_source"
                    else ("Other", "OTHER")
                )
                for fallback_src in fb_list:
                    matched_opt = match_option(fallback_src, options)
                    if matched_opt is not None:
                        break
            if matched_opt is None:
                raise ManualRequiredError(
                    question=q,
                    reason=f"Configured value '{val_str}' for '{section}.{key}' did not clearly match options {options}",
                )
            return matched_opt
        state = self._get_answer_value("personal", "state") if key == "city" and "state" in plain_words(q).split() else None
        return val_str if is_fill_me(state) or str(state).lower() in val_str.lower() else f"{val_str}, {state}"

    def _read_answer(
        self, q: str, reading: Reading, options: list[str], job_context: dict[str, Any] | None, numeric_only: bool
    ) -> str:
        """The saved fact a fully understood question asks for."""
        if reading.section == "job":
            title = str((job_context or {}).get("title") or "").strip()
            if title or len(options) == 1:
                return options[0] if len(options) == 1 else self._fit(q, title, options)
            raise ManualRequiredError(question=q, reason="The title of this job is not known")
        if reading.section == "personal" and reading.yes_no:  # "Do you have a LinkedIn profile?"
            link = self._mapped_answer(q, (reading.section, reading.key), [], job_context, False)
            return self._fit(q, "Yes", options, reading) if options else link
        if reading.key == "available_within":
            days = self._start_days()
            if days is None or days > reading.years[0]:
                raise ManualRequiredError(question=q, reason="Your saved notice period does not settle this")
            return self._fit(q, "Yes", options, reading)
        if reading.key == "notice_period_months":
            days = self._start_days()
            picked = None if days is None else _join_option(days, options, "months") if options else _plain_number(days / 30)
            if picked is None:
                raise ManualRequiredError(question=q, reason=f"Your saved notice period did not clearly match options {options}")
            return picked
        if reading.key.startswith("us_"):
            raise ManualRequiredError(question=q, reason="Your saved answers are about India, not the country asked about")
        if reading.section == "experience" and reading.key.endswith("_years"):
            experience = self._experience_answer(q, reading, options, job_context, numeric_only) if reading.key != "skill_years" else None
            if experience is not None:
                return experience
        if reading.key == "graduated" and reading.years:
            return self._graduated_in(q, reading, options)
        work_place = self._work_place_answer(q, reading, options)
        if work_place is not None:
            return work_place
        if reading.key == "works_without_sponsorship":
            needs, may = (str(self._get_answer_value("logistics", k) or "").lower() for k in ("require_visa_sponsorship", "work_authorization_india"))
            if needs in ("yes", "no") and may == "yes":
                return self._fit(q, "Yes" if needs == "no" else "No", options)
            raise ManualRequiredError(question=q, reason="Whether you may work without sponsorship is not saved")
        if reading.key == "accept_service_agreement_up_to_years":
            raise ManualRequiredError(question=q, reason="A service agreement of this length is not something you agreed to")
        pair = map_question_to_yaml_key(q) if reading.skill else (reading.section, reading.key)
        if pair is None:
            raise ManualRequiredError(question=q, reason="No saved fact answers this experience question")
        return self._mapped_answer(q, pair, options, job_context, numeric_only)

    def can_answer(
        self, question: str, options: list[str] | None = None, job_context: dict[str, Any] | None = None
    ) -> bool:
        """Whether your saved facts alone answer this. Never calls AI and changes nothing."""
        try:
            return self._saved_answer((question or "").strip(), options, job_context, False) is not None
        except ManualRequiredError:
            return False

    def answer_question(
        self,
        question: str,
        options: list[str] | None = None,
        job_context: dict[str, Any] | None = None,
        numeric_only: bool = False,
    ) -> str:
        """Return a safe answer for a form question, or raise ManualRequiredError (with the form's options)."""
        q = (question or "").strip()
        try:
            saved = self._saved_answer(q, options, job_context, numeric_only)
            if saved is not None:
                return saved
            if options and any(o and o.strip() for o in options):
                return self._choose_from_facts(q, [o.strip() for o in options if o and o.strip()], job_context)
            return self._write_answer(q, job_context)
        except ManualRequiredError as exc:
            exc.options = exc.options or [o.strip() for o in (options or []) if o and o.strip()]
            raise

    def _saved_answer(
        self, q: str, options: list[str] | None, job_context: dict[str, Any] | None, numeric_only: bool
    ) -> str | None:
        """The answer your saved facts give, None when only AI could try, ManualRequiredError when it must be you."""
        if not q:
            raise ManualRequiredError(question=q, reason="Empty form question label: the question could not be read")
        if is_placeholder_question(q):
            raise ManualRequiredError(question=q, reason=UNREADABLE_REASON)

        clean_options = [o.strip() for o in (options or []) if o and o.strip()]
        is_mc = bool(clean_options)

        # 1. Your own answer to this very question comes before any rule about its words.
        own_answer = self._lookup_custom_question(q)
        if own_answer is not None:
            return self._own_answer(q, own_answer, clean_options, job_context, numeric_only)

        # 2. The rules. What they leave to you may be answered by what you approved for this job, in the same words.
        approved = self.approved_answers.get(q.lower())
        try:
            answer = self._rule_answer(q, clean_options, job_context, numeric_only)
            if answer and numeric_only and (plain_words(answer) in _AT_ONCE or answer.lower() in ("yes", "no")):
                raise ManualRequiredError(question=q, reason=f"The box takes a number, but the saved answer is '{answer}'")
        except ManualRequiredError:
            fits = self._option(q, approved, clean_options) if approved and is_mc else approved
            if not fits:
                raise
            return fits
        if answer is not None or not approved:
            return answer
        return self._option(q, approved, clean_options) if is_mc else approved

    def _own_answer(
        self, q: str, own: str, options: list[str], job_context: dict[str, Any] | None, numeric_only: bool
    ) -> str:
        """The answer you saved for this question. Where it does not fit this form, a saved fact that agrees with it may."""
        if options:
            fits = self._option(q, own, options)
            if fits is None and _DURATION_RE.search(q):
                fits = self._years_option(own, options, q)
        else:
            fits = own if not numeric_only or _number(own) is not None else None
        # The words of one form's option are not the fact, and a yes said about one job's country may be false of another.
        one_option = not options and normalize_question_key(q) in (self.answers.get(CHOSEN) or {})
        one_country = means_the_jobs_country(read_question(q))
        if fits is not None and not one_option and not one_country:
            return fits
        try:
            fact = self._rule_answer(q, options, job_context, numeric_only)
            agrees = fact is not None and self._agree(own, fact if _number(own) is None else self._rule_answer(q, [], job_context, False))
        except ManualRequiredError:
            if self._in_another_country(q, job_context):
                raise
            fact, agrees = None, False
        if fact is not None and agrees:
            return fact
        if fits is not None and (fact is None or not one_country):
            return fits
        if fits is not None:
            raise ManualRequiredError(question=q, reason=f"Your saved answer '{own}' and your saved facts do not agree")
        if options:
            raise ManualRequiredError(question=q, reason=f"Saved custom answer '{own}' did not match options {options}")
        raise ManualRequiredError(question=q, reason=f"The box takes a number, but '{own}' is saved")

    @staticmethod
    def _agree(own: str, fact: str | None) -> bool:
        """Whether a saved fact may stand in for your own answer: never a Yes for a No, nor another number."""
        if fact is None or _number(own) is not None:
            return fact is not None and _number(own) == _number(fact)
        said = plain_words(own).split()[:1]
        return said not in (["yes"], ["no"]) or plain_words(fact).split()[:1] == said

    def _in_another_country(self, q: str, job: dict[str, Any] | None) -> bool:
        """A question about working or moving "there", on a job outside India: your saved facts do not reach that far."""
        reading = read_question(q)
        if reading is None or not means_the_jobs_country(reading):
            return False
        where = job_country(job)
        return where in ("abroad", "usa") or where == "unclear" and reading.key in PERMISSION_KEYS

    def _rule_answer(
        self, q: str, clean_options: list[str], job_context: dict[str, Any] | None, numeric_only: bool
    ) -> str | None:
        """A saved fact, only when every word of the question is understood. None leaves it to AI."""
        is_mc = bool(clean_options)
        reading = read_question(q, str((job_context or {}).get("company") or ""))
        if reading is not None and self._in_another_country(q, job_context):
            if job_country(job_context) != "usa" or reading.key not in PERMISSION_KEYS:
                raise ManualRequiredError(question=q, reason="Your saved answers are about India, and this job is or may be elsewhere")
            reading = about_the_us(reading)
        in_usd = False
        if reading is not None and reading.section == "compensation" and not _names_money(f"{q} {' '.join(clean_options)}"):
            where = job_country(job_context)
            in_usd = where == "usa" and reading.key.startswith("expected")
            if where in ("abroad", "usa") and not in_usd and _number(self._get_answer_value(*_pay_key(reading.key))) != 0:
                raise ManualRequiredError(question=q, reason="Your saved pay is in rupees, and this job is not in India")
        residence = self._residence_answer(q, clean_options)
        if residence is not None:
            return residence
        if self._accepts_office_city(q):
            yes = self._option(q, "Yes", clean_options) if is_mc else "Yes"
            if yes is not None:
                return yes
        if self._bachelor_answer(q) == "Yes":
            return self._fit(q, "Yes", clean_options)
        own_fact = self._own_fact_answer(q, clean_options, reading, in_usd)
        if own_fact is not None:
            return own_fact
        if in_usd:
            raise ManualRequiredError(question=q, reason="Your saved USD pay does not settle this")
        if _names_other_country(q) and _PERMISSION_RE.search(q):
            raise ManualRequiredError(question=q, reason="Your saved answers are about India, not the country asked about")
        employment = self._employment_answer(q, clean_options, numeric_only)
        if employment is not None:
            return employment
        if _EMPLOYED_BY_RE.search(q) and not _is_essay(q):
            raise ManualRequiredError(question=q, reason="Who else employs or employed you is yours to answer")
        if reading is not None:
            return self._read_answer(q, reading, clean_options, job_context, numeric_only)

        # Not understood: about your present job, your years or a saved fact, only you can say.
        if _PRESENT_JOB_RE.search(q):
            raise ManualRequiredError(question=q, reason="Not saved for your current job; only you can say")
        years_claim = _DURATION_RE.search(q) or re.search(
            r"\b(?:years?|yrs?|months?)\b.*\bexperience|\bexperience\b.*\b(?:years?|yrs?|months?)\b", q, re.I
        )
        open_text = _is_essay(q) or bool(_OPEN_TEXT_RE.search(q))
        if years_claim and not _is_essay(q):
            raise ManualRequiredError(question=q, reason="No saved fact answers this experience question")
        grounded_sk = self._grounded_skill_match(q)
        if grounded_sk:
            return self._fit(q, "Yes", clean_options) if is_mc else f"Yes, experienced with {grounded_sk}."
        if (_ABOUT_A_FACT_RE.search(q) and (is_mc or not open_text)) or (not is_mc and _is_bare_label(q)):
            raise ManualRequiredError(question=q, reason="This asks for more than your saved answers say, or for something else")

        # What is left needs AI.
        if is_mc:
            return None

        # Guard legal/contractual commitments & government IDs so Gemini never commits on user's behalf.
        if re.search(r"\b(service\s+agreement|employment\s+bond|\bbond\b|lock[\s-]*in\s+period|commit\w*\b.{0,30}\byears?|years?[\s-]*commitment|pan\s+card|aadhaar|passport\s+number|ssn|salary|ctc|stipend)\b", q, re.I):
            raise ManualRequiredError(
                question=q,
                reason="Contractual bond/agreement or government ID question requires explicit confirmation in answers.yaml",
            )

        if _IDENTITY_RE.search(q):
            raise ManualRequiredError(question=q, reason="A personal question only your own saved answer may settle")
        return None

    def _write_answer(self, q: str, job_context: dict[str, Any] | None) -> str:
        """Free text by AI, strictly grounded in the profile and your saved answers."""
        if self.ai_policy == "defer":
            self.ai_deferred.append(q)
            raise ManualRequiredError(question=q, reason="AI-written answer needs your review before submitting")
        if self.gemini is None:  # no client given means no AI, never a new one
            raise ManualRequiredError(question=q, reason="No saved answer, and AI is not in use for this question")
        client = self.gemini
        safe_answers = {
            sec: {k: v for k, v in (vals or {}).items() if not is_fill_me(v)}
            for sec, vals in self.answers.items()
            if isinstance(vals, dict) and sec not in ("compensation", CHOSEN)
        }
        prompt = (
            "Answer the following job application free-text question using ONLY the candidate profile "
            "and confirmed answers below. Synthesize concisely from the candidate's real projects, skills, "
            "certifications, links, and logistics whenever the question asks about what you are building/learning, "
            "projects, problem-solving, initiative, motivation, or availability. "
            "Only set `can_answer_from_profile` to false if the question demands an unlisted personal ID, "
            "untracked years with a specific tool, undisclosed salary figure, or unrelated personal preference.\n\n"
            f"QUESTION: {q}\n"
            f"JOB CONTEXT: {json.dumps(_plain(job_context), ensure_ascii=False)}\n"
            f"CANDIDATE PROFILE: {json.dumps(self.profile, ensure_ascii=False)}\n"
            f"CONFIRMED ANSWERS: {json.dumps(safe_answers, ensure_ascii=False)}"
        )

        try:
            res = call_json_checked(
                client,
                prompt=prompt,
                schema=FreeTextAnswer,
                system_instruction=_SYSTEM_INSTRUCTION,
                temperature=0.0,
                exclude_terms=self.exclude_terms,
            )
        except ExcludedTermError as exc:
            raise ManualRequiredError(
                question=q,
                reason=str(exc),
            ) from exc
        except GeminiAPIError as exc:
            fallback = self._fallback_free_text(q, job_context)
            if fallback is not None and not find_excluded_terms(fallback, self.exclude_terms):
                logger.warning("Gemini unavailable for %r (%s); used grounded profile fallback.", q, exc)
                self.ai_answers.append({"question": q, "answer": fallback})
                return fallback
            raise ManualRequiredError(
                question=q,
                reason=f"Gemini unavailable for free-text question: {exc}",
            ) from exc

        ans = (res.answer or "").strip()
        claims = _unsupported(ans, self.profile)
        if claims:  # one more try, told what was wrong; then it is yours to answer
            logger.warning("Form answer for %r claimed more than the resume (%s); rewriting.", q, ", ".join(claims))
            try:
                res = call_json_checked(
                    client,
                    prompt=prompt + f"\n\nYour last answer claimed things the profile does not: {', '.join(claims)}. Leave them out.",
                    schema=FreeTextAnswer,
                    system_instruction=_SYSTEM_INSTRUCTION,
                    temperature=0.0,
                    exclude_terms=self.exclude_terms,
                )
            except (ExcludedTermError, GeminiAPIError) as exc:
                raise ManualRequiredError(question=q, reason=f"Could not rewrite the answer: {exc}") from exc
            ans = (res.answer or "").strip()
            claims = _unsupported(ans, self.profile)
            if claims:
                raise ManualRequiredError(question=q, reason=f"AI answer claims more than your resume: {', '.join(claims)}")
        if not res.can_answer_from_profile or is_fill_me(ans):
            raise ManualRequiredError(
                question=q,
                reason=res.reason or "Gemini could not answer free-text question strictly from profile",
            )
        hits = find_excluded_terms(ans, self.exclude_terms)
        if hits:
            logger.error("Discarded form answer containing excluded term(s) %s for %r", hits, q)
            raise ManualRequiredError(
                question=q,
                reason=f"Generated answer contained excluded term(s) {hits}",
            )
        self.ai_answers.append({"question": q, "answer": ans})
        return ans

    def _choose_from_facts(self, q: str, options: list[str], job_context: dict[str, Any] | None) -> str:
        """Let the model pick an option only with a verbatim quote from your facts."""
        unknown = ManualRequiredError(question=q, reason=f"Unknown multiple-choice question with options {options}")
        approved = self.approved_answers.get(q.lower())
        if approved and match_option(approved, options):
            return match_option(approved, options)
        if is_sensitive_question(f"{q} {' '.join(options)}") or self.gemini is None:
            raise unknown
        claim = bool(_EXPERIENCE_CLAIM_RE.search(q))
        if claim and _MANUAL_CLAIM_RE.search(f"{q} {' '.join(options)}"):
            raise unknown
        if self.ai_policy == "defer":
            self.ai_deferred.append(q)
            raise ManualRequiredError(question=q, reason="AI-chosen answer needs your review before submitting")
        facts = json.dumps(
            {
                "profile": self.profile,
                "answers": {
                    sec: {k: v for k, v in vals.items() if not is_fill_me(v)}
                    for sec, vals in self.answers.items()
                    if isinstance(vals, dict) and sec not in ("compensation", CHOSEN)
                },
            },
            ensure_ascii=False,
        )
        numbered = "\n".join(f"{i}: {o}" for i, o in enumerate(options))
        try:
            res = call_json_checked(
                self.gemini,
                prompt=(
                    "Pick the option the candidate facts prove. Return its index and copy the proving text "
                    "verbatim from the facts into evidence. Return index -1 if the facts do not prove one.\n\n"
                    f"QUESTION: {q}\nOPTIONS:\n{numbered}\nFACTS: {facts}"
                ),
                schema=ChoiceAnswer,
                system_instruction="Never guess. Missing information means index -1.",
                temperature=0.0,
                exclude_terms=self.exclude_terms,
            )
            index, evidence = int(res.index), str(res.evidence or "").strip()
        except Exception as exc:
            raise unknown from exc
        if not (0 <= index < len(options)) or len(evidence) < 4 or evidence.lower() in ("true", "false") or evidence not in facts:
            raise unknown
        choice = options[index]
        if claim:
            # Only a "Yes" for skills that are all on the resume; absence never proves a "No".
            named = re.search(r"\b(?:with|in|of|to|used|built)\s+(.+?)[\?\.\!:]*$", q, re.I)
            from jobpilot.platforms.base import is_grounded_resume_skill

            skills = [p.strip() for p in re.split(r"[,/&]|\band\b", named.group(1), flags=re.I) if p.strip()] if named else []
            if not choice.lower().startswith("yes") or not skills:
                raise unknown
            if not all(is_grounded_resume_skill(p, self.profile) for p in skills):
                raise unknown
        self.ai_answers.append({"question": q, "answer": choice})
        return choice

    def _fallback_free_text(self, question: str, job_context: dict[str, Any] | None = None) -> str | None:
        """Deterministic profile-grounded fallback when Gemini is temporarily unavailable."""
        ql = (question or "").lower()
        name = (self.profile.get("name") or "").strip()
        summary = (self.profile.get("summary") or "").strip()
        skills = [str(s).strip() for s in (self.profile.get("skills") or []) if str(s).strip()]
        certs = [str(c).strip() for c in (self.profile.get("certifications") or []) if str(c).strip()]
        projects = [p for p in (self.profile.get("projects") or []) if isinstance(p, dict)]
        links = [str(x).strip() for x in (self.profile.get("links") or []) if str(x).strip()]
        personal_ans = self.answers.get("personal") or {}
        avail_ans = self.answers.get("availability") or {}
        log_ans = self.answers.get("logistics") or {}

        proj0 = projects[0] if projects else {}
        proj_name = str(proj0.get("name") or "").strip()
        proj_desc = str(proj0.get("description") or "").strip()
        proj_stack = ", ".join(str(t).strip() for t in (proj0.get("tech_stack") or [])[:6] if str(t).strip())
        proj_highlights = [str(h).strip() for h in (proj0.get("highlights") or []) if str(h).strip()]
        own_github = personal_ans.get("github_url")
        github_url = str((None if is_fill_me(own_github) else own_github) or next((f"https://{x}" if not x.startswith("http") else x for x in links if "github.com" in x.lower()), "")).strip()
        live_proj_url = project_link(proj0, self.profile)
        if "github.com" in live_proj_url.lower():
            live_proj_url = ""
        company = ((job_context or {}).get("company") or "").strip()
        title = ((job_context or {}).get("title") or "").strip()

        def _project_narrative() -> str | None:
            if not proj_name and not summary:
                return None
            parts: list[str] = []
            if github_url:
                parts.append(f"GitHub: {github_url}" + (f" | Live project: {live_proj_url}" if live_proj_url else ""))
            if proj_name:
                stack_note = f" ({proj_stack})" if proj_stack else ""
                desc_note = f": {proj_desc}" if proj_desc else ""
                parts.append(f"Built {proj_name}{stack_note}{desc_note}")
                if proj_highlights:
                    parts.append(" ".join(proj_highlights[:2]))
            elif summary:
                parts.append(summary)
            return " ".join(parts).strip() or None

        # 1. Strongest project / GitHub / initiative / technical challenge questions
        if any(k in ql for k in ("github", "project", "initiative", "difficult problem", "challenge", "outcome", "proud", "built", "architecture")):
            narrative = _project_narrative()
            if narrative:
                if certs and ("learn" in ql or "initiative" in ql):
                    return f"{narrative} Completed {certs[0]} and apply RAG, LangChain, and LangGraph workflows."
                return narrative

        # 2. Currently building or learning questions
        if any(k in ql for k in ("building", "learning", "right now", "no one asked", "working on", "curious")):
            parts = []
            if proj_name:
                parts.append(f"Building and iterating on {proj_name}" + (f" ({proj_stack})" if proj_stack else ""))
            if certs:
                topic = "applied Generative AI skills" if uses_ai_wording(self.roles, title) else "my skills"
                parts.append(f"deepening {topic} via {certs[0]}")
            ai_stack = [s for s in skills if any(t in s.lower() for t in ("rag", "langchain", "langgraph", "llm", "prompt", "python"))]
            if ai_stack:
                parts.append(f"focusing on {', '.join(ai_stack[:5])}")
            if parts:
                return "; ".join(parts) + "."
            if summary:
                return summary

        # 3. Compound availability + relocation commitment questions
        if any(k in ql for k in ("joining", "earliest", "commit", "full-time", "in-office", "months")) and (
            not is_fill_me(avail_ans.get("earliest_start_date")) or not is_fill_me(avail_ans.get("notice_period"))
        ):
            saved_start = (avail_ans.get("earliest_start_date"), avail_ans.get("notice_period"))
            start = next(str(v).strip() for v in saved_start if not is_fill_me(v))
            reloc = log_ans.get("willing_to_relocate")  # said only when you saved it
            return f"Earliest start date: {start}." + ("" if is_fill_me(reloc) else f" Willing to relocate: {reloc}.")

        # 4. Motivation / cover / bio / why us questions
        if any(k in ql for k in ("why", "excite", "interest", "motivat", "about yourself", "cover", "bio", "introduce")):
            if summary:
                prefix = f"For the {title} role" + (f" at {company}" if company else "") + ": " if title else ""
                return f"{prefix}{summary}"
            if name and skills:
                return f"I am {name}, experienced in {', '.join(skills[:6])}."

        # 5. Skills / stack questions
        if skills and any(k in ql for k in ("skill", "tech stack", "framework", "language", "tools")):
            return ", ".join(skills[:12])
        return None
