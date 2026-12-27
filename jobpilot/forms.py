"""Application form question mapper using data/answers.yaml (including custom_questions) and Gemini."""

from __future__ import annotations

import json
import re
from typing import Any

from pydantic import BaseModel

from jobpilot.facts import claimed, degree_field, degree_label, graduation_year, join_words, project_live_link
from jobpilot.config import first_filled, get_exclude_terms, is_fill_me
from jobpilot.gemini_client import (
    ExcludedTermError,
    GeminiAPIError,
    GeminiClient,
    call_json_checked,
    find_excluded_terms,
)
from jobpilot.logger import get_logger
from jobpilot.matcher import uses_ai_wording

logger = get_logger("forms")


class ManualRequiredError(Exception):
    """Raised when a question cannot be answered safely without guessing."""

    def __init__(self, question: str, reason: str) -> None:
        self.question = question
        self.reason = reason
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
    r"salary|ctc|compensation|stipend|package|clearance|shifts?|days?\s+(?:a|per)\s+week|\d[\s-]*days?|weekends?|commut\w*|"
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


_GENERAL_EXPERIENCE_WORDS = frozenset(
    "a additional an and any are as at corporate current currently date do domain employment enter experience field "
    "for full fulltime graduation have how in industry is job many months number of on our overall please post "
    "professional relevant required role similar the this of select choose specify provide mention total time to total what with work working years year yrs you your".split()
)
_WORK_MODE_RE = re.compile(r"\b(?:remote\w*|hybrid|on-?site|in-?office|relocat\w*)\b", re.I)
_PAST_CLAIM_RE = re.compile(r"\b(?:experience[d]?|manag\w+|led|lead(?:ing)?|built|have\s+you)\b", re.I)
_WILLING_RE = re.compile(r"\b(?:comfortable|willing|open|ok(?:ay)?|able|ready|prefer\w*)\b", re.I)


def _is_past_work_mode_claim(question: str) -> bool:
    """'Experience managing remote teams' is not 'are you comfortable working remotely'."""
    return bool(_WORK_MODE_RE.search(question) and _PAST_CLAIM_RE.search(question) and not _WILLING_RE.search(question))


def _is_specific_experience(question: str) -> bool:
    """Years asked about a particular skill or activity, which a total does not answer."""
    if not re.search(r"\b(?:years?|yrs?|months?|experience)\b", question, re.I):
        return False
    words = re.findall(r"[a-z+#]+", question.lower().replace("full-time", "fulltime"))
    return any(w not in _GENERAL_EXPERIENCE_WORDS for w in words)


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


def should_tick_checkbox(label: str, required: bool, form_answerer: Any) -> bool:
    """Tick plain consent or your own saved yes. Claims and required boxes otherwise go to you."""
    if _ROBOT_RE.search(label or ""):
        raise ManualRequiredError("", ROBOT_CHECK_REASON)
    if is_plain_consent(label):
        return True
    lookup = getattr(form_answerer, "_lookup_custom_question", None)
    saved = lookup(label) if lookup and label else None
    if isinstance(saved, str):
        return saved.strip().lower().startswith("yes")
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


_QUESTION_MAP: list[tuple[re.Pattern[str], tuple[str, str]]] = [
    (re.compile(r"\b(current|present)\s*(job\s*title|designation)\b", re.I), ("experience", "current_title")),
    (re.compile(r"\bfirst\s*name\b", re.I), ("personal", "first_name")),
    (re.compile(r"\blast\s*name\b|\bsurname\b", re.I), ("personal", "last_name")),
    (re.compile(r"\bfull\s*name\b|\byour\s*name\b", re.I), ("personal", "full_name")),
    (re.compile(r"\b(salutation|name\s*prefix)\b", re.I), ("personal", "salutation")),
    (re.compile(r"\be-?mail\b", re.I), ("personal", "email")),
    (re.compile(r"\b(without\s*country|excluding\s*country|local\s*(?:phone|mobile)|10[\s-]*digit|(?:phone|whatsapp).*?_number)\b", re.I), ("personal", "phone_local")),
    (re.compile(r"\bcountry\s*(?:dial\s*)?code\b", re.I), ("personal", "country_code")),
    (re.compile(r"\b(phone|mobile|contact\s*number|whatsapp)\b", re.I), ("personal", "phone")),
    (re.compile(r"\blinkedin\b", re.I), ("personal", "linkedin_url")),
    (re.compile(r"\bgithub\b", re.I), ("personal", "github_url")),
    (re.compile(r"\b(portfolio|website|personal\s*site)\b", re.I), ("personal", "portfolio_url")),
    (re.compile(r"\bpreferred\s*(?:work\s*)?locations?\b", re.I), ("logistics", "preferred_locations")),
    (re.compile(r"\bcountry\b", re.I), ("personal", "country")),
    (re.compile(r"\b(state|province)\b", re.I), ("personal", "state")),
    (re.compile(r"\b(city|current\s*city|current\s*location|where\s*are\s*you\s*(?:located|based)|based\s*in)\b|^\s*location\b|\byour\s+location\b", re.I), ("personal", "city")),
    (re.compile(r"\bpython\b.*\byear|\byear.*\bpython\b", re.I), ("experience", "python_years")),
    (re.compile(r"\bsql\b.*\byear|\byear.*\bsql\b", re.I), ("experience", "sql_years")),
    (re.compile(r"\b(ml|machine\s*learning)\b.*\byear|\byear.*\b(ml|machine\s*learning)\b", re.I), ("experience", "ml_years")),
    (re.compile(r"\b(relevant\s*experience|years\s*of\s*relevant)\b", re.I), ("experience", "relevant_years")),
    (re.compile(r"\b(total(?:\s+\w+){0,2}\s+experience|years?\s+of(?:\s+\w+)?\s+experience|(?:additional\s+)?months?\s+of\s+experience|work\s*experience|how\s*many\s*years)\b", re.I), ("experience", "total_years")),
    (re.compile(r"\b(fresher|recent\s*graduate)\b", re.I), ("experience", "is_fresher")),
    (re.compile(r"\b(current\s*ctc|current\s*salary|present\s*ctc|current\s*compensation)\b", re.I), ("compensation", "current_ctc_lpa")),
    (re.compile(r"\b(expected\s*ctc|expected\s*salary|desired\s*salary|salary\s*expectation)\b", re.I), ("compensation", "expected_ctc_lpa")),
    (re.compile(r"\b(?:are\s+you\s+)?(?:currently\s+)?(?:serving|on)\s+(?:a\s+|your\s+)?notice\s*period\b", re.I), ("availability", "serving_notice_period")),
    (re.compile(r"\bnotice\s*period\b.*\bdays\b", re.I), ("availability", "notice_period_days")),
    (re.compile(r"\bnotice(?:\s*period)?\b|\bhow\s*soon\s*can\s*you\s*join\b", re.I), ("availability", "notice_period")),
    (re.compile(r"\bearliest\s*(?:start|availab)|when\s*(?:is|are)\s*your\s*earliest|\bstart\s*date\b|\bjoining\s*date\b", re.I), ("availability", "earliest_start_date")),
    (re.compile(r"\b(immediately\s*available|join\s*immediately|available\s*immediately)\b", re.I), ("availability", "available_immediately")),
    (re.compile(r"\bhow\s+(?:did|do)\s+you\s+(?:hear|know|learn|find\s+out)\s+about\b", re.I), ("logistics", "application_source")),
    (re.compile(r"\b(relocate|relocation)\b", re.I), ("logistics", "willing_to_relocate")),
    (re.compile(r"\b(visa|sponsorship)\b", re.I), ("logistics", "require_visa_sponsorship")),
    (re.compile(r"\b(work\s*authorization|authorized\s*to\s*work|legally\s*eligible|right\s*to\s*work)\b", re.I), ("logistics", "work_authorization_india")),
    (re.compile(r"\bremote\b", re.I), ("logistics", "comfortable_remote")),
    (re.compile(r"\bhybrid\b", re.I), ("logistics", "comfortable_hybrid")),
    (re.compile(r"\b(on-?site|in-?office)\b", re.I), ("logistics", "comfortable_onsite")),
    (re.compile(r"\b(university|college|institution|school\s*name)\b", re.I), ("education", "institution")),
    (re.compile(r"\b(certifications?|courses?)\b", re.I), ("education", "certifications")),
    (re.compile(r"\b(have\s+you\s+completed\s+(?:your\s+)?graduation|completed\s+graduation|graduation\s+status|already\s+graduated)\b", re.I), ("education", "graduated")),
    (re.compile(r"\b(branch(?:\s+of\s+study)?|specialization|major|stream|field\s+of\s+study)\b", re.I), ("education", "branch_of_study")),
    (re.compile(r"\b(graduation\s*year|year\s*of\s*(?:graduation|passing)|passing\s*year)\b", re.I), ("education", "graduation_year")),
    (re.compile(r"\b(highest\s*degree|qualification|education\s*level|degree)\b", re.I), ("education", "highest_degree")),
]

_SKILL_FAMILIARITY_RE = re.compile(
    r"\b(?:are\s+you\s+(?:familiar|comfortable|experienced|proficient)\s+with|"
    r"do\s+you\s+have\s+(?:hands-on\s+|working\s+)?(?:knowledge\s*/\s*experience|knowledge|experience)\s+(?:of|with|in))\s+(.+?)[\?\.\!]*$",
    re.I,
)


_ESSAY_QUESTION_RE = re.compile(
    r"\b(explain|describe|tell\s+us|strongest\s+project|challenge|initiative|building|learning|no\s+one\s+asked|why\s+(?:are\s+you|do\s+you|should|this)|what\s+interests\s+you)\b",
    re.I,
)


def normalize_question_key(question: str) -> str:
    """Normalize a question string for custom_questions lookup/storage."""
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]+", " ", (question or "").lower())).strip()


def map_question_to_yaml_key(question: str) -> tuple[str, str] | None:
    """Return (section, key) if the question matches a standard answers.yaml field."""
    raw = (question or "").strip()
    if _ESSAY_QUESTION_RE.search(raw):
        return None
    normalized = re.sub(r"([a-z])([A-Z])", r"\1 \2", raw)
    normalized = re.sub(r"[_-]+", " ", normalized)
    for pattern, key_pair in _QUESTION_MAP:
        if pattern.search(raw) or pattern.search(normalized):
            section, key = key_pair
            if key in ("total_years", "relevant_years") and _is_specific_experience(normalized):
                return None
            if section == "logistics" and _is_past_work_mode_claim(raw):
                return None
            if (
                section == "compensation"
                and re.search(r"\b(inr|rupees?|per\s*annum)\b|\u20b9", raw, re.I)
                and not re.search(r"\b(lpa|lakhs?|lacs?)\b", raw, re.I)
            ):
                key = key.replace("_lpa", "_inr")  # never put an LPA figure in a rupee field
            return section, key
    return None


def save_manual_answer(answers: dict[str, Any], question: str, answer_value: str) -> dict[str, Any]:
    """Store a user-supplied answer back into the answers structure for future runs."""
    mapped = map_question_to_yaml_key(question)
    clean_val = answer_value.strip()
    if mapped is not None:
        sec, key = mapped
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

    def _match_option(self, mapped_value: str, options: list[str]) -> str | None:
        clean_options = [o.strip() for o in options if o and o.strip()]
        val_lower = mapped_value.strip().lower()

        for opt in clean_options:
            if opt.lower() == val_lower:
                return opt

        if val_lower in ("yes", "true", "y"):
            for opt in clean_options:
                ol = opt.lower()
                if ol in ("yes", "true", "i am", "authorized", "willing") or (
                    (ol.startswith(("yes,", "yes ", "yes-")) or "i am authorized" in ol or "willing to relocate" in ol)
                    and "not " not in ol
                ):
                    return opt
        if val_lower in ("no", "false", "n"):
            for opt in clean_options:
                ol = opt.lower()
                if ol in ("no", "false", "not required", "no sponsorship required") or (
                    ol.startswith(("no,", "no ", "no-")) or "do not require" in ol or "no sponsorship" in ol
                ):
                    return opt

        # Salary bands ("Less than 3 LPA", "3 - 6 LPA"): pick the one holding the saved number.
        if re.fullmatch(r"\d+(\.\d+)?", val_lower):
            amount = float(val_lower)
            for opt in clean_options:
                ol = opt.lower().replace("–", "-").replace("—", "-")
                if not re.search(r"\b(lpa|lakhs?|lacs?)\b", ol):
                    continue
                below = re.search(r"(?:less than|below|under|upto|up to|<)\s*(\d+(?:\.\d+)?)", ol)
                if below and amount < float(below.group(1)):
                    return opt
                band = re.search(r"(\d+(?:\.\d+)?)\s*(?:-|to)\s*(\d+(?:\.\d+)?)", ol)
                if band and float(band.group(1)) <= amount < float(band.group(2)):
                    return opt

        if val_lower.isdigit():
            for opt in clean_options:
                ol = opt.lower().replace("–", "-").replace("—", "-")
                if re.fullmatch(rf"{re.escape(val_lower)}(\s*(years?|yrs?|months?|mos?|days?))?", ol):
                    return opt
                if val_lower == "0" and (
                    re.search(r"(?:^|\b)(?:0\s*(?:-|to)\s*1\s*(?:years?|yrs?)|<\s*1\s*(?:years?|yrs?)|less\s+than\s+(?:1|a)\s+year|fresher|immediate)(?:\b|$)", ol)
                ):
                    return opt
                if val_lower != "0":
                    num = int(val_lower)
                    m_rng = re.search(r"\b(\d+)\s*(?:-|to)\s*(\d+)\s*(?:years?|yrs?)\b", ol)
                    if m_rng and int(m_rng.group(1)) <= num <= int(m_rng.group(2)):
                        return opt

        if val_lower in ("immediate", "immediately"):
            for opt in clean_options:
                ol = opt.lower()
                if ol in ("immediate", "immediately", "immediate joiner", "immediately available", "available immediately", "0 days", "asap", "now"):
                    return opt

        if any(k in val_lower for k in ("b.s", "b.sc", "bachelor", "b.tech", "b.e")):
            for opt in clean_options:
                ol = opt.lower()
                if any(k in ol for k in ("bachelor", "b.s", "b.sc", "undergraduate")):
                    return opt

        if len(val_lower.rstrip(".")) >= 2 and val_lower.startswith(("mr", "ms", "mrs")):
            stem = val_lower.rstrip(".")
            for opt in clean_options:
                if opt.lower().rstrip(".") == stem:
                    return opt

        if val_lower.startswith("+") or val_lower.isdigit():
            code = val_lower.lstrip("+")
            for opt in clean_options:
                if f"+{code}" in opt.lower():
                    return opt

        if len(val_lower) >= 3:
            for opt in clean_options:
                ol = opt.lower()
                if re.search(rf"(?<![a-z0-9]){re.escape(val_lower)}(?![a-z0-9])", ol):
                    return opt

        return None

    def _grounded_skill_match(self, question: str) -> str | None:
        """If question asks familiarity with a skill (or list) present in profile['skills'], return matched skill(s)."""
        m = _SKILL_FAMILIARITY_RE.search(question or "")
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

    def _residence_region_answer(self, question: str, options: list[str] | None) -> str | None:
        """Answer current-residence MCQs from the confirmed candidate city, or None if not derivable."""
        m = re.search(
            r"\b(?:currently\s+)?(?:residing|living|located|based)\s+in\b\s*(.+?)(?:\s+region\b|\?|$)",
            question or "",
            re.I,
        )
        if not m:
            return None
        region_text = re.sub(r"^\s*the\s+", "", m.group(1).strip(" .?"), flags=re.I)

        personal = self.answers.get("personal") or {}
        city_raw = str(personal.get("city") or "").strip()
        if is_fill_me(city_raw):
            loc = str(self.profile.get("location") or "").strip()
            city_raw = loc.split(",")[0].strip() if loc and not is_fill_me(loc) else ""
        if is_fill_me(city_raw):
            return None
        cand_city = re.sub(r"[^a-z0-9 ]", " ", city_raw.lower()).strip()
        cand_city = re.sub(r"\s+", " ", cand_city)
        if not cand_city:
            return None

        regions = [
            re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", part.lower())).strip()
            for part in re.split(r",|\bor\b|/", region_text, flags=re.I)
        ]
        regions = [r for r in regions if r and r not in ("region", "area")]
        if not regions:
            return None

        wider = {str(personal.get(k) or "").strip().lower() for k in ("state", "country")}
        wider |= {p.strip().lower() for p in str(self.profile.get("location") or "").split(",")[1:]}
        in_region = any(cand_city == r or cand_city in r or r in cand_city or r in wider for r in regions)
        if options:
            return self._match_option("Yes" if in_region else "No", options)
        return city_raw if in_region else f"Currently residing in {city_raw}"

    def answer_question(
        self,
        question: str,
        options: list[str] | None = None,
        job_context: dict[str, Any] | None = None,
        numeric_only: bool = False,
    ) -> str:
        """Return a safe answer for a form question, or raise ManualRequiredError."""
        q = (question or "").strip()
        if not q:
            raise ManualRequiredError(question=q, reason="Empty form question label")

        is_mc = bool(options and len([o for o in options if o.strip()]) > 0)

        own_answer = self._lookup_custom_question(q)
        other_country = _names_other_country(q) and bool(_PERMISSION_RE.search(q))
        if other_country and own_answer is None:
            raise ManualRequiredError(question=q, reason="Your saved answers are about India, not the country asked about")

        # "Are you based in India?" is a yes/no about residence, not a request for the city name.
        if own_answer is None and re.match(r"\s*are\s+you\b", q, re.I) and not re.search(r"relocat", q, re.I):
            residence_ans = self._residence_region_answer(q, options if is_mc else None)
            if residence_ans is not None:
                return residence_ans

        if own_answer is None and self._accepts_office_city(q):
            yes = self._match_option("Yes", options or []) if is_mc else "Yes"
            if yes is not None:
                return yes

        # 1. Check standard mapped answers.yaml keys.
        mapped_pair = None if other_country else map_question_to_yaml_key(q)
        if mapped_pair is not None:
            section, key = mapped_pair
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
            if is_mc:
                matched_opt = self._match_option(val_str, options or [])
                if matched_opt is None and key in ("application_source", "institution"):
                    fb_list = (
                        ("Job Board", "Online Job Portal", "Job Portal", "Company Website", "Other")
                        if key == "application_source"
                        else ("Other", "OTHER")
                    )
                    for fallback_src in fb_list:
                        matched_opt = self._match_option(fallback_src, options or [])
                        if matched_opt is not None:
                            break
                if matched_opt is None:
                    raise ManualRequiredError(
                        question=q,
                        reason=f"Configured value '{val_str}' for '{section}.{key}' did not clearly match options {options}",
                    )
                return matched_opt
            return val_str

        # 2. Check user-provided custom_questions saved from Dashboard.
        custom_ans = self._lookup_custom_question(q)
        if custom_ans is not None:
            if is_mc:
                matched_opt = self._match_option(custom_ans, options or [])
                if matched_opt is not None:
                    return matched_opt
                raise ManualRequiredError(
                    question=q,
                    reason=f"Saved custom answer '{custom_ans}' did not match options {options}",
                )
            return custom_ans

        years_claim = re.search(r"\b(?:years?|yrs?|months?)\b.*\bexperience|\bexperience\b.*\b(?:years?|yrs?|months?)\b|how\s+many\s+(?:years|months)", q, re.I)
        if (years_claim and _is_specific_experience(q) and not _ESSAY_QUESTION_RE.search(q)) or _is_past_work_mode_claim(q):
            raise ManualRequiredError(question=q, reason="No saved fact answers this experience question")

        # 2b. Check profile-grounded skill familiarity questions (e.g. "Are you familiar with Python programming?").
        grounded_sk = self._grounded_skill_match(q)
        if grounded_sk:
            if is_mc:
                matched_opt = self._match_option("Yes", options or [])
                if matched_opt is not None:
                    return matched_opt
            else:
                return f"Yes, experienced with {grounded_sk}."

        # 2c. Position / role applied for
        # "Current job title" asks about the candidate, never about the job applied to.
        if re.search(r"\b(position|role|job)\s*(?:applied\s*for|applying\s*for|title)\b", q, re.I) and not re.search(
            r"\b(current|present|previous|last)\b", q, re.I
        ):
            clean_opts = [o.strip() for o in (options or []) if o and o.strip()]
            job_title = str((job_context or {}).get("title") or "").strip()
            if clean_opts:
                if job_title:
                    m_title = self._match_option(job_title, clean_opts)
                    if m_title:
                        return m_title
                if len(clean_opts) == 1:
                    return clean_opts[0]
            elif job_title:
                return job_title

        # 2d. Current-residence region question grounded in the confirmed profile city
        # (e.g. "Are you currently residing in Noida, Greater Noida or Ghaziabad region?").
        # Derived strictly from personal.city / profile location; relocation willingness
        # is never treated as current residence.
        residence_ans = self._residence_region_answer(q, options if is_mc else None)
        if residence_ans is not None:
            return residence_ans

        # 3. Unknown multiple-choice question: NEVER guess.
        if is_mc:
            return self._choose_from_facts(q, [o.strip() for o in (options or []) if o.strip()], job_context)

        # Guard legal/contractual commitments & government IDs so Gemini never commits on user's behalf.
        if re.search(r"\b(service\s+agreement|employment\s+bond|\bbond\b|lock[\s-]*in\s+period|pan\s+card|aadhaar|passport\s+number|ssn|salary|ctc|stipend)\b", q, re.I):
            raise ManualRequiredError(
                question=q,
                reason="Contractual bond/agreement or government ID question requires explicit confirmation in answers.yaml",
            )

        # 4. Free-text question: Gemini strictly grounded in profile + non-FILL_ME answers.
        approved = self.approved_answers.get(q.lower())
        if approved:
            return approved
        if self.ai_policy == "defer":
            self.ai_deferred.append(q)
            raise ManualRequiredError(question=q, reason="AI-written answer needs your review before submitting")
        client = self.gemini or GeminiClient()
        safe_answers = {
            sec: {k: v for k, v in (vals or {}).items() if not is_fill_me(v)}
            for sec, vals in self.answers.items()
            if isinstance(vals, dict) and sec != "compensation"
        }
        prompt = (
            "Answer the following job application free-text question using ONLY the candidate profile "
            "and confirmed answers below. Synthesize concisely from the candidate's real projects, skills, "
            "certifications, links, and logistics whenever the question asks about what you are building/learning, "
            "projects, problem-solving, initiative, motivation, or availability. "
            "Only set `can_answer_from_profile` to false if the question demands an unlisted personal ID, "
            "untracked years with a specific tool, undisclosed salary figure, or unrelated personal preference.\n\n"
            f"QUESTION: {q}\n"
            f"JOB CONTEXT: {json.dumps(job_context or {}, ensure_ascii=False)}\n"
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
        if approved and self._match_option(approved, options):
            return self._match_option(approved, options)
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
                    if isinstance(vals, dict) and sec != "compensation"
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
        live_proj_url = project_live_link(self.profile)
        if live_proj_url and not live_proj_url.startswith("http"):
            live_proj_url = f"https://{live_proj_url}"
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
                    used = claimed(self.profile, ["RAG", "LangChain", "LangGraph"])
                    tail = f" and apply {join_words(used)} workflows" if used else ""
                    return f"{narrative} Completed {certs[0]}{tail}."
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
            reloc = log_ans.get("willing_to_relocate")
            suffix = "" if is_fill_me(reloc) else f" Willing to relocate: {str(reloc).strip()}."
            return f"Earliest start date: {start}.{suffix}"

        # 4. Motivation / cover / bio / why us questions
        if any(k in ql for k in ("why", "excite", "interest", "motivat", "about yourself", "cover", "bio", "introduce")):
            if summary:
                prefix = f"For the {title} role" + (f" at {company}" if company else "") + ": " if title else ""
                return f"{prefix}{summary}"
            if name and skills:
                edu = (self.profile.get("education") or [{}])[0]
                degree = degree_label(edu.get("degree") or "").replace(" in ", " ", 1)
                year = graduation_year(self.profile)
                grad = f" a {degree}" + (f" ({year})" if year else "") + " graduate" if degree else ""
                lead = f"I am {name},{grad}" if grad else f"I am {name},"
                return f"{lead} experienced in {', '.join(skills[:6])}."

        # 5. Skills / stack questions
        if any(k in ql for k in ("skill", "tech stack", "framework", "language", "tools")):
            if skills:
                return ", ".join(skills[:12])
        return None
