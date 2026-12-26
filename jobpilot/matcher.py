"""Smarter job matching: seniority, staffing spam, 30-day cooldown, cross-platform dedup, and Gemini scoring."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, Field

from jobpilot.gemini_client import GeminiAPIError, GeminiClient
from jobpilot.logger import get_logger
from jobpilot.outcomes import applied_with_outcomes, outcome_cfg, score_adjustment
from jobpilot.roles import AI_TITLE_HINT_RE as _AI_TITLE_HINT_RE
from jobpilot.roles import configured_roles, non_ai_roles, roles_without_ai_words, title_matches_role
from jobpilot.tracker import JobTracker

logger = get_logger("matcher")

DEFAULT_SENIOR_TITLE_KEYWORDS = [
    "senior",
    "sr.",
    "sr ",
    "lead",
    "staff",
    "principal",
    "architect",
    "manager",
    "director",
    "head of",
    "vp",
    "vice president",
    "iii",
    "iv",
    "level 3",
    "level 4",
]

# Executive titles are never entry-level, whatever list config.yaml supplies ("cheif" is a common typo).
EXECUTIVE_TITLE_KEYWORDS = (
    "chief", "cheif", "cto", "ceo", "coo", "cio", "cfo", "cmo", "cpo", "caio",
    "co-founder", "cofounder", "president", "managing director",
)

DEFAULT_STAFFING_SPAM_KEYWORDS = [
    "bench sales",
    "corp to corp",
    "c2c",
    "w2 only",
    "unpaid training",
    "training cum placement",
    "pay after placement",
    "registration fee",
    "security deposit",
    "us it recruiter",
    "opt/cpt",
]

DEFAULT_EXCLUDE_TITLE_TERMS = [
    "data analyst",
    "business analyst",
    "data scientist",
    "bi developer",
    "power bi",
    "data engineer",
    "machine learning engineer",
    "computer vision",
    "sales",
    "recruiter",
]

DEFAULT_NON_AI_TITLE_TERMS = (
    "technical support",
    "customer support",
    "tech support",
    "application support",
    "production support",
    "l1 support",
    "l2 support",
    "helpdesk",
    "service desk",
    "manual tester",
    "qa engineer",
    "quality assurance",
    "automation tester",
    "testing engineer",
    "devops engineer",
    "site reliability",
    "network engineer",
    "system administrator",
    "sap ",
    "salesforce",
    "mainframe",
    "php developer",
    "wordpress",
    "telecaller",
    "accountant",
    "human resources",
    "talent acquisition",
    "graphic designer",
    "ui/ux designer",
    "ui designer",
    "ux designer",
    "business development",
)

_AI_DESC_RELEVANCE_RE = re.compile(
    r"(?<![a-z0-9])("
    r"generative\s+ai|genai|llms?|large\s+language\s+models?|"
    r"rag|retrieval[\s-]+augmented|langchain|langgraph|"
    r"prompt\s+engineering|agentic|ai\s+agents?|multi[\s-]?agent|"
    r"openai|anthropic|gemini\s+api|hugging\s*face|vector\s+(?:database|db|store|search)|"
    r"pinecone|chromadb|weaviate|pgvector|fine[\s-]+tuning|embeddings?|"
    r"nlp|natural\s+language\s+processing|mlops|pytorch|tensorflow|"
    r"ai/ml|ai\s+features?|ai\s+pipeline|ai\s+workflows?|ai\s+applications?|artificial\s+intelligence"
    r")(?![a-z0-9])",
    re.I,
)


class MatchEvaluation(BaseModel):
    score: int = Field(ge=0, le=100)
    years_required: float = Field(ge=0.0)
    reason: str
    matched_skills: list[str] = Field(default_factory=list)
    missing_skills: list[str] = Field(default_factory=list)


@dataclass
class MatchDecision:
    score: int | None
    years_required: float | None
    reason: str
    status: str  # "queued" or "skipped"
    notes: str
    skip_category: str
    matched_skills: list[str]
    missing_skills: list[str]


_SYSTEM_INSTRUCTION = (
    "You are an objective technical recruiter evaluating an entry-level candidate for AI/Generative AI engineering roles "
    "(LLMs, RAG, LangChain, LangGraph, prompt engineering, Python, and full-stack applications with AI features). "
    "Score fit strictly against the provided candidate profile JSON. Never assume the candidate has skills or experience not listed. "
    "Extract the minimum years of experience required by the posting as a number (0 if fresher/entry-level or not stated)."
)

_ROLE_SYSTEM_INSTRUCTION = (
    "You are an objective recruiter evaluating a candidate for the roles they are looking for. "
    "Score fit strictly against the provided candidate profile JSON. Never assume the candidate has skills or experience not listed. "
    "Extract the minimum years of experience required by the posting as a number (0 if fresher/entry-level or not stated)."
)


def keywords_not_asked_for(keywords: list[str], config: dict[str, Any] | None) -> list[str]:
    """Drop title keywords that are part of a role in search.roles without AI words: you asked for that role."""
    asked = roles_without_ai_words(configured_roles(config))
    return [k for k in keywords if not any(is_senior_title(role, [k], executive=False) for role in asked)]


def get_exclude_title_terms(config: dict[str, Any] | None = None) -> list[str]:
    """Return search.exclude_title_terms from config.yaml or safe defaults."""
    search_cfg = (config or {}).get("search") or {}
    if "exclude_title_terms" in search_cfg:
        terms = [str(t).strip().lower() for t in (search_cfg.get("exclude_title_terms") or []) if str(t).strip()]
    else:
        terms = list(DEFAULT_EXCLUDE_TITLE_TERMS)
    return keywords_not_asked_for(terms, config)


def find_excluded_title_term(title: str, exclude_title_terms: list[str] | None = None) -> str | None:
    """Return the matching excluded title term if a job title is outside target AI/GenAI roles."""
    text = (title or "").lower()
    if not text:
        return None
    terms = DEFAULT_EXCLUDE_TITLE_TERMS if exclude_title_terms is None else exclude_title_terms
    for term in terms:
        t = term.strip().lower()
        if t and t in text:
            return term
    return None


def is_senior_title(title: str, senior_keywords: list[str] | None = None, executive: bool = True) -> bool:
    """Return True if a job title indicates a senior/leadership role."""
    text = (title or "").lower()
    if not text:
        return False
    keywords = list(DEFAULT_SENIOR_TITLE_KEYWORDS if senior_keywords is None else senior_keywords)
    if executive:
        keywords += EXECUTIVE_TITLE_KEYWORDS
    for kw in keywords:
        k = kw.strip().lower()
        if not k:
            continue
        escaped = re.escape(k.rstrip("."))
        pattern = rf"(?<![a-z0-9]){escaped}\.?(?![a-z0-9])"
        if re.search(pattern, text):
            return True
    return False


_NGO_BADGE_RE = re.compile(r"(?:^|\n)\s*NGO\s*$", re.I | re.M)
_OPENINGS_RE = re.compile(r"number\s+of\s+openings\s*[:\n]?\s*(\d[\d,]*)", re.I)
_HIRED_RE = re.compile(r"(\d[\d,]*)\s+candidates\s+hired", re.I)


def is_mass_intake_ngo_internship(company: str, description: str) -> tuple[bool, str]:
    """NGO listings that take dozens of volunteers at a time are not AI jobs, whatever category they sit in.

    Internshala files them under labels such as "Artificial Intelligence (AI)" and marks the
    company with an NGO badge; the posting itself is a short volunteer programme.
    """
    if not _NGO_BADGE_RE.search(company or ""):
        return False, ""

    def number(pattern: re.Pattern[str]) -> int:
        found = pattern.search(description or "")
        return int(found.group(1).replace(",", "")) if found else 0

    openings, hired = number(_OPENINGS_RE), number(_HIRED_RE)
    if openings >= 10:  # "N candidates hired" is the organisation's lifetime total, so it decides nothing
        facts = ", ".join(x for x in (f"{openings} openings" if openings else "", f"{hired} hired so far" if hired else "") if x)
        return True, f"Mass-intake NGO volunteer internship ({facts}), not an AI engineering role"
    return False, ""


def is_staffing_spam(
    title: str,
    company: str,
    description: str,
    spam_keywords: list[str] | None = None,
) -> tuple[bool, str]:
    """Detect staffing agency spam, fee-based training, or C2C/bench-sales posts."""
    combined = f"{title}\n{company}\n{description}".lower()
    keywords = spam_keywords or DEFAULT_STAFFING_SPAM_KEYWORDS
    for kw in keywords:
        k = kw.strip().lower()
        if k and k in combined:
            return True, f"Staffing/spam marker detected: '{k}'"
    return False, ""


_US_ONLY_AUTH_PATTERNS = (
    re.compile(r"\bus\s+citizens?(?:hip)?\b", re.I),
    re.compile(r"\bu\.s\.\s+citizens?(?:hip)?\b", re.I),
    re.compile(r"\bgreen\s+card\b", re.I),
    re.compile(r"\bauthorized\s+to\s+work\s+in\s+the\s+(?:united\s+states|u\.s\.|usa)\b", re.I),
    re.compile(r"\bmust\s+(?:be\s+located|reside)\s+in\s+the\s+(?:united\s+states|u\.s\.|usa)\b", re.I),
)


def is_us_only_work_auth(location: str, description: str) -> tuple[bool, str]:
    """Detect postings explicitly requiring US citizenship / US-only work authorization."""
    combined = f"{location}\n{description}".lower()
    if "india" in combined:
        return False, ""
    for pat in _US_ONLY_AUTH_PATTERNS:
        m = pat.search(combined)
        if m:
            return True, f"Requires US-only work authorization ({m.group(0)})"
    return False, ""


def _extract_explicit_title_years(title: str) -> float | None:
    """Extract explicit minimum years mentioned directly in a job title, e.g. '(3-6 Years)'."""
    norm = (title or "").replace("–", "-").replace("—", "-")
    m = re.search(r"\b(\d+(?:\.\d+)?)\s*(?:(?:-|to)\s*\d+(?:\.\d+)?|\+)?\s*(?:years?|yrs?)\b", norm, re.I)
    if not m:
        return None
    try:
        return float(m.group(1))
    except ValueError:
        return None


_URL_YEARS_RE = re.compile(r"-(\d{1,2})-to-(\d{1,2})-years?-\d", re.I)


_EXPERIENCE_LABEL_RE = re.compile(
    r"(?im)^[ \t]*(?:work[ \t]+|total[ \t]+|relevant[ \t]+)?experience(?:[ \t]+required)?[ \t]*(:|\n)[ \t]*([^\n]{1,60})"
)
_YEARS_RANGE_RE = re.compile(r"(\d{1,2})\s*(?:-|–|—|to|\s)\s*(\d{1,2})\s*\+?\s*(?:years?|yrs?)", re.I)
_YEARS_SINGLE_RE = re.compile(r"(\d{1,2})\s*\+?\s*(?:years?|yrs?)", re.I)
_YEARS_ONLY_LINE_RE = re.compile(r"\s*\d{1,2}\s*\+?\s*(?:(?:-|–|—|to)\s*\d{1,2}\s*\+?\s*)?(?:years?|yrs?)\.?\s*", re.I)


def extract_labeled_min_years(description: str) -> float | None:
    """Minimum years from a posting's own "Experience" field, or None when there is no readable one.

    Reads "Experience: 3–5 years" and the two-line form Wellfound prints ("Experience" then
    "3+ years"). A lone number above 15 is treated as unreadable: "25 Years" is usually a
    "2-5" range that lost its dash.
    """
    for found in _EXPERIENCE_LABEL_RE.finditer(description or ""):
        separator, value = found.group(1), found.group(2)
        if separator == "\n" and not _YEARS_ONLY_LINE_RE.fullmatch(value):
            continue  # a section heading followed by prose, not a field
        span = _YEARS_RANGE_RE.search(value)
        if span:
            low, high = int(span.group(1)), int(span.group(2))
            if low <= high:
                return float(low)
            continue
        if re.search(r"\bfresh(?:ers?)?\b|entry[\s-]*level|no\s+(?:prior\s+)?experience", value, re.I):
            return 0.0
        single = _YEARS_SINGLE_RE.search(value)
        if single and int(single.group(1)) <= 15:
            return float(single.group(1))
    return None


def extract_url_min_years(url: str) -> float | None:
    """Minimum experience encoded in a job URL slug, e.g. Naukri '...-3-to-8-years-2511...'.

    Naukri keeps the experience range in the URL and page header, often not in the
    description text, so the description-based scorer cannot see it.
    """
    # The real range closes the slug; a title earlier in it may carry its own "0-to-1-years".
    found = _URL_YEARS_RE.findall(url or "")
    if not found:
        return None
    try:
        return float(found[-1][0])
    except ValueError:
        return None


# A job function that is not building software, even when "AI" is in the title ("AI Trainer", "AI Telecaller").
_NON_ENGINEERING_TITLE_RE = re.compile(
    r"(?<![a-z])(trainer|teacher|teaching|faculty|lecturer|tutor|professor|instructor|tele[\s-]?caller|"
    r"counsell?or|seo|sem|marketing|marketer|business\s+development|sales|recruiter|recruitment|"
    r"talent\s+acquisition|content\s+writer|copywriter|video\s+editor|graphic\s+designer|"
    r"lab\s+assistant|executive\s+assistant|office\s+assistant|personal\s+assistant|receptionist|"
    r"accountant|data\s+entry|annotat\w+|labell?ing|moderator|social\s+media|fundrais\w+|volunteer|"
    r"campus\s+ambassador|brand\s+ambassador)(?![a-z])",
    re.I,
)
_FULL_POSTING_CHARS = 600  # shorter text is a search-card snippet, not the posting
_ENGINEERING_TITLE_RE = re.compile(
    r"(?<![a-z])(engineer\w*|developer|programmer|sde|swe|scientist|researcher|architect)(?![a-z])", re.I
)


def is_ai_relevant_job(title: str, description: str) -> tuple[bool, str]:
    """Return True only if a posting substantively targets AI/GenAI/LLM engineering."""
    title_str = (title or "").strip()
    title_lower = title_str.lower()
    has_ai_title = bool(_AI_TITLE_HINT_RE.search(title_str))

    if not has_ai_title:
        for term in DEFAULT_NON_AI_TITLE_TERMS:
            if term in title_lower:
                return False, f"Non-AI job function in title ('{term.strip()}')"

    other_function = _NON_ENGINEERING_TITLE_RE.search(title_str)
    if other_function and not _ENGINEERING_TITLE_RE.search(title_str):
        return False, f"Not an engineering role ('{other_function.group(1).lower()}' in title)"

    if has_ai_title:
        return True, ""

    # Without an AI title, one passing mention (a skill tag, a company blurb) in a full posting is
    # not an AI role. A search-card snippet is too short to judge, so one mention keeps the job
    # until the full description is read and scored again at apply time.
    terms = {re.sub(r"\s+", " ", m.group(1).lower()) for m in _AI_DESC_RELEVANCE_RE.finditer(description or "")}
    needed = 2 if len(description or "") >= _FULL_POSTING_CHARS else 1
    if len(terms) >= needed:
        return True, ""
    if terms:
        return False, f"AI is mentioned only in passing ('{next(iter(terms))}'); the role itself is not AI/GenAI work"

    return False, "Role description has no substantive AI/GenAI/LLM engineering focus"


def is_relevant_job(title: str, description: str, roles: list[str] | None = None) -> tuple[bool, str]:
    """The relevance gate for search.roles.

    A list of AI roles (or no list) keeps the AI gate. Other roles match on the posting's
    title; in a mixed list, a posting that passes the AI gate is kept as well. A title that
    matches an AI-family role such as "Machine Learning Engineer" is also kept.
    """
    if title_matches_role(title, roles_without_ai_words(roles)):
        return True, ""
    others = non_ai_roles(roles)
    if not others:
        return is_ai_relevant_job(title, description)
    if len(others) < len(roles or []) and is_ai_relevant_job(title, description)[0]:
        return True, ""
    return False, "Title does not match any of your search.roles"


def uses_ai_wording(roles: list[str] | None, title: str = "", description: str = "") -> bool:
    """Whether text about this job (or, with no title, about you) may use AI wording."""
    others = non_ai_roles(roles)
    if not others:
        return True
    if not title or len(others) == len(roles or []) or title_matches_role(title, others):
        return False
    return is_ai_relevant_job(title, description)[0]


def _role_heuristic_evaluation(title: str, description: str, profile: dict[str, Any], roles: list[str]) -> MatchEvaluation:
    """The keyword fallback for non-AI roles: the title against search.roles, your skills against the text."""
    text = f"{title}\n{description}".lower()
    skills = [str(s).strip() for s in (profile.get("skills") or []) if str(s).strip()]
    matched = [s for s in skills if re.search(rf"(?<![a-z0-9]){re.escape(s.split('(')[0].strip().lower())}(?![a-z0-9])", text)]
    on_role = title_matches_role(title, roles)
    years = re.search(r"\b(\d+)\s*\+?\s*(?:to\s*\d+\s*|-\s*\d+\s*)?(?:years?|yrs?)\s*(?:of\s+)?(?:experience|exp)?", text)
    return MatchEvaluation(
        score=min(92, 72 + len(matched) * 4) if on_role else 50,
        years_required=float(years.group(1)) if years else 0.0,
        reason=f"Heuristic match on your search.roles ({', '.join(matched[:6]) or 'title only'})"
        if on_role
        else "Heuristic: title does not match your search.roles",
        matched_skills=matched[:10],
        missing_skills=[],
    )


def _heuristic_match_evaluation(title: str, description: str, profile: dict[str, Any]) -> MatchEvaluation:
    """Deterministic profile-grounded scoring fallback when Gemini quota is exhausted."""
    text = f"{title}\n{description}".replace("–", "-").replace("—", "-").lower()
    ai_core_terms = [
        "ai", "artificial intelligence", "generative ai", "genai", "llm", "llms",
        "large language model", "rag", "retrieval augmented", "langchain", "langgraph",
        "prompt", "prompt engineering", "agentic", "ai agent", "openai", "gemini",
        "huggingface", "embeddings", "vector", "nlp", "mlops",
    ]
    support_terms = ["python", "fastapi", "nestjs", "react", "typescript", "postgresql", "sql"]
    profile_skills = {str(s).strip().lower(): str(s).strip() for s in (profile.get("skills") or []) if str(s).strip()}

    matched_ai: list[str] = []
    for tok in ai_core_terms:
        if re.search(rf"(?<![a-z0-9]){re.escape(tok)}(?![a-z0-9])", text):
            matched_ai.append(profile_skills.get(tok, tok))

    matched_support: list[str] = []
    for tok in support_terms:
        if re.search(rf"(?<![a-z0-9]){re.escape(tok)}(?![a-z0-9])", text):
            matched_support.append(profile_skills.get(tok, tok))

    years_req = 0.0
    m = re.search(r"\b(\d+)\s*\+?\s*(?:to\s*\d+\s*|-\s*\d+\s*)?(?:years?|yrs?)\s*(?:of\s+)?(?:experience|exp)?", text)
    if m:
        years_req = float(m.group(1))

    matched = matched_ai + matched_support
    has_ai_title = bool(_AI_TITLE_HINT_RE.search(title or ""))
    if not matched_ai and not has_ai_title:
        score = min(52, 35 + len(matched_support) * 4)
        reason = "No AI/GenAI/LLM stack keywords detected; generic engineering stack only"
    else:
        score = min(92, 48 + len(matched_ai) * 9 + len(matched_support) * 5)
        if has_ai_title:
            score = max(score, 72)
        reason = f"Heuristic match on AI/GenAI stack ({', '.join(matched[:6]) or 'general AI keywords'})"

    return MatchEvaluation(
        score=score,
        years_required=years_req,
        reason=reason,
        matched_skills=matched[:10],
        missing_skills=[],
    )


def _apply_outcome_learning(
    job: dict[str, Any], score: int, config: dict[str, Any] | None, tracker: JobTracker
) -> tuple[int, str]:
    """Nudge a scored job by how past applications like it turned out; returns (score, note).

    The nudge is capped (matching.outcome_learning) and only ever applied to a job that
    passed every hard rule. Any trouble reading outcomes leaves the score as it was.
    """
    cfg = outcome_cfg(config)
    if not cfg["enabled"]:
        return score, ""
    try:
        rows = applied_with_outcomes(tracker, no_response_days=cfg["no_response_days"])
        delta, why = score_adjustment(job, rows, cfg)
    except Exception as exc:
        logger.warning("Outcome learning skipped for job '%s': %s", job.get("title", ""), exc)
        return score, ""
    if not delta:
        return score, ""
    return max(0, min(100, score + delta)), f" (outcome learning {delta:+d} from {score}: {why})"


def evaluate_job(
    job: dict[str, Any],
    profile: dict[str, Any],
    gemini: GeminiClient | None = None,
    config: dict[str, Any] | None = None,
    tracker: JobTracker | None = None,
    outcome_tracker: JobTracker | None = None,
) -> MatchDecision:
    """Score a job against the candidate profile and decide queued vs skipped.

    `tracker` switches on the company-cooldown and duplicate checks as well as the outcome
    adjustment. `outcome_tracker` gives the outcome adjustment alone, for scoring again a
    job that has already been through those checks.
    """
    matching_cfg = (config or {}).get("matching", {})
    max_years = float(matching_cfg.get("max_years_experience", 1))
    # Jobs asking for more than max_years but at most review_max are queued for the
    # review lane (you approve before submit) instead of being skipped outright.
    review_max = max(max_years, float(matching_cfg.get("review_max_years_experience", max_years)))
    min_score = int(matching_cfg.get("min_match_score", 65))
    cooldown_days = int(matching_cfg.get("company_cooldown_days", 30))
    senior_keywords = keywords_not_asked_for(
        matching_cfg.get("senior_title_keywords") or DEFAULT_SENIOR_TITLE_KEYWORDS, config
    )
    roles = configured_roles(config)
    spam_keywords = matching_cfg.get("staffing_spam_keywords") or DEFAULT_STAFFING_SPAM_KEYWORDS
    exclude_title_terms = get_exclude_title_terms(config)

    title = job.get("title", "")
    company = job.get("company", "")
    location = job.get("location", "")
    description = job.get("description", "")

    if is_senior_title(title, senior_keywords):
        reason = f"Senior title excluded: {title}"
        logger.info("Skipped job '%s' (%s): %s", title, company, reason)
        return MatchDecision(
            score=0,
            years_required=None,
            reason=reason,
            status="skipped",
            notes=reason,
            skip_category="senior_title",
            matched_skills=[],
            missing_skills=[],
        )

    excluded_term = find_excluded_title_term(title, exclude_title_terms)
    if excluded_term:
        kind = "target AI/GenAI roles" if not non_ai_roles(roles) else "your search.roles"
        reason = f"Title outside {kind} (matched '{excluded_term}')"
        logger.info("Skipped job '%s' (%s): %s", title, company, reason)
        return MatchDecision(
            score=0,
            years_required=None,
            reason=reason,
            status="skipped",
            notes=reason,
            skip_category="role_not_target",
            matched_skills=[],
            missing_skills=[],
        )

    relevant, ai_skip_reason = is_relevant_job(title, description, roles)
    if not relevant:
        logger.info("Skipped job '%s' (%s): %s", title, company, ai_skip_reason)
        return MatchDecision(
            score=0,
            years_required=None,
            reason=ai_skip_reason,
            status="skipped",
            notes=ai_skip_reason,
            skip_category="role_not_target",
            matched_skills=[],
            missing_skills=[],
        )

    if re.search(r"\b(ph\.?d|doctorate)\b", title or "", re.I):
        reason = f"Title requires doctorate/PhD: {title}"
        logger.info("Skipped job '%s' (%s): %s", title, company, reason)
        return MatchDecision(
            score=0,
            years_required=None,
            reason=reason,
            status="skipped",
            notes=reason,
            skip_category="role_not_target",
            matched_skills=[],
            missing_skills=[],
        )

    explicit_years = _extract_explicit_title_years(title)
    url_years = extract_url_min_years(str(job.get("url") or ""))
    if url_years is not None and (explicit_years is None or url_years > explicit_years):
        explicit_years = url_years
    if url_years is None:
        # No range in the URL: the posting's own "Experience" field is the next stated fact.
        # (It can sit past the part of the description the scorer is shown.)
        label_years = extract_labeled_min_years(description)
        if label_years is not None and (explicit_years is None or label_years > explicit_years):
            explicit_years = label_years
    if explicit_years is not None and explicit_years > review_max:
        notes = f"Skipped: requires {explicit_years:g} yrs experience (max {review_max:g})"
        logger.info("Skipped job '%s' (%s): %s", title, company, notes)
        return MatchDecision(
            score=0,
            years_required=explicit_years,
            reason=notes,
            status="skipped",
            notes=notes,
            skip_category="years_required",
            matched_skills=[],
            missing_skills=[],
        )

    spam, spam_reason = is_staffing_spam(title, company, description, spam_keywords)
    if spam:
        logger.info("Skipped job '%s' (%s): %s", title, company, spam_reason)
        return MatchDecision(
            score=0,
            years_required=None,
            reason=spam_reason,
            status="skipped",
            notes=spam_reason,
            skip_category="staffing_spam",
            matched_skills=[],
            missing_skills=[],
        )

    us_only, us_reason = is_us_only_work_auth(location, description)
    if us_only:
        logger.info("Skipped job '%s' (%s): %s", title, company, us_reason)
        return MatchDecision(
            score=0,
            years_required=None,
            reason=us_reason,
            status="skipped",
            notes=us_reason,
            skip_category="work_authorization",
            matched_skills=[],
            missing_skills=[],
        )

    if tracker is not None:
        if tracker.was_company_applied_recently(company, days=cooldown_days):
            reason = f"Already applied to {company} within last {cooldown_days} days"
            logger.info("Skipped job '%s' (%s): %s", title, company, reason)
            return MatchDecision(
                score=0,
                years_required=None,
                reason=reason,
                status="skipped",
                notes=reason,
                skip_category="recent_company",
                matched_skills=[],
                missing_skills=[],
            )

        dup = tracker.find_cross_platform_duplicate(title, company, exclude_job_id=job.get("id"))
        if dup is not None:
            reason = f"Cross-platform duplicate of job #{dup['id']} on {dup['platform']}"
            logger.info("Skipped job '%s' (%s): %s", title, company, reason)
            return MatchDecision(
                score=0,
                years_required=None,
                reason=reason,
                status="skipped",
                notes=reason,
                skip_category="cross_platform_duplicate",
                matched_skills=[],
                missing_skills=[],
            )

    client = gemini or GeminiClient()
    if not matching_cfg.get("allow_ngo_internships", False):
        ngo, ngo_reason = is_mass_intake_ngo_internship(company, description)
        if ngo:
            if not uses_ai_wording(roles):
                ngo_reason = ngo_reason.replace(", not an AI engineering role", "")
            logger.info("Skipped job '%s' (%s): %s", title, company.replace("\n", " "), ngo_reason)
            return MatchDecision(
                score=0,
                years_required=None,
                reason=ngo_reason,
                status="skipped",
                notes=ngo_reason,
                skip_category="volunteer_internship",
                matched_skills=[],
                missing_skills=[],
            )

    ai_wording = uses_ai_wording(roles, title, description)
    focus = (
        "Score how well this candidate fits this AI/Generative AI role on a 0-100 scale based on "
        "LLMs, RAG, LangChain, prompt engineering, Python, and full-stack development with AI features, "
        if ai_wording
        else f"The candidate is looking for these roles: {', '.join(roles)}. Score how well this candidate fits "
        "this role on a 0-100 scale based on the skills and experience the posting asks for, "
    )
    prompt = (
        f"{focus}"
        "and extract `years_required` (minimum years of professional experience required; 0 for fresher/entry-level/unspecified).\n\n"
        f"CANDIDATE PROFILE:\n{json.dumps(profile, ensure_ascii=False)}\n\n"
        f"JOB TITLE: {title}\n"
        f"COMPANY: {company}\n"
        f"LOCATION: {location}\n"
        f"DESCRIPTION:\n{description[:6000]}"
    )

    try:
        evaluation = client.generate_json(
            prompt=prompt,
            schema=MatchEvaluation,
            system_instruction=_SYSTEM_INSTRUCTION if ai_wording else _ROLE_SYSTEM_INSTRUCTION,
            temperature=0.0,
        )
    except GeminiAPIError as exc:
        logger.warning("Gemini scoring unavailable (%s); using grounded heuristic scorer.", exc)
        evaluation = (
            _heuristic_match_evaluation(title, description, profile)
            if ai_wording
            else _role_heuristic_evaluation(title, description, profile, roles)
        )
    score = max(0, min(100, int(evaluation.score)))
    # The title/URL minimum is a stated fact; never let the scorer's guess go below it.
    years_req = max(0.0, float(evaluation.years_required), float(explicit_years or 0.0))

    if years_req > review_max:
        notes = f"Skipped: requires {years_req:g} yrs experience (max {review_max:g})"
        logger.info("Skipped job '%s' (%s): %s", title, company, notes)
        return MatchDecision(
            score=score,
            years_required=years_req,
            reason=evaluation.reason,
            status="skipped",
            notes=notes,
            skip_category="years_required",
            matched_skills=evaluation.matched_skills,
            missing_skills=evaluation.missing_skills,
        )

    outcome_note = ""
    learn_from = tracker if tracker is not None else outcome_tracker
    if learn_from is not None:
        score, outcome_note = _apply_outcome_learning(job, score, config, learn_from)

    if score < min_score:
        notes = f"Skipped: match score {score} < min {min_score}{outcome_note}"
        logger.info("Skipped job '%s' (%s): %s", title, company, notes)
        return MatchDecision(
            score=score,
            years_required=years_req,
            reason=evaluation.reason,
            status="skipped",
            notes=notes,
            skip_category="low_score",
            matched_skills=evaluation.matched_skills,
            missing_skills=evaluation.missing_skills,
        )

    notes = f"Queued: score={score}, years_required={years_req:g}"
    if years_req > max_years:
        notes += f" (needs review: asks {years_req:g} yrs, above your {max_years:g})"
    notes += outcome_note
    logger.info("Queued job '%s' (%s): %s", title, company, notes)
    return MatchDecision(
        score=score,
        years_required=years_req,
        reason=evaluation.reason,
        status="queued",
        notes=notes,
        skip_category="",
        matched_skills=evaluation.matched_skills,
        missing_skills=evaluation.missing_skills,
    )
