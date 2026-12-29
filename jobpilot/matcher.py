"""Smarter job matching: seniority, staffing spam, 30-day cooldown, cross-platform dedup, and Gemini scoring."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, Field

from jobpilot.document_checks import posting_for_prompt
from jobpilot.gemini_client import GeminiAPIError, GeminiClient
from jobpilot.logger import get_logger
from jobpilot.outcomes import applied_with_outcomes, outcome_cfg, score_adjustment
from jobpilot.roles import AI_TITLE_HINT_RE as _AI_TITLE_HINT_RE
from jobpilot.roles import configured_roles, non_ai_roles, roles_without_ai_words, title_matches_role
from jobpilot.tracker import JobTracker, normalize_title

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

# Executive titles are never entry-level, whatever list config.yaml supplies ("cheif" is a real posting's typo).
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

# Second career track: AI video / creative work. These titles are targets although they are not
# engineering titles, and they are scored and given a CV as creative roles.
_CREATIVE_TITLE_RE = re.compile(
    r"(?<![a-z])creative\s+technologist(?![a-z])"
    r"|(?<![a-z])(?:ai|gen[\s-]?ai|generative(?:\s+ai)?)(?![a-z]).{0,25}?(?<![a-z])(?:video|creative|artist|animat\w*|film\w*|motion|content\s+creator|visuali[sz]er)"
    r"|(?<![a-z])(?:video|creative|animat\w*|motion)(?![a-z]).{0,25}?(?<![a-z])(?:ai|gen[\s-]?ai|generative)(?![a-z])",
    re.I,
)

# Web and Python roles the candidate also targets (search.fullstack_titles: true).
_FULLSTACK_TITLE_RE = re.compile(
    r"(?<![a-z])(?:full[\s-]?stack|react(?:\.?js)?|node(?:\.?js)?|nest(?:\.?js)?|fastapi|python\s+(?:back[\s-]?end\s+)?(?:developer|engineer))(?![a-z])",
    re.I,
)


def is_creative_title(title: str) -> bool:
    return bool(_CREATIVE_TITLE_RE.search(title or ""))


# A creative job title that does not say AI: the description decides whether it is AI video/image work.
_CREATIVE_WORK_TITLE_RE = re.compile(
    r"(?<![a-z])(?:v(?:ide|edi)o\w*|motion|animat\w*|content\s+creat\w*|graphics?|visual\w*|multimedia|creative|"
    r"film\w*|vfx|reels?|(?:digital|3d|concept)\s+artist)(?![a-z])",
    re.I,
)
# Teaching, selling or writing about video is another job, whatever tools the posting lists.
_NEVER_CREATIVE_TITLE_RE = re.compile(
    r"(?<![a-z])(?:trainer|teacher|teaching|faculty|lecturer|tutor|professor|instructor|tele[\s-]?caller|counsell?or|"
    r"seo|sales|recruit\w*|talent\s+acquisition|business\s+development|content\s+writer|copywriter|annotat\w+|"
    r"labell?ing|moderator)(?![a-z])",
    re.I,
)
# Tools that generate video, images or voices. Ordinary editors (CapCut, Premiere) are not AI tools.
_AI_MEDIA_TOOL_RE = re.compile(
    r"(?<![a-z0-9])(?:runway(?:ml)?|kling|veo|mid\s?journey|eleven\s?labs|hey\s?gen|firefly|comfy\s?ui|"
    r"stable\s+diffusion|sora|pika|higgsfield|dall[\s.\u00b7-]?e|luma|leonardo(?:\.ai|\s+ai)|ideogram|synthesia|hailuo|"
    r"seedance|nano\s+banana|flux|suno|imagen|invideo|topaz|d-id|krea|animatediff)(?![a-z])",
    re.I,
)
_AI_MEDIA_PHRASE_RE = re.compile(
    r"(?<![a-z0-9])(?:(?:generative\s+|gen[\s-]?)?ai(?:[\s-](?:generated|powered|assisted|driven|based))?\s+"
    r"(?:(?:creative|generation|editing|image|video|visual|and|&|/)\s+){0,3}"
    r"(?:videos?|images?|visuals?|animations?|films?|avatars?|tools?)"
    r"|(?:text|image)[\s-]to[\s-](?:video|image)|(?:video|image)\s+generation)(?![a-z0-9])",
    re.I,
)
_CONTENT_WORK_RE = re.compile(
    r"(?<![a-z])(?:video\s+edit\w+|motion\s+graphics?|animations?|storyboards?|storyboarding|reels?|"
    r"short[\s-]form\s+videos?|"
    r"after\s+effects|premiere(?:\s+pro)?|davinci(?:\s+resolve)?|capcut|thumbnails?|vfx|colou?r\s+grading|"
    r"sound\s+design|blender|video\s+production|content\s+creation|photoshop|illustrator)(?![a-z])",
    re.I,
)
_SOFTWARE_TERM_RE = re.compile(
    r"(?<![a-z0-9])(?:python|java|javascript|typescript|react(?:\.?js)?|node(?:\.?js)?|nestjs|fastapi|django|flask|sql|"
    r"postgresql|mongodb|docker|kubernetes|aws|azure|rest(?:ful)?\s+apis?|apis?|microservices|backend|"
    r"back-end|frontend|"
    r"front-end|full[\s-]?stack|langchain|langgraph|rag|llms?|vector\s+databases?|pytorch|tensorflow|"
    r"machine\s+learning|"
    r"computer\s+vision|robotics|ci/cd)(?![a-z0-9])",
    re.I,
)


def _distinct(pattern: re.Pattern[str], text: str) -> set[str]:
    """The different terms a pattern finds: "ElevenLabs", "eleven labs" and "ELEVENLABS" are one."""
    return {re.sub(r"[^a-z0-9]+", "", m.group(0).lower()).rstrip("s") for m in pattern.finditer(text or "")}


def is_creative_job(title: str, description: str = "") -> bool:
    """The one test for "creative or tech": used by scoring, the CV, the letter and the experience answer.

    True for a title that says AI video/creative work, for a creative title ("Video Editor") whose
    description names AI video or image tools, and for a posting that is mostly such work.
    Anything mixed or unclear is False: the job is then treated as a tech job.
    """
    title = title or ""
    text = strip_site_footer(description or "")
    tools = _distinct(_AI_MEDIA_TOOL_RE, text)
    ai_media = tools | _distinct(_AI_MEDIA_PHRASE_RE, text)
    # "AI tools" may be ChatGPT; only pictures, video and voices say what the work is.
    ai_pictures = tools | {term for term in ai_media if re.search(r"video|image|visual|animation|film|avatar", term)}
    creative_terms = ai_pictures | _distinct(_CONTENT_WORK_RE, text)
    software_terms = _distinct(_SOFTWARE_TERM_RE, text)
    engineering = bool(_ENGINEERING_TITLE_RE.search(title))

    if is_creative_title(title):
        # "AI Video Engineer" can be either; a posting about code decides for tech.
        return not (engineering and len(software_terms) >= 3 and len(software_terms) > len(creative_terms))
    if _NEVER_CREATIVE_TITLE_RE.search(title):
        return False
    if engineering and not re.search(r"prompt\s+engineer", title, re.I):
        return False
    if _CREATIVE_WORK_TITLE_RE.search(title):
        return bool(tools) and len(ai_media) >= 2
    # Reels and Photoshop alone are ordinary design work: AI has to make the pictures or the video.
    uses_ai = len(ai_pictures) >= 2 or bool(ai_pictures and _AI_TITLE_HINT_RE.search(title))
    return uses_ai and len(creative_terms) >= 3 and len(software_terms) < 2


_CREATIVE_SYSTEM_INSTRUCTION = (
    "You are an objective recruiter evaluating an entry-level candidate for AI video and creative technology roles "
    "(AI-assisted video, 3D and animation, generative images, code-driven motion, prompt engineering). "
    "Score fit strictly against the provided candidate profile JSON. Never assume skills or tools not listed; "
    "count a required editing suite or AI video tool that is not listed against the fit. "
    "Extract the minimum years of experience required by the posting as a number (0 if fresher/entry-level or not stated)."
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


# What the job sites print under every posting: a fraud warning, then links to other jobs. The heading
# alone does not count, the site's own next words must follow it.
_SITE_FOOTER_RE = re.compile(
    r"beware\s+of\s+imposters\s*!?\s*naukri\.com\s+does\s+not\s+promise"
    r"|save\s+yourself\s+from\s+fraud\s*!?\s*if\s+an\s+employer\s+asks"
    r"|^[ \t]*jobs\s+you\s+might\s+be\s+interested\s+in[ \t]*$"
    r"|^[ \t]*similar\s+jobs\s+to\s+[^\n]{3,200}$",
    re.I | re.M,
)


def strip_site_footer(text: str) -> str:
    """The posting without the job site's fraud warning and the list of other jobs that follows it."""
    found = _SITE_FOOTER_RE.search(text or "")
    return text[: found.start()].rstrip() if found else (text or "")


_FEE_WORD_RE = re.compile(r"\b(?:fees?|deposits?)\b", re.I)
_CLAUSE_END_RE = re.compile(r"[.!?;](?=\s|$)|\n|\b(?:but|however|although|except)\b", re.I)
_FEE_AMOUNT_RE = re.compile(r"(?:\brs\.?|\binr\b|\busd\b|₹|\$)\s*\d|\d\s*(?:/-|rupees\b)", re.I)
_FEE_WARNING_RE = re.compile(
    r"\bnever\b.{0,60}?\b(?:charg|ask|demand|collect|requir|request|pay|tak)\w*"
    r"|\b(?:do|does|did|will|would|shall|should|must)(?:\s+not|n['\u2019]t)\b.{0,30}?"
    r"\b(?:charg|ask|demand|collect|requir|request|pay|tak)\w*"
    r"|\bwon['\u2019]t\b.{0,30}?\b(?:charg|ask|demand|collect|requir|request)\w*"
    r"|\bpretext\b|\bfraudsters?\b|\bscam(?:s|mers?)?\b|\bimpost[eo]rs?\b|\bfake\s+(?:job|offer|recruit)"
    r"|\bif\s+(?:an(?:y|\s+employer)|someone)\b.{0,40}?\bask",
    re.I | re.S,
)
_NO_FEE_RE = re.compile(
    r"\b(?:no|without|zero)\s+(?:any\s+)?"
    r"(?:[\w-]+\s+(?:fees?|charges?|deposits?|costs?)\s*(?:,|/|or|and|&)\s*)*(?:or\s+|and\s+)?$",
    re.I,
)


def _fee_is_demanded(text: str, keyword: str) -> bool:
    """True unless every mention of the fee is a warning ("we never charge a registration fee")."""
    start = text.find(keyword)
    while start >= 0:
        end = start + len(keyword)
        before = [m.end() for m in _CLAUSE_END_RE.finditer(text, 0, start)]
        after = _CLAUSE_END_RE.search(text, end)
        clause_start = before[-1] if before else 0
        clause = text[clause_start : after.start() if after else len(text)]
        # "Rs. 500" and "Rs 500" both name a price; a price beside the fee is a demand.
        priced = _FEE_AMOUNT_RE.search(text[end : end + 25])
        warned = _FEE_WARNING_RE.search(clause) or _NO_FEE_RE.search(text[clause_start:start])
        if priced or not warned:
            return True
        start = text.find(keyword, end)
    return False


def is_staffing_spam(
    title: str,
    company: str,
    description: str,
    spam_keywords: list[str] | None = None,
) -> tuple[bool, str]:
    """Detect staffing agency spam, fee-based training, or C2C/bench-sales posts."""
    combined = f"{title}\n{company}\n{strip_site_footer(description)}".lower()
    keywords = spam_keywords or DEFAULT_STAFFING_SPAM_KEYWORDS
    for kw in keywords:
        k = kw.strip().lower()
        if not k or k not in combined:
            continue
        if _FEE_WORD_RE.search(k) and not _fee_is_demanded(combined, k):
            continue
        return True, f"Staffing/spam marker detected: '{k}'"
    return False, ""


_US_ONLY_AUTH_PATTERNS = (
    re.compile(r"\bus\s+citizens?(?:hip)?\b", re.I),
    re.compile(r"\bu\.s\.\s+citizens?(?:hip)?\b", re.I),
    re.compile(r"\bgreen\s+card\b", re.I),
    re.compile(r"\bauthorized\s+to\s+work\s+in\s+the\s+(?:united\s+states|u\.s\.|usa)\b", re.I),
    re.compile(r"\bmust\s+(?:be\s+located|reside)\s+in\s+the\s+(?:united\s+states|u\.s\.|usa)\b", re.I),
)


_SPONSOR_OFFER_RE = re.compile(
    r"(?:visa|h-?1b)\s+sponsorship\s+(?:is\s+)?(?:available|offered|provided)|sponsorship\s+is\s+available|"
    r"(?:we|company)\s+(?:can\s+|will\s+|do\s+)?(?:offer|provide|sponsor)s?[^.]{0,30}(?:visa|h-?1b)",
    re.I,
)
_SPONSOR_REFUSED_RE = re.compile(r"\b(?:no|not|unable|cannot|can't|without|don't|doesn't|won't)\b[^.]{0,50}sponsor", re.I)


def offers_visa_sponsorship(description: str) -> bool:
    text = description or ""
    return bool(_SPONSOR_OFFER_RE.search(text)) and not _SPONSOR_REFUSED_RE.search(text)


_INDIA_PLACES = (
    r"india|bharat|delhi|ncr|noida|gurgaon|gurugram|faridabad|ghaziabad|bengaluru|bangalore|hyderabad|secunderabad|"
    r"chennai|mumbai|thane|pune|pimpri|chinchwad|nagpur|nashik|kolkata|ahmedabad|surat|vadodara|rajkot|gandhinagar|"
    r"jaipur|jodhpur|udaipur|kochi|cochin|kozhikode|calicut|thiruvananthapuram|trivandrum|coimbatore|madurai|"
    r"tiruchirappalli|trichy|tirupati|vellore|mysuru|mysore|mangaluru|mangalore|hubli|visakhapatnam|vizag|vijayawada|"
    r"warangal|indore|bhopal|lucknow|kanpur|varanasi|prayagraj|agra|dehradun|chandigarh|mohali|panchkula|ludhiana|"
    r"amritsar|patna|ranchi|raipur|bhubaneswar|guwahati|goa|"
    r"karnataka|telangana|tamil\s+nadu|maharashtra|gujarat|rajasthan|kerala|andhra\s+pradesh|uttar\s+pradesh|"
    r"madhya\s+pradesh|haryana|west\s+bengal|odisha|uttarakhand|jharkhand|chhattisgarh|assam|bihar"
)
_INDIA_RE = re.compile(rf"(?<![a-z])(?:{_INDIA_PLACES})(?![a-z])", re.I)
_INDIA_PAY_RE = re.compile(r"₹|(?<![a-z])(?:inr|lpa|lakhs?|crores?)(?![a-z])", re.I)
_ABROAD_PLACES = (
    r"united\s+states|usa|u\.s\.a?\.?|america|canada|mexico|brazil|argentina|united\s+kingdom|u\.?k\.?|"
    r"england|scotland|"
    r"ireland|germany|france|spain|portugal|italy|netherlands|belgium|switzerland|austria|poland|romania|ukraine|"
    r"sweden|norway|denmark|finland|estonia|israel|turkey|united\s+arab\s+emirates|uae|dubai|abu\s+dhabi|"
    r"saudi\s+arabia|"
    r"qatar|egypt|nigeria|kenya|south\s+africa|pakistan|bangladesh|sri\s+lanka|nepal|singapore|malaysia|indonesia|"
    r"philippines|vietnam|thailand|china|hong\s+kong|taiwan|japan|south\s+korea|australia|new\s+zealand|europe|emea|"
    r"new\s+york|san\s+francisco|bay\s+area|silicon\s+valley|los\s+angeles|san\s+diego|san\s+jose|palo\s+alto|"
    r"mountain\s+view|"
    r"seattle|boston|chicago|austin|dallas|houston|denver|atlanta|miami|philadelphia|washington|california|"
    r"texas|florida|"
    r"massachusetts|virginia|new\s+jersey|colorado|illinois|north\s+carolina|toronto|vancouver|montreal|"
    r"london|manchester|"
    r"berlin|munich|paris|amsterdam|dublin|madrid|barcelona|lisbon|zurich|stockholm|warsaw|tel\s+aviv|tokyo|"
    r"sydney|melbourne"
)
_ABROAD_RE = re.compile(rf"(?<![a-z])(?:{_ABROAD_PLACES})(?![a-z])", re.I)
# "US" and "Austin, TX" are read in capitals only ("join us"); IN is left out, it is also India's code.
_US_CODE_RE = re.compile(
    r"\bUS\b|,\s*(?:AL|AK|AZ|AR|CA|CO|CT|DE|DC|FL|GA|HI|ID|IL|IA|KS|KY|LA|ME|MD|MA|MI|MN|MS|MO|MT|NE|NV|NH|NJ|NM|NY|NC|"
    r"ND|OH|OK|OR|PA|RI|SC|SD|TN|TX|UT|VT|VA|WA|WV|WI|WY)\b"
)
# In a description a foreign place counts only when it is said of the job, not of the company or its customers.
_JOB_ABROAD_TEXT_RE = re.compile(
    r"(?:\blocation\s*:|\b(?:role|position|job)\s+is\s+(?:based|located|on-?site)|\brelocat\w+\s+to|"
    r"\bon-?site\s+(?:in|at)|"
    r"\bmust\s+(?:be\s+(?:based|located)|live|reside)\s+in|\bfrom\s+our)[^.\n]{0,40}?(?<![a-z])"
    rf"(?:{_ABROAD_PLACES})(?![a-z])",
    re.I,
)
# Not "customers worldwide" and not "work from anywhere in the US": the job itself is open to the whole world.
_WORLDWIDE_RE = re.compile(
    r"\b(?:work\s+from\s+|remote\s*[-,(]?\s*(?:from\s+)?)(?:anywhere|world\s?wide|global(?:ly)?)\b"
    r"(?!\s+(?:in|within)\s+(?!the\s+world))|\banywhere\s+in\s+the\s+world\b",
    re.I,
)


def job_region(location: str, description: str = "") -> str:
    """Where the job is: "india", "abroad", or "" when neither the location nor the text makes it clear."""
    place, text = location or "", strip_site_footer(description or "")
    # Hyderabad is also a city in Pakistan; "India" anywhere in the field settles it.
    if _INDIA_RE.search(place) and not re.search(r"\bpakistan\b", place, re.I):
        return "india"
    worldwide = re.search(r"\bworld\s?wide\b", place, re.I) or _WORLDWIDE_RE.search(place) or _WORLDWIDE_RE.search(text)
    if _ABROAD_RE.search(place) or _US_CODE_RE.search(place):
        return "" if worldwide else "abroad"
    if _INDIA_RE.search(text) or _INDIA_PAY_RE.search(text):
        return "india"
    if worldwide:
        return ""
    return "abroad" if _JOB_ABROAD_TEXT_RE.search(text) else ""


def is_us_only_work_auth(location: str, description: str) -> tuple[bool, str]:
    """Detect postings explicitly requiring US citizenship / US-only work authorization."""
    if job_region(location, description) == "india":
        return False, ""
    combined = f"{location}\n{description}".lower()
    for pat in _US_ONLY_AUTH_PATTERNS:
        m = pat.search(combined)
        if m:
            return True, f"Requires US-only work authorization ({m.group(0)})"
    return False, ""


def _work_permission_problem(location: str, description: str, config: dict[str, Any] | None) -> str:
    """Why this job cannot be taken without a visa nobody offered, else ""."""
    if offers_visa_sponsorship(description):
        return ""
    us_only, reason = is_us_only_work_auth(location, description)
    if us_only:
        return reason
    needs_offer = bool(((config or {}).get("search") or {}).get("require_sponsorship_offer"))
    if not needs_offer or len(description) < _FULL_POSTING_CHARS:
        return ""
    region = job_region(location, description)
    refused = region != "india" and _SPONSOR_REFUSED_RE.search(description)
    return "Posting does not offer visa sponsorship" if region == "abroad" or refused else ""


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


def _other_job_function(title: str) -> str:
    """Why the title alone names a job outside the candidate's tracks, else ""."""
    if not _AI_TITLE_HINT_RE.search(title):
        for term in DEFAULT_NON_AI_TITLE_TERMS:
            if term in title.lower():
                return f"Non-AI job function in title ('{term.strip()}')"
    other_function = _NON_ENGINEERING_TITLE_RE.search(title)
    if other_function and not _ENGINEERING_TITLE_RE.search(title):
        return f"Not an engineering role ('{other_function.group(1).lower()}' in title)"
    return ""


def is_ai_relevant_job(title: str, description: str, fullstack_ok: bool = False) -> tuple[bool, str]:
    """Return True only if a posting substantively targets AI/GenAI/LLM engineering or AI video/creative work."""
    title_str = (title or "").strip()
    description = strip_site_footer(description or "")
    has_ai_title = bool(_AI_TITLE_HINT_RE.search(title_str))

    if is_creative_title(title_str) or is_creative_job(title_str, description):
        return True, ""
    if fullstack_ok and _FULLSTACK_TITLE_RE.search(title_str):
        return True, ""

    other_function = _other_job_function(title_str)
    if other_function:
        return False, other_function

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


def is_relevant_job(
    title: str, description: str, roles: list[str] | None = None, fullstack_ok: bool = False
) -> tuple[bool, str]:
    """The relevance gate for search.roles.

    A list of AI roles (or no list) keeps the AI gate. Other roles match on the posting's
    title; in a mixed list, a posting that passes the AI gate is kept as well. A title that
    matches an AI-family role such as "Machine Learning Engineer" is also kept.
    """
    if title_matches_role(title, roles_without_ai_words(roles)):
        return True, ""
    others = non_ai_roles(roles)
    if not others:
        return is_ai_relevant_job(title, description, fullstack_ok)
    if len(others) < len(roles or []) and is_ai_relevant_job(title, description, fullstack_ok)[0]:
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

    if is_creative_job(title, description):
        # The engineering word list above says little about video work: count the profile's own creative skills.
        wanted = _distinct(_AI_MEDIA_TOOL_RE, text) | _distinct(_CONTENT_WORK_RE, text)
        have = [name for name in profile_skills.values() if _distinct(_AI_MEDIA_TOOL_RE, name) & wanted
                or _distinct(_CONTENT_WORK_RE, name) & wanted]
        score = max(72 if has_ai_title else 0, min(80, 55 + 5 * len(have)))
        matched = have
        reason = f"Heuristic match on AI video/creative work ({', '.join(have[:6]) or 'no listed tool matches'})"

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


def _skip(
    reason: str, category: str, *, score: int = 0, years: float | None = None, evaluation: MatchEvaluation | None = None
) -> MatchDecision:
    return MatchDecision(
        score=score,
        years_required=years,
        reason=evaluation.reason if evaluation else reason,
        status="skipped",
        notes=reason,
        skip_category=category,
        matched_skills=evaluation.matched_skills if evaluation else [],
        missing_skills=evaluation.missing_skills if evaluation else [],
    )


def _max_review_years(config: dict[str, Any] | None) -> float:
    """Most years a posting may ask for: up to max_years is applied to, up to this is reviewed first."""
    matching_cfg = (config or {}).get("matching") or {}
    max_years = float(matching_cfg.get("max_years_experience", 1))
    return max(max_years, float(matching_cfg.get("review_max_years_experience", max_years)))


def _stated_years(title: str, url: str, description: str) -> float | None:
    """The minimum experience the posting states in its title, URL or "Experience" field."""
    explicit_years = _extract_explicit_title_years(title)
    url_years = extract_url_min_years(url)
    # No range in the URL: the posting's own "Experience" field is the next stated fact.
    # (It can sit past the part of the description the scorer is shown.)
    other_years = url_years if url_years is not None else extract_labeled_min_years(description)
    known = [years for years in (explicit_years, other_years) if years is not None]
    return max(known) if known else None


def _free_check_failure(
    title: str, description: str | None, location: str, company: str, url: str, config: dict[str, Any] | None
) -> MatchDecision | None:
    """The first hard rule the posting breaks, or None. No AI and no database.

    description None means only the search card has been read: a rule that needs the text is not applied.
    """
    matching_cfg = (config or {}).get("matching") or {}
    search_cfg = (config or {}).get("search") or {}
    title_only = description is None
    text = strip_site_footer(description or "")

    roles = configured_roles(config)
    others = non_ai_roles(roles)
    fullstack_ok = bool(search_cfg.get("fullstack_titles"))
    senior_keywords = keywords_not_asked_for(
        matching_cfg.get("senior_title_keywords") or DEFAULT_SENIOR_TITLE_KEYWORDS, config
    )
    if is_senior_title(title, senior_keywords):
        return _skip(f"Senior title excluded: {title}", "senior_title")
    excluded_term = find_excluded_title_term(title, get_exclude_title_terms(config))
    if excluded_term:
        kind = "your search.roles" if others else "target AI/GenAI roles"
        return _skip(f"Title outside {kind} (matched '{excluded_term}')", "role_not_target")

    if not title_only:
        not_relevant = is_relevant_job(title, text, roles, fullstack_ok)[1]
    elif title_matches_role(title, roles_without_ai_words(roles)):
        not_relevant = ""
    elif others and len(others) == len(roles):
        not_relevant = "Title does not match any of your search.roles"
    else:
        # A "Video Editor" card may be AI video work; only its description can tell.
        maybe_creative = _CREATIVE_WORK_TITLE_RE.search(title) and not _NEVER_CREATIVE_TITLE_RE.search(title)
        fullstack = fullstack_ok and _FULLSTACK_TITLE_RE.search(title)
        kept = maybe_creative or fullstack or is_creative_title(title)
        not_relevant = "" if kept else _other_job_function(title)
    if not_relevant:
        return _skip(not_relevant, "role_not_target")
    if re.search(r"\b(ph\.?d|doctorate)\b", title, re.I):
        return _skip(f"Title requires doctorate/PhD: {title}", "role_not_target")

    years, review_max = _stated_years(title, url, text), _max_review_years(config)
    if years is not None and years > review_max:
        return _skip(f"Skipped: requires {years:g} yrs experience (max {review_max:g})", "years_required", years=years)

    spam_keywords = matching_cfg.get("staffing_spam_keywords") or DEFAULT_STAFFING_SPAM_KEYWORDS
    spam, spam_reason = is_staffing_spam(title, company, text, spam_keywords)
    if spam:
        return _skip(spam_reason, "staffing_spam")
    if title_only:
        return None
    no_permission = _work_permission_problem(location, text, config)
    if no_permission:
        return _skip(no_permission, "work_authorization")
    if not matching_cfg.get("allow_ngo_internships", False):
        ngo, ngo_reason = is_mass_intake_ngo_internship(company, text)
        if ngo:
            if not uses_ai_wording(roles):
                ngo_reason = ngo_reason.replace(", not an AI engineering role", "")
            return _skip(ngo_reason, "volunteer_internship")
    return None


def passes_free_checks(
    title: str,
    description: str | None = None,
    location: str = "",
    company: str = "",
    config: dict[str, Any] | None = None,
    url: str = "",
) -> bool:
    """True when no hard rule rejects the posting. Costs no AI call and reads no database.

    With description None only the title is judged, for a search card whose page is not open yet.
    """
    return _free_check_failure(title or "", description, location or "", company or "", url or "", config) is None


# --- One company, several roles ---

_ROLE_PHRASES = (
    (re.compile(r"\bfull\s+stack\b"), "fullstack"),
    (re.compile(r"\b(?:back|front)\s+end\b"), lambda m: m.group(0).replace(" ", "")),
    (re.compile(r"\b(?:generative|gen|artificial)\s+(?:ai|intelligence)\b"), "ai"),
    (re.compile(r"\bmachine\s+learning\b|\blarge\s+language\s+models?\b"), "ai"),
)
_ROLE_SYNONYMS = {
    **dict.fromkeys(("genai", "gen", "generative", "ml", "llm", "llms", "nlp", "rag", "agentic", "agent",
                     "agents"), "ai"),
    **dict.fromkeys(("developer", "dev", "eng", "programmer", "engineering", "development", "sde", "swe"), "engineer"),
    **dict.fromkeys(("video", "videos", "vedio", "motion", "animation", "animator", "film", "filmmaker", "content",
                     "media", "graphic", "graphics", "visual", "creative", "reel", "reels"), "media"),
    **dict.fromkeys(("editor", "editing", "artist", "generator", "producer", "designer", "creation",
                     "specialist"), "creator"),
}
# Words that say who, where or how senior, not what the job is, and card labels once saved as titles.
_ROLE_NOISE = frozenset(
    "a an and the of for in at with to on or jr junior associate assistant intern internship trainee apprentice "
    "graduate fresher freshers "
    "entry level mid i ii 1 2 role job position opening hiring urgent immediate joiner wfh wfo "
    "work from home office onsite hybrid remote full part time contract permanent application applications years year yrs exp "
    "experience new week weeks month months day days ago easy apply be early applicant".split()
)


def _role_words(title: str) -> frozenset[str]:
    text = normalize_title(title)
    for pattern, plain in _ROLE_PHRASES:
        text = pattern.sub(plain, text)
    words = (_ROLE_SYNONYMS.get(word, word) for word in text.split() if word not in _ROLE_NOISE and not word.isdigit())
    return frozenset(words)


def _same_role(title: str, other: str) -> bool:
    """True when two titles name the same or a very similar job. An unreadable title counts as the same."""
    a, b = _role_words(title), _role_words(other)
    if not a or not b or a == b:
        return True
    if ("media" in a) != ("media" in b):
        return False  # AI video work and AI engineering share the word AI, not the job
    smaller = min(a, b, key=len)
    if len(smaller) >= 2 and smaller == a & b:
        return True  # "AI Engineer" inside "AI Engineer Python"
    return len(a & b) / len(a | b) >= 0.6


def _counts_as_application(row: dict[str, Any], tracker: JobTracker, config: dict[str, Any] | None) -> bool:
    """False for an old application that was never scored and would be refused today."""
    if row.get("score") or str(row.get("status") or "") != "applied":
        return True  # scored, or NOT verified: something may have been sent, so it counts
    stored = {}
    try:
        stored = dict(tracker.get_job(int(row["id"])) or {})
    except (KeyError, TypeError, ValueError):
        logger.debug("No stored posting for application %s", row.get("id"))
    return passes_free_checks(
        str(row.get("title") or stored.get("title") or ""),
        str(stored.get("description") or ""),
        str(stored.get("location") or ""),
        str(stored.get("company") or ""),
        config,
        str(stored.get("url") or ""),
    )


def cooldown_blocks(tracker: JobTracker, title: str, company: str, config: dict[str, Any] | None) -> str:
    """Why this company must not get another application now, or "".

    Within company_cooldown_days the same or a very similar role is not applied to twice, and one
    company gets at most max_roles_per_company clearly different roles.
    """
    matching_cfg = (config or {}).get("matching") or {}
    days = int(matching_cfg.get("company_cooldown_days", 30))
    if not (company or "").strip():
        return ""
    reason = f"Already applied to {company} within last {days} days"
    lookup = getattr(tracker, "recent_company_applications", None)
    rows = lookup(company, days) if callable(lookup) else None
    if not isinstance(rows, (list, tuple)):
        return reason if tracker.was_company_applied_recently(company, days=days) else ""

    roles: list[str] = []  # one title per clearly different role
    for row in rows:
        if not _counts_as_application(row, tracker, config):
            continue
        earlier = str(row.get("title") or "")
        if _same_role(title, earlier):
            return f"{reason} (similar role: '{earlier}')"
        if not any(_same_role(earlier, known) for known in roles):
            roles.append(earlier)
    limit = max(1, int(matching_cfg.get("max_roles_per_company", 2)))
    return f"{reason} for {len(roles)} different roles (limit {limit})" if len(roles) >= limit else ""


# --- When an old decision no longer holds ---

# Raise this when a hard rule in this file changes, so earlier skips are looked at again.
_RULES_VERSION = 2
_CONTACT_FIELDS = ("name", "email", "phone", "links")  # who you are, not how well a job fits
_NOT_SCORING_SETTINGS = ("tailor_resume_min_score", "company_cooldown_days", "max_roles_per_company")


def _in_fixed_order(value: Any) -> Any:
    """The same value whatever order its lists and keys were written in."""
    if isinstance(value, dict):
        return {str(k): _in_fixed_order(v) for k, v in sorted(value.items(), key=lambda item: str(item[0]))}
    if isinstance(value, (list, tuple, set, frozenset)):
        return sorted((_in_fixed_order(v) for v in value), key=lambda v: json.dumps(v, ensure_ascii=False, default=str))
    return value


def decision_fingerprint(config: dict[str, Any] | None, profile: dict[str, Any] | None) -> str:
    """Hash of everything a queue/skip decision depends on; it changes when old decisions should be made again."""
    matching_cfg = (config or {}).get("matching") or {}
    search_cfg = (config or {}).get("search") or {}
    basis = {
        "rules": _RULES_VERSION,
        "matching": {k: v for k, v in matching_cfg.items() if k not in _NOT_SCORING_SETTINGS},
        "exclude_titles": get_exclude_title_terms(config),
        "roles": search_cfg.get("roles") or [],
        "fullstack": bool(search_cfg.get("fullstack_titles")),
        "sponsorship": bool(search_cfg.get("require_sponsorship_offer")),
        "profile": {
            k: v for k, v in (profile or {}).items() if not str(k).startswith("_") and k not in _CONTACT_FIELDS
        },
    }
    text = json.dumps(_in_fixed_order(basis), ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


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
    job that has already been through those checks. Without `gemini` no AI is asked: the
    keyword scorer decides, and says "Heuristic" so the engine scores the job again later.
    """
    matching_cfg = (config or {}).get("matching") or {}
    max_years = float(matching_cfg.get("max_years_experience", 1))
    # Jobs asking for more than max_years but at most review_max are queued for the
    # review lane (you approve before submit) instead of being skipped outright.
    review_max = _max_review_years(config)
    min_score = int(matching_cfg.get("min_match_score", 65))

    title = str(job.get("title") or "")
    company = str(job.get("company") or "")
    location = str(job.get("location") or "")
    description = strip_site_footer(str(job.get("description") or ""))
    url = str(job.get("url") or "")

    failure = _free_check_failure(title, description, location, company, url, config)
    if failure is not None:
        logger.info("Skipped job '%s' (%s): %s", title, company.replace("\n", " "), failure.notes)
        return failure
    explicit_years = _stated_years(title, url, description)
    creative = is_creative_job(title, description)

    if tracker is not None:
        reason = cooldown_blocks(tracker, title, company, config)
        if reason:
            logger.info("Skipped job '%s' (%s): %s", title, company, reason)
            return _skip(reason, "recent_company")

        dup = tracker.find_cross_platform_duplicate(title, company, exclude_job_id=job.get("id"))
        if dup is not None:
            reason = f"Cross-platform duplicate of job #{dup['id']} on {dup['platform']}"
            logger.info("Skipped job '%s' (%s): %s", title, company, reason)
            return _skip(reason, "cross_platform_duplicate")

    roles = configured_roles(config)
    ai_wording = uses_ai_wording(roles, title, description)
    if not ai_wording:
        focus = (
            f"The candidate is looking for these roles: {', '.join(roles)}. Score how well this candidate fits "
            "this role on a 0-100 scale based on the skills and experience the posting asks for, "
        )
    elif creative:
        focus = (
            "Score how well this candidate fits this AI video / creative technology role on a 0-100 scale based on "
            "AI-assisted video, 3D, animation, generative images, code and prompt engineering, "
        )
    else:
        focus = (
            "Score how well this candidate fits this AI/Generative AI role on a 0-100 scale based on "
            "LLMs, RAG, LangChain, prompt engineering, Python, and full-stack development with AI features, "
        )
    prompt = (
        f"{focus}"
        "and extract `years_required` (minimum years of professional experience required; 0 for fresher/entry-level/unspecified).\n\n"
        f"CANDIDATE PROFILE:\n{json.dumps(profile, ensure_ascii=False)}\n\n"
        f"JOB TITLE: {title}\n"
        f"COMPANY: {company}\n"
        f"LOCATION: {location}\n"
        f"DESCRIPTION: {posting_for_prompt(description, 6000)}"
    )

    try:
        if gemini is None:
            raise GeminiAPIError("no AI client was given")
        evaluation = gemini.generate_json(
            prompt=prompt,
            schema=MatchEvaluation,
            system_instruction=(
                _ROLE_SYSTEM_INSTRUCTION if not ai_wording else _CREATIVE_SYSTEM_INSTRUCTION if creative else _SYSTEM_INSTRUCTION
            ),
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
        return _skip(notes, "years_required", score=score, years=years_req, evaluation=evaluation)

    outcome_note = ""
    learn_from = tracker if tracker is not None else outcome_tracker
    if learn_from is not None:
        score, outcome_note = _apply_outcome_learning(job, score, config, learn_from)

    if score < min_score:
        notes = f"Skipped: match score {score} < min {min_score}{outcome_note}"
        logger.info("Skipped job '%s' (%s): %s", title, company, notes)
        return _skip(notes, "low_score", score=score, years=years_req, evaluation=evaluation)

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
