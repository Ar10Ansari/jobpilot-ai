"""Per-job cover note, recruiter email, follow-up draft, and literal email extraction."""

from __future__ import annotations

import json
import re
from typing import Any

from pydantic import BaseModel

from jobpilot.config import get_exclude_terms
from jobpilot.document_checks import fact_warnings, posting_for_prompt
from jobpilot.gemini_client import (
    ExcludedTermError,
    GeminiAPIError,
    GeminiClient,
    call_json_checked,
    find_excluded_terms,
)
from jobpilot.logger import get_logger
from jobpilot.matcher import uses_ai_wording
from jobpilot.profile_facts import (
    candidate_name,
    education_years,
    facts_show,
    has_term,
    is_media_skill,
    portfolio_link,
    project_key,
    project_link,
    showreel_link,
    skill_terms,
    video_project,
    with_scheme,
)

logger = get_logger("tailor")

_EMAIL_REGEX = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_IGNORED_LOCAL_PARTS = {
    "noreply",
    "no-reply",
    "donotreply",
    "do-not-reply",
    "mailer-daemon",
    "postmaster",
    "privacy",
    "abuse",
    "legal",
    "unsubscribe",
    "bounce",
}
_IGNORED_DOMAINS = {
    "example.com",
    "example.org",
    "test.com",
    "sentry.io",
    "w3.org",
    "schema.org",
}


class TailoredContent(BaseModel):
    cover_note: str
    email_subject: str
    email_body: str
    tailored_summary: str = ""
    resume_highlights: list[str] = []


class FollowupDraft(BaseModel):
    subject: str
    body: str


_SYSTEM_INSTRUCTION = (
    "You write concise, authentic job application notes and recruiter outreach emails. "
    "Use ONLY facts, education, projects, skills, and experience present in the candidate profile JSON. "
    "NEVER invent projects, companies, years of experience, or metrics."
)


def extract_recruiter_email(job_description: str, poster_contact_text: str = "") -> str:
    """Extract an email address ONLY if literally printed in the job posting or poster's public contact info."""
    combined = f"{poster_contact_text or ''}\n{job_description or ''}"
    if not combined.strip():
        return ""
    for match in _EMAIL_REGEX.finditer(combined):
        email = match.group(0).strip()
        local, _, domain = email.partition("@")
        if local.lower() in _IGNORED_LOCAL_PARTS:
            continue
        if domain.lower() in _IGNORED_DOMAINS:
            continue
        return email
    return ""


_PERSON_WORD = re.compile(
    r"\b(?:engineer|developer|technologist|creator|artist|editor|animator|designer|specialist|producer|generalist|"
    r"director|filmmaker|graduate|student)\b",
    re.I,
)
_WORK_VERB = re.compile(
    r"^(?:built|produced|created|designed|developed|made|shipped|wrote|edited|animated|directed|launched|"
    r"make|create|produce|build|design|edit|animate)\b",
    re.I,
)


def _first_person(sentence: str) -> str:
    """A resume line as a letter sentence: "Built X." -> "I built X.", "Video editor with Y." -> "I am a video editor
    with Y.". "" when the line has another shape (a heading such as "Frontend: React"), so it is left out."""
    text = sentence.strip()
    if not text:
        return ""
    if not text.endswith((".", "!", "?")):
        text += "."
    if text.startswith("I "):
        return text
    first = text.split()[0]
    lowered = text[0].lower() + text[1:] if first[1:].islower() else text
    if _WORK_VERB.match(text):
        return f"I {lowered}"
    head = re.split(r",|\bwith\b|\bwho\b", text, maxsplit=1)[0]
    if not _PERSON_WORD.search(head):
        return ""
    if first.lower() in ("a", "an"):
        return f"I am {lowered}"
    spelled = first.isupper() and first[0] in "FHLMNRSX"  # "an LLM engineer", "an NLP developer"
    vowel = first[0].lower() in "aeiou" and not re.match(r"u(?:ni|x|i\b)", first, re.I)
    return f"I am {'an' if spelled or vowel else 'a'} {lowered}"


def _degree_sentence(profile: dict[str, Any]) -> str:
    education = next((e for e in (profile.get("education") or []) if isinstance(e, dict) and e.get("degree")), {})
    degree = str(education.get("degree") or "").strip()
    year = education_years(education)[1]
    return f"I hold a {degree}{f' ({year})' if year else ''}." if degree else ""


def _creative_background(profile: dict[str, Any], skills: list[str]) -> list[str]:
    """Letter sentences for a video or design job: the candidate, the video project, freelance image work, tools."""
    who = next((x for _, s, _ in _sentences(str(profile.get("summary") or "")) if (x := _first_person(s))), "")
    out = [who or _degree_sentence(profile)]
    project = video_project(profile)
    built = project_key(project)
    if built:
        stack = ", ".join(str(t).strip() for t in (project.get("tech_stack") or [])[:3] if str(t).strip())
        out.append(f"I built {built}{f' with {stack}' if stack else ''}.")
        out.append(next((x for h in project.get("highlights") or [] if (x := _first_person(str(h)))), ""))
    for exp in (e for e in (profile.get("experience") or []) if isinstance(e, dict)):
        where = f"{exp.get('role') or ''} {exp.get('company') or ''}"
        lines = [str(h) for h in (exp.get("highlights") or [])]
        if not is_media_skill(" ".join([where, *lines])):
            continue
        done = next((x for h in lines if (x := _first_person(h)).startswith("I ") and not x.startswith("I am ")), "")
        if done:
            freelance = re.search(r"freelanc|self-employed", where, re.I)
            out.append(f"{'In my freelance work' if freelance else 'In my work'}, {done}")
            break
    tools = [s for s in skills if is_media_skill(s)][:6]
    if tools:
        out.append(f"My core skills include {', '.join(tools)}.")
    return [x for x in out if x]


def _general_background(profile: dict[str, Any], skills: list[str]) -> list[str]:
    """Letter sentences for an engineering job. Each appears only when the profile has the fact it states."""
    courses = (str(c).split(",")[0].strip().rstrip(".") for c in (profile.get("certifications") or []))
    course = next((c for c in courses if c), "")
    degree = _degree_sentence(profile)
    out = [degree] if degree else []
    if course:
        out.append(f"My training includes {course}.")
    if skills:
        out.append(f"My core skills include {', '.join(skills[:6])}.")
    built, stack = _first_project(profile)
    if built:
        out.append(f"I built {built}{f' with {stack}' if stack else ''}.")
    return out


def _first_project(profile: dict[str, Any]) -> tuple[str, str]:
    """(short name, first three tools) of the first project, both from that project's own entry."""
    project = next((p for p in (profile.get("projects") or []) if isinstance(p, dict)), {})
    tools = [str(t).strip() for t in (project.get("tech_stack") or [])[:3]]
    return project_key(project), ", ".join(t for t in tools if t)


def _fallback_tailored(
    job: dict[str, Any],
    profile: dict[str, Any],
    terms: list[str],
    roles: list[str] | None = None,
) -> TailoredContent:
    """Build deterministic grounded application copy strictly from profile facts."""
    profile = profile_for_job(job, profile)
    name = candidate_name(profile)
    ai_wording = uses_ai_wording(roles, str(job.get("title") or ""), str(job.get("description") or ""))
    title = (job.get("title") or ("AI / Generative AI Engineer" if ai_wording else "open")).strip()
    company = (job.get("company") or "your team").strip()
    skills = [str(s) for s in (profile.get("skills") or [])]
    hay = f"{title}\n{job.get('description', '')}".lower()
    matched_skills = [s for s in skills if any(has_term(hay, t) for t in skill_terms(s))]
    ordered = matched_skills + [s for s in skills if s not in matched_skills]
    project = next((p for p in (profile.get("projects") or []) if isinstance(p, dict)), {})
    portfolio_url = portfolio_link(profile)

    creative = _is_creative(job)
    background = _creative_background(profile, ordered) if creative else []
    background_text = " ".join(background or _general_background(profile, ordered))

    tools = [s for s in ordered if is_media_skill(s)] if creative else []
    skill_line = ", ".join((tools or ordered)[:6])
    summary_line = f"Targeting {title} at {company}{f', skilled in {skill_line}' if skill_line else ''}."
    built, stack = _first_project(profile)
    if built:
        summary_line += f" Built {built}{f' with {stack}' if stack else ''}."
    see_work = f"You can see my work at {with_scheme(portfolio_url)}." if creative and portfolio_url else ""
    cover = " ".join(
        x
        for x in (
            f"I am applying for the {title} role at {company}.",
            background_text,
            see_work,
            "I am eager to contribute to your AI engineering initiatives."
            if ai_wording and not creative
            else "I am eager to contribute to your team.",
        )
        if x
    )
    closing = "My tailored resume is attached for your review"
    closing += f", and you can explore my projects at {with_scheme(portfolio_url)}." if portfolio_url else "."
    body = "\n\n".join(
        x
        for x in (
            f"Dear Hiring Team at {company},",
            f"I am writing to express my interest in the {title} position.",
            background_text,
            closing,
            f"Best regards,\n{name}",
        )
        if x
    )
    # The same claims check as for AI copy: a sentence it does not accept is left out, never sent.
    names = (title, company)
    res = TailoredContent(
        cover_note=_drop_unsupported(cover, profile, names),
        email_subject=f"Application for {title} - {name}",
        email_body=_drop_unsupported(body, profile, names),
        tailored_summary=_drop_unsupported(summary_line, profile, names),
        resume_highlights=[str(h).strip() for h in (project.get("highlights") or [])[:2] if str(h).strip()],
    )
    res = _with_work_links(res, job, profile)
    if find_excluded_terms(res, terms):
        raise ValueError("Fallback tailored content contained an excluded term")
    return res


_PUFFERY = re.compile(
    r"proven (?:track record|ability)|extensive|\bexpert\b|high-traffic|at scale|scalable|years? of experience|e-commerce platform",
    re.IGNORECASE,
)
_PRODUCTION = re.compile(r"\bproduction[\s-](?:grade|ready|quality|level)\b", re.I)
_WISH = (
    r"seeking|want(?:s|ing)? to|would (?:like|love) to|hop(?:e|ing) to|eager to|excited (?:to|about|by)|keen to|"
    r"look(?:ing)? (?:to|for|forward to)|aim(?:ing)? to|aspire to|interested in|drawn to|motivated to|ready to|"
    r"(?:well[\s-](?:prepared|equipped|suited)|able) to|opportunity to|\bgoal\b"
)
_WISH_RE = re.compile(rf"\b(?:{_WISH})\b", re.I)
# What stands closest before "production-grade" says whose work it is: the candidate's own, or a goal
# or the employer's product.
_OWN_WORK_RE = re.compile(
    r"\b(?:built|developed|shipped|delivered|designed|created|deployed|launched|engineered|wrote|having|"
    r"I (?:build|develop|ship|deliver|design|create)|I have|I've|experienced?|expertise|background|ability|skills? in|"
    r"skilled|proficien\w+|foundation in|track record|my(?: [\w-]+){0,2}(?: is| are| was)?\s*$)",
    re.I,
)
_NOT_YET_RE = re.compile(r"\bnot (?:yet )?(?:[\w-]+ ){0,2}$", re.I)


def _claims_production(sentence: str) -> list[str]:
    """ "production-grade" and the like, when the sentence says it about work already done rather than a goal."""
    found = []
    for match in _PRODUCTION.finditer(sentence):
        before = sentence[: match.start()]
        wish = [m.end() for m in _WISH_RE.finditer(before)]
        # "eager to use my skills to build ..." is still the goal; "I used Python to build ..." is not.
        aims = r"\byour\b"
        if wish:
            aims += r"|\bto (?:design|build|develop|create|deliver|ship|help|support|contribute)\b"
        goal = max([*wish, *(m.end() for m in re.finditer(aims, before, re.I))], default=-1)
        own = max((m.end() for m in _OWN_WORK_RE.finditer(before)), default=-1)
        if not _NOT_YET_RE.search(before) and own >= goal:
            found.append(re.sub(r"\s+", " ", match.group(0).lower()))
    return found


_SENTENCE_GAP = re.compile(r"(?<=[.!?])\s+|\n\s*\n\s*|\n(?=\s*[-*\u2022]\s)")
_GREETING = re.compile(r"\s*(?:dear|hi|hello|hey|greetings)\b[^\n.!?]{0,120}\n\s*", re.I)
_NOT_AN_END = re.compile(r"(?:\b[A-Za-z]\.|\b(?:e\.g|i\.e|vs|inc|ltd|pvt|co|dr|mr|ms|mrs|approx)\.)$", re.I)


def _sentences(text: str) -> list[tuple[int, str, str]]:
    """(position, sentence, white space after it). "B.S. in" and "e.g. X" do not end a sentence."""
    text = (text or "").strip()
    parts: list[tuple[int, str, str]] = []
    start = 0
    greeting = _GREETING.match(text)
    if greeting:
        start = greeting.end()
        line = greeting.group(0)
        parts.append((0, line.strip(), line[len(line.rstrip()):]))
    for gap in _SENTENCE_GAP.finditer(text, start):
        piece = text[start : gap.start()]
        same_line = "\n" not in gap.group(0)
        if same_line and (text[gap.end() : gap.end() + 1].islower() or _NOT_AN_END.search(piece)):
            continue
        if piece.strip():
            parts.append((start, piece.strip(), gap.group(0)))
        start = gap.end()
    if text[start:].strip():
        parts.append((start, text[start:].strip(), ""))
    return parts


_AD_WORDS = r"(?:ads?|advert\w*|videos?|promos?|promotional|trailers?|films?|reels?|animations?)"


def _speaks_of_a_video_for(sentence: str, project: str) -> bool:
    """True for "a product ad for Nestaro" or "Nestaro's promo video": how the video was made, not the app."""
    name = re.escape(project)
    return bool(
        re.search(rf"\b{_AD_WORDS}\b[^.]{{0,20}}\b(?:for|of|about)\s+(?:the\s+)?{name}", sentence)
        or re.search(rf"{name}(?:'s|\u2019s)?\s+(?:\w+\s+){{0,2}}{_AD_WORDS}\b", sentence)
    )


def _project_facts(profile: dict[str, Any]) -> dict[str, tuple[str, str]]:
    """short name -> (what its own entry says, what is said anywhere about a video made for it), in lower case."""
    projects = [p for p in (profile.get("projects") or []) if isinstance(p, dict) and project_key(p)]
    extras = ((profile.get("creative") or {}).get("highlights") or {}).items()
    own: dict[str, str] = {}
    lines: list[str] = []
    for proj in projects:
        bullets = [str(h) for h in proj.get("highlights") or []]
        bullets += [str(h) for key, more in extras if str(proj.get("name") or "").startswith(key) for h in more or []]
        lines += bullets
        parts = [*map(str, proj.get("tech_stack") or []), *bullets, str(proj.get("description") or "")]
        own[project_key(proj).lower()] = "\n".join(parts).lower()
    lines = [line.lower() for line in lines]
    return {
        name: (facts, "\n".join(x for x in lines if _speaks_of_a_video_for(x, name))) for name, facts in own.items()
    }


def _sentence_claims(
    sentence: str, profile: dict[str, Any], projects: dict[str, tuple[str, str]], names: tuple[str, ...]
) -> list[str]:
    """The claims in one sentence that the profile does not support."""
    whole = plain = re.sub(r"\s+", " ", re.sub("[\u2010\u2011]", "-", sentence))
    for name in filter(None, names):
        plain = plain.replace(name, "...")  # a job called "Expert AI Trainer" is not a claim to be an expert
        if " " in name:  # but a company called "LangChain" must not hide a claim to have used LangChain
            whole = whole.replace(name, "...")
    own = json.dumps(profile, ensure_ascii=False).lower()
    found = [m.group(0).lower() for m in _PUFFERY.finditer(plain) if m.group(0).lower() not in own]
    found += _claims_production(plain)
    low = whole.lower()
    named = [name for name in projects if has_term(low, name)]
    if not named:
        return found
    # Several projects in one sentence: a skill is fine when any of them used it.
    facts = "\n".join(projects[n][0] + ("\n" + projects[n][1] if _speaks_of_a_video_for(low, n) else "") for n in named)
    for term in {t for skill in (profile.get("skills") or []) for t in skill_terms(str(skill))}:
        if has_term(low, term) and not facts_show(facts, term):
            found.append(f"{' / '.join(named)} + {term}")
    return found


def _says_production_done(profile: dict[str, Any]) -> bool:
    """True when the profile itself says finished work is production-grade ("Seeking ..." does not count)."""
    texts = [str(profile.get("summary") or "")]
    for entry in [*(profile.get("projects") or []), *(profile.get("experience") or [])]:
        if isinstance(entry, dict):
            texts += [str(entry.get("description") or ""), *map(str, entry.get("highlights") or [])]
    return any(_claims_production(s) for text in texts for _, s, _ in _sentences(text))


def _flagged_sentences(
    text: str, profile: dict[str, Any], names: tuple[str, ...] = ()
) -> dict[int, tuple[str, list[str]]]:
    """position -> (sentence, its unsupported claims). `names` (job title, company) are not claims about anyone."""
    projects = _project_facts(profile)
    production_ok = _says_production_done(profile)
    out = {}
    for at, sentence, _ in _sentences(text):
        claims = _sentence_claims(sentence, profile, projects, names)
        if production_ok:
            claims = [c for c in claims if not _PRODUCTION.fullmatch(c)]
        claims += fact_warnings({"facts": sentence}, profile, names[1] if len(names) > 1 else "")
        if claims:
            out[at] = (sentence, sorted(set(claims)))
    return out


def unsupported_claims(text: str, profile: dict[str, Any]) -> list[str]:
    """Claims in AI-written copy that the candidate's resume does not make.

    Three kinds: words of scale, seniority or track record that the profile never uses; finished work
    called production-grade; and a sentence that names projects together with a skill none of them used.
    """
    return sorted({c for _, claims in _flagged_sentences(text, profile).values() for c in claims})


_LEANS_ON_LAST = re.compile(r"^(?:it|this|these|those|they|that|there|both|here)\b", re.I)


def _drop_unsupported(text: str, profile: dict[str, Any], names: tuple[str, ...] = ()) -> str:
    """The text without its flagged sentences, nor a following "It also ..." that would lose its subject."""
    flagged = _flagged_sentences(text, profile, names)
    if not flagged:
        return text
    kept: list[tuple[str, str]] = []
    dropped = False
    for at, sentence, gap in _sentences(text):
        dropped = at in flagged or (dropped and bool(_LEANS_ON_LAST.match(sentence)))
        if not dropped:
            kept.append((sentence, gap))
        elif kept and "\n" in gap and "\n" not in kept[-1][1]:
            kept[-1] = (kept[-1][0], gap)  # keep the paragraph break that followed the dropped sentence
    return "".join(sentence + gap for sentence, gap in kept).strip()


_MIN_LETTER_WORDS = 45


def _still_a_letter(text: str, profile: dict[str, Any]) -> bool:
    """Enough is left to send, and it still says something about the candidate."""
    low = text.lower()
    facts = [project_key(p).lower() for p in (profile.get("projects") or []) if isinstance(p, dict)]
    facts += [t for skill in (profile.get("skills") or []) for t in skill_terms(str(skill))]
    return len(text.split()) >= _MIN_LETTER_WORDS and any(f and has_term(low, f) for f in facts)


_ASKS_FOR_WORK = re.compile(
    r"\bportfolio\b|\bshow[\s-]?reel\b|\bdemo reel\b|\b(?:work|video|writing|design|code|project) samples?\b|"
    r"\bsamples? of (?:your|previous|past|the)\b|\b(?:project|github|work) links?\b|"
    r"\blinks? to (?:your|any|some|relevant|past)\b|\bgithub (?:profile|repo\w*|url)\b",
    re.I,
)
_ASKS_FOR_REEL = re.compile(r"\breels?\b|\bshow[\s-]?reel\b|\bvideo samples?\b", re.I)
_SIGN_OFF = re.compile(
    r"\n+(?=(?:(?:best|kind|warm)\s+)?(?:regards|wishes|best|sincerely|yours|thank you|thanks)\b[^\n]{0,20}(?:\n|$))",
    re.I,
)


def _bare(link: str) -> str:
    return re.sub(r"^https?://(?:www\.)?", "", link.strip().lower()).rstrip("/")


def _add_line(text: str, line: str) -> str:
    """Put a sentence at the end of the letter, before "Best regards" when it has one."""
    sign_off = _SIGN_OFF.search(text)
    if sign_off:
        return f"{text[: sign_off.start()]} {line}{text[sign_off.start():]}"
    return f"{text} {line}".strip()


def _with_work_links(content: TailoredContent, job: dict[str, Any], profile: dict[str, Any]) -> TailoredContent:
    """When the posting asks for a portfolio, showreel or samples, make sure both letters carry the link."""
    description = str(job.get("description") or "")
    if not _ASKS_FOR_WORK.search(description) and not (_is_creative(job) and _ASKS_FOR_REEL.search(description)):
        return content
    links = [("portfolio", with_scheme(portfolio_link(profile)))]
    label, reel = showreel_link(profile)
    if _ASKS_FOR_REEL.search(description):
        links.append((label if label == "Instagram" else label.lower(), reel))
    changes = {}
    for field in ("cover_note", "email_body"):
        text = getattr(content, field)
        for what, link in links:
            if text and link and _bare(link) not in text.lower():
                text = _add_line(text, f"My {what} is at {link}.")
        changes[field] = text
    return content.model_copy(update=changes)


def _is_creative(job: dict[str, Any]) -> bool:
    from jobpilot.matcher import is_creative_job

    return is_creative_job(str(job.get("title") or ""), str(job.get("description") or ""))


def profile_for_job(job: dict[str, Any], profile: dict[str, Any]) -> dict[str, Any]:
    """The profile as it should be presented for this job: video work first for creative roles.

    Only reorders and uses facts stored in profile.json (`creative`); adds nothing itself.
    """
    creative = profile.get("creative")
    if not creative or not _is_creative(job):
        return profile
    projects = [dict(p) for p in (profile.get("projects") or [])]
    for proj in projects:
        name = str(proj.get("name") or "")
        if not proj.get("url"):
            link = project_link(proj, profile).removeprefix("https://")
            if link:
                proj["url"] = link
        for key, extra in (creative.get("highlights") or {}).items():
            if name.startswith(key):
                own = proj.get("highlights") or []
                proj["highlights"] = [*(h for h in extra if h not in own), *own]  # safe to run twice
    lead = str(video_project(profile).get("name") or "")
    projects.sort(key=lambda p: 0 if lead and str(p.get("name") or "") == lead else 1)
    skills = [str(s) for s in (profile.get("skills") or [])]
    first = [s for s in creative.get("skills_first") or [] if s in skills]
    return {
        **profile,
        "summary": creative.get("summary") or profile.get("summary"),
        "projects": projects,
        "skills": first + [s for s in skills if s not in first],
        **{key: creative[key] for key in ("showreel", "instagram") if creative.get(key)},
    }


def _rejected(
    content: TailoredContent, profile: dict[str, Any], names: tuple[str, ...]
) -> list[tuple[str, list[str]]]:
    """(sentence, claims) for every sentence of the letter and email that the profile does not support."""
    fields = (content.cover_note, content.email_subject, content.email_body)
    found = [item for text in fields for item in _flagged_sentences(text, profile, names).values()]
    return list({sentence: (sentence, claims) for sentence, claims in found}.values())


def _log_rejected(rejected: list[tuple[str, list[str]]], step: str) -> None:
    for sentence, claims in rejected:
        reasons = ", ".join(claims)
        logger.warning("Tailored copy made claims the resume does not (%s); %s: %r", reasons, step, sentence[:300])


def _keep_true_parts(
    content: TailoredContent, fallback: TailoredContent, profile: dict[str, Any], names: tuple[str, ...]
) -> TailoredContent:
    """Drop only the sentences that are not supported; a text with too little left becomes the fact-only one."""
    changes: dict[str, str] = {}
    for field in ("cover_note", "email_body"):
        text = _drop_unsupported(getattr(content, field), profile, names)
        if text != getattr(content, field) and not _still_a_letter(text, profile):
            logger.warning("Too little of the %s was left; using the fact-only template.", field)
            text = getattr(fallback, field)
        changes[field] = text
    if _flagged_sentences(content.email_subject, profile, names):
        changes["email_subject"] = fallback.email_subject
    return content.model_copy(update=changes)


def tailor_for_job(
    job: dict[str, Any],
    profile: dict[str, Any],
    gemini: GeminiClient | None = None,
    exclude_terms: list[str] | None = None,
    roles: list[str] | None = None,
) -> TailoredContent:
    """Generate a tailored cover note and recruiter email strictly from profile facts and exclude_terms.

    gemini=None means no AI: the copy is the fact-only template.
    """
    profile = profile_for_job(job, profile)
    terms = get_exclude_terms() if exclude_terms is None else exclude_terms
    if gemini is None:
        return _fallback_tailored(job, profile, terms)
    excl_line = f"- NEVER mention any of these excluded terms: {', '.join(terms)}.\n" if terms else ""
    prompt = (
        "Generate:\n"
        "1. `cover_note`: A crisp 90-140 word application note tailored to the role and company.\n"
        "2. `email_subject`: A clear subject line including the role title and candidate name.\n"
        "3. `email_body`: A polite, concise 100-150 word email to a hiring contact with resume attached, including the candidate's portfolio URL when the profile has one.\n"
        "4. `tailored_summary`: A 2-sentence ATS resume summary positioning the candidate's real skills/projects for THIS JD.\n"
        "5. `resume_highlights`: Up to 2 grounded project bullet highlights selected/phased for THIS JD from the candidate's real project details.\n\n"
        "STRICT RULES:\n"
        "- Use ONLY facts from CANDIDATE PROFILE below.\n"
        "- Do NOT claim skills, certifications, or experience not in the profile.\n"
        "- Each project used ONLY the tools in its own tech_stack and highlights. Never say a project used another skill.\n"
        "- No claims of scale, seniority or track record: never write proven, extensive, expert, scalable, high-traffic or years of experience.\n"
        "- Never call the candidate's past work production-grade or production-ready.\n"
        "- If the posting asks for a portfolio, showreel or samples, put the portfolio URL in the `cover_note` too.\n"
        f"{excl_line}"
        "- Keep tone professional, direct, and grounded.\n\n"
        f"CANDIDATE PROFILE:\n{json.dumps(profile, ensure_ascii=False)}\n\n"
        f"JOB TITLE: {job.get('title', '')}\n"
        f"COMPANY: {job.get('company', '')}\n"
        f"LOCATION: {job.get('location', '')}\n"
        f"DESCRIPTION: {posting_for_prompt(job.get('description'), 4500)}"
    )

    def ask(text: str) -> TailoredContent:
        return call_json_checked(
            gemini,
            prompt=text,
            schema=TailoredContent,
            system_instruction=_SYSTEM_INSTRUCTION,
            temperature=0.2,
            exclude_terms=terms,
        )

    try:
        result = ask(prompt)
    except GeminiAPIError as exc:
        logger.warning("Gemini tailoring unavailable (%s); using grounded deterministic template.", exc)
        return _fallback_tailored(job, profile, terms, roles)
    names = (str(job.get("title") or "").strip(), str(job.get("company") or "").strip())
    rejected = _rejected(result, profile, names)
    if rejected:
        _log_rejected(rejected, "asking once more")
        listed = "\n".join(f"- {sentence} [not supported: {', '.join(claims)}]" for sentence, claims in rejected)
        try:
            second = ask(
                f"{prompt}\n\nIMPORTANT CORRECTION: an earlier draft contained these sentences, which the profile "
                "does not support. Write it again without these claims, and without other claims the profile does "
                f"not make:\n{listed}"
            )
            left = _rejected(second, profile, names)
            if len(left) <= len(rejected):
                result, rejected = second, left
        except (GeminiAPIError, ExcludedTermError) as exc:
            logger.warning("No second draft (%s); keeping the true sentences of the first.", exc)
    if rejected:
        _log_rejected(rejected, "leaving the sentence out")
        result = _keep_true_parts(result, _fallback_tailored(job, profile, terms, roles), profile, names)
    logger.debug("Tailored copy for '%s' at '%s'", job.get("title", ""), job.get("company", ""))
    return _with_work_links(result, job, profile)


def _fallback_followup(
    email_record: dict[str, Any],
    profile: dict[str, Any],
    terms: list[str],
    roles: list[str] | None = None,
) -> FollowupDraft:
    """Deterministic grounded 7-day follow-up draft when Gemini is temporarily unavailable."""
    name = candidate_name(profile)
    title = (email_record.get("job_title") or "the open role").strip()
    company = (email_record.get("company") or "your team").strip()
    skills = ", ".join(str(x) for x in (profile.get("skills") or [])[:4])
    background = f" with my background in {skills}" if skills else ""
    orig_subj = (email_record.get("subject") or f"Application for {title} - {name}").strip()
    draft = FollowupDraft(
        subject=f"Re: {orig_subj}",
        body=(
            f"Dear Hiring Team at {company},\n\n"
            f"I hope you are doing well. I am following up on my recent application for the {title} role. "
            f"I remain very interested in contributing to {company}{background}.\n\n"
            f"Best regards,\n{name}"
        ),
    )
    if find_excluded_terms(draft, terms):
        raise ValueError("Fallback follow-up contained an excluded term")
    return draft


def draft_followup_email(
    email_record: dict[str, Any],
    profile: dict[str, Any],
    gemini: GeminiClient | None = None,
    exclude_terms: list[str] | None = None,
    roles: list[str] | None = None,
) -> FollowupDraft:
    """Draft a polite 7-day follow-up email queued for user approval (never auto-sent)."""
    client = gemini or GeminiClient()
    terms = get_exclude_terms() if exclude_terms is None else exclude_terms
    excl_line = f"NEVER mention any of these excluded terms: {', '.join(terms)}.\n" if terms else ""
    prompt = (
        "Draft a brief, polite 60-90 word follow-up email 7 days after sending an initial job application email.\n"
        "Use ONLY facts from CANDIDATE PROFILE and ORIGINAL EMAIL.\n"
        f"{excl_line}\n"
        f"CANDIDATE PROFILE:\n{json.dumps(profile, ensure_ascii=False)}\n\n"
        f"JOB TITLE: {email_record.get('job_title', '')}\n"
        f"COMPANY: {email_record.get('company', '')}\n"
        f"ORIGINAL SUBJECT: {email_record.get('subject', '')}\n"
        f"ORIGINAL SENT AT: {email_record.get('sent_at', '')}"
    )
    try:
        return call_json_checked(
            client,
            prompt=prompt,
            schema=FollowupDraft,
            system_instruction=_SYSTEM_INSTRUCTION,
            temperature=0.2,
            exclude_terms=terms,
        )
    except GeminiAPIError as exc:
        logger.warning("Gemini follow-up unavailable (%s); using grounded deterministic template.", exc)
        return _fallback_followup(email_record, profile, terms, roles)
