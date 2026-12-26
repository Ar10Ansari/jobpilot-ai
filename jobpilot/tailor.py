"""Per-job cover note, recruiter email, follow-up draft, and literal email extraction."""

from __future__ import annotations

import json
import re
from typing import Any

from pydantic import BaseModel

from jobpilot.config import get_exclude_terms
from jobpilot.facts import (
    certification_label,
    claimed,
    degree_field,
    degree_label,
    graduation_year,
    join_words,
    project_short_name,
)
from jobpilot.gemini_client import GeminiAPIError, GeminiClient, call_json_checked, find_excluded_terms
from jobpilot.logger import get_logger
from jobpilot.matcher import uses_ai_wording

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


def _fallback_tailored(
    job: dict[str, Any],
    profile: dict[str, Any],
    terms: list[str],
    roles: list[str] | None = None,
) -> TailoredContent:
    """Build deterministic grounded application copy strictly from profile facts."""
    name = (profile.get("name") or "Candidate").strip()
    ai_wording = uses_ai_wording(roles, str(job.get("title") or ""), str(job.get("description") or ""))
    title = (job.get("title") or ("AI / Generative AI Engineer" if ai_wording else "open")).strip()
    company = (job.get("company") or "your team").strip()
    projects = profile.get("projects") or []
    proj_name = project_short_name(profile)  # "Name: what it is" -> "Name"
    skills = [str(s) for s in (profile.get("skills") or [])]
    hay = f"{title}\n{job.get('description', '')}".lower()
    matched_skills = [s for s in skills if s.split("(")[0].strip().lower() in hay][:6]
    ordered = matched_skills + [s for s in skills if s not in matched_skills]
    skill_line = ", ".join(ordered[:6])
    edu = (profile.get("education") or [{}])[0]
    degree = degree_label(edu.get("degree") or "")
    year = graduation_year(profile)
    cert = certification_label(profile)
    stack = [str(x) for x in ((projects[0].get("tech_stack") or []) if proj_name else [])][:4]
    ai_skills = claimed(profile, ["RAG", "LangChain", "LangGraph", "prompt engineering"]) if ai_wording else []
    degree_tag = ""
    if degree and year:
        field = degree_field(degree)
        short = "".join(w[0] for w in field.split()) if len(field.split()) > 1 else field
        degree_tag = f" ({degree.split(' in ')[0]} {short} '{year[-2:]})"

    lead = f"AI Engineer{degree_tag} targeting" if ai_wording else f"Applicant{degree_tag} for"
    summary_line = f"{lead} {title} at {company}" + (f", skilled in {skill_line}." if skill_line else ".")
    if proj_name:
        summary_line += f" Built {proj_name}" + (f" with {join_words(stack)}." if stack else ".")
    proj_hl = []
    if projects and isinstance(projects[0], dict):
        proj_hl = [str(h).strip() for h in (projects[0].get("highlights") or [])[:2] if str(h).strip()]

    cover = f"I am applying for the {title} role at {company}."
    if degree:
        cover += f" I hold a {degree}" + (f" ({year})" if year else "") + (f" and completed {cert}." if cert else ".")
    elif cert:
        cover += f" I completed {cert}."
    if skill_line:
        cover += f" My core stack includes {skill_line}."
    if proj_name:
        cover += f" I built and launched {proj_name}" + (f" with {join_words(stack)}." if stack else ".")
    if ai_skills:
        cover += f" I also have hands-on work with {join_words(ai_skills)}, and I am eager to contribute to your AI engineering initiatives."
    elif ai_wording:
        cover += " I am eager to contribute to your AI engineering initiatives."
    else:
        cover += " I am eager to contribute to your team."
    links = [str(x).strip() for x in (profile.get("links") or []) if str(x).strip()]
    portfolio_url = (
        profile.get("portfolio_url")
        or next((x for x in links if "portfolio" in x.lower() or "vercel.app" in x.lower()), "")
        or ""
    )
    subject = f"Application for {title} - {name}"
    intro = f"I am writing to express my interest in the {title} position."
    if degree:
        grad = f"{year} {degree.replace(' in ', ' ', 1)}".strip()
        intro += f" I am a {grad} graduate" + (f" who completed {cert}" if cert else "")
        intro += f", with hands-on skills in {skill_line}." if skill_line else "."
    elif skill_line:
        intro += f" I have hands-on skills in {skill_line}."
    work = f"I recently built and launched {proj_name}" + (f" ({', '.join(stack)})" if stack else "") + ". " if proj_name else ""
    also = claimed(profile, ["RAG", "LangChain", "LangGraph"]) if ai_wording else []
    if ai_wording and claimed(profile, ["LLM APIs"]):
        also.append("LLM API integrations")
    if also:
        work += f"I also work actively with {join_words(also)}. "
    work += "My tailored resume is attached for your review"
    work += f", and you can explore my projects at {portfolio_url}." if portfolio_url else "."
    body = f"Dear Hiring Team at {company},\n\n{intro}\n\n{work}\n\nBest regards,\n{name}"
    res = TailoredContent(
        cover_note=cover,
        email_subject=subject,
        email_body=body,
        tailored_summary=summary_line,
        resume_highlights=proj_hl,
    )
    if find_excluded_terms(res, terms):
        raise ValueError("Fallback tailored content contained an excluded term")
    return res


_PUFFERY = re.compile(
    r"proven (?:track record|ability)|extensive|\bexpert\b|high-traffic|at scale|scalable|years? of experience|e-commerce platform",
    re.IGNORECASE,
)


def unsupported_claims(text: str, profile: dict[str, Any]) -> list[str]:
    """Claims in AI-written copy that the candidate's resume does not make.

    Two kinds: words of scale, seniority or track record that the profile never uses, and a sentence
    that names a project together with a skill that project did not use.
    """
    from jobpilot.ats_resume import _has_term, _skill_terms  # local import: ats_resume imports this module

    own = json.dumps(profile, ensure_ascii=False).lower()
    found = sorted({m.group(0).lower() for m in _PUFFERY.finditer(text or "") if m.group(0).lower() not in own})
    skills = [str(x) for x in (profile.get("skills") or [])]
    for proj in profile.get("projects") or []:
        if not isinstance(proj, dict):
            continue
        short = str(proj.get("name") or "").split(":")[0].strip().lower()
        facts = " ".join([*map(str, proj.get("tech_stack") or []), *map(str, proj.get("highlights") or [])]).lower()
        if not short:
            continue
        for sentence in re.split(r"(?<=[.!?])\s+", text or ""):
            low = sentence.lower()
            if not _has_term(low, short):
                continue
            for term in (t for skill in skills for t in _skill_terms(skill)):
                in_project = _has_term(facts, term) or (term.endswith("s") and _has_term(facts, term[:-1]))
                if _has_term(low, term) and not in_project:
                    found.append(f"{short} + {term}")
    return sorted(set(found))


def tailor_for_job(
    job: dict[str, Any],
    profile: dict[str, Any],
    gemini: GeminiClient | None = None,
    exclude_terms: list[str] | None = None,
    roles: list[str] | None = None,
) -> TailoredContent:
    """Generate a tailored cover note and recruiter email strictly from profile facts and exclude_terms."""
    client = gemini or GeminiClient()
    terms = get_exclude_terms() if exclude_terms is None else exclude_terms
    excl_line = f"- NEVER mention any of these excluded terms: {', '.join(terms)}.\n" if terms else ""
    prompt = (
        "Generate:\n"
        "1. `cover_note`: A crisp 90-140 word application note tailored to the role and company.\n"
        "2. `email_subject`: A clear subject line including the role title and candidate name.\n"
        "3. `email_body`: A polite, concise 100-150 word email to a hiring contact with resume attached, including the candidate's portfolio URL if the profile has one.\n"
        "4. `tailored_summary`: A 2-sentence ATS resume summary positioning the candidate's real skills/projects for THIS JD.\n"
        "5. `resume_highlights`: Up to 2 grounded project bullet highlights selected/phased for THIS JD from the candidate's real project details.\n\n"
        "STRICT RULES:\n"
        "- Use ONLY facts from CANDIDATE PROFILE below.\n"
        "- Do NOT claim skills, certifications, or experience not in the profile.\n"
        "- Each project used ONLY the tools in its own tech_stack and highlights. Never say a project used another skill.\n"
        "- No claims of scale, seniority or track record: never write proven, extensive, expert, scalable, high-traffic or years of experience.\n"
        f"{excl_line}"
        "- Keep tone professional, direct, and grounded.\n\n"
        f"CANDIDATE PROFILE:\n{json.dumps(profile, ensure_ascii=False)}\n\n"
        f"JOB TITLE: {job.get('title', '')}\n"
        f"COMPANY: {job.get('company', '')}\n"
        f"LOCATION: {job.get('location', '')}\n"
        f"DESCRIPTION:\n{str(job.get('description', ''))[:4500]}"
    )

    try:
        result = call_json_checked(
            client,
            prompt=prompt,
            schema=TailoredContent,
            system_instruction=_SYSTEM_INSTRUCTION,
            temperature=0.2,
            exclude_terms=terms,
        )
    except GeminiAPIError as exc:
        logger.warning("Gemini tailoring unavailable (%s); using grounded deterministic template.", exc)
        return _fallback_tailored(job, profile, terms, roles)
    claims = unsupported_claims(f"{result.cover_note}\n{result.email_body}", profile)
    if claims:
        logger.warning("Tailored copy made claims the resume does not (%s); using the fact-only template.", ", ".join(claims))
        return _fallback_tailored(job, profile, terms, roles)
    logger.debug("Tailored copy for '%s' at '%s'", job.get("title", ""), job.get("company", ""))
    return result


def _fallback_followup(
    email_record: dict[str, Any],
    profile: dict[str, Any],
    terms: list[str],
    roles: list[str] | None = None,
) -> FollowupDraft:
    """Deterministic grounded 7-day follow-up draft when Gemini is temporarily unavailable."""
    name = (profile.get("name") or "Candidate").strip()
    title = (email_record.get("job_title") or "the open role").strip()
    company = (email_record.get("company") or "your team").strip()
    orig_subj = (email_record.get("subject") or f"Application for {title} - {name}").strip()
    if uses_ai_wording(roles, str(email_record.get("job_title") or "")):
        background = join_words([*claimed(profile, ["RAG", "LangChain", "LangGraph", "Python"]), "full-stack AI engineering"])
    else:
        background = join_words([str(s) for s in (profile.get("skills") or [])][:3])
    draft = FollowupDraft(
        subject=f"Re: {orig_subj}",
        body=(
            f"Dear Hiring Team at {company},\n\n"
            f"I hope you are doing well. I am following up on my recent application for the {title} role. "
            f"I remain very interested in contributing to {company}"
            + (f" with my background in {background}" if background else "")
            + ".\n\n"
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
