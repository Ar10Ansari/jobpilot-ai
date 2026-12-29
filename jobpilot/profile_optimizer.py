"""Profile Improver: audit current LinkedIn/Naukri profiles vs resume, show diff, per-field confirm, and update."""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from jobpilot.browser import ChromeCDPSession, PLATFORM_DOMAINS, STARTUP_TABS
from jobpilot.config import DEFAULT_PROJECT_ROOT, get_cdp_url, get_exclude_terms, load_answers, resolve_path
from jobpilot.gemini_client import GeminiAPIError, GeminiClient, call_json_checked, find_excluded_terms
from jobpilot.logger import get_logger
from jobpilot.matcher import uses_ai_wording
from jobpilot.profile_facts import claimed
from jobpilot.platforms.indeed import INDEED_PROFILE_FIELDS, IndeedAdapter
from jobpilot.platforms.internshala import INTERNSHALA_PROFILE_FIELDS, InternshalaAdapter
from jobpilot.platforms.linkedin import LinkedInAdapter
from jobpilot.platforms.naukri import NaukriAdapter
from jobpilot.platforms.wellfound import WellfoundAdapter
from jobpilot.resume_parser import load_profile
from jobpilot.roles import configured_roles
from jobpilot.safety import CaptchaOrBlockError

logger = get_logger("profile_optimizer")


class ProfileCopy(BaseModel):
    linkedin_headline: str
    linkedin_about: str
    linkedin_top_skills: list[str] = Field(default_factory=list)
    linkedin_featured_projects: list[str] = Field(default_factory=list)
    naukri_headline: str
    naukri_summary: str
    naukri_skills: list[str] = Field(default_factory=list)
    projects_highlights: list[str] = Field(default_factory=list)
    certifications_highlights: list[str] = Field(default_factory=list)
    wellfound_bio: str
    wellfound_target_roles: list[str] = Field(default_factory=list)


class ProfileAuditReport(BaseModel):
    weak_or_missing_linkedin: list[str] = Field(default_factory=list)
    weak_or_missing_naukri: list[str] = Field(default_factory=list)
    linkedin_unsupported_by_resume: list[str] = Field(default_factory=list)
    naukri_unsupported_by_resume: list[str] = Field(default_factory=list)
    missing_keywords: list[str] = Field(default_factory=list)
    recommended_copy: ProfileCopy


_SYSTEM_INSTRUCTION = (
    "You audit and improve job portal profiles strictly from the candidate's real resume JSON. "
    "Target roles: AI Engineer, Generative AI Engineer, GenAI/LLM Application Developer (India and remote). "
    "NEVER invent employers, years of experience, metrics, projects, certifications, or skills not present in the resume profile."
)


def _system_instruction(roles: list[str] | None) -> str:
    if uses_ai_wording(roles):
        return _SYSTEM_INSTRUCTION
    return _SYSTEM_INSTRUCTION.replace(
        "AI Engineer, Generative AI Engineer, GenAI/LLM Application Developer (India and remote)", ", ".join(roles or [])
    )


def _fallback_profile_audit(
    profile: dict[str, Any],
    current_linkedin: dict[str, Any],
    current_naukri: dict[str, Any],
    current_wellfound: dict[str, Any] | None,
    terms: list[str],
    roles: list[str] | None = None,
) -> ProfileAuditReport:
    """Deterministic profile audit and copy fallback when Gemini is temporarily unavailable."""
    skills = [str(s).strip() for s in (profile.get("skills") or []) if str(s).strip()]
    top15 = skills[:15]
    core = claimed(profile, ["Python", "RAG", "LangChain", "LangGraph"])
    ai = claimed(profile, ["RAG", "LangChain", "LangGraph"])
    projects = [
        str(p.get("name")).strip()
        for p in (profile.get("projects") or [])
        if isinstance(p, dict) and str(p.get("name") or "").strip()
    ]
    certs = [str(c).strip() for c in (profile.get("certifications") or []) if str(c).strip()]
    summary = (profile.get("summary") or "AI Engineer building GenAI/LLM applications.").strip()

    copy_obj = ProfileCopy(
        linkedin_headline=" | ".join(filter(None, ["AI Engineer & Generative AI Engineer", "GenAI/LLM Application Developer", ", ".join(core)]))[:220],
        linkedin_about=(
            f"{summary}\n\n"
            f"Built {projects[0] if projects else 'live full-stack applications'} with {', '.join(top15[:6])}.\n\n"
            "Seeking AI Engineer, Generative AI Engineer, or GenAI/LLM Application Developer roles."
        ),
        linkedin_top_skills=top15,
        linkedin_featured_projects=projects[:3],
        naukri_headline=" | ".join(filter(None, ["Generative AI Engineer", "GenAI/LLM Application Developer", "AI Engineer",
                                                 ", ".join([*ai, *claimed(profile, ["Python"])])]))[:240],
        naukri_summary=summary[:850],
        naukri_skills=skills[:20] or top15,
        projects_highlights=projects[:3],
        certifications_highlights=certs[:3],
        wellfound_bio=(f"AI Engineer & GenAI/LLM Dev building {', '.join(projects[:1]) or 'LLM apps'}"
                       + (f" ({', '.join(ai)})." if ai else "."))[:155],
        wellfound_target_roles=["AI Engineer", "Generative AI Engineer", "GenAI/LLM Application Developer"],
    )

    if not uses_ai_wording(roles):
        # Only your roles and your resume's own facts.
        asked = list(roles or [])
        wanted = ", ".join(asked)
        own = str(profile.get("summary") or "").strip()
        built = f"Built {projects[0]}." if projects else ""
        headline = " | ".join(filter(None, [*asked[:3], ", ".join(top15[:4])]))
        copy_obj = copy_obj.model_copy(update={
            "linkedin_headline": headline[:220],
            "linkedin_about": "\n\n".join(filter(None, [own, built, f"Seeking {wanted} roles."])),
            "naukri_headline": headline[:240],
            "naukri_summary": own[:850],
            "wellfound_bio": f"Looking for {wanted} roles."[:155],
            "wellfound_target_roles": asked,
        })

    li_unsup = [f"Excluded term visible: {t}" for t in find_excluded_terms(current_linkedin, terms)]
    nk_unsup = [f"Excluded term visible: {t}" for t in find_excluded_terms(current_naukri, terms)]
    wf_hits = find_excluded_terms(current_wellfound or {}, terms)
    weak_li = [] if current_linkedin.get("headline") else ["Missing headline on LinkedIn"]
    weak_nk = [] if current_naukri.get("headline") else ["Missing headline on Naukri"]
    if wf_hits:
        weak_li.append(f"Wellfound excluded terms: {', '.join(wf_hits)}")

    return ProfileAuditReport(
        weak_or_missing_linkedin=weak_li,
        weak_or_missing_naukri=weak_nk,
        linkedin_unsupported_by_resume=li_unsup,
        naukri_unsupported_by_resume=nk_unsup,
        missing_keywords=[],
        recommended_copy=copy_obj,
    )


def audit_and_generate_profile_copy(
    profile: dict[str, Any],
    current_linkedin: dict[str, Any],
    current_naukri: dict[str, Any],
    output_md_path: str | Path,
    gemini: GeminiClient | None = None,
    exclude_terms: list[str] | None = None,
    current_wellfound: dict[str, Any] | None = None,
    roles: list[str] | None = None,
) -> ProfileAuditReport:
    """Compare current LinkedIn & Naukri profiles against resume & target roles, and save report + copy."""
    client = gemini or GeminiClient()
    terms = get_exclude_terms() if exclude_terms is None else exclude_terms
    excl_line = f"- NEVER mention any excluded term ({', '.join(terms)}) anywhere in `recommended_copy`.\n" if terms else ""

    if uses_ai_wording(roles):
        target = "AI Engineer, Generative AI Engineer, GenAI/LLM Application Developer (India and remote)"
        keyword_roles = "AI Engineer / Generative AI Engineer / GenAI & LLM Application Developer"
        lead_roles = "AI Engineer, Generative AI Engineer, GenAI/LLM Application Developer"
        target_roles = ["AI Engineer", "Generative AI Engineer", "GenAI/LLM Application Developer"]
    else:
        target_roles = list(roles or [])
        target = keyword_roles = lead_roles = ", ".join(target_roles)

    prompt = (
        "Compare the candidate's CURRENT LinkedIn, Naukri, and Wellfound profiles against their REAL RESUME PROFILE "
        f"and target roles: {target}.\n\n"
        "AUDIT RULES:\n"
        "1. In `weak_or_missing_linkedin` and `weak_or_missing_naukri`, list weak or missing parts across headline, About/summary, skills, keywords, projects, certifications.\n"
        "2. In `linkedin_unsupported_by_resume` and `naukri_unsupported_by_resume`, list ANY employer, title, experience, skill, or claim visible on the live profile that is NOT supported by REAL RESUME PROFILE (including any excluded terms).\n"
        f"3. In `missing_keywords`, list recruiter search keywords for {keyword_roles} roles that are missing from the resume (these are ONLY suggestions for the candidate to review; DO NOT add them into `recommended_copy`).\n\n"
        "PROFILE COPY RULES (strictly from REAL RESUME PROFILE only):\n"
        f"{excl_line}"
        f"- `linkedin_headline`: under 220 characters, leading with target role keywords ({lead_roles}) followed by real skills/projects from the resume.\n"
        "- `linkedin_about`: 3 short paragraphs separated by blank lines (`\\n\\n`): (1) who I am, (2) what I have built, (3) what I am looking for.\n"
        "- `linkedin_top_skills`: top 15 real skills from the resume in priority order.\n"
        "- `linkedin_featured_projects`: up to 3 real projects from the resume (if fewer than 3 exist in the resume, list ONLY the real project(s) present and do NOT invent extra ones).\n"
        "- `naukri_headline`: <= 240 characters, role keywords first.\n"
        "- `naukri_summary`: <= 850 characters (3 concise paragraphs or clean complete sentences, no mid-word cutoff).\n"
        "- `naukri_skills`: up to 20 real skills from the resume.\n"
        "- `wellfound_bio`: crisp bio <= 155 characters grounded in the resume (Wellfound caps bio at 160 chars).\n"
        f"- `wellfound_target_roles`: {target_roles}.\n\n"
        f"REAL RESUME PROFILE:\n{json.dumps(profile, ensure_ascii=False)}\n\n"
        f"CURRENT LINKEDIN:\n{json.dumps(current_linkedin, ensure_ascii=False)}\n\n"
        f"CURRENT NAUKRI:\n{json.dumps(current_naukri, ensure_ascii=False)}\n\n"
        f"CURRENT WELLFOUND:\n{json.dumps(current_wellfound or {}, ensure_ascii=False)}"
    )

    try:
        report = call_json_checked(
            client,
            prompt=prompt,
            schema=ProfileAuditReport,
            system_instruction=_system_instruction(roles),
            temperature=0.1,
            exclude_terms=terms,
        )
    except GeminiAPIError as exc:
        logger.warning("Gemini profile audit unavailable (%s); using grounded deterministic audit fallback.", exc)
        report = _fallback_profile_audit(profile, current_linkedin, current_naukri, current_wellfound, terms, roles)
    copy_data = report.recommended_copy
    copy_data.linkedin_headline = copy_data.linkedin_headline[:220]
    copy_data.naukri_headline = copy_data.naukri_headline[:250]
    if len(copy_data.naukri_summary) > 1000:
        clipped = copy_data.naukri_summary[:1000]
        ends = [m.end() for m in re.finditer(r"[.!?](?=\s|$)", clipped)]
        valid_ends = [e for e in ends if e > 400]
        copy_data.naukri_summary = clipped[: valid_ends[-1]] if valid_ends else clipped.rsplit(" ", 1)[0]
    if copy_data.linkedin_top_skills:
        copy_data.linkedin_top_skills = copy_data.linkedin_top_skills[:15]

    li_excl_hits = find_excluded_terms(current_linkedin, terms)
    nk_excl_hits = find_excluded_terms(current_naukri, terms)

    md_lines = [
        "# JobPilot Profile Audit & Copy",
        "",
        "## LinkedIn (Grounded in Resume Only)",
        f"### Headline ({len(copy_data.linkedin_headline)}/220 chars)",
        copy_data.linkedin_headline,
        "",
        "### About (3 Short Paragraphs)",
        copy_data.linkedin_about,
        "",
        "### Top 15 Skills (Priority Order)",
        *[f"{i}. {s}" for i, s in enumerate(copy_data.linkedin_top_skills or copy_data.naukri_skills[:15], 1)],
        "",
        "### Projects to Feature (Real Resume Projects Only)",
        *[f"- {p}" for p in (copy_data.linkedin_featured_projects or copy_data.projects_highlights)],
        "",
        "## Naukri (Grounded in Resume Only)",
        f"### Resume Headline ({len(copy_data.naukri_headline)}/250 chars)",
        copy_data.naukri_headline,
        "",
        f"### Profile Summary ({len(copy_data.naukri_summary)}/1000 chars)",
        copy_data.naukri_summary,
        "",
        "### Key Skills",
        ", ".join(copy_data.naukri_skills),
        "",
        "## Wellfound (Grounded in Resume Only)",
        "### Bio",
        copy_data.wellfound_bio,
        "",
        "### Target Roles",
        ", ".join(copy_data.wellfound_target_roles or target_roles),
        "",
        "## Keyword Gap Suggestions (Missing from Resume — Suggestions Only, NOT Added to Profiles)",
        *[f"- {kw}" for kw in (report.missing_keywords or ["None"])],
        "",
        "## Live Profile Audit Findings",
        "### LinkedIn",
        f"- **Excluded terms found on live profile:** {', '.join(li_excl_hits) if li_excl_hits else 'None detected'}",
        *[f"- **Not supported by resume:** {u}" for u in report.linkedin_unsupported_by_resume],
        *[f"- **Weak/missing:** {w}" for w in (report.weak_or_missing_linkedin or ["None"])],
        "",
        "### Naukri",
        f"- **Excluded terms found on live profile:** {', '.join(nk_excl_hits) if nk_excl_hits else 'None detected'}",
        *[f"- **Not supported by resume:** {u}" for u in report.naukri_unsupported_by_resume],
        *[f"- **Weak/missing:** {w}" for w in (report.weak_or_missing_naukri or ["None"])],
        "",
        "## Before / After Comparison",
        "### LinkedIn Headline",
        f"- **Before:** {current_linkedin.get('headline') or '(not read / empty)'}",
        f"- **After:** {copy_data.linkedin_headline}",
        "",
        "### LinkedIn About",
        f"- **Before:** {current_linkedin.get('about') or '(not read / empty)'}",
        f"- **After:**\n{copy_data.linkedin_about}",
        "",
        "### LinkedIn Skills",
        f"- **Before:** {(current_linkedin.get('skills_raw') or '(not read / empty)')[:400]}",
        f"- **After (Top 15):** {', '.join(copy_data.linkedin_top_skills or copy_data.naukri_skills[:15])}",
        "",
        "### Naukri Resume Headline",
        f"- **Before:** {current_naukri.get('headline') or '(not read / empty)'}",
        f"- **After:** {copy_data.naukri_headline}",
        "",
        "### Naukri Profile Summary",
        f"- **Before:** {current_naukri.get('summary') or '(not read / empty)'}",
        f"- **After:**\n{copy_data.naukri_summary}",
        "",
        "### Naukri Key Skills",
        f"- **Before:** {(current_naukri.get('skills_raw') or '(not read / empty)')[:400]}",
        f"- **After:** {', '.join(copy_data.naukri_skills)}",
        "",
    ]

    out_file = Path(output_md_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text("\n".join(md_lines), encoding="utf-8")
    logger.info("Saved profile audit and copy to %s", out_file)
    return report


def print_before_after_diff(
    report: ProfileAuditReport,
    current_linkedin: dict[str, Any],
    current_naukri: dict[str, Any],
    exclude_terms: list[str],
) -> None:
    """Print a readable live audit & per-field before/after diff to the terminal."""
    c = report.recommended_copy
    li_hits = find_excluded_terms(current_linkedin, exclude_terms)
    nk_hits = find_excluded_terms(current_naukri, exclude_terms)

    print("\n=== Live Profile Audit ===")
    print(f"[LinkedIn] Excluded terms detected: {li_hits or 'None'}")
    for u in report.linkedin_unsupported_by_resume:
        print(f"  [Unsupported] {u}")
    for w in report.weak_or_missing_linkedin:
        print(f"  [Gap] {w}")

    print(f"\n[Naukri] Excluded terms detected: {nk_hits or 'None'}")
    for u in report.naukri_unsupported_by_resume:
        print(f"  [Unsupported] {u}")
    for w in report.weak_or_missing_naukri:
        print(f"  [Gap] {w}")

    print("\n--- BEFORE / AFTER DIFF ---")
    print(f"[1. LinkedIn Headline]\n  BEFORE: {current_linkedin.get('headline') or '(empty)'}\n  AFTER : {c.linkedin_headline}")
    print(f"\n[2. LinkedIn About]\n  BEFORE: {current_linkedin.get('about') or '(empty)'}\n  AFTER :\n{c.linkedin_about}")
    print(f"\n[3. LinkedIn Top 15 Skills]\n  BEFORE: {(current_linkedin.get('skills_raw') or '(empty)')[:300]}\n  AFTER : {', '.join(c.linkedin_top_skills or c.naukri_skills[:15])}")
    print(f"\n[4. Naukri Headline]\n  BEFORE: {current_naukri.get('headline') or '(empty)'}\n  AFTER : {c.naukri_headline}")
    print(f"\n[5. Naukri Summary]\n  BEFORE: {current_naukri.get('summary') or '(empty)'}\n  AFTER :\n{c.naukri_summary}")
    print(f"\n[6. Naukri Key Skills]\n  BEFORE: {(current_naukri.get('skills_raw') or '(empty)')[:300]}\n  AFTER : {', '.join(c.naukri_skills)}")


def describe_profile_sections(platform: str, current: dict[str, Any]) -> list[str]:
    """What an Indeed or Internshala profile holds right now, one line per section.

    These two are filled from facts (profile.json, config.yaml, answers.yaml), not from generated
    copy, so there is no before/after text: the lines show what is there and what is still empty.
    """
    if not current:
        return []
    if current.get("error"):
        return [f"could not be read: {current['error']}"]
    if current.get("logged_in") is False:
        return ["not signed in"]
    lines: list[str] = []
    if platform == "indeed":
        contact = current.get("contact") or {}
        resume = current.get("resume") or {}
        prefs = current.get("preferences") or {}
        lines.append(f"Contact: {contact.get('name') or '(no name)'} | {contact.get('location') or '(no location)'} | phone {contact.get('phone') or '(none)'}")
        lines.append(f"Resume: {resume.get('file_name') or '(none uploaded)'}")
        lines.append(f"Visibility: {current.get('visibility') or '(unknown)'} (this command never changes it)")
        if prefs.get("read_ok") is False:
            lines.append("Preferences: could not be read (the tab did not finish loading)")
            return lines
        titles = prefs.get("job_titles") or []
        lines.append(f"Job titles ({len(titles)}): {', '.join(titles) or '(empty)'}")
        lines.append(f"Remote: {', '.join(prefs.get('remote') or []) or '(empty)'}")
        lines.append(f"Job types: {', '.join(prefs.get('job_types') or []) or '(empty)'}")
        lines.append(f"Relocation: {prefs.get('relocation') or '(empty)'}")
        available = prefs.get("available_immediately")
        lines.append(f"Available immediately: {'yes' if available else 'no' if available is False else '(unknown)'}")
        unset = [name for key, name in (("minimum_base_pay", "minimum base pay"), ("commute", "commute"), ("work_schedule", "work schedule")) if not prefs.get(key)]
        if unset:
            lines.append(f"Not set (left to you): {', '.join(unset)}")
    elif platform == "internshala":
        objective = str(current.get("objective") or "")
        lines.append(f"Career objective: {objective[:110] + ('...' if len(objective) > 110 else '') if objective else '(empty)'}")
        jobs = current.get("experience") or []
        lines.append(f"Jobs ({len(jobs)}): " + ("; ".join(f"{j.get('designation')} at {j.get('organization')}" for j in jobs) or "(none)"))
        projects = current.get("projects") or []
        lines.append(f"Projects ({len(projects)}): " + ("; ".join(str(p.get("title")) for p in projects) or "(none)"))
        trainings = current.get("trainings") or []
        lines.append(f"Trainings ({len(trainings)}): " + ("; ".join(f"{t.get('name')} ({t.get('organization')})" for t in trainings) or "(none)"))
        lines.append(f"Education ({len(current.get('education') or [])})")
        skills = current.get("skills") or []
        lines.append(f"Skills ({len(skills)}): {', '.join(skills) or '(none)'}")
        links = current.get("links") or {}
        lines.append(f"Links: GitHub {links.get('github') or '(none)'} | portfolio {links.get('portfolio') or '(none)'}")
    return lines


def print_profile_sections(current_indeed: dict[str, Any], current_internshala: dict[str, Any], exclude_terms: list[str]) -> None:
    """Print the Indeed and Internshala sections next to the LinkedIn/Naukri diff."""
    for name, platform, current in (("Indeed", "indeed", current_indeed), ("Internshala", "internshala", current_internshala)):
        lines = describe_profile_sections(platform, current)
        if not lines:
            continue
        print(f"\n[{name}] Excluded terms detected: {find_excluded_terms(current, exclude_terms) or 'None'}")
        for line in lines:
            print(f"  {line}")


def _switched_off(config: dict[str, Any], site: str) -> bool:
    """A site with enabled: false in config.yaml is never read or filled, even when named with --platform."""
    cfg = (config.get("platforms") or {}).get(site)
    return isinstance(cfg, dict) and not cfg.get("enabled", True)


def optimize_and_fill_profiles(
    config: dict[str, Any],
    generate_only: bool = False,
    audit_only: bool = False,
    auto_confirm: bool = False,
    platforms: list[str] | None = None,
    gemini: GeminiClient | None = None,
    replace_resume: bool = False,
    unattended: bool = False,
) -> dict[str, Any]:
    """Read current LinkedIn/Naukri profiles via Chrome CDP, show diff, confirm per field, and fill."""
    root = Path(config.get("_project_root", DEFAULT_PROJECT_ROOT))
    cand_cfg = config.get("candidate") or {}
    profile_path = resolve_path(cand_cfg.get("profile_path", "data/profile.json"), root)
    copy_path = resolve_path(cand_cfg.get("profile_copy_path", "data/profile_copy.md"), root)
    cdp_url = get_cdp_url(config)
    exclude_terms = get_exclude_terms(config)

    profile = load_profile(profile_path)
    li_adapter = LinkedInAdapter()
    nk_adapter = NaukriAdapter()
    wf_adapter = WellfoundAdapter()
    in_adapter = IndeedAdapter()
    is_adapter = InternshalaAdapter()

    current_linkedin: dict[str, Any] = {}
    current_naukri: dict[str, Any] = {}
    current_wellfound: dict[str, Any] = {}
    current_indeed: dict[str, Any] = {}
    current_internshala: dict[str, Any] = {}

    plat_cfg = config.get("platforms") or {}
    target_platforms = platforms or [
        name for name, cfg in plat_cfg.items() if isinstance(cfg, dict) and cfg.get("enabled", True)
    ]
    skipped = [name for name in target_platforms if _switched_off(config, name)]
    target_platforms = [name for name in target_platforms if name not in skipped]
    # Without --platform these three are read even when config.yaml does not list them.
    read_platforms = set(target_platforms)
    if not platforms:
        read_platforms.update(n for n in ("linkedin", "naukri", "wellfound") if not _switched_off(config, n))

    if not generate_only:
        with ChromeCDPSession(cdp_url=cdp_url) as session:
            if "linkedin" in read_platforms:
                try:
                    li_page = session.get_or_open_tab(PLATFORM_DOMAINS["linkedin"], STARTUP_TABS["linkedin"])
                    current_linkedin = li_adapter.read_profile(li_page)
                except CaptchaOrBlockError:
                    raise
                except Exception as exc:
                    logger.warning("Could not read current LinkedIn profile: %s", exc)
                    current_linkedin = {"error": str(exc)}

            if "naukri" in read_platforms:
                try:
                    nk_page = session.get_or_open_tab(PLATFORM_DOMAINS["naukri"], STARTUP_TABS["naukri"])
                    current_naukri = nk_adapter.read_profile(nk_page)
                except CaptchaOrBlockError:
                    raise
                except Exception as exc:
                    logger.warning("Could not read current Naukri profile: %s", exc)
                    current_naukri = {"error": str(exc)}

            if "wellfound" in read_platforms:
                try:
                    wf_page = session.get_or_open_tab(PLATFORM_DOMAINS["wellfound"], STARTUP_TABS["wellfound"])
                    current_wellfound = wf_adapter.read_profile(wf_page)
                except CaptchaOrBlockError:
                    raise
                except Exception as exc:
                    logger.warning("Could not read current Wellfound profile: %s", exc)
                    current_wellfound = {"error": str(exc)}

            if "indeed" in target_platforms:
                try:
                    in_page = session.get_or_open_tab(PLATFORM_DOMAINS["indeed"], STARTUP_TABS["indeed"])
                    current_indeed = in_adapter.read_profile(in_page)
                except CaptchaOrBlockError:
                    raise
                except Exception as exc:
                    current_indeed = {"error": str(exc)}

            if "internshala" in target_platforms:
                try:
                    is_page = session.get_or_open_tab(PLATFORM_DOMAINS["internshala"], STARTUP_TABS["internshala"])
                    current_internshala = is_adapter.read_profile(is_page)
                except CaptchaOrBlockError:
                    raise
                except Exception as exc:
                    current_internshala = {"error": str(exc)}

    report = audit_and_generate_profile_copy(
        profile=profile,
        current_linkedin=current_linkedin,
        current_naukri=current_naukri,
        output_md_path=copy_path,
        gemini=gemini,
        exclude_terms=exclude_terms,
        current_wellfound=current_wellfound,
        roles=configured_roles(config),
    )
    print_before_after_diff(report, current_linkedin, current_naukri, exclude_terms)
    print_profile_sections(current_indeed, current_internshala, exclude_terms)
    print(f"\nFull audit & copy saved to: {copy_path}")

    results: dict[str, Any] = {
        "profile_copy_path": str(copy_path),
        "current_linkedin": current_linkedin,
        "current_naukri": current_naukri,
        "current_wellfound": current_wellfound,
        "current_indeed": current_indeed,
        "current_internshala": current_internshala,
        "linkedin_excluded_mentions": find_excluded_terms(current_linkedin, exclude_terms),
        "naukri_excluded_mentions": find_excluded_terms(current_naukri, exclude_terms),
        "wellfound_excluded_mentions": find_excluded_terms(current_wellfound, exclude_terms),
        "indeed_excluded_mentions": find_excluded_terms(current_indeed, exclude_terms),
        "internshala_excluded_mentions": find_excluded_terms(current_internshala, exclude_terms),
        "linkedin_unsupported_by_resume": report.linkedin_unsupported_by_resume,
        "naukri_unsupported_by_resume": report.naukri_unsupported_by_resume,
        "weak_or_missing_linkedin": report.weak_or_missing_linkedin,
        "weak_or_missing_naukri": report.weak_or_missing_naukri,
        "keyword_gap_suggestions": report.missing_keywords,
        "platforms": {},
    }
    if generate_only or audit_only:
        results["read_only"] = True
        return results

    for name in skipped:
        results["platforms"][name] = {"updated": False, "message": "Skipped (enabled: false in config.yaml)"}

    copy_dict = report.recommended_copy.model_dump()

    platform_field_prompts = {
        "linkedin": ["headline", "about", "skills"],
        "naukri": [
            "headline",
            "summary",
            "skills",
            "it_skills",
            "experience",
            "education",
            "projects",
            "certifications",
            "resume",
        ],
        "wellfound": [
            "bio",
            "roles",
            "links",
            "skills",
            "experience",
            "education",
            "projects",
            "preferences",
            "culture",
            "resume",
        ],
        "indeed": list(INDEED_PROFILE_FIELDS),
        "internshala": list(INTERNSHALA_PROFILE_FIELDS),
    }
    resume_path = resolve_path(cand_cfg.get("resume_path", "data/resume.pdf"), root)
    # Indeed and Internshala are filled from facts, not generated copy: the preferences live in answers.yaml.
    answers = load_answers(cand_cfg.get("answers_path"), root)
    skill_state_path = resolve_path(
        (config.get("storage") or {}).get("internshala_skill_state_path", "data/internshala_skill_state.json"), root
    )

    # What you want from a job is never changed while you are not there to see it.
    attended_only = {"wellfound": {"roles", "preferences", "culture"}} if unattended else {}

    with ChromeCDPSession(cdp_url=cdp_url) as session:
        for plat in target_platforms:
            fields_to_apply: list[str] = []
            for fld in platform_field_prompts.get(plat, []):
                if fld in attended_only.get(plat, ()):
                    continue
                if auto_confirm:
                    fields_to_apply.append(fld)
                else:
                    ans = input(f"Apply {plat.title()} '{fld}' update in Chrome? [y/N]: ").strip().lower()
                    if ans in ("y", "yes"):
                        fields_to_apply.append(fld)

            if not fields_to_apply:
                results["platforms"][plat] = {"updated": False, "message": "Skipped (no fields confirmed)"}
                continue

            try:
                page = session.get_or_open_tab(PLATFORM_DOMAINS[plat], STARTUP_TABS[plat])
                if plat == "linkedin":
                    ok, msg = li_adapter.fill_profile(page, copy_dict, fields=fields_to_apply)
                elif plat == "naukri":
                    if unattended and "resume" in fields_to_apply:
                        cv = naukri_cv_status(config)
                        if not _may_replace_naukri_cv(config, cv):
                            fields_to_apply.remove("resume")
                            logger.warning("Naukri CV left as it is: %s", cv["message"])
                    cv_sha256 = _file_sha256(resume_path) if resume_path.exists() else ""
                    ok, msg = nk_adapter.fill_profile(
                        page,
                        copy_dict,
                        fields=fields_to_apply,
                        profile=profile,
                        resume_path=resume_path,
                        exclude_terms=exclude_terms,
                        answers=answers,
                    )
                    if cv_sha256 and re.search(r"Updated: \[[^\]]*'resume'", msg):
                        _record_naukri_upload(config, cv_sha256)
                elif plat == "wellfound":
                    ok, msg = wf_adapter.fill_profile(
                        page,
                        copy_dict,
                        fields=fields_to_apply,
                        profile=profile,
                        resume_path=resume_path,
                        exclude_terms=exclude_terms,
                        answers=answers,
                        config=config,
                    )
                elif plat == "indeed":
                    ok, msg = in_adapter.fill_profile(
                        page,
                        copy_dict,
                        fields=fields_to_apply,
                        profile=profile,
                        resume_path=resume_path,
                        exclude_terms=exclude_terms,
                        config=config,
                        answers=answers,
                        replace_resume=replace_resume,
                        unattended=unattended,
                    )
                elif plat == "internshala":
                    ok, msg = is_adapter.fill_profile(
                        page,
                        copy_dict,
                        fields=fields_to_apply,
                        profile=profile,
                        resume_path=resume_path,
                        exclude_terms=exclude_terms,
                        config=config,
                        answers=answers,
                        skill_state_path=skill_state_path,
                    )
                else:
                    continue
                results["platforms"][plat] = {"updated": ok, "message": msg, "fields": fields_to_apply}
            except CaptchaOrBlockError as exc:
                results["platforms"][plat] = {"updated": False, "message": str(exc)}
                raise
            except Exception as exc:
                results["platforms"][plat] = {"updated": False, "message": f"failed ({exc})"}

    return results


def _read_state(path: Path) -> dict[str, Any]:
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return state if isinstance(state, dict) else {}


def _naukri_state_path(config: dict[str, Any]) -> Path:
    root = Path(config.get("_project_root", DEFAULT_PROJECT_ROOT))
    saved = (config.get("storage") or {}).get("naukri_refresh_state_path", "data/naukri_refresh_state.json")
    return resolve_path(saved, root)


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def naukri_cv_status(config: dict[str, Any]) -> dict[str, Any]:
    """Is the CV on the Naukri profile the current one? Naukri's own Apply sends that stored CV.

    changed: True when the resume file differs from the last one this tool uploaded, None when no
    upload was recorded with a fingerprint (or there is no file). An upload made by hand on
    Naukri is not known here. Reads files only.
    """
    root = Path(config.get("_project_root", DEFAULT_PROJECT_ROOT))
    resume = resolve_path((config.get("candidate") or {}).get("resume_path", "data/resume.pdf"), root)
    if not resume.exists():
        return {"changed": None, "message": f"Resume missing at {resume}"}
    state = _read_state(_naukri_state_path(config))
    uploaded = str(state.get("resume_sha256") or "")
    if not uploaded:
        return {"changed": None, "message": "Not known which CV is on your Naukri profile: no upload was recorded"}
    when = state.get("resume_uploaded_at") or "an earlier date"
    if uploaded == _file_sha256(resume):
        return {"changed": False, "message": f"Your Naukri profile has the current CV (uploaded {when})"}
    return {
        "changed": True,
        "message": f"{resume.name} has changed since it was uploaded to Naukri ({when}): Naukri applications still "
        "send the old CV. Upload it on Naukri, or set platforms.naukri.replace_cv_when_changed: true",
    }


def _record_naukri_upload(config: dict[str, Any], sha256: str) -> None:
    """Remember which CV went to Naukri; everything else in the state file stays."""
    path = _naukri_state_path(config)
    state = _read_state(path)
    state.update(resume_sha256=sha256, resume_uploaded_at=datetime.now().astimezone().isoformat(timespec="seconds"))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, indent=2), encoding="utf-8")


def _may_replace_naukri_cv(config: dict[str, Any], cv: dict[str, Any]) -> bool:
    """The CV every Naukri application sends is only swapped unasked when the config allows it."""
    allowed = ((config.get("platforms") or {}).get("naukri") or {}).get("replace_cv_when_changed", False)
    return allowed is True or cv["changed"] is False


def maybe_run_weekly_naukri_refresh(
    config: dict[str, Any],
    force: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Run Naukri resume/headline refresh if >= weekly_refresh_days since last refresh.

    When dry_run=True (and not force), never uploads or edits Naukri; logs 'would refresh Naukri'.
    A CV that differs from the last upload is always reported ("cv" in the result). It is uploaded
    only with platforms.naukri.replace_cv_when_changed: true, and then within a day, not a week.
    """
    if _switched_off(config, "naukri"):
        return {"ran": False, "reason": "Naukri is switched off in config.yaml"}
    cv = naukri_cv_status(config)
    if cv["changed"] is not False:
        logger.warning("Naukri CV: %s", cv["message"])
    if dry_run and not force:
        logger.info("Dry-run: would refresh Naukri")
        return {"ran": False, "dry_run": True, "message": "would refresh Naukri", "cv": cv}

    root = Path(config.get("_project_root", DEFAULT_PROJECT_ROOT))
    cand_cfg = config.get("candidate") or {}
    naukri_cfg = (config.get("platforms") or {}).get("naukri") or {}

    interval_days = int(naukri_cfg.get("weekly_refresh_days", 7))
    state_path = _naukri_state_path(config)
    resume_path = resolve_path(cand_cfg.get("resume_path", "data/resume.pdf"), root)
    may_upload = _may_replace_naukri_cv(config, cv) and not dry_run

    if cv["changed"] and may_upload:
        interval_days = min(interval_days, 1)  # not on every run: the upload control may be missing

    now = datetime.now().astimezone()
    if not force:
        try:
            last_str = _read_state(state_path).get("last_refreshed_at")
            if last_str and now - datetime.fromisoformat(last_str) < timedelta(days=interval_days):
                return {"ran": False, "reason": f"Refreshed recently at {last_str}", "cv": cv}
        except (TypeError, ValueError):
            pass

    if not resume_path.exists():
        return {"ran": False, "reason": f"Resume missing at {resume_path}", "cv": cv}

    cdp_url = get_cdp_url(config)
    adapter = NaukriAdapter()
    sha256 = _file_sha256(resume_path)  # before the upload: the file could be rebuilt meanwhile
    with ChromeCDPSession(cdp_url=cdp_url) as session:
        page = session.get_or_open_tab(PLATFORM_DOMAINS["naukri"], STARTUP_TABS["naukri"])
        ok, msg = adapter.refresh_profile(page, resume_path if may_upload else None)

    if ok:
        state = _read_state(state_path)
        state.update(last_refreshed_at=now.isoformat(timespec="seconds"), message=msg)
        state_path.parent.mkdir(parents=True, exist_ok=True)
        state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
        if may_upload and "re-uploaded" in msg:
            _record_naukri_upload(config, sha256)
            cv = naukri_cv_status(config)
    return {"ran": True, "ok": ok, "message": msg, "cv": cv}


def maybe_run_periodic_profile_sync(
    config: dict[str, Any],
    force: bool = False,
    dry_run: bool = False,
    interval_days: int = 7,
) -> dict[str, Any]:
    """Audit and update signed-in platform profiles once per interval_days when live."""
    if dry_run and not force:
        logger.info("Dry-run: would check and update platform profiles")
        return {"ran": False, "dry_run": True, "message": "would sync profiles"}

    root = Path(config.get("_project_root", DEFAULT_PROJECT_ROOT))
    storage_cfg = config.get("storage") or {}
    state_path = resolve_path(storage_cfg.get("profile_sync_state_path", "data/profile_sync_state.json"), root)

    now = datetime.now().astimezone()
    if not force and state_path.exists():
        try:
            state = json.loads(state_path.read_text(encoding="utf-8"))
            last_str = state.get("last_synced_at")
            if last_str:
                last_dt = datetime.fromisoformat(last_str)
                if now - last_dt < timedelta(days=interval_days):
                    return {"ran": False, "reason": f"Profiles synced recently at {last_str}"}
        except Exception:
            pass

    enabled_plats = [
        p
        for p in ("linkedin", "naukri", "wellfound", "indeed")
        if not _switched_off(config, p)
    ]
    if not enabled_plats:
        return {"ran": False, "reason": "Every profile site is switched off in config.yaml"}
    res = optimize_and_fill_profiles(
        config=config,
        auto_confirm=True,
        platforms=enabled_plats,
        unattended=True,
    )
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text(
        json.dumps(
            {
                "last_synced_at": now.isoformat(timespec="seconds"),
                "platforms": res.get("platforms", {}),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return {"ran": True, "platforms": res.get("platforms", {})}
