"""Per-job ATS-optimized 1-page LaTeX CV builder (jake-onepage) with pypdf verification."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

from jobpilot.config import get_exclude_terms
from jobpilot.gemini_client import find_excluded_terms
from jobpilot.logger import get_logger
from jobpilot.matcher import is_creative_job, uses_ai_wording
from jobpilot.profile_facts import has_term as _has_term
from jobpilot.profile_facts import is_media_skill, portfolio_link, project_link, showreel_link, video_project
from jobpilot.profile_facts import skill_terms as _skill_terms
from jobpilot.tailor import TailoredContent, profile_for_job

logger = get_logger("ats_resume")

_LATEX_SPECIAL = str.maketrans(
    {
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
    }
)


def _tex_escape(text: str) -> str:
    """Escape LaTeX special characters and normalize en/em dashes to ASCII hyphen."""
    cleaned = (text or "").replace("–", "-").replace("—", "-").strip()
    return cleaned.translate(_LATEX_SPECIAL)


def find_lualatex() -> str | None:
    """Locate lualatex on PATH or standard Windows MiKTeX install path."""
    found = shutil.which("lualatex")
    if found:
        return found
    local_app = os.environ.get("LOCALAPPDATA", "")
    if local_app:
        miktex = Path(local_app) / "Programs" / "MiKTeX" / "miktex" / "bin" / "x64" / "lualatex.exe"
        if miktex.exists():
            return str(miktex)
    return None


def _prioritize_skills(skills: list[str], job_text: str) -> list[str]:
    """Order candidate's real skills so skills mentioned in the job posting come first."""
    hay = (job_text or "").lower()
    matched: list[str] = []
    rest: list[str] = []
    for s in skills:
        s_clean = s.strip()
        if not s_clean:
            continue
        if any(_has_term(hay, term) for term in _skill_terms(s_clean)):
            matched.append(s_clean)
        else:
            rest.append(s_clean)
    return matched + rest


_MIN_PROJECT_BULLETS = 1  # a tight page still beats sending the untailored base resume
_MAX_PROJECT_BULLETS = 8  # fills the page; build_ats_resume drops from the end until the CV is one page


def _select_project_bullets(project: dict[str, Any], job_text: str, skills: list[str], limit: int) -> list[str]:
    """Up to `limit` of the project's own resume bullets, best match for the job first.

    Only the candidate's own bullets are printed. Bullets written by the tailoring step are never
    used here: they restated skills under a project that did not use them, or added claims the
    resume does not make ("high-traffic"). Tailoring a CV means choosing and ordering real facts.
    """
    real = [str(h) for h in (project.get("highlights") or []) if str(h).strip()]
    hay = (job_text or "").lower()
    names = [_skill_terms(skill) for skill in skills]
    wanted = [terms for terms in names if any(_has_term(hay, t) for t in terms)]
    # One point per skill, however many names it goes by; ties keep resume order.
    ranked = sorted(real, key=lambda h: -sum(1 for terms in wanted if any(_has_term(h.lower(), t) for t in terms)))
    return ranked[: max(1, limit)]


def _lead_sentences(text: str, limit: int = 2) -> str:
    """The first `limit` sentences. A full stop inside "B.Sc. in Physics" does not end one."""
    sentences: list[str] = []
    for part in (p.strip() for p in re.split(r"(?<=[.!?])\s+", text or "") if p.strip()):
        if sentences and part[0].islower():
            sentences[-1] = f"{sentences[-1]} {part}"
        else:
            sentences.append(part)
    return " ".join(sentences[:limit])


def _tex_link(link: str) -> str:
    """A clickable link whose address is also printed in full, so a text parser can read it."""
    address = link if re.match(r"^https?://", link, re.I) else f"https://{link}"
    target = address.replace("%", r"\%").replace("#", r"\#")
    return rf"\href{{{target}}}{{\underline{{{_tex_escape(re.sub(r'^https?://', '', link, flags=re.I))}}}}}"


_AI_WORDS = {
    "python", "gemini", "langfuse", "langchain", "langgraph", "rag", "retrieval-augmented", "llm", "prompt",
    "generative", "nlp", "nltk", "tf-idf", "sentiment", "text classification", "model evaluation",
}
_BACKEND_WORDS = {
    "node", "fastapi", "pgvector", "nestjs", "rest", "prisma", "postgres", "supabase", "sql", "jwt", "oauth", "argon2",
}
_FRONTEND_WORDS = {"react", "typescript", "javascript", "vite", "tailwind"}
_CREATIVE_LINE_LIMIT = 5  # skills on each engineering line of a creative CV


def _skill_lines(
    skills: list[str], job_text: str, creative: bool, ai_wording: bool = True
) -> list[tuple[str, list[str]]]:
    """(heading, skills) rows. A creative job gets its video, 3D and image skills first and short engineering rows."""
    media = [s for s in skills if creative and is_media_skill(s)]
    rest = [s for s in skills if s not in media]

    def pick(words: set[str]) -> list[str]:
        return [s for s in rest if any(w in s.lower() for w in words)]

    # No AI heading for a job that is not about AI: those skills are listed with the rest.
    ai, backend, frontend = pick(_AI_WORDS if ai_wording else set()), pick(_BACKEND_WORDS), pick(_FRONTEND_WORDS)
    tooling = [s for s in rest if s not in ai and s not in backend and s not in frontend]
    rows = [
        ("Generative AI & NLP", ai),
        ("Backend & Databases", backend),
        ("Frontend & Languages", frontend),
        ("Cloud & Tooling" if ai else "Tools & Other", tooling),
    ]
    limit = _CREATIVE_LINE_LIMIT if creative else None
    rows = [(heading, _prioritize_skills(items, job_text)[:limit]) for heading, items in rows]
    rows.insert(0, ("Video, 3D & Generative Media", _prioritize_skills(media, job_text)))
    return [(heading, items) for heading, items in rows if items]


def _project_reel(project: dict[str, Any], profile: dict[str, Any]) -> tuple[str, str]:
    """(label, link) of the showreel to print under this project: its own, or the profile's on the video project."""
    label, link = showreel_link(profile, project)
    if not link and project is video_project(profile):
        label, link = showreel_link(profile)
    return label, link


def render_jake_onepage_tex(
    profile: dict[str, Any],
    job: dict[str, Any],
    tailored: TailoredContent | None = None,
    max_project_bullets: int = _MAX_PROJECT_BULLETS,
    roles: list[str] | None = None,
) -> str:
    """Render a 1-page ATS-friendly jake-onepage LaTeX CV strictly from profile.json."""
    profile = profile_for_job(job, profile)
    name = _tex_escape(str(profile.get("name") or "Candidate"))
    location = _tex_escape(str(profile.get("location") or "India"))
    phone = _tex_escape(str(profile.get("phone") or ""))
    email = str(profile.get("email") or "").strip()

    links = [str(x).strip() for x in (profile.get("links") or []) if str(x).strip()]
    linkedin_path = next((l for l in links if "linkedin.com" in l.lower()), "")
    # The profile page, not a repository: "github.com/name" has one slash after the scheme.
    github_path = next((l for l in links if re.match(r"^(?:https?://)?(?:www\.)?github\.com/[^/]+/?$", l, re.I)), "")

    contact_parts = [location]
    if phone:
        contact_parts.append(phone)
    if email:
        contact_parts.append(rf"\href{{mailto:{email}}}{{\underline{{{_tex_escape(email)}}}}}")
    contact_parts += [_tex_link(link) for link in (linkedin_path, github_path, portfolio_link(profile)) if link]
    contact_line = " \\textbar{} ".join(contact_parts)

    job_text = f"{job.get('title', '')}\n{job.get('description', '')}"
    # The summary is the candidate's own, from the resume. An AI-written summary is not printed:
    # it added claims the resume does not make ("proven track record", "extensive experience").
    summary_raw = _lead_sentences(str(profile.get("summary") or ""))

    all_skills = [str(s) for s in (profile.get("skills") or [])]
    creative = is_creative_job(str(job.get("title") or ""), str(job.get("description") or ""))
    ai_wording = uses_ai_wording(roles, str(job.get("title") or ""), str(job.get("description") or ""))
    skill_rows = " \\\\\n".join(
        rf"     \textbf{{{_tex_escape(heading)}}}{{: {_tex_escape(', '.join(items))}}}"
        for heading, items in _skill_lines(all_skills, job_text, creative, ai_wording)
    )

    exp_blocks: list[str] = []
    for exp in (profile.get("experience") or [])[:2]:
        role = _tex_escape(str(exp.get("role") or ""))
        comp = _tex_escape(str(exp.get("company") or ""))
        dur = _tex_escape(str(exp.get("duration") or ""))
        bullets = "\n".join(
            rf"        \resumeItem{{{_tex_escape(str(b))}}}" for b in (exp.get("highlights") or [])[:3]
        )
        exp_blocks.append(
            f"""    \\resumeSubheading
      {{{role}}}{{{dur}}}
      {{{comp}}}{{{location}}}
      \\resumeItemListStart
{bullets}
      \\resumeItemListEnd"""
        )

    proj_blocks: list[str] = []
    for index, proj in enumerate((profile.get("projects") or [])[:3]):
        pname = _tex_escape(str(proj.get("name") or ""))
        stack = ", ".join(_tex_escape(str(t)) for t in (proj.get("tech_stack") or [])[:6])
        # A project's own "url" wins; else the profile link that is named after it.
        url = project_link(proj, profile)
        purl_tex = _tex_link(url) if url else ""
        limit = max_project_bullets if index == 0 else 2  # later projects stay short
        selected_h = _select_project_bullets(proj, job_text, all_skills, limit)
        bullets = "\n".join(rf"        \resumeItem{{{_tex_escape(str(b))}}}" for b in selected_h)
        label, reel = _project_reel(proj, profile)
        if reel:
            reel_item = rf"        \resumeItem{{{label}: {_tex_link(reel)}}}"
            bullets = f"{reel_item}\n{bullets}" if creative else f"{bullets}\n{reel_item}"
        # Name and link on one row, the stack on the next: on a single row the stack ran off the
        # page and pushed the link out of sight.
        proj_blocks.append(
            f"""    \\resumeSubheading
      {{{pname}}}{{{purl_tex}}}
      {{{stack}}}{{}}
      \\resumeItemListStart
{bullets}
      \\resumeItemListEnd"""
        )

    edu_blocks: list[str] = []
    for edu in (profile.get("education") or [])[:2]:
        deg = _tex_escape(str(edu.get("degree") or ""))
        inst = _tex_escape(str(edu.get("institution") or ""))
        yr = _tex_escape(str(edu.get("year") or ""))
        det = _tex_escape(str(edu.get("details") or location))
        edu_blocks.append(
            f"""    \\resumeSubheading
      {{{inst}}}{{{det}}}
      {{{deg}}}{{{yr}}}"""
        )

    cert_items = [str(c).strip().rstrip(".").strip() for c in (profile.get("certifications") or [])[:3]]
    certs = "; ".join(_tex_escape(c) for c in cert_items if c)
    if certs:
        certs += "."

    return rf"""\documentclass[a4paper,11pt]{{article}}
\usepackage{{latexsym}}
\usepackage[empty]{{fullpage}}
\usepackage{{titlesec}}
\usepackage{{marvosym}}
\usepackage[usenames,dvipsnames]{{color}}
\usepackage{{verbatim}}
\usepackage{{enumitem}}
\usepackage[hidelinks]{{hyperref}}
\usepackage{{fancyhdr}}
\usepackage[english]{{babel}}
\usepackage{{tabularx}}
\usepackage{{iftex}}
\ifpdftex
  \input{{glyphtounicode}}
  \pdfgentounicode=1
\fi
\hypersetup{{pdftitle={{{name} - CV}}, pdfpagemode=UseNone}}
\pagestyle{{fancy}}
\fancyhf{{}}
\fancyfoot{{}}
\renewcommand{{\headrulewidth}}{{0pt}}
\renewcommand{{\footrulewidth}}{{0pt}}
\addtolength{{\oddsidemargin}}{{-0.5in}}
\addtolength{{\evensidemargin}}{{-0.5in}}
\addtolength{{\textwidth}}{{1in}}
\addtolength{{\topmargin}}{{-.5in}}
\addtolength{{\textheight}}{{1.0in}}
\urlstyle{{same}}
\raggedbottom
\raggedright
\setlength{{\tabcolsep}}{{0in}}
\titleformat{{\section}}{{\vspace{{-4pt}}\scshape\raggedright\large}}{{}}{{0em}}{{}}[\color{{black}}\titlerule \vspace{{-5pt}}]
\newcommand{{\resumeItem}}[1]{{\item\small{{{{#1 \vspace{{-2pt}}}}}}}}
\newcommand{{\resumeSubheading}}[4]{{
  \vspace{{-2pt}}\item
    \begin{{tabular*}}{{0.97\textwidth}}[t]{{l@{{\extracolsep{{\fill}}}}r}}
      \textbf{{#1}} & #2 \\
      \textit{{\small#3}} & \textit{{\small #4}} \\
    \end{{tabular*}}\vspace{{-7pt}}
}}
\newcommand{{\resumeProjectHeading}}[2]{{
    \item
    \begin{{tabular*}}{{0.97\textwidth}}{{l@{{\extracolsep{{\fill}}}}r}}
      \small#1 & #2 \\
    \end{{tabular*}}\vspace{{-7pt}}
}}
\renewcommand\labelitemii{{$\vcenter{{\hbox{{\tiny$\bullet$}}}}$}}
\newcommand{{\resumeSubHeadingListStart}}{{\begin{{itemize}}[leftmargin=0.15in, label={{}}]}}
\newcommand{{\resumeSubHeadingListEnd}}{{\end{{itemize}}}}
\newcommand{{\resumeItemListStart}}{{\begin{{itemize}}}}
\newcommand{{\resumeItemListEnd}}{{\end{{itemize}}\vspace{{-5pt}}}}

\begin{{document}}

\begin{{center}}
    \textbf{{\Huge \scshape {name}}} \\ \vspace{{1pt}}
    \small {contact_line}
\end{{center}}

\section{{Summary}}
 \begin{{itemize}}[leftmargin=0.15in, label={{}}]
    \small{{\item{{{_tex_escape(summary_raw)}}}}}
 \end{{itemize}}

\section{{Technical Skills}}
 \begin{{itemize}}[leftmargin=0.15in, label={{}}]
    \small{{\item{{
{skill_rows}
    }}}}
 \end{{itemize}}

\section{{Experience}}
  \resumeSubHeadingListStart
{chr(10).join(exp_blocks)}
  \resumeSubHeadingListEnd

\section{{Projects}}
  \resumeSubHeadingListStart
{chr(10).join(proj_blocks)}
  \resumeSubHeadingListEnd

\section{{Education}}
  \resumeSubHeadingListStart
{chr(10).join(edu_blocks)}
  \resumeSubHeadingListEnd

\section{{Certifications}}
 \begin{{itemize}}[leftmargin=0.15in, label={{}}]
    \small{{\item{{{certs}}}}}
 \end{{itemize}}

\end{{document}}
"""


def verify_ats_pdf(pdf_path: Path) -> tuple[bool, str]:
    """Verify compiled PDF is 1 page and has clean extractable ATS text."""
    if not pdf_path.exists():
        return False, "PDF file missing"
    try:
        from pypdf import PdfReader
    except ImportError:
        return True, "pypdf not installed; skipped text-layer check"

    reader = PdfReader(str(pdf_path))
    if len(reader.pages) != 1:
        return False, f"Expected 1 page, got {len(reader.pages)}"
    text = "\n".join((p.extract_text() or "") for p in reader.pages)
    if not text.strip():
        return False, "Empty PDF text layer"
    if "(cid:" in text:
        return False, "Garbled (cid:*) glyph in PDF text layer"
    return True, "OK (1 page, clean ATS text layer)"


def build_ats_resume(
    profile: dict[str, Any],
    job: dict[str, Any],
    tailored: TailoredContent | None,
    out_dir: Path,
    fallback_resume_path: Path,
    exclude_terms: list[str] | None = None,
    roles: list[str] | None = None,
) -> Path:
    """Compile and verify a tailored 1-page ATS CV PDF; return fallback_resume_path on any issue."""
    lualatex = find_lualatex()
    if not lualatex:
        logger.info("lualatex not found; using base resume %s", fallback_resume_path)
        return fallback_resume_path

    terms = exclude_terms or get_exclude_terms()
    job_id = job.get("id") or "custom"
    stem = f"cv_job_{job_id}"
    tex_path = out_dir / f"{stem}.tex"
    pdf_path = out_dir / f"{stem}.pdf"
    build_dir = out_dir / "build"

    reason = ""
    # Fill the page, then drop project bullets from the end until the CV is one page again.
    for bullets in range(_MAX_PROJECT_BULLETS, _MIN_PROJECT_BULLETS - 1, -1):
        tex_src = render_jake_onepage_tex(profile, job, tailored, max_project_bullets=bullets, roles=roles)
        bad_terms = find_excluded_terms(tex_src, terms)
        if bad_terms:
            logger.warning("Tailored CV matched excluded terms %s; falling back to base resume", bad_terms)
            return fallback_resume_path

        build_dir.mkdir(parents=True, exist_ok=True)
        tex_path.write_text(tex_src, encoding="utf-8")
        try:
            proc = subprocess.run(
                [
                    lualatex,
                    "--enable-installer",
                    "-interaction=nonstopmode",
                    "-halt-on-error",
                    "-output-directory=build",
                    f"{stem}.tex",
                ],
                cwd=str(out_dir),
                capture_output=True,
                text=True,
                timeout=60,
            )
            built_pdf = build_dir / f"{stem}.pdf"
            if proc.returncode != 0 or not built_pdf.exists():
                logger.warning("lualatex failed for job #%s; using base resume", job_id)
                return fallback_resume_path
            shutil.copy2(built_pdf, pdf_path)
        except Exception as exc:
            logger.warning("ATS resume build error for job #%s: %s", job_id, exc)
            return fallback_resume_path

        ok, reason = verify_ats_pdf(pdf_path)
        if ok:
            logger.info("Built ATS-tailored 1-page CV for job #%s -> %s", job_id, pdf_path)
            return pdf_path
        if not reason.startswith("Expected 1 page"):
            break  # fewer bullets would not help

    logger.warning("Tailored CV failed ATS check (%s); using base resume", reason)
    return fallback_resume_path
