"""Per-job ATS-optimized 1-page LaTeX CV builder (jake-onepage) with pypdf verification."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

from jobpilot.config import get_exclude_terms
from jobpilot.facts import project_live_link
from jobpilot.gemini_client import find_excluded_terms
from jobpilot.logger import get_logger
from jobpilot.matcher import uses_ai_wording
from jobpilot.tailor import TailoredContent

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
        token = s_clean.split("(")[0].strip().lower()
        if token and token in hay:
            matched.append(s_clean)
        else:
            rest.append(s_clean)
    return matched + rest


_MIN_PROJECT_BULLETS = 3
_MAX_PROJECT_BULLETS = 8  # fills the page; build_ats_resume drops from the end until the CV is one page


def _has_term(text: str, term: str) -> bool:
    """True when `term` stands in lower-case `text` as a word of its own ("sql" is not in "postgresql")."""
    return bool(re.search(rf"(?<![a-z0-9]){re.escape(term)}(?![a-z0-9])", text))


def _skill_terms(skill: str) -> list[str]:
    """The names a skill goes by: "Retrieval-Augmented Generation (RAG)" is that phrase and "rag"; "LLM APIs" also "llm"."""
    clean = skill.strip()
    terms = [clean.split("(")[0].strip().lower(), *(m.strip().lower() for m in re.findall(r"\(([^)]+)\)", clean))]
    head = clean.split(" ")[0]
    if " " in clean and len(head) >= 2 and head.isupper():
        terms.append(head.lower())
    return [t for t in terms if t]


def _select_project_bullets(project: dict[str, Any], job_text: str, skills: list[str], limit: int) -> list[str]:
    """Up to `limit` of the project's own resume bullets, best match for the job first.

    Only the candidate's own bullets are printed. Bullets written by the tailoring step are never
    used here: they restated skills under a project that did not use them, or added claims the
    resume does not make ("high-traffic"). Tailoring a CV means choosing and ordering real facts.
    """
    real = [str(h) for h in (project.get("highlights") or []) if str(h).strip()]
    hay = (job_text or "").lower()
    wanted = [term for skill in skills for term in _skill_terms(skill) if _has_term(hay, term)]
    ranked = sorted(real, key=lambda h: -sum(1 for term in wanted if _has_term(h.lower(), term)))  # ties keep resume order
    return ranked[: max(1, limit)]


def _lead_sentences(text: str, limit: int = 2) -> str:
    """The first `limit` sentences. A full stop inside "B.S. in Computer Science" does not end one."""
    sentences: list[str] = []
    for part in (p.strip() for p in re.split(r"(?<=[.!?])\s+", text or "") if p.strip()):
        if sentences and part[0].islower():
            sentences[-1] = f"{sentences[-1]} {part}"
        else:
            sentences.append(part)
    return " ".join(sentences[:limit])


def render_jake_onepage_tex(
    profile: dict[str, Any],
    job: dict[str, Any],
    tailored: TailoredContent | None = None,
    max_project_bullets: int = _MAX_PROJECT_BULLETS,
    roles: list[str] | None = None,
) -> str:
    """Render a 1-page ATS-friendly jake-onepage LaTeX CV strictly from profile.json."""
    name = _tex_escape(str(profile.get("name") or "Candidate"))
    location = _tex_escape(str(profile.get("location") or "India"))
    phone = _tex_escape(str(profile.get("phone") or ""))
    email = str(profile.get("email") or "").strip()

    links = [str(x).strip() for x in (profile.get("links") or []) if str(x).strip()]
    linkedin_path = next((l for l in links if "linkedin.com" in l.lower()), "")
    github_path = next((l for l in links if "github.com" in l.lower() and l.count("/") <= 2), "")
    project_url = project_live_link(profile)

    contact_parts = [location]
    if phone:
        contact_parts.append(phone)
    if email:
        contact_parts.append(rf"\href{{mailto:{email}}}{{\underline{{{_tex_escape(email)}}}}}")
    if linkedin_path:
        li_url = linkedin_path if linkedin_path.startswith("http") else f"https://{linkedin_path}"
        contact_parts.append(rf"\href{{{li_url}}}{{\underline{{{_tex_escape(linkedin_path)}}}}}")
    if github_path:
        gh_url = github_path if github_path.startswith("http") else f"https://{github_path}"
        contact_parts.append(rf"\href{{{gh_url}}}{{\underline{{{_tex_escape(github_path)}}}}}")
    contact_line = " \\textbar{} ".join(contact_parts)

    job_text = f"{job.get('title', '')}\n{job.get('description', '')}"
    # The summary is the candidate's own, from the resume. An AI-written summary is not printed:
    # it added claims the resume does not make ("proven track record", "extensive experience").
    summary_raw = _lead_sentences(str(profile.get("summary") or ""))

    all_skills = [str(s) for s in (profile.get("skills") or [])]
    ai_kws = {"python", "gemini", "langfuse", "langchain", "langgraph", "rag", "retrieval-augmented", "llm", "prompt", "generative", "nlp", "nltk", "tf-idf", "sentiment", "text classification", "model evaluation"}
    be_kws = {"node", "fastapi", "pgvector", "nestjs", "rest", "prisma", "postgres", "supabase", "sql", "jwt", "oauth", "argon2"}
    fe_kws = {"react", "typescript", "javascript", "vite", "tailwind"}

    if not uses_ai_wording(roles, str(job.get("title") or ""), str(job.get("description") or "")):
        ai_kws = set()  # no AI heading: those skills are listed with the rest
    ai_skills = _prioritize_skills([s for s in all_skills if any(k in s.lower() for k in ai_kws)], job_text)
    be_skills = _prioritize_skills([s for s in all_skills if any(k in s.lower() for k in be_kws)], job_text)
    fe_skills = _prioritize_skills([s for s in all_skills if any(k in s.lower() for k in fe_kws)], job_text)
    other_skills = _prioritize_skills(
        [s for s in all_skills if s not in ai_skills and s not in be_skills and s not in fe_skills],
        job_text,
    )

    skill_rows = [
        ("Generative AI \\& NLP", ai_skills),
        ("Backend \\& Databases", be_skills),
        ("Frontend \\& Languages", fe_skills),
        ("Cloud \\& Tooling" if ai_skills else "Tools \\& Other", other_skills),
    ]
    skills_tex = " \\\\\n     ".join(
        rf"\textbf{{{label}}}{{: {_tex_escape(', '.join(items))}}}"
        for label, items in skill_rows
        if items or ai_skills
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
    for index, proj in enumerate((profile.get("projects") or [])[:2]):
        pname = _tex_escape(str(proj.get("name") or ""))
        stack = ", ".join(_tex_escape(str(t)) for t in (proj.get("tech_stack") or [])[:6])
        # A project's own "url" wins; the live-site link from the header list belongs to the first one only.
        url = str(proj.get("url") or (project_url if index == 0 else "")).strip().removeprefix("https://")
        purl_tex = rf"\href{{https://{url}}}{{\underline{{{_tex_escape(url)}}}}}" if url else ""
        limit = max_project_bullets if index == 0 else 2  # the second project stays short
        selected_h = _select_project_bullets(proj, job_text, all_skills, limit)
        bullets = "\n".join(rf"        \resumeItem{{{_tex_escape(str(b))}}}" for b in selected_h)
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
     {skills_tex}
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
