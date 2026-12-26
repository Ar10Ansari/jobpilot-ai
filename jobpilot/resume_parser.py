"""Parse candidate resume PDF into structured profile.json using Gemini."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field
from pypdf import PdfReader

from jobpilot.gemini_client import GeminiClient
from jobpilot.logger import get_logger

logger = get_logger("resume_parser")


class ProjectItem(BaseModel):
    name: str
    description: str
    tech_stack: list[str] = Field(default_factory=list)
    highlights: list[str] = Field(default_factory=list)


class EducationItem(BaseModel):
    degree: str
    institution: str
    year: str = ""
    details: str = ""


class ExperienceItem(BaseModel):
    role: str
    company: str
    duration: str = ""
    highlights: list[str] = Field(default_factory=list)


class CandidateProfile(BaseModel):
    name: str
    location: str = ""
    email: str = ""
    phone: str = ""
    links: list[str] = Field(default_factory=list)
    summary: str = ""
    skills: list[str] = Field(default_factory=list)
    projects: list[ProjectItem] = Field(default_factory=list)
    education: list[EducationItem] = Field(default_factory=list)
    experience: list[ExperienceItem] = Field(default_factory=list)
    certifications: list[str] = Field(default_factory=list)
    target_roles: list[str] = Field(default_factory=list)
    keywords: list[str] = Field(default_factory=list)


_SYSTEM_INSTRUCTION = (
    "You are a precise resume parser. Extract ONLY facts explicitly written in the resume text. "
    "Never invent, infer, or exaggerate skills, companies, dates, metrics, or credentials. "
    "If a field is not present in the resume, leave it empty."
)


def compute_file_sha256(file_path: str | Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    path = Path(file_path)
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_pdf_text(pdf_path: str | Path) -> str:
    """Extract plain text from a PDF file using pypdf."""
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(f"Resume PDF not found at: {path}")

    reader = PdfReader(str(path))
    pages_text: list[str] = []
    for page in reader.pages:
        text = page.extract_text() or ""
        if text.strip():
            pages_text.append(text.strip())

    combined = "\n\n".join(pages_text).strip()
    if not combined:
        raise ValueError(f"No extractable text found in resume PDF: {path}")
    return combined


def parse_resume(
    pdf_path: str | Path,
    output_path: str | Path,
    gemini: GeminiClient | None = None,
    default_target_roles: list[str] | None = None,
) -> dict[str, Any]:
    """Parse resume PDF into structured JSON and save to output_path."""
    raw_text = extract_pdf_text(pdf_path)
    resume_hash = compute_file_sha256(pdf_path)
    client = gemini or GeminiClient()

    roles_hint = ", ".join(default_target_roles) if default_target_roles else (
        "AI Engineer, Generative AI Engineer, GenAI/LLM Application Developer"
    )
    prompt = (
        "Parse the following resume text into the structured JSON schema.\n"
        "Rules:\n"
        "1. Include ONLY facts explicitly present in the resume text.\n"
        "2. Populate `skills`, `projects`, `education`, `experience`, `certifications`, and `target_roles`.\n"
        f"3. For `target_roles`, align with the candidate's real background and entry-level roles such as: {roles_hint}.\n"
        "4. Populate `keywords` with exactly 25 specific, ATS-relevant technical and domain keywords "
        "that are genuinely supported by the resume.\n\n"
        f"RESUME TEXT:\n{raw_text}"
    )

    profile_model = client.generate_json(
        prompt=prompt,
        schema=CandidateProfile,
        system_instruction=_SYSTEM_INSTRUCTION,
        temperature=0.0,
    )

    seen_kw: set[str] = set()
    clean_keywords: list[str] = []
    for kw in profile_model.keywords:
        k = kw.strip()
        if k and k.lower() not in seen_kw:
            seen_kw.add(k.lower())
            clean_keywords.append(k)
        if len(clean_keywords) == 25:
            break
    profile_model.keywords = clean_keywords

    profile_dict = profile_model.model_dump()
    profile_dict["_resume_sha256"] = resume_hash

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(profile_dict, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("Parsed resume to %s (%d skills, %d keywords)", out_file, len(profile_model.skills), len(clean_keywords))
    return profile_dict


def needs_profile_refresh(resume_path: str | Path, profile_path: str | Path) -> bool:
    """Return True if profile.json is missing or resume.pdf changed since last parse."""
    res_path = Path(resume_path)
    prof_path = Path(profile_path)
    if not prof_path.exists():
        return True
    if not res_path.exists():
        return False
    try:
        data = json.loads(prof_path.read_text(encoding="utf-8"))
        saved_hash = data.get("_resume_sha256", "")
        return saved_hash != compute_file_sha256(res_path)
    except Exception:
        return True


def load_profile(profile_path: str | Path) -> dict[str, Any]:
    """Load parsed profile.json."""
    path = Path(profile_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Profile JSON not found at {path}. Run `python main.py setup` or `python main.py autopilot` first."
        )
    return json.loads(path.read_text(encoding="utf-8"))
