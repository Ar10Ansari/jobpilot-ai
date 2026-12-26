"""Tests for ATS resume builder, ws_notice form mapping, and external redirect/landing flow."""

from __future__ import annotations

from pathlib import Path

from jobpilot.ats_resume import build_ats_resume, render_jake_onepage_tex
from jobpilot.forms import FormAnswerer, map_question_to_yaml_key
from jobpilot.tailor import TailoredContent


def test_ws_notice_and_total_years_map_cleanly():
    assert map_question_to_yaml_key("ws_notice") == ("availability", "notice_period")
    assert map_question_to_yaml_key("Please select your total years of professional experience:") == ("experience", "total_years")
    fa = FormAnswerer(
        answers={"availability": {"notice_period": "Immediate"}, "experience": {"total_years": "0"}},
        profile={},
    )
    assert fa.answer_question("ws_notice", options=["Immediate", "15 days", "30 days"]) == "Immediate"
    assert fa.answer_question(
        "Please select your total years of professional experience:",
        options=["0 year", "1 year", "2 years"],
    ) == "0 year"


def test_render_jake_onepage_prioritizes_job_skills_and_escapes():
    profile = {
        "name": "Asha Rani Verma",
        "location": "Jaipur, India",
        "phone": "+91-90000-00001",
        "email": "asha@example.com",
        "links": ["linkedin.com/in/asha-verma-example", "github.com/asha-example", "roomly.example.app"],
        "summary": "AI Engineer building LLM apps with RAG & LangGraph. Shipped Roomly.",
        "skills": ["Python", "LangGraph", "RAG", "NestJS", "React", "AWS S3"],
        "experience": [
            {
                "role": "Freelance AI Content Automation Specialist",
                "company": "Self-employed",
                "duration": "Apr 2024 - Present",
                "highlights": ["Produced AI marketing assets for sample retail clients."],
            }
        ],
        "projects": [
            {
                "name": "Roomly",
                "tech_stack": ["React", "NestJS", "PostgreSQL"],
                "highlights": ["Built 12-model schema & 5-dimension matching engine."],
            }
        ],
        "education": [
            {
                "degree": "B.S. Computer Science",
                "institution": "Example State University",
                "year": "Jul 2019 - May 2023",
                "details": "Nagpur, India",
            }
        ],
        "certifications": ["Applied Machine Learning with Generative AI"],
    }
    job = {"id": 42, "title": "GenAI Engineer", "company": "Acme", "description": "Need LangGraph and RAG"}
    tailored = TailoredContent(
        cover_note="Hello",
        email_subject="Subj",
        email_body="Body",
    )
    tex = render_jake_onepage_tex(profile, job, tailored)
    assert "Asha Rani Verma" in tex
    assert r"RAG \&" in tex
    assert "LangGraph, RAG" in tex


def test_build_ats_resume_blocks_excluded_term_and_falls_back(tmp_path: Path):
    base = tmp_path / "base.pdf"
    base.write_bytes(b"%PDF-1.4")
    profile = {
        "name": "Asha Rani Verma",
        "summary": "Worked at Initech Services",
        "skills": ["Python"],
    }
    res = build_ats_resume(
        profile=profile,
        job={"id": 99, "title": "AI Engineer", "description": ""},
        tailored=None,
        out_dir=tmp_path / "out",
        fallback_resume_path=base,
        exclude_terms=["Initech", "Initech Services"],
    )
    assert res == base


_RAG_BULLET = "Built LLM-powered applications utilizing Retrieval-Augmented Generation (RAG), LangChain, and LangGraph."
_PYTHON_BULLET = "Developed robust full-stack applications with TypeScript, Python, and scalable backend REST APIs."


def _roomly_profile() -> dict:
    """The real shape of data/profile.json: AI skills, and one project (Roomly) that uses none of them."""
    return {
        "name": "Asha Rani Verma",
        "location": "Jaipur, India",
        "phone": "+91-90000-00001",
        "email": "asha@example.com",
        "links": ["linkedin.com/in/asha-verma-example", "github.com/asha-example", "roomly.example.app"],
        "summary": "AI Engineer building LLM-powered applications with RAG, LangChain, and LangGraph.",
        "skills": [
            "Python", "LangChain", "LangGraph", "Retrieval-Augmented Generation (RAG)", "LLM APIs",
            "TypeScript", "React", "NestJS", "REST APIs", "Prisma ORM", "PostgreSQL", "Supabase", "JWT", "AWS S3",
        ],
        "experience": [
            {
                "role": "Freelance AI Content Automation Specialist",
                "company": "Self-employed",
                "duration": "Apr 2024 - Present",
                "highlights": ["Produced AI-generated marketing assets for sample retail clients."],
            }
        ],
        "projects": [
            {
                "name": "Roomly: Room Booking Demo Application",
                "tech_stack": ["React", "TypeScript", "NestJS", "PostgreSQL", "Supabase", "Prisma"],
                "highlights": [
                    "Designed and built a room booking app used across three demo offices.",
                    "Frontend: React 18, TypeScript, Vite, and Tailwind CSS single-page app hosted on Vercel.",
                    "Backend: NestJS 11 modular-monolith REST API on Node.js 22 with domain modules.",
                    "Authentication: Google sign-in with RS256-signed JWT access tokens and Argon2id hashing.",
                    "Database: PostgreSQL 16 on Supabase with Prisma ORM and a 12-model schema.",
                    "Room matching engine: deterministic scoring across 5 weighted dimensions.",
                    "Storage: listing photos on Cloudflare R2 and documents in a private AWS S3 vault.",
                    "Deployment: Vercel and Render with health checks and GitHub Actions CI.",
                ],
            }
        ],
        "education": [
            {
                "degree": "Bachelor of Science (B.S.) in Computer Science",
                "institution": "Example State University",
                "year": "Jul 2019 - May 2023",
                "details": "Nagpur, India",
            }
        ],
        "certifications": ["Applied Machine Learning with Generative AI, Example Academy, Feb 2025 - Jan 2026.", "AI Basics Course, 2025."],
    }


def _tailored(highlights: list[str]) -> TailoredContent:
    return TailoredContent(cover_note="Note", email_subject="Subj", email_body="Body", resume_highlights=highlights)


def test_ai_bullet_naming_skills_the_project_does_not_use_is_left_out():
    job = {"id": 915, "title": "AI Engineer", "description": "LLM, RAG, LangChain, LangGraph, Python, evals"}
    tex = render_jake_onepage_tex(_roomly_profile(), job, _tailored([_RAG_BULLET, _PYTHON_BULLET]))
    assert "Built LLM-powered applications" not in tex  # Roomly has no RAG, LangChain or LangGraph
    assert "Developed robust full-stack applications" not in tex  # nor Python
    assert "Designed and built a room booking app" in tex  # its real bullets stay


def test_ai_written_bullet_is_never_printed_even_when_it_sounds_true():
    # Only the resume's own bullets go on the CV. An AI rewording can add a claim the resume does
    # not make ("high-traffic"), and no check on skill names would catch that.
    plausible = "Engineered the Roomly backend with NestJS REST APIs for a high-traffic marketplace."
    job = {"id": 1, "title": "Backend Engineer", "description": "NestJS, PostgreSQL"}
    tex = render_jake_onepage_tex(_roomly_profile(), job, _tailored([plausible]))
    assert "Engineered the Roomly backend" not in tex and "high-traffic" not in tex
    assert "Backend: NestJS 11 modular-monolith REST API" in tex  # the resume's own bullet is there


def test_summary_is_the_resumes_own_not_the_ai_written_one():
    profile = _roomly_profile()
    profile["summary"] = (
        "AI Engineer with a B.S. in Computer Science and hands-on experience building LLM-powered applications. "
        "Full-stack developer of Roomly, a live marketplace. Experienced in prompt engineering."
    )
    tailored = TailoredContent(
        cover_note="Note", email_subject="Subj", email_body="Body",
        tailored_summary="AI Engineer with a proven track record and extensive experience in agentic workflows.",
    )
    tex = render_jake_onepage_tex(profile, {"id": 3, "title": "AI Engineer", "description": "LLM"}, tailored)
    assert "proven track record" not in tex and "extensive experience" not in tex
    # "B.S." is not a sentence end: the first two real sentences are both printed, the third is not.
    assert "a B.S. in Computer Science and hands-on experience" in tex
    assert "Full-stack developer of Roomly, a live marketplace." in tex
    assert "Experienced in prompt engineering" not in tex


def test_project_bullets_that_match_the_job_come_first_and_fill_the_page():
    job = {"id": 2, "title": "Backend Engineer", "description": "We need JWT authentication and AWS S3 experience."}
    tex = render_jake_onepage_tex(_roomly_profile(), job, _tailored([]))
    project = tex.split(r"\section{Projects}", 1)[1].split(r"\section{Education}", 1)[0]
    assert project.count(r"\resumeItem{") >= 6  # was 4, which left a quarter of the page empty
    assert "Authentication: Google sign-in" in project and "Storage: listing photos" in project
    assert project.index("Authentication: Google sign-in") < project.index("Designed and built a room booking")


def test_certifications_are_joined_without_a_stray_full_stop():
    tex = render_jake_onepage_tex(_roomly_profile(), {"id": 3, "title": "AI Engineer", "description": ""}, None)
    assert ".;" not in tex
    assert "Jan 2026; AI Basics Course, 2025" in tex


def test_build_drops_project_bullets_until_the_cv_fits_one_page(tmp_path: Path):
    import pytest
    from pypdf import PdfReader

    from jobpilot.ats_resume import find_lualatex

    if not find_lualatex():
        pytest.skip("lualatex is not installed")
    base = tmp_path / "base.pdf"
    base.write_bytes(b"%PDF-1.4")
    profile = _roomly_profile()
    filler = " It covers validation, error handling, logging, rate limits, audit trails and tests in detail." * 10
    profile["projects"][0]["highlights"] = [h + filler for h in profile["projects"][0]["highlights"]]

    res = build_ats_resume(
        profile=profile,
        job={"id": 7, "title": "AI Engineer", "description": "NestJS"},
        tailored=None,
        out_dir=tmp_path / "out",
        fallback_resume_path=base,
        exclude_terms=[],
    )

    assert res != base  # six long bullets overflow the page; fewer must be tried before giving up
    assert len(PdfReader(str(res)).pages) == 1


def test_built_cv_text_layer_keeps_the_stack_the_link_and_the_bullets_readable(tmp_path: Path):
    import pytest
    from pypdf import PdfReader

    from jobpilot.ats_resume import find_lualatex

    if not find_lualatex():
        pytest.skip("lualatex is not installed")
    base = tmp_path / "base.pdf"
    base.write_bytes(b"%PDF-1.4")

    res = build_ats_resume(
        profile=_roomly_profile(),
        job={"id": 8, "title": "AI Engineer", "description": "NestJS"},
        tailored=None,
        out_dir=tmp_path / "out",
        fallback_resume_path=base,
        exclude_terms=[],
    )

    assert res != base
    text = "\n".join((page.extract_text() or "") for page in PdfReader(str(res)).pages)
    lines = [line.strip() for line in text.splitlines()]
    # The stack used to share the heading row with the link and ran into it ("Prismaroomly.example.app").
    assert "React, TypeScript, NestJS, PostgreSQL, Supabase, Prisma" in lines
    assert "Prismaroomly" not in text and "roomly.example.app" in text
    assert "\ufffd" not in text and text.count("\u2022") >= 7  # list markers stay a plain bullet


def test_second_project_is_printed_with_its_own_link_and_two_bullets():
    profile = {
        "name": "A B",
        "links": ["roomly.example.app"],
        "projects": [
            {"name": "First", "tech_stack": ["React"], "highlights": ["First bullet."]},
            {
                "name": "Second Engine",
                "url": "github.com/example/engine",
                "tech_stack": ["Python"],
                "highlights": ["Second one.", "Second two.", "Second three."],
            },
        ],
    }
    tex = render_jake_onepage_tex(profile, {"title": "AI Engineer", "description": "Python"})
    assert "Second Engine" in tex and "https://github.com/example/engine" in tex
    assert "Second one." in tex and "Second two." in tex and "Second three." not in tex
