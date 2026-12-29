"""Letters and CVs say only what the profile says, and lead with the right work. The person here is invented."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from jobpilot.ats_resume import _prioritize_skills, build_ats_resume, find_lualatex, render_jake_onepage_tex
from jobpilot.gemini_client import ExcludedTermError, GeminiAPIError
from jobpilot.profile_facts import facts_show, has_term, portfolio_link, showreel_link, skill_terms
from jobpilot.tailor import TailoredContent, _fallback_tailored, profile_for_job, tailor_for_job, unsupported_claims

AD = "Produced, with AI coding tools, a 30-second product ad for Nestaro from Blender scenes and Remotion."
CREATIVE_JOB = {
    "id": 5,
    "title": "AI Video Creator",
    "company": "Acme Studio",
    "description": "Blender and ComfyUI. You render and export digital films. Share your portfolio or showreel.",
}
TECH_JOB = {
    "id": 6,
    "title": "AI Engineer",
    "company": "Acme",
    "description": "Python, RAG and LangChain for digital products.",
}


def _profile() -> dict:
    return {
        "name": "Asha Devi Rao",
        "location": "Nagpur, India",
        "email": "asha.rao@example.com",
        "links": [
            "linkedin.com/in/asharao", "github.com/asharao", "nestaro.vercel.app", "asharao-portfolio.vercel.app",
        ],
        "summary": "AI Engineer with a B.S. in Physics, building LLM apps. Seeking to build production-grade AI.",
        "skills": [
            "Python", "LangChain", "Retrieval-Augmented Generation (RAG)", "LLM APIs", "NLTK", "TF-IDF",
            "Prompt Engineering", "Generative AI", "NestJS", "FastAPI", "PostgreSQL", "SQL", "REST APIs", "Supabase",
            "JWT", "React", "Render", "Git",
            "Google Gemini API", "Model Context Protocol (MCP)", "Generative Image Models", "Blender", "ComfyUI",
            "Video editing (DaVinci Resolve or CapCut)",
        ],
        "projects": [
            {
                "name": "Nestaro: Recipe Box",
                "tech_stack": ["React", "NestJS", "PostgreSQL", "FastAPI", "MCP"],
                "highlights": ["Built a service (not yet in production) with Google Gemini and retrieval (RAG)."],
            },
            {"name": "FormHelper", "tech_stack": ["Python", "Flask"], "highlights": ["Built a form helper."]},
            {
                "name": "Verse Reel Engine",
                "url": "github.com/asharao/verse-reel",
                "tech_stack": ["Python", "FFmpeg", "Blender"],
                "highlights": ["Built a song-to-verse-video pipeline."],
            },
        ],
        "experience": [
            {
                "role": "Freelance AI Image Specialist",
                "company": "Self-employed",
                "highlights": ["Produced product images for online sellers using generative image models."],
            }
        ],
        "education": [{"degree": "B.S. in Physics", "institution": "Example State University", "year": "2018 - 2021"}],
        "certifications": ["Example Course, 2025"],
        "creative": {
            "summary": "AI video creator with a B.S. in Physics, making 3D videos with Blender. "
            "Built Verse Reel Engine.",
            "highlights": {"Verse": [AD]},
            "skills_first": ["Blender", "ComfyUI"],
        },
    }


def _content(cover: str, body: str = "Dear Team,\n\nHello.\n\nBest regards,\nAsha Devi Rao") -> TailoredContent:
    return TailoredContent(cover_note=cover, email_subject="Application", email_body=body)


# ---- the backup letter


def test_creative_backup_letter_pitches_the_video_work_with_its_own_stack():
    out = _fallback_tailored(CREATIVE_JOB, _profile(), [])  # the raw profile, as apply_to_url passes it
    note = out.cover_note
    assert "I am an AI video creator with a B.S. in Physics, making 3D videos with Blender." in note
    assert "I built Verse Reel Engine with Python, FFmpeg, Blender." in note
    assert "I produced, with AI coding tools, a 30-second product ad for Nestaro" in note
    assert "In my freelance work, I produced product images" in note
    assert "https://asharao-portfolio.vercel.app" in note and "https://asharao-portfolio.vercel.app" in out.email_body
    for wrong in ("NestJS", "PostgreSQL", "LangChain", "Render", "Git,"):  # "render" and "digital" are not skills here
        assert wrong not in note and wrong not in out.tailored_summary
    assert unsupported_claims(f"{note}\n{out.email_body}", _profile()) == []


def test_backup_letter_leaves_out_a_sentence_its_own_check_rejects():
    profile = _profile()
    profile["certifications"] = ["Production-ready Pipelines, 2025"]
    profile["projects"][0]["name"] = "Nestaro: Homes"
    with patch("jobpilot.tailor._first_project", return_value=("Nestaro", "React, LangChain")):
        out = _fallback_tailored(TECH_JOB, profile, [])
    assert "LangChain." not in out.cover_note and "I built Nestaro" not in out.cover_note + out.email_body
    assert "I hold a B.S. in Physics (2021)." in out.cover_note  # the other sentences stay
    assert out.email_body.startswith("Dear Hiring Team at Acme,\n\n") and out.email_body.endswith("Asha Devi Rao")


def test_a_puffy_job_title_is_not_a_claim_about_the_candidate():
    out = _fallback_tailored({**TECH_JOB, "title": "AI Expert"}, _profile(), [])
    assert out.cover_note.startswith("I am applying for the AI Expert role at Acme.")
    # ... but a company named after a tool must not hide a claim to have used that tool.
    gemini = MagicMock()
    gemini.generate_json.return_value = _content("I built Nestaro with LangChain.")
    out = tailor_for_job({**TECH_JOB, "company": "LangChain"}, _profile(), gemini=gemini, exclude_terms=[])
    assert "I built Nestaro with LangChain" not in out.cover_note


# ---- the claims check


@pytest.mark.parametrize(
    "sentence",
    [
        "Nestaro exposes tools over the Model Context Protocol.",
        "I built Nestaro with an LLM concierge.",
        "Nestaro uses retrieval-augmented generation and SQL.",
        "Nestaro and FormHelper used Flask, NestJS and PostgreSQL.",
        "I made a 30-second ad for Nestaro in Blender.",
        "I am seeking a role where I can build production-grade AI.",
        "I am eager to use my skills in Python to build reliable, production-ready systems for your team.",
        "I admire your production-grade platform.",
        "The service is not yet production-ready.",
    ],
)
def test_true_sentences_pass(sentence):
    assert unsupported_claims(sentence, _profile()) == []


@pytest.mark.parametrize(
    ("sentence", "claim"),
    [
        ("I built FormHelper with FastAPI.", "formhelper + fastapi"),
        ("Nestaro and FormHelper used Blender.", "nestaro / formhelper + blender"),
        ("I built Nestaro, a video marketplace, with Blender.", "nestaro + blender"),
        ("I have built production-grade AI services using FastAPI.", "production-grade"),
        ("I used Python to build production-ready systems.", "production-ready"),
        ("I am eager to bring my experience building production-grade systems.", "production-grade"),
        ("Nestaro is a production-ready marketplace.", "production-ready"),
        ("I bring a proven\ntrack record.", "proven track record"),
    ],
)
def test_untrue_sentences_are_caught(sentence, claim):
    assert claim in unsupported_claims(sentence, _profile())


def test_production_grade_is_fine_when_a_project_fact_says_it():
    profile = _profile()
    profile["projects"][1]["highlights"] = ["Shipped a production-grade form helper."]
    assert unsupported_claims("I have built production-grade tools.", profile) == []


def test_an_llm_project_is_not_proof_of_gemini():
    assert facts_show("uses the gemini api", "llm") and not facts_show("uses an llm", "gemini")


# ---- a second try, then only the bad sentence goes

_GOOD = (
    "I am applying for the AI Engineer role at Acme. I hold a B.S. in Physics and I work with Python, LangChain "
    "and RAG every day. I enjoy turning unclear requirements into small working tools people can try early. I am ready "
    "to start at once and would be glad to talk about the role with your team."
)


def test_flagged_letter_is_asked_for_once_more_with_the_claims_named():
    gemini = MagicMock()
    gemini.generate_json.side_effect = [_content(f"{_GOOD} I built FormHelper with FastAPI."), _content(_GOOD)]
    out = tailor_for_job(TECH_JOB, _profile(), gemini=gemini, exclude_terms=[])
    assert out.cover_note == _GOOD and gemini.generate_json.call_count == 2
    prompt = gemini.generate_json.call_args.kwargs["prompt"]
    assert "I built FormHelper with FastAPI." in prompt and "formhelper + fastapi" in prompt


@pytest.mark.parametrize("second", ["same", GeminiAPIError("503"), ExcludedTermError(["x"])])
def test_only_the_bad_sentence_is_dropped_and_it_is_logged(second):
    bad = f"{_GOOD} I built FormHelper with FastAPI. It also handles uploads. I look forward to hearing from you."
    gemini = MagicMock()
    gemini.generate_json.side_effect = [_content(bad), _content(bad) if second == "same" else second]
    with patch("jobpilot.tailor.logger") as log:
        out = tailor_for_job(TECH_JOB, _profile(), gemini=gemini, exclude_terms=[])
    assert out.cover_note == f"{_GOOD} I look forward to hearing from you."  # "It also ..." lost its subject
    assert any("I built FormHelper with FastAPI." in str(c.args) for c in log.warning.call_args_list)


def test_template_is_used_when_too_little_is_left():
    gemini = MagicMock()
    gemini.generate_json.return_value = _content("Hello. I built FormHelper with FastAPI.")
    out = tailor_for_job(TECH_JOB, _profile(), gemini=gemini, exclude_terms=[])
    assert out.cover_note.startswith("I am applying for the AI Engineer role at Acme. I hold a B.S. in Physics (2021).")


def test_no_client_means_no_ai():
    with patch("jobpilot.tailor.GeminiClient", side_effect=AssertionError("built a client")):
        out = tailor_for_job(TECH_JOB, _profile(), gemini=None, exclude_terms=[])
    assert out == _fallback_tailored(TECH_JOB, _profile(), [])


# ---- links


def test_letter_carries_the_portfolio_when_the_posting_asks():
    profile = {**_profile(), "showreel": "example.com/asha-reel"}
    gemini = MagicMock()
    gemini.generate_json.return_value = _content(_GOOD)
    job = {**TECH_JOB, "description": "Python. Send your portfolio and a showreel."}
    out = tailor_for_job(job, profile, gemini=gemini, exclude_terms=[])
    for text in (out.cover_note, out.email_body):
        assert "https://asharao-portfolio.vercel.app" in text and "https://example.com/asha-reel" in text
    assert out.email_body.endswith("Best regards,\nAsha Devi Rao")
    assert "portfolio" not in tailor_for_job(TECH_JOB, profile, gemini=gemini, exclude_terms=[]).cover_note
    bare = {**profile, "links": ["nestaro.vercel.app"], "showreel": ""}
    assert tailor_for_job(job, bare, gemini=gemini, exclude_terms=[]).cover_note == _GOOD  # no link, nothing said


def test_portfolio_is_not_a_projects_own_site():
    assert portfolio_link(_profile()) == "asharao-portfolio.vercel.app"  # listed after the project's site
    assert portfolio_link({**_profile(), "links": ["nestaro.vercel.app"]}) == ""


def test_portfolio_is_in_the_cv_header_for_every_job():
    for job in (TECH_JOB, CREATIVE_JOB):
        head = render_jake_onepage_tex(_profile(), job).split(r"\section{Summary}")[0]
        assert r"\href{https://asharao-portfolio.vercel.app}{\underline{asharao-portfolio.vercel.app}}" in head
        assert "github.com/asharao}" in head
    full = {**_profile(), "links": ["https://asharao-portfolio.vercel.app"]}
    assert "https://https://" not in render_jake_onepage_tex(full, TECH_JOB)


def test_showreel_is_printed_under_the_video_project():
    instagram = {**_profile(), "links": [*_profile()["links"], "instagram.com/asha.makes"]}
    own = _profile()
    own["projects"][2]["showreel"] = "https://example.com/reel?id=7"
    assert showreel_link(own) == ("Showreel", "https://example.com/reel?id=7")
    for profile, text in ((instagram, "Instagram: "), (own, "Showreel: ")):
        tex = render_jake_onepage_tex(profile, CREATIVE_JOB)
        assert tex.count(text) == 1
        assert tex.index("Verse Reel Engine}") < tex.index(text) < tex.index("Nestaro: Recipe Box")
    assert "Showreel" not in render_jake_onepage_tex(_profile(), CREATIVE_JOB)


def test_link_kept_under_creative_shows_only_for_creative_jobs():
    """Through the same two calls the engine makes: the letter, then the CV."""
    profile = _profile()
    profile["creative"] = {**(profile.get("creative") or {}), "instagram": "instagram.com/asha.makes"}
    asks = "Python and SQL. Send your portfolio and a showreel."
    for job, shown in (
        (CREATIVE_JOB, True),
        (TECH_JOB, False),
        ({**TECH_JOB, "description": asks}, False),
    ):
        job = {**job, "description": f"{job['description']} Share your showreel."} if shown else job
        letter = tailor_for_job(job, profile, gemini=None, exclude_terms=[])
        cv = render_jake_onepage_tex(profile_for_job(job, profile), job)
        assert ("instagram.com/asha.makes" in letter.cover_note) is shown
        assert ("instagram.com/asha.makes" in cv) is shown


# ---- skills


def test_skills_match_as_whole_words_and_by_their_other_names():
    named = ["Retrieval-Augmented Generation (RAG)", "Model Context Protocol (MCP)"]
    skills = ["Git", "Render", "REST APIs", "Python", *named]
    text = "Digital agency. Render and export films with the rest of the team. RAG and MCP a plus."
    assert _prioritize_skills(skills, text)[:3] == [*named, "Git"]
    assert has_term("deploy on vercel or render", "render") and not has_term("render and export", "render")
    assert "ai" not in skill_terms("AI video generation tools")


def _skill_rows(job: dict) -> list[str]:
    tex = render_jake_onepage_tex(_profile(), job)
    rows = tex.split(r"\section{Technical Skills}")[1].split(r"\section{Experience}")[0]
    return [line.strip() for line in rows.splitlines() if r"\textbf" in line]


def test_creative_cv_leads_with_a_media_line_and_shorter_engineering_lines():
    rows = _skill_rows(CREATIVE_JOB)
    assert rows[0].startswith(r"\textbf{Video, 3D \& Generative Media}{: Blender, ComfyUI")
    assert "Video editing (DaVinci Resolve or CapCut)" in rows[0] and "FFmpeg" not in rows[0]  # skills only
    assert "TF-IDF" not in "".join(rows) and all(row.count(",") <= 4 for row in rows[1:])
    tech = _skill_rows(TECH_JOB)
    assert tech[0].startswith(r"\textbf{Generative AI \& NLP}") and "TF-IDF" in tech[0]


def test_a_job_with_creative_content_but_a_plain_title_is_treated_as_creative():
    with patch("jobpilot.matcher.is_creative_job", return_value=True) as check:
        shaped = profile_for_job({"title": "Associate", "description": "video work"}, _profile())
    check.assert_called_once_with("Associate", "video work")
    assert shaped["projects"][0]["name"] == "Verse Reel Engine"
    again = profile_for_job(CREATIVE_JOB, profile_for_job(CREATIVE_JOB, _profile()))
    assert again["projects"][0]["highlights"].count(AD) == 1  # shaping twice adds nothing


@pytest.mark.parametrize("job", [CREATIVE_JOB, TECH_JOB])
def test_built_cv_is_one_page_with_literal_links(tmp_path: Path, job):
    if not find_lualatex():
        pytest.skip("lualatex is not installed")
    from pypdf import PdfReader

    base = tmp_path / "base.pdf"
    base.write_bytes(b"%PDF-1.4")
    profile = {**_profile(), "links": [*_profile()["links"], "instagram.com/asha_makes"], "phone": "+91-90000-00000"}
    res = build_ats_resume(profile, job, None, tmp_path / "out", base, exclude_terms=["zzzz"])
    assert res != base
    pages = PdfReader(str(res)).pages
    text = pages[0].extract_text()
    assert len(pages) == 1
    for link in _profile()["links"] + ["instagram.com/asha_makes"]:
        assert link in text
