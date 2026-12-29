"""Unit tests for smart form question mapping, semantic options matching, and grounded free-text answers."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from jobpilot.forms import FormAnswerer, FreeTextAnswer, ManualRequiredError
from jobpilot.gemini_client import GeminiAPIError


BASE_ANSWERS = {
    "personal": {
        "full_name": "Asha Devi Rao",
        "first_name": "Asha Devi",
        "last_name": "Rao",
        "email": "asha.rao@example.com",
        "phone": "+91-90000-00000",
        "city": "Mysuru",
        "state": "Karnataka",
        "country": "India",
        "linkedin_url": "https://linkedin.com/in/asha-devirao",
        "github_url": "https://github.com/asharao",
        "portfolio_url": "https://asha-rao-portfolio.vercel.app",
    },
    "experience": {
        "total_years": "0",
        "relevant_years": "0",
        "python_years": "1",
        "sql_years": "1",
        "is_fresher": "Yes",
    },
    "compensation": {
        "current_ctc_lpa": "0",
        "expected_ctc_lpa": "Negotiable",
    },
    "availability": {
        "notice_period": "Immediate",
        "notice_period_days": "0",
        "available_immediately": "Yes",
        "earliest_start_date": "Immediate",
    },
    "logistics": {
        "willing_to_relocate": "Yes",
        "preferred_locations": "Remote, Bengaluru, Delhi NCR, Hyderabad, Nagpur, Mysuru",
        "work_authorization_india": "Yes",
        "require_visa_sponsorship": "No",
        "comfortable_remote": "Yes",
        "comfortable_hybrid": "Yes",
        "comfortable_onsite": "Yes",
    },
    "education": {
        "highest_degree": "B.S. Physics",
        "graduation_year": "2022",
        "certifications": "Example Academy Applied Data Analysis",
    },
}

BASE_PROFILE = {
    "name": "Asha Devi Rao",
    "location": "Mysuru, Karnataka, India",
    "links": [
        "linkedin.com/in/asha-devirao",
        "github.com/asharao",
        "asha-rao-portfolio.vercel.app",
        "nestaro.vercel.app",
        "github.com/asharao/nestaro",
    ],
    "summary": "AI Engineer with a B.S. in Physics building LLM applications using RAG, LangChain, and LangGraph.",
    "skills": ["Python", "TypeScript", "SQL", "LangChain", "LangGraph", "Retrieval-Augmented Generation (RAG)", "NestJS", "React", "PostgreSQL", "Supabase"],
    "projects": [
        {
            "name": "Nestaro: Recipe Sharing Marketplace Live Product",
            "description": "Pan-India recipe & direct-owner flat marketplace with zero brokerage fees.",
            "tech_stack": ["React", "TypeScript", "NestJS", "PostgreSQL", "Supabase", "Prisma"],
            "highlights": [
                "12-table Prisma/PostgreSQL schema on Supabase with RS256 JWT authentication and Argon2id password hashing.",
                "Built deterministic rule-based recipe matching engine with explainable compatibility scoring.",
            ],
        }
    ],
    "education": [
        {
            "degree": "Bachelor of Science (B.S.) in Physics",
            "institution": "Example State University",
            "year": "Oct 2018 – Oct 2021",
            "details": "Nagpur, India",
        }
    ],
    "certifications": [
        "Applied Data Analysis, Example Academy, Aug 2025 – Jul 2026.",
        "Generative AI for All, 2025.",
    ],
}


def test_maps_location_country_state_education_and_certification_fields() -> None:
    ans = FormAnswerer(BASE_ANSWERS, BASE_PROFILE, gemini=MagicMock())

    assert ans.answer_question("Current Location") == "Mysuru"
    assert ans.answer_question("Country*") == "India"
    assert ans.answer_question("State / Province") == "Karnataka"
    assert ans.answer_question("University / College Name") == "Example State University"
    assert ans.answer_question("Preferred work locations") == "Remote, Bengaluru, Delhi NCR, Hyderabad, Nagpur, Mysuru"
    assert "Example Academy" in ans.answer_question("Relevant certifications")


def test_semantic_multiple_choice_option_matching() -> None:
    ans = FormAnswerer(BASE_ANSWERS, BASE_PROFILE, gemini=MagicMock())

    # Experience ranges for total_years="0"
    assert ans.answer_question("Total years of work experience?", options=["Select", "0 - 1 year", "1 - 3 years"]) == "0 - 1 year"
    assert ans.answer_question("Total experience?", options=["< 1 year", "1-2 years"]) == "< 1 year"
    assert ans.answer_question("Work experience", options=["Fresher (0-1 yrs)", "1-3 yrs"]) == "Fresher (0-1 yrs)"

    # Authorization & sponsorship verbose options
    assert (
        ans.answer_question(
            "Are you legally authorized to work in India?",
            options=["Yes, I am authorized to work", "No"],
        )
        == "Yes, I am authorized to work"
    )
    assert (
        ans.answer_question(
            "Will you require visa sponsorship?",
            options=["Yes, sponsorship required", "No, I do not require sponsorship"],
        )
        == "No, I do not require sponsorship"
    )

    # Notice period semantic equivalents vs genuine mismatch
    assert ans.answer_question("Notice period", options=["Immediate Joiner", "15 days", "30 days"]) == "Immediate Joiner"
    assert ans.answer_question("How soon can you join?", options=["0 days", "15 days", "30 days"]) == "0 days"
    with pytest.raises(ManualRequiredError):
        ans.answer_question("Notice period?", options=["15 days", "30 days", "60 days"])

    # Degree level matching
    assert ans.answer_question("Highest degree completed", options=["High School", "Bachelor's Degree", "Master's Degree"]) == "Bachelor's Degree"


def test_building_learning_project_initiative_and_commitment_fallback_questions() -> None:
    mock_gemini = MagicMock()
    mock_gemini.generate_json.side_effect = GeminiAPIError("503 UNAVAILABLE")
    ans = FormAnswerer(BASE_ANSWERS, BASE_PROFILE, gemini=mock_gemini)

    q_build = ans.answer_question(
        "What are you building or learning right now that no one asked you to?",
        job_context={"title": "Full Stack Engineer", "company": "Sample Labs"},
    )
    assert "Nestaro" in q_build
    assert "LangGraph" in q_build or "Generative AI" in q_build

    q_proj = ans.answer_question(
        "Share links to your GitHub profile and 1-2 projects. For your strongest project, explain the problem, tech stack, and technical challenge.",
        job_context={"title": "Full Stack Developer Intern", "company": "Demopanel"},
    )
    assert "github.com/asharao" in q_proj
    assert "Nestaro" in q_proj
    assert "NestJS" in q_proj

    q_init = ans.answer_question(
        "Tell us about a time you took initiative to solve a difficult problem or learned something quickly to deliver a result.",
        job_context={"title": "AI Engineer", "company": "Demopanel"},
    )
    assert "Nestaro" in q_init

    q_commit = ans.answer_question(
        "What is your earliest available joining date, and can you commit to a full-time, in-office role for 3 months?",
        job_context={"title": "Full Stack Developer Intern", "company": "Demopanel"},
    )
    assert "Immediate" in q_commit

    # Still refuses truly unanswerable / irrelevant personal facts
    with pytest.raises(ManualRequiredError):
        ans.answer_question("What is your passport number?")


def test_gemini_prompt_encourages_synthesis_from_real_profile() -> None:
    mock_gemini = MagicMock()
    mock_gemini.generate_json.return_value = FreeTextAnswer(
        answer="I built Nestaro using React, NestJS, and PostgreSQL. I am now deepening RAG and LangGraph workflows.",
        can_answer_from_profile=True,
        reason="",
    )
    ans = FormAnswerer(BASE_ANSWERS, BASE_PROFILE, gemini=mock_gemini)
    res = ans.answer_question("What are you building or learning right now?")
    assert "Nestaro" in res
    prompt_used = mock_gemini.generate_json.call_args.kwargs["prompt"]
    assert "synthesize" in prompt_used.lower()
