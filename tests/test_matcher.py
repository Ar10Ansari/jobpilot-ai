"""Unit tests for jobpilot.matcher."""

from __future__ import annotations

from unittest.mock import MagicMock

from jobpilot.matcher import (
    DEFAULT_EXCLUDE_TITLE_TERMS,
    MatchEvaluation,
    evaluate_job,
    find_excluded_title_term,
    is_senior_title,
)


SAMPLE_PROFILE = {
    "name": "Asha Rani Verma",
    "location": "Jaipur, India",
    "skills": ["Python", "SQL", "LangChain", "LangGraph", "Generative AI", "Retrieval-Augmented Generation (RAG)"],
    "education": [{"degree": "B.S. Computer Science", "institution": "Example State University", "year": "2023"}],
    "experience": [],
}

BASE_CONFIG = {
    "search": {
        "exclude_title_terms": list(DEFAULT_EXCLUDE_TITLE_TERMS),
    },
    "matching": {
        "max_years_experience": 1,
        "min_match_score": 65,
        "senior_title_keywords": ["senior", "sr.", "lead", "staff", "principal", "manager"],
    },
}


def test_is_senior_title_detection() -> None:
    assert is_senior_title("Senior AI Engineer") is True
    assert is_senior_title("Sr. Generative AI Engineer") is True
    assert is_senior_title("Lead LLM Engineer") is True
    assert is_senior_title("Staff AI Developer") is True
    assert is_senior_title("GenAI Engineering Manager") is True

    assert is_senior_title("Junior AI Engineer") is False
    assert is_senior_title("Prompt Engineer - Entry Level") is False
    assert is_senior_title("AI/GenAI Engineer") is False


def test_evaluate_job_skips_senior_title_without_calling_gemini() -> None:
    mock_gemini = MagicMock()
    decision = evaluate_job(
        job={"title": "Senior AI Engineer", "company": "Acme", "location": "Remote", "description": "Python RAG"},
        profile=SAMPLE_PROFILE,
        gemini=mock_gemini,
        config=BASE_CONFIG,
    )
    assert decision.status == "skipped"
    assert decision.skip_category == "senior_title"
    assert "Senior title" in decision.notes
    mock_gemini.generate_json.assert_not_called()


def test_evaluate_job_skips_excluded_role_titles_without_calling_gemini() -> None:
    mock_gemini = MagicMock()
    for bad_title in (
        "Junior Data Analyst",
        "Business Analyst",
        "Data Scientist",
        "BI Developer",
        "Power BI Developer",
        "Data Engineer",
        "Machine Learning Engineer",
        "Computer Vision Engineer",
        "Enterprise Sales Executive",
        "Technical Recruiter",
    ):
        assert find_excluded_title_term(bad_title, DEFAULT_EXCLUDE_TITLE_TERMS) is not None
        decision = evaluate_job(
            job={"title": bad_title, "company": "Acme", "location": "Remote", "description": "Python"},
            profile=SAMPLE_PROFILE,
            gemini=mock_gemini,
            config=BASE_CONFIG,
        )
        assert decision.status == "skipped"
        assert decision.skip_category == "role_not_target"
    mock_gemini.generate_json.assert_not_called()


def test_evaluate_job_skips_above_max_years_experience() -> None:
    mock_gemini = MagicMock()
    mock_gemini.generate_json.return_value = MatchEvaluation(
        score=88,
        years_required=3.0,
        reason="Strong RAG/LLM skill match, but requires 3 years experience.",
        matched_skills=["Python", "LangChain"],
        missing_skills=[],
    )
    decision = evaluate_job(
        job={"title": "LLM Engineer", "company": "Beta", "location": "Bengaluru", "description": "3+ years required"},
        profile=SAMPLE_PROFILE,
        gemini=mock_gemini,
        config=BASE_CONFIG,
    )
    assert decision.status == "skipped"
    assert decision.skip_category == "years_required"
    assert decision.years_required == 3.0
    assert "requires 3 yrs" in decision.notes


def test_evaluate_job_skips_below_min_match_score() -> None:
    mock_gemini = MagicMock()
    mock_gemini.generate_json.return_value = MatchEvaluation(
        score=42,
        years_required=0.0,
        reason="Role focuses on Java and embedded C++.",
        matched_skills=[],
        missing_skills=["Java", "C++"],
    )
    decision = evaluate_job(
        job={"title": "AI Developer", "company": "Gamma", "location": "Nagpur", "description": "Java/C++"},
        profile=SAMPLE_PROFILE,
        gemini=mock_gemini,
        config=BASE_CONFIG,
    )
    assert decision.status == "skipped"
    assert decision.skip_category == "low_score"
    assert decision.score == 42
    assert "match score 42 < min 65" in decision.notes


def test_evaluate_job_queues_good_entry_level_match() -> None:
    mock_gemini = MagicMock()
    mock_gemini.generate_json.return_value = MatchEvaluation(
        score=84,
        years_required=0.5,
        reason="Great match for B.S. CS graduate with Python, RAG, and LangChain skills.",
        matched_skills=["Python", "Generative AI", "LangChain"],
        missing_skills=[],
    )
    decision = evaluate_job(
        job={"title": "Junior GenAI Engineer", "company": "Delta AI", "location": "Remote", "description": "0-1 yr Python GenAI RAG"},
        profile=SAMPLE_PROFILE,
        gemini=mock_gemini,
        config=BASE_CONFIG,
    )
    assert decision.status == "queued"
    assert decision.score == 84
    assert decision.years_required == 0.5
