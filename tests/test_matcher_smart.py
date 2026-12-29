"""Unit tests for smart matching rules: Unicode ranges, US-only auth gating, and spam/dedup."""

from __future__ import annotations

from unittest.mock import MagicMock

from jobpilot.matcher import evaluate_job


PROFILE = {
    "name": "Asha Devi Rao",
    "location": "Mysuru, Karnataka, India",
    "skills": ["Python", "SQL", "LangChain", "LangGraph", "Retrieval-Augmented Generation (RAG)", "React", "NestJS"],
}

CFG = {
    "matching": {
        "max_years_experience": 1,
        "min_match_score": 65,
    }
}


def test_heuristic_extracts_unicode_en_dash_experience_and_prefers_seniority_guard() -> None:
    from jobpilot.gemini_client import GeminiAPIError

    mock_gemini = MagicMock()
    mock_gemini.generate_json.side_effect = GeminiAPIError("503")

    d_mid = evaluate_job(
        {
            "title": "AI Engineer",
            "company": "Co",
            "location": "Bengaluru",
            "description": "Experience: 2–5 years building LLM and RAG pipelines with Python.",
        },
        PROFILE,
        gemini=mock_gemini,
        config=CFG,
    )
    assert d_mid.status == "skipped"
    assert d_mid.skip_category == "years_required"
    assert d_mid.years_required == 2.0


def test_skips_us_citizenship_or_us_only_work_auth_requirement_without_gemini() -> None:
    mock_gemini = MagicMock()

    d_us = evaluate_job(
        {
            "title": "AI Engineer",
            "company": "US Defense Startup",
            "location": "Remote",
            "description": "Applicants must be US Citizens or Green Card holders authorized to work in the United States.",
        },
        PROFILE,
        gemini=mock_gemini,
        config=CFG,
    )
    assert d_us.status == "skipped"
    assert d_us.skip_category == "work_authorization"
    mock_gemini.generate_json.assert_not_called()
