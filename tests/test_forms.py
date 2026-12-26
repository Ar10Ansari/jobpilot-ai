"""Unit tests for jobpilot.forms."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from jobpilot.forms import FormAnswerer, FreeTextAnswer, ManualRequiredError


SAMPLE_ANSWERS = {
    "personal": {
        "full_name": "Asha Rani Verma",
        "email": "asha.verma@example.com",
        "phone": "FILL_ME",
        "city": "Jaipur",
    },
    "experience": {
        "total_years": "0",
        "python_years": "FILL_ME",
    },
    "compensation": {
        "current_ctc_lpa": "0",
        "expected_ctc_lpa": "FILL_ME",
    },
    "availability": {
        "notice_period": "Immediate",
        "notice_period_days": "0",
    },
    "logistics": {
        "willing_to_relocate": "Yes",
        "work_authorization_india": "Yes",
        "require_visa_sponsorship": "No",
    },
}

SAMPLE_PROFILE = {
    "name": "Asha Rani Verma",
    "location": "Jaipur, India",
    "skills": ["Python", "SQL", "Machine Learning"],
    "education": [{"degree": "B.S. Computer Science", "institution": "University", "year": "2023"}],
}


def test_maps_known_answers_from_yaml() -> None:
    answerer = FormAnswerer(answers=SAMPLE_ANSWERS, profile=SAMPLE_PROFILE, gemini=MagicMock())
    assert answerer.answer_question("How many years of work experience do you have?") == "0"
    assert answerer.answer_question("What is your current CTC?") == "0"
    assert answerer.answer_question("What is your notice period?") == "Immediate"
    assert answerer.answer_question("Are you willing to relocate?", options=["Yes", "No"]) == "Yes"
    assert answerer.answer_question("Will you now or in the future require visa sponsorship?", options=["Yes", "No"]) == "No"


def test_fill_me_raises_manual_required_never_guesses() -> None:
    answerer = FormAnswerer(answers=SAMPLE_ANSWERS, profile=SAMPLE_PROFILE, gemini=MagicMock())
    with pytest.raises(ManualRequiredError) as exc_info:
        answerer.answer_question("What is your expected CTC?")
    assert "FILL_ME" in exc_info.value.reason

    with pytest.raises(ManualRequiredError):
        answerer.answer_question("How many years of Python experience do you have?")

    with pytest.raises(ManualRequiredError):
        answerer.answer_question("Mobile phone number")


def test_unknown_multiple_choice_raises_manual_required_never_guesses() -> None:
    mock_gemini = MagicMock()
    answerer = FormAnswerer(answers=SAMPLE_ANSWERS, profile=SAMPLE_PROFILE, gemini=mock_gemini)
    with pytest.raises(ManualRequiredError) as exc_info:
        answerer.answer_question(
            "Which cloud security clearance tier do you hold?",
            options=["Tier A", "Tier B", "None"],
        )
    assert "Unknown multiple-choice" in exc_info.value.reason
    mock_gemini.generate_json.assert_not_called()


def test_known_mc_with_unmatched_options_raises_manual_required() -> None:
    answerer = FormAnswerer(answers=SAMPLE_ANSWERS, profile=SAMPLE_PROFILE, gemini=MagicMock())
    with pytest.raises(ManualRequiredError):
        answerer.answer_question(
            "Notice period?",
            options=["15 days", "30 days", "60 days"],
        )


def test_free_text_answered_by_gemini_from_profile() -> None:
    mock_gemini = MagicMock()
    mock_gemini.generate_json.return_value = FreeTextAnswer(
        answer="I completed my B.S. in Computer Science in 2023 and built projects using Python and SQL.",
        can_answer_from_profile=True,
        reason="",
    )
    answerer = FormAnswerer(answers=SAMPLE_ANSWERS, profile=SAMPLE_PROFILE, gemini=mock_gemini)
    ans = answerer.answer_question("Why are you interested in this AI Engineer role?")
    assert "Computer Science" in ans
    mock_gemini.generate_json.assert_called_once()


def test_free_text_unanswerable_raises_manual_required() -> None:
    mock_gemini = MagicMock()
    mock_gemini.generate_json.return_value = FreeTextAnswer(
        answer="",
        can_answer_from_profile=False,
        reason="Candidate profile does not specify Kaggle rank.",
    )
    answerer = FormAnswerer(answers=SAMPLE_ANSWERS, profile=SAMPLE_PROFILE, gemini=mock_gemini)
    with pytest.raises(ManualRequiredError) as exc_info:
        answerer.answer_question("What is your Kaggle Grandmaster rank?")
    assert "Kaggle" in exc_info.value.reason


def test_negotiable_expected_ctc_free_text_vs_numeric_manual() -> None:
    answers = {
        **SAMPLE_ANSWERS,
        "compensation": {"current_ctc_lpa": "0", "expected_ctc_lpa": "Negotiable", "expected_ctc_inr": "Negotiable"},
    }
    answerer = FormAnswerer(answers=answers, profile=SAMPLE_PROFILE, gemini=MagicMock())

    # Free-text expected CTC returns Negotiable
    assert answerer.answer_question("What is your expected CTC?") == "Negotiable"

    # Numeric HTML input or numeric prompt raises manual with exact reason
    with pytest.raises(ManualRequiredError) as exc_num:
        answerer.answer_question("Expected CTC", numeric_only=True)
    assert exc_num.value.reason == "numeric expected CTC required"

    with pytest.raises(ManualRequiredError) as exc_prompt:
        answerer.answer_question("What is your expected CTC in LPA (numeric only)?")
    assert exc_prompt.value.reason == "numeric expected CTC required"


def test_earliest_availability_and_gemini_api_error_fallback() -> None:
    from jobpilot.gemini_client import GeminiAPIError

    answers = {
        **SAMPLE_ANSWERS,
        "availability": {**SAMPLE_ANSWERS["availability"], "earliest_start_date": "Immediate"},
    }
    mock_gemini = MagicMock()
    mock_gemini.generate_json.side_effect = GeminiAPIError("503 UNAVAILABLE")
    answerer = FormAnswerer(answers=answers, profile=SAMPLE_PROFILE, gemini=mock_gemini)

    assert answerer.answer_question("When is your earliest avaiablity to start in a full-time role?") == "Immediate"
    fallback = answerer.answer_question("What excites you about our mission?", job_context={"company": "Acme", "title": "AI Engineer"})
    assert "Asha Rani Verma" in fallback or "Python" in fallback
    with pytest.raises(ManualRequiredError):
        answerer.answer_question("What is your favorite color?")
