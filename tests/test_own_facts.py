import pytest

from jobpilot.forms import FormAnswerer, ManualRequiredError

ANSWERS = {
    "personal": {"date_of_birth": "17-04-1999"},
    "education": {"tenth_percentage": "71", "twelfth_percentage": "71", "graduation_cgpa": "8.1"},
    "logistics": {"accept_service_agreement_up_to_years": "2"},
}


@pytest.mark.parametrize("question,expected", [
    ("Date Of Birth", "17-04-1999"),
    ("Please specify your percentage in S.S.C (10th Standard).", "71"),
    ("12th percentage", "71"),
    ("What is your graduation CGPA?", "8.1"),
    ("Are you willing to work for 2 years' service agreement?", "Yes"),
    ("Are you fine with one-year commitment with us?", "Yes"),
])
def test_saved_facts_answer(question, expected):
    assert FormAnswerer(answers=ANSWERS, profile={})._own_fact_answer(question, []) == expected


@pytest.mark.parametrize("question", [
    "Are you willing to sign a 3 year service bond?",
    "Do you have an existing service agreement of 1 year?",
    "Graduation percentage",
    "10th and 12th percentage",
    "Post graduation CGPA",
    "Do you agree you have 2 years of experience and commitment to quality?",
    "Are you under any bond? If yes, can you join before 1 year?",
    "Are you fine with a 2+1 years bond?",
    "Are you comfortable with a 1 year bond and a 6 day week?",
    "Are you OK with a 2 year service agreement with a penalty of Rs 2 lakh?",
    "CGPA in your MBA",
    "What is your graduation CGPA out of 4?",
    "What percentage hike do you expect after 12 months?",
    "Father's date of birth",
    "Is your date of birth before 01-01-2000?",
])
def test_unsettled_questions_are_not_answered(question):
    assert FormAnswerer(answers=ANSWERS, profile={})._own_fact_answer(question, []) is None


def test_guard_flags_claims_the_resume_does_not_make():
    from jobpilot.forms import _unsupported

    assert _unsupported("I significantly improved sellers' listings.", {}) == ["significantly"]


def test_years_of_experience_claim_is_flagged():
    from jobpilot.forms import _unsupported

    assert _unsupported("I have 3 years of professional experience in AI.", {})


@pytest.mark.parametrize("label,expected", [
    ("By applying for this position, your data will be processed as per Demoit, Inc.'s .", True),
    ("I consent to the use of my personal data for recruitment marketing purposes", True),
    ("I will require visa sponsorship for employment in the United States", False),
    ("I consent to a background check", False),
    ("I agree to the terms and the 2 year service agreement", False),
    ("I am currently working in this role", False),
    ("I consent to the processing of my personal data and confirm all information is true", False),
    ("I consent to the sale of my personal data to third parties", False),
    ("I consent to a background screening and the privacy policy", False),
    ("Keep my personal data in your talent pool", True),
])
def test_consent_boxes(label, expected):
    from jobpilot.forms import is_consent_box

    assert is_consent_box(label) is expected


def test_years_for_a_tool_on_the_resume():
    f = FormAnswerer(answers={"experience": {"tool_years": "1"}}, profile={"skills": ["Git"]})
    assert f._own_fact_answer("How many years of experience do you have in GIT?", []) == "1"
    assert f._own_fact_answer("How many years of experience do you have in Deep Learning?", []) is None


def test_us_sponsorship_and_dollar_pay():
    f = FormAnswerer(answers={"logistics": {"us_visa_sponsorship_needed": "Yes"}, "compensation": {"expected_usd": "12345"}}, profile={})
    assert f._own_fact_answer("Will you require visa sponsorship to work in the United States?", []) == "Yes"
    assert f._own_fact_answer("Are you legally authorized to work in the US?", []) == "No"
    assert f._own_fact_answer("Expected salary in USD", []) == "12345"


def test_sponsorship_must_be_offered():
    from jobpilot.matcher import offers_visa_sponsorship

    assert offers_visa_sponsorship("Visa sponsorship is available for this role.")
    assert not offers_visa_sponsorship("We are unable to offer visa sponsorship.")
