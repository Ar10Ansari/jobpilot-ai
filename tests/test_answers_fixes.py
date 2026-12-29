"""Form answers: experience by kind of work, exact word matching, pay sums, unreadable questions, no AI by accident.

The person (Asha Devi Rao), her figures and the job postings are invented.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
from jobpilot.forms import (
    FormAnswerer,
    ManualRequiredError,
    is_placeholder_question,
    map_question_to_yaml_key,
    save_manual_answer,
    should_tick_checkbox,
)
from jobpilot.self_trainer import ask_user_if_interactive, run_interactive_training, save_learned_answer

ANSWERS = {
    "personal": {
        "full_name": "Asha Devi Rao",
        "email": "asha.rao@example.com",
        "phone": "+91-90000-00000",
        "city": "Mysuru",
        "state": "Karnataka",
        "country": "India",
        "linkedin_url": "https://linkedin.com/in/asha-devirao",
        "github_url": "https://github.com/asharao",
        "portfolio_url": "https://asharao.example.com",
    },
    "experience": {
        "full_time_years": "0",
        "freelance_years": "2",
        "total_years": "0",
        "relevant_years": "0",
        "python_years": 1,
        "sql_years": 1,
        "ml_years": 1,
        "tool_years": "1",
        "is_fresher": "Yes",
    },
    "compensation": {
        "current_ctc_lpa": "0",
        "current_ctc_inr": "0",
        "expected_ctc_lpa": "9",
        "expected_ctc_inr": "900000",
        "expected_usd": "60000",
    },
    "education": {"highest_degree": "B.S. Physics", "graduation_year": "2022"},
}
PROFILE = {
    "name": "Asha Devi Rao",
    "location": "Mysuru, Karnataka, India",
    "skills": ["Python", "SQL", "Machine Learning", "Deep Learning", "Git"],
    "education": [{"degree": "Bachelor of Science (B.S.) in Physics", "institution": "Test University", "year": "2022"}],
}
CREATIVE = {"title": "AI Video Generator", "description": "Make short films with Runway, Kling and ComfyUI."}
TECH = {"title": "Python Backend Developer", "description": "Build REST APIs with FastAPI and PostgreSQL."}
MIXED = {"title": "Associate", "description": "Write Python services and sometimes edit a video."}
BOTH = "0 years full-time, about 2 years freelance"


def _answerer(**sections) -> FormAnswerer:
    merged = {k: dict(v) for k, v in ANSWERS.items()}
    for section, values in sections.items():
        merged[section] = {**merged.get(section, {}), **values}
    return FormAnswerer(merged, PROFILE, exclude_terms=[])


@pytest.fixture(autouse=True)
def _no_client():
    """Building any AI client in these tests is itself a failure."""
    with patch("jobpilot.forms.GeminiClient", side_effect=AssertionError("an AI client was built")):
        yield


def _stops(answerer: FormAnswerer, question: str, options=None, **kw) -> ManualRequiredError:
    with pytest.raises(ManualRequiredError) as info:
        answerer.answer_question(question, options=options, **kw)
    assert not answerer.can_answer(question, options, kw.get("job_context"))
    return info.value


# ---- experience by kind of work


@pytest.mark.parametrize("job, years, band", [(CREATIVE, "2", "1-3 years"), (TECH, "0", "0-1"), (MIXED, "0", "0-1"), (None, "0", "0-1")])
def test_general_experience_depends_on_the_job(job, years, band):
    fa = _answerer()
    assert fa.answer_question("How many years of experience do you have?", job_context=job) == years
    assert fa.answer_question("Total experience", job_context=job, numeric_only=True) == years
    assert fa.answer_question("Relevant experience", options=["0-1", "1-3 years", "3-5 years", "5+ years"], job_context=job) == band
    assert fa.answer_question("What is your total experience?", job_context=job) == BOTH
    assert fa.answer_question("Experience*", job_context=job) == BOTH


@pytest.mark.parametrize("job", [CREATIVE, TECH, MIXED])
@pytest.mark.parametrize(
    "question",
    [
        "How many years of full-time experience do you have?",
        "Please select your total years of professional experience:",
        "Years of corporate experience",
        "Total formal work experience (in years)",
        "How many years of experience do you have, excluding freelance work?",
    ],
)
def test_full_time_questions_get_the_full_time_figure_for_every_job(question, job):
    assert _answerer().answer_question(question, job_context=job) == "0"
    assert _answerer().answer_question(question, options=["Fresher", "1-3 years"], job_context=job) == "Fresher"


@pytest.mark.parametrize("question", ["Years of freelance experience", "How many years have you been self-employed?", "Contract experience (years)"])
def test_freelance_questions_get_the_freelance_figure(question):
    assert _answerer().answer_question(question, job_context=TECH) == "2"


@pytest.mark.parametrize("job", [CREATIVE, TECH])
@pytest.mark.parametrize(
    "question",
    [
        "How many years of experience do you have? Do not include freelance work.",
        "Total years of experience (do not include freelance)",
        "Total years of experience (don't count freelance)",
        "Do not consider freelance work. How many years of experience do you have?",
        "Years of experience, not counting any freelance work",
    ],
)
def test_freelance_years_stay_out_where_the_form_says_so(question, job):
    assert _answerer().answer_question(question, job_context=job) == "0"


@pytest.mark.parametrize(
    "question",
    ["Total years of experience (do not exclude freelance)",
     "Total years of experience (not only full-time or including freelance)"],
)
def test_an_unclear_no_about_freelance_years_stops(question):
    _stops(_answerer(), question)


def test_freelance_years_are_still_added_when_asked_for():
    assert _answerer().answer_question("Total years of experience, including freelance") == "2"


def test_field_names_are_read_like_labels():
    fa = _answerer()
    assert fa.answer_question("years_of_experience", job_context=CREATIVE) == "2"
    assert fa.answer_question("totalExperience", job_context=CREATIVE) == BOTH


def test_yes_no_experience_questions():
    fa = _answerer()
    assert fa.answer_question("Do you have freelance experience?", options=["Yes", "No"]) == "Yes"
    assert fa.answer_question("Do you have any full-time experience?", options=["Yes", "No"]) == "No"
    _stops(fa, "Do you have work experience?", ["Yes", "No"])
    _stops(fa, "Do you have 3+ years of freelance experience?", ["Yes", "No"])


def test_months_are_worked_out_from_the_years():
    fa = _answerer()
    assert fa.answer_question("How many months of freelance experience do you have?") == "24"
    assert fa.answer_question("Please select your total additional months of experience:", options=["0", "1", "6"], job_context=CREATIVE) == "0"
    assert fa.answer_question("Freelance experience", options=["0-6 months", "6-12 months", "1-3 years"]) == "1-3 years"


@pytest.mark.parametrize(
    "options, expected",
    [
        (["Less than 1 year", "1 - 2 years", "2 - 4 years"], "1 - 2 years"),  # where two ranges touch, claim the lower
        (["Less than 2 years", "2+ years"], "2+ years"),
        (["0–1", "More than 1 year"], "More than 1 year"),
        (["Up to 2 years", "Above 2 years"], "Up to 2 years"),
    ],
)
def test_option_ranges(options, expected):
    assert _answerer().answer_question("Years of freelance experience", options=options) == expected
    _stops(_answerer(), "Years of freelance experience", ["5-7 years", "8+ years"])


def test_older_answers_file_without_the_two_figures_keeps_working():
    fa = FormAnswerer({"experience": {"total_years": "0", "relevant_years": "0"}}, PROFILE, exclude_terms=[])
    assert fa.answer_question("How many years of work experience do you have?", job_context=CREATIVE) == "0"
    assert fa.answer_question("Total experience", job_context=CREATIVE) == "0"
    assert fa.answer_question("Years of full-time experience") == "0"
    _stops(fa, "Years of freelance experience")


def test_skill_years_stay_as_saved():
    fa = _answerer()
    for skill in ("Python", "SQL", "Machine Learning", "Git"):
        assert fa.answer_question(f"How many years of experience do you have in {skill}?", job_context=CREATIVE) == "1"
    fa = _answerer(experience={"ml_years": 3})
    assert fa.answer_question("How many years of experience do you have in Machine Learning?") == "3"
    assert fa.answer_question("How many years of work experience do you have with Machine Learning?", options=["0-1", "2-4"]) == "2-4"
    assert fa.answer_question("Are you a fresher?", options=["Yes", "No"]) == "Yes"


def test_unsaved_skill_years_stop():
    fa = _answerer()
    _stops(fa, "How many years of experience do you have in Deep Learning?")
    _stops(fa, "How many years of Machine Learning and Deep Learning experience do you have?")
    _stops(fa, "How many years of experience do you have in video editing?", job_context=CREATIVE)
    saved = _answerer(experience={"deep_learning_years": "1"})
    assert saved.answer_question("How many years of experience do you have in Deep Learning?") == "1"


# ---- your present job


@pytest.mark.parametrize(
    "question",
    ["Are you currently employed?", "Current Job Title", "I am currently working in this role", "Who is your current employer?", "Current role",
     "Describe your current role", "Employment status"],
)
def test_present_job_is_never_guessed_or_sent_to_ai(question):
    model = MagicMock()
    fa = FormAnswerer(ANSWERS, PROFILE, gemini=model, exclude_terms=[])
    _stops(fa, question)
    _stops(fa, question, ["Yes", "No"])
    model.generate_json.assert_not_called()


def test_present_job_uses_what_you_saved():
    fa = _answerer(experience={"current_title": "Freelance Artist", "currently_employed": "No"})
    assert fa.answer_question("Current Job Title") == "Freelance Artist"
    assert fa.answer_question("Are you currently employed?", options=["Yes", "No"]) == "No"


EMPLOYMENT = {
    "employment_status": "Freelancing / self-employed",
    "current_title": "Freelance Illustrator",
    "current_employer": "Self-employed",
    "currently_employed": "No",
    "current_since": "Mar 2023",
}
FREELANCE_ENTRY = {"role": "Freelance Illustrator", "company": "Self-employed", "duration": "Mar 2023 - Present"}
YES_NO = ["Yes", "No"]


def _freelancer(entries=(FREELANCE_ENTRY,), **experience) -> FormAnswerer:
    """An answerer with the employment answers saved, and an AI that must not be asked."""
    answers = {**ANSWERS, "experience": {**ANSWERS["experience"], **EMPLOYMENT, **experience}}
    model = MagicMock()
    model.generate_json.side_effect = AssertionError("the AI was asked about your present job")
    return FormAnswerer(answers, {**PROFILE, "experience": list(entries)}, gemini=model, exclude_terms=[])


@pytest.mark.parametrize(
    "question",
    ["Employment status", "What is your current employment status?*", "employment_status",
     "Are you currently employed?"],
)
@pytest.mark.parametrize(
    "options, expected",
    [
        (["Employed", "Self-employed", "Unemployed"], "Self-employed"),
        (["Employed full-time", "Freelancer", "Student"], "Freelancer"),
        (["Yes, full-time", "Yes, freelancing", "No"], "Yes, freelancing"),
        (["Unemployed", "Previously self-employed", "Freelance / Contract"], "Freelance / Contract"),
        (YES_NO, "No"),
        (["Yes", "No", "Prefer not to say"], "No"),
        (None, "Freelancing / self-employed"),
    ],
)
def test_employment_status(question, options, expected):
    assert _freelancer().answer_question(question, options=options) == expected


@pytest.mark.parametrize(
    "options",
    [
        ["Employed", "Unemployed", "Student"],
        ["Employed (not freelance)", "Unemployed"],
        ["Self-employed full-time", "Self-employed part-time"],
        ["Yes, full-time", "No, I am a student"],
    ],
)
def test_a_status_list_without_your_status_stops(options):
    _stops(_freelancer(), "Employment status", options)
    _stops(_freelancer(), "Are you currently employed?", options)


@pytest.mark.parametrize(
    "question",
    [
        "Are you currently employed full-time?",
        "Are you currently working?",
        "Are you currently working for a company?",
        "Are you currently working with any organization?",
        "Do you currently have an employer?",
        "Do you have a current employer?",
        "Do you currently have a full-time job?",
        "Are you presently in full-time employment?",
        "Do you currently work full-time?",
        "Are you a full-time employee?",
        "Currently employed (Yes/No)",
        "Are you currently employed? If yes, please explain",
    ],
)
def test_yes_no_about_being_employed(question):
    assert _freelancer().answer_question(question, options=YES_NO) == "No"
    assert _freelancer(currently_employed="Yes").answer_question(question, options=YES_NO) == "Yes"


def test_a_text_box_that_asks_for_yes_or_no_gets_it():
    assert _freelancer().answer_question("Are you currently employed? (Yes/No)") == "No"
    with pytest.raises(ManualRequiredError):
        _freelancer().answer_question("Employment status", numeric_only=True)


def test_freelancing_itself_is_a_yes():
    for question in ("Are you self-employed?", "Are you currently working as a freelancer?"):
        assert _freelancer().answer_question(question, options=YES_NO) == "Yes"
        _stops(_freelancer(employment_status="Studying"), question, YES_NO)
    _stops(_freelancer(), "Are you employed or self-employed?", YES_NO)


@pytest.mark.parametrize(
    "question",
    [
        "Are you currently employed? If not, please explain",
        "Please explain your current employment status",
        "Employment status - comments",
        "If you are not currently employed, please explain:",
    ],
)
def test_the_comment_box_of_the_employment_question(question):
    assert _freelancer().answer_question(question) == "Freelancing / self-employed"


@pytest.mark.parametrize(
    "question",
    [
        "Are you currently employed by a competitor?",
        "Are you currently employed by our company?",
        "Have you ever been employed by a competitor?",
        "Is any relative of yours employed by us?",
        "Are you an employee of our company?",
        "Are you currently working for us?",
        "Are you currently employed in the insurance industry?",
        "Are you currently employed part-time?",
        "Are you currently unemployed?",
        "Are you not currently employed?",
        "Employment status of your spouse",
        "May we contact your current employer?",
        "Current employer's phone number",
        "Current employer and previous employer",
        "What is your current title and company?",
        "Does your current role include managing people?",
        "Are you still working at your current company?",
        "Reason for leaving your current company",
        "I am currently employed at this company",
        "I currently work here",
        "Do you work for a competitor?",
        "Do any of your relatives work for our company?",
        "Current or previous employer",
        "How many years have you been in your current role?",
    ],
)
def test_a_condition_on_the_present_job_stops(question):
    _stops(_freelancer(), question)
    _stops(_freelancer(), question, YES_NO)


@pytest.mark.parametrize(
    "question",
    ["Current Job Title", "What is your current role?", "currentTitle", "Present designation (if any)",
     "Current or most recent job title"],
)
def test_current_title(question):
    fa = _freelancer()
    assert fa.answer_question(question) == "Freelance Illustrator"
    assert fa.answer_question(question, options=["Illustrator", "freelance illustrator "]) == "freelance illustrator"
    _stops(fa, question, ["Illustrator", "Senior Freelance Illustrator", "Other"])


@pytest.mark.parametrize(
    "question",
    ["Current employer", "Who is your current employer?", "Current Company Name*",
     "current_company", "Who do you currently work for?", "Current/Last organisation"],
)
def test_current_employer(question):
    assert _freelancer().answer_question(question) == "Self-employed"
    assert _freelancer().answer_question(question, options=["Self Employed", "Nestaro"]) == "Self Employed"
    _stops(_freelancer(), question, ["Nestaro", "Other"])


def test_the_start_of_the_present_job_is_not_the_day_you_can_join():
    fa = _freelancer()
    fa.answers["availability"] = {"earliest_start_date": "Immediate", "notice_period": "Immediate"}
    assert fa.answer_question("Start date of your current role") == "Mar 2023"
    assert fa.answer_question("What is your earliest start date?") == "Immediate"
    assert fa.answer_question("Notice period at your current company") == "Immediate"
    assert fa.answer_question("Current CTC at your present company") == "0"


def test_currently_working_in_this_role_is_about_the_freelance_entry():
    label = "I am currently working in this role"
    fa = _freelancer()
    assert fa.answer_question(label) == "Yes"
    assert fa.answer_question(label, options=YES_NO) == "Yes"
    assert should_tick_checkbox(label, False, fa) is True
    past = {"role": "Clerk", "company": "Nestaro", "duration": "2021 - 2022"}
    for entries in ((), (FREELANCE_ENTRY, past), (past,)):
        _stops(_freelancer(entries), label)
        with pytest.raises(ManualRequiredError):
            should_tick_checkbox(label, False, _freelancer(entries))


def test_a_question_that_only_sounds_like_the_present_job_is_left_to_the_others():
    for question in ("What are you currently working on?", "Are you willing to work full-time?", "Employment type"):
        assert map_question_to_yaml_key(question) not in [("experience", k) for k in EMPLOYMENT]


def test_an_answer_about_employment_is_saved_where_it_belongs():
    answers: dict = {}
    save_manual_answer(answers, "Employment status", "Studying")
    save_manual_answer(answers, "Are you currently employed?", "No")
    save_manual_answer(answers, "Current employer", "Nestaro")
    saved = {"employment_status": "Studying", "currently_employed": "No", "current_employer": "Nestaro"}
    assert answers == {"experience": saved}
    odd: dict = {}
    save_manual_answer(odd, "Employment status", "Yes")
    save_manual_answer(odd, "Are you currently employed?", "Freelancing")
    assert "experience" not in odd and len(odd["custom_questions"]) == 2


# ---- word matching


@pytest.mark.parametrize(
    "question, key",
    [
        ("State", "state"), ("State*", "state"), ("State / Province", "state"), ("Which state do you live in?", "state"),
        ("Home state", "state"), ("Email", "email"), ("Email address *", "email"), ("Work email * Phone (optional)", "email"),
        ("Mobile Number", "phone"), ("Can you share your phone number?", "phone"), ("GitHub", "github_url"),
        ("Phone number (are you on WhatsApp?)", "phone"),
        ("GitHub profile URL", "github_url"), ("Portfolio / Website", "portfolio_url"), ("Current city, State", "city"),
    ],
)
def test_contact_and_place_fields_still_match(question, key):
    assert map_question_to_yaml_key(question) == ("personal", key)


@pytest.mark.parametrize(
    "question",
    [
        "Please state your gender",
        "How many years of mobile development experience?",
        "Do you have experience with GitHub Actions?",
        "Can you do vibe coding using AI tools for website development?",
        "Email marketing experience",
        "What state of the art models have you used?",
    ],
)
def test_loose_words_do_not_give_contact_details(question):
    mapped = map_question_to_yaml_key(question)
    assert mapped is None or mapped[0] != "personal"
    _stops(FormAnswerer(ANSWERS, {**PROFILE, "skills": ["Python"]}, exclude_terms=[]), question)


@pytest.mark.parametrize(
    "question",
    [
        "Which city are you willing to relocate to?", "Which state are you willing to work in?",
        "Which city would you like to work in?",
        "Preferred state", "Preferred city", "Which country would you prefer to work in?",
        "Are you willing to relocate to another city?",
    ],
)
def test_your_home_is_never_given_as_the_place_you_want(question):
    model = MagicMock()
    _stops(FormAnswerer(ANSWERS, PROFILE, gemini=model, exclude_terms=[]), question)
    model.generate_json.assert_not_called()


def test_the_places_you_want_come_from_what_you_saved():
    fa = _answerer(logistics={"preferred_locations": "Goa, Kochi", "willing_to_relocate": "Yes"})
    assert fa.answer_question("Which city are you willing to relocate to?") == "Goa, Kochi"
    assert fa.answer_question("Are you willing to relocate to another city?", options=["Yes", "No"]) == "Yes"
    assert fa.answer_question("Current city (are you willing to relocate?)") == "Mysuru"
    _stops(fa, "Which state are you willing to work in?")
    _stops(fa, "Are you willing to relocate to another country?", ["Yes", "No"])


def test_gender_comes_only_from_your_saved_answer():
    model = MagicMock()
    fa = FormAnswerer(ANSWERS, PROFILE, gemini=model, exclude_terms=[])
    _stops(fa, "Please state your gender:")
    _stops(fa, "Please state your gender:", ["Female", "Male"])
    model.generate_json.assert_not_called()
    fa = _answerer(custom_questions={"Gender": "Female"})
    assert fa.answer_question("Please state your gender:", options=["Female", "Male"]) == "Female"


def test_your_saved_answer_beats_the_word_map():
    fa = _answerer(custom_questions={"Which state will you work from?": "Goa", "Expected CTC": "10"})
    assert fa.answer_question("Which state will you work from?") == "Goa"
    assert fa.answer_question("Expected CTC") == "10"
    assert _stops(fa, "Which state will you work from?", ["Kerala", "Delhi"]).options == ["Kerala", "Delhi"]


# ---- pay


@pytest.mark.parametrize(
    "question, expected",
    [
        ("Please state your current CTC", "0"),
        ("Please state your expected CTC", "9"),
        ("What is your expected CTC (in LPA)?", "9"),
        ("Please enter your expected ctc in INR", "900000"),
        ("What is your expected salary per month?", "75000"),
        ("Expected monthly salary in INR", "75000"),
        ("Expected monthly salary (in lakhs)", "0.75"),
        ("Current monthly salary", "0"),
        ("What are your salary expectations?", "9"),
        ("Expected yearly salary", "900000"),
        ("Expected salary in USD", "60000"),
        ("Expected salary in USD per month", "5000"),
    ],
)
def test_pay_in_the_period_and_unit_asked(question, expected):
    assert _answerer().answer_question(question) == expected


@pytest.mark.parametrize(
    "question",
    [
        "Expected salary in EUR", "Expected salary in £", "Current salary in USD", "Expected hourly pay", "Expected in-hand salary per month",
        "Expected salary per hour in USD", "Current and expected CTC", "Is your expected salary negotiable?",
    ],
)
def test_pay_that_needs_more_than_a_plain_sum_stops(question):
    _stops(_answerer(), question)


def test_pay_options():
    fa = _answerer()
    assert fa.answer_question("Expected salary per month", options=["Below 50,000", "50,000 - 80,000", "Above 80,000"]) == "50,000 - 80,000"
    assert fa.answer_question("Expected CTC", options=["5,00,000 - 8,00,000", "8,00,000 - 12,00,000"]) == "8,00,000 - 12,00,000"
    assert fa.answer_question("Expected CTC in INR", options=["3 - 6 LPA", "6 - 10 LPA"]) == "6 - 10 LPA"
    _stops(fa, "Expected salary per month", ["10,000 - 20,000", "20,000 - 30,000"])


def test_only_the_lakh_figure_saved_still_gives_rupees():
    fa = _answerer(compensation={"expected_ctc_inr": "FILL_ME"})
    assert fa.answer_question("Expected CTC in INR") == "900000"
    ranged = _answerer(compensation={"expected_ctc_inr": "FILL_ME", "expected_ctc_lpa": "6 - 9 LPA"})
    assert ranged.answer_question("Expected CTC") == "6 - 9 LPA"
    _stops(ranged, "Expected salary per month")


# ---- degree


@pytest.mark.parametrize(
    "question, answer",
    [
        ("Do you have a Bachelor's degree?", "Yes"),
        ("Have you completed the following level of education: Bachelor's Degree?", "Yes"),
        ("Do you have a Bachelor’s degree in Physics or a related field?", "Yes"),
        ("Do you hold a bachelors degree or higher?", "Yes"),
        ("Do you have a Bachelor's degree in Mechanical Engineering?", None),
        ("Do you have a Bachelor's degree with 80% marks?", None),
        ("Do you have a Bachelor's and a Master's degree?", None),
        ("Do you have a Master's degree?", None),
        ("Do you have a Bachelor's degree in Mathematics, Physics, or a related field?", "Yes"),
        ("Do you have a Bachelor's degree in Physics (or equivalent)?", "Yes"),
        ("Do you have a bachelor's degree in Physics or IT with at least 5 years of Java experience?", None),
        ("Do you have a Bachelor's degree in Physics or related field and 3+ years of experience?", None),
        ("Do you have a Bachelor's degree in Physics, with 70% or more throughout?", None),
        ("Do you have a Bachelor's degree in Physics or a related field from a Tier 1 college?", None),
        ("Do you have a Bachelor's degree in Physics, first class?", None),
        ("Do you have a Bachelor's degree in Physics and Mathematics?", None),
    ],
)
def test_bachelors_degree(question, answer):
    if answer:
        assert _answerer().answer_question(question, options=["Yes", "No"]) == answer
    else:
        _stops(_answerer(), question, ["Yes", "No"])


def test_unfinished_degree_is_not_a_yes():
    fa = FormAnswerer({}, {"education": [{"degree": "Bachelor of Science", "year": "2031"}]}, exclude_terms=[])
    _stops(fa, "Do you have a Bachelor's degree?", ["Yes", "No"])


# ---- unreadable questions, no AI, options on the error


@pytest.mark.parametrize(
    "label",
    ["Enter text ...", "Enter text here", "Type your response", "type here", "Write here...", "Assessment question", "Additional question",
     "Your answer", "Additional info", "", "  *  "],
)
def test_placeholders_are_never_questions(label):
    model = MagicMock()
    fa = FormAnswerer({**ANSWERS, "custom_questions": {label or "x": "stale"}}, PROFILE, gemini=model, exclude_terms=[])
    assert is_placeholder_question(label)
    assert "could not be read" in _stops(fa, label).reason
    _stops(fa, label, ["Yes", "No"])
    model.generate_json.assert_not_called()


@pytest.mark.parametrize("label", ["Resume headline", "Enter your email", "Question about your degree", "What broke", "Gender"])
def test_real_labels_are_not_placeholders(label):
    assert not is_placeholder_question(label)


def test_no_client_means_no_ai():
    fa = _answerer()
    assert "AI is not in use" in _stops(fa, "Why do you want to join us?").reason
    _stops(fa, "Which editor do you like?", ["Vim", "Emacs"])


def test_can_answer_never_calls_ai_and_leaves_no_trace():
    model = MagicMock()
    fa = FormAnswerer(ANSWERS, PROFILE, gemini=model, exclude_terms=[])
    fa.begin_job("defer")
    assert fa.can_answer("Expected CTC")
    assert fa.can_answer("Total experience", ["0-1", "1-3"], CREATIVE)
    assert not fa.can_answer("Total experience", ["5-7", "8+"], CREATIVE)
    assert not fa.can_answer("Why do you want to join us?")
    assert not fa.can_answer("Which editor do you like?", ["Vim", "Emacs"])
    model.generate_json.assert_not_called()
    assert fa.ai_deferred == [] and fa.ai_answers == []


def test_error_carries_the_options():
    assert _stops(_answerer(), "Notice period", ["15 days", "30 days "]).options == ["15 days", "30 days"]
    assert ManualRequiredError("q", "why").options == []


# ---- saving an answer


def test_saving_an_answer_never_overwrites_another_fact():
    answers = {k: dict(v) for k, v in ANSWERS.items()}
    save_manual_answer(answers, "Expected salary in EUR", "20000")
    save_manual_answer(answers, "How many years of full-time experience do you have?", "1")
    assert answers["compensation"] == ANSWERS["compensation"] and answers["experience"] == ANSWERS["experience"]
    fa = FormAnswerer(answers, PROFILE, exclude_terms=[])
    assert fa.answer_question("Expected salary in EUR") == "20000"
    assert fa.answer_question("How many years of full-time experience do you have?") == "1"
    empty: dict = {}
    save_manual_answer(empty, "Do you have freelance experience?", "Yes")
    save_manual_answer(empty, "Current Job Title", "Freelance Artist")
    assert empty["experience"] == {"current_title": "Freelance Artist"}
    assert FormAnswerer(empty, {}, exclude_terms=[]).answer_question("Do you have freelance experience?") == "Yes"


def test_a_placeholder_is_never_learned(tmp_path, monkeypatch):
    path = tmp_path / "answers.yaml"
    fa = _answerer()
    for label in ("Enter text ...", "Your answer", "Question 2", "  *  "):
        assert save_learned_answer(path, label, "Yes", form_answerer=fa) == ""
    assert not path.exists() and "custom_questions" not in fa.answers
    monkeypatch.setattr("sys.stdin", MagicMock(isatty=lambda: True))
    monkeypatch.setattr("builtins.input", MagicMock(side_effect=AssertionError("asked about a placeholder")))
    assert ask_user_if_interactive("Type your response", path) is None
    assert save_learned_answer(path, "Preferred editor", "Vim") == "Vim"


def test_an_unseen_agreement_waits_for_your_yes_on_an_approved_application():
    """Terms you never saw stop the form; the data-use consent you gave a standing yes to does not."""
    from jobpilot.engine import _EngineAnswerer

    answerer = _EngineAnswerer({"logistics": {"tick_data_and_recruitment_consent": "yes"}}, {}, None)
    answerer.begin_job("defer", {})
    answerer.approved_only = True
    assert should_tick_checkbox("I consent to the processing of my personal data", True, answerer)
    answerer.answers = {}
    with pytest.raises(ManualRequiredError):
        should_tick_checkbox("I agree to the terms and conditions", True, answerer)
    answerer.approved_answers = {"i agree to the terms and conditions": "Yes"}
    assert should_tick_checkbox("I agree to the terms and conditions", True, answerer)


def test_the_check_before_submit_never_reaches_a_prompt():
    from jobpilot.forms import _plain

    job = {"title": "AI Engineer", "_before_submit": lambda: [], "_cv_sent": {"file": "C:/x/cv.pdf"}, "_naukri_apply_clicked": True}
    assert _plain(job) == {"title": "AI Engineer"}
    assert _plain(None) == {}


# ---- the whole question must be understood

FULL_ANSWERS = {
    "personal": {**ANSWERS["personal"], "first_name": "Asha Devi", "last_name": "Rao", "country_code": "+91", "date_of_birth": "17-04-1999"},
    "experience": {**ANSWERS["experience"], **EMPLOYMENT},
    "compensation": ANSWERS["compensation"],
    "availability": {
        "notice_period": "Immediate", "notice_period_days": "0", "serving_notice_period": "No",
        "available_immediately": "Yes", "earliest_start_date": "Immediate",
    },
    "logistics": {
        "us_visa_sponsorship_needed": "Yes", "accept_service_agreement_up_to_years": "2", "willing_to_relocate": "Yes",
        "preferred_locations": "Remote, Bengaluru, Delhi NCR, Hyderabad, Nagpur, Mysuru", "work_authorization_india": "Yes",
        "require_visa_sponsorship": "No", "comfortable_remote": "Yes", "comfortable_hybrid": "Yes", "comfortable_onsite": "Yes",
    },
    "education": {
        **ANSWERS["education"], "tenth_percentage": "71", "twelfth_percentage": "76", "graduation_cgpa": "8.1",
        "branch_of_study": "Physics", "certifications": "Cert A",
    },
}
THIS_JOB = {"title": "Python Developer", "company": "Nestaro", "platform": "linkedin"}


def _approved_run() -> FormAnswerer:
    """An answerer as on an application you approved: what a rule gives here is sent unseen."""
    from jobpilot.engine import _EngineAnswerer

    fa = _EngineAnswerer(FULL_ANSWERS, {**PROFILE, "experience": [FREELANCE_ENTRY]}, None, exclude_terms=[])
    fa.begin_approved({})
    return fa


UNDERSTOOD = {
    "Freelance Illustrator": [
        "Most recent job title",
    ],
    "Asha Devi": [
        "First Name*", "Legal first name",
    ],
    "Rao": [
        "Last name",
    ],
    "Asha Devi Rao": [
        "Your name", "Full Name (required)", "What is your full name?",
    ],
    "asha.rao@example.com": [
        "Email Address", "Email ID", "Please enter your email address", "Confirm your email",
    ],
    "+91-90000-00000": [
        "Phone", "Mobile Number *", "Mobile phone number", "WhatsApp number", "What is your phone number?",
        "Contact number",
    ],
    "+91": [
        "Phone country code",
    ],
    "9000000000": [
        "10 digit mobile number",
    ],
    "https://linkedin.com/in/asha-devirao": [
        "LinkedIn Profile", "LinkedIn URL", "LinkedIn profile link", "Link to your LinkedIn profile",
        "Please share your LinkedIn profile URL",
    ],
    "https://github.com/asharao": [
        "GitHub Profile", "GitHub / Portfolio URL", "Github link",
    ],
    "https://asharao.example.com": [
        "Portfolio", "Portfolio URL", "Personal website", "Website", "Your portfolio link",
    ],
    "Mysuru": [
        "City", "Current city", "Current location", "What is your current location?",
        "Where are you currently located?", "Where are you based?", "Location (City)",
        "Which city do you currently live in?", "In which city do you live?",
    ],
    "India": [
        "Country of residence", "Country",
    ],
    "Karnataka": [
        "State", "State name",
    ],
    "Remote, Bengaluru, Delhi NCR, Hyderabad, Nagpur, Mysuru": [
        "Preferred location", "Preferred job location",
    ],
    "Immediate": [
        "Notice Period", "What is your notice period?", "What is your official notice period?",
        "How soon can you join?", "How soon can you start?", "When can you start?", "When can you join?",
        "When can you start working?", "What is your earliest start date?", "Earliest possible start date",
        "Expected date of joining", "Available start date", "Expected joining date",
    ],
    "0": [
        "Notice period (in days)", "What is your notice period in days?", "How many days is your notice period?",
        "What is your current CTC?", "Current CTC (in LPA)", "Current CTC in Lakhs per annum",
        "What is your current annual salary?", "What is your current CTC in Lacs per annum?",
        "Total years of experience", "Years of experience", "Total work experience (in years)",
        "How many years of work experience do you have?", "How many years of relevant experience do you have?",
        "How many years of total experience do you have?", "How many years of professional experience do you have?",
        "How many years of full-time experience do you have in Java?",
    ],
    "B.S. Physics": [
        "What is your highest level of education?", "Highest level of education completed", "Highest qualification",
        "What is your highest qualification?", "Educational qualification", "Degree",
    ],
    "Physics": [
        "Field of study", "Specialization",
    ],
    "2022": [
        "Graduation year", "Year of graduation", "Year of passing", "Passing year", "What year did you graduate?",
        "In which year did you graduate?", "Which year did you complete your graduation?", "Graduation Year (YYYY)",
    ],
    "Test University": [
        "College name", "Name of your college", "College/University", "University",
        "Which college did you graduate from?",
    ],
    "8.1": [
        "What is your CGPA?", "Graduation CGPA",
    ],
    "71": [
        "10th percentage", "Class 10 percentage",
    ],
    "76": [
        "Percentage in 12th standard", "12th marks (%)",
    ],
    "17-04-1999": [
        "Date of birth (DD/MM/YYYY)",
    ],
    "9": [
        "Expected CTC", "Expected CTC (LPA)", "Expected Salary (LPA)", "What are your salary expectations?",
        "What is your expected salary for this role?", "Salary expectation", "Desired salary",
    ],
    "900000": [
        "What is your expected annual CTC?",
    ],
    "75000": [
        "Expected monthly salary",
    ],
    "0 years full-time, about 2 years freelance": [
        "What is your total work experience?",
    ],
    "1": [
        "How many years of experience do you have in Python?", "How many years of experience do you have with SQL?",
        "How many years of Python experience do you have?",
        "How many years of work experience do you have with Python (Programming Language)?",
        "Experience in Python (in years)", "Years of experience in Machine Learning",
    ],
    "linkedin": [
        "How did you hear about us?", "How did you hear about this job?", "How did you hear about this position?",
        "How did you hear about Nestaro?",
    ],
    "Python Developer": [
        "Position applied for", "Which position are you applying for?",
    ],
    "Cert A": [
        "Certifications",
    ],
}
SAID_YES = [
    "Can you work without visa sponsorship?", "Are you a fresher from the 2022 batch?", "Can you join immediately?",
    "Are you an immediate joiner?", "Are you available immediately?", "Are you available to join immediately?",
    "Are you able to start immediately?", "Are you willing to relocate?", "Are you open to relocation?",
    "Willing to relocate?", "Are you willing to relocate to Bangalore?",
    "Are you willing to relocate to Nagpur, Maharashtra?", "Are you willing to relocate for this role?",
    "Would you be willing to relocate?", "Can you relocate to Hyderabad?",
    "Are you comfortable working in an onsite setting?", "Are you comfortable working in a hybrid setting?",
    "Are you comfortable working in a remote setting?", "Are you comfortable working remotely?",
    "Are you comfortable with a hybrid work model?", "Are you okay with work from office?",
    "Are you comfortable working from office?", "Are you open to working from our Bangalore office?",
    "Are you comfortable with working from the office?", "Can you work remotely?", "Can you work from home?",
    "Are you willing to work onsite in Gurgaon?", "Are you comfortable with onsite work in Hyderabad?",
    "Are you legally authorized to work in India?",
    "Will you now or in the future require sponsorship for employment visa status (e.g. H-1B visa status)?",
    "Will you require sponsorship to work in the US?", "Are you a fresher?", "Do you have a Bachelor's degree?",
    "Are you a graduate?", "Have you graduated?", "Are you currently located in Mysuru?",
    "Do you currently reside in India?", "Are you willing to sign a 1 year bond?",
    "Do you have hands-on experience with Python?", "Are you authorized to work in India without sponsorship?",
    "Are you from the 2021 to 2024 batch?",
]
SAID_NO = [
    "Have you completed your graduation in 2025 or 2026?", "Are you a recent graduate of the 2025 batch?",
    "Are you a fresher from the 2025/2026 batch?", "Are you currently serving your notice period?",
    "Are you serving notice period?", "Do you require visa sponsorship to work in India?",
    "Will you now, or in the future, require sponsorship for employment visa status?",
    "Do you now or in the future require visa sponsorship?",
    "Are you legally authorized to work in the United States?", "Are you currently based in Bangalore?",
    "Are you authorized to work in the US without sponsorship?", "Are you from the 2025-2026 batch?",
    "Are you currently based in USA?",
]
RIGHT_OPTION = [
    ("Highest degree", ["Bachelor of Arts", "Bachelor of Science", "Master's"], "Bachelor of Science"),
    ("Degree", ["Bachelor of Commerce", "Bachelor of Science"], "Bachelor of Science"),
    ("Highest qualification", ["Currently pursuing Bachelor's", "Bachelor's completed", "Master's"], "Bachelor's completed"),
    ("Highest degree", ["Bachelor of Science", "Bachelor of Science (Physics)"], "Bachelor of Science (Physics)"),
    ("Highest degree", ["High School", "Bachelor's Degree", "Master's Degree"], "Bachelor's Degree"),
    ("Highest degree", ["B.Tech", "B.Sc", "BCA"], "B.Sc"),
    ("Where did you hear about this job?", ["LinkedIn", "Naukri", "Other"], "LinkedIn"),
    ("How did you hear about this opportunity?", ["Company Website", "Referral", "Other"], "Other"),
    ("Current City", ["Mysuru, Karnataka", "Mysuru Rural"], "Mysuru, Karnataka"),
    ("Country", ["India", "British Indian Ocean Territory"], "India"),
]
NOT_UNDERSTOOD = [
    "Job title", "Position title", "What is the start date of your last job?", "Start date of your degree",
    "Start date", "Father's full name", "Reference 1 full name", "Emergency contact phone number",
    "Reference phone number", "Alternate mobile number", "Referee email address", "Manager's email", "City of birth",
    "City of last employer", "Which city is your college in?", "Year of passing (Class 12)", "12th passing year",
    "Post graduation year", "School name", "How many years have you managed Python teams?",
    "Do you have a PhD degree in Physics?", "Expected salary in crores", "Date of birth (MM/DD/YYYY)",
    "Name", "Middle name", "Mother's name", "Father / Guardian name", "Name of your last manager", "Maiden name",
    "Full name of your spouse", "Your manager's email address", "Referrer's email", "Emergency contact name",
    "Email (पिता)", "Email address of a reference", "Secondary email", "Company email", "Company website",
    "Employer website", "LinkedIn followers", "How many LinkedIn connections do you have?", "Company LinkedIn URL",
    "Hometown", "Native state", "Native city", "Permanent address", "Permanent city", "Birth country",
    "Country of birth", "Country of citizenship", "Which country issued your passport?", "City of residence in 2020",
    "Previous city", "City where you want to work", "Current state of your project", "Work location",
    "Notice period in your last company", "Notice period of your previous job", "Joining date at your last company",
    "End date", "Date of joining", "When did you start your degree?",
    "When can you start and what is your expected salary?", "Highest degree of your father", "Degree percentage",
    "Minor field of study", "12th stream", "Second degree", "Why did you choose your degree?", "School passing year",
    "Year of passing 10th", "Diploma passing year", "Masters graduation year", "College city", "College start year",
    "Class 12 school name", "How many years of experience does your team have?",
    "How many years of experience is required for this job?",
    "How many years of commercial Python experience do you have?",
    "How many years of professional Python experience do you have?",
    "How many years of production Python experience do you have?",
    "How many years of experience do you have leading Python teams?",
    "How many years of Python teaching experience do you have?",
    "How many years of experience do you have in Python and Django?",
    "How many years of Python experience do you not have?", "Python experience in the last 2 years",
    "How many years of experience do you have outside IT?",
    "How many years of international experience do you have?", "How many years of paid experience do you have?",
    "How many years of full-time or freelance experience do you have in Java?",
    "How many years of experience in C++?", "How many years ago did you graduate?",
    "What is your minimum expected salary?", "Expected fixed salary", "Expected CTC after one year",
    "Last drawn salary", "Previous CTC", "Salary offered by another company", "Current CTC of your manager",
    "Expected salary in thousands", "Expected salary hike", "What salary do our employees expect?",
    "Father's date of birth", "How many people familiar with Python do you manage?", "How do you know about RAG?",
    "Position held at your last company", "Job title of your manager", "Previous job title",
    "Which position did you hold at your last job?", "10th and 12th percentage", "10th CGPA",
]
NOT_UNDERSTOOD_YES_NO = [
    "Are you unable to relocate?", "Are you unwilling to relocate?", "Is relocation a problem for you?",
    "Do you have a problem with working on-site?", "Are you unable to work onsite?", "Do you only want remote work?",
    "Do you need relocation assistance?", "Are you willing to relocate to Vietnam?",
    "Can you work on-site in night shifts?", "Can you work onsite 6 days a week?",
    "Are you available immediately to work night shifts?", "Do you have a laptop and power backup for remote work?",
    "Can you relocate at your own expense?", "Are you willing to relocate if the company pays?",
    "Are you willing to relocate within 7 days?", "Are you not willing to relocate?",
    "Are you willing to relocate to Bangalore and sign a 3 year bond?",
    "Are you willing to relocate or work remotely?", "Are you willing to relocate to Dubai?",
    "Are you willing to relocate to the job location?", "Will you relocate only if remote work is not possible?",
    "Would you refuse to relocate?", "Have you relocated before?", "Is your family willing to relocate?",
    "Are you comfortable working remotely with no fixed pay?",
    "Are you comfortable working remotely in US time zone?", "Are you comfortable working from office on weekends?",
    "Are you comfortable working from office 6 days?", "Do you prefer remote over onsite?",
    "Is remote work a must for you?", "Do you dislike hybrid work?", "Are you comfortable with hybrid only?",
    "Are you comfortable working from our Chennai office?", "Have you worked remotely before?",
    "Do you have experience working onsite?", "Are you available immediately or serving notice?",
    "Can you join immediately without a relieving letter?", "Can't you join immediately?",
    "Is your notice period negotiable?", "Is your notice period more than 30 days?",
    "Can you buy out your notice period?", "Are you authorized to work in Canada?",
    "Are you authorized to work in India and the US?", "Are you not authorized to work in India?",
    "Are you authorized to work in India on a visa?", "Do you have a valid US visa?",
    "Do you require sponsorship for your spouse?", "Have you ever required visa sponsorship?",
    "Has any country refused you a visa?", "Do you have a Master's degree?", "Is your degree from a tier 1 college?",
    "Do you have any backlogs in your degree?", "Were you ever expelled from college?",
    "Have you completed your post graduation?", "Have you completed your graduation with 60%?",
    "Have you not completed your graduation?", "Will you complete your graduation in 2022?",
    "Did you graduate in 2022 or later?", "Did you graduate after 2022?", "Did you graduate before 2025?",
    "Are you a fresher with an internship?", "Are you not a fresher?", "Are you happy with your current salary?",
    "Are you based in Bangalore or willing to relocate?", "Are you not based in India?",
    "Are you living in rented house?", "Do you live in a city with stable internet?",
    "Are you familiar with Python but not SQL?", "Do you have experience with Python in production?",
    "Are you familiar with Python, SQL and Java?", "Have you applied for this position before?",
    "Are you willing to sign a 3 year bond?", "Are you willing to pay a penalty if you break the 1 year bond?",
    "Are you comfortable with a 2 year bond and night shifts?", "Are you comfortable with 2 years?",
    "Do you have 60% in 10th?",
]
NO_EQUAL_OPTION = [
    ("Highest degree", ["Bachelor's", "Bachelor of Arts"]),
    ("Are you willing to relocate?", ["Yes, at my own expense", "Yes, with assistance", "No"]),
    ("Are you comfortable with remote work?", ["Yes, but only 2 days", "No"]),
    ("Will you require visa sponsorship?", ["No, but later", "Yes"]),
    ("Are you willing to relocate?", ["Yes, within my state only", "No"]),
    ("Years of freelance experience", ["1-3 years in banking", "5+ years"]),
    ("Current City", ["Near Mysuru", "Bengaluru"]),
    ("Position applied for", ["Senior Python Developer", "Java Developer"]),
    ("Branch of study", ["Physics and Business", "Mechanical"]),
]


@pytest.mark.parametrize("answer, question", [(a, q) for a, questions in UNDERSTOOD.items() for q in questions])
def test_common_labels_get_the_saved_fact(answer, question):
    fa = _approved_run()
    assert fa.can_answer(question, None, THIS_JOB)
    assert fa._saved_answer(question, None, THIS_JOB, False) == answer


@pytest.mark.parametrize("answer, question", [("Yes", q) for q in SAID_YES] + [("No", q) for q in SAID_NO])
def test_common_yes_no_questions(answer, question):
    assert _approved_run()._saved_answer(question, YES_NO, THIS_JOB, False) == answer


@pytest.mark.parametrize("question, options, answer", RIGHT_OPTION)
def test_the_option_with_the_same_meaning_is_chosen(question, options, answer):
    for shown in (options, options[::-1]):
        assert _approved_run().answer_question(question, shown, THIS_JOB) == answer


@pytest.mark.parametrize(
    "question, options",
    [(q, None) for q in NOT_UNDERSTOOD] + [(q, YES_NO) for q in NOT_UNDERSTOOD_YES_NO] + NO_EQUAL_OPTION,
)
def test_one_word_nobody_listed_stops_the_answer(question, options):
    _stops(_approved_run(), question, options, job_context=THIS_JOB)


def test_a_fact_question_that_is_not_understood_never_reaches_ai():
    model = MagicMock()
    fa = FormAnswerer(FULL_ANSWERS, PROFILE, gemini=model, exclude_terms=[])
    for question in ("Father's full name", "Company website", "Class 12 school name", "Expected salary in crores"):
        _stops(fa, question)
    for question in ("Are you unable to relocate?", "Do you only want remote work?", "Did you graduate after 2022?"):
        _stops(fa, question, YES_NO)
    model.generate_json.assert_not_called()


def test_an_answer_you_gave_in_the_same_words_is_used():
    strange = "Are you willing to relocate at your own expense?"
    fa = _answerer(custom_questions={strange: "No", "How many years of experience do you have in C++?": "3"})
    assert fa.answer_question(strange, YES_NO) == "No"
    assert fa.answer_question("How many years of experience do you have in C++?") == "3"
    _stops(fa, "How many years of experience do you have in C#?")
    _stops(fa, "How many years of experience do you have in C?")
    approved = _approved_run()
    approved.begin_approved({"Are you unable to relocate?": "No"})
    assert approved.answer_question("Are you unable to relocate?", YES_NO) == "No"
    _stops(approved, "Are you unwilling to relocate?", YES_NO)


def test_an_answer_about_one_city_or_one_batch_is_not_saved_as_the_general_fact():
    answers: dict = {}
    save_manual_answer(answers, "Are you willing to relocate to Nagpur?", "No")
    save_manual_answer(answers, "Are you from the 2025 batch?", "No")
    assert set(answers) == {"custom_questions"} and len(answers["custom_questions"]) == 2
    save_manual_answer(answers, "Are you willing to relocate?", "Yes")
    assert answers["logistics"] == {"willing_to_relocate": "Yes"}


def test_on_site_in_a_city_needs_a_place_you_saved_and_both_permissions():
    question = "Are you comfortable working from our Hyderabad office?"
    refuses = {**FULL_ANSWERS, "logistics": {**FULL_ANSWERS["logistics"], "willing_to_relocate": "No"}}
    assert _approved_run().answer_question(question, YES_NO) == "Yes"
    assert FormAnswerer(refuses, PROFILE, exclude_terms=[]).answer_question(question, YES_NO) == "No"
    at_home = "Are you comfortable working from our Mysuru office?"
    assert FormAnswerer(refuses, PROFILE, exclude_terms=[]).answer_question(at_home, YES_NO) == "Yes"


# ---- options that add a claim, the country of the job, notice in days, and common labels

CLAIMS_MORE = [
    ("Highest degree", ["Bachelor of Science (Honours)", "Bachelor of Technology"]),
    ("Highest degree", ["Bachelor's Degree (Honours)", "Master's Degree"]),
    ("Highest degree", ["B.Sc (Hons)", "B.A"]),
    ("Highest degree", ["Bachelor of Science in Information Technology", "MCA"]),
    ("Highest qualification", ["B.Sc First Class", "M.Sc"]),
    ("Highest qualification", ["Undergraduate", "Graduate", "Doctorate"]),  # here "Graduate" is a master's
    ("Highest qualification", ["12th", "Graduate (pursuing)", "Post Graduate"]),
    ("Are you authorized to work in India?", ["Yes, I will require sponsorship", "No, not authorized"]),
    ("Are you authorized to work in India?", ["Yes, I am authorized to work, sponsorship required", "No"]),
    ("Are you legally authorized to work in India?", ["Yes, I have work visa", "No"]),
    ("Are you legally authorized to work in India?", ["Yes, I am authorized to work in the US", "No"]),
    ("Have you completed your graduation?", ["Yes, I will", "No"]),
    ("Have you completed your graduation?", ["Yes, with distinction", "No"]),
    ("Have you completed your graduation in 2025 or 2026?", ["Yes, in 2025", "No, not completed"]),
    ("Are you willing to relocate?", ["Yes, I can work in India", "No"]),
    ("Are you willing to relocate?", ["Yes, I am willing to relocate immediately", "No"]),
    ("Are you comfortable working remotely?", ["Yes, I am comfortable working onsite", "No"]),
    ("Will you require visa sponsorship?", ["No, not now but in future", "Yes"]),
    ("Employment status", ["Freelance with own agency", "Self-employed (business owner)"]),
    ("Years of experience", ["No less than 2 years", "None"]),
    ("Years of experience", ["More than 0 to 1 year", "2+"]),
    ("Notice period", ["Serving notice (less than 15 days)", "1 month"]),
    ("Notice period", ["Less than 15 days with buyout", "1 month"]),
    ("Notice period", ["1 week", "2 weeks"]),
    ("Notice period", ["0-15", "16-30"]),  # days, weeks or months?
    ("Course", ["B.Tech", "B.Sc", "BCA"]),
    ("Can you start after 30 days?", YES_NO),
    ("Current location", ["Bengaluru", "Mysore Road, Bengaluru"]),
]
SAYS_THE_SAME = [
    ("Highest degree", ["B.Sc (Honours) Physics", "B.Sc", "B.Tech"], "B.Sc"),
    ("Highest degree", ["Bachelor's Degree", "Bachelor's Degree (Hons.)"], "Bachelor's Degree"),
    ("Highest qualification", ["10th", "12th", "Graduate", "Post Graduate"], "Graduate"),
    ("Are you authorized to work in India?", ["I am not authorized to work in India", "I am authorized to work in India"], "I am authorized to work in India"),
    ("Have you completed your graduation?", ["Yes, completed", "No, still pursuing"], "Yes, completed"),
    ("Are you willing to relocate?", ["Yes, I'm willing to relocate", "No, I can't relocate"], "Yes, I'm willing to relocate"),
    ("Do you have a Bachelor's degree?", ["Yes, I do", "No, I don't"], "Yes, I do"),
    ("Will you require visa sponsorship?", ["Required", "Not required"], "Not required"),
    ("Will you require visa sponsorship?", ["Yes, I need sponsorship", "No, I won't require sponsorship"], "No, I won't require sponsorship"),
    ("Notice period", ["15 Days or less", "1 Month", "2 Months", "3 Months", "More than 3 Months", "Serving Notice Period"], "15 Days or less"),
    ("Notice period", ["0-15 days", "15-30 days"], "0-15 days"),
    ("Notice period", ["Less than 15 days", "15-30 days"], "Less than 15 days"),
    ("Notice period (in days)", ["0-15", "16-30"], "0-15"),
    ("When can you start?", ["Within a week", "Within 2 weeks", "In 1 month"], "Within a week"),
    ("Can you join within 15 days?", YES_NO, "Yes"),
    ("Can you start within 2 weeks?", YES_NO, "Yes"),
    ("Can you start within a month?", YES_NO, "Yes"),
    ("Do you have 1+ years of experience in Python?", YES_NO, "Yes"),
    ("Do you have at least 2 years of experience with SQL?", YES_NO, "No"),
    ("Do you have more than 1 year of Python experience?", YES_NO, "No"),
    ("Do you have a LinkedIn profile?", YES_NO, "Yes"),
    ("Current location", ["Bengaluru", "Mysore", "Other"], "Mysore"),
    ("Years of experience", ["No more than 1 year", "1-3 years"], "No more than 1 year"),
]


@pytest.mark.parametrize("question, options", CLAIMS_MORE)
def test_an_option_that_says_more_than_the_saved_fact_stops(question, options):
    _stops(_approved_run(), question, options, job_context=THIS_JOB)
    _stops(_approved_run(), question, options[::-1], job_context=THIS_JOB)


@pytest.mark.parametrize("question, options, answer", SAYS_THE_SAME)
def test_an_option_in_other_words_is_chosen(question, options, answer):
    for shown in (options, options[::-1]):
        assert _approved_run()._saved_answer(question, shown, THIS_JOB, False) == answer


def test_a_saved_honours_degree_may_say_so():
    answers = {**FULL_ANSWERS, "education": {**FULL_ANSWERS["education"], "highest_degree": "B.Sc (Honours) Physics"}}
    fa = FormAnswerer(answers, PROFILE, exclude_terms=[])
    assert fa.answer_question("Highest degree", ["Bachelor of Science (Honours)", "B.Tech"]) == "Bachelor of Science (Honours)"


@pytest.mark.parametrize(
    "question, answer",
    [
        ("First and last name", "Asha Devi Rao"), ("Candidate Name", "Asha Devi Rao"), ("Applicant name", "Asha Devi Rao"),
        ("Current City & State", "Mysuru, Karnataka"), ("Salary requirements", "9"), ("ECTC", "9"), ("CCTC", "0"),
        ("When are you available to start?", "Immediate"), ("When did you graduate?", "2022"), ("Notice period (in months)", "0"),
        ("How many years of hands-on experience do you have with Python?", "1"), ("How many years of hands-on Python experience do you have?", "1"),
        ("LinkedIn or portfolio URL", "https://linkedin.com/in/asha-devirao"), ("Courses", "Cert A"),
    ],
)
def test_more_common_labels_get_the_saved_fact(question, answer):
    assert _approved_run()._saved_answer(question, None, THIS_JOB, False) == answer


@pytest.mark.parametrize(
    "question",
    ["Course", "Course name", "Course completed", "CCTC / ECTC", "Candidate's father name", "When did you graduate from high school?",
     "When are you available for an interview?", "What are the salary requirements of your team?", "Salary requirement per hour"],
)
def test_labels_close_to_those_still_stop(question):
    _stops(_approved_run(), question, job_context=THIS_JOB)


PERMISSION = ("Are you legally authorized to work?", "Do you have the right to work?", "Do you require visa sponsorship?",
              "Will you now or in the future require sponsorship for employment visa status?", "Can you work without sponsorship?")


def _job(location: str, description: str = "") -> dict:
    return {**THIS_JOB, "location": location, "description": description}


@pytest.mark.parametrize(
    "job",
    [_job("London, United Kingdom"), _job("Dubai"), _job("Remote - US or Canada"), _job("Latin America"),
     _job("Remote", "Work from anywhere. We are a team in San Francisco.")],
)
def test_a_job_outside_india_is_not_answered_from_the_india_facts(job):
    for question in PERMISSION:
        _stops(_approved_run(), question, YES_NO, job_context=job)
        # nor from an answer you once gave in the same words about another job
        own = FormAnswerer({**FULL_ANSWERS, "custom_questions": {question: "Yes"}}, PROFILE, exclude_terms=[])
        _stops(own, question, YES_NO, job_context=job)


def test_the_place_of_the_job_decides():
    def answers(job):
        return [_approved_run()._saved_answer(q, YES_NO, job, False) for q in PERMISSION]

    assert answers(_job("Nagpur, India")) == answers(_job("Remote")) == ["Yes", "Yes", "No", "No", "Yes"]
    assert answers(_job("Remote, United States")) == answers(_job("Austin, TX")) == ["No", "No", "Yes", "Yes", "No"]
    abroad = _job("London, United Kingdom")
    for question in ("Are you willing to relocate?", "Are you comfortable working onsite?", "Expected salary"):
        _stops(_approved_run(), question, job_context=abroad)
    assert _approved_run()._saved_answer("Are you authorized to work in India?", YES_NO, abroad, False) == "Yes"
    assert _approved_run()._saved_answer("Current salary", None, abroad, False) == "0"
    assert _approved_run()._saved_answer("Expected salary", None, _job("Austin, TX"), False) == "60000"


def test_a_longer_notice_period_is_not_called_short():
    availability = {"notice_period": "30 days", "notice_period_days": "30", "earliest_start_date": "FILL_ME"}
    fa = FormAnswerer({**FULL_ANSWERS, "availability": availability}, PROFILE, exclude_terms=[])
    assert fa.answer_question("Notice period", ["15 days or less", "1 month", "2 months"]) == "1 month"
    assert fa.answer_question("Can you join within 1 month?", YES_NO) == "Yes"
    _stops(fa, "Can you join within 15 days?", YES_NO)
    _stops(fa, "Notice period", ["Immediate", "Less than 30 days"])


def test_a_number_box_never_gets_a_word():
    for question in ("When can you start?", "Can you join within 15 days?", "Do you have 1+ years of experience in Python?"):
        with pytest.raises(ManualRequiredError):
            _approved_run().answer_question(question, numeric_only=True)


# ---- an answer picked from one form's list


def test_an_answer_picked_from_a_list_does_not_replace_the_fact(tmp_path):
    fa = FormAnswerer({k: dict(v) for k, v in FULL_ANSWERS.items()}, PROFILE, exclude_terms=[])
    offered = ["15 Days or less", "1 Month", "2 Months"]
    save_learned_answer(tmp_path / "a.yaml", "Notice period", "15 Days or less", form_answerer=fa, options=offered)
    assert fa.answer_question("Notice period", offered) == "15 Days or less"
    assert fa.answer_question("Notice period") == "Immediate"
    assert fa.answer_question("Notice period", numeric_only=True) == "0"
    assert fa.answer_question("Notice period", ["Immediate", "15 days", "30 days"]) == "Immediate"
    # Typed as your own words it is the answer again.
    save_learned_answer(tmp_path / "a.yaml", "Notice period", "Two weeks", form_answerer=fa)
    assert fa.answer_question("Notice period") == "Two weeks" and "chosen_from_options" not in fa.answers


def test_the_dashboard_answer_from_a_list_is_not_saved_as_the_fact():
    answers: dict = {}
    save_manual_answer(answers, "Notice period", "15 Days or less", ["15 Days or less", "1 Month"])
    assert "availability" not in answers and answers["custom_questions"] == {"notice period": "15 Days or less"}
    save_manual_answer(answers, "Are you willing to relocate?", "Yes", YES_NO)
    assert answers["logistics"] == {"willing_to_relocate": "Yes"}


def test_a_saved_fact_never_turns_your_no_into_a_yes():
    fa = _approved_run()
    fa.answers = {**FULL_ANSWERS, "custom_questions": {"Are you a fresher?": "No", "Expected CTC": "10"}}
    _stops(fa, "Are you a fresher?", ["Yes, I am a fresher", "Not sure"])
    _stops(fa, "Expected CTC", ["Below 5,00,000", "8,00,000 - 9,50,000"])


def test_train_shows_the_choices_and_says_when_an_answer_does_not_fit(tmp_path, monkeypatch, capsys):
    import json

    from jobpilot import self_trainer

    (tmp_path / "answers.yaml").write_text("logistics:\n  comfortable_remote: 'Yes'\n", encoding="utf-8")
    (tmp_path / "profile.json").write_text(json.dumps({"name": "Asha Devi Rao"}), encoding="utf-8")
    asked = {"title": "A", "company": "B", "missing_question": "Preferred shift", "question_options": '["Day", "Night"]'}
    monkeypatch.setattr(self_trainer.JobTracker, "list_manual_jobs", lambda *_a, **_k: [asked])
    monkeypatch.setattr("jobpilot.engine.requeue_resolved_manual_jobs", lambda *_a, **_k: 0)
    monkeypatch.setattr("sys.stdin", MagicMock(isatty=lambda: True))
    config = {
        "_project_root": str(tmp_path), "storage": {"db_path": str(tmp_path / "t.db")}, "exclude_terms": [],
        "candidate": {"profile_path": str(tmp_path / "profile.json"), "answers_path": str(tmp_path / "answers.yaml")},
    }
    for reply, fits in (("Evening", False), ("Day", True)):
        monkeypatch.setattr("builtins.input", lambda _prompt, reply=reply: reply)
        assert run_interactive_training(config)["learned"] == 1
        shown = capsys.readouterr().out
        assert "The form offers: Day | Night" in shown and ("does not fit" in shown) != fits
