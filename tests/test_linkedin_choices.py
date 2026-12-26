"""LinkedIn radio groups and tick lists whose options carry no <label>, run in a real browser engine."""

from __future__ import annotations

import pytest

from jobpilot.forms import ManualRequiredError
from jobpilot.forms import FormAnswerer
from jobpilot.platforms.linkedin_choices import fill_choice_groups
from tests.test_profile_page_scripts import browser, page  # noqa: F401


def _option(kind: str, name: str, text: str, aria: str = "") -> str:
    box = f'<input type="{kind}" name="{name}" aria-label="{aria}" style="position:absolute;opacity:0;width:0;height:0">'
    click = "const i=this.closest('[data-o]').querySelector('input'); i.checked=true; document.querySelectorAll('[data-jp-choice]').forEach(e => e.removeAttribute('data-jp-choice'))"
    return f'<div data-o><div>{box}</div><div><p onclick="{click}">{text}</p></div></div>'


def _group(question: str, options: str) -> str:
    return f"<div><p>{question}</p><fieldset>{options}</fieldset></div>"


PAGE = "<dialog open><div>{}</div></dialog>"
RELOCATE = "Are you willing to relocate?"
RADIOS = _group(RELOCATE + "*", _option("radio", "r1", "Yes", RELOCATE) + _option("radio", "r1", "No", RELOCATE))


def _ticks(question: str, *names: str) -> str:
    return _group(question, "".join(_option("checkbox", "", n) for n in names))


def _answerer(**custom: str) -> FormAnswerer:
    return FormAnswerer(
        answers={"logistics": {"willing_to_relocate": "Yes"}, "custom_questions": custom},
        profile={"skills": ["LangChain", "LangGraph", "Python"]},
    )


def _checked(page) -> list[bool]:
    return page.evaluate("[...document.querySelectorAll('input')].map(i => i.checked)")


def test_radio_and_skill_list_are_answered_from_saved_facts(page):
    page.set_content(PAGE.format(RADIOS + _ticks("Core strengths*", "LangChain/LangGraph", "System Design")))
    filled = fill_choice_groups(page.locator("dialog"), {}, _answerer())
    assert filled == [RELOCATE, "Core strengths"]
    assert _checked(page) == [True, False, True, False]


def test_required_list_with_nothing_in_the_profile_is_left_to_the_user(page):
    page.set_content(PAGE.format(_ticks("Core strengths*", "System Design", "Kubernetes")))
    with pytest.raises(ManualRequiredError):
        fill_choice_groups(page.locator("dialog"), {}, _answerer())
    assert _checked(page) == [False, False]


def test_skills_are_not_used_to_answer_an_unrelated_list(page):
    page.set_content(PAGE.format(_ticks("Which did you study first?", "Python", "Java")))
    assert fill_choice_groups(page.locator("dialog"), {}, _answerer()) == []
    assert _checked(page) == [False, False]


def test_consent_boxes_are_not_treated_as_a_tick_list(page):
    page.set_content(PAGE.format(_ticks("Before you apply*", "I agree to the terms", "Python")))
    assert fill_choice_groups(page.locator("dialog"), {}, _answerer()) == []
    assert _checked(page) == [False, False]


def _lone(text: str) -> str:
    return f"<div>{_option('checkbox', '', text)}</div>"


@pytest.mark.parametrize("lone", ["I agree to the privacy policy", "Follow Acme to stay up to date"])
def test_a_lone_box_after_a_list_is_left_alone(page, lone):
    page.set_content(PAGE.format(_ticks("Core strengths*", "Python", "System Design") + _lone(lone)))
    assert fill_choice_groups(page.locator("dialog"), {}, _answerer()) == ["Core strengths"]
    assert _checked(page) == [True, False, False]


def test_unrelated_lone_boxes_are_not_a_list(page):
    page.set_content(PAGE.format("<h3>Review</h3>" + _lone("I have read the privacy notice") + _lone("Follow Acme")))
    assert fill_choice_groups(page.locator("dialog"), {}, _answerer()) == []
    assert _checked(page) == [False, False]


@pytest.mark.parametrize("question", [
    "Which technologies have you used professionally in production for 5+ years?*",
    "Which of these tools are you NOT familiar with?*",
    "In which frameworks are you certified?*",
])
def test_experience_claims_and_negations_are_never_ticked_from_skills(page, question):
    page.set_content(PAGE.format(_ticks(question, "Python", "Java")))
    with pytest.raises(ManualRequiredError):  # required, so it goes to the user
        fill_choice_groups(page.locator("dialog"), {}, _answerer())
    assert _checked(page) == [False, False]


def test_the_question_is_the_line_next_to_the_options_not_the_heading(page):
    options = _option("radio", "s", "Yes") + _option("radio", "s", "No")
    page.set_content(PAGE.format(f"<div><p>Work authorization</p><p>{RELOCATE}*</p><fieldset>{options}</fieldset></div>"))
    assert fill_choice_groups(page.locator("dialog"), {}, _answerer()) == [RELOCATE]


def test_labelled_radios_are_left_to_the_label_reader(page):
    page.set_content(PAGE.format(
        f"<fieldset><legend>{RELOCATE}</legend><div><label><input type=radio name=a>Yes</label>"
        "<label><input type=radio name=a>No</label></div></fieldset>"
    ))
    assert fill_choice_groups(page.locator("dialog"), {}, _answerer()) == []


def test_option_shown_in_capitals_can_still_be_clicked(page):
    page.set_content("<style>p{text-transform:uppercase}</style>" + PAGE.format(_group(
        RELOCATE + "*", _option("radio", "r", "Yes") + _option("radio", "r", "No"))))
    filled = fill_choice_groups(page.locator("dialog"), {}, _answerer())
    assert [q.lower() for q in filled] == [RELOCATE.lower()]
    assert _checked(page) == [True, False]


def _office_answerer(relocate: str = "Yes", onsite: str = "Yes") -> FormAnswerer:
    return FormAnswerer(
        answers={"logistics": {"willing_to_relocate": relocate, "comfortable_onsite": onsite, "onsite_ok_cities": "Hyderabad"}}, profile={}
    )


@pytest.mark.parametrize("question", [
    "The location of this job will be Hyderabad, 5 days work from office. Are you okay with this?",
    "Are you comfortable working on-site in Hyderabad?",
])
def test_on_site_in_hyderabad_is_answered_yes(question):
    assert _office_answerer().answer_question(question, options=["Yes", "No"]) == "Yes"


@pytest.mark.parametrize("question", [
    "Are you currently residing in Hyderabad and able to work from office?",
    "Are you okay working night shifts from our Hyderabad office?",
    "Are you comfortable working from our Mumbai office?",
    "Are you okay with 6 days work from office in Hyderabad?",
])
def test_other_office_questions_still_go_to_the_user(question):
    with pytest.raises(ManualRequiredError):
        _office_answerer().answer_question(question, options=["Yes", "No"])


def test_hyderabad_answer_needs_the_saved_permissions():
    assert _office_answerer(onsite="No").answer_question("Are you okay working on-site in Hyderabad?", options=["Yes", "No"]) == "No"


def test_no_city_is_accepted_unless_listed():
    answerer = FormAnswerer(answers={"logistics": {"willing_to_relocate": "Yes", "comfortable_onsite": "Yes"}}, profile={})
    assert not answerer._accepts_office_city("Are you okay working from our Hyderabad office?")
