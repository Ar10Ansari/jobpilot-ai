"""External-form handoff, Submit safety and fact-only answers."""

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from jobpilot import ai_browser_agent as aba
from jobpilot.forms import FormAnswerer, ManualRequiredError, map_question_to_yaml_key, should_tick_checkbox
from jobpilot.platforms import external_apply as ext
from jobpilot.platforms.base import ApplyResult, TailoredContent

PROFILE = {"name": "A B", "skills": ["Python", "LangChain"], "summary": "Built agentic LLM apps with LangChain."}
TAILORED = TailoredContent(cover_note="c", email_subject="s", email_body="b")


def answerer(index=-1, evidence=""):
    gemini = MagicMock()
    fa = FormAnswerer({"compensation": {"expected_ctc_lpa": "Negotiable"}}, PROFILE, gemini=gemini, exclude_terms=[])
    reply = MagicMock(index=index, evidence=evidence)
    return fa, patch("jobpilot.forms.call_json_checked", return_value=reply)


def test_compound_skill_needs_every_part():
    fa, call = answerer()
    with call as llm, pytest.raises(ManualRequiredError):
        fa.answer_question("Are you familiar with Python and Kubernetes?", ["Yes", "No"])
    llm.assert_not_called()
    assert fa.answer_question("Are you familiar with Python or Kubernetes?", ["Yes", "No"]) == "Yes"
    assert "production" not in fa.answer_question("Are you familiar with Python?")


def test_choice_needs_verbatim_evidence():
    fa, call = answerer(0, "Built agentic LLM apps")
    with call:
        assert fa.answer_question("Which area have you focused on?", ["LLM apps", "Games"]) == "LLM apps"
    assert fa.ai_answers
    fa, call = answerer(0, "invented proof")
    with call, pytest.raises(ManualRequiredError):
        fa.answer_question("Which area have you focused on?", ["LLM apps", "Games"])


@pytest.mark.parametrize("question", ["Gender", "Will you sign a service bond?", "Are you okay with a 6-day week?", "Are you currently employed?"])
def test_sensitive_choices_never_reach_the_model(question):
    fa, call = answerer(0, "Built agentic LLM apps")
    with call as llm, pytest.raises(ManualRequiredError):
        fa.answer_question(question, ["Yes", "No"])
    llm.assert_not_called()


def test_absence_never_proves_no():
    fa, call = answerer(1, "Built agentic LLM apps")
    with call, pytest.raises(ManualRequiredError):
        fa.answer_question("Do you have exposure to Kubernetes?", ["Yes", "No"])


def test_inr_question_uses_inr_key():
    assert map_question_to_yaml_key("Expected CTC in INR") == ("compensation", "expected_ctc_inr")
    assert map_question_to_yaml_key("Expected CTC in LPA") == ("compensation", "expected_ctc_lpa")


def run_external(notes, clicks=False):
    page = MagicMock()
    page.url = "https://board.example/job"
    tab = MagicMock()
    tab.url = "https://company.example/careers"
    tab.locator.return_value.count.return_value = 0
    tab.locator.return_value.first.count.return_value = 0
    tab.locator.return_value.first.inner_text.return_value = "careers"
    page.context.expect_page.return_value.__enter__.return_value.value = tab
    agent = aba.AIBrowserAgent(MagicMock(), {}, {})
    agent.apply_on_page = MagicMock(return_value=(ApplyResult(status="applied"), ""))
    fa = MagicMock(page_agent=agent, ai_policy="allow", answers={})

    def fill(*_a, state, **_k):
        state["clicked"] = clicks
        return False, notes, ""

    with patch.object(ext, "_fill_external_form", side_effect=fill), patch.object(
        ext, "_advance_past_redirect_or_landing", return_value=(tab, False)
    ), patch.object(ext.time, "sleep"), patch.object(ext, "check_page_safety"):
        res = ext.apply_on_external_site(page, MagicMock(), {}, TAILORED, fa, Path("r.pdf"), live=True)
    return res, agent, tab


def test_agent_runs_on_the_form_tab_before_it_closes():
    res, agent, tab = run_external("External site Submit button not found (u)")
    assert res.status == "applied" and res.handoff is False
    assert agent.apply_on_page.call_args.args[0] is tab
    tab.close.assert_called()


def test_no_agent_after_a_submit_click():
    res, agent, _ = run_external("NOT verified: clicked", clicks=True)
    agent.apply_on_page.assert_not_called()
    assert res.handoff is False


def agent_with(elements, actions):
    gemini = MagicMock()
    gemini.generate_json.side_effect = [aba.BrowserAction(**a) for a in actions]
    page = MagicMock()
    page.url = "https://company.example/apply"
    page.locator.return_value.first.inner_text.return_value = "form"
    agent = aba.AIBrowserAgent(gemini, {}, {}, max_steps=len(actions))
    with patch.object(aba, "_extract_elements", return_value=elements), patch.object(aba.time, "sleep"), patch.object(
        aba, "check_page_safety"
    ):
        res, _ = agent.apply_on_page(page, {}, TAILORED, Path("r.pdf"), live=True)
    return res, page.locator.return_value.first


def test_agent_never_types_on_an_account_form():
    elements = [{"idx": 0, "tag": "input", "type": "email"}, {"idx": 1, "tag": "input", "type": "password"}]
    res, target = agent_with(elements, [{"action": "fill", "element_id": 0, "value": "x@y.z"}])
    assert res.status == "manual" and "account" in res.notes
    target.fill.assert_not_called()


def test_agent_clicks_submit_only_once():
    elements = [{"idx": 0, "tag": "input", "type": "text"}, {"idx": 1, "tag": "button", "type": "submit", "label": "Submit application"}]
    click = {"action": "click", "element_id": 1}
    res, target = agent_with(elements, [click, click])
    assert target.click.call_count == 1
    assert res.notes.startswith("NOT verified")


def test_next_is_not_submit():
    nxt = MagicMock()
    nxt.inner_text.return_value = "Next"
    root = MagicMock()
    root.locator.return_value.count.return_value = 1
    root.locator.return_value.first = nxt
    assert ext._find_submit(root, 1) is None


def linkedin_submit(dialog_after):
    from jobpilot.platforms import linkedin as li

    clicked = []
    button = MagicMock()
    button.count.return_value = 1
    button.click.side_effect = lambda: clicked.append(1)
    dialog = MagicMock()
    dialog.count.return_value = 1
    dialog.nth.return_value.inner_text.side_effect = lambda **_k: dialog_after if len(clicked) == 2 else "Review your application"
    modal = MagicMock()
    modal.locator.return_value.first = button
    page = MagicMock()
    page.url = "https://www.linkedin.com/jobs/view/1/"

    def locate(sel):
        if sel == 'dialog[open], div[role="dialog"]':
            return dialog
        if "easy-apply-modal" in sel:
            return MagicMock(first=modal)
        if sel == "body":
            return MagicMock(first=MagicMock(inner_text=lambda **_k: "AI Engineer"))
        return MagicMock(first=button)

    page.locator.side_effect = locate
    adapter = li.LinkedInAdapter()
    with patch.object(li, "check_page_safety"), patch.object(li.time, "sleep"), patch.object(
        adapter, "_ensure_logged_in"
    ), patch.object(adapter, "_handle_modal_step", return_value=[]):
        res = adapter.apply(page, {"url": page.url}, TAILORED, MagicMock(), Path("r.pdf"), live=True)
    assert len(clicked) == 2  # Easy Apply, then Submit exactly once
    return res


def test_linkedin_applied_needs_a_confirmation():
    res = linkedin_submit("Your application was sent to Acme")
    assert res.status == "applied", res
    res = linkedin_submit("Something went wrong")
    assert res.status == "manual" and res.notes.startswith("NOT verified")


FACTS = {
    "personal": {"city": "Mysuru", "state": "Karnataka", "country": "India"},
    "experience": {"total_years": "0"},
    "logistics": {"work_authorization_india": "Yes", "comfortable_remote": "Yes", "willing_to_relocate": "Yes"},
}


def test_saved_facts_respect_country_and_subject():
    fa = FormAnswerer(FACTS, PROFILE, gemini=MagicMock(), exclude_terms=[])
    yn = ["Yes", "No"]
    assert fa.answer_question("Are you currently located in India?", yn) == "Yes"
    assert fa.answer_question("Are you based in India?", yn) == "Yes"
    assert fa.answer_question("Are you authorized to work in India?", yn) == "Yes"
    assert fa.answer_question("Are you legally authorized to work?", yn) == "Yes"
    assert fa.answer_question("Are you comfortable with remote work?", yn) == "Yes"
    assert fa.answer_question("How many years of work experience do you have?") == "0"
    for q in (
        "Are you authorized to work in the United States?",
        "Are you legally authorized to work in the US?",
        "Are you willing to relocate to London?",
        "How many years of experience do you have with Kubernetes?",
        "Do you have experience managing remote teams?",
    ):
        with pytest.raises(ManualRequiredError):
            fa.answer_question(q)
    assert map_question_to_yaml_key("Years of experience in Kubernetes") is None


def test_confirmation_must_be_new_and_a_url_is_not_proof():
    for url_after, text in (("https://c.example/apply", "thank you for applying"), ("https://c.example/thank-you", "page")):
        page = MagicMock()
        page.url = "https://c.example/apply"
        button = MagicMock()
        button.count.return_value = 1
        button.click.side_effect = lambda: setattr(page, "url", url_after)
        item = MagicMock()
        item.locator.return_value.first.count.return_value = 1
        item.locator.return_value.first.inner_text.return_value = "Name"
        item.locator.return_value.count.return_value = 0
        item.inner_text.return_value = "Name"
        items = MagicMock()
        items.count.return_value = 1
        items.nth.return_value = item

        def locate(sel):
            if sel == '[role="listitem"]':
                return items
            if sel == "body":
                return MagicMock(first=MagicMock(inner_text=lambda **_k: text))
            return MagicMock(last=button)

        page.locator.side_effect = locate
        with patch.object(ext.time, "sleep"):
            ok, notes, _ = ext._handle_google_form(page, {}, TAILORED, MagicMock(), Path("r.pdf"))
        assert not ok and notes.startswith("NOT verified")
        assert button.click.call_count == 1


def test_only_plain_consent_is_ticked():
    fa = FormAnswerer({}, PROFILE, exclude_terms=[])
    assert should_tick_checkbox("I agree to the privacy policy and terms", True, fa)
    assert not should_tick_checkbox("Follow this company", False, fa)
    for label in ("I agree to a 2 year service bond", "I confirm I am eligible to work", "I have 3 years of experience"):
        with pytest.raises(ManualRequiredError):
            should_tick_checkbox(label, False, fa)
    with pytest.raises(ManualRequiredError, match="CAPTCHA"):
        should_tick_checkbox("I'm not a robot", False, fa)


@pytest.mark.parametrize("label", ["Submit application", "Confirm"])
def test_field_less_review_page_button(label):
    elements = [{"idx": 0, "tag": "button", "type": "button", "label": label}]
    click = {"action": "click", "element_id": 0}
    res, target = agent_with(elements, [click, click])
    assert target.click.call_count == 1 and res.notes.startswith("NOT verified")
    gemini = MagicMock()
    gemini.generate_json.return_value = aba.BrowserAction(**click)
    page = MagicMock()
    page.url = "https://company.example/review"
    page.locator.return_value.first.inner_text.return_value = "Review"
    agent = aba.AIBrowserAgent(gemini, {}, {}, max_steps=1)
    with patch.object(aba, "_extract_elements", return_value=elements), patch.object(aba, "check_page_safety"):
        dry, _ = agent.apply_on_page(page, {}, TAILORED, Path("r.pdf"), live=False)
    assert dry.status == "dry_run_ok"
    page.locator.return_value.first.click.assert_not_called()


@pytest.mark.parametrize(
    "element,action",
    [
        ({"tag": "input", "type": "text", "label": "Years of experience with Kubernetes"}, {"action": "fill", "value": "3"}),
        ({"tag": "select", "type": "", "label": "Do you know Kubernetes?", "options": ["Yes", "No"]}, {"action": "select", "value": "Yes"}),
        ({"tag": "input", "type": "radio", "label": "Yes | k8s", "question": "Have you used Kubernetes?"}, {"action": "click"}),
        ({"tag": "input", "type": "checkbox", "label": "I accept the service bond"}, {"action": "click"}),
    ],
)
def test_agent_refuses_unsupported_answers(element, action):
    res, target = agent_with([{"idx": 0, **element}], [{"element_id": 0, **action}])
    assert res.status == "manual" and res.missing_question
    target.fill.assert_not_called()
    target.select_option.assert_not_called()
    target.click.assert_not_called()


def test_a_field_is_not_approved_by_its_name_or_by_an_unrelated_contact_detail():
    from jobpilot.ai_browser_agent import AIBrowserAgent
    from jobpilot.forms import FormAnswerer

    facts = {"experience": {"total_years": "0"}, "personal": {"full_name": "Test Person", "city": "Mysuru"}}
    agent = AIBrowserAgent(gemini=None, profile={}, answers=facts)
    agent._answerer = lambda: FormAnswerer(answers=facts, profile={})
    refused = lambda label, value: bool(agent._unsupported_value({"label": label}, value, {}, ""))
    assert refused("Years of experience with Java | total_experience", "0")
    assert refused("Reference name", "Test Person")
    assert refused("City of your previous employer", "Mysuru")
    assert not refused("Full name", "Test Person")


def test_us_only_wordings_are_not_answered_from_india_facts():
    from jobpilot.forms import _FOREIGN_RE

    assert _FOREIGN_RE.search("Are you legally eligible to work for any employer in the U.S?")
    assert _FOREIGN_RE.search("Do you require sponsorship for employment visa status (e.g. H-1B)?")
    assert not _FOREIGN_RE.search("Are you based in India?")


def test_a_stalled_apply_button_on_a_sign_in_site_asks_you_to_sign_in():
    from jobpilot.ai_browser_agent import _wants_sign_in

    assert _wants_sign_in("https://cutshort.io/job/x", "")
    assert _wants_sign_in("https://example.com/j", "email or mobile number get otp")
    assert not _wants_sign_in("https://example.com/careers", "apply for this role")


def test_the_cookie_helper_never_accepts():
    from jobpilot.platforms.base import _DECLINE_COOKIES_JS

    assert "accept" not in _DECLINE_COOKIES_JS.split("const decline =")[1].split(";")[0].lower()


def test_the_company_website_button_is_not_a_final_submit():
    from jobpilot.ai_browser_agent import _is_final_form_button

    search_box = [{"tag": "input", "type": "text", "label": "Search"}]
    assert not _is_final_form_button("Apply on company website | Apply", search_box)
    assert _is_final_form_button("Apply", search_box)


def test_a_company_website_button_is_clicked_as_a_hand_off_not_a_submit():
    elements = [
        {"idx": 0, "tag": "input", "type": "text", "label": "Search"},
        {"idx": 1, "tag": "button", "type": "button", "label": "Apply on company website | Apply"},
    ]
    gemini = MagicMock()
    gemini.generate_json.return_value = aba.BrowserAction(action="click", element_id=1)
    page = MagicMock()
    page.url = "https://board.example/job"
    page.locator.return_value.first.inner_text.return_value = "AI Engineer"
    agent = aba.AIBrowserAgent(gemini, {}, {}, max_steps=1)
    with patch.object(aba, "_extract_elements", return_value=elements), patch.object(aba.time, "sleep"), patch.object(
        aba, "check_page_safety"
    ):
        result, _ = agent.apply_on_page(page, {}, TAILORED, Path("r.pdf"), live=False)
    assert result.status != "dry_run_ok"
    page.locator.return_value.first.click.assert_called()  # the page does not change, so it may be tried again
    assert not agent._submit_sent


@pytest.mark.parametrize(
    "url,body,fields,wall",
    [
        ("https://ratch.ai/job/x", "AI Engineer", [], True),
        ("https://www.hirist.com/j/x", "AI Engineer", [], True),
        ("https://company.example/job", "Email or mobile number. Get OTP", [], True),
        ("https://company.example/job", "Apply as a guest or log in here", [{"idx": 1, "tag": "input", "type": "text"}], False),
        ("https://notratch.ai/job", "AI Engineer", [], False),
    ],
)
def test_an_apply_button_that_only_opens_sign_in_asks_you_to_sign_in(url, body, fields, wall):
    gemini = MagicMock()
    gemini.generate_json.return_value = aba.BrowserAction(action="click", element_id=0)
    page = MagicMock()
    page.url = url
    page.locator.return_value.first.inner_text.return_value = body
    elements = [{"idx": 0, "tag": "button", "type": "button", "label": "Apply"}, *fields]
    agent = aba.AIBrowserAgent(gemini, {}, {}, max_steps=6)
    with patch.object(aba, "_extract_elements", return_value=elements), patch.object(aba.time, "sleep"), patch.object(
        aba, "check_page_safety"
    ):
        result, _ = agent.apply_on_page(page, {}, TAILORED, Path("r.pdf"), live=False)
    assert result.status in ("manual", "dry_run_ok")
    assert ("sign in to" in result.notes) is wall, result.notes
