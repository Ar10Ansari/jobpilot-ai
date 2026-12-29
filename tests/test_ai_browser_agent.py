"""Unit tests for jobpilot.ai_browser_agent and periodic profile sync."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

from jobpilot.ai_browser_agent import AIBrowserAgent, BrowserAction, extract_visible_recruiter_email
from jobpilot.platforms.base import TailoredContent


def _make_fake_page(body_text: str = "Apply for AI Engineer", mailtos: list[str] | None = None, elements: list[dict] | None = None):
    page = MagicMock()
    page.url = "https://company.example.org/careers/ai-engineer"
    page.title.return_value = "AI Engineer - Careers"
    loc = MagicMock()
    loc.inner_text.return_value = body_text
    loc.first.inner_text.return_value = body_text
    loc.first.is_visible.return_value = False
    page.locator.return_value = loc
    page.eval_on_selector_all.return_value = mailtos or []
    page.evaluate.return_value = elements or []
    return page


def test_extract_visible_recruiter_email_filters_noise():
    page = _make_fake_page(
        body_text="Contact noreply@company.io or talent@acme-ai.io for details. logo@2x.png",
        mailtos=["mailto:support@linkedin.com"],
    )
    assert extract_visible_recruiter_email(page) == "talent@acme-ai.io"


def test_extract_visible_recruiter_email_prefers_valid_mailto():
    page = _make_fake_page(
        body_text="Send resume to hr@startup.ai",
        mailtos=["mailto:recruiter@startup.ai?subject=AI%20Engineer"],
    )
    assert extract_visible_recruiter_email(page) == "recruiter@startup.ai"


def test_ai_browser_agent_dry_run_stops_before_final_submit(tmp_path: Path):
    resume = tmp_path / "resume.pdf"
    resume.write_bytes(b"%PDF-1.4")
    page = _make_fake_page(
        elements=[
            {"idx": 0, "tag": "input", "type": "text", "label": "Full Name", "value": "", "required": True},
            {"idx": 1, "tag": "button", "type": "submit", "label": "Submit Application", "value": "", "required": False},
        ]
    )
    gemini = MagicMock()
    gemini.generate_json.side_effect = [
        BrowserAction(action="fill", element_id=0, value="Asha Devi Rao", reason="Fill name"),
        BrowserAction(action="click", element_id=1, reason="Submit form"),
    ]
    agent = AIBrowserAgent(gemini=gemini, profile={"name": "Asha Devi Rao"}, answers={}, max_steps=5)
    tailored = TailoredContent(cover_note="Note", email_subject="Subj", email_body="Body")
    result, _ = agent.apply_on_page(page, {"title": "AI Engineer", "company": "Acme"}, tailored, resume, live=False)
    assert result.status == "dry_run_ok"
    assert "Submit Application" in result.notes


def test_ai_browser_agent_live_applies_and_extracts_email(tmp_path: Path):
    resume = tmp_path / "resume.pdf"
    resume.write_bytes(b"%PDF-1.4")
    page = _make_fake_page(
        body_text="Apply for AI Engineer. Questions? Email hiring@acme.ai",
        elements=[
            {"idx": 0, "tag": "input", "type": "file", "label": "Resume", "value": "", "required": True},
            {"idx": 1, "tag": "button", "type": "submit", "label": "Submit Application", "value": "", "required": False},
        ],
    )
    gemini = MagicMock()
    gemini.generate_json.side_effect = [
        BrowserAction(action="upload_file", element_id=0, reason="Upload resume"),
        BrowserAction(action="click", element_id=1, reason="Submit application"),
        BrowserAction(action="done_applied", reason="Submitted", recruiter_email="hiring@acme.ai"),
    ]
    # The page only confirms after the Submit click (the model's 2nd decision) has been carried out.
    body = page.locator.return_value.first.inner_text
    body.side_effect = lambda *a, **k: (
        "You have applied to this role. Questions? Email hiring@acme.ai"
        if gemini.generate_json.call_count >= 2
        else "Apply for AI Engineer. Questions? Email hiring@acme.ai"
    )
    agent = AIBrowserAgent(gemini=gemini, profile={"name": "Asha Devi Rao"}, answers={}, max_steps=5)
    tailored = TailoredContent(cover_note="Note", email_subject="Subj", email_body="Body")
    result, email = agent.apply_on_page(page, {"title": "AI Engineer", "company": "Acme"}, tailored, resume, live=True)
    assert result.status == "applied"
    assert email == "hiring@acme.ai"


def test_ai_browser_agent_need_human_preserves_missing_question(tmp_path: Path):
    resume = tmp_path / "resume.pdf"
    resume.write_bytes(b"%PDF-1.4")
    page = _make_fake_page(elements=[])
    gemini = MagicMock()
    gemini.generate_json.return_value = BrowserAction(
        action="need_human",
        reason="Missing required question",
        missing_question="What is your expected CTC?",
    )
    agent = AIBrowserAgent(gemini=gemini, profile={"name": "Asha"}, answers={}, max_steps=3)
    tailored = TailoredContent(cover_note="Note", email_subject="Subj", email_body="Body")
    result, _ = agent.apply_on_page(page, {"title": "AI Engineer", "company": "Acme"}, tailored, resume, live=True)
    assert result.status == "manual"
    assert result.missing_question == "What is your expected CTC?"


def test_save_learned_answer_persists_and_updates_form_answerer(tmp_path: Path):
    import yaml
    from jobpilot.forms import FormAnswerer
    from jobpilot.self_trainer import save_learned_answer

    answers_file = tmp_path / "answers.yaml"
    answers_file.write_text("personal:\n  full_name: Asha\n", encoding="utf-8")
    fa = FormAnswerer(answers={"personal": {"full_name": "Asha"}}, profile={"name": "Asha"})

    saved = save_learned_answer(answers_file, "Are you comfortable with 6 days working?", "Yes", form_answerer=fa)
    assert saved == "Yes"
    reloaded = yaml.safe_load(answers_file.read_text(encoding="utf-8"))
    assert reloaded["custom_questions"]["are you comfortable with 6 days working"] == "Yes"
    assert fa.answer_question("Are you comfortable with 6 days working?") == "Yes"


def test_extract_visible_recruiter_email_ignores_candidate_self_email():
    page = _make_fake_page(
        body_text="Logged in as asha.rao@example.com. Send resume to hr@acme-ai.io",
        mailtos=["mailto:asha.rao@example.com"],
    )
    assert extract_visible_recruiter_email(page, ignore_emails={"asha.rao@example.com"}) == "hr@acme-ai.io"
    page_only_self = _make_fake_page(
        body_text="Candidate email: asha.rao@example.com",
        mailtos=["mailto:asha.rao@example.com"],
    )
    assert extract_visible_recruiter_email(page_only_self, ignore_emails={"asha.rao@example.com"}) == ""


def test_ai_browser_agent_blocks_linkedin_did_you_finish_applying_yes(tmp_path: Path):
    resume = tmp_path / "resume.pdf"
    resume.write_bytes(b"%PDF-1.4")
    page = _make_fake_page(
        body_text="Did you finish applying on the company website? Yes No",
        elements=[
            {"idx": 0, "tag": "button", "type": "button", "label": "Yes", "value": "", "required": False},
        ],
    )
    page.url = "https://www.linkedin.com/jobs/view/9000000101"
    gemini = MagicMock()
    gemini.generate_json.return_value = BrowserAction(action="click", element_id=0, reason="Confirm applied")
    agent = AIBrowserAgent(gemini=gemini, profile={"name": "Asha Devi Rao"}, answers={}, max_steps=3)
    tailored = TailoredContent(cover_note="Note", email_subject="Subj", email_body="Body")
    result, _ = agent.apply_on_page(page, {"title": "AI Engineer", "company": "XCaliber"}, tailored, resume, live=True)
    assert result.status == "manual"
    assert "Did you finish applying" in result.notes


def _claim_run(tmp_path: Path, body_text: str, button: str, reason: str):
    resume = tmp_path / "resume.pdf"
    resume.write_bytes(b"%PDF-1.4")
    page = _make_fake_page(
        body_text=body_text,
        elements=[{"idx": 0, "tag": "button", "type": "submit", "label": button, "value": "", "required": False}],
    )
    gemini = MagicMock()
    gemini.generate_json.side_effect = [
        BrowserAction(action="click", element_id=0, reason="Apply"),
        BrowserAction(action="done_applied", reason=reason),
    ]
    agent = AIBrowserAgent(gemini=gemini, profile={"name": "Asha Devi Rao"}, answers={}, max_steps=5)
    tailored = TailoredContent(cover_note="Note", email_subject="Subj", email_body="Body")
    result, _ = agent.apply_on_page(page, {"title": "AI Engineer", "company": "Acme"}, tailored, resume, live=True)
    return result


def test_ai_browser_agent_does_not_trust_an_applied_claim_the_page_does_not_back(tmp_path: Path):
    result = _claim_run(tmp_path, "AI Engineer at Acme. Apply now. About the job.", "Submit Application", "Submitted")
    assert result.status == "manual"
    assert "no confirmation" in result.notes


def test_ai_browser_agent_treats_company_site_redirect_as_unfinished(tmp_path: Path):
    # Naukri shows "Applied" once its company-site button is clicked; the real form is elsewhere.
    result = _claim_run(
        tmp_path,
        "AI Engineer\nSiemens Healthineers\nApplicants: 100+\nApplied\nEarly Applicant",
        "Apply on company site",
        "The page indicates that you were redirected to the company website to complete the application process",
    )
    assert result.status == "manual"
    assert "completion on company page" in result.notes


def test_ai_browser_agent_dry_run_stops_before_one_click_apply_on_job_boards(tmp_path: Path):
    # On Naukri "Apply" / "I am interested" IS the submission, so a dry run must not click it.
    resume = tmp_path / "resume.pdf"
    resume.write_bytes(b"%PDF-1.4")
    tailored = TailoredContent(cover_note="Note", email_subject="Subj", email_body="Body")
    for label in ("Apply", "I am interested", "Apply now"):
        page = _make_fake_page(
            body_text="AI Engineer\nWalk-in drive",
            elements=[{"idx": 0, "tag": "button", "type": "button", "label": label, "value": "", "required": False}],
        )
        page.url = "https://www.naukri.com/job-listings-ai-engineer-acme-hyderabad-2-to-6-years-900000000102"
        gemini = MagicMock()
        gemini.generate_json.return_value = BrowserAction(action="click", element_id=0, reason="Start the application")
        agent = AIBrowserAgent(gemini=gemini, profile={"name": "Asha"}, answers={}, max_steps=4)
        result, _ = agent.apply_on_page(page, {"title": "AI Engineer", "company": "Acme"}, tailored, resume, live=False)
        assert result.status == "dry_run_ok", (label, result.status, result.notes)
        assert label in result.notes
        assert gemini.generate_json.call_count == 1  # stopped at the first click, did not carry on


def test_ai_browser_agent_ignores_confirmation_wording_that_was_on_the_page_from_the_start(tmp_path: Path):
    resume = tmp_path / "resume.pdf"
    resume.write_bytes(b"%PDF-1.4")
    page = _make_fake_page(body_text="Programmer\nRetain a copy of the successfully submitted application form.", elements=[])
    gemini = MagicMock()
    gemini.generate_json.return_value = BrowserAction(action="need_human", reason="Offline form", missing_question="Post it?")
    agent = AIBrowserAgent(gemini=gemini, profile={"name": "Asha"}, answers={}, max_steps=3)
    tailored = TailoredContent(cover_note="Note", email_subject="Subj", email_body="Body")
    result, _ = agent.apply_on_page(page, {"title": "Programmer", "company": "BHU"}, tailored, resume, live=True)
    assert result.status == "manual"  # not "applied" at step 1
    assert gemini.generate_json.call_count == 1


def test_ai_browser_agent_never_reports_applied_from_a_dry_run(tmp_path: Path):
    resume = tmp_path / "resume.pdf"
    resume.write_bytes(b"%PDF-1.4")
    page = _make_fake_page(body_text="Thank you for applying to Acme! Please complete the form below.", elements=[])
    gemini = MagicMock()
    gemini.generate_json.return_value = BrowserAction(action="done_applied", reason="Page says thank you for applying")
    agent = AIBrowserAgent(gemini=gemini, profile={"name": "Asha"}, answers={}, max_steps=3)
    tailored = TailoredContent(cover_note="Note", email_subject="Subj", email_body="Body")
    result, _ = agent.apply_on_page(page, {"title": "AI Engineer", "company": "Acme"}, tailored, resume, live=False)
    assert result.status == "manual"
    assert "dry run" in result.notes


def _two_page_run(tmp_path: Path, after_body: str, after_elements: list, decisions: list):
    resume = tmp_path / "resume.pdf"
    resume.write_bytes(b"%PDF-1.4")
    form = [
        {"idx": 0, "tag": "input", "type": "text", "label": "Full Name", "value": "Asha", "required": True},
        {"idx": 1, "tag": "button", "type": "button", "label": "Apply Now", "value": "", "required": False},
    ]
    page = _make_fake_page(body_text="", elements=form)
    gemini = MagicMock()
    gemini.generate_json.side_effect = decisions
    clicked = lambda: gemini.generate_json.call_count >= 1  # noqa: E731 - the first decision is the click

    def body(*_a, **_k):
        if clicked():
            page.url = "https://company.example.org/careers/ai-engineer/confirmation"
            return after_body
        return "Apply for AI Engineer at Acme"

    page.locator.return_value.first.inner_text.side_effect = body
    page.evaluate.side_effect = lambda *_a, **_k: after_elements if clicked() else form
    agent = AIBrowserAgent(gemini=gemini, profile={"name": "Asha"}, answers={}, max_steps=4)
    tailored = TailoredContent(cover_note="Note", email_subject="Subj", email_body="Body")
    result, _ = agent.apply_on_page(page, {"title": "AI Engineer", "company": "Acme"}, tailored, resume, live=True)
    return result, gemini


def test_ai_browser_agent_counts_a_receipt_page_whatever_the_submit_button_was_called(tmp_path: Path):
    result, gemini = _two_page_run(
        tmp_path, "Thank you for applying to Acme.", [],
        [BrowserAction(action="click", element_id=1, reason="Send the application")],
    )
    assert result.status == "applied", result.notes
    assert gemini.generate_json.call_count == 1


def test_ai_browser_agent_does_not_take_a_form_intro_for_a_receipt(tmp_path: Path):
    next_form = [{"idx": 0, "tag": "input", "type": "email", "label": "Email", "value": "", "required": True}]
    result, gemini = _two_page_run(
        tmp_path, "Thank you for applying to Acme! Please complete the form below.", next_form,
        [
            BrowserAction(action="click", element_id=1, reason="Open the form"),
            BrowserAction(action="need_human", reason="Needs an answer", missing_question="Notice period?"),
        ],
    )
    assert result.status == "manual", result.notes
    assert gemini.generate_json.call_count == 2


def _guard_run(tmp_path: Path, elements: list, decision: BrowserAction, *, live: bool, url: str = ""):
    resume = tmp_path / "resume.pdf"
    resume.write_bytes(b"%PDF-1.4")
    page = _make_fake_page(body_text="Apply for AI Engineer", elements=elements)
    if url:
        page.url = url
    gemini = MagicMock()
    gemini.generate_json.return_value = decision
    agent = AIBrowserAgent(gemini=gemini, profile={"name": "Asha"}, answers={}, max_steps=3)
    tailored = TailoredContent(cover_note="Note", email_subject="Subj", email_body="Body")
    result, _ = agent.apply_on_page(page, {"title": "AI Engineer", "company": "Acme"}, tailored, resume, live=live)
    return result, gemini


_NAME = {"idx": 0, "tag": "input", "type": "text", "label": "Full Name", "value": "", "required": True}


def test_dry_run_stops_before_a_submit_input_whose_text_is_in_value(tmp_path: Path):
    submit = {"idx": 1, "tag": "input", "type": "submit", "label": "", "value": "Submit Application", "required": False}
    result, gemini = _guard_run(tmp_path, [_NAME, submit], BrowserAction(action="click", element_id=1, reason="Send"), live=False)
    assert result.status == "manual" and "no field was filled in" in result.notes and "Submit Application" in result.notes
    assert gemini.generate_json.call_count == 1
    submit["filled"] = True  # as the page reports it once a box holds something
    result, _ = _guard_run(tmp_path, [_NAME, submit], BrowserAction(action="click", element_id=1, reason="Send"), live=False)
    assert result.status == "dry_run_ok" and "Submit Application" in result.notes


def test_dry_run_stops_before_a_forms_final_apply_button(tmp_path: Path):
    apply_btn = {"idx": 1, "tag": "button", "type": "button", "label": "Apply", "value": "", "required": False, "filled": True}
    result, gemini = _guard_run(tmp_path, [_NAME, apply_btn], BrowserAction(action="click", element_id=1, reason="Send"), live=False)
    assert result.status == "dry_run_ok" and gemini.generate_json.call_count == 1


def test_agent_never_clicks_account_controls_or_types_passwords(tmp_path: Path):
    email = {"idx": 0, "tag": "input", "type": "email", "label": "Email", "value": "", "required": True}
    pw = {"idx": 1, "tag": "input", "type": "password", "label": "Create password", "value": "", "required": True}
    for label in ("Create account", "Register", "Sign in", "Send OTP", "Apply with LinkedIn"):
        btn = {"idx": 2, "tag": "button", "type": "button", "label": label, "value": "", "required": False}
        for live in (False, True):
            result, gemini = _guard_run(tmp_path, [email, pw, btn], BrowserAction(action="click", element_id=2, reason="Go on"), live=live)
            assert result.status == "manual" and "requires login/account creation" in result.notes, (label, live, result.notes)
            assert gemini.generate_json.call_count == 1
    result, _ = _guard_run(tmp_path, [email, pw], BrowserAction(action="fill", element_id=1, value="x", reason="Set password"), live=True)
    assert result.status == "manual" and "requires login/account creation" in result.notes


def test_agent_login_stop_is_a_hard_block_not_a_question(tmp_path: Path):
    decision = BrowserAction(action="need_human", reason="Blocked", missing_question="Login / account creation required on external site")
    result, _ = _guard_run(tmp_path, [], decision, live=True)
    assert result.status == "manual" and "requires login/account creation" in result.notes
    assert not (result.missing_question or "").strip()
