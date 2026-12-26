"""Unit tests for LinkedIn, Naukri, Wellfound, and External ATS adapters."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from jobpilot.forms import FormAnswerer
from jobpilot.platforms.external_apply import apply_on_external_site
from jobpilot.platforms.linkedin import LinkedInAdapter
from jobpilot.platforms.naukri import NaukriAdapter
from jobpilot.platforms.wellfound import WellfoundAdapter
from jobpilot.tailor import TailoredContent


def _tailored() -> TailoredContent:
    return TailoredContent(
        cover_note="Built Roomly with React/NestJS and RAG pipelines with LangGraph.",
        email_subject="Application - Asha Rani Verma",
        email_body="Please find my resume attached.",
    )


def _answerer() -> FormAnswerer:
    return FormAnswerer(
        answers={
            "personal": {
                "full_name": "Asha Rani Verma",
                "first_name": "Asha Rani",
                "last_name": "Verma",
                "email": "asha@example.com",
                "phone": "+91-90000-00001",
                "city": "Jaipur",
            },
            "experience": {"total_years": "0"},
            "logistics": {"work_authorization_india": "Yes", "willing_to_relocate": "Yes"},
        },
        profile={"name": "Asha Rani Verma", "skills": ["Python", "RAG", "LangChain"]},
        gemini=MagicMock(),
    )


def test_wellfound_discovery_skips_empty_avatar_company_link_and_cleans_banner(tmp_path: Path) -> None:
    wf_page = MagicMock()
    wf_page.url = "https://wellfound.com/role/r/ai-engineer"
    wf_page.title.return_value = "AI Engineer Jobs"

    job_link = MagicMock()
    job_link.get_attribute.return_value = "/jobs/9000009-ai-engineer"
    job_link.inner_text.return_value = "AI Engineer"

    wf_links = MagicMock()
    wf_links.count.return_value = 1
    wf_links.nth.side_effect = lambda i: job_link

    # Simulated page where compLinks[0] is an empty logo <a> tag and compLinks[1] has company text
    empty_comp = MagicMock(inner_text=lambda **kw: "")
    real_comp = MagicMock(inner_text=lambda **kw: "Kiwi Technologies")
    comp_links = MagicMock()
    comp_links.count.return_value = 2
    comp_links.nth.side_effect = lambda i: [empty_comp, real_comp][i]
    comp_links.first = empty_comp

    no_el = MagicMock(count=lambda: 0, is_visible=lambda **kw: False)
    body_el = MagicMock(inner_text=lambda **kw: "AI Jobs")
    h1_el = MagicMock(count=lambda: 1, inner_text=lambda **kw: "AI Engineer at Kiwi Technologies")
    main_el = MagicMock(
        count=lambda: 1,
        inner_text=lambda **kw: "We read your resume\nDismiss\nReady to interview\nAbout the role\nBuild RAG pipelines.",
    )

    def wf_loc(sel: str):
        if sel == "body":
            return MagicMock(first=body_el)
        if 'a[href*="/jobs/"]' in sel:
            return wf_links
        if "/company/" in sel:
            return comp_links
        if sel in ("h1", "h1, h2"):
            return MagicMock(first=h1_el)
        if sel in ("main", "main, article, body"):
            return MagicMock(first=main_el)
        return MagicMock(first=no_el)

    wf_page.locator.side_effect = wf_loc

    posts = WellfoundAdapter().discover(wf_page, ["AI Engineer"], ["Remote"], 5, {"search": {"target_candidates_per_platform": 1}})
    assert len(posts) == 1
    assert posts[0].company == "Kiwi Technologies"
    assert "We read your resume" not in posts[0].description


def test_wellfound_location_restricted_disabled_modal_returns_skipped(tmp_path: Path) -> None:
    no_el = MagicMock(count=lambda: 0, is_visible=lambda **kw: False)
    apply_btn = MagicMock(count=lambda: 1, is_visible=lambda **kw: True)
    close_btn = MagicMock(count=lambda: 1, is_visible=lambda **kw: True)
    disabled_ta = MagicMock(is_visible=lambda **kw: True, is_disabled=lambda: True)

    wf_dialog = MagicMock(count=lambda: 1, is_visible=lambda **kw: True)
    wf_dialog.inner_text.return_value = (
        "APPLY TO Northwind Technologies\n"
        "This job does not support the locations or timezones for remote work on your profile.\n"
        "What interests you about working for this company?"
    )

    def dialog_loc(sel: str):
        if sel == "textarea":
            return MagicMock(count=lambda: 1, nth=lambda i: disabled_ta)
        if "Close" in sel or "Cancel" in sel:
            return MagicMock(first=close_btn, count=lambda: 1)
        return MagicMock(count=lambda: 0, first=no_el)

    wf_dialog.locator.side_effect = dialog_loc

    wf_page = MagicMock()
    wf_page.url = "https://wellfound.com/jobs/9000008-founding-ai-engineer"
    wf_page.title.return_value = "Founding AI Engineer"

    def wf_loc(sel: str):
        if sel == "body":
            return MagicMock(first=MagicMock(inner_text=lambda **kw: "Founding AI Engineer"))
        if 'text-is("Applied")' in sel:
            return MagicMock(first=no_el)
        if "Apply" in sel:
            return MagicMock(first=apply_btn)
        if "dialog" in sel:
            return MagicMock(first=wf_dialog)
        return MagicMock(first=no_el)

    wf_page.locator.side_effect = wf_loc

    res = WellfoundAdapter().apply(
        wf_page,
        {"url": wf_page.url, "title": "Founding AI Engineer", "company": "Northwind Technologies"},
        _tailored(),
        _answerer(),
        tmp_path / "r.pdf",
        live=True,
    )
    assert res.status == "skipped"
    assert "location" in res.notes.lower()
    close_btn.click.assert_called_once()


_NO_EL = MagicMock(count=lambda: 0, is_visible=lambda **kw: False)
_BARE_DIALOG = 'div[role="dialog"]'


def _wellfound_help_widget() -> MagicMock:
    """The help widget's container on every Wellfound job page: role="dialog", hidden, empty, first in the document."""
    widget = MagicMock(count=lambda: 1, is_visible=lambda **kw: False)
    widget.inner_text.return_value = ""
    widget.locator.side_effect = lambda sel: MagicMock(count=lambda: 0, first=_NO_EL)
    return widget


def _wellfound_job_page(help_widget: MagicMock, form: MagicMock | None) -> MagicMock:
    """A signed-in job page. Dialog selectors resolve as a browser does: first match in document order."""
    apply_btn = MagicMock(count=lambda: 1, is_visible=lambda **kw: True)

    def first_dialog(sel: str) -> MagicMock:
        alternatives = [alt.strip() for alt in sel.split(",")]
        if _BARE_DIALOG in alternatives:
            return help_widget  # matches any role="dialog", and the widget comes before the form
        if form is not None and any(alt.startswith((_BARE_DIALOG, "div.ReactModal__Content")) for alt in alternatives):
            return form
        return _NO_EL

    def page_loc(sel: str) -> MagicMock:
        if sel == "body":
            return MagicMock(first=MagicMock(inner_text=lambda **kw: "AI Engineer"))
        if "dialog" in sel:
            return MagicMock(first=first_dialog(sel))
        if 'text-is("Applied")' in sel:
            return MagicMock(first=_NO_EL)
        if "Apply" in sel:
            return MagicMock(first=apply_btn)
        return MagicMock(first=_NO_EL)

    page = MagicMock()
    page.url = "https://wellfound.com/jobs/9000010-ai-engineer"
    page.title.return_value = "AI Engineer at Quiet Algorithm"
    page.locator.side_effect = page_loc
    page.apply_btn = apply_btn
    return page


def test_wellfound_apply_fills_the_form_not_the_hidden_help_widget_dialog(tmp_path: Path) -> None:
    note_box = MagicMock(is_visible=lambda **kw: True, is_disabled=lambda: False)
    cancel_btn = MagicMock(count=lambda: 1, is_visible=lambda **kw: True)
    send_btn = MagicMock(count=lambda: 1, is_visible=lambda **kw: True, is_disabled=lambda: False)

    form = MagicMock(count=lambda: 1, is_visible=lambda **kw: True)
    form.inner_text.return_value = "APPLY TO\nQuiet Algorithm\nYOUR APPLICATION\nWhat interests you about working for this company?"

    def form_loc(sel: str) -> MagicMock:
        if sel == "textarea":
            return MagicMock(count=lambda: 1, nth=lambda i: note_box)
        if "Close" in sel or "Cancel" in sel:
            return MagicMock(first=cancel_btn, count=lambda: 1)
        if "Send application" in sel:
            return MagicMock(first=send_btn)
        return MagicMock(count=lambda: 0, first=_NO_EL)

    form.locator.side_effect = form_loc
    help_widget = _wellfound_help_widget()
    page = _wellfound_job_page(help_widget, form)

    with patch("jobpilot.platforms.wellfound.time.sleep"):
        res = WellfoundAdapter().apply(
            page,
            {"url": page.url, "title": "AI Engineer", "company": "Quiet Algorithm"},
            _tailored(),
            _answerer(),
            tmp_path / "r.pdf",
            live=False,
        )

    assert res.status == "dry_run_ok", res.notes
    page.apply_btn.click.assert_called_once()
    note_box.fill.assert_called_once_with(_tailored().cover_note)
    send_btn.click.assert_not_called()  # a dry run stops before Submit
    cancel_btn.click.assert_called_once()
    help_widget.locator.assert_not_called()  # the form was never looked for inside the help widget


def test_wellfound_apply_reports_modal_not_opened_when_only_the_help_widget_exists(tmp_path: Path) -> None:
    help_widget = _wellfound_help_widget()
    page = _wellfound_job_page(help_widget, form=None)

    with patch("jobpilot.platforms.wellfound.time.sleep"):
        res = WellfoundAdapter().apply(
            page,
            {"url": page.url, "title": "AI Engineer", "company": "Quiet Algorithm"},
            _tailored(),
            _answerer(),
            tmp_path / "r.pdf",
            live=True,
        )

    assert res.status == "manual"
    assert "modal did not open" in res.notes
    help_widget.locator.assert_not_called()


def test_wellfound_signed_out_signup_form_is_never_filled(tmp_path: Path) -> None:
    name_box = MagicMock(is_visible=lambda **kw: True, is_disabled=lambda: False, input_value=lambda **kw: "")
    name_box.get_attribute.side_effect = lambda attr: {"id": "name", "aria-label": "Full Name"}.get(attr)
    submit_btn = MagicMock(count=lambda: 1, is_visible=lambda **kw: True, is_disabled=lambda: False)

    signup = MagicMock(count=lambda: 1, is_visible=lambda **kw: True)
    signup.inner_text.return_value = (
        "Apply To:\nQuiet Algorithm\nYour Application\n"
        "Complete the fields below or Log in with your account to apply.\n"
        "Full Name*\nEmail*\nSet a Password*\nConfirm Password*"
    )

    def signup_loc(sel: str) -> MagicMock:
        if sel == 'input[type="password"]':
            return MagicMock(count=lambda: 2)
        if 'input[type="text"]' in sel:
            return MagicMock(count=lambda: 1, nth=lambda i: name_box)
        if "submit" in sel:
            return MagicMock(count=lambda: 1, first=submit_btn)
        return MagicMock(count=lambda: 0, first=_NO_EL)

    signup.locator.side_effect = signup_loc
    page = _wellfound_job_page(_wellfound_help_widget(), signup)

    with patch("jobpilot.platforms.wellfound.time.sleep"):
        res = WellfoundAdapter().apply(
            page,
            {"url": page.url, "title": "AI Engineer", "company": "Quiet Algorithm"},
            _tailored(),
            _answerer(),
            tmp_path / "r.pdf",
            live=True,
        )

    assert res.status == "manual"
    assert "requires login" in res.notes.lower()  # the engine's hard-block wording: no AI hand-off
    name_box.fill.assert_not_called()
    submit_btn.click.assert_not_called()


def test_linkedin_closed_and_sdui_external_apply(tmp_path: Path) -> None:
    resume = tmp_path / "resume.pdf"
    resume.write_bytes(b"%PDF-1.4")

    no_el = MagicMock(count=lambda: 0, is_visible=lambda **kw: False)

    # Case 1: Job no longer accepting applications -> skipped
    closed_page = MagicMock()
    closed_page.url = "https://www.linkedin.com/jobs/view/9000000002/"
    closed_page.title.return_value = "Artificial Intelligence Engineer"
    closed_body = MagicMock(inner_text=lambda **kw: "Hirefox AI\nArtificial Intelligence Engineer\nNo longer accepting applications")
    closed_page.locator.side_effect = lambda sel: (
        MagicMock(first=closed_body) if sel == "body" else MagicMock(first=no_el)
    )

    res_closed = LinkedInAdapter().apply(
        closed_page,
        {"url": closed_page.url, "title": "Artificial Intelligence Engineer", "company": "Hirefox AI"},
        _tailored(),
        _answerer(),
        resume,
        live=True,
    )
    assert res_closed.status == "skipped"
    assert "no longer accepting" in res_closed.notes.lower()

    # Case 2: SDUI external apply link (aria-label="Apply on company website" without .jobs-apply-button class)
    ext_page = MagicMock()
    ext_page.url = "https://www.linkedin.com/jobs/view/9000000003/"
    ext_page.title.return_value = "Associate ML Engineer"
    ext_btn = MagicMock(count=lambda: 1, is_visible=lambda **kw: True)
    open_body = MagicMock(inner_text=lambda **kw: "Wonka AI Global\nAssociate ML Engineer\nApply")

    def li_ext_loc(sel: str):
        if sel == "body":
            return MagicMock(first=open_body)
        if "Easy Apply" in sel:
            return MagicMock(first=no_el)
        if "Apply on company" in sel or "/safety/go/" in sel:
            return MagicMock(first=ext_btn)
        return MagicMock(first=no_el)

    ext_page.locator.side_effect = li_ext_loc

    with patch("jobpilot.platforms.linkedin.apply_on_external_site", return_value=SimpleNamespace(status="applied", notes="Ext ok", missing_question="")) as mock_ext:
        res_ext = LinkedInAdapter().apply(
            ext_page,
            {"url": ext_page.url, "title": "Associate ML Engineer", "company": "Wonka AI Global"},
            _tailored(),
            _answerer(),
            resume,
            live=True,
        )
    assert res_ext.status == "applied"
    mock_ext.assert_called_once()


def test_naukri_chatbot_radio_clicks_save_and_verifies_applied(tmp_path: Path) -> None:
    resume = tmp_path / "resume.pdf"
    resume.write_bytes(b"%PDF-1.4")
    no_el = MagicMock(count=lambda: 0, is_visible=lambda **kw: False)

    state = {"answered": False}
    apply_btn = MagicMock(count=lambda: 1, is_visible=lambda **kw: True)
    already_el = MagicMock()
    already_el.count.side_effect = lambda: 1 if state["answered"] else 0
    already_el.is_visible.side_effect = lambda **kw: state["answered"]

    drawer = MagicMock()
    drawer.count.side_effect = lambda: 0 if state["answered"] else 1
    drawer.is_visible.side_effect = lambda **kw: not state["answered"]

    bot_msg = MagicMock(count=lambda: 1, inner_text=lambda **kw: "Are you willing to relocate?")
    opt_yes = MagicMock(inner_text=lambda **kw: "Yes")
    opt_no = MagicMock(inner_text=lambda **kw: "No")
    opts_loc = MagicMock(count=lambda: 2, nth=lambda i: [opt_yes, opt_no][i])
    save_btn = MagicMock(count=lambda: 1, is_visible=lambda **kw: True)

    def _on_save():
        state["answered"] = True

    save_btn.click.side_effect = _on_save

    def drawer_loc(sel: str):
        if "botMsg" in sel:
            return MagicMock(last=bot_msg, count=lambda: 1)
        if "chip" in sel or "radio" in sel:
            return opts_loc
        if "Save" in sel or "Send" in sel:
            return MagicMock(first=save_btn)
        return MagicMock(count=lambda: 0, first=no_el)

    drawer.locator.side_effect = drawer_loc

    nk_page = MagicMock()
    nk_page.url = "https://www.naukri.com/job-listings-555"
    nk_page.title.return_value = "AI Engineer"

    def nk_loc(sel: str):
        if sel == "body":
            return MagicMock(first=MagicMock(inner_text=lambda **kw: "AI Engineer"))
        if "already-applied" in sel:
            return MagicMock(first=already_el)
        if "#apply-button" in sel:
            return MagicMock(first=apply_btn)
        if "chatbot" in sel:
            return MagicMock(first=drawer)
        return MagicMock(first=no_el)

    nk_page.locator.side_effect = nk_loc

    res = NaukriAdapter().apply(
        nk_page,
        {"url": nk_page.url, "title": "AI Engineer", "company": "Acme"},
        _tailored(),
        _answerer(),
        resume,
        live=True,
    )
    assert res.status == "applied"
    opt_yes.click.assert_called_once()
    save_btn.click.assert_called_once()


def test_external_apply_stops_on_image_captcha_and_fills_embedded_iframe(tmp_path: Path) -> None:
    resume = tmp_path / "resume.pdf"
    resume.write_bytes(b"%PDF-1.4")

    # 1. Zoho-style visible image captcha ("Type below image text") must stop cleanly as manual
    class _CaptchaPage:
        url = "https://sampleco.zohorecruit.com/jobs/Careers/1"

        def title(self):
            return "Careers"

        def wait_for_load_state(self, *a, **k):
            pass

        def close(self):
            pass

        def locator(self, sel: str):
            if sel == "body":
                return SimpleNamespace(inner_text=lambda **kw: "Basic Info Type below image text")
            if "iframe" not in sel and ("captcha" in sel.lower() or "image text" in sel.lower()):
                return SimpleNamespace(first=SimpleNamespace(count=lambda: 1, is_visible=lambda **kw: True), count=lambda: 1)
            return SimpleNamespace(first=SimpleNamespace(count=lambda: 0, is_visible=lambda **kw: False), count=lambda: 0)

    cap_page = _CaptchaPage()
    trigger_cap = MagicMock(count=lambda: 1)
    page_with_cap = SimpleNamespace(
        url="https://www.naukri.com/job/1",
        context=SimpleNamespace(
            expect_page=lambda timeout=5000: _ctx_cm(cap_page),
        ),
    )
    res_cap = apply_on_external_site(
        page_with_cap,
        trigger_cap,
        {"url": "https://www.naukri.com/job/1"},
        _tailored(),
        _answerer(),
        resume,
        live=True,
    )
    assert res_cap.status == "manual"
    assert "captcha" in res_cap.notes.lower()


def test_external_apply_fills_embedded_iframe_radios_and_consent_checkbox(tmp_path: Path) -> None:
    resume = tmp_path / "resume.pdf"
    resume.write_bytes(b"%PDF-1.4")

    no_el = MagicMock(count=lambda: 0, is_visible=lambda **kw: False)
    state = {"submitted": False}

    file_inp = MagicMock(count=lambda: 1)
    email_inp = MagicMock(is_visible=lambda **kw: True, input_value=lambda **kw: "", is_disabled=lambda: False)
    email_inp.get_attribute.side_effect = lambda attr: {"name": "email", "aria-label": "Email", "type": "email"}.get(attr)

    consent_cb = MagicMock(is_visible=lambda **kw: True, is_disabled=lambda: False, is_checked=lambda: False)
    consent_cb.get_attribute.side_effect = lambda attr: {"id": "agree_terms", "type": "checkbox", "required": ""}.get(attr)
    consent_lbl = MagicMock(count=lambda: 1, inner_text=lambda **kw: "I agree to the privacy policy")

    submit_btn = MagicMock(count=lambda: 1)
    submit_btn.is_visible.side_effect = lambda **kw: not state["submitted"]
    submit_btn.click.side_effect = lambda: state.__setitem__("submitted", True)

    iframe_root = MagicMock()
    iframe_root.url = "https://boards.greenhouse.io/embed/job_app?token=123"

    def frame_loc(sel: str):
        if "form" not in sel and 'input[type="file"]' in sel:
            return MagicMock(count=lambda: 1, nth=lambda i: file_inp, first=file_inp)
        if 'input:not([type="hidden"])' in sel:
            return MagicMock(count=lambda: 1, nth=lambda i: email_inp)
        if 'input[type="checkbox"]' in sel:
            return MagicMock(count=lambda: 1, nth=lambda i: consent_cb)
        if 'label[for="agree_terms"]' in sel:
            return MagicMock(first=consent_lbl)
        if "Submit" in sel:
            return MagicMock(count=lambda: 1, first=submit_btn)
        if sel == "body":
            return MagicMock(inner_text=lambda **kw: "Thank you for applying!" if state["submitted"] else "Apply", first=MagicMock(inner_text=lambda **kw: "Thank you for applying!" if state["submitted"] else "Apply"))
        return MagicMock(count=lambda: 0, first=no_el)

    iframe_root.locator.side_effect = frame_loc

    # Outer wrapper page has no direct form inputs; the real ATS form lives inside child frame
    outer_page = MagicMock()
    outer_page.url = "https://company.com/careers/ai-engineer"
    outer_page.title.return_value = "Careers"
    outer_page.frames = [outer_page, iframe_root]
    outer_page.locator.side_effect = lambda sel: (
        MagicMock(inner_text=lambda **kw: "Thank you for applying!" if state["submitted"] else "Apply now", first=MagicMock(inner_text=lambda **kw: "Apply now"))
        if sel == "body"
        else MagicMock(count=lambda: 0, first=no_el)
    )

    trigger_btn = MagicMock(count=lambda: 1)
    parent_page = SimpleNamespace(
        url="https://www.naukri.com/job/99",
        context=SimpleNamespace(expect_page=lambda timeout=5000: _ctx_cm(outer_page)),
    )

    res = apply_on_external_site(
        parent_page,
        trigger_btn,
        {"url": "https://www.naukri.com/job/99", "title": "AI Engineer", "company": "Co"},
        _tailored(),
        _answerer(),
        resume,
        live=True,
    )
    assert res.status == "applied"
    file_inp.set_input_files.assert_called_once_with(str(resume))
    email_inp.fill.assert_called_once_with("asha@example.com")
    consent_cb.check.assert_called_once()
    submit_btn.click.assert_called_once()


def test_linkedin_sdui_discovery_ignores_notifications_heading_and_extracts_current_job_id() -> None:
    no_el = MagicMock(count=lambda: 0, is_visible=lambda **kw: False)
    card = MagicMock()
    card.inner_text.return_value = "Applied AI Engineer\nRecruitBots AI\nIndia (Remote)\nEasy Apply"
    card.locator.side_effect = lambda sel: MagicMock(first=no_el)

    cards_loc = MagicMock(count=lambda: 1, nth=lambda i: card)
    h1_notif = MagicMock(count=lambda: 1, inner_text=lambda **kw: "0 notifications")
    main_body = MagicMock(
        count=lambda: 1,
        inner_text=lambda **kw: (
            "0 notifications\n"
            "RecruitBots AI\n"
            "Applied AI Engineer\n"
            "India · 7 hours ago\n"
            "Remote\nFull-time\nEasy Apply\n"
            "About the job\nBuild LangGraph agents and RAG pipelines. Reach jobs@recruitbots.ai."
        ),
    )

    li_page = MagicMock()
    state = {"clicked": False}

    def click_card(**kw):
        state["clicked"] = True

    card.click.side_effect = click_card

    type(li_page).url = property(
        lambda self: "https://www.linkedin.com/jobs/search-results/?currentJobId=9000000006&keywords=AI"
        if state["clicked"]
        else "https://www.linkedin.com/jobs/search-results/?keywords=AI"
    )
    li_page.title.return_value = "AI Engineer Jobs"

    def li_loc(sel: str):
        if "componentkey" in sel:
            return cards_loc
        if sel == "body":
            return MagicMock(first=MagicMock(inner_text=lambda **kw: "AI Jobs"))
        if sel == "main":
            return MagicMock(first=main_body)
        if "h1" in sel or "job-title" in sel:
            return MagicMock(first=h1_notif)
        return MagicMock(first=no_el)

    li_page.locator.side_effect = li_loc

    posts = LinkedInAdapter().discover(
        li_page,
        ["AI Engineer"],
        ["India"],
        5,
        {"platforms": {"linkedin": {"experience_levels": "1,2", "easy_apply_only": True}}, "search": {"target_candidates_per_platform": 1}},
    )
    assert len(posts) == 1
    assert posts[0].url == "https://www.linkedin.com/jobs/view/9000000006/"
    assert posts[0].title == "Applied AI Engineer"
    assert posts[0].company == "RecruitBots AI"
    assert posts[0].recruiter_email == "jobs@recruitbots.ai"
    assert "notifications" not in posts[0].title.lower()


def test_linkedin_easy_apply_checkbox_and_accurate_validation_error(tmp_path: Path) -> None:
    resume = tmp_path / "resume.pdf"
    resume.write_bytes(b"%PDF-1.4")
    no_el = MagicMock(count=lambda: 0, is_visible=lambda **kw: False)

    easy_btn = MagicMock(count=lambda: 1, is_visible=lambda **kw: True)
    next_btn = MagicMock(count=lambda: 1, is_visible=lambda **kw: True)

    cb = MagicMock(is_visible=lambda **kw: True, is_checked=lambda: False)
    cb.get_attribute.side_effect = lambda attr: {"id": "cb_terms", "type": "checkbox"}.get(attr)
    cb_lbl = MagicMock(count=lambda: 1, inner_text=lambda **kw: "I agree to the terms and privacy policy")

    err_el = MagicMock(inner_text=lambda **kw: "Enter a whole number larger than 0")
    errs_loc = MagicMock(count=lambda: 1, nth=lambda i: err_el)

    exp_inp = MagicMock(is_visible=lambda **kw: True, input_value=lambda **kw: "")
    exp_inp.get_attribute.side_effect = lambda attr: {"id": "q_exp", "type": "text", "aria-label": "What is your total experience in years ?"}.get(attr)

    modal = MagicMock(count=lambda: 1, evaluate=lambda js: "INPUT:q_exp:What is your total experience in years ?")

    def modal_loc(sel: str):
        if "Submit application" in sel:
            return MagicMock(first=no_el)
        if 'has-text("Next")' in sel:
            return MagicMock(first=next_btn)
        if "artdeco-inline-feedback--error" in sel or "alert" in sel:
            return errs_loc
        if 'input[type="checkbox"]' in sel:
            return MagicMock(count=lambda: 1, nth=lambda i: cb)
        if 'label[for="cb_terms"]' in sel:
            return MagicMock(first=cb_lbl)
        if 'input[type="text"]' in sel:
            return MagicMock(count=lambda: 1, nth=lambda i: exp_inp)
        return MagicMock(count=lambda: 0, first=no_el)

    modal.locator.side_effect = modal_loc

    page = MagicMock()
    page.url = "https://www.linkedin.com/jobs/view/9000000002/"
    page.title.return_value = "AI Engineer"
    page.locator.side_effect = lambda sel: (
        MagicMock(first=MagicMock(inner_text=lambda **kw: "AI Engineer Easy Apply")) if sel == "body"
        else MagicMock(first=easy_btn) if "Easy Apply" in sel
        else MagicMock(first=modal) if "easy-apply-modal" in sel
        else MagicMock(first=no_el)
    )

    res = LinkedInAdapter().apply(
        page,
        {"url": page.url, "title": "AI Engineer", "company": "Hirefox AI"},
        _tailored(),
        _answerer(),
        resume,
        live=True,
    )
    assert res.status == "manual"
    cb.check.assert_called_once()
    assert res.missing_question == "What is your total experience in years ?"
    assert "expected ctc" not in res.notes.lower()


def _ctx_cm(val):
    class _CM:
        def __enter__(self):
            return SimpleNamespace(value=val)

        def __exit__(self, *args):
            return False

    return _CM()
