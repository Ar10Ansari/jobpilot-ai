"""TDD tests for universal apply (LinkedIn external, Zoho, Google Forms, careers tables, radio/combobox), pagination, JD-tailored ATS CV, and Indeed/Internshala adapters."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from jobpilot.ats_resume import render_jake_onepage_tex
from jobpilot.config import load_config
from jobpilot.engine import run_pipeline
from jobpilot.forms import FormAnswerer, ManualRequiredError
from jobpilot.platforms.base import ApplyResult, JobPosting
from jobpilot.platforms.external_apply import (
    _is_non_application_form,
    apply_on_external_site,
)
from jobpilot.platforms.linkedin import LinkedInAdapter, build_linkedin_search_url
from jobpilot.platforms.naukri import NaukriAdapter, build_naukri_search_url
from jobpilot.tailor import TailoredContent, tailor_for_job


def _profile() -> dict:
    return {
        "name": "Asha Rani Verma",
        "email": "asha@example.com",
        "phone": "+91-90000-00001",
        "location": "Jaipur, Rajasthan, India",
        "links": [
            "linkedin.com/in/asha-verma-example",
            "github.com/asha-example",
            "asha-portfolio.example.app",
            "roomly.example.app",
        ],
        "summary": "AI Engineer with a B.S. in Computer Science building RAG, LangChain, and LangGraph applications.",
        "skills": [
            "Python",
            "TypeScript",
            "SQL",
            "LangChain",
            "LangGraph",
            "Retrieval-Augmented Generation (RAG)",
            "LLM APIs",
            "Prompt Engineering",
            "NestJS",
            "PostgreSQL",
            "React",
        ],
        "experience": [
            {
                "role": "Freelance AI Content Automation Specialist",
                "company": "Self-employed",
                "duration": "Apr 2024 – Present",
                "highlights": ["Produced AI-generated marketing assets using generative image models."],
            }
        ],
        "projects": [
            {
                "name": "Roomly",
                "tech_stack": ["React", "TypeScript", "NestJS", "PostgreSQL", "Prisma"],
                "highlights": [
                    "Built full-stack room booking app with NestJS 11 REST API and 12-model Prisma schema.",
                    "Implemented deterministic 5-dimension matching engine and RS256 JWT authentication.",
                ],
            }
        ],
        "education": [
            {
                "degree": "Bachelor of Science (B.S.) in Computer Science",
                "institution": "Example State University",
                "year": "Jul 2019 – May 2023",
            }
        ],
        "certifications": ["Applied Machine Learning with Generative AI, Example Academy, Feb 2025 – Jan 2026."],
    }


def _answers() -> dict:
    return {
        "personal": {
            "full_name": "Asha Rani Verma",
            "first_name": "Asha Rani",
            "last_name": "Verma",
            "email": "asha@example.com",
            "phone": "+91-90000-00001",
            "city": "Jaipur",
            "state": "Rajasthan",
            "country": "India",
            "country_code": "+91",
            "salutation": "Mr.",
            "linkedin_url": "https://linkedin.com/in/asha-verma-example",
            "github_url": "https://github.com/asha-example",
            "portfolio_url": "https://asha-portfolio.example.app",
        },
        "experience": {
            "total_years": "0",
            "relevant_years": "0",
            "python_years": "1",
            "sql_years": "1",
            "ml_years": "1",
            "is_fresher": "Yes",
        },
        "compensation": {"current_ctc_lpa": "0", "expected_ctc_lpa": "Negotiable"},
        "availability": {
            "notice_period": "Immediate",
            "notice_period_days": "0",
            "serving_notice_period": "No",
            "available_immediately": "Yes",
            "earliest_start_date": "Immediate",
        },
        "logistics": {
            "willing_to_relocate": "Yes",
            "preferred_locations": "Remote, Mumbai, Chennai, Kolkata, Nagpur, Jaipur",
            "work_authorization_india": "Yes",
            "require_visa_sponsorship": "No",
        },
        "education": {
            "highest_degree": "B.S. Computer Science",
            "branch_of_study": "Computer Science",
            "graduation_year": "2023",
        },
    }


def test_smart_forms_handles_graduation_status_skill_familiarity_notice_and_city_options() -> None:
    ans = FormAnswerer(answers=_answers(), profile=_profile(), gemini=MagicMock())

    assert (
        ans.answer_question(
            "Have you completed your Graduation?",
            options=["Yes, already complete in 2026 or earlier", "Will complete in 2027", "Will complete in 2028"],
        )
        == "Yes, already complete in 2026 or earlier"
    )
    assert ans.answer_question("Are you familiar with Python programming?", options=["Yes", "No"]) == "Yes"
    assert ans.answer_question("Are you familiar with LangGraph?", options=["Yes", "No"]) == "Yes"
    with pytest.raises(ManualRequiredError):  # Flowise is not on the resume: no blanket "Yes"
        ans.answer_question(
            "Do you have knowledge/Experience with Python, Langchain, Langfuse, Flowise, vector DB, Rag, AI Agent ?",
            options=["Yes", "No"],
        )
    assert (
        ans.answer_question(
            "Year of graduation or Equivalent ?",
            options=["I am in my final year", "2026", "2025", "2024", "2023", "Before 2023"],
        )
        == "2023"
    )
    assert ans.answer_question("Undergraduate Institution Name", options=["IIT Bombay", "OTHER"]) == "OTHER"
    assert ans.answer_question("Position Applied For", options=["Python & GenAI Developer"], job_context={"title": "Python & GenAI Developer"}) == "Python & GenAI Developer"
    with pytest.raises(ManualRequiredError):
        ans.answer_question("Are you familiar with Kubernetes?", options=["Yes", "No"])
    with pytest.raises(ManualRequiredError):
        ans.answer_question("Are you willing to work for 2 years' service agreement?")

    assert ans.answer_question("Are you currently on notice period?", options=["Yes", "No"]) == "No"
    assert ans.answer_question("Branch of Study*", options=["-None-", "Mechanical", "Computer Science"]) == "Computer Science"
    assert ans.answer_question("Salutation", options=["-None-", "Mr.", "Ms."]) == "Mr."
    assert (
        ans.answer_question(
            "How do you know about job vacancy?",
            options=["Select", "Naukri", "Employee Referral"],
            job_context={"platform": "naukri"},
        )
        == "Naukri"
    )
    assert ans.answer_question("Current City", options=["Bengaluru", "Jaipur, Rajasthan"]) == "Jaipur, Rajasthan"
    assert ans.answer_question("Phone Number (without country code)") == "9000000001"


def test_tailor_and_ats_resume_customize_summary_for_every_qualified_job() -> None:
    cfg = load_config()
    assert int((cfg.get("matching") or {}).get("tailor_resume_min_score", 99)) <= 65

    mock_gemini = MagicMock()
    mock_gemini.generate_json.return_value = TailoredContent(
        cover_note="Tailored note highlighting RAG and LangGraph.",
        email_subject="Application for AI Engineer",
        email_body="Dear Team...",
        tailored_summary="AI Engineer (B.S. CS '24) specializing in RAG, LangGraph, LangChain, and NestJS APIs.",
        resume_highlights=["Engineered Roomly backend with NestJS 11 REST APIs and 12-model Prisma schema."],
    )
    job = {
        "title": "AI Engineer (RAG & LangGraph)",
        "company": "Acme AI",
        "location": "Remote",
        "description": "Looking for LangGraph, RAG, and NestJS engineer.",
    }
    tailored = tailor_for_job(job, _profile(), gemini=mock_gemini, exclude_terms=["Initech"])
    assert "LangGraph" in tailored.tailored_summary
    tex = render_jake_onepage_tex(_profile(), job, tailored)
    # The CV prints only the resume's own summary and bullets; AI-written text stays out of it.
    assert "specializing in RAG, LangGraph" not in tex
    assert "Engineered Roomly backend" not in tex


def test_non_application_lead_form_is_rejected() -> None:
    assert _is_non_application_form("GET A FREE QUOTE", "Name\nPhone\nEmail Id\nMessage\nGET A FREE QUOTE") is True
    assert _is_non_application_form("Sign Up", "Subscribe to our newsletter") is True
    assert _is_non_application_form("Submit Application", "First Name\nEmail\nResume") is False


def test_build_search_urls_support_multi_page_pagination() -> None:
    li_p2 = build_linkedin_search_url("AI Engineer", "India", easy_apply=False, page_num=2)
    assert "start=25" in li_p2
    assert "f_AL" not in li_p2

    nk_p2 = build_naukri_search_url("AI Engineer", "India", experience=0, page_num=2)
    assert "-2" in nk_p2 and "experience=0" in nk_p2


def test_linkedin_external_modal_continue_redirects_and_submits_radios() -> None:
    """LinkedIn non-EasyApply 'Share your profile? -> Continue' modal opens company ATS form with radios & submits."""

    class _MockEl:
        def __init__(self, *, tag="INPUT", attrs=None, text="", val="", checked=False, visible=True):
            self.tag = tag
            self._attrs = attrs or {}
            self._text = text
            self._val = val
            self._checked = checked
            self._visible = visible
            self.filled = []
            self.uploaded = []
            self.clicked = 0
            self.selected = []

        @property
        def first(self):
            return self

        def count(self):
            return 1

        def nth(self, _i):
            return self

        def is_visible(self, timeout=0):
            return self._visible

        def is_checked(self):
            return self._checked

        def get_attribute(self, k):
            return self._attrs.get(k)

        def inner_text(self, timeout=0):
            return self._text

        def input_value(self, timeout=0):
            return self._val

        def fill(self, v):
            self._val = v
            self.filled.append(v)

        def click(self, **kw):
            self.clicked += 1
            self._checked = True

        def check(self, **kw):
            self._checked = True

        def set_input_files(self, p):
            self.uploaded.append(p)

        def select_option(self, label=None, **kw):
            self.selected.append(label)

        def evaluate(self, _js, _arg=None):
            return self._attrs.get("_label", "")

        def locator(self, sub):
            if sub == "option":
                return _ListLoc([_MockEl(text="Select code"), _MockEl(text="India (+91)")])
            return _MockEl(visible=False)

    class _ListLoc:
        def __init__(self, items):
            self._items = items

        @property
        def first(self):
            return self._items[0] if self._items else _EmptyLoc()

        def count(self):
            return len(self._items)

        def nth(self, i):
            return self._items[i]

        def is_visible(self, timeout=0):
            return bool(self._items and self._items[0].is_visible())

    class _EmptyLoc:
        @property
        def first(self):
            return self

        def count(self):
            return 0

        def is_visible(self, timeout=0):
            return False

    name_in = _MockEl(attrs={"id": "name_field", "name": "name_field", "_label": "Full Name"})
    email_in = _MockEl(attrs={"id": "email_field", "name": "email_field", "type": "email", "_label": "Email"})
    code_sel = _MockEl(tag="SELECT", attrs={"id": "phone_number_field_code", "aria-label": "Phone Number country code"})
    phone_in = _MockEl(attrs={"id": "phone_number_field_number", "name": "phone_number_field_number", "_label": "Phone number"})
    radio_yes = _MockEl(attrs={"id": "notice_yes", "name": "is_on_notice", "type": "radio", "value": "Yes", "_label": "Are you on notice period?"})
    radio_no = _MockEl(attrs={"id": "notice_no", "name": "is_on_notice", "type": "radio", "value": "No", "_label": "Are you on notice period?"})
    file_in = _MockEl(attrs={"id": "resume_field", "type": "file"})
    submit_btn = _MockEl(tag="BUTTON", text="Submit Application")

    class _ExtPage:
        def __init__(self):
            self.url = "https://talent.hirefox.ai/careers/ai-engineer/apply/"
            self.frames = []
            self.closed = False
            self._body = "Apply for AI Engineer"

            orig_click = submit_btn.click

            def _sub_click(**kw):
                orig_click(**kw)
                self._body = "Thank you for applying! Your application has been submitted."

            submit_btn.click = _sub_click

        def wait_for_load_state(self, *a, **kw):
            pass

        def close(self):
            self.closed = True

        def evaluate(self, js, arg=None):
            if "input[type=\"radio\"]" in str(js):
                return []
            return ""

        def locator(self, sel):
            if sel == "body":
                return _MockEl(text=self._body)
            if 'input[type="file"]' in sel and "form" not in sel:
                return _ListLoc([file_in])
            if "form input" in sel:
                return _ListLoc([name_in, email_in, phone_in])
            if 'input[type="radio"]' in sel:
                return _ListLoc([radio_yes, radio_no])
            if sel == "select":
                return _ListLoc([code_sel])
            if "not([type=\"hidden\"])" in sel:
                return _ListLoc([name_in, email_in, phone_in])
            if "Submit" in sel:
                return submit_btn
            if "label[for=" in sel:
                if "notice_yes" in sel:
                    return _MockEl(text="Yes")
                if "notice_no" in sel:
                    return _MockEl(text="No")
            return _EmptyLoc()

    ext_page = _ExtPage()

    class _ContinueBtn:
        def __init__(self):
            self.clicked = False

        @property
        def first(self):
            return self

        def count(self):
            return 1

        def is_visible(self, timeout=0):
            return True

        def get_attribute(self, k):
            if k == "href":
                return "https://www.linkedin.com/safety/go/?url=https%3A%2F%2Ftalent.hirefox.ai%2Fcareers%2Fai-engineer%2Fapply%2F"
            return ""

        def click(self):
            self.clicked = True

    cont_btn = _ContinueBtn()

    class _Ctx:
        def __init__(self):
            self.calls = 0

        def expect_page(self, timeout=5000):
            self.calls += 1
            call_no = self.calls

            class _CM:
                def __enter__(self_cm):
                    if call_no == 1:
                        raise TimeoutError("Share your profile modal opened in same tab instead of new tab")
                    return SimpleNamespace(value=ext_page)

                def __exit__(self_cm, *args):
                    return False

            return _CM()

    li_page = MagicMock()
    li_page.url = "https://www.linkedin.com/jobs/view/9000000007/"
    li_page.title.return_value = "Hirefox AI"
    li_page.context = _Ctx()
    li_page.frames = []

    apply_btn = _MockEl(tag="BUTTON", text="Apply", attrs={"aria-label": "Apply on company website"})

    def li_locator(sel):
        if sel == "body":
            return _MockEl(text="Hirefox AI\nApply on company website")
        if "Easy Apply" in sel:
            return _EmptyLoc()
        if "Apply on company" in sel or "jobs-apply-button" in sel:
            return apply_btn
        if "Continue" in sel:
            return cont_btn
        return _EmptyLoc()

    li_page.locator.side_effect = li_locator

    resume = Path(__file__).resolve().parent.parent / "data" / "resume.pdf"
    with patch("jobpilot.platforms.linkedin.check_page_safety"), patch("jobpilot.platforms.external_apply.check_page_safety"), patch("jobpilot.platforms.external_apply.time.sleep"), patch("jobpilot.platforms.linkedin.time.sleep"):
        res = LinkedInAdapter().apply(
            page=li_page,
            job={"url": "https://www.linkedin.com/jobs/view/9000000007/", "title": "AI Engineer", "company": "Hirefox AI", "platform": "linkedin"},
            tailored=TailoredContent(cover_note="Note", email_subject="Subj", email_body="Body"),
            form_answerer=FormAnswerer(_answers(), _profile(), gemini=MagicMock()),
            resume_path=resume,
            live=True,
        )

    assert res.status == "applied", res
    assert radio_no.is_checked() is True
    assert code_sel.selected == ["India (+91)"]
    assert phone_in.filled == ["9000000001"]


def test_indeed_and_internshala_adapters_registered_and_functional(tmp_path: Path) -> None:
    from jobpilot.platforms import ADAPTERS
    from jobpilot.platforms.indeed import IndeedAdapter
    from jobpilot.platforms.internshala import InternshalaAdapter

    assert "indeed" in ADAPTERS
    assert "internshala" in ADAPTERS
    assert IndeedAdapter.platform == "indeed"
    assert InternshalaAdapter.platform == "internshala"

    # When new portal is not yet signed in, run_pipeline skips it cleanly without blocking signed-in portals.
    cfg = {
        "_project_root": str(tmp_path),
        "candidate": {"resume_path": "data/resume.pdf", "profile_path": "data/profile.json", "answers_path": "data/answers.yaml"},
        "search": {"roles": ["AI Engineer"], "locations": ["Remote"], "max_jobs_per_query": 2},
        "matching": {"min_match_score": 65, "max_years_experience": 1},
        "platforms": {"indeed": {"enabled": True, "daily_cap": 5}},
        "safety": {"min_delay_seconds": 0, "max_delay_seconds": 0},
        "storage": {"db_path": "data/jobpilot.db", "log_path": "data/run.log", "daily_summary_path": "data/daily_summary.md"},
    }
    (tmp_path / "data").mkdir(parents=True, exist_ok=True)
    (tmp_path / "data" / "resume.pdf").write_bytes(b"%PDF-1.4\n")
    (tmp_path / "data" / "profile.json").write_text('{"name":"Asha Rani Verma","skills":["Python"]}', encoding="utf-8")
    (tmp_path / "data" / "answers.yaml").write_text("personal:\n  email: a@b.com\n", encoding="utf-8")

    class _FakeSess:
        def __init__(self, *a, **k): pass
        def __enter__(self): return MagicMock()
        def __exit__(self, *a): pass

    with (
        patch("jobpilot.engine.BrowserSession", _FakeSess),
        patch("jobpilot.engine.check_site_login", return_value=(False, "Not signed in to Indeed")),
        patch("jobpilot.engine.needs_profile_refresh", return_value=False),
    ):
        summary = run_pipeline(cfg, live=False, platforms=["indeed"], check_logins=True, respect_active_hours=False, gemini=MagicMock())
    assert summary["platforms"]["indeed"]["logged_in"] is False
    assert summary["halted_by_safety"] is False


def test_external_apply_handles_careers_directory_and_google_form_and_zoho_lyte(tmp_path: Path) -> None:
    from jobpilot.platforms.external_apply import _find_job_link_on_careers_page, _fill_external_form

    # 1. Careers directory row matcher selects the Python Developer AI row over Devops row
    class _FakeRow:
        def __init__(self, txt, btn):
            self._txt = txt
            self._btn = btn

        def inner_text(self, timeout=0):
            return self._txt

        def locator(self, _sel):
            return SimpleNamespace(first=self._btn, count=lambda: 1)

    devops_btn = SimpleNamespace(name="devops_apply", count=lambda: 1)
    ai_btn = SimpleNamespace(name="ai_apply", count=lambda: 1)
    rows = [_FakeRow("JobID-1 Devops Engineer Apply", devops_btn), _FakeRow("JobID-2 Python Developer - LLM Apply", ai_btn)]
    fake_careers = MagicMock()
    fake_careers.locator.return_value = SimpleNamespace(count=lambda: len(rows), nth=lambda i: rows[i])
    chosen = _find_job_link_on_careers_page(fake_careers, {"title": "Python Developer - LLM Tooling"})
    assert chosen is ai_btn

    # 2. Google Form [role="listitem"] handler fills text, radio, listbox option, and submits
    ans_map = _answers()
    ans_map["logistics"]["how_soon"] = "Immediate"
    name_inp = MagicMock(is_visible=lambda timeout=0: True, input_value=lambda timeout=0: "", count=lambda: 1)
    yes_radio = MagicMock(get_attribute=lambda k: "Yes" if k == "aria-label" else "", inner_text=lambda timeout=0: "Yes", count=lambda: 1)
    opt_naukri = MagicMock(inner_text=lambda timeout=0: "Naukri", count=lambda: 1)
    lb = MagicMock(is_visible=lambda timeout=0: True, count=lambda: 1)

    class _Item:
        def __init__(self, heading, mode):
            self._heading = heading
            self._mode = mode

        def inner_text(self, timeout=0):
            return self._heading

        def locator(self, sel):
            if sel == '[role="heading"]':
                return SimpleNamespace(first=SimpleNamespace(inner_text=lambda timeout=0: self._heading, count=lambda: 1), count=lambda: 1)
            if "not([type=\"hidden\"])" in sel and self._mode == "text":
                return SimpleNamespace(first=name_inp, count=lambda: 1)
            if '[role="radio"]' in sel and self._mode == "radio":
                return SimpleNamespace(count=lambda: 1, nth=lambda i: yes_radio)
            if '[role="listbox"]' in sel and self._mode == "listbox":
                return SimpleNamespace(first=lb, count=lambda: 1)
            return SimpleNamespace(first=SimpleNamespace(count=lambda: 0, is_visible=lambda timeout=0: False), count=lambda: 0)

    g_items = [
        _Item("FULL NAME*", "text"),
        _Item("HOW DO YOU KNOW ABOUT JOB VACANCY ?", "listbox"),
        _Item("HAVE YOU COMPLETED YOUR GRADUATION ?", "radio"),
    ]
    g_page = MagicMock()
    g_page.url = "https://docs.google.com/forms/d/e/test/viewform"
    g_page._submitted = False
    sub_btn = MagicMock(is_visible=lambda timeout=0: True, count=lambda: 1)

    def _g_sub():
        g_page._submitted = True

    sub_btn.click.side_effect = _g_sub

    def _g_loc(sel):
        if sel == '[role="listitem"]':
            return SimpleNamespace(count=lambda: len(g_items), nth=lambda i: g_items[i])
        if sel == "div[role=\"option\"]:visible":
            return SimpleNamespace(count=lambda: 1, nth=lambda i: opt_naukri)
        if "Submit" in sel:
            return SimpleNamespace(last=sub_btn, count=lambda: 1)
        if sel == "body":
            txt = "Your response has been recorded." if g_page._submitted else "Candidate Form"
            body_el = SimpleNamespace(inner_text=lambda timeout=0: txt, count=lambda: 1)
            return SimpleNamespace(first=body_el, inner_text=lambda timeout=0: txt, count=lambda: 1)
        return SimpleNamespace(count=lambda: 0, first=SimpleNamespace(count=lambda: 0, is_visible=lambda timeout=0: False))

    g_page.locator.side_effect = _g_loc
    resume = tmp_path / "r.pdf"
    resume.write_bytes(b"%PDF")
    with patch("jobpilot.platforms.external_apply.time.sleep"):
        ok, notes, _ = _fill_external_form(
            g_page,
            {"platform": "naukri", "title": "AI Dev"},
            TailoredContent(cover_note="Note", email_subject="Subj", email_body="Body"),
            FormAnswerer(ans_map, _profile(), gemini=MagicMock()),
            resume,
        )
    assert ok is True, notes
    name_inp.fill.assert_called_with("Asha Rani Verma")
    opt_naukri.click.assert_called_once()
    yes_radio.click.assert_called_once()


def test_external_apply_handles_zoho_recruit_lyte_dropdown_and_lyte_button(tmp_path: Path) -> None:
    from jobpilot.platforms.external_apply import _fill_external_form

    class _ZohoPage:
        def __init__(self):
            self.url = "https://careers.acme.zohorecruit.in/jobs/Careers/123/AI-Intern"
            self.frames = []
            self._submitted = False
            self._open_dd = None

            self.sal_opt_mr = MagicMock(inner_text=lambda timeout=0: "Mr.")
            self.sal_opt_mr.click.side_effect = lambda: setattr(self, "_sal_val", "Mr.")
            self.sal_opt_ms = MagicMock(inner_text=lambda timeout=0: "Ms.")
            self._sal_val = "-None-"

            self.sal_dd = MagicMock(
                is_visible=lambda timeout=0: True,
                inner_text=lambda timeout=0: self._sal_val,
                evaluate=lambda _js, _arg=None: "Salutation*",
                get_attribute=lambda k: "true" if k in ("required", "aria-required") else "",
            )
            self.sal_dd.click.side_effect = lambda: setattr(self, "_open_dd", "sal")

            self.branch_opt_cs = MagicMock(inner_text=lambda timeout=0: "Computer Science")
            self.branch_opt_cs.click.side_effect = lambda: setattr(self, "_branch_val", "Computer Science")
            self._branch_val = "-None-"

            self.branch_dd = MagicMock(
                is_visible=lambda timeout=0: True,
                inner_text=lambda timeout=0: self._branch_val,
                evaluate=lambda _js, _arg=None: "Branch of Study*",
                get_attribute=lambda k: "true" if k in ("required", "aria-required") else "",
            )
            self.branch_dd.click.side_effect = lambda: setattr(self, "_open_dd", "branch")

            self.email_in = MagicMock(
                is_visible=lambda timeout=0: True,
                input_value=lambda timeout=0: "",
                get_attribute=lambda k: {"type": "email", "name": "rec-form_email"}.get(k, ""),
                evaluate=lambda _js, _arg=None: "Email",
            )

            self.submit_lyte = MagicMock(
                is_visible=lambda timeout=0: True,
                inner_text=lambda timeout=0: "Submit Application",
                get_attribute=lambda _k: "",
                count=lambda: 1,
            )
            self.submit_lyte.click.side_effect = lambda **kw: setattr(self, "_submitted", True)

        def evaluate(self, _js, _arg=None):
            return ""

        def locator(self, sel):
            if sel == "body":
                txt = "Your application has been submitted successfully." if self._submitted else "Zoho Recruit Form"
                return SimpleNamespace(first=SimpleNamespace(inner_text=lambda timeout=0: txt, count=lambda: 1), count=lambda: 1)
            if sel == "lyte-dropdown":
                dds = [self.sal_dd, self.branch_dd]
                return SimpleNamespace(count=lambda: len(dds), nth=lambda i: dds[i])
            if "lyte-drop-item" in sel:
                opts = [self.sal_opt_mr, self.sal_opt_ms] if self._open_dd == "sal" else [self.branch_opt_cs]
                return SimpleNamespace(count=lambda: len(opts), nth=lambda i: opts[i])
            if "not([type=\"hidden\"])" in sel:
                return SimpleNamespace(count=lambda: 1, nth=lambda _i: self.email_in)
            if "Submit Application" in sel or ("lyte-button" in sel and "Submit" in sel):
                return SimpleNamespace(first=self.submit_lyte, last=self.submit_lyte, count=lambda: 1, is_visible=lambda timeout=0: True, inner_text=lambda timeout=0: "Submit Application", get_attribute=lambda _k: "")
            return SimpleNamespace(count=lambda: 0, nth=lambda _i: MagicMock(count=lambda: 0), first=SimpleNamespace(count=lambda: 0, is_visible=lambda timeout=0: False), last=SimpleNamespace(count=lambda: 0, is_visible=lambda timeout=0: False))

    zp = _ZohoPage()
    resume = tmp_path / "r.pdf"
    resume.write_bytes(b"%PDF")
    with patch("jobpilot.platforms.external_apply.time.sleep"):
        ok, notes, _ = _fill_external_form(
            zp,
            {"platform": "naukri", "title": "AI Intern"},
            TailoredContent(cover_note="Note", email_subject="Subj", email_body="Body"),
            FormAnswerer(_answers(), _profile(), gemini=MagicMock()),
            resume,
        )
    assert ok is True, notes
    zp.sal_opt_mr.click.assert_called_once()
    zp.branch_opt_cs.click.assert_called_once()
    zp.email_in.fill.assert_called_with(_answers()["personal"]["email"])
    zp.submit_lyte.click.assert_called_once()


def test_linkedin_ai_search_fallback_and_closed_external_posting(tmp_path: Path) -> None:
    from jobpilot.platforms.external_apply import apply_on_external_site

    # 1. External closed job returns skipped instead of polluting manual
    closed_page = MagicMock()
    closed_page.url = "https://candidateportal.ceipal.com/job-details/closed123"
    closed_page.frames = []
    closed_page.context = None
    closed_page.locator.side_effect = lambda sel: (
        SimpleNamespace(
            first=SimpleNamespace(inner_text=lambda timeout=0: "We are no longer accepting new profiles for this position.", count=lambda: 1),
            inner_text=lambda timeout=0: "We are no longer accepting new profiles for this position.",
            count=lambda: 1,
        )
        if sel == "body"
        else SimpleNamespace(count=lambda: 0, first=SimpleNamespace(count=lambda: 0, is_visible=lambda timeout=0: False))
    )
    res_closed = apply_on_external_site(
        closed_page,
        MagicMock(),
        {"url": "https://linkedin.com/jobs/view/1", "title": "AI Engineer", "company": "Acme"},
        TailoredContent(cover_note="n", email_subject="s", email_body="b"),
        FormAnswerer(_answers(), _profile(), gemini=MagicMock()),
        tmp_path / "r.pdf",
        live=True,
    )
    assert res_closed.status == "skipped"

    # 2. LinkedIn AI search fallback navigates to /jobs/search-results/?keywords=AI+Engineer+India
    visited: list[str] = []
    li_pg = MagicMock()
    li_pg.url = "https://www.linkedin.com/jobs/search-results/?keywords=AI%20Engineer"

    def _goto(u, **_kw):
        visited.append(u)
        if "AI+Engineer+India" in u or "AI%20Engineer%20India" in u:
            li_pg.url = "https://www.linkedin.com/jobs/search-results/?keywords=AI%20Engineer%20India&currentJobId=9000000004"
        else:
            li_pg.url = "https://www.linkedin.com/jobs/search-results/?keywords=AI%20Engineer"

    li_pg.goto.side_effect = _goto
    card = MagicMock()
    card.get_attribute.side_effect = lambda k: "job-card-component-ref-9000000004" if k == "componentkey" else ""
    card.inner_text.return_value = "AI Platform Engineer\nDwellco\nIndia"
    card.locator.return_value = SimpleNamespace(first=SimpleNamespace(count=lambda: 0, get_attribute=lambda _k: "", inner_text=lambda timeout=0: ""))

    def _li_loc(sel):
        if "job-card-component-ref-" in sel and "India" in li_pg.url:
            return SimpleNamespace(count=lambda: 1, nth=lambda _i: card)
        if "top-card" in sel or "h1" in sel:
            return SimpleNamespace(first=SimpleNamespace(count=lambda: 1, inner_text=lambda timeout=0: "AI Platform Engineer", get_attribute=lambda _k: ""))
        if "company-name" in sel:
            return SimpleNamespace(first=SimpleNamespace(count=lambda: 1, inner_text=lambda timeout=0: "Dwellco", get_attribute=lambda _k: ""))
        if "global-nav__me" in sel or "me-menu" in sel or "feed/update" in sel:
            return SimpleNamespace(first=SimpleNamespace(count=lambda: 1, is_visible=lambda timeout=0: True, get_attribute=lambda _k: ""), count=lambda: 1)
        return SimpleNamespace(count=lambda: 0, first=SimpleNamespace(count=lambda: 0, is_visible=lambda timeout=0: False, get_attribute=lambda _k: "", inner_text=lambda timeout=0: ""))

    li_pg.locator.side_effect = _li_loc
    li_pg.evaluate.return_value = ("AI Platform Engineer", "Dwellco", "India", "Build RAG agents")

    with (
        patch("jobpilot.platforms.linkedin.check_page_safety"),
        patch("jobpilot.platforms.linkedin.time.sleep"),
        patch.object(LinkedInAdapter, "_ensure_logged_in"),
    ):
        found = LinkedInAdapter().discover(
            li_pg,
            ["AI Engineer"],
            ["India"],
            2,
            {"search": {"max_pages_per_query": 1, "target_candidates_per_platform": 1}, "platforms": {"linkedin": {"easy_apply_only": False}}},
        )
    assert len(found) == 1
    assert any("search-results" in u and "India" in u for u in visited)

