"""A click can go through while the browser's answer to it is lost (opencode browser relay hiccup).

On a live run that click may be Submit, so: look at the job page before calling it a failure,
never apply a second time, and never let one site's browser trouble end the whole run.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch


from jobpilot import engine
from jobpilot.browse_bridge import BrowseError, BrowseTimeoutError
from jobpilot.platforms.base import ApplyResult, TailoredContent
from jobpilot.workflow import is_hard_blocked, requeue_retryable_manual_jobs
from tests import test_workflow_lanes_e2e as lanes
from tests.approval_helper import run_approved, say_yes

LOST = "Error: click did not finish within 25 s: the browser stopped answering (the relay or extension may be restarting)"


def _from_a_click(exc: Exception) -> Exception:
    exc.may_submit = True  # what the bridge notes on an error raised by a click or key press
    return exc


def _lost_click() -> Exception:
    return _from_a_click(BrowseError(LOST))


class _RaisingAdapter(lanes._Adapter):
    error: Exception = _lost_click()

    def apply(self, page, job, tailored, form_answerer, resume_path, live=False):
        if not live:
            return ApplyResult(status="dry_run_ok", notes="Filled")
        type(self).calls.append((job["title"], live))
        raise type(self).error


def _run_with_yes(cfg: dict, *, verified: bool) -> tuple[dict, MagicMock]:
    return run_approved(cfg, lambda: _run(cfg, verified=verified))


def _run(cfg: dict, *, verified: bool, agent: MagicMock | None = None) -> tuple[dict, MagicMock]:
    tailored = TailoredContent(cover_note="Note", email_subject="S", email_body="B")
    with patch("jobpilot.engine.BrowserSession", lanes._Session), \
         patch("jobpilot.engine.random_delay"), \
         patch("jobpilot.engine.tailor_for_job", return_value=tailored), \
         patch("jobpilot.engine.build_ats_resume", side_effect=lambda **kw: kw["fallback_resume_path"]), \
         patch("jobpilot.engine.extract_visible_recruiter_email", return_value=""), \
         patch("jobpilot.engine.verify_submission", return_value=verified) as verify, \
         patch.dict("jobpilot.engine.ADAPTERS", {"naukri": _RaisingAdapter}):
        summary = engine.run_pipeline(cfg, live=True, platforms=["naukri"], respect_active_hours=False, gemini=MagicMock())
    return summary, verify


def test_lost_answer_on_a_live_apply_is_checked_on_the_job_page(tmp_path: Path) -> None:
    cfg, tracker, job_id = lanes._setup(tmp_path, ask=False)
    _RaisingAdapter.error = _lost_click()
    summary, verify = _run_with_yes(cfg, verified=True)
    job = tracker.get_job(job_id)
    assert verify.call_count == 1
    assert job["status"] == "applied" and "job page confirms" in job["notes"]
    assert summary["platforms"]["naukri"]["applied"] == 1
    assert _RaisingAdapter.calls == [("AI Eng 1", True)]  # applied to once


def test_unverified_lost_answer_is_never_applied_to_again(tmp_path: Path) -> None:
    cfg, tracker, job_id = lanes._setup(tmp_path, ask=False)
    cfg["ai_browser_agent"] = {"enabled": True}  # the AI agent must not take over either
    _RaisingAdapter.error = _lost_click()
    with patch("jobpilot.engine.AIBrowserAgent") as agent_cls:
        _run_with_yes(cfg, verified=False)
        job = tracker.get_job(job_id)
        assert job["status"] == "manual" and job["lane"] == "you_apply"
        assert job["notes"].startswith("NOT verified") and "before applying again" in job["notes"]
        assert is_hard_blocked(job["notes"])
        agent_cls.return_value.apply_on_page.assert_not_called()

        # Later runs leave it alone, and the automatic retry never picks it up.
        _RaisingAdapter.calls = []
        _run(cfg, verified=False)
        assert _RaisingAdapter.calls == []
    assert requeue_retryable_manual_jobs(tracker, "naukri", max_attempts=5, limit=10) == 0


def test_an_error_before_the_click_stays_an_ordinary_apply_error(tmp_path: Path) -> None:
    cfg, tracker, job_id = lanes._setup(tmp_path, ask=False)
    _RaisingAdapter.error = _from_a_click(BrowseTimeoutError('TimeoutError: No element matches selector "#apply" (waited 5000 ms)'))
    _, verify = _run_with_yes(cfg, verified=True)
    job = tracker.get_job(job_id)
    assert verify.call_count == 0  # nothing was clicked: nothing to verify, and never "applied"
    assert job["status"] == "manual" and "Apply error" in job["notes"] and "NOT verified" not in job["notes"]


def test_dry_run_errors_are_never_verified_as_applied() -> None:
    page, job = MagicMock(), {"id": 1, "url": "https://x.test/j"}
    with patch("jobpilot.engine.verify_submission", return_value=True) as verify:
        result = engine._result_after_apply_error(page, job, _lost_click(), live=False)
    assert verify.call_count == 0 and result.status == "manual" and result.notes.startswith("Apply error")


def test_unverified_note_with_a_retry_word_is_still_not_retried(tmp_path: Path) -> None:
    from jobpilot.tracker import JobTracker

    tracker = JobTracker(tmp_path / "t.db")
    job_id, _ = tracker.upsert_discovered_job("naukri", "https://naukri.com/j9", "AI Eng", "Co", "India", "Python")
    tracker.update_status(job_id=job_id, status="manual", notes="NOT verified: Submit got no answer. (Timeout 5000ms exceeded)")
    assert requeue_retryable_manual_jobs(tracker, None, max_attempts=5, limit=10) == 0
    tracker.update_status(job_id=job_id, status="manual", notes="Apply error: Timeout 5000ms exceeded")
    assert requeue_retryable_manual_jobs(tracker, None, max_attempts=5, limit=10) == 1  # the ordinary case still retries


def test_one_site_failing_to_open_does_not_end_the_run(tmp_path: Path) -> None:
    cfg, tracker, job_id = lanes._setup(tmp_path, ask=False)
    cfg["platforms"]["linkedin"]["enabled"] = True  # a switched-off site is never run

    class _Session:
        def __init__(self, plat, *a, **kw): self.plat = plat
        def __enter__(self):
            if self.plat == "linkedin":
                raise BrowseTimeoutError("TimeoutError: page.goto: Timeout 20000ms exceeded")
            return MagicMock()
        def __exit__(self, *a): pass

    tailored = TailoredContent(cover_note="Note", email_subject="S", email_body="B")
    with patch("jobpilot.engine.BrowserSession", _Session), \
         patch("jobpilot.engine.random_delay"), \
         patch("jobpilot.engine.tailor_for_job", return_value=tailored), \
         patch("jobpilot.engine.build_ats_resume", side_effect=lambda **kw: kw["fallback_resume_path"]), \
         patch("jobpilot.engine.extract_visible_recruiter_email", return_value=""), \
         patch.dict("jobpilot.engine.ADAPTERS", {"linkedin": lanes._Adapter, "naukri": lanes._Adapter}):
        summary = run_approved(cfg, lambda: engine.run_pipeline(
            cfg, live=True, platforms=["linkedin", "naukri"], respect_active_hours=False, gemini=MagicMock()
        ))

    assert "Timeout 20000ms" in summary["platforms"]["linkedin"]["error"]
    assert summary["platforms"]["naukri"]["applied"] == 1 and tracker.get_job(job_id)["status"] == "applied"
    assert (tmp_path / "data" / "daily_summary.md").exists()  # the run was still recorded


# --- external (company) sites: the Submit click itself ---------------------------------------

def _external_submit(tmp_path: Path, *, after: str, error: Exception, monkeypatch) -> ApplyResult:
    from types import SimpleNamespace

    from jobpilot.platforms import external_apply
    from tests import test_external_apply as ext

    monkeypatch.setattr(external_apply.time, "sleep", lambda _s: None)
    resume = tmp_path / "resume.pdf"
    resume.write_bytes(b"%PDF-1.4")
    ext_page = ext._FakeExternalPage("https://careers.acme.test/apply/123", "Apply for AI Engineer. Email. Resume.", after_submit_text=after)
    landed_click = ext_page._submit_loc.click

    def click_then_lose_the_answer():
        if after:
            landed_click()  # the page did change
        raise error

    ext_page._submit_loc.click = click_then_lose_the_answer

    class _Ctx:
        def expect_page(self, timeout=5000):
            class _CM:
                def __enter__(self_cm):
                    return SimpleNamespace(value=ext_page)

                def __exit__(self_cm, *args):
                    return False

            return _CM()

    page = SimpleNamespace(url="https://www.naukri.com/job/123", context=_Ctx())
    return external_apply.apply_on_external_site(
        page, ext._FakeLocator(count=1), {"url": "https://www.naukri.com/job/123", "title": "AI Engineer", "company": "Acme"},
        ext._make_tailored(), ext._make_answerer(), resume, live=True,
    )


def test_external_submit_with_a_lost_answer_counts_when_the_page_confirms(tmp_path: Path, monkeypatch) -> None:
    result = _external_submit(
        tmp_path, after="Thank you for applying! Your application has been received.", error=_lost_click(), monkeypatch=monkeypatch
    )
    assert result.status == "applied" and "Submitted on external site" in result.notes


def test_external_submit_with_a_lost_answer_and_no_confirmation_is_not_verified(tmp_path: Path, monkeypatch) -> None:
    result = _external_submit(tmp_path, after="", error=_lost_click(), monkeypatch=monkeypatch)
    assert result.status == "manual" and result.notes.startswith("NOT verified")
    assert is_hard_blocked(result.notes)  # never retried, never handed to the AI agent
    assert "external site error" not in result.notes.lower()  # that wording is auto-retried


def test_external_submit_that_never_clicked_stays_an_ordinary_error(tmp_path: Path, monkeypatch) -> None:
    error = _from_a_click(BrowseTimeoutError('TimeoutError: No element matches selector "button" (waited 5000 ms)'))
    result = _external_submit(tmp_path, after="", error=error, monkeypatch=monkeypatch)
    assert result.status == "manual" and "External site error" in result.notes and "NOT verified" not in result.notes


# --- the AI browser agent ---------------------------------------------------------------------

def _agent_run(tmp_path: Path, page, decisions: list, *, live: bool = True, max_steps: int = 4, monkeypatch=None):
    from jobpilot import ai_browser_agent as aba

    if monkeypatch is not None:
        monkeypatch.setattr(aba.time, "sleep", lambda _s: None)
    resume = tmp_path / "resume.pdf"
    resume.write_bytes(b"%PDF-1.4")
    gemini = MagicMock()
    gemini.generate_json.side_effect = decisions
    agent = aba.AIBrowserAgent(gemini=gemini, profile={"name": "Asha"}, answers={}, max_steps=max_steps)
    tailored = TailoredContent(cover_note="Note", email_subject="Subj", email_body="Body")
    result, _ = agent.apply_on_page(page, {"title": "AI Engineer", "company": "Acme"}, tailored, resume, live=live)
    return result, gemini


_FORM = [
    {"idx": 0, "tag": "input", "type": "text", "label": "Full Name", "value": "Asha", "required": True},
    {"idx": 1, "tag": "button", "type": "button", "label": "Next", "value": "", "required": False},
]


def test_a_page_that_cannot_be_read_is_not_a_form_that_went_away(tmp_path: Path, monkeypatch) -> None:
    from jobpilot import ai_browser_agent as aba
    from tests.test_ai_browser_agent import _make_fake_page

    # The posting itself says "successfully submitted"; after Next the page can no longer be read.
    wording = aba._CONFIRMATION_PHRASES[0]
    page = _make_fake_page(body_text=f"Apply for AI Engineer. Applications are {wording} in two steps.", elements=_FORM)
    state = {"reads": 0}

    def evaluate(*_a, **_k):
        state["reads"] += 1
        if state["reads"] > 1:
            raise BrowseError("Error: the browser stopped answering")
        return _FORM

    page.evaluate.side_effect = evaluate
    decisions = [aba.BrowserAction(action="click", element_id=1, reason="Next")] + [
        aba.BrowserAction(action="wait", reason="page unreadable")
    ] * 6
    result, _ = _agent_run(tmp_path, page, decisions, monkeypatch=monkeypatch)
    assert result.status != "applied"

    assert aba._extract_elements(page) is None  # unknown, which is not the same as empty
    assert aba._fields_still_present(page) is True
    page.evaluate.side_effect = None
    page.evaluate.return_value = []
    assert aba._extract_elements(page) == [] and aba._fields_still_present(page) is False


def test_an_element_number_from_an_earlier_page_is_never_clicked(tmp_path: Path, monkeypatch) -> None:
    from jobpilot import ai_browser_agent as aba
    from tests.test_ai_browser_agent import _make_fake_page

    page = _make_fake_page(body_text="Apply for AI Engineer", elements=_FORM)
    page.evaluate.side_effect = BrowseError("Error: the browser stopped answering")  # nothing can be read
    decisions = [aba.BrowserAction(action="click", element_id=7, reason="Submit (remembered)")] * 4
    result, _ = _agent_run(tmp_path, page, decisions, live=False, monkeypatch=monkeypatch)
    page.locator.return_value.first.click.assert_not_called()
    assert result.status not in ("applied", "dry_run_ok")


def test_a_submit_click_without_an_answer_never_ends_as_a_plain_failure(tmp_path: Path, monkeypatch) -> None:
    from jobpilot import ai_browser_agent as aba
    from tests.test_ai_browser_agent import _make_fake_page

    form = [_FORM[0], {"idx": 1, "tag": "button", "type": "submit", "label": "Submit application", "value": "", "required": False}]
    page = _make_fake_page(body_text="Apply for AI Engineer", elements=form)
    page.locator.return_value.first.click.side_effect = _lost_click()
    decisions = [aba.BrowserAction(action="click", element_id=1, reason="Submit")] + [
        aba.BrowserAction(action="need_human", reason="nothing happened")
    ] * 4
    result, _ = _agent_run(tmp_path, page, decisions, monkeypatch=monkeypatch)
    assert result.status == "manual" and result.notes.startswith("NOT verified")
    assert is_hard_blocked(result.notes)
    assert page.locator.return_value.first.click.call_count == 1  # and it was not clicked again


def test_a_lost_answer_still_lets_the_receipt_page_count(tmp_path: Path, monkeypatch) -> None:
    from jobpilot import ai_browser_agent as aba
    from tests.test_ai_browser_agent import _make_fake_page

    form = [_FORM[0], {"idx": 1, "tag": "button", "type": "submit", "label": "Submit application", "value": "", "required": False}]
    page = _make_fake_page(body_text="", elements=form)
    state = {"clicked": False}

    def click(*_a, **_k):
        state["clicked"] = True
        page.url = "https://company.example.org/careers/ai-engineer/confirmation"
        raise _lost_click()  # it went through; only the answer was lost

    page.locator.return_value.first.click.side_effect = click
    page.locator.return_value.first.inner_text.side_effect = lambda *_a, **_k: (
        f"Thank you. Your application was {aba._CONFIRMATION_PHRASES[0]}." if state["clicked"] else "Apply for AI Engineer at Acme"
    )
    page.evaluate.side_effect = lambda *_a, **_k: [] if state["clicked"] else form
    decisions = [aba.BrowserAction(action="click", element_id=1, reason="Submit")] + [
        aba.BrowserAction(action="done_applied", reason="receipt shown")
    ] * 3
    result, _ = _agent_run(tmp_path, page, decisions, monkeypatch=monkeypatch)
    assert result.status == "applied"


# --- `python main.py apply <url>`: one job -----------------------------------------------------

URL = "https://www.linkedin.com/jobs/view/999/"


def _approved_single_job(tmp_path: Path) -> dict:
    """A workspace with one LinkedIn job that you said yes to."""
    from jobpilot.tracker import JobTracker
    from tests.test_workflows_integration import _build_workspace

    cfg = _build_workspace(tmp_path)
    cfg["platforms"]["linkedin"]["enabled"] = True
    tracker = JobTracker(tmp_path / "data" / "jobpilot.db")
    job_id, _ = tracker.upsert_discovered_job("linkedin", URL, "AI Eng", "Acme", "Remote", "Python and RAG")
    tracker.update_match(job_id, 90, 0.0, "High", "queued")
    tracker.update_tailored(job_id, "N", "S", "B")
    say_yes(cfg, job_id)
    return cfg


def _single_job(tmp_path: Path, error: Exception, *, verified: bool):
    cfg = _approved_single_job(tmp_path)
    cfg["ai_browser_agent"] = {"enabled": True}
    session = MagicMock()
    session.__enter__.return_value = session
    session.get_or_open_tab.return_value = MagicMock()
    adapter = MagicMock()
    adapter.apply.side_effect = error
    tailored = TailoredContent(cover_note="N", email_subject="S", email_body="B")
    with patch("jobpilot.engine.ChromeCDPSession", return_value=session), \
         patch("jobpilot.engine.tailor_for_job", return_value=tailored), \
         patch("jobpilot.engine.build_ats_resume"), \
         patch("jobpilot.engine.time.sleep"), \
         patch("jobpilot.engine.verify_submission", return_value=verified), \
         patch("jobpilot.engine.AIBrowserAgent") as agent_cls, \
         patch("jobpilot.platforms.linkedin.LinkedInAdapter._extract_sdui_details", return_value=("AI Eng", "Acme", "Remote", "desc")), \
         patch.dict("jobpilot.engine.ADAPTERS", {"linkedin": lambda: adapter}):
        agent_cls.return_value.apply_on_page.return_value = (ApplyResult(status="manual", notes="agent gave up"), "")
        res = engine.run_single_job(cfg, URL, live=True, gemini=MagicMock())
    return res, adapter, agent_cls.return_value.apply_on_page


def test_single_job_lost_answer_is_verified_and_never_sent_to_the_agent(tmp_path: Path) -> None:
    res, adapter, agent_apply = _single_job(tmp_path, _lost_click(), verified=False)
    assert res["status"] == "manual" and res["notes"].startswith("NOT verified")
    assert adapter.apply.call_count == 1
    agent_apply.assert_not_called()  # the agent would open the job again and could submit a second time


def test_single_job_lost_answer_counts_when_the_job_page_confirms(tmp_path: Path) -> None:
    res, _adapter, agent_apply = _single_job(tmp_path, _lost_click(), verified=True)
    assert res["status"] == "applied" and "job page confirms" in res["notes"]
    agent_apply.assert_not_called()


def test_single_job_ordinary_apply_error_is_recorded_not_raised(tmp_path: Path) -> None:
    error = _from_a_click(BrowseTimeoutError('TimeoutError: No element matches selector "#apply" (waited 5000 ms)'))
    res, _adapter, agent_apply = _single_job(tmp_path, error, verified=True)
    assert agent_apply.call_count == 1  # nothing was clicked, so the agent may still try
    assert res["status"] == "manual" and res["notes"] == "agent gave up"


def test_single_job_applied_without_confirmation_is_checked_on_the_job_page(tmp_path: Path) -> None:
    unproven = ApplyResult(status="applied", notes="Submitted on external site, confirmation text not detected; verify on site (u)")
    for verified, expected in ((False, "manual"), (True, "applied")):
        root = tmp_path / str(verified)
        root.mkdir()
        cfg = _approved_single_job(root)
        session = MagicMock()
        session.__enter__.return_value = session
        adapter = MagicMock()
        adapter.apply.return_value = unproven
        tailored = TailoredContent(cover_note="N", email_subject="S", email_body="B")
        with patch("jobpilot.engine.ChromeCDPSession", return_value=session), \
             patch("jobpilot.engine.tailor_for_job", return_value=tailored), \
             patch("jobpilot.engine.build_ats_resume"), \
             patch("jobpilot.engine.time.sleep"), \
             patch("jobpilot.engine.verify_submission", return_value=verified) as verify, \
             patch("jobpilot.platforms.linkedin.LinkedInAdapter._extract_sdui_details", return_value=("AI Eng", "Acme", "Remote", "desc")), \
             patch.dict("jobpilot.engine.ADAPTERS", {"linkedin": lambda: adapter}):
            res = engine.run_single_job(cfg, URL, live=True, gemini=MagicMock())
        assert verify.call_count == 1 and res["status"] == expected
        assert ("NOT verified" in res["notes"]) is (not verified)


# --- a page that cannot be read is neither proof nor "no confirmation" -----------------------

def _external_with_unreadable_page(tmp_path: Path, monkeypatch, *, fail_from_read: int, body: str):
    """Run an external submit where body reads fail from the n-th read on (1-based)."""
    from types import SimpleNamespace

    from jobpilot.platforms import external_apply
    from tests import test_external_apply as ext

    monkeypatch.setattr(external_apply.time, "sleep", lambda _s: None)
    resume = tmp_path / "resume.pdf"
    resume.write_bytes(b"%PDF-1.4")
    ext_page = ext._FakeExternalPage("https://careers.acme.test/apply/123", body)
    reads = {"n": 0, "armed": False}
    real = external_apply._read_body_lower

    def read(page):
        if not reads["armed"]:
            return real(page)
        reads["n"] += 1
        return None if reads["n"] >= fail_from_read else real(page)

    monkeypatch.setattr(external_apply, "_read_body_lower", read)
    reads["armed"] = True

    class _Ctx:
        def expect_page(self, timeout=5000):
            class _CM:
                def __enter__(self_cm):
                    return SimpleNamespace(value=ext_page)

                def __exit__(self_cm, *args):
                    return False

            return _CM()

    page = SimpleNamespace(url="https://www.naukri.com/job/123", context=_Ctx())
    result = external_apply.apply_on_external_site(
        page, ext._FakeLocator(count=1), {"url": "https://www.naukri.com/job/123", "title": "AI Engineer", "company": "Acme"},
        ext._make_tailored(), ext._make_answerer(), resume, live=True,
    )
    return result, ext_page


def test_external_submit_is_not_clicked_without_a_readable_baseline(tmp_path: Path, monkeypatch) -> None:
    # The form already says "we will get back to you": with no baseline that would look like a new receipt.
    result, ext_page = _external_with_unreadable_page(
        tmp_path, monkeypatch, fail_from_read=1, body="Apply for AI Engineer. We will get back to you. Thank you for applying."
    )
    assert ext_page._submit_loc.clicked is False
    assert result.status == "manual" and "nothing was sent" in result.notes and "NOT verified" not in result.notes


def test_external_page_unreadable_after_submit_is_not_verified(tmp_path: Path, monkeypatch) -> None:
    result, ext_page = _external_with_unreadable_page(tmp_path, monkeypatch, fail_from_read=3, body="Apply for AI Engineer. Email. Resume.")
    assert ext_page._submit_loc.clicked is True
    assert result.status == "manual" and result.notes.startswith("NOT verified") and is_hard_blocked(result.notes)
    assert "confirmation not detected" not in result.notes  # that wording is retried automatically


def test_agent_done_applied_needs_a_readable_page(tmp_path: Path, monkeypatch) -> None:
    from jobpilot import ai_browser_agent as aba
    from tests.test_ai_browser_agent import _make_fake_page

    wording = aba._CONFIRMATION_PHRASES[0]
    page = _make_fake_page(body_text=f"Apply for AI Engineer. Thank you for applying: forms are {wording} in two steps.", elements=_FORM)
    state = {"reads": 0}

    def evaluate(*_a, **_k):
        state["reads"] += 1
        if state["reads"] > 1:
            raise BrowseError("Error: the browser stopped answering")
        return _FORM

    page.evaluate.side_effect = evaluate
    decisions = [
        aba.BrowserAction(action="click", element_id=1, reason="Next"),
        aba.BrowserAction(action="done_applied", reason="thank you shown"),
    ] + [aba.BrowserAction(action="need_human", reason="stuck")] * 3
    result, _ = _agent_run(tmp_path, page, decisions, monkeypatch=monkeypatch)
    assert result.status != "applied"


def test_agent_does_not_click_live_when_the_page_text_cannot_be_read(tmp_path: Path, monkeypatch) -> None:
    from jobpilot import ai_browser_agent as aba
    from tests.test_ai_browser_agent import _make_fake_page

    page = _make_fake_page(body_text="", elements=_FORM)
    page.locator.return_value.first.inner_text.side_effect = BrowseError("Error: the browser stopped answering")
    decisions = [aba.BrowserAction(action="click", element_id=1, reason="Next")] * 4
    result, _ = _agent_run(tmp_path, page, decisions, monkeypatch=monkeypatch)
    page.locator.return_value.first.click.assert_not_called()
    assert result.status != "applied"


def test_agent_never_clicks_submit_again_after_an_unanswered_submit(tmp_path: Path, monkeypatch) -> None:
    from jobpilot import ai_browser_agent as aba
    from tests.test_ai_browser_agent import _make_fake_page

    form = [_FORM[0], {"idx": 1, "tag": "button", "type": "submit", "label": "Submit application", "value": "", "required": False}]
    page = _make_fake_page(body_text="Apply for AI Engineer", elements=form)  # the form stays on screen
    clicks = {"n": 0}

    def click(*_a, **_k):
        clicks["n"] += 1
        if clicks["n"] == 1:
            raise _lost_click()  # it may have gone through

    page.locator.return_value.first.click.side_effect = click
    # The model would happily press Submit again on every later step.
    decisions = [aba.BrowserAction(action="click", element_id=1, reason="Submit")] * 8
    result, gemini = _agent_run(tmp_path, page, decisions, max_steps=8, monkeypatch=monkeypatch)
    assert clicks["n"] == 1  # one application at most
    assert gemini.generate_json.call_count == 1  # after that the agent only watches the page
    assert result.status == "manual" and result.notes.startswith("NOT verified")


def test_single_job_refuses_a_job_that_may_already_be_submitted(tmp_path: Path) -> None:
    from jobpilot.tracker import JobTracker
    from tests.test_workflows_integration import _build_workspace

    cfg = _build_workspace(tmp_path)
    tracker = JobTracker(tmp_path / "data" / "jobpilot.db")
    url = "https://www.linkedin.com/jobs/view/123/"
    job_id, _ = tracker.upsert_discovered_job("linkedin", url, "AI Eng", "Acme", "Remote", "Python")
    note = "NOT verified: Submit was clicked but no confirmation was seen. Check your email or the site before applying again."
    tracker.update_status(job_id=job_id, status="manual", notes=note)
    resume = tmp_path / "data" / "resume.pdf"

    for live in (True, False):  # a dry run would put the row back in the queue for the next live run
        with patch("jobpilot.engine.ChromeCDPSession") as cdp:
            res = engine.run_single_job(cfg, url, resume_path=resume, live=live, gemini=MagicMock())
        cdp.assert_not_called()
        assert res["status"] == "manual" and "may already have been submitted" in res["notes"]
        row = tracker.get_job(job_id)
        assert row["status"] == "manual" and row["notes"] == note
