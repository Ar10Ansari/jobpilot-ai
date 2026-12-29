"""Engine-level tests for the three lanes: auto, review (approve then submit), and you-apply kits."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

from jobpilot.engine import run_pipeline
from jobpilot.forms import FreeTextAnswer
from jobpilot.platforms.base import ApplyResult, TailoredContent
from jobpilot.tracker import JobTracker
from tests.approval_helper import run_approved, say_yes
from tests.test_workflows_integration import _build_workspace

QUESTION = "Describe a project you are proud of"


class _Adapter:
    """Adapter whose form has one free-text question (when ask=True) and records every call."""

    calls: list[tuple[str, bool]] = []
    ask = True
    result_status = "applied"
    result_notes = "Submitted"

    def iter_discover(self, *a, **kw):
        return iter(())

    def apply(self, page, job, tailored, form_answerer, resume_path, live=False):
        from jobpilot.forms import ManualRequiredError

        type(self).calls.append((job["title"], live))
        if type(self).ask:
            try:
                form_answerer.answer_question(QUESTION)
            except ManualRequiredError as exc:
                return ApplyResult(status="manual", notes=str(exc), missing_question=exc.question)
        if not live:
            return ApplyResult(status="dry_run_ok", notes="Dry run filled 3 field(s)")
        return ApplyResult(status=type(self).result_status, notes=type(self).result_notes)


class _Session:
    def __init__(self, *a, **kw): pass
    def __enter__(self): return MagicMock()
    def __exit__(self, *a): pass


def _setup(tmp_path: Path, *, ask: bool, status: str = "applied", notes: str = "Submitted") -> tuple[dict, JobTracker, int]:
    cfg = _build_workspace(tmp_path, daily_cap=5)
    cfg["ai_browser_agent"] = {"enabled": False}
    tracker = JobTracker(tmp_path / "data" / "jobpilot.db")
    job_id, _ = tracker.upsert_discovered_job("naukri", "https://naukri.com/j1", "AI Eng 1", "Co1", "India", "Python")
    tracker.update_match(job_id, 90, 0.0, "High", "queued")
    _Adapter.calls, _Adapter.ask, _Adapter.result_status, _Adapter.result_notes = [], ask, status, notes
    return cfg, tracker, job_id


def _run(cfg: dict) -> dict:
    tailored = TailoredContent(cover_note="Note", email_subject="S", email_body="B")
    answer = FreeTextAnswer(answer="I built Nestaro.", can_answer_from_profile=True)
    with patch("jobpilot.engine.BrowserSession", _Session), \
         patch("jobpilot.engine.random_delay"), \
         patch("jobpilot.engine.tailor_for_job", return_value=tailored), \
         patch("jobpilot.engine.build_ats_resume", side_effect=lambda **kw: kw["fallback_resume_path"]), \
         patch("jobpilot.engine.extract_visible_recruiter_email", return_value=""), \
         patch("jobpilot.forms.call_json_checked", return_value=answer), \
         patch.dict("jobpilot.engine.ADAPTERS", {"naukri": _Adapter}):
        return run_pipeline(cfg, live=True, platforms=["naukri"], respect_active_hours=False, gemini=MagicMock())


def test_an_approved_job_without_ai_answers_is_submitted(tmp_path: Path) -> None:
    cfg, tracker, job_id = _setup(tmp_path, ask=False)
    summary = run_approved(cfg, lambda: _run(cfg))
    job = tracker.get_job(job_id)
    assert job["status"] == "applied" and job["lane"] == "auto"
    assert _Adapter.calls == [("AI Eng 1", False), ("AI Eng 1", True)]  # filled for you to see, then sent
    assert summary["platforms"]["naukri"]["applied"] == 1


def test_review_lane_holds_ai_answers_then_submits_after_approval(tmp_path: Path) -> None:
    cfg, tracker, job_id = _setup(tmp_path, ask=True)

    summary = _run(cfg)
    job = tracker.get_job(job_id)
    assert job["status"] == "review" and job["lane"] == "review" and job["approved"] == 0
    assert json.loads(job["review_answers"]) == [{"question": QUESTION, "answer": "I built Nestaro."}]
    # The form is only filled. Never a live submit without your yes.
    assert _Adapter.calls == [("AI Eng 1", False)]
    assert summary["platforms"]["naukri"]["review"] == 1
    assert summary["platforms"]["naukri"]["applied"] == 0
    assert "Waiting For Your Approval" in (tmp_path / "data" / "daily_summary.md").read_text(encoding="utf-8")

    # Not approved yet: another live run leaves it alone.
    _Adapter.calls = []
    _run(cfg)
    assert _Adapter.calls == []

    say_yes(cfg, job_id)
    _run(cfg)
    job = tracker.get_job(job_id)
    assert job["status"] == "applied" and job["lane"] == "review"
    assert _Adapter.calls == [("AI Eng 1", True)]


def test_with_the_review_lane_off_an_unseen_ai_answer_still_stops_the_application(tmp_path: Path) -> None:
    cfg, tracker, job_id = _setup(tmp_path, ask=True)
    cfg["workflow"] = {"review_lane": False}
    _run(cfg)
    assert _Adapter.calls == [] and tracker.get_job(job_id)["cover_note"] == "Note"  # documents only
    say_yes(cfg, job_id)
    _run(cfg)
    job = tracker.get_job(job_id)
    assert _Adapter.calls == [("AI Eng 1", True)]
    assert job["status"] == "manual" and job["missing_question"] == QUESTION


def test_jobs_asking_more_experience_are_filled_but_wait_for_review(tmp_path: Path) -> None:
    cfg, tracker, job_id = _setup(tmp_path, ask=False)
    tracker.update_match(job_id, 90, 2.0, "High", "queued")
    _run(cfg)
    job = tracker.get_job(job_id)
    assert job["status"] == "review"
    assert "more experience" in job["notes"]
    assert _Adapter.calls == [("AI Eng 1", False)]


def test_blocked_job_goes_to_you_apply_lane_with_a_kit(tmp_path: Path) -> None:
    cfg, tracker, job_id = _setup(
        tmp_path, ask=False, status="manual", notes="External site has CAPTCHA/anti-bot check (recaptcha)"
    )
    run_approved(cfg, lambda: _run(cfg))
    job = tracker.get_job(job_id)
    assert job["status"] == "manual" and job["lane"] == "you_apply"
    kit = Path(job["kit_path"])
    assert (kit / "resume.pdf").exists() and (kit / "README.md").exists()
    assert (kit / "cover_note.txt").read_text(encoding="utf-8") == "Note"
    assert [j["id"] for j in tracker.list_you_apply_jobs()] == [job_id]

    # A CAPTCHA-blocked job is never auto-retried.
    _Adapter.calls = []
    _run(cfg)
    assert _Adapter.calls == []


def test_unverified_submission_is_rechecked_on_the_job_page(tmp_path: Path) -> None:
    cfg, tracker, job_id = _setup(
        tmp_path, ask=False, notes="Submitted on external site, confirmation text not detected; verify on site (u)"
    )
    with patch("jobpilot.engine.verify_submission", return_value=False):
        run_approved(cfg, lambda: _run(cfg))
    job = tracker.get_job(job_id)
    # Not counted as applied: it goes to the apply-by-hand list for you to check.
    assert job["status"] == "manual" and job["lane"] == "you_apply"
    assert "NOT verified" in job["notes"]


def test_unverified_submission_counts_once_the_job_page_confirms_it(tmp_path: Path) -> None:
    cfg, tracker, job_id = _setup(
        tmp_path, ask=False, notes="Submitted on external site, confirmation text not detected; verify on site (u)"
    )
    with patch("jobpilot.engine.verify_submission", return_value=True):
        run_approved(cfg, lambda: _run(cfg))
    job = tracker.get_job(job_id)
    assert job["status"] == "applied" and "Verified on job page" in job["notes"]


def test_queued_job_whose_url_demands_too_many_years_is_skipped_before_applying(tmp_path: Path) -> None:
    """Jobs scored before the URL-range fix (years_required=0) must still be stopped at apply time."""
    cfg, tracker, fresher_id = _setup(tmp_path, ask=False)
    cfg["matching"]["review_max_years_experience"] = 2
    senior_url = "https://www.naukri.com/job-listings-genai-engineer-acme-bengaluru-5-to-10-years-900000000105"
    senior_id, _ = tracker.upsert_discovered_job("naukri", senior_url, "GenAI Engineer", "Acme", "India", "Python")
    tracker.update_match(senior_id, 95, 0.0, "High", "queued")
    two_url = "https://www.naukri.com/job-listings-ai-engineer-beta-nagpur-2-to-5-years-020426508722"
    two_id, _ = tracker.upsert_discovered_job("naukri", two_url, "AI Engineer", "Beta", "India", "Python")
    tracker.update_match(two_id, 92, 0.0, "High", "queued")

    _run(cfg)
    say_yes(cfg, fresher_id)
    _run(cfg)

    senior = tracker.get_job(senior_id)
    assert senior["status"] == "skipped" and senior["skip_category"] == "years_required"
    assert senior["years_required"] == 5.0
    # A 2-year job is filled as a dry run and held for review, never submitted unasked.
    assert tracker.get_job(two_id)["status"] == "review"
    assert tracker.get_job(fresher_id)["status"] == "applied"
    assert ("GenAI Engineer", True) not in _Adapter.calls and ("GenAI Engineer", False) not in _Adapter.calls
    assert ("AI Engineer", False) in _Adapter.calls and ("AI Engineer", True) not in _Adapter.calls


def test_over_experience_job_waits_for_approval_even_with_the_review_lane_off(tmp_path: Path) -> None:
    cfg, tracker, fresher_id = _setup(tmp_path, ask=False)
    cfg.setdefault("workflow", {})["review_lane"] = False
    cfg["matching"]["review_max_years_experience"] = 2
    two_url = "https://www.naukri.com/job-listings-ai-engineer-beta-nagpur-2-to-5-years-020426508722"
    two_id, _ = tracker.upsert_discovered_job("naukri", two_url, "AI Engineer", "Beta", "India", "Python")
    tracker.update_match(two_id, 92, 0.0, "High", "queued")

    _run(cfg)
    say_yes(cfg, fresher_id)
    _run(cfg)

    assert tracker.get_job(two_id)["status"] == "review"
    assert ("AI Engineer", True) not in _Adapter.calls
    assert tracker.get_job(fresher_id)["status"] == "applied"


def test_job_scored_on_an_empty_description_is_scored_again_when_the_page_is_read(tmp_path: Path) -> None:
    from jobpilot.matcher import MatchDecision
    from jobpilot.workflow import Preflight

    cfg, tracker, job_id = _setup(tmp_path, ask=False)  # stored description is just "Python"
    full = "Required Skills & Experience: 5+ years of experience in AI/ML. " * 6
    verdict = MatchDecision(
        score=0, years_required=5.0, reason="Asks 5+ years", status="skipped",
        notes="Skipped: requires 5 yrs experience (max 1)", skip_category="years_required",
        matched_skills=[], missing_skills=[],
    )
    with patch("jobpilot.engine.preflight_job", return_value=Preflight("platform", full)), \
         patch("jobpilot.engine.evaluate_job", return_value=verdict) as rescore:
        _run(cfg)

    job = tracker.get_job(job_id)
    assert rescore.call_count == 1
    assert job["status"] == "skipped" and job["skip_category"] == "years_required"
    assert job["years_required"] == 5.0
    assert _Adapter.calls == []  # never opened the application
