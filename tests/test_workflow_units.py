"""Unit tests for the lane workflow helpers: preflight, review tracking, kits, retries, review range."""

from __future__ import annotations

import copy
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from jobpilot.forms import FormAnswerer, FreeTextAnswer, ManualRequiredError
from jobpilot.matcher import MatchEvaluation, evaluate_job
from jobpilot.tracker import JobTracker
from jobpilot.workflow import (
    build_manual_kit,
    is_hard_blocked,
    open_questions,
    preflight_job,
    requeue_retryable_manual_jobs,
)
from tests.test_matcher import BASE_CONFIG, SAMPLE_PROFILE


def _page(body: str, visible: tuple[str, ...] = ()) -> MagicMock:
    page = MagicMock()

    def locator(selector: str) -> MagicMock:
        loc = MagicMock()
        loc.first.inner_text.return_value = body
        hit = any(v in selector for v in visible)
        loc.first.count.return_value = 1 if hit else 0
        loc.first.is_visible.return_value = hit
        return loc

    page.locator.side_effect = locator
    return page


JD = "About the job\n" + "Build RAG pipelines with LangChain and Python. " * 4


@pytest.mark.parametrize(
    ("body", "visible", "kind"),
    [
        ("AI Engineer\nNo longer accepting applications\n" + JD, (), "closed"),
        ("AI Engineer\nApplied 2 hours ago\n" + JD, (), "already_applied"),
        ("AI Engineer\n" + JD, ("Easy Apply",), "easy_apply"),
        ("AI Engineer\nApply on company site\n" + JD, (), "external"),
        ("AI Engineer\n" + JD, ('button:has-text("Apply")',), "platform"),
        ("AI Engineer\n" + JD, (), "unknown"),
    ],
)
def test_preflight_classifies_job_page(body: str, visible: tuple[str, ...], kind: str) -> None:
    with patch("jobpilot.workflow.time.sleep"):
        pre = preflight_job(_page(body, visible), {"url": "https://x.example/job/1"})
    assert pre.kind == kind
    assert "RAG pipelines" in pre.description


def test_preflight_is_unknown_when_page_cannot_be_read() -> None:
    with patch("jobpilot.workflow.time.sleep"):
        assert preflight_job(MagicMock(), {"url": "https://x.example/job/1"}).kind == "unknown"


def test_form_answerer_defers_ai_answers_and_reuses_approved_ones() -> None:
    fa = FormAnswerer(answers={}, profile=SAMPLE_PROFILE, gemini=MagicMock(), exclude_terms=[])
    question = "Describe a project you are proud of"

    fa.begin_job("defer")
    with pytest.raises(ManualRequiredError):
        fa.answer_question(question)
    assert fa.ai_deferred == [question]

    fa.begin_job("allow")
    with patch("jobpilot.forms.call_json_checked", return_value=FreeTextAnswer(answer="I built Nestaro.", can_answer_from_profile=True)):
        assert fa.answer_question(question) == "I built Nestaro."
    assert fa.ai_answers == [{"question": question, "answer": "I built Nestaro."}]

    fa.begin_job("defer", approved_answers={question: "Approved text"})
    assert fa.answer_question(question) == "Approved text"
    assert fa.ai_deferred == []


def test_tracker_review_and_approve_flow(tmp_path: Path) -> None:
    tracker = JobTracker(tmp_path / "t.db")
    a, _ = tracker.upsert_discovered_job("linkedin", "https://l.example/1", "AI Eng", "A", "India", "d")
    b, _ = tracker.upsert_discovered_job("linkedin", "https://l.example/2", "AI Eng 2", "B", "India", "d")
    for job_id in (a, b):
        tracker.update_status(job_id=job_id, status="review", notes="filled")
        tracker.set_fields(job_id, lane="review")

    assert len(tracker.list_review_jobs(approved=False)) == 2
    assert tracker.list_queued_ranked(platform="linkedin", include_dry_run_ok=True) == []
    assert tracker.approve_jobs([a]) == 1
    ready = tracker.list_queued_ranked(platform="linkedin", include_dry_run_ok=True)
    assert [j["id"] for j in ready] == [a]
    # A dry run never picks up approved jobs.
    assert tracker.list_queued_ranked(platform="linkedin", include_dry_run_ok=False) == []
    with pytest.raises(ValueError):
        tracker.set_fields(a, lane="nonsense")


def test_build_manual_kit_writes_resume_note_and_readme(tmp_path: Path) -> None:
    resume = tmp_path / "cv.pdf"
    resume.write_bytes(b"%PDF-1.4")
    kit = build_manual_kit(
        job={"id": 7, "title": "AI Engineer", "company": "Acme", "url": "https://acme.example/job", "description": "Build RAG."},
        resume_path=resume,
        cover_note="Hello Acme",
        answers={"personal": {"city": "Mysuru"}},
        reason="External site has CAPTCHA",
        root=tmp_path,
    )
    assert (kit / "resume.pdf").read_bytes() == b"%PDF-1.4"
    assert (kit / "cover_note.txt").read_text(encoding="utf-8") == "Hello Acme"
    readme = (kit / "README.md").read_text(encoding="utf-8")
    assert "https://acme.example/job" in readme and "city: Mysuru" in readme and "Build RAG." in readme


def test_requeue_retryable_manual_jobs_skips_blocked_and_exhausted(tmp_path: Path) -> None:
    tracker = JobTracker(tmp_path / "t.db")
    cases = {
        "retry": ("External site error: Timeout 30000ms", "", 0),
        "captcha": ("External site has CAPTCHA/anti-bot check", "", 0),
        "question": ("numeric expected CTC required", "Expected CTC?", 0),
        "exhausted": ("AI browser agent reached max steps (15)", "", 3),
        "other": ("Wellfound application inputs disabled", "", 0),
    }
    ids = {}
    for n, (name, (notes, question, attempts)) in enumerate(cases.items()):
        job_id, _ = tracker.upsert_discovered_job("naukri", f"https://n.example/{n}", f"AI {name}", f"Co{n}", "India", "d")
        tracker.update_status(job_id=job_id, status="manual", notes=notes, missing_question=question)
        tracker.set_fields(job_id, attempts=attempts)
        ids[name] = job_id

    assert requeue_retryable_manual_jobs(tracker, "naukri", max_attempts=3, limit=10) == 1
    assert tracker.get_job(ids["retry"])["status"] == "queued"
    assert {tracker.get_job(ids[k])["status"] for k in ("captcha", "question", "exhausted", "other")} == {"manual"}
    assert open_questions(tracker) == [("Expected CTC?", 1)]
    assert is_hard_blocked("External site requires login/account creation") is True


def _eval(years: float) -> MagicMock:
    gemini = MagicMock()
    gemini.generate_json.return_value = MatchEvaluation(
        score=88, years_required=years, reason="Good fit", matched_skills=["Python"], missing_skills=[]
    )
    return gemini


def test_matcher_queues_one_to_two_year_jobs_for_review_when_configured() -> None:
    cfg = copy.deepcopy(BASE_CONFIG)
    cfg["matching"]["review_max_years_experience"] = 2
    job = {"title": "LLM Engineer", "company": "Beta", "location": "Remote", "description": "Python RAG"}

    two = evaluate_job(job=job, profile=SAMPLE_PROFILE, gemini=_eval(2.0), config=cfg)
    assert two.status == "queued" and "needs review" in two.notes

    three = evaluate_job(job=job, profile=SAMPLE_PROFILE, gemini=_eval(3.0), config=cfg)
    assert three.status == "skipped" and three.skip_category == "years_required"

    # Without the setting, behaviour is unchanged.
    assert evaluate_job(job=job, profile=SAMPLE_PROFILE, gemini=_eval(2.0), config=BASE_CONFIG).status == "skipped"
