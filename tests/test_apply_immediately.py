"""Apply-as-found, LinkedIn resume upload and two form answers."""
from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from jobpilot.engine import run_pipeline
from jobpilot.forms import FormAnswerer, ManualRequiredError
from jobpilot.matcher import MatchEvaluation
from jobpilot.platforms.base import ApplyResult, JobPosting, PlatformAdapter
from jobpilot.platforms.linkedin import LinkedInAdapter
from jobpilot.tailor import TailoredContent
from tests.test_streaming_and_profiles import _make_config


def _posting(n: int) -> JobPosting:
    return JobPosting(
        platform="linkedin",
        url=f"https://example.com/job/{n}",
        title=f"AI Engineer {n}",
        company=f"Company{n}",
        location="Remote",
        description="Build Python RAG pipelines with LangChain and LangGraph.",
    )


def _run(tmp_path: Path, numbers: list[int], daily_cap: int = 5, fail: int | None = None, live: bool = True):
    cfg = _make_config(tmp_path, daily_cap=daily_cap)
    cfg.setdefault("search", {})["apply_immediately"] = True
    events: list[tuple[str, str]] = []
    pages: dict[str, Any] = {}

    class Adapter(PlatformAdapter):
        platform = "linkedin"

        def discover(self, page, roles, locations, max_jobs_per_query, config):
            return list(self.iter_discover(page, roles, locations, max_jobs_per_query, config))

        def iter_discover(self, page, roles, locations, max_jobs_per_query, config):
            pages["search"] = page
            for n in numbers:
                events.append(("found", str(n)))
                yield _posting(n)

        def apply(self, page, job, tailored, form_answerer, resume_path, live=False):
            pages["apply"] = page
            n = job["title"].split()[-1]
            events.append(("apply", n))
            if fail is not None and n == str(fail):
                raise RuntimeError("tab went away")
            assert live is False  # nobody said yes to these jobs
            return ApplyResult(status="dry_run_ok", notes="Filled")

        def fill_profile(self, page, profile_copy):
            return True, "ok"

    def answer(*args, schema=None, **kwargs):
        if schema is MatchEvaluation:
            return MatchEvaluation(score=88, years_required=0.0, reason="fit", matched_skills=["Python"])
        return TailoredContent(cover_note="Built RAG pipelines.", email_subject="AI Engineer", email_body="Hello")

    gemini = MagicMock()
    gemini.generate_json.side_effect = answer
    session = MagicMock()
    with (
        patch("jobpilot.engine.ADAPTERS", {"linkedin": Adapter}),
        patch("jobpilot.engine.BrowserSession", return_value=session),
        patch("jobpilot.engine.random_delay"),
    ):
        summary = run_pipeline(
            config=cfg, live=live, platforms=["linkedin"], respect_active_hours=False, gemini=gemini,
            check_logins=False, enforce_first_dry_run=False, auto_refresh_profile=False,
        )
    return summary["platforms"]["linkedin"], events, pages


def test_each_job_is_applied_before_the_next_is_searched_on_its_own_tab(tmp_path: Path) -> None:
    stats, events, pages = _run(tmp_path, [1, 2])
    assert events == [("found", "1"), ("apply", "1"), ("found", "2"), ("apply", "2")]
    assert pages["apply"] is not pages["search"]
    assert stats["review"] == 2 and stats["applied"] == 0


def test_a_job_listed_twice_is_applied_once(tmp_path: Path) -> None:
    stats, events, _ = _run(tmp_path, [1, 1, 2])
    assert [e for e in events if e[0] == "apply"] == [("apply", "1"), ("apply", "2")]
    assert stats["review"] == 2 and stats["applied"] == 0


def test_daily_cap_ends_the_search(tmp_path: Path) -> None:
    stats, events, _ = _run(tmp_path, [1, 2, 3], daily_cap=1, live=False)
    assert events == [("found", "1"), ("apply", "1")]
    assert stats["dry_run_ok"] == 1


def test_one_failed_application_does_not_end_the_search(tmp_path: Path) -> None:
    stats, events, _ = _run(tmp_path, [1, 2], fail=1)
    assert ("apply", "2") in events
    assert stats["review"] == 1


def _modal(texts: list[str]) -> MagicMock:
    modal = MagicMock()
    modal.locator.return_value.count.return_value = 0
    modal.inner_text.side_effect = texts + [texts[-1]] * 20
    return modal


def test_linkedin_uploads_the_tailored_cv_through_the_upload_control(tmp_path: Path) -> None:
    cv = tmp_path / "cv_job_7.pdf"
    modal = _modal(["Resume old_resume.pdf Upload resume", "Resume cv_job_7.pdf old_resume.pdf"])
    with patch("jobpilot.platforms.linkedin.upload_through_chooser") as upload:
        LinkedInAdapter()._attach_resume(modal, cv, live=True)
    upload.assert_called_once()


def test_linkedin_does_not_send_a_stored_cv_in_place_of_the_tailored_one(tmp_path: Path) -> None:
    modal = _modal(["Resume old_resume.pdf"])
    with patch("jobpilot.platforms.linkedin.upload_through_chooser", side_effect=RuntimeError("not found")):
        with pytest.raises(ManualRequiredError):
            LinkedInAdapter()._attach_resume(modal, tmp_path / "cv_job_7.pdf", live=True)


def test_linkedin_gives_the_file_in_page_after_a_dropped_browser_session(tmp_path: Path) -> None:
    cv = tmp_path / "cv_job_7.pdf"
    cv.write_bytes(b"%PDF-1.4")
    modal = _modal(["Resume old_resume.pdf Upload resume"] * 2 + ["Resume cv_job_7.pdf old_resume.pdf"])
    modal.page.evaluate.return_value = "sent"
    dropped = RuntimeError("Session with given id not found.")
    with patch("jobpilot.platforms.linkedin.upload_through_chooser", side_effect=[dropped]) as upload, \
         patch("jobpilot.platforms.linkedin.time.sleep"):
        LinkedInAdapter()._attach_resume(modal, cv, live=True)
    assert upload.call_count == 1
    assert modal.page.evaluate.call_args.args[1]["name"] == "cv_job_7.pdf"


def test_linkedin_retries_the_upload_after_a_dropped_browser_session(tmp_path: Path) -> None:
    cv = tmp_path / "cv_job_7.pdf"
    modal = _modal(["Resume old_resume.pdf Upload resume"] * 2 + ["Resume cv_job_7.pdf old_resume.pdf"])
    dropped = RuntimeError("Session with given id not found.")
    with patch("jobpilot.platforms.linkedin.upload_through_chooser", side_effect=[dropped, None]) as upload, \
         patch("jobpilot.platforms.linkedin.time.sleep"):
        LinkedInAdapter()._attach_resume(modal, cv, live=True)
    assert upload.call_count == 2


def test_current_job_title_is_never_the_title_applied_for() -> None:
    answerer = FormAnswerer(answers={"experience": {"current_title": "Freelancer"}}, profile={})
    assert answerer.answer_question("Current Job Title", job_context={"title": "Senior Wizard"}) == "Freelancer"


def test_salary_band_holding_the_saved_number_is_picked() -> None:
    answerer = FormAnswerer(answers={"compensation": {"current_ctc_lpa": "0"}}, profile={})
    options = ["3 - 6 LPA", "Less than 3 LPA", "6 - 9 LPA"]
    assert answerer.answer_question("Current CTC", options=options) == "Less than 3 LPA"
