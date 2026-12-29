"""End-to-end tests for jobpilot.engine pipeline, dry-run default, daily caps, and safety stop."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

from jobpilot.engine import run_pipeline
from jobpilot.matcher import MatchEvaluation
from jobpilot.platforms.base import ApplyResult, JobPosting
from jobpilot.resume_parser import compute_file_sha256
from jobpilot.safety import CaptchaOrBlockError
from jobpilot.tailor import TailoredContent
from jobpilot.tracker import JobTracker


def _setup_workspace(tmp_path: Path) -> dict:
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    resume_file = data_dir / "resume.pdf"
    resume_file.write_bytes(b"%PDF-1.4\n%test\n")
    (data_dir / "profile.json").write_text(
        json.dumps(
            {
                "name": "Asha Devi Rao",
                "location": "Mysuru, India",
                "skills": ["Python", "SQL", "GenAI"],
                "education": [{"degree": "B.S. Physics", "institution": "University", "year": "2022"}],
                "experience": [],
                "_resume_sha256": compute_file_sha256(resume_file),
            }
        ),
        encoding="utf-8",
    )
    (data_dir / "answers.yaml").write_text("experience:\n  total_years: '0'\n", encoding="utf-8")

    return {
        "_project_root": str(tmp_path),
        "candidate": {
            "resume_path": "data/resume.pdf",
            "profile_path": "data/profile.json",
            "answers_path": "data/answers.yaml",
        },
        "search": {
            "roles": ["AI Engineer", "Generative AI Engineer"],
            "locations": ["India"],
            "max_jobs_per_query": 5,
        },
        "matching": {
            "max_years_experience": 1,
            "min_match_score": 65,
        },
        "platforms": {
            "linkedin": {"enabled": True, "daily_cap": 2},
            "naukri": {"enabled": False, "daily_cap": 2},
            "wellfound": {"enabled": False, "daily_cap": 2},
        },
        "safety": {
            "min_delay_seconds": 0,
            "max_delay_seconds": 0,
            "browser_profile_dir": "data/browser_profile",
            "headless": True,
        },
        "storage": {
            "db_path": "data/jobpilot.db",
            "log_path": "data/run.log",
        },
    }


def test_engine_dry_run_end_to_end_and_daily_cap(tmp_path: Path) -> None:
    config = _setup_workspace(tmp_path)

    mock_gemini = MagicMock()
    mock_gemini.generate_json.side_effect = [
        # Match 1 -> queued
        MatchEvaluation(score=88, years_required=0.0, reason="Good fit", matched_skills=["Python"], missing_skills=[]),
        # Match 2 -> skipped (senior/years)
        MatchEvaluation(score=90, years_required=4.0, reason="Needs 4 yrs", matched_skills=["Python"], missing_skills=[]),
        # Match 3 -> queued
        MatchEvaluation(score=80, years_required=0.5, reason="Good fit", matched_skills=["SQL"], missing_skills=[]),
        # Tailor 1
        TailoredContent(cover_note="First note", email_subject="First subject", email_body="First body"),
        # Tailor 3
        TailoredContent(cover_note="Second note", email_subject="Second subject", email_body="Second body"),
    ]

    fake_postings = [
        JobPosting("linkedin", "https://www.linkedin.com/jobs/view/101/", "Generative AI Engineer", "A", "Remote", "Reach hr@a.com", "hr@a.com"),
        JobPosting("linkedin", "https://www.linkedin.com/jobs/view/102/", "LLM Engineer", "B", "India", "Needs 4 years", ""),
        JobPosting("linkedin", "https://www.linkedin.com/jobs/view/103/", "AI Application Developer", "C", "Remote", "Fresher welcome", ""),
    ]

    class FakeSession:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return MagicMock()

        def __exit__(self, *args):
            pass

    fake_adapter = MagicMock()
    fake_adapter.discover.return_value = fake_postings
    fake_adapter.apply.return_value = ApplyResult(status="dry_run_ok", notes="Dry run stopped before submit")

    with patch("jobpilot.engine.BrowserSession", FakeSession), patch.dict(
        "jobpilot.engine.ADAPTERS", {"linkedin": lambda: fake_adapter}
    ):
        summary = run_pipeline(config, live=False, platforms=["linkedin"], respect_active_hours=False, gemini=mock_gemini)

    assert summary["mode"] == "dry_run"
    assert summary["halted_by_safety"] is False
    li = summary["platforms"]["linkedin"]
    assert li["discovered_total"] == 3
    assert li["discovered_new"] == 3
    assert li["queued"] == 2
    assert li["skipped"] == 1
    assert li["dry_run_ok"] == 2
    assert li["applied"] == 0
    assert li["emails_sent"] == 0

    # Verify live=False was passed to adapter.apply
    for call in fake_adapter.apply.call_args_list:
        assert call.kwargs["live"] is False

    tracker = JobTracker(tmp_path / "data" / "jobpilot.db")
    assert tracker.get_status_counts()["dry_run_ok"] == 2
    assert tracker.get_status_counts()["skipped"] == 1


def test_a_captcha_stops_that_site_at_once_and_the_others_go_on(tmp_path: Path) -> None:
    config = _setup_workspace(tmp_path)
    config["platforms"]["naukri"]["enabled"] = True

    class FakeSession:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return MagicMock()

        def __exit__(self, *args):
            pass

    li_adapter = MagicMock()
    li_adapter.discover.side_effect = CaptchaOrBlockError("linkedin", "verify you are human", "https://linkedin.com/checkpoint")
    nk_adapter = MagicMock()

    with patch("jobpilot.engine.BrowserSession", FakeSession), patch.dict(
        "jobpilot.engine.ADAPTERS", {"linkedin": lambda: li_adapter, "naukri": lambda: nk_adapter}
    ):
        summary = run_pipeline(config, live=False, respect_active_hours=False, gemini=MagicMock())

    assert summary["halted_by_safety"] is False  # the run went on: only LinkedIn was stopped
    assert list(summary["blocked_sites"]) == ["linkedin"]
    assert "verify you are human" in summary["safety_error"]
    li_adapter.apply.assert_not_called()
    nk_adapter.discover.assert_called_once()
