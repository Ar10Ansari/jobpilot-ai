"""Tests for Gemini v1beta client, corrupt DB auto-recovery, and strict dry-run isolation."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from jobpilot.engine import run_autopilot
from jobpilot.forms import FormAnswerer
from jobpilot.gemini_client import GeminiAPIError, GeminiClient
from jobpilot.matcher import MatchEvaluation
from jobpilot.platforms.base import JobPosting
from jobpilot.platforms.linkedin import LinkedInAdapter
from jobpilot.platforms.naukri import NaukriAdapter
from jobpilot.platforms.wellfound import WellfoundAdapter
from jobpilot.resume_parser import compute_file_sha256
from jobpilot.tailor import TailoredContent
from jobpilot.tracker import JobTracker


def test_gemini_client_uses_v1beta_and_formats_errors(monkeypatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "fake-key-for-unit-test")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-2.5-flash")

    with patch("jobpilot.gemini_client.genai.Client") as mock_client_cls:
        mock_instance = MagicMock()
        mock_instance.models.generate_content.side_effect = RuntimeError("400 INVALID_ARGUMENT test")
        mock_client_cls.return_value = mock_instance

        client = GeminiClient()
        with pytest.raises(GeminiAPIError) as exc_info:
            client.generate_text("hello", system_instruction="be brief")

        _, kwargs = mock_client_cls.call_args
        assert kwargs["http_options"].api_version == "v1beta"
        assert "v1beta" in str(exc_info.value)
        assert "gemini-2.5-flash" in str(exc_info.value)


def test_tracker_backs_up_corrupt_db_and_recreates(tmp_path: Path) -> None:
    db_path = tmp_path / "jobpilot.db"
    db_path.write_bytes(b"corrupt non-sqlite bytes" * 20)

    tracker = JobTracker(db_path)

    backup_dir = tmp_path / "backup_corrupt"
    assert (backup_dir / "jobpilot.db").exists()
    assert db_path.exists()
    # Fresh DB works normally
    jid, is_new = tracker.upsert_discovered_job("linkedin", "https://linkedin.com/jobs/view/1", "AI Eng", "Co", "Remote", "desc")
    assert jid == 1 and is_new is True


def test_dry_run_autopilot_makes_zero_uploads_edits_submits_or_emails(tmp_path: Path, caplog) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True)
    resume_path = data_dir / "resume.pdf"
    resume_path.write_bytes(b"%PDF-1.4\n%test\n")
    (data_dir / "answers.yaml").write_text("experience:\n  total_years: '0'\n", encoding="utf-8")
    (data_dir / "profile.json").write_text(
        json.dumps(
            {
                "name": "Asha Rani Verma",
                "skills": ["Python", "SQL"],
                "_resume_sha256": compute_file_sha256(resume_path),
            }
        ),
        encoding="utf-8",
    )

    config = {
        "_project_root": str(tmp_path),
        "candidate": {"resume_path": "data/resume.pdf", "profile_path": "data/profile.json", "answers_path": "data/answers.yaml"},
        "search": {"roles": ["AI Engineer", "Generative AI Engineer"], "locations": ["Remote"], "max_jobs_per_query": 5},
        "matching": {"max_years_experience": 1, "min_match_score": 65},
        "platforms": {
            "linkedin": {"enabled": True, "daily_cap": 5},
            "naukri": {"enabled": True, "daily_cap": 5, "weekly_refresh_days": 7},
            "wellfound": {"enabled": False, "daily_cap": 5},
        },
        "email": {"daily_cap": 15, "recruiter_cooldown_days": 30},
        "safety": {"min_delay_seconds": 0, "max_delay_seconds": 0},
        "storage": {
            "db_path": "data/jobpilot.db",
            "log_path": "data/run.log",
            "daily_summary_path": "data/daily_summary.md",
            "naukri_refresh_state_path": "data/naukri_refresh_state.json",
        },
    }

    mock_gemini = MagicMock()
    mock_gemini.generate_json.side_effect = [
        MatchEvaluation(score=92, years_required=0.0, reason="Strong match", matched_skills=["Python"], missing_skills=[]),
        TailoredContent(cover_note="Note", email_subject="Subj", email_body="Body"),
        MatchEvaluation(score=88, years_required=0.0, reason="Strong match", matched_skills=["SQL"], missing_skills=[]),
        TailoredContent(cover_note="Note 2", email_subject="Subj 2", email_body="Body 2"),
    ]

    # Build a fake Playwright page that tracks any upload/submit/profile-edit actions.
    mock_page = MagicMock()
    mock_page.url = "https://www.linkedin.com/jobs/view/111/"
    mock_page.title.return_value = "Generative AI Engineer"

    li_adapter = LinkedInAdapter()
    nk_adapter = NaukriAdapter()

    with patch.object(li_adapter, "discover", return_value=[
        JobPosting("linkedin", "https://www.linkedin.com/jobs/view/111/", "Generative AI Engineer", "CoA", "Remote", "Email hr@coa.com", "hr@coa.com")
    ]), patch.object(nk_adapter, "discover", return_value=[
        JobPosting("naukri", "https://www.naukri.com/job-listings-222", "LLM Application Developer", "CoB", "Remote", "Email hr@cob.com", "hr@cob.com")
    ]), patch.object(li_adapter, "fill_profile") as li_fill, \
         patch.object(nk_adapter, "fill_profile") as nk_fill, \
         patch.object(nk_adapter, "refresh_profile") as nk_refresh, \
         patch("jobpilot.engine.maybe_run_weekly_naukri_refresh") as mock_weekly_refresh, \
         patch("jobpilot.emailer.send_recruiter_email") as mock_send_email, \
         patch("jobpilot.engine.BrowserSession") as mock_bs, \
         patch("jobpilot.engine.check_site_login", return_value=(True, "Signed in")), \
         patch.dict("jobpilot.engine.ADAPTERS", {"linkedin": lambda: li_adapter, "naukri": lambda: nk_adapter}):

        # Mock modal inside LinkedIn apply so _handle_modal_step executes with live=False
        mock_bs.return_value.__enter__.return_value = mock_page
        file_inp = MagicMock()
        submit_btn = MagicMock()
        submit_btn.count.return_value = 1
        submit_btn.is_visible.return_value = True
        no_el = MagicMock(count=lambda: 0, is_visible=lambda **kw: False)
        modal = MagicMock()
        modal.count.return_value = 1
        modal.locator.side_effect = lambda sel: (
            MagicMock(count=lambda: 1, nth=lambda i: file_inp) if 'type="file"' in sel
            else MagicMock(count=lambda: 0) if "grouping" in sel
            else MagicMock(first=submit_btn) if "Submit application" in sel
            else MagicMock(first=no_el)
        )
        easy_btn = MagicMock()
        easy_btn.count.return_value = 1
        easy_btn.is_visible.return_value = True
        mock_page.locator.side_effect = lambda sel: (
            MagicMock(first=MagicMock(inner_text=lambda **kw: "Generative AI Engineer")) if sel == "body"
            else MagicMock(first=easy_btn) if "Easy Apply" in sel
            else MagicMock(first=modal) if "easy-apply-modal" in sel
            else MagicMock(first=no_el)
        )

        # Also test Naukri apply button present
        with caplog.at_level(logging.INFO, logger="jobpilot"):
            summary = run_autopilot(config, live=False, respect_active_hours=False, gemini=mock_gemini)

    assert summary["mode"] == "dry_run"
    assert "would refresh Naukri" in caplog.text
    mock_weekly_refresh.assert_not_called()
    nk_refresh.assert_not_called()
    li_fill.assert_not_called()
    nk_fill.assert_not_called()
    file_inp.set_input_files.assert_not_called()
    submit_btn.click.assert_not_called()
    mock_send_email.assert_not_called()
    assert not (data_dir / "naukri_refresh_state.json").exists()

    # Also explicitly verify WellfoundAdapter.apply(live=False) never uploads or submits
    wf_adapter = WellfoundAdapter()
    wf_page = MagicMock()
    wf_page.url = "https://wellfound.com/jobs/1"
    wf_file = MagicMock()
    wf_file.count.return_value = 1
    wf_submit = MagicMock()
    wf_submit.count.return_value = 1
    wf_submit.is_visible.return_value = True
    wf_no_el = MagicMock(count=lambda: 0, is_visible=lambda **kw: False)
    wf_dialog = MagicMock()
    wf_dialog.count.return_value = 1
    wf_dialog.locator.side_effect = lambda sel: (
        MagicMock(first=wf_file) if 'type="file"' in sel
        else MagicMock(count=lambda: 0) if sel in ("textarea", "select")
        else MagicMock(first=wf_submit) if "Send application" in sel
        else MagicMock(first=wf_no_el)
    )
    wf_apply_btn = MagicMock()
    wf_apply_btn.count.return_value = 1
    wf_apply_btn.is_visible.return_value = True
    wf_page.locator.side_effect = lambda sel: (
        MagicMock(first=MagicMock(inner_text=lambda **kw: "AI Job")) if sel == "body"
        else MagicMock(first=wf_apply_btn) if "Apply" in sel
        else MagicMock(first=wf_dialog) if "dialog" in sel
        else MagicMock(first=wf_no_el)
    )
    wf_res = wf_adapter.apply(
        wf_page,
        {"url": "https://wellfound.com/jobs/1", "title": "AI Eng"},
        TailoredContent(cover_note="Hi", email_subject="S", email_body="B"),
        FormAnswerer({}, {}, MagicMock()),
        resume_path,
        live=False,
    )
    assert wf_res.status == "dry_run_ok"
    wf_file.set_input_files.assert_not_called()
    wf_submit.click.assert_not_called()
