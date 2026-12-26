"""Tests proving exclude_terms ('Initech', 'Initech Services') are blocked across all generated outputs."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from jobpilot.config import load_config
from jobpilot.emailer import process_due_followups
from jobpilot.forms import FormAnswerer, FreeTextAnswer, ManualRequiredError
from jobpilot.gemini_client import ExcludedTermError, GeminiClient, find_excluded_terms
from jobpilot.profile_optimizer import ProfileAuditReport, ProfileCopy, audit_and_generate_profile_copy
from jobpilot.tailor import FollowupDraft, TailoredContent, draft_followup_email, tailor_for_job
from jobpilot.tracker import JobTracker


def test_config_has_exclude_terms_and_profile_clean() -> None:
    cfg = load_config()
    terms = cfg.get("exclude_terms") or []
    assert isinstance(terms, list)
    assert find_excluded_terms("Intern at Initech Services", ["Initech", "Initech Services"])

    profile_path = Path(cfg["_project_root"]) / "data" / "profile.json"
    if profile_path.exists():
        assert find_excluded_terms(profile_path.read_text(encoding="utf-8"), terms) == []


def test_gemini_client_retries_once_then_discards_on_persistent_exclude_term(monkeypatch, caplog) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")
    with patch("jobpilot.gemini_client.genai.Client") as mock_client_cls:
        mock_inst = MagicMock()
        mock_client_cls.return_value = mock_inst

        # Case 1: Retry succeeds when second output is clean
        mock_inst.models.generate_content.side_effect = [
            SimpleNamespace(parsed=None, text="Worked at Initech Services on ML."),
            SimpleNamespace(parsed=None, text="Built Roomly with React and NestJS."),
        ]
        client = GeminiClient(exclude_terms=["Initech", "Initech Services"])
        out = client.generate_text("Write bio")
        assert "Initech" not in out
        assert mock_inst.models.generate_content.call_count == 2

        # Case 2: Still contains excluded term -> discard and log
        mock_inst.models.generate_content.reset_mock()
        mock_inst.models.generate_content.side_effect = [
            SimpleNamespace(parsed=None, text="Previously at Initech."),
            SimpleNamespace(parsed=None, text="Experience includes initech services."),
        ]
        with caplog.at_level(logging.ERROR, logger="jobpilot"):
            with pytest.raises(ExcludedTermError):
                client.generate_text("Write bio")
        assert "discarding" in caplog.text.lower()


def test_tailor_cover_note_and_email_block_excluded_terms() -> None:
    job = {"title": "AI Engineer", "company": "Co", "location": "Remote", "description": "GenAI"}
    profile = {"name": "Asha Rani Verma", "skills": ["Python"]}

    # Retry succeeds
    mock_ok = MagicMock()
    mock_ok.generate_json.side_effect = [
        TailoredContent(cover_note="Built projects at Initech.", email_subject="App", email_body="Hi"),
        TailoredContent(cover_note="Built Roomly using Python.", email_subject="App", email_body="Hello"),
    ]
    res = tailor_for_job(job, profile, gemini=mock_ok, exclude_terms=["Initech", "Initech Services"])
    assert find_excluded_terms(res, ["Initech", "Initech Services"]) == []
    assert mock_ok.generate_json.call_count == 2

    # Persistent excluded term -> discarded
    mock_bad = MagicMock()
    mock_bad.generate_json.side_effect = [
        TailoredContent(cover_note="Initech", email_subject="App", email_body="Hi"),
        TailoredContent(cover_note="Initech Services experience", email_subject="App", email_body="Hi"),
    ]
    with pytest.raises(ExcludedTermError):
        tailor_for_job(job, profile, gemini=mock_bad, exclude_terms=["Initech", "Initech Services"])


def test_forms_answer_discards_excluded_term() -> None:
    mock_gemini = MagicMock()
    mock_gemini.generate_json.side_effect = [
        FreeTextAnswer(answer="Worked at Initech Services", can_answer_from_profile=True),
        FreeTextAnswer(answer="Worked at initech", can_answer_from_profile=True),
    ]
    answerer = FormAnswerer({}, {"name": "Asha Rani Verma"}, gemini=mock_gemini, exclude_terms=["Initech", "Initech Services"])
    with pytest.raises(ManualRequiredError) as exc_info:
        answerer.answer_question("Tell us about your past internship?")
    assert "excluded term" in str(exc_info.value).lower()


def test_followup_draft_discards_excluded_term(tmp_path: Path) -> None:
    tracker = JobTracker(tmp_path / "fu.db")
    jid, _ = tracker.upsert_discovered_job("linkedin", "https://linkedin.com/jobs/view/9", "AI", "Co", "Remote", "hr@co.com", "hr@co.com")
    old_ts = (datetime.now().astimezone() - timedelta(days=8)).isoformat(timespec="seconds")
    tracker.record_recruiter_email("hr@co.com", jid, "Co", "Subj", "Body", "gmail_api", "sent", sent_at=old_ts)

    mock_gemini = MagicMock()
    mock_gemini.generate_json.side_effect = [
        FollowupDraft(subject="Follow up", body="My work at Initech Services"),
        FollowupDraft(subject="Follow up", body="My work at Initech"),
    ]
    cfg = {"exclude_terms": ["Initech", "Initech Services"], "email": {"followup_after_days": 7}}
    created = process_due_followups(tracker, {"name": "Asha Rani Verma"}, mock_gemini, cfg)
    assert created == 0
    assert tracker.list_followup_drafts() == []


def test_profile_copy_blocks_excluded_term(tmp_path: Path) -> None:
    out_md = tmp_path / "profile_copy.md"
    mock_gemini = MagicMock()
    bad_copy = ProfileCopy(
        linkedin_headline="AI Engineer | Initech",
        linkedin_about="About",
        naukri_headline="AI Engineer",
        naukri_summary="Summary",
        wellfound_bio="Bio",
    )
    mock_gemini.generate_json.side_effect = [
        ProfileAuditReport(recommended_copy=bad_copy),
        ProfileAuditReport(recommended_copy=bad_copy),
    ]
    with pytest.raises(ExcludedTermError):
        audit_and_generate_profile_copy(
            profile={"name": "Asha Rani Verma"},
            current_linkedin={},
            current_naukri={},
            output_md_path=out_md,
            gemini=mock_gemini,
            exclude_terms=["Initech", "Initech Services"],
        )
    assert not out_md.exists()
