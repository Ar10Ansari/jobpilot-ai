"""Tests for JobPilot v2 features: Chrome CDP, smarter matching, email limits, profile audit, dashboard manual answers, scheduler, doctor, and autopilot."""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import MagicMock, patch
from zoneinfo import ZoneInfo

import pytest
import yaml

from jobpilot.browser import ChromeNotRunningError, is_cdp_ready
from jobpilot.dashboard import create_app
from jobpilot.doctor import run_doctor
from jobpilot.emailer import dispatch_recruiter_email, process_due_followups
from jobpilot.engine import run_autopilot
from jobpilot.forms import FormAnswerer, save_manual_answer
from jobpilot.matcher import MatchEvaluation, evaluate_job, is_staffing_spam
from jobpilot.platforms.base import ApplyResult, JobPosting
from jobpilot.profile_optimizer import ProfileAuditReport, ProfileCopy, audit_and_generate_profile_copy
from jobpilot.resume_parser import needs_profile_refresh
from jobpilot.scheduler import build_schtasks_command, validate_time_in_active_hours
from jobpilot.tailor import FollowupDraft, TailoredContent
from jobpilot.tracker import JobTracker, compute_dedup_signature, normalize_company

from tests.test_dashboard import Browser


def test_smarter_matching_spam_cooldown_and_cross_platform_dedup(tmp_path: Path) -> None:
    tracker = JobTracker(tmp_path / "t.db")
    profile = {"name": "Asha Devi Rao", "skills": ["Python", "SQL", "GenAI"]}
    cfg = {"matching": {"max_years_experience": 1, "min_match_score": 65, "company_cooldown_days": 30}}

    # 1. Staffing spam rejected without calling Gemini
    spam_flag, _ = is_staffing_spam("AI Developer", "XYZ Staffing", "C2C corp to corp bench sales role")
    assert spam_flag is True
    mock_gemini = MagicMock()
    d_spam = evaluate_job(
        {"id": 1, "title": "AI Developer", "company": "XYZ", "description": "Unpaid training cum placement"},
        profile,
        gemini=mock_gemini,
        config=cfg,
        tracker=tracker,
    )
    assert d_spam.status == "skipped"
    assert d_spam.skip_category == "staffing_spam"
    mock_gemini.generate_json.assert_not_called()

    # 2. 30-day company cooldown
    jid1, _ = tracker.upsert_discovered_job("linkedin", "https://linkedin.com/jobs/view/1", "AI Engineer", "Acme Pvt. Ltd.", "Remote", "RAG")
    tracker.update_status(jid1, "applied", notes="Submitted")
    assert normalize_company("Acme Pvt. Ltd.") == "acme"
    assert tracker.was_company_applied_recently("Acme Private Limited", days=30) is True

    d_cool = evaluate_job(
        {"id": 99, "title": "Generative AI Engineer", "company": "Acme Private Limited", "description": "Python"},
        profile,
        gemini=mock_gemini,
        config=cfg,
        tracker=tracker,
    )
    assert d_cool.status == "skipped"
    assert d_cool.skip_category == "recent_company"

    # 3. Cross-platform duplicate detection
    jid2, _ = tracker.upsert_discovered_job("linkedin", "https://linkedin.com/jobs/view/2", "Junior AI Engineer", "Beta AI", "Remote", "Python")
    tracker.update_match(jid2, score=88, years_required=0.0, match_reason="Fit", status="queued")
    jid3, _ = tracker.upsert_discovered_job("naukri", "https://naukri.com/job-listings-2", "Junior AI Engineer (Remote)", "Beta AI Inc.", "Remote", "Python")
    assert compute_dedup_signature("Junior AI Engineer", "Beta AI") == compute_dedup_signature("Junior AI Engineer (Remote)", "Beta AI Inc.")

    d_dup = evaluate_job(
        tracker.get_job(jid3),
        profile,
        gemini=mock_gemini,
        config=cfg,
        tracker=tracker,
    )
    assert d_dup.status == "skipped"
    assert d_dup.skip_category == "cross_platform_duplicate"


def test_ranked_application_order_and_top_skipped_reasons(tmp_path: Path) -> None:
    tracker = JobTracker(tmp_path / "rank.db")
    j_low, _ = tracker.upsert_discovered_job("linkedin", "https://linkedin.com/jobs/view/10", "Analyst A", "Co1", "Remote", "d")
    j_high, _ = tracker.upsert_discovered_job("linkedin", "https://linkedin.com/jobs/view/11", "Analyst B", "Co2", "Remote", "d")
    j_skip, _ = tracker.upsert_discovered_job("linkedin", "https://linkedin.com/jobs/view/12", "Senior Analyst", "Co3", "Remote", "d")

    tracker.update_match(j_low, score=68, years_required=0.0, match_reason="Ok", status="queued")
    tracker.update_match(j_high, score=94, years_required=0.0, match_reason="Best", status="queued")
    tracker.update_match(j_skip, score=0, years_required=None, match_reason="Senior title", status="skipped", skip_category="senior_title", notes="Senior title excluded")

    ranked = tracker.list_queued_ranked("linkedin")
    assert [j["id"] for j in ranked] == [j_high, j_low]

    top_skipped = tracker.get_top_skipped_reasons()
    assert top_skipped[0]["category"] == "senior_title"
    assert top_skipped[0]["count"] == 1


def test_recruiter_email_cooldown_daily_cap_and_7day_followup(tmp_path: Path) -> None:
    tracker = JobTracker(tmp_path / "em.db")
    pdf = tmp_path / "resume.pdf"
    pdf.write_bytes(b"%PDF-1.4\n%test\n")
    cfg = {"email": {"daily_cap": 2, "recruiter_cooldown_days": 30, "followup_after_days": 7}}

    jid1, _ = tracker.upsert_discovered_job("linkedin", "https://linkedin.com/jobs/view/21", "AI Eng", "A", "Remote", "hr@a.com", "hr@a.com")
    jid2, _ = tracker.upsert_discovered_job("linkedin", "https://linkedin.com/jobs/view/22", "ML Eng", "B", "Remote", "hr@a.com", "hr@a.com")
    jid3, _ = tracker.upsert_discovered_job("linkedin", "https://linkedin.com/jobs/view/23", "DS", "C", "Remote", "hr@c.com", "hr@c.com")
    jid4, _ = tracker.upsert_discovered_job("linkedin", "https://linkedin.com/jobs/view/24", "DA", "D", "Remote", "hr@d.com", "hr@d.com")

    with patch("jobpilot.emailer.send_recruiter_email", return_value=(True, "gmail_api")):
        sent1, m1 = dispatch_recruiter_email(tracker, tracker.get_job(jid1), "Subj", "Body", pdf, cfg, live=True)
        assert sent1 is True and m1 == "gmail_api"

        # Same recruiter blocked for 30 days
        sent2, m2 = dispatch_recruiter_email(tracker, tracker.get_job(jid2), "Subj", "Body", pdf, cfg, live=True)
        assert sent2 is False and m2 == "recruiter_cooldown_30d"

        # Second unique recruiter succeeds (hits daily cap 2)
        sent3, _ = dispatch_recruiter_email(tracker, tracker.get_job(jid3), "Subj", "Body", pdf, cfg, live=True)
        assert sent3 is True

        # Third unique recruiter blocked by daily cap
        sent4, m4 = dispatch_recruiter_email(tracker, tracker.get_job(jid4), "Subj", "Body", pdf, cfg, live=True)
        assert sent4 is False and m4 == "email_daily_cap_reached"

    # Backdate first email by 8 days and verify 7-day follow-up draft is queued (not auto-sent)
    old_ts = (datetime.now().astimezone() - timedelta(days=8)).isoformat(timespec="seconds")
    with tracker._connect() as conn:
        conn.execute("UPDATE recruiter_emails SET sent_at = ? WHERE job_id = ?", (old_ts, jid1))

    mock_gemini = MagicMock()
    mock_gemini.generate_json.return_value = FollowupDraft(subject="Following up", body="Polite follow-up")
    created = process_due_followups(tracker, {"name": "Asha Devi Rao"}, mock_gemini, cfg)
    assert created == 1
    drafts = tracker.list_followup_drafts()
    assert len(drafts) == 1
    assert drafts[0]["status"] == "followup_draft"


def test_dashboard_needs_your_answer_saves_to_yaml_and_requeues(tmp_path: Path) -> None:
    db_path = tmp_path / "dash.db"
    ans_path = tmp_path / "answers.yaml"
    ans_path.write_text("compensation:\n  expected_ctc_lpa: FILL_ME\n", encoding="utf-8")

    tracker = JobTracker(db_path)
    jid, _ = tracker.upsert_discovered_job("linkedin", "https://linkedin.com/jobs/view/50", "LLM Engineer", "Co", "Remote", "desc")
    tracker.update_status(jid, "manual", notes="FILL_ME", missing_question="What is your expected CTC?")

    app = create_app(db_path=db_path, answers_path=ans_path, project_root=tmp_path)
    app.test_client_class = Browser
    client = app.test_client()

    resp = client.get("/?tab=manual")
    assert resp.status_code == 200
    assert "What is your expected CTC?" in resp.get_data(as_text=True)

    post_resp = client.post(
        "/api/answer-manual",
        json={"job_id": jid, "question": "What is your expected CTC?", "answer": "6 LPA"},
    )
    assert post_resp.status_code == 200
    assert post_resp.get_json()["ok"] is True

    updated_answers = yaml.safe_load(ans_path.read_text(encoding="utf-8"))
    assert updated_answers["compensation"]["expected_ctc_lpa"] == "6 LPA"
    assert tracker.get_job(jid)["status"] == "queued"

    # Custom unmapped question also saves and works in FormAnswerer
    save_manual_answer(updated_answers, "Are you available for weekend hackathons?", "Yes")
    answerer = FormAnswerer(updated_answers, profile={"name": "Asha Devi Rao"}, gemini=MagicMock())
    assert answerer.answer_question("Are you available for weekend hackathons?") == "Yes"


def test_autopilot_blocks_first_run_live_and_writes_daily_summary(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True)
    (data_dir / "resume.pdf").write_bytes(b"%PDF-1.4\n%test\n")
    (data_dir / "answers.yaml").write_text("experience:\n  total_years: '0'\n", encoding="utf-8")

    config = {
        "_project_root": str(tmp_path),
        "candidate": {"resume_path": "data/resume.pdf", "profile_path": "data/profile.json", "answers_path": "data/answers.yaml"},
        "search": {"roles": ["AI Engineer"], "locations": ["Remote"], "max_jobs_per_query": 5},
        "matching": {"max_years_experience": 1, "min_match_score": 65},
        "platforms": {"linkedin": {"enabled": True, "daily_cap": 5}, "naukri": {"enabled": False}, "wellfound": {"enabled": False}},
        "safety": {"min_delay_seconds": 0, "max_delay_seconds": 0},
        "storage": {"db_path": "data/jobpilot.db", "log_path": "data/run.log", "daily_summary_path": "data/daily_summary.md"},
    }

    # First run with --live must be blocked until a dry run has completed
    blocked = run_autopilot(config, live=True, respect_active_hours=False, gemini=MagicMock())
    assert blocked["blocked_first_run_live"] is True

    # Verify resume refresh check works
    assert needs_profile_refresh(data_dir / "resume.pdf", data_dir / "profile.json") is True
    (data_dir / "profile.json").write_text(json.dumps({"name": "Asha Devi Rao", "skills": ["Python"], "_resume_sha256": "stale"}), encoding="utf-8")
    assert needs_profile_refresh(data_dir / "resume.pdf", data_dir / "profile.json") is True

    mock_gemini = MagicMock()
    from jobpilot.resume_parser import CandidateProfile
    mock_gemini.generate_json.side_effect = [
        CandidateProfile(name="Asha Devi Rao", skills=["Python"], keywords=["Python"]),
        MatchEvaluation(score=90, years_required=0.0, reason="Great match", matched_skills=["Python"], missing_skills=[]),
        TailoredContent(cover_note="Note", email_subject="Subj", email_body="Body"),
    ]

    class FakeSession:
        def __init__(self, *a, **kw): pass
        def __enter__(self): return MagicMock()
        def __exit__(self, *a): pass

    fake_adapter = MagicMock()
    fake_adapter.discover.return_value = [JobPosting("linkedin", "https://linkedin.com/jobs/view/777", "GenAI Engineer", "CoX", "Remote", "desc")]
    fake_adapter.apply.return_value = ApplyResult(status="dry_run_ok", notes="Dry run ok")

    with patch("jobpilot.resume_parser.extract_pdf_text", return_value="Asha Devi Rao\nPython"), \
         patch("jobpilot.engine.BrowserSession", FakeSession), \
         patch("jobpilot.engine.check_site_login", return_value=(True, "Signed in")), \
         patch.dict("jobpilot.engine.ADAPTERS", {"linkedin": lambda: fake_adapter}):
        summary = run_autopilot(config, live=False, respect_active_hours=False, gemini=mock_gemini)

    assert summary["mode"] == "dry_run"
    assert summary["platforms"]["linkedin"]["dry_run_ok"] == 1
    assert (data_dir / "daily_summary.md").exists()


def test_profile_audit_scheduler_doctor_and_cdp_error(tmp_path: Path) -> None:
    # 1. Profile audit & diff markdown
    mock_gemini = MagicMock()
    mock_gemini.generate_json.return_value = ProfileAuditReport(
        weak_or_missing_linkedin=["Missing GenAI keywords in headline"],
        weak_or_missing_naukri=["Summary lacks project metrics"],
        missing_keywords=["RAG", "LangChain"],
        recommended_copy=ProfileCopy(
            linkedin_headline="AI Engineer | Generative AI, RAG, LangChain",
            linkedin_about="B.S. CS 2022 graduate...",
            naukri_headline="AI Engineer / GenAI Developer (Fresher)",
            naukri_summary="Skilled in Python, SQL, RAG...",
            naukri_skills=["Python", "SQL", "LangChain"],
            projects_highlights=["Nestaro"],
            certifications_highlights=["Applied Data Analysis, Example Academy"],
            wellfound_bio="CS 2022 grad building GenAI/LLM apps.",
            wellfound_target_roles=["AI Engineer", "Generative AI Engineer", "GenAI/LLM Application Developer"],
        ),
    )
    out_md = tmp_path / "profile_copy.md"
    report = audit_and_generate_profile_copy(
        profile={"name": "Asha Devi Rao"},
        current_linkedin={"headline": "Student"},
        current_naukri={"headline": ""},
        output_md_path=out_md,
        gemini=mock_gemini,
    )
    assert out_md.exists()
    assert "Before / After Comparison" in out_md.read_text(encoding="utf-8")
    assert report.weak_or_missing_linkedin[0].startswith("Missing")

    # 2. Scheduler active hours validation & schtasks command
    cfg = {
        "_project_root": str(tmp_path),
        "safety": {"active_hours": {"start": "09:00", "end": "22:00"}},
        "candidate": {"resume_path": "data/resume.pdf", "profile_path": "data/profile.json", "answers_path": "data/answers.yaml"},
        "browser": {"cdp_url": "http://127.0.0.1:19222"},
    }
    assert validate_time_in_active_hours("10:30", cfg) == "10:30"
    with pytest.raises(ValueError):
        validate_time_in_active_hours("23:30", cfg)
    cmd = build_schtasks_command(cfg, run_time="10:00", live=False)
    assert "schtasks" in cmd and "DAILY" in cmd

    # 3. Doctor detects double .pdf extension & offline Chrome
    (tmp_path / "data").mkdir(exist_ok=True)
    (tmp_path / "data" / "resume.pdf.pdf").write_bytes(b"%PDF")
    (tmp_path / "data" / "answers.yaml").write_text("personal:\n  phone: FILL_ME\n", encoding="utf-8")
    doc = run_doctor(cfg, check_browser_logins=False)
    assert doc["healthy"] is False
    assert any("resume.pdf.pdf" in f for f in doc["fixes"])
    assert "personal.phone" in doc["missing_answers"]

    # 4. CDP unreachable check
    assert is_cdp_ready("http://127.0.0.1:19222", timeout=0.2) is False
    err = ChromeNotRunningError("http://localhost:9222")
    assert "python main.py chrome" in str(err)
