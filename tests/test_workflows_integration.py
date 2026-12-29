"""Integration and E2E tests covering full JobPilot v2 workflows, CLI, retry-manual, email, and dashboard."""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

import main as cli_main
from jobpilot.dashboard import create_app
from jobpilot.doctor import run_doctor
from jobpilot.engine import run_pipeline
from jobpilot.forms import FormAnswerer
from jobpilot.gemini_client import GeminiAPIError
from jobpilot.matcher import MatchEvaluation
from jobpilot.platforms.base import ApplyResult, JobPosting
from jobpilot.profile_optimizer import audit_and_generate_profile_copy
from jobpilot.resume_parser import compute_file_sha256
from jobpilot.tailor import TailoredContent, draft_followup_email
from jobpilot.tracker import JobTracker
from tests.approval_helper import run_approved
from tests.test_dashboard import Browser


def _build_workspace(tmp_path: Path, daily_cap: int = 2) -> dict:
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    resume = data_dir / "resume.pdf"
    resume.write_bytes(b"%PDF-1.4\n%test\n")
    (data_dir / "profile.json").write_text(
        json.dumps(
            {
                "name": "Asha Devi Rao",
                "location": "Mysuru, India",
                "links": ["github.com/asharao", "nestaro.vercel.app"],
                "summary": "AI Engineer building RAG, LangChain, and LangGraph apps and Nestaro.",
                "skills": ["Python", "SQL", "LangChain", "LangGraph", "RAG", "React", "NestJS"],
                "projects": [
                    {
                        "name": "Nestaro",
                        "tech_stack": ["React", "NestJS", "PostgreSQL"],
                        "highlights": ["Built 12-table PostgreSQL schema and rule-based matching engine."],
                    }
                ],
                "education": [{"degree": "B.S. Physics", "institution": "ESU", "year": "2022"}],
                "certifications": ["Applied Data Analysis, Example Academy, Aug 2025 – Jul 2026."],
                "_resume_sha256": compute_file_sha256(resume),
            }
        ),
        encoding="utf-8",
    )
    (data_dir / "answers.yaml").write_text(
        "personal:\n  city: Mysuru\nexperience:\n  total_years: '0'\navailability:\n  earliest_start_date: Immediate\nlogistics:\n  willing_to_relocate: Yes\n",
        encoding="utf-8",
    )
    return {
        "_project_root": str(tmp_path),
        "candidate": {
            "resume_path": "data/resume.pdf",
            "profile_path": "data/profile.json",
            "profile_copy_path": "data/profile_copy.md",
            "answers_path": "data/answers.yaml",
        },
        "search": {"roles": ["AI Engineer"], "locations": ["India"], "max_jobs_per_query": 5},
        "matching": {"max_years_experience": 1, "min_match_score": 65, "company_cooldown_days": 30},
        "platforms": {
            "linkedin": {"enabled": False, "daily_cap": daily_cap},
            "naukri": {"enabled": True, "daily_cap": daily_cap},
            "wellfound": {"enabled": False, "daily_cap": daily_cap},
        },
        "email": {"daily_cap": 15, "recruiter_cooldown_days": 30, "followup_after_days": 7},
        "safety": {"min_delay_seconds": 30, "max_delay_seconds": 60},
        "storage": {
            "db_path": "data/jobpilot.db",
            "log_path": "data/run.log",
            "daily_summary_path": "data/daily_summary.md",
        },
    }


def test_engine_skips_manual_and_keeps_consuming_queue_until_daily_cap_without_wasting_delay(tmp_path: Path) -> None:
    cfg = _build_workspace(tmp_path, daily_cap=2)
    tracker = JobTracker(tmp_path / "data" / "jobpilot.db")

    # 3 queued jobs: highest is manual (disabled), next 2 can be applied (should reach daily_cap=2!)
    j1, _ = tracker.upsert_discovered_job("naukri", "https://naukri.com/j1", "AI Eng 1", "Co1", "India", "Python")
    j2, _ = tracker.upsert_discovered_job("naukri", "https://naukri.com/j2", "AI Eng 2", "Co2", "India", "Python")
    j3, _ = tracker.upsert_discovered_job("naukri", "https://naukri.com/j3", "AI Eng 3", "Co3", "India", "Python")
    tracker.update_match(j1, 95, 0.0, "High", "queued")
    tracker.update_match(j2, 90, 0.0, "High", "queued")
    tracker.update_match(j3, 85, 0.0, "High", "queued")

    mock_gemini = MagicMock()
    mock_gemini.generate_json.return_value = TailoredContent(cover_note="N", email_subject="S", email_body="B")

    class FakeSession:
        def __init__(self, *a, **kw): pass
        def __enter__(self): return MagicMock()
        def __exit__(self, *a): pass

    fake_adapter = MagicMock()
    fake_adapter.discover.return_value = []
    fake_adapter.apply.side_effect = lambda job, live, **_: (
        ApplyResult(status="dry_run_ok", notes="Filled") if not live
        else ApplyResult(status="manual", notes="External Workday") if job["id"] == j1
        else ApplyResult(status="applied", notes="Submitted")
    )

    with patch("jobpilot.engine.BrowserSession", FakeSession), \
         patch("jobpilot.engine.random_delay") as mock_delay, \
         patch("jobpilot.engine.time.sleep") as mock_short_sleep, \
         patch.dict("jobpilot.engine.ADAPTERS", {"naukri": lambda: fake_adapter}):
        def run():
            return run_pipeline(cfg, live=True, platforms=["naukri"], respect_active_hours=False, gemini=mock_gemini)

        run_approved(cfg, run)  # two places, so the list holds the two best jobs
        assert tracker.get_job(j2)["status"] == "applied"
        summary = run_approved(cfg, run)  # the manual one used no place: the next job may be sent

    nk = summary["platforms"]["naukri"]
    assert tracker.get_job(j1)["status"] == "manual"
    assert nk["applied"] == 1
    assert tracker.get_job(j3)["status"] == "applied"
    # Full anti-ban delay ONLY after real submission (not wasted on manual)
    assert mock_delay.call_count == 2


def test_engine_enforces_in_batch_company_cooldown_and_survives_email_error(tmp_path: Path) -> None:
    cfg = _build_workspace(tmp_path, daily_cap=5)
    tracker = JobTracker(tmp_path / "data" / "jobpilot.db")

    # Two queued roles at the exact same company ('Acme Pvt. Ltd.') in the same run
    j1, _ = tracker.upsert_discovered_job("naukri", "https://naukri.com/a1", "AI Eng", "Acme Pvt. Ltd.", "India", "hr@acme.ai", "hr@acme.ai")
    j2, _ = tracker.upsert_discovered_job("naukri", "https://naukri.com/a2", "GenAI Dev", "Acme Private Limited", "India", "hr@acme.ai", "")
    tracker.update_match(j1, 95, 0.0, "Great", "queued")
    tracker.update_match(j2, 90, 0.0, "Great", "queued")

    mock_gemini = MagicMock()
    mock_gemini.generate_json.return_value = TailoredContent(cover_note="N", email_subject="S", email_body="B")

    class FakeSession:
        def __init__(self, *a, **kw): pass
        def __enter__(self): return MagicMock()
        def __exit__(self, *a): pass

    fake_adapter = MagicMock()
    fake_adapter.discover.return_value = []
    fake_adapter.apply.side_effect = lambda live, **_: ApplyResult(
        status="applied" if live else "dry_run_ok", notes="Applied" if live else "Filled"
    )

    with patch("jobpilot.engine.BrowserSession", FakeSession), \
         patch("jobpilot.engine.random_delay"), \
         patch("jobpilot.engine.dispatch_recruiter_email", side_effect=RuntimeError("Gmail tab timeout")), \
         patch.dict("jobpilot.engine.ADAPTERS", {"naukri": lambda: fake_adapter}):
        summary = run_approved(cfg, lambda: run_pipeline(
            cfg, live=True, platforms=["naukri"], respect_active_hours=False, gemini=mock_gemini
        ))

    # First applied (even though email threw), second skipped in-batch by 30-day company cooldown
    assert summary["platforms"]["naukri"]["applied"] == 1
    assert summary["platforms"]["naukri"]["skipped"] == 1
    assert tracker.get_job(j1)["status"] == "applied"
    assert tracker.get_job(j2)["status"] == "skipped"


def test_requeue_resolved_manual_jobs_and_followup_gemini_fallback(tmp_path: Path) -> None:
    from jobpilot.engine import requeue_resolved_manual_jobs
    from jobpilot.config import load_answers
    from jobpilot.resume_parser import load_profile

    cfg = _build_workspace(tmp_path)
    tracker = JobTracker(tmp_path / "data" / "jobpilot.db")

    # Job 1: open-ended question with no saved answer. Only a written answer could fill it,
    # so it must stay manual for review rather than requeue by itself.
    j1, _ = tracker.upsert_discovered_job("wellfound", "https://wellfound.com/jobs/295", "Full Stack Engineer", "Sample Labs", "Remote", "")
    tracker.update_status(j1, "manual", notes="Previously unanswerable", missing_question="What are you building or learning right now that no one asked you to?")

    # Job 2: manual due to external Workday ATS (no missing_question) -> stays manual
    j2, _ = tracker.upsert_discovered_job("naukri", "https://naukri.com/j2", "AI Engineer", "WorkdayCo", "India", "")
    tracker.update_status(j2, "manual", notes="External site has no recognizable direct application form")

    mock_gemini = MagicMock()
    mock_gemini.generate_json.side_effect = GeminiAPIError("504 DEADLINE_EXCEEDED")

    fa = FormAnswerer(load_answers(tmp_path / "data" / "answers.yaml", tmp_path), load_profile(tmp_path / "data" / "profile.json"), gemini=mock_gemini)
    requeued = requeue_resolved_manual_jobs(tracker, fa)
    assert requeued == 0
    assert tracker.get_job(j1)["status"] == "manual"
    assert tracker.get_job(j2)["status"] == "manual"
    mock_gemini.generate_json.assert_not_called()

    # Followup draft fallback on GeminiAPIError
    fu = draft_followup_email(
        {"job_title": "AI Engineer", "company": "Acme", "subject": "Application", "sent_at": "2026-11-25"},
        load_profile(tmp_path / "data" / "profile.json"),
        gemini=mock_gemini,
    )
    assert "Acme" in fu.body and "Asha" in fu.body


def test_profile_audit_fallback_and_wellfound_audit_in_markdown(tmp_path: Path) -> None:
    mock_gemini = MagicMock()
    mock_gemini.generate_json.side_effect = GeminiAPIError("503 UNAVAILABLE")
    out_md = tmp_path / "profile_copy.md"

    report = audit_and_generate_profile_copy(
        profile={
            "name": "Asha Devi Rao",
            "summary": "AI Engineer building RAG, LangChain, and LangGraph apps.",
            "skills": ["Python", "LangChain", "LangGraph", "RAG", "React", "NestJS"],
            "projects": [{"name": "Nestaro", "tech_stack": ["React", "NestJS", "PostgreSQL"]}],
            "certifications": ["Applied Data Analysis, Example Academy, Aug 2025 – Jul 2026."],
        },
        current_linkedin={"headline": "ML Engineer at Initech Services"},
        current_naukri={"headline": "Data Analyst"},
        current_wellfound={"bio": "AI Engineer"},
        output_md_path=out_md,
        gemini=mock_gemini,
        exclude_terms=["Initech", "Initech Services"],
    )
    text = out_md.read_text(encoding="utf-8")
    assert "Nestaro" in text
    assert report.recommended_copy.wellfound_bio
    assert any("Initech" in x for x in report.linkedin_unsupported_by_resume)


def test_dashboard_html_routes_and_healthy_doctor_integration(tmp_path: Path, monkeypatch) -> None:
    cfg = _build_workspace(tmp_path)
    db_path = tmp_path / "data" / "jobpilot.db"
    ans_path = tmp_path / "data" / "answers.yaml"
    tracker = JobTracker(db_path)
    profile_path = tmp_path / "data" / "profile.json"  # a healthy setup has an email and a phone
    contact = {"email": "asha@asharani.dev", "phone": "+91-98765-43210"}
    profile_path.write_text(json.dumps({**json.loads(profile_path.read_text(encoding="utf-8")), **contact}), encoding="utf-8")

    jid, _ = tracker.upsert_discovered_job("linkedin", "https://linkedin.com/jobs/view/77", "GenAI Dev", "Acme", "Remote", "")
    tracker.update_status(jid, "manual", notes="FILL_ME", missing_question="What is your expected CTC?")
    eid = tracker.record_recruiter_email("hr@acme.ai", jid, "Acme", "Subj", "Body", "gmail_smtp", "sent", sent_at=(datetime.now().astimezone() - timedelta(days=8)).isoformat())
    tracker.save_followup_draft(eid, "Follow-up", "Polite note")

    app = create_app(db_path=db_path, answers_path=ans_path, project_root=tmp_path)
    app.test_client_class = Browser
    client = app.test_client()

    # HTML form submission for manual answer
    r1 = client.post("/answer-manual", data={"job_id": jid, "question": "What is your expected CTC?", "answer": "Negotiable"}, follow_redirects=True)
    assert r1.status_code == 200
    assert tracker.get_job(jid)["status"] == "queued"

    # Follow-up approval HTML route
    r2 = client.post("/followup-action", data={"email_id": eid, "action": "followup_approved"}, follow_redirects=True)
    assert r2.status_code == 200
    assert tracker.list_followup_drafts() == []

    # Doctor with healthy mocked env + Chrome CDP logins (clear any leaked host env values)
    monkeypatch.setenv("GEMINI_API_KEY", "real-looking-test-key")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
    monkeypatch.setenv("GMAIL_ADDRESS", "a@gmail.com")
    monkeypatch.setenv("GMAIL_APP_PASSWORD", "abcdefghijklmnop")
    (tmp_path / ".env").write_text("GEMINI_API_KEY=real-looking-test-key\nGEMINI_MODEL=gemini-3.5-flash-lite\nGMAIL_ADDRESS=a@gmail.com\nGMAIL_APP_PASSWORD=abcdefghijklmnop\n", encoding="utf-8")

    class _FakeCDP:
        def __init__(self, *a, **k): pass
        def __enter__(self): return self
        def __exit__(self, *a): pass
        def get_or_open_tab(self, *a, **k): return MagicMock()

    with patch("jobpilot.doctor.is_cdp_ready", return_value=True), \
         patch("jobpilot.doctor.ChromeCDPSession", _FakeCDP), \
         patch("jobpilot.doctor.check_site_login", return_value=(True, "Signed in")):
        doc = run_doctor(cfg, check_browser_logins=True)

    assert doc["healthy"] is True


def test_cli_workflows_status_and_retry_manual(tmp_path: Path, capsys) -> None:
    cfg_file = tmp_path / "config.yaml"
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    resume = data_dir / "resume.pdf"
    resume.write_bytes(b"%PDF-1.4\n%test\n")
    (data_dir / "profile.json").write_text(
        json.dumps({"name": "Asha Devi Rao", "skills": ["Python"], "projects": [{"name": "Nestaro", "tech_stack": ["React"], "highlights": ["Live marketplace"]}], "_resume_sha256": compute_file_sha256(resume)}),
        encoding="utf-8",
    )
    (data_dir / "answers.yaml").write_text("personal:\n  city: Mysuru\n", encoding="utf-8")

    import yaml
    cfg = _build_workspace(tmp_path)
    cfg_file.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    tracker = JobTracker(data_dir / "jobpilot.db")
    jid, _ = tracker.upsert_discovered_job("wellfound", "https://wellfound.com/jobs/1", "AI Eng", "Co", "Remote", "")
    tracker.update_status(jid, "manual", notes="Earlier", missing_question="What is your current city?")

    rc = cli_main.main(["--config", str(cfg_file), "retry-manual"])
    assert rc == 0
    assert tracker.get_job(jid)["status"] == "queued"

    rc_status = cli_main.main(["--config", str(cfg_file), "status"])
    assert rc_status == 0
    out = capsys.readouterr().out
    assert "queued" in out.lower()


def test_is_cdp_ready_falls_back_from_localhost_to_127_0_0_1() -> None:
    from unittest.mock import MagicMock, patch
    from jobpilot.browser import is_cdp_ready

    ok_resp = MagicMock()
    ok_resp.__enter__.return_value = ok_resp
    ok_resp.status = 200

    seen_urls: list[str] = []

    def fake_urlopen(url: str, timeout: float = 0):
        seen_urls.append(url)
        if "://localhost:" in url:
            raise TimeoutError("IPv6 ::1 timed out")
        return ok_resp

    with patch("jobpilot.browser.urllib.request.urlopen", side_effect=fake_urlopen):
        assert is_cdp_ready("http://localhost:9222", timeout=1.5) is True

    assert any("://127.0.0.1:9222/json/version" in u for u in seen_urls)
