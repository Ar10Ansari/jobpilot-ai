"""Integration tests for config, safety, tailor, emailer, resume_parser, platforms, and dashboard."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from unittest.mock import MagicMock, patch
from zoneinfo import ZoneInfo

from pypdf import PdfWriter

from jobpilot.config import get_gemini_model
from jobpilot.dashboard import create_app
from jobpilot.emailer import send_recruiter_email
from jobpilot.platforms.linkedin import build_linkedin_search_url
from jobpilot.platforms.naukri import build_naukri_search_url
from jobpilot.resume_parser import CandidateProfile, EducationItem, ProjectItem, parse_resume
from jobpilot.safety import detect_captcha_or_block, is_within_active_hours
from jobpilot.tailor import extract_recruiter_email
from jobpilot.tracker import JobTracker


def test_gemini_model_reads_from_env(monkeypatch) -> None:
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    assert get_gemini_model() == "gemini-2.5-flash"

    monkeypatch.setenv("GEMINI_MODEL", "gemini-3.5-flash")
    assert get_gemini_model() == "gemini-3.5-flash"


def test_extract_recruiter_email_literal_only() -> None:
    desc_with_email = "Send your resume to hiring.team@acmelabs.in or apply below. Do not reply to noreply@linkedin.com."
    assert extract_recruiter_email(desc_with_email) == "hiring.team@acmelabs.in"

    desc_noreply_only = "Notifications come from noreply@company.com and privacy@example.com."
    assert extract_recruiter_email(desc_noreply_only) == ""

    assert extract_recruiter_email("Apply via Easy Apply only.") == ""


def test_platform_search_urls_enforce_entry_level_filters() -> None:
    li_url = build_linkedin_search_url("AI Engineer", "India", exp_levels="1,2", easy_apply=True)
    assert "f_E=1%2C2" in li_url
    assert "f_AL=true" in li_url

    nk_url = build_naukri_search_url("Generative AI Engineer", "Remote", experience=0)
    assert "experience=0" in nk_url


def test_safety_captcha_and_active_hours() -> None:
    assert detect_captcha_or_block(
        "https://www.linkedin.com/checkpoint/challenge/123",
        "Security Verification",
        "Let's do a quick security check",
    ) is not None
    assert detect_captcha_or_block(
        "https://wellfound.com/jobs",
        "Just a moment...",
        "Checking your browser before accessing",
    ) is not None
    assert detect_captcha_or_block(
        "https://www.linkedin.com/jobs/search/",
        "AI Engineer Jobs",
        "Apply to AI Engineer roles",
    ) is None

    cfg = {"safety": {"active_hours": {"start": "09:00", "end": "22:00", "timezone": "Asia/Kolkata"}}}
    tz = ZoneInfo("Asia/Kolkata")
    assert is_within_active_hours(cfg, now=datetime(2026, 11, 28, 14, 0, tzinfo=tz)) is True
    assert is_within_active_hours(cfg, now=datetime(2026, 11, 28, 23, 30, tzinfo=tz)) is False


def test_emailer_dry_run_vs_live(tmp_path: Path, monkeypatch) -> None:
    pdf = tmp_path / "resume.pdf"
    pdf.write_bytes(b"%PDF-1.4\n%fake\n")

    sent_dry, status_dry = send_recruiter_email("hr@acme.com", "Application", "Hello", pdf, live=False)
    assert sent_dry is False
    assert status_dry == "dry_run_skipped_email"

    monkeypatch.setenv("GMAIL_ADDRESS", "sender@gmail.com")
    monkeypatch.setenv("GMAIL_APP_PASSWORD", "abcd1234efgh5678")
    with patch("jobpilot.emailer.smtplib.SMTP_SSL") as mock_smtp:
        sent_live, status_live = send_recruiter_email("hr@acme.com", "Application", "Hello", pdf, live=True)
        assert sent_live is True
        assert status_live == "gmail_smtp"
        mock_smtp.assert_called_once()


def test_resume_parser_with_mock_pdf_and_gemini(tmp_path: Path) -> None:
    pdf_path = tmp_path / "resume.pdf"
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    with open(pdf_path, "wb") as f:
        writer.write(f)

    out_json = tmp_path / "profile.json"
    mock_gemini = MagicMock()
    mock_gemini.generate_json.return_value = CandidateProfile(
        name="Asha Rani Verma",
        location="Jaipur, India",
        skills=["Python", "SQL", "GenAI"],
        projects=[ProjectItem(name="Project A", description="Built ML pipeline", tech_stack=["Python"])],
        education=[EducationItem(degree="B.S. Computer Science", institution="University", year="2023")],
        target_roles=["AI Engineer", "Generative AI Engineer", "GenAI/LLM Application Developer"],
        keywords=[f"kw{i}" for i in range(25)],
    )

    with patch("jobpilot.resume_parser.extract_pdf_text", return_value="Asha Rani Verma\nB.S. Computer Science 2023"):
        result = parse_resume(pdf_path, out_json, gemini=mock_gemini)

    assert out_json.exists()
    assert result["name"] == "Asha Rani Verma"
    assert len(result["keywords"]) == 25


def test_flask_dashboard_renders_counts_and_api(tmp_path: Path) -> None:
    db_path = tmp_path / "dash.db"
    tracker = JobTracker(db_path=db_path)
    jid, _ = tracker.upsert_discovered_job(
        platform="linkedin",
        url="https://www.linkedin.com/jobs/view/999/",
        title="Entry Level AI Engineer",
        company="SynthCorp",
        location="Remote",
        description="Contact jobs@synthcorp.ai",
        recruiter_email="jobs@synthcorp.ai",
    )
    tracker.update_match(jid, score=91, years_required=0.0, match_reason="Strong match", status="dry_run_ok", notes="Dry run ok")

    app = create_app(db_path=db_path)
    client = app.test_client()

    resp = client.get("/")
    assert resp.status_code == 200
    html = resp.get_data(as_text=True)
    assert "Entry Level AI Engineer" in html
    assert "SynthCorp" in html
    assert "jobs@synthcorp.ai" in html

    api_resp = client.get("/api/jobs?platform=linkedin&status=dry_run_ok")
    assert api_resp.status_code == 200
    payload = api_resp.get_json()
    assert payload["counts"]["dry_run_ok"] == 1
    assert len(payload["jobs"]) == 1
