"""Regression tests: apply-manual opens a working CDP session, and AI-agent CAPTCHA stops are tagged by site."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from jobpilot.ai_browser_agent import AIBrowserAgent, platform_for_page
from jobpilot.engine import run_manual_queue
from jobpilot.platforms.base import ApplyResult, TailoredContent
from jobpilot.safety import CaptchaOrBlockError
from jobpilot.tracker import JobTracker
from tests.test_workflows_integration import _build_workspace


def _page(url: str, captcha_visible: bool = False) -> MagicMock:
    page = MagicMock()
    page.url = url
    page.title.return_value = "Apply"
    loc = MagicMock()
    loc.inner_text.return_value = "Apply for AI Engineer"
    loc.first.inner_text.return_value = "Apply for AI Engineer"
    loc.first.is_visible.return_value = captcha_visible
    page.locator.return_value = loc
    page.eval_on_selector_all.return_value = []
    page.evaluate.return_value = []
    return page


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("https://www.linkedin.com/jobs/view/1", "linkedin"),
        ("https://linkedin.com/jobs/view/1", "linkedin"),
        ("https://www.naukri.com/job-listings-x", "naukri"),
        ("https://acme.wd5.myworkdayjobs.com/en-US/careers/job/1", "external"),
        ("https://notlinkedin.com/jobs", "external"),
        ("https://linkedin.com.evil.example/jobs", "external"),
        ("about:blank", "external"),
    ],
)
def test_platform_for_page_classifies_by_hostname(url: str, expected: str) -> None:
    assert platform_for_page(_page(url)) == expected


@pytest.mark.parametrize(
    ("url", "expected_platform"),
    [
        ("https://acme.wd5.myworkdayjobs.com/job/1", "external"),
        ("https://www.linkedin.com/jobs/view/1", "linkedin"),
    ],
)
def test_ai_agent_captcha_is_tagged_with_the_page_site(tmp_path: Path, url: str, expected_platform: str) -> None:
    agent = AIBrowserAgent(gemini=MagicMock(), profile={}, answers={}, max_steps=2)
    tailored = TailoredContent(cover_note="N", email_subject="S", email_body="B")
    with pytest.raises(CaptchaOrBlockError) as exc_info:
        agent.apply_on_page(
            page=_page(url, captcha_visible=True),
            job={"id": 1, "title": "AI Engineer", "company": "Acme", "url": url},
            tailored=tailored,
            resume_path=tmp_path / "resume.pdf",
        )
    assert exc_info.value.platform == expected_platform


class _FakeCDP:
    instances: list[_FakeCDP] = []

    def __init__(self, cdp_url: str = "") -> None:
        self.cdp_url = cdp_url
        self.page = MagicMock()
        _FakeCDP.instances.append(self)

    def __enter__(self) -> _FakeCDP:
        return self

    def __exit__(self, *a: object) -> None:
        pass

    def get_or_open_tab(self, domain: str, fallback_url: str | None = None, navigate_if_new: bool = True) -> MagicMock:
        return self.page


def _manual_workspace(tmp_path: Path) -> tuple[dict, JobTracker, list[int]]:
    cfg = _build_workspace(tmp_path)
    tracker = JobTracker(tmp_path / "data" / "jobpilot.db")
    ids = []
    for n in (1, 2):
        job_id, _ = tracker.upsert_discovered_job(
            "naukri", f"https://acme.example.com/jobs/{n}", f"AI Eng {n}", f"Co{n}", "India", "Python"
        )
        tracker.update_status(job_id=job_id, status="manual", notes="External ATS")
        ids.append(job_id)
    return cfg, tracker, ids


def _run(cfg: dict, apply_side_effect: list) -> dict:
    _FakeCDP.instances.clear()
    tailored = TailoredContent(cover_note="N", email_subject="S", email_body="B")
    with patch("jobpilot.engine.ChromeCDPSession", _FakeCDP), \
         patch("jobpilot.engine.tailor_for_job", return_value=tailored), \
         patch("jobpilot.engine.build_ats_resume", side_effect=lambda **kw: kw["fallback_resume_path"]), \
         patch("jobpilot.engine.extract_visible_recruiter_email", return_value=""), \
         patch("jobpilot.engine.random_delay"), \
         patch.object(AIBrowserAgent, "apply_on_page", side_effect=apply_side_effect):
        return run_manual_queue(cfg, live=False, respect_active_hours=False, gemini=MagicMock())


def test_manual_queue_opens_cdp_session_and_processes_jobs(tmp_path: Path) -> None:
    cfg, tracker, ids = _manual_workspace(tmp_path)
    stats = _run(cfg, [(ApplyResult(status="dry_run_ok", notes="ok"), "")] * 2)
    assert len(_FakeCDP.instances) == 1
    assert stats["processed"] == 2
    assert stats["dry_run_ok"] == 2
    assert {tracker.get_job(i)["status"] for i in ids} == {"dry_run_ok"}


def test_manual_queue_external_captcha_skips_only_that_job(tmp_path: Path) -> None:
    cfg, tracker, ids = _manual_workspace(tmp_path)
    stats = _run(
        cfg,
        [
            CaptchaOrBlockError(platform="external", reason="captcha", url="https://acme.example.com"),
            (ApplyResult(status="dry_run_ok", notes="ok"), ""),
        ],
    )
    assert stats["processed"] == 2
    assert stats["manual"] == 1
    assert stats["dry_run_ok"] == 1
    assert "halted_by_safety" not in stats


def test_manual_queue_portal_captcha_halts_queue(tmp_path: Path) -> None:
    cfg, tracker, ids = _manual_workspace(tmp_path)
    stats = _run(
        cfg,
        [
            CaptchaOrBlockError(platform="linkedin", reason="captcha", url="https://www.linkedin.com"),
            (ApplyResult(status="dry_run_ok", notes="ok"), ""),
        ],
    )
    assert stats["processed"] == 1
    assert stats["halted_by_safety"] is True


def test_manual_queue_unexpected_agent_error_does_not_abort(tmp_path: Path) -> None:
    cfg, tracker, ids = _manual_workspace(tmp_path)
    stats = _run(cfg, [RuntimeError("boom"), (ApplyResult(status="dry_run_ok", notes="ok"), "")])
    assert stats["processed"] == 2
    assert stats["manual"] == 1
    assert stats["dry_run_ok"] == 1


def test_manual_queue_respects_platform_daily_cap(tmp_path: Path) -> None:
    cfg, tracker, ids = _manual_workspace(tmp_path)
    cfg["platforms"]["naukri"]["daily_cap"] = 1
    stats = _run(cfg, [(ApplyResult(status="dry_run_ok", notes="ok"), "")] * 2)
    assert stats["processed"] == 1
    assert stats["dry_run_ok"] == 1
    assert stats["skipped_daily_cap"] == 1
    assert sorted(tracker.get_job(i)["status"] for i in ids) == ["dry_run_ok", "manual"]


def test_manual_queue_respects_experience_and_leaves_apply_by_hand_rows_alone(tmp_path: Path) -> None:
    cfg, tracker, ids = _manual_workspace(tmp_path)
    cfg.setdefault("matching", {}).update({"max_years_experience": 1, "review_max_years_experience": 2})

    def _row(slug: str, company: str) -> int:
        job_id, _ = tracker.upsert_discovered_job(
            "naukri", f"https://www.naukri.com/job-listings-{slug}", "AI Engineer", company, "India", "Python"
        )
        tracker.update_status(job_id=job_id, status="manual", notes="External ATS")
        return job_id

    senior = _row("genai-engineer-acme-nagpur-5-to-10-years-900000000105", "SeniorCo")
    two = _row("ai-engineer-beta-nagpur-2-to-5-years-020426508722", "TwoCo")
    kit = _row("ai-engineer-gamma-nagpur-0-to-1-years-020426508723", "KitCo")
    tracker.set_fields(kit, lane="you_apply")

    calls: list[tuple[str, bool]] = []

    def fake_apply(**kw: object) -> tuple[ApplyResult, str]:
        calls.append((kw["job"]["company"], bool(kw["live"])))
        return ApplyResult(status="applied" if kw["live"] else "dry_run_ok", notes="ok"), ""

    _FakeCDP.instances.clear()
    tailored = TailoredContent(cover_note="N", email_subject="S", email_body="B")
    with patch("jobpilot.engine.ChromeCDPSession", _FakeCDP), \
         patch("jobpilot.engine.tailor_for_job", return_value=tailored), \
         patch("jobpilot.engine.build_ats_resume", side_effect=lambda **kw: kw["fallback_resume_path"]), \
         patch("jobpilot.engine.extract_visible_recruiter_email", return_value=""), \
         patch("jobpilot.engine.random_delay"), \
         patch.object(AIBrowserAgent, "apply_on_page", side_effect=fake_apply):
        run_manual_queue(cfg, live=True, respect_active_hours=False, gemini=MagicMock())

    companies = [c for c, _ in calls]
    # 5-10 years: never opened, skipped for experience.
    assert "SeniorCo" not in companies
    assert tracker.get_job(senior)["status"] == "skipped"
    assert tracker.get_job(senior)["skip_category"] == "years_required"
    # 2-5 years: filled as a dry run and held for approval, even with the review lane switched off.
    assert ("TwoCo", False) in calls and ("TwoCo", True) not in calls
    assert tracker.get_job(two)["status"] == "review"
    assert tracker.get_job(two)["years_required"] == 2.0
    # Apply-by-hand rows are yours; the agent does not get them back.
    assert "KitCo" not in companies
    assert tracker.get_job(kit)["status"] == "manual"
    # Ordinary rows are filled too, and nothing at all is submitted from here.
    assert ("Co1", False) in calls and not any(live for _, live in calls)
