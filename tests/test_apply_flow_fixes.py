"""Regression tests for the apply-flow fixes: radio fallback, already-applied, real dry runs, apply-url."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

from jobpilot.engine import _platform_for_url, run_single_job
from jobpilot.platforms import external_apply as ext
from jobpilot.platforms.base import ApplyResult, TailoredContent
from jobpilot.tracker import JobTracker
from tests.test_workflows_integration import _build_workspace


def test_check_radio_falls_back_to_forced_check_when_label_click_hangs() -> None:
    radio = MagicMock()
    radio.is_checked.return_value = False
    radio.check.side_effect = [Exception("element is not visible"), None]
    label = MagicMock()
    label.click.side_effect = Exception("Timeout 3000ms exceeded")

    ext._check_radio(radio, label)

    label.click.assert_called_once_with(timeout=3000)
    assert radio.check.call_args_list[-1].kwargs == {"force": True, "timeout": 3000}


def test_check_radio_stops_after_label_click_selects_it() -> None:
    radio = MagicMock()
    radio.is_checked.return_value = True
    ext._check_radio(radio, MagicMock())
    radio.check.assert_not_called()


def _ext_page(body: str, already_marker: bool = False) -> MagicMock:
    page = MagicMock()
    page.url = "https://internshala.com/job/detail/x"
    loc = MagicMock()
    loc.inner_text.return_value = body
    loc.first.inner_text.return_value = body
    loc.first.is_visible.return_value = already_marker
    loc.first.count.return_value = 1 if already_marker else 0
    loc.count.return_value = 1 if already_marker else 0
    page.locator.return_value = loc
    page.frames = [page]
    return page


def test_external_site_already_applied_is_skipped_without_filling() -> None:
    page = _ext_page("Operations Executive\nYou have already applied to this job", already_marker=False)
    trigger = MagicMock()
    trigger.get_attribute.return_value = ""
    with patch.object(ext, "check_page_safety"), \
         patch.object(ext, "_advance_past_redirect_or_landing", return_value=(page, False)), \
         patch.object(ext, "_fill_external_form") as fill, \
         patch.object(ext.time, "sleep"):
        page.context = MagicMock(spec=[])  # no expect_page -> same tab
        res = ext.apply_on_external_site(page, trigger, {"url": "u"}, MagicMock(), MagicMock(), Path("r.pdf"), live=True)
    assert res.status == "skipped"
    assert "Already applied" in res.notes
    fill.assert_not_called()


def test_external_dry_run_fills_form_but_never_submits() -> None:
    page = _ext_page("Apply for Operations Executive")
    trigger = MagicMock()
    trigger.get_attribute.return_value = ""
    with patch.object(ext, "check_page_safety"), \
         patch.object(ext, "_advance_past_redirect_or_landing", return_value=(page, False)), \
         patch.object(ext, "_has_already_applied_marker", return_value=False), \
         patch.object(ext, "_fill_external_form", return_value=(True, "Dry run filled 4 field(s)", "")) as fill, \
         patch.object(ext.time, "sleep"):
        page.context = MagicMock(spec=[])
        res = ext.apply_on_external_site(page, trigger, {"url": "u"}, MagicMock(), MagicMock(), Path("r.pdf"), live=False)
    assert res.status == "dry_run_ok"
    assert fill.call_args.kwargs["submit"] is False


def test_platform_for_url() -> None:
    assert _platform_for_url("https://www.linkedin.com/jobs/view/9000000103/") == "linkedin"
    assert _platform_for_url("https://internshala.com/job/detail/x") == "internshala"
    assert _platform_for_url("https://careers.acme.com/job/1") == "external"


def test_apply_url_refuses_to_reapply_and_never_touches_profile(tmp_path: Path) -> None:
    cfg = _build_workspace(tmp_path)
    tracker = JobTracker(tmp_path / "data" / "jobpilot.db")
    url = "https://www.linkedin.com/jobs/view/123/"
    job_id, _ = tracker.upsert_discovered_job("linkedin", url, "Ops Exec", "Acme", "Noida", "Support")
    tracker.update_status(job_id=job_id, status="applied", notes="Submitted")
    profile_file = tmp_path / "data" / "profile.json"
    before = profile_file.read_bytes()

    with patch("jobpilot.engine.ChromeCDPSession") as cdp:
        res = run_single_job(cfg, url, resume_path=tmp_path / "data" / "resume.pdf", live=True, gemini=MagicMock())

    assert res["status"] == "applied"
    assert "not resubmitting" in res["notes"]
    cdp.assert_not_called()
    assert profile_file.read_bytes() == before


def test_apply_url_dry_run_uses_given_resume_as_is(tmp_path: Path) -> None:
    cfg = _build_workspace(tmp_path)
    cfg["platforms"]["linkedin"]["enabled"] = True  # a switched-off site is never run
    custom = tmp_path / "custom.pdf"
    custom.write_bytes(b"%PDF-1.4\n%custom\n")
    profile_file = tmp_path / "data" / "profile.json"
    before = profile_file.read_bytes()

    session = MagicMock()
    session.__enter__.return_value = session
    page = MagicMock()
    session.get_or_open_tab.return_value = page
    adapter = MagicMock()
    adapter.apply.return_value = ApplyResult(status="dry_run_ok", notes="filled; stopped before Submit")
    tailored = TailoredContent(cover_note="N", email_subject="S", email_body="B")

    with patch("jobpilot.engine.ChromeCDPSession", return_value=session), \
         patch("jobpilot.engine.tailor_for_job", return_value=tailored), \
         patch("jobpilot.engine.build_ats_resume") as build, \
         patch("jobpilot.engine.time.sleep"), \
         patch("jobpilot.platforms.linkedin.LinkedInAdapter._extract_sdui_details", return_value=("Ops Exec", "Acme", "Noida", "desc")), \
         patch.dict("jobpilot.engine.ADAPTERS", {"linkedin": lambda: adapter}):
        res = run_single_job(cfg, "https://www.linkedin.com/jobs/view/999/", resume_path=custom, live=False, gemini=MagicMock())

    assert res["status"] == "dry_run_ok"
    assert res["company"] == "Acme"
    assert adapter.apply.call_args.kwargs["resume_path"] == custom
    assert adapter.apply.call_args.kwargs["live"] is False
    build.assert_not_called()
    assert profile_file.read_bytes() == before
