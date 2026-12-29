"""A site with enabled: false is never searched, requeued or sent to; the list says what it cannot know."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from jobpilot import approvals as ap
from jobpilot import engine
from jobpilot.config import load_config
from tests.test_approvals import NOW, Desk


@pytest.fixture
def desk(tmp_path: Path) -> Desk:
    return Desk(tmp_path)


def test_indeed_is_switched_off_in_the_config() -> None:
    assert ap.switched_off(load_config(), "indeed")


def test_stored_jobs_of_a_switched_off_site_are_left_alone(desk: Desk) -> None:
    queued = desk.add(site="indeed")
    manual = desk.add(site="indeed", status="manual", missing_question="Which city do you live in?")
    assert desk.propose() == []
    answerer = SimpleNamespace(can_answer=lambda *a: True)
    assert engine.requeue_resolved_manual_jobs(desk.tracker, answerer, config=desk.config) == 0
    assert engine._manual_jobs_for_agent(desk.tracker, {**desk.config}, None) == []
    refused = engine._single_job_refused(None, {"tracker": desk.tracker, "plat": "indeed", "config": desk.config})
    assert "switched off" in refused["notes"]
    assert desk.tracker.get_job(manual)["status"] == "manual"
    assert desk.tracker.get_job(queued)["status"] == "queued"


def test_a_run_asked_for_it_by_name_does_not_visit_it(desk: Desk, monkeypatch: pytest.MonkeyPatch) -> None:
    def no_browser(*a: object, **k: object) -> None:
        raise AssertionError("a switched-off site was opened")

    monkeypatch.setattr(engine, "BrowserSession", no_browser)
    desk.add(site="indeed")
    config = {**desk.config, "storage": {"db_path": str(desk.db)}}
    summary = engine.run_pipeline(
        config, platforms=["indeed"], respect_active_hours=False, gemini=SimpleNamespace(), auto_refresh_profile=False
    )
    assert summary["platforms"] == {}


def test_the_list_says_when_the_apply_type_is_not_known(desk: Desk) -> None:
    unknown, known = desk.add(site="naukri", score=90), desk.add(site="naukri", apply_type="platform")
    items = {i["job_id"]: i for i in ap.propose(desk.db, desk.config, NOW)}
    assert "Apply type not checked yet" in items[unknown]["cv_note"]
    assert items[known]["cv_note"] == ""
    text = ap.list_text(desk.db, desk.config, list(items.values()), NOW)
    assert text.count("Apply type not checked yet") == 1
    # The note is not part of what you approve.
    assert ap.approve(desk.db, [unknown], NOW)
    assert desk.check(unknown) == []


@pytest.mark.parametrize("cdp_ok", [True, False])
def test_doctor_never_opens_a_switched_off_site(tmp_path, cdp_ok):
    from jobpilot import doctor

    config = {"_project_root": str(tmp_path), "platforms": {"indeed": {"enabled": False}, "naukri": {"enabled": False}}}
    with patch.object(doctor, "is_cdp_ready", return_value=cdp_ok), \
         patch.object(doctor, "ChromeCDPSession") as chrome, \
         patch.object(doctor, "check_site_login", return_value=(False, "Signed out")) as check:
        report = doctor.run_doctor(config)

    assert not {"indeed", "naukri", "gmail"} & set(report["logins"])
    assert not {"indeed", "naukri", "gmail"} & {c.args[1] for c in check.call_args_list}
    assert "linkedin" in report["logins"]
    session = chrome.return_value.__enter__.return_value
    assert not any("indeed" in str(c) for c in session.get_or_open_tab.call_args_list)
    assert not any("--platform indeed" in fix for fix in report["fixes"])
