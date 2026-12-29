"""Nothing is submitted without your yes of today, whichever way the engine gets to the Submit button.

The adapter and the agent here are fakes that do what the real ones do: they ask
job["_before_submit"] and "send" only when it returns no reasons. Nothing goes online.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from jobpilot import approvals, engine
from jobpilot.dashboard import create_app
from jobpilot.platforms.base import ApplyResult
from jobpilot.safety import CaptchaOrBlockError
from jobpilot.tailor import TailoredContent
from jobpilot.tracker import JobTracker

from tests.approval_helper import db_of, say_yes
from tests.test_engine_fixes import Page
from tests.test_workflows_integration import _build_workspace

SITE = "linkedin"
ROUTES = ("run loop", "autopilot", "apply-url", "retry", "external site", "ai agent", "dashboard")
SENT: list[dict[str, Any]] = []
OPENED: list[str] = []


def _press_submit(job: dict[str, Any], letter: str, cv: Path) -> ApplyResult:
    """What every adapter does on a live run: ask, and click only when there is no reason against it."""
    job["_cv_sent"] = Site.cv_sent or {"kind": "uploaded", "name": str(cv)}
    reasons = job["_before_submit"]()
    if reasons:
        return ApplyResult("manual", f"Stopped before Submit: {'; '.join(reasons)}", handoff=False)
    SENT.append({"id": job["id"], "letter": letter, "cv": Path(cv).read_bytes()})
    return ApplyResult("applied", "Confirmed by the site")


class Site:
    """A job site. `during` runs while the form is being filled; `outcome` replaces the usual result."""

    hands_over = False
    during: Any = None
    outcome: Any = None
    cv_sent: Any = None

    def iter_discover(self, *_a: Any, **_k: Any):
        return iter(())

    def apply(self, page, job, tailored, form_answerer, resume_path, live=False):
        OPENED.append(job["title"])
        if type(self).hands_over:
            return ApplyResult("manual", "No direct form found")
        if type(self).during:
            type(self).during(job, form_answerer)
        if not live:
            assert "_before_submit" not in job
            return ApplyResult("dry_run_ok", "Filled")
        result = _press_submit(job, tailored.cover_note, resume_path)
        if type(self).outcome and result.status == "applied":
            return type(self).outcome(job)
        return result


class Agent:
    def __init__(self, **kwargs: Any) -> None:
        self.answers = kwargs["answers"]

    def apply_on_page(self, page, job, tailored, resume_path, live, navigate_to_url):
        if not live:
            return ApplyResult("dry_run_ok", "Filled by the agent"), ""
        return _press_submit(job, tailored.cover_note, resume_path), ""


@pytest.fixture
def ws(tmp_path: Path):
    cfg = _build_workspace(tmp_path, daily_cap=10)
    cfg["platforms"][SITE]["enabled"] = True
    cfg["ai_browser_agent"] = {"enabled": False}
    SENT.clear()
    OPENED.clear()
    Site.hands_over, Site.during, Site.outcome, Site.cv_sent = False, None, None, None
    tracker = JobTracker(tmp_path / "data" / "jobpilot.db")
    tracker.record_run("dry_run", {"platforms": {}})  # the first run of autopilot has to be a dry one
    return cfg, tracker


def _add(tracker: JobTracker, n: int = 1, company: str = "", **fields: Any) -> int:
    """A job with its letter written, as an earlier run leaves it."""
    url = f"https://www.linkedin.com/jobs/view/{n}/"
    job_id, _ = tracker.upsert_discovered_job(
        SITE, url, f"AI Engineer {n}", company or f"Co{n}", "India", "Python and RAG"
    )
    tracker.update_match(job_id, 90, 0.0, "High", "queued")
    tracker.update_tailored(job_id, "My letter", "S", "B")
    if fields:
        tracker.set_fields(job_id, **fields)
    return job_id


def _go(cfg: dict[str, Any], tracker: JobTracker, route: str = "run loop", live: bool = True) -> Any:
    root = Path(cfg["_project_root"])
    session, cdp = MagicMock(), MagicMock()
    session.return_value.__enter__.side_effect = lambda: Page()
    session.return_value.__exit__.return_value = False
    cdp.return_value.__enter__.return_value = cdp.return_value
    cdp.return_value.__exit__.return_value = False
    cdp.return_value.get_or_open_tab.side_effect = lambda *_a, **_k: Page()
    if route == "ai agent":
        cfg["ai_browser_agent"], Site.hands_over = {"enabled": True}, True
    if route == "dashboard":
        client = create_app(db_of(cfg), root / "data" / "answers.yaml", root).test_client()
        for job in tracker.list_jobs():
            for button in ("/reset-tries", "/requeue", "/answer-manual"):
                client.post(button, data={"job_id": job["id"], "question": "Q", "answer": ""})
    new = TailoredContent(cover_note="Another letter", email_subject="S", email_body="B")
    with (
        patch.object(engine, "BrowserSession", session),
        patch.object(engine, "ChromeCDPSession", cdp),
        patch.object(engine, "AIBrowserAgent", Agent),
        patch.object(engine, "random_delay"),
        patch.object(engine.time, "sleep"),
        patch("jobpilot.workflow.time.sleep"),
        patch.object(engine, "tailor_for_job", return_value=new),
        patch.object(engine, "build_ats_resume", side_effect=lambda **kw: kw["fallback_resume_path"]),
        patch.object(engine, "extract_visible_recruiter_email", return_value=""),
        patch.object(engine, "verify_submission", return_value=False),
        patch.object(engine, "needs_profile_refresh", return_value=False),
        patch.object(engine, "maybe_run_weekly_naukri_refresh", return_value={}),
        patch.object(engine, "maybe_run_periodic_profile_sync", return_value={}),
        patch.dict(engine.ADAPTERS, {SITE: Site}),
    ):
        if route == "apply-url":
            return engine.run_single_job(cfg, tracker.get_job(1)["url"], live=live, gemini=MagicMock())
        if route == "autopilot":
            return engine.run_autopilot(cfg, live=live, platforms=[SITE], respect_active_hours=False, gemini=MagicMock())
        return engine.run_pipeline(
            cfg, live=live, platforms=[SITE], respect_active_hours=False, gemini=MagicMock(), auto_refresh_profile=False
        )


def _ready(tracker: JobTracker, route: str) -> int:
    job_id = _add(tracker, apply_type="external" if route == "external site" else "platform")
    if route == "retry":
        tracker.increment_attempts(job_id)
        tracker.update_status(job_id, "manual", notes="Apply error: Timeout 5000ms exceeded")
        engine.requeue_retryable_manual_jobs(tracker, SITE, 3, 10)
    return job_id


def _send_others(tracker: JobTracker, count: int, unverified: int = 0) -> None:
    for n in range(100, 100 + count):
        other = _add(tracker, n)
        if n < 100 + unverified:
            tracker.update_status(other, "manual", notes="NOT verified: Submit was clicked, no confirmation was seen")
        else:
            tracker.update_status(other, "applied", notes="Confirmed")


def _yesterday(cfg: dict[str, Any], tracker: JobTracker, job_id: int) -> None:
    then = datetime.now() - timedelta(days=1)
    approvals.propose(db_of(cfg), cfg, then)
    assert approvals.approve(db_of(cfg), [job_id], then)["approved"] == [job_id]


def _changed(what: str) -> Any:
    def change(cfg: dict[str, Any], tracker: JobTracker, job_id: int) -> None:
        say_yes(cfg, job_id)
        data = Path(cfg["_project_root"]) / "data"
        if what == "letter":
            tracker.update_tailored(job_id, "A changed letter", "S", "B")
        elif what == "cv":
            (data / "resume.pdf").write_bytes(b"%PDF-1.4 changed")
        elif what == "answer":
            with (data / "answers.yaml").open("a", encoding="utf-8") as f:
                f.write("\ncustom_questions:\n  Which shift?: Night\n")
        elif what == "profile":
            path = data / "profile.json"
            path.write_text(json.dumps({**json.loads(path.read_text("utf-8")), "email": "other@example.org"}), "utf-8")
        elif what == "job answer":
            tracker.set_fields(job_id, review_answers='[{"question": "Why us?", "answer": "New text"}]')
        elif what == "site stopped":
            approvals.stop_site(db_of(cfg), SITE, "security check")
        elif what == "ten sent":
            _send_others(tracker, 10, unverified=4)
        elif what == "same company":
            tracker.update_status(_add(tracker, 200, company="Co1"), "applied", notes="Confirmed")
        elif what == "removed":
            approvals.remove(db_of(cfg), [job_id])

    return change


BLOCKS = {
    "no yes": lambda *_a: None,
    "after midnight": _yesterday,
    **{w: _changed(w) for w in (
        "letter", "cv", "profile", "answer", "job answer", "site stopped", "ten sent", "same company", "removed"
    )},
}


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("block", BLOCKS)
def test_nothing_is_submitted(ws, route: str, block: str) -> None:
    cfg, tracker = ws
    job_id = _ready(tracker, route)
    BLOCKS[block](cfg, tracker, job_id)
    _go(cfg, tracker, route)
    assert SENT == [] and tracker.get_job(job_id)["status"] != "applied"


@pytest.mark.parametrize("route", ROUTES)
def test_an_approved_job_is_submitted_exactly_once_with_what_you_saw(ws, route: str) -> None:
    cfg, tracker = ws
    job_id = _ready(tracker, route)
    say_yes(cfg, job_id)
    cv = (Path(cfg["_project_root"]) / "data" / "resume.pdf").read_bytes()
    for _ in range(2):
        _go(cfg, tracker, route)
    assert [{"id": job_id, "letter": "My letter", "cv": cv}] == SENT
    assert tracker.get_job(job_id)["status"] == "applied"
    assert approvals.usage_today(db_of(cfg), SITE)["confirmed"] == 1


@pytest.mark.parametrize("route", ROUTES)
def test_a_dry_run_never_submits_even_with_a_yes(ws, route: str) -> None:
    cfg, tracker = ws
    say_yes(cfg, _ready(tracker, route))
    _go(cfg, tracker, route, live=False)
    assert SENT == []


def test_a_job_that_may_not_be_sent_opens_no_page_and_loses_no_try(ws) -> None:
    cfg, tracker = ws
    job_id = _add(tracker)
    say_yes(cfg, job_id)
    tracker.update_tailored(job_id, "A changed letter", "S", "B")
    stats = _go(cfg, tracker)["platforms"][SITE]
    job = tracker.get_job(job_id)
    assert OPENED == [] and (job["status"], job["attempts"]) == ("queued", 0)
    assert "letter is not what you approved" in stats["not_sent"][0]


def test_a_cv_that_changes_while_the_form_is_filled_stops_the_click(ws) -> None:
    cfg, tracker = ws
    job_id = _add(tracker)
    say_yes(cfg, job_id)
    cv = Path(cfg["_project_root"]) / "data" / "resume.pdf"
    Site.during = lambda *_a: cv.write_bytes(b"%PDF-1.4 other")
    stats = _go(cfg, tracker)["platforms"][SITE]
    job = tracker.get_job(job_id)
    assert OPENED and SENT == []
    assert (job["status"], job["attempts"]) == ("queued", 0) and "CV is not" in stats["not_sent"][0]


def test_ten_a_day_is_the_most_and_config_cannot_raise_it(ws) -> None:
    cfg, tracker = ws
    cfg["platforms"][SITE]["daily_cap"] = 50
    _send_others(tracker, 9, unverified=3)
    ids = [_add(tracker, n) for n in (1, 2)]
    say_yes(cfg)
    # A second yes, given while a place was still free, does not make an eleventh.
    with approvals._connect(db_of(cfg), write=True) as conn:
        conn.execute(
            "INSERT OR IGNORE INTO daily_approvals SELECT day, ?, site, state, site_limit, cv_path, answers_path, "
            "cv_hash, letter_hash, answers_hash, changed, shown_at, approved_at, submit_started_at, "
            "profile_path, profile_hash, cv_source, warnings, location "
            "FROM daily_approvals WHERE job_id = ?", (ids[1], ids[0]),
        )
    _go(cfg, tracker)
    assert len(SENT) == 1
    assert approvals.usage_today(db_of(cfg), SITE, config=cfg) == {"confirmed": 7, "unverified": 3, "left": 0}


@pytest.mark.parametrize("question", ["Do you agree to the terms of employment?", "Which editor do you like?"])
def test_a_legal_or_ai_written_answer_stops_the_application(ws, question: str) -> None:
    cfg, tracker = ws
    path = Path(cfg["_project_root"]) / "data" / "answers.yaml"
    if "agree" in question:
        with path.open("a", encoding="utf-8") as f:
            f.write(f'\ncustom_questions:\n  "{question}": "Yes"\n')
    job_id = _add(tracker)
    say_yes(cfg, job_id)

    def ask(_job: dict[str, Any], answerer: Any) -> None:
        answerer.answer_question(question)

    class Asking(Site):
        def apply(self, *args: Any, **kwargs: Any) -> ApplyResult:
            try:
                return super().apply(*args, **kwargs)
            except Exception as exc:
                return ApplyResult("manual", str(exc), missing_question=getattr(exc, "question", ""))

    Asking.during = staticmethod(ask)
    with patch(f"{__name__}.Site", Asking):
        _go(cfg, tracker)
    job = tracker.get_job(job_id)
    assert SENT == []
    if "agree" in question:  # your saved answer is shown on the next list, and only then used
        assert job["status"] == "review" and "agree to the terms" in job["review_answers"]
        say_yes(cfg, job_id)
        with patch(f"{__name__}.Site", Asking):
            _go(cfg, tracker)
        assert [s["id"] for s in SENT] == [job_id]
    else:
        assert job["status"] == "manual" and job["missing_question"] == question


@pytest.mark.parametrize(
    "outcome",
    [
        lambda _job: ApplyResult("manual", "Timeout 5000ms exceeded"),
        lambda _job: ApplyResult("manual", "Apply error: tab lost", tab_lost=True),
        lambda _job: (_ for _ in ()).throw(RuntimeError("the page went away")),
        lambda _job: (_ for _ in ()).throw(CaptchaOrBlockError(SITE, "captcha", "u")),
    ],
)
def test_after_the_last_check_a_result_without_proof_is_never_sent_again(ws, outcome: Any) -> None:
    cfg, tracker = ws
    cfg["ai_browser_agent"] = {"enabled": True}
    job_id = _add(tracker)
    say_yes(cfg, job_id)
    Site.outcome = staticmethod(outcome)
    for _ in range(2):
        _go(cfg, tracker)
        engine.requeue_retryable_manual_jobs(tracker, SITE, 3, 10)
    job = tracker.get_job(job_id)
    assert len(SENT) == 1
    assert job["status"] == "manual" and job["notes"].startswith("NOT verified") and job["lane"] == "you_apply"
    assert approvals.usage_today(db_of(cfg), SITE)["unverified"] == 1


def test_a_block_or_a_limit_warning_stops_the_site_for_the_day(ws) -> None:
    cfg, tracker = ws
    for n in (1, 2):
        _add(tracker, n)
    say_yes(cfg)
    Site.during = staticmethod(lambda *_a: (_ for _ in ()).throw(CaptchaOrBlockError(SITE, "captcha", "u")))
    _go(cfg, tracker)
    assert len(OPENED) == 1 and "captcha" in approvals.site_stopped(db_of(cfg), SITE)
    Site.during = None
    summary = _go(cfg, tracker)
    assert SENT == [] and "stopped for today" in summary["blocked_sites"][SITE]
    assert _go(cfg, tracker, "apply-url")["status"] == "not_started"


def test_a_limit_warning_in_a_result_stops_the_site(ws) -> None:
    cfg, tracker = ws
    for n in (1, 2):
        _add(tracker, n)
    say_yes(cfg)
    Site.outcome = staticmethod(lambda _job: ApplyResult("applied", "Sent. LinkedIn: you reached the daily limit"))
    _go(cfg, tracker)
    assert len(SENT) == 1 and "daily limit" in approvals.site_stopped(db_of(cfg), SITE)


def test_apply_url_of_an_unknown_job_only_prepares_it(ws) -> None:
    cfg, tracker = ws
    _add(tracker)
    tracker.set_fields(1, status="found")
    with patch.object(engine, "evaluate_job") as score:
        from jobpilot.matcher import MatchDecision

        score.return_value = MatchDecision(90, 0.0, "Fits", "queued", "Queued", "", [], [])
        res = _go(cfg, tracker, "apply-url")
    assert SENT == [] and res["status"] in ("needs_approval", "review") and tracker.get_job(1)["cover_note"]
    say_yes(cfg, 1)
    assert _go(cfg, tracker, "apply-url")["status"] == "applied" and len(SENT) == 1


def test_apply_url_counts_an_employer_page_for_the_site_the_job_came_from(ws) -> None:
    cfg, tracker = ws
    tracker.record_company_url(_add(tracker), "https://careers.acme.example/job/7")
    approvals.stop_site(db_of(cfg), SITE, "security check")
    with patch.object(engine, "ChromeCDPSession") as cdp:
        res = engine.run_single_job(cfg, "https://careers.acme.example/job/7", live=True, gemini=MagicMock())
    cdp.assert_not_called()
    assert res["status"] == "not_started" and SITE in res["notes"]


def test_apply_url_with_another_cv_than_you_approved_is_refused(ws) -> None:
    cfg, tracker = ws
    say_yes(cfg, _add(tracker))
    other = Path(cfg["_project_root"]) / "other.pdf"
    other.write_bytes(b"%PDF-1.4 other")
    with patch.object(engine, "ChromeCDPSession") as cdp:
        res = engine.run_single_job(
            cfg, "https://www.linkedin.com/jobs/view/1/", resume_path=other, live=True, gemini=MagicMock()
        )
    cdp.assert_not_called()
    assert res["status"] == "needs_approval" and "CV is not what you approved" in res["notes"]


def test_force_never_sends_a_job_again(ws) -> None:
    cfg, tracker = ws
    job_id = _add(tracker)
    url = tracker.get_job(job_id)["url"]
    for status, notes in (("applied", "Confirmed"), ("manual", "NOT verified: Submit was clicked")):
        tracker.update_status(job_id, status, notes=notes)
        with patch.object(engine, "ChromeCDPSession") as cdp:
            assert engine.run_single_job(cfg, url, live=True, force=True, gemini=MagicMock())["status"] == status
        cdp.assert_not_called()


# --- Another CV, a changed profile, and jobs given by their link ---


def test_a_site_that_sends_its_profile_cv_needs_your_yes_for_that_one(ws) -> None:
    cfg, tracker = ws
    job_id = _add(tracker)
    say_yes(cfg, job_id)
    Site.cv_sent = {"kind": "site_profile", "name": ""}
    stats = _go(cfg, tracker)["platforms"][SITE]
    job = tracker.get_job(job_id)
    assert SENT == [] and (job["status"], job["attempts"], job["site_cv"]) == ("queued", 0, "site_profile")
    assert "CV on your LinkedIn profile, not the CV you approved" in stats["not_sent"][0]
    _go(cfg, tracker)
    assert SENT == []  # the old yes was for another CV
    say_yes(cfg, job_id)
    assert "your LinkedIn profile" in approvals.todays_list(db_of(cfg))[0]["cv"]
    _go(cfg, tracker)
    job = tracker.get_job(job_id)
    assert len(SENT) == 1 and (job["status"], job["resume_sent"]) == ("applied", "LinkedIn profile CV")


NONE, OLD = {"kind": "none", "name": ""}, {"kind": "stored", "name": "Asha_2021_old.pdf"}


def _places(cfg: dict[str, Any], job_id: int) -> tuple[str, str]:
    return approvals.places(db_of(cfg), cfg)[job_id]


@pytest.mark.parametrize("route", ["run loop", "apply-url", "external site", "ai agent"])
@pytest.mark.parametrize(
    ("sent", "says", "recorded"),
    [
        (NONE, "This form takes no CV", "No CV"),
        (OLD, "LinkedIn uses the stored CV Asha_2021_old.pdf", "Stored on LinkedIn: Asha_2021_old.pdf"),
        ({"kind": "site_profile", "name": ""}, "LinkedIn uses the CV on your LinkedIn profile", "LinkedIn profile CV"),
    ],
)
def test_the_next_list_names_the_cv_of_the_form_and_your_yes_lets_it_pass_once(
    ws, sent: dict[str, str], says: str, recorded: str, route: str
) -> None:
    cfg, tracker = ws
    job_id = _ready(tracker, route)
    say_yes(cfg, job_id)
    Site.cv_sent = sent
    _go(cfg, tracker, route)
    job = tracker.get_job(job_id)
    assert SENT == [] and (job["status"], job["attempts"]) == ("queued", 0)
    assert _places(cfg, job_id) == (approvals.TODAY, "waits for your yes")
    [item] = approvals.propose(db_of(cfg), cfg)
    assert item["changed"] and item["state"] == "shown" and says in item["warnings"][0]
    assert says in approvals.show_text(db_of(cfg), job_id)
    # It has to be named: a yes to the whole list does not cover it.
    assert "warnings" in approvals.approve(db_of(cfg), [job_id], all_shown=True)["refused"][job_id]
    say_yes(cfg, job_id)
    for _ in range(2):
        _go(cfg, tracker, route)
    assert len(SENT) == 1 and tracker.get_job(job_id)["resume_sent"] == recorded


def test_a_form_that_keeps_changing_its_cv_ends_with_you(ws) -> None:
    cfg, tracker = ws
    job_id = _add(tracker)
    for sent in (NONE, None, OLD, NONE):
        say_yes(cfg, job_id)
        Site.cv_sent = sent
        assert tracker.get_job(job_id)["status"] == "queued"
        _go(cfg, tracker)
    assert SENT == [] and tracker.get_job(job_id)["lane"] == "you_apply"


@pytest.mark.parametrize("route", ["run loop", "apply-url"])
def test_a_daily_limit_before_the_click_leaves_the_job_for_the_next_day(ws, route: str) -> None:
    cfg, tracker = ws
    job_id, other = _add(tracker), _add(tracker, 2)
    tracker.set_fields(job_id, notes="Went to https://careers.acme.example/7")
    say_yes(cfg)
    said = ApplyResult("manual", 'LinkedIn daily limit: the site says "come back"; nothing was sent', handoff=False)
    with patch.object(Site, "apply", lambda *_a, **_k: said):
        res = _go(cfg, tracker, route)
    job = tracker.get_job(job_id)
    assert (job["status"], job["lane"], job["attempts"], job["kit_path"]) == ("queued", "", 0, "")
    assert "waits for the next day" in job["notes"] and "careers.acme.example/7" in job["notes"]
    assert route == "run loop" or res["status"] == "not_started"
    # Nothing calls it approved any more today, and tomorrow it can be listed.
    for i in (job_id, other):
        assert _places(cfg, i)[0] == approvals.WAITING and "stopped for today" in _places(cfg, i)[1]
    tomorrow = datetime.now() + timedelta(days=1)
    assert {i["job_id"] for i in approvals.propose(db_of(cfg), cfg, tomorrow)} == {job_id, other}


def test_status_and_review_ask_for_a_new_yes_after_an_attempt_changed_the_job(ws, capsys) -> None:
    from main import _show_waiting

    cfg, tracker = ws
    legal, profile_cv = _add(tracker), _add(tracker, 2)
    say_yes(cfg)
    question = "Are you legally authorized to work in India?"

    def apply(self, page, job, tailored, form_answerer, resume_path, live=False):
        if job["id"] == legal:
            form_answerer.needs_yes[question] = "Yes"
            return ApplyResult("manual", "needs your yes", missing_question=question)
        return _press_submit(job, tailored.cover_note, resume_path)

    Site.cv_sent = {"kind": "site_profile", "name": ""}
    with patch.object(Site, "apply", apply):
        _go(cfg, tracker)
    assert SENT == [] and tracker.get_job(legal)["status"] == "review"
    assert approvals.approved_today(db_of(cfg)) == []
    capsys.readouterr()
    engine.print_status(cfg)
    text = capsys.readouterr().out
    assert "waiting for your yes: 2" in text and "not sent yet: 0" in text and "run --live" not in text
    _show_waiting(cfg, None)
    text = capsys.readouterr().out
    assert f"#{legal} " in text and f"#{profile_cv} " in text and "2 application(s)" in text


@pytest.mark.parametrize("sent", [{"kind": "stored", "name": ""}, {"kind": "maybe"}])
def test_a_cv_that_cannot_be_listed_leaves_the_job_to_you(ws, sent: dict[str, str]) -> None:
    cfg, tracker = ws
    job_id = _add(tracker)
    say_yes(cfg, job_id)
    Site.cv_sent = sent
    _go(cfg, tracker)
    job = tracker.get_job(job_id)
    assert SENT == [] and (job["status"], job["lane"], job["resume_sent"]) == ("manual", "you_apply", "")
    assert "Please apply there yourself" in job["notes"] and job["kit_path"]


def test_the_cv_that_went_is_recorded(ws) -> None:
    cfg, tracker = ws
    job_id = _add(tracker)
    say_yes(cfg, job_id)
    Site.cv_sent = {"kind": "stored", "name": "resume.pdf"}
    _go(cfg, tracker)
    assert tracker.get_job(job_id)["resume_sent"] == "Stored on LinkedIn: resume.pdf"


def _live(cfg: dict[str, Any], during: Any = None) -> Any:
    """A live run that watches your CV and profile files."""
    Site.during = during
    with (
        patch.object(engine, "BrowserSession") as session, patch.object(engine, "random_delay"),
        patch("jobpilot.workflow.time.sleep"), patch.object(engine, "parse_resume") as parse,
        patch.dict(engine.ADAPTERS, {SITE: Site}),
    ):
        session.return_value.__enter__.side_effect = lambda: Page()
        session.return_value.__exit__.return_value = False
        out = engine.run_pipeline(cfg, live=True, platforms=[SITE], respect_active_hours=False, gemini=MagicMock())
    parse.assert_not_called()
    return out


def test_a_new_cv_cancels_the_day_and_is_not_read_silently(ws) -> None:
    cfg, tracker = ws
    say_yes(cfg, _add(tracker))
    (Path(cfg["_project_root"]) / "data" / "resume.pdf").write_bytes(b"%PDF-1.4 new")
    out = _live(cfg)
    assert out["blocked_profile_changed"] and "approvals were cancelled (1)" in out["message"]
    assert SENT == [] and OPENED == [] and approvals.approved_today(db_of(cfg)) == []


def test_a_profile_changed_inside_a_run_cancels_the_rest_of_the_day(ws) -> None:
    cfg, tracker = ws
    ids = [_add(tracker, n) for n in (1, 2, 3)]
    say_yes(cfg)
    path = Path(cfg["_project_root"]) / "data" / "profile.json"

    def change(*_a: Any) -> None:
        path.write_text(json.dumps({**json.loads(path.read_text("utf-8")), "email": "x@example.org"}), "utf-8")

    out = _live(cfg, staticmethod(change))
    assert len(SENT) == 1 and len(OPENED) == 1 and approvals.approved_today(db_of(cfg)) == []
    assert "profile changed" in out["platforms"][SITE]["error"] and len(ids) == 3


def test_no_recruiter_is_emailed_by_a_live_run(ws) -> None:
    cfg, tracker = ws
    job_id = _add(tracker)
    with tracker._connect() as conn:
        conn.execute("UPDATE jobs SET recruiter_email = 'hr@acme.example'")
    assert "Recruiter email: none" in approvals.list_text(db_of(cfg), cfg, approvals.propose(db_of(cfg), cfg))
    say_yes(cfg, job_id)
    with patch.object(engine, "dispatch_recruiter_email") as mail:
        _go(cfg, tracker)
    assert len(SENT) == 1
    mail.assert_not_called()


def _single(cfg: dict[str, Any], tracker: JobTracker, live: bool, **options: Any) -> dict[str, Any]:
    from jobpilot.matcher import MatchDecision

    real = engine.run_single_job
    score = options.pop("score", 90)
    decision = MatchDecision(score, 0.0, "Fits", "queued" if score >= 65 else "skipped", "x", "", [], [])
    with (
        patch.object(engine, "run_single_job", lambda *a, **k: real(*a, **{**k, **options})),
        patch.object(engine, "evaluate_job", return_value=decision),
    ):
        return _go(cfg, tracker, "apply-url", live=live)


@pytest.mark.parametrize("notes", ["NOT verified: Submit was clicked", "Submitted; confirmation text not detected"])
def test_a_forced_dry_run_keeps_the_mark_of_a_possible_application(ws, notes: str) -> None:
    cfg, tracker = ws
    job_id = _add(tracker)
    tracker.update_status(job_id, "manual", notes=notes)
    with tracker._connect() as conn:
        conn.execute("UPDATE jobs SET first_failure = ''")
    _single(cfg, tracker, live=False, force=True)
    job = tracker.get_job(job_id)
    assert OPENED and (job["status"], job["notes"]) == ("manual", notes)
    assert approvals.propose(db_of(cfg), cfg) == [] and approvals.approve(db_of(cfg), [job_id])["approved"] == []
    assert _single(cfg, tracker, live=True, force=True)["status"] == "manual" and SENT == []


def test_a_job_tried_first_by_its_link_gets_a_score_and_can_be_sent(ws) -> None:
    cfg, tracker = ws
    job_id = _add(tracker)
    tracker.update_match(job_id, None, None, "", "found")
    assert _single(cfg, tracker, live=False)["status"] == "dry_run_ok" and tracker.get_job(job_id)["score"] == 90
    say_yes(cfg, job_id)
    assert _single(cfg, tracker, live=True)["status"] == "applied" and len(SENT) == 1


def test_a_job_that_cannot_be_listed_says_why(ws) -> None:
    cfg, tracker = ws
    job_id = _add(tracker)
    tracker.update_match(job_id, None, None, "", "found")
    _single(cfg, tracker, live=False, score=40)
    res = _single(cfg, tracker, live=True, score=40)
    assert res["status"] == "needs_approval" and "score 40 is under your minimum" in res["notes"]


def test_an_approved_job_that_closed_is_reported(ws) -> None:
    cfg, tracker = ws
    say_yes(cfg, _add(tracker))
    with patch.object(engine, "preflight_job", return_value=engine.preflight_job.__globals__["Preflight"]("closed")):
        stats = _go(cfg, tracker)["platforms"][SITE]
    assert "Job is closed" in stats["not_sent"][0] and SENT == []


def test_kits_prints_the_whole_reason(ws, capsys) -> None:
    import yaml
    from main import main

    cfg, tracker = ws
    job_id = _add(tracker)
    why = "NOT verified: Submit was clicked. " + "The page said something long. " * 15 + "Check before applying again."
    tracker.update_status(job_id, "manual", notes=why)
    tracker.set_fields(job_id, lane="you_apply")
    path = Path(cfg["_project_root"]) / "config.yaml"
    path.write_text(yaml.safe_dump({k: v for k, v in cfg.items() if not k.startswith("_")}), encoding="utf-8")
    assert main(["--config", str(path), "kits"]) == 0
    assert f"why: {why}\n" in capsys.readouterr().out


@pytest.mark.parametrize("kind", ["none", "later"])
def test_an_application_without_the_approved_cv_says_so(ws, kind: str) -> None:
    """The yes was used on a step before the form asked for a CV, and then it never did."""
    cfg, tracker = ws
    job_id = _add(tracker)
    say_yes(cfg, job_id)
    Site.cv_sent = {"kind": "later", "name": ""}

    def end(job: dict[str, Any]) -> ApplyResult:
        job["_cv_sent"] = {"kind": kind, "name": ""}
        return ApplyResult("applied" if kind == "none" else "manual", "Confirmed" if kind == "none" else "NOT verified: x")

    Site.outcome = staticmethod(end)
    _go(cfg, tracker)
    job = tracker.get_job(job_id)
    assert "No CV went with it" in job["notes"] and job["resume_sent"].startswith("No CV")


def test_a_form_that_ended_unsent_is_no_possible_application(ws) -> None:
    cfg, tracker = ws
    job_id = _add(tracker)
    say_yes(cfg, job_id)

    def end(job: dict[str, Any]) -> ApplyResult:
        job["_before_submit"].not_sent()
        return ApplyResult("manual", "Nothing was sent, the form has more steps: x", handoff=False)

    Site.outcome = staticmethod(end)
    _go(cfg, tracker)
    assert "NOT verified" not in tracker.get_job(job_id)["notes"]
    assert approvals.usage_today(db_of(cfg), SITE)["unverified"] == 0
