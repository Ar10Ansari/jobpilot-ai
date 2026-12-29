"""Engine faults of December 2026: skips for ever, lost tabs, lost history, used-up tries, the search budget,
one blocked site stopping all, dry runs that queued real applications, and two live runs at once.

Every job, page and adapter here is invented; no site markup is copied and nothing goes online.
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import main as cli
import pytest
from jobpilot import browse_bridge as bb
from jobpilot import engine
from jobpilot.dashboard import create_app
from jobpilot.forms import FormAnswerer
from jobpilot.matcher import MatchDecision
from jobpilot.platforms.base import ApplyResult, JobPosting
from jobpilot.safety import CaptchaOrBlockError
from jobpilot.tailor import TailoredContent
from jobpilot.tracker import JobTracker, is_employer_url
from jobpilot.workflow import (
    extract_job_description,
    is_hard_blocked,
    is_page_remark,
    open_questions,
    requeue_job,
    requeue_retryable_manual_jobs,
)

from tests.approval_helper import say_yes
from tests.test_dashboard import Browser
from tests.test_workflows_integration import _build_workspace

LOST = ApplyResult(status="manual", notes="Apply error: tab lost", tab_lost=True)
UNVERIFIED = "NOT verified: Submit was clicked but no confirmation was seen."


class Page:
    """A stand-in tab. `gone` makes every read fail the way the opencode browser reports a closed tab."""

    count = 0

    def __init__(self) -> None:
        Page.count += 1
        self.number, self.gone, self.closed, self.url = Page.count, False, False, "https://naukri.com/x"
        self.context = MagicMock()
        self.context.new_page = lambda: Page()

    def _check(self) -> None:
        if self.gone:
            raise bb.BrowseError(f"Tab {self.number} isn't a browse tab")

    def goto(self, *_a: Any, **_k: Any) -> None:
        self._check()

    def evaluate(self, *_a: Any) -> int:
        self._check()
        return 1

    def is_closed(self) -> bool:
        return self.closed

    def close(self) -> None:
        self.closed = True

    def locator(self, *_a: Any, **_k: Any) -> Any:
        self._check()
        none = MagicMock()
        none.first.count.return_value = 0
        none.first.inner_text.return_value = ""
        return none

    def set_default_timeout(self, *_a: Any) -> None: ...

    def set_default_navigation_timeout(self, *_a: Any) -> None: ...


class Adapter:
    """Gives out the queued results in turn (an exception is raised) and records each try."""

    results: list[Any] = []
    postings: list[JobPosting] = []
    tries: list[tuple[str, int, bool]] = []
    pages: list[Page] = []
    configs: list[dict[str, Any]] = []
    jobs: list[dict[str, Any]] = []

    def iter_discover(self, page, roles, locations, max_jobs, config):
        type(self).configs.append(config)
        yield from type(self).postings

    def apply(self, page, job, tailored, form_answerer, resume_path, live=False):
        cls = type(self)
        cls.tries.append((job["title"], page.number, live))
        cls.pages.append(page)
        cls.jobs.append(dict(job))
        usual = ApplyResult("applied", "Confirmed") if live else ApplyResult("dry_run_ok", "Filled")
        result = cls.results.pop(0) if cls.results else usual
        result = result(form_answerer) if callable(result) else result
        if isinstance(result, Exception):
            raise result
        return result


@pytest.fixture
def ws(tmp_path: Path):
    cfg = _build_workspace(tmp_path, daily_cap=20)
    cfg["ai_browser_agent"] = {"enabled": False}
    Adapter.results, Adapter.postings, Adapter.tries = [], [], []
    Adapter.pages, Adapter.configs, Adapter.jobs = [], [], []
    return cfg, JobTracker(tmp_path / "data" / "jobpilot.db")


def _add(tracker: JobTracker, n: int, title: str = "", plat: str = "naukri", **fields: Any) -> int:
    job_id, _ = tracker.upsert_discovered_job(
        plat, f"https://{plat}.example/j{n}", title or f"AI Engineer {n}", f"Co{n}", "India", "Python and RAG"
    )
    tracker.update_match(job_id, fields.pop("score", 90), 0.0, "High", "queued")
    if fields:
        tracker.update_status(
            job_id, "manual", notes=fields.pop("notes", ""), missing_question=fields.pop("question", "")
        )
        tracker.set_fields(job_id, **fields)
    return job_id


def _run(
    cfg: dict[str, Any], live: bool = True, platforms: tuple[str, ...] = ("naukri",), **kwargs: Any
) -> dict[str, Any]:
    session = MagicMock()
    session.return_value.__enter__.side_effect = lambda: Page()
    session.return_value.__exit__.return_value = False
    with (
        patch.object(engine, "BrowserSession", session),
        patch.object(engine, "random_delay"),
        patch("jobpilot.workflow.time.sleep"),
        patch.object(
            engine, "tailor_for_job", return_value=TailoredContent(cover_note="N", email_subject="S", email_body="B")
        ),
        patch.object(engine, "build_ats_resume", side_effect=lambda **kw: kw["fallback_resume_path"]),
        patch.object(engine, "extract_visible_recruiter_email", return_value=""),
        patch.dict(engine.ADAPTERS, kwargs.pop("adapters", {"naukri": Adapter})),
    ):
        return engine.run_pipeline(
            cfg, live=live, platforms=list(platforms), respect_active_hours=False, gemini=MagicMock(), **kwargs
        )


def _good(job: dict[str, Any], *_a: Any, **_k: Any) -> MatchDecision:
    return MatchDecision(90, 0.0, "Fits", "queued", "Queued", "", [], [])


# --- The job list: new columns, history, what may never be queued again ---

_OLD_SCHEMA = """
CREATE TABLE jobs (
  id INTEGER PRIMARY KEY AUTOINCREMENT, url_hash TEXT NOT NULL UNIQUE, platform TEXT NOT NULL, url TEXT NOT NULL,
  title TEXT NOT NULL, company TEXT NOT NULL DEFAULT '', location TEXT NOT NULL DEFAULT '',
  description TEXT NOT NULL DEFAULT '', score INTEGER, years_required REAL, match_reason TEXT NOT NULL DEFAULT '',
  status TEXT NOT NULL DEFAULT 'found', notes TEXT NOT NULL DEFAULT '', recruiter_email TEXT NOT NULL DEFAULT '',
  cover_note TEXT NOT NULL DEFAULT '', email_subject TEXT NOT NULL DEFAULT '', email_body TEXT NOT NULL DEFAULT '',
  email_sent INTEGER NOT NULL DEFAULT 0, applied_at TEXT, created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
  attempts INTEGER NOT NULL DEFAULT 0);
INSERT INTO jobs (url_hash, platform, url, title, status, notes, attempts, created_at, updated_at)
VALUES ('h1', 'naukri', 'https://naukri.example/1', 'AI Engineer', 'manual', 'old note', 2, '2026-12-01', '2026-12-01');
"""


def test_an_old_database_gains_the_columns_and_keeps_its_rows(tmp_path: Path) -> None:
    path = tmp_path / "old.db"
    conn = sqlite3.connect(path)
    conn.executescript(_OLD_SCHEMA)
    conn.close()
    JobTracker(path)
    job = JobTracker(path).get_job(1)  # a second start changes nothing
    assert job["notes"] == "old note" and job["attempts"] == 2 and job["attempts_total"] == 2
    for column in ("company_url", "first_failure", "decision_key", "decided_by", "question_options", "resume_sent"):
        assert job[column] == ""


def test_first_failure_is_written_once_and_a_requeue_keeps_the_notes(ws) -> None:
    _, tracker = ws
    job_id = _add(tracker, 1, notes="External site error: Timeout")
    assert requeue_retryable_manual_jobs(tracker, "naukri", 3, 10) == 1
    queued = tracker.get_job(job_id)
    assert queued["status"] == "queued"
    assert queued["notes"] == "Auto-retry | was: External site error: Timeout"
    tracker.update_status(job_id, "manual", notes="Something else")
    assert tracker.get_job(job_id)["first_failure"] == "External site error: Timeout"


@pytest.mark.parametrize(
    "notes", [UNVERIFIED, "External form filled but confirmation not detected (u)", "confirmation text not detected"]
)
def test_a_job_that_may_have_been_sent_is_never_queued_again(ws, notes: str) -> None:
    _, tracker = ws
    job_id = _add(tracker, 1, notes=notes, question="Notice period")
    assert is_hard_blocked(notes)
    assert requeue_retryable_manual_jobs(tracker, "naukri", 3, 10) == 0
    assert engine.requeue_resolved_manual_jobs(tracker, MagicMock(can_answer=lambda *a: True)) == 0
    assert requeue_job(tracker, tracker.get_job(job_id), "Again") is False
    assert tracker.reset_tries(job_id) is False
    tracker.update_status(job_id, "queued", notes="by some other route")
    job = tracker.get_job(job_id)
    assert job["status"] == "manual" and job["notes"] == notes


def test_an_old_queued_row_that_may_have_been_sent_is_not_opened(ws) -> None:
    cfg, tracker = ws
    job_id = _add(tracker, 1)
    tracker.set_fields(job_id, notes="Auto-retry (was: form submitted (confirmation text not detected))")
    _run(cfg)
    job = tracker.get_job(job_id)
    assert Adapter.tries == [] and job["status"] == "manual" and "NOT verified" in job["notes"]


@pytest.mark.parametrize(
    ("url", "kept"),
    [
        ("https://careers.acme.example/jobs/1/apply", True),
        ("https://acme.wd3.myworkdayjobs.com/en-US/careers/job/1", True),
        ("https://www.naukri.com/job-listings-1", False),
        ("https://in.indeed.com/viewjob?jk=1", False),
        ("https://www.linkedin.com/safety/go/?url=x", False),
        ("https://careers.acme.example/login?next=/jobs/1", False),
        ("https://login.acme.example/", False),
        ("https://accounts.google.com/o/oauth2", False),
        ("javascript:void(0)", False),
        ("", False),
    ],
)
def test_only_an_employers_page_is_saved_as_company_url(ws, url: str, kept: bool) -> None:
    _, tracker = ws
    job_id = _add(tracker, 1)
    assert is_employer_url(url) is kept
    assert tracker.record_company_url(job_id, url) is kept
    assert tracker.get_job(job_id)["company_url"] == (url if kept else "")


def test_recent_company_applications_lists_applied_and_unverified_jobs_only(ws) -> None:
    _, tracker = ws
    ids = {}
    for n, (status, notes) in enumerate(
        [("applied", "ok"), ("manual", UNVERIFIED), ("manual", "CAPTCHA"), ("skipped", "")]
    ):
        ids[status + notes], _ = tracker.upsert_discovered_job(
            "naukri", f"https://n.example/{n}", f"T{n}", "Acme Pvt Ltd"
        )
        tracker.update_status(ids[status + notes], status, notes=notes)
    rows = tracker.recent_company_applications("ACME", 30)
    assert {r["title"] for r in rows} == {"T0", "T1"}
    assert set(rows[0]) == {"id", "title", "score", "status"}


def test_a_different_role_at_the_same_company_is_still_applied_to(ws) -> None:
    cfg, tracker = ws
    for n, (title, status) in enumerate(
        [("AI Engineer", "applied"), ("AI Engineer Python", ""), ("AI Video Editor", "")]
    ):
        job_id, _ = tracker.upsert_discovered_job(
            "naukri", f"https://n.example/{n}", title, "Acme", "India", "AI video, RAG"
        )
        tracker.update_match(job_id, 90, 0.0, "High", "queued")
        if status:
            tracker.update_status(job_id, status, notes="ok")
    _run(cfg)
    assert [title for title, _, _ in Adapter.tries] == ["AI Video Editor"]
    same = next(j for j in tracker.list_jobs() if j["title"] == "AI Engineer Python")
    assert same["skip_category"] == "recent_company" and same["decided_by"] == "main" and same["decision_key"]


# --- Lost tabs ---


@pytest.mark.parametrize(
    "lost", [LOST, bb.BrowseError("Tab 7 isn't a browse tab"), bb.BrowseError("no tab has the id 7")]
)
def test_a_lost_tab_is_replaced_and_the_job_tried_once_more(ws, lost: Any) -> None:
    cfg, tracker = ws
    job_id = _add(tracker, 1)
    _run(cfg)
    say_yes(cfg)
    Adapter.results, Adapter.tries = [lost], []
    _run(cfg)
    job = tracker.get_job(job_id)
    assert job["status"] == "applied" and job["attempts"] == 2  # one filled the form for you, one sent it
    (_, first, _), (_, second, _) = Adapter.tries
    assert first != second


def test_a_second_loss_stops_the_site_and_counts_nothing(ws) -> None:
    cfg, tracker = ws
    ids = [_add(tracker, n) for n in (1, 2, 3)]
    tracker.set_fields(ids[0], notes="Auto-retry | was: External site error")
    Adapter.results = [LOST, LOST]
    agent = MagicMock()
    cfg["ai_browser_agent"] = {"enabled": True}
    with patch.object(engine, "AIBrowserAgent", return_value=agent):
        stats = _run(cfg)["platforms"]["naukri"]
    assert len(Adapter.tries) == 2 and "lost" in stats["error"]
    agent.apply_on_page.assert_not_called()
    for job_id in ids:
        job = tracker.get_job(job_id)
        assert (job["status"], job["attempts"], job["attempts_total"], job["missing_question"]) == ("queued", 0, 0, "")
    assert "External site error" in tracker.get_job(ids[0])["notes"]


def test_a_tab_lost_after_a_final_click_is_not_tried_again(ws) -> None:
    cfg, tracker = ws
    job_id = _add(tracker, 1)
    click = bb.BrowseTimeoutError("the click was sent, but the tab is gone")
    click.may_submit = True
    _run(cfg)
    say_yes(cfg)
    Adapter.results, Adapter.tries = [click], []
    _run(cfg)
    job = tracker.get_job(job_id)
    assert len(Adapter.tries) == 1
    assert job["status"] == "manual" and "NOT verified" in job["notes"] and job["lane"] == "you_apply"


def test_each_backlog_job_gets_its_own_tab_and_only_a_kept_one_stays_open(ws) -> None:
    cfg, tracker = ws
    ids = [_add(tracker, n) for n in (1, 2)]
    note = "External site has CAPTCHA: form filled, waiting for you to solve it and press Submit (u)"
    url = "https://careers.acme.example/apply"
    Adapter.results = [ApplyResult("manual", note, handoff=False, keep_tab_open=True, company_url=url)]
    _run(cfg)
    first, second = Adapter.pages
    assert first is not second and not first.closed and second.closed
    kept = tracker.get_job(ids[0])
    assert kept["lane"] == "you_apply" and kept["company_url"] == url


def test_a_search_whose_tab_is_lost_goes_on_in_a_new_one(ws) -> None:
    cfg, _ = ws
    pages = []

    class Searching(Adapter):
        def iter_discover(self, page, roles, locations, max_jobs, config):
            pages.append(page)
            yield JobPosting(
                "naukri", f"https://n.example/{len(pages)}", f"AI Engineer {len(pages)}", "Co", "India", "RAG"
            )
            if len(pages) == 1:
                raise bb.BrowseError("Tab 4 is gone (closed)")

    with patch.object(engine, "evaluate_job", side_effect=_good):
        stats = _run(cfg, live=False, adapters={"naukri": Searching})["platforms"]["naukri"]
    assert len(pages) == 2 and pages[0] is not pages[1] and stats["discovered_new"] == 2


def test_browse_keeps_the_form_tab_and_closes_the_others(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    exe = tmp_path / "browse.exe"
    exe.write_text("")
    runner = bb.BrowseRunner(str(exe))
    tabs = {"1": "search", "2": "job", "3": "form"}
    commands: list[tuple[str, ...]] = []

    def fake_tabs(*args: str) -> dict[str, Any]:
        commands.append(args)
        if "close" in args:
            assert "--group" not in args, "closing the whole group would lose the form"
            tabs.pop(args[args.index("--tab") + 1], None)
        return {"tabs": [{"tab": t, "id": f"id-{t}", "group": runner.group} for t in tabs]}

    monkeypatch.setattr(runner, "_tabs", fake_tabs)
    runner.opened = {"1", "2"}
    runner.upload_dir = tmp_path / "staged"
    runner.upload_dir.mkdir()
    job_page = bb.BrowsePage(runner, "2")
    before = job_page.open_tabs()
    job_page.keep_open(before)  # tab 3 is the employer's form, opened by the job page as a pop-up
    assert ("--action", "new", "--id", "id-3", "--keepOpen") in commands
    session = bb.BrowseSession()
    session.runner = runner
    session.__exit__(None, None, None)
    assert set(tabs) == {"2", "3"}
    assert (tmp_path / "staged").exists()  # the browser reads the CV from there when you press Submit


# --- Who acts next, and how often ---


def test_a_passing_failure_goes_to_the_retry_lane_with_a_kit_and_is_tried_again(ws) -> None:
    cfg, tracker = ws
    job_id = _add(tracker, 1)
    failure = ApplyResult(status="manual", notes="Naukri Apply button not found")
    for tries, lane in ((1, "retry"), (2, "retry"), (3, "you_apply")):
        Adapter.results = [failure]
        _run(cfg)
        job = tracker.get_job(job_id)
        assert (job["attempts"], job["lane"]) == (tries, lane)
        assert (Path(job["kit_path"]) / "README.md").exists()
        assert [j["id"] for j in tracker.list_you_apply_jobs()] == [job_id]
    _run(cfg)
    assert len(Adapter.tries) == 3  # used up: yours now


def test_a_new_question_gives_the_tries_back_but_only_up_to_the_cap(ws) -> None:
    _, tracker = ws
    job_id = _add(tracker, 1)

    def fail_on(question: str) -> dict[str, Any]:
        tracker.increment_attempts(job_id)
        tracker.note_blocking_question(job_id, question)
        return tracker.get_job(job_id)

    assert fail_on("Q one?")["attempts"] == 1
    assert fail_on("Q one?")["attempts"] == 2
    assert fail_on("Q two?")["attempts"] == 0
    assert fail_on("Q one?")["attempts"] == 0
    assert fail_on("Q two?")["attempts"] == 1  # each question gives them back once
    for n in range(3, 9):
        job = fail_on(f"Q {n}?")
    assert job["attempts_total"] == 11 and job["attempts"] == 4  # nothing is given back from the 8th try on


def test_no_job_is_retried_past_the_overall_cap(ws) -> None:
    _, tracker = ws
    job_id = _add(tracker, 1, notes="Naukri Apply button not found")
    for _ in range(8):
        tracker.increment_attempts(job_id)
    tracker.set_fields(job_id, attempts=1)  # given back meanwhile, but this was the 8th try in all
    assert requeue_retryable_manual_jobs(tracker, "naukri", 3, 10) == 0
    assert tracker.get_job(job_id)["status"] == "manual"


def test_an_answered_question_unlocks_a_job_once(ws) -> None:
    _, tracker = ws
    answerer = FormAnswerer({"availability": {"notice_period_days": "0"}, "custom_questions": {}}, {})
    question = "Are you fine with a one-year commitment?"
    job_id = _add(tracker, 1, notes="Stopped", question=question, attempts=3)
    assert engine.requeue_resolved_manual_jobs(tracker, answerer) == 0
    with patch.object(FormAnswerer, "can_answer", return_value=True):
        assert engine.requeue_resolved_manual_jobs(tracker, answerer) == 1
        assert tracker.get_job(job_id)["attempts"] == 0
        assert "was: Stopped" in tracker.get_job(job_id)["notes"]
        tracker.update_status(job_id, "manual", notes="Stopped", missing_question=question)
        tracker.set_fields(job_id, attempts=3)
        assert engine.requeue_resolved_manual_jobs(tracker, answerer) == 0


def test_the_saved_choices_decide_whether_a_question_is_answered(ws) -> None:
    _, tracker = ws
    job_id = _add(tracker, 1, notes="Stopped", question="Which shift?", question_options='["Day", "Night"]')
    answerer = MagicMock()
    answerer.can_answer.return_value = False
    assert engine.requeue_resolved_manual_jobs(tracker, answerer) == 0
    assert answerer.can_answer.call_args.args[:2] == ("Which shift?", ["Day", "Night"])
    old_answerer = MagicMock(spec=["answer_question"])  # one without can_answer
    assert engine.requeue_resolved_manual_jobs(tracker, old_answerer) == 1
    assert old_answerer.answer_question.call_args.kwargs["options"] == ["Day", "Night"]
    assert tracker.get_job(job_id)["status"] == "queued"


def test_the_choices_a_form_offered_are_saved_with_the_question(ws) -> None:
    cfg, tracker = ws
    job_id = _add(tracker, 1)

    def ask(answerer: Any) -> ApplyResult:
        try:
            answerer.answer_question("What is your gender?", ["Red", "Blue"])
        except Exception as exc:
            return ApplyResult("manual", str(exc), missing_question=exc.question)
        raise AssertionError("no saved fact answers this")

    Adapter.results = [ask]
    _run(cfg)
    job = tracker.get_job(job_id)
    assert job["missing_question"] == "What is your gender?" and job["lane"] == ""
    assert json.loads(job["question_options"]) == ["Red", "Blue"]


def test_a_remark_about_the_page_is_never_a_question(ws) -> None:
    cfg, tracker = ws
    remark = "Page is blank or elements are not yet loaded"
    assert is_page_remark(remark)
    for real in ("Page is blank?", "Current Job Title", "Portfolio website (leave empty if none)", "Expected salary"):
        assert not is_page_remark(real)
    old = _add(tracker, 1, notes="AI browser agent needs human input", question=remark, attempts=3)
    assert open_questions(tracker) == []
    # The lost tab had used up its tries: they are given back once.
    assert requeue_retryable_manual_jobs(tracker, "naukri", 3, 10) == 1
    assert tracker.get_job(old)["attempts"] == 0
    Adapter.results = [ApplyResult("manual", "AI browser agent needs human input", missing_question=remark)]
    _run(cfg)
    job = tracker.get_job(old)
    assert job["missing_question"] == "" and remark in job["notes"] and job["lane"] == "retry"


def test_the_dashboard_shows_used_up_tries_and_resets_them(tmp_path: Path) -> None:
    tracker = JobTracker(tmp_path / "t.db")
    done = _add(tracker, 1, notes="Naukri Apply button not found", attempts=3, lane="you_apply")
    sent = _add(tracker, 2, notes=UNVERIFIED, attempts=3, lane="you_apply")
    app = create_app(tmp_path / "t.db", tmp_path / "answers.yaml", tmp_path)
    app.test_client_class = Browser
    client = app.test_client()
    page = client.get("/?tab=manual").get_data(as_text=True)
    assert page.count("Tries used up") == 1 and "never tried again" in page
    client.post("/reset-tries", data={"job_id": done})
    client.post("/reset-tries", data={"job_id": sent})
    assert (tracker.get_job(done)["attempts"], tracker.get_job(done)["lane"]) == (0, "retry")
    assert tracker.get_job(done)["status"] == "manual"  # nothing is queued by the button
    assert tracker.get_job(sent)["attempts"] == 3
    reply = client.post("/api/answer-manual", json={"job_id": sent, "question": "Q", "answer": "A"}).get_json()
    assert reply["requeued"] is False and tracker.get_job(sent)["status"] == "manual"


# --- The search budget ---


def test_only_suitable_jobs_use_up_the_target_for_an_adapter_that_does_not_count(ws) -> None:
    cfg, tracker = ws
    cfg["search"].update(target_candidates_per_platform=2, max_opened_per_platform=50)
    titles = ["Accountant", "Tele Caller", "AI Engineer", "Drone Pilot", "Generative AI Engineer", "AI Engineer Three"]
    Adapter.postings = [
        JobPosting(
            "naukri", f"https://n.example/{n}", t, f"C{n}", "India", "LLM and RAG apps" if "AI" in t else "Daily tasks"
        )
        for n, t in enumerate(titles)
    ]
    with patch.object(engine, "evaluate_job", side_effect=_good):
        stats = _run(cfg, live=False)["platforms"]["naukri"]
    assert stats["discovered_total"] == 5  # stopped at the second suitable one, which is still used
    assert "_discovery_budget" not in cfg and Adapter.configs[0]["_discovery_budget"].good == 2


def test_an_adapter_that_counts_is_not_counted_twice_and_the_next_run_starts_at_the_next_role(ws) -> None:
    cfg, tracker = ws
    roles = ["AI Engineer", "GenAI Engineer", "Prompt Engineer"]
    cfg["search"].update(roles=roles, locations=["India"], target_candidates_per_platform=2)
    searched: list[str] = []

    class Counting(Adapter):
        def iter_discover(self, page, roles, locations, max_jobs, config):
            budget = config["_discovery_budget"]
            for _, role, _ in budget.searches(roles, locations, 1):
                searched.append(role)
                n = len(searched)
                budget.count(f"{role} {n}", "LLM and RAG apps")
                yield JobPosting(
                    "naukri", f"https://n.example/{n}", f"{role} {n}", f"C{n}", "India", "LLM and RAG apps"
                )

    with patch.object(engine, "evaluate_job", side_effect=_good):
        _run(cfg, live=False, adapters={"naukri": Counting})
        assert searched == roles[:2]
        cfg["search"]["roles"] = roles = ["New Role", *roles]  # saved by name, so a longer list does not shift it
        _run(cfg, live=False, adapters={"naukri": Counting})
    assert searched[2:] == ["Prompt Engineer", "New Role"]


# --- Skips are looked at again ---


def _skipped(tracker: JobTracker, n: int, category: str, age_days: int = 1, **kw: Any) -> int:
    job_id = _add(tracker, n)
    tracker.update_match(job_id, 60, 0.0, "r", "skipped", notes=f"Skipped: {category}", skip_category=category, **kw)
    created = (datetime.now().astimezone() - timedelta(days=age_days)).isoformat(timespec="seconds")
    with tracker._connect() as conn:
        conn.execute("UPDATE jobs SET created_at = ? WHERE id = ?", (created, job_id))
    return job_id


def test_rescore_skipped_lists_by_default_and_changes_only_with_apply(ws, capsys: pytest.CaptureFixture[str]) -> None:
    cfg, tracker = ws
    key = engine.decision_fingerprint(cfg, engine.load_profile(Path(cfg["_project_root"]) / "data" / "profile.json"))
    old_rules = _skipped(tracker, 1, "years_required")  # an old row has no key: treated as changed
    visa = _skipped(tracker, 2, "work_authorization", decision_key="other", decided_by="us")
    left = [
        _skipped(tracker, 3, "low_score", decision_key=key, decided_by="main"),  # decided under today's rules
        _skipped(tracker, 4, "low_score", age_days=31),
        _skipped(tracker, 5, "recent_company"),
    ]
    with patch.object(cli, "load_config", return_value=cfg), patch.object(cli, "setup_logger"):
        assert cli.main(["rescore-skipped"]) == 0
        out = capsys.readouterr().out
        assert "Nothing was changed" in out and "makes no applications" in out
        assert {tracker.get_job(i)["status"] for i in (old_rules, visa, *left)} == {"skipped"}
        assert cli.main(["rescore-skipped", "--apply"]) == 0
    assert [tracker.get_job(i)["status"] for i in (old_rules, visa)] == ["found", "found"]
    assert "was: Skipped: years_required" in tracker.get_job(old_rules)["notes"]
    assert {tracker.get_job(i)["status"] for i in left} == {"skipped"}
    with patch.object(engine, "evaluate_job", side_effect=_good):  # 'found' rows are scored by the next run
        _run(cfg, live=False)
    assert tracker.get_job(old_rules)["decision_key"] == key and tracker.get_job(old_rules)["status"] == "dry_run_ok"


def test_a_visa_skip_of_the_us_run_does_not_bind_the_main_run(ws) -> None:
    cfg, tracker = ws
    us = _skipped(tracker, 1, "work_authorization", decision_key="k", decided_by="us")
    own = _skipped(tracker, 2, "work_authorization", decision_key="k", decided_by="main")
    with patch.object(engine, "evaluate_job", side_effect=_good):
        _run(cfg, live=False)
    assert tracker.get_job(us)["status"] == "dry_run_ok" and tracker.get_job(us)["decided_by"] == "main"
    assert tracker.get_job(own)["status"] == "skipped"


@pytest.mark.parametrize(("file", "name"), [("config.yaml", "main"), ("config.us.yaml", "us")])
def test_the_config_file_names_who_decided(tmp_path: Path, file: str, name: str) -> None:
    path = tmp_path / file
    path.write_text("storage: {db_path: t.db}\n", encoding="utf-8")
    seen = {}
    with patch.object(cli, "print_status", side_effect=seen.update), patch.object(cli, "setup_logger"):
        cli.main(["--config", str(path), "status"])
    assert seen["_config_name"] == name


def test_the_sites_fraud_warning_is_not_part_of_the_description() -> None:
    body = (
        "Job description\nBuild RAG services with Python for our support team, end to end, with tests and care.\n"
        "Beware of imposters!\nNaukri.com does not promise a job or an interview in exchange of money. Fraudsters may ask you "
        "to pay in the pretext of registration fee, Refundable Fee\n"
    )
    text = extract_job_description(body)
    assert "Build RAG" in text and "registration fee" not in text


# --- Safety gaps: one blocked site, dry runs, two live runs ---


def test_a_block_stops_one_site_and_all_blocked_means_halted(ws) -> None:
    cfg, tracker = ws
    first, other = _add(tracker, 1), _add(tracker, 2, plat="internshala")
    _add(tracker, 3)
    Adapter.results = [CaptchaOrBlockError("naukri", "captcha", "u")]
    both = {"naukri": Adapter, "internshala": Adapter}
    summary = _run(cfg, platforms=("naukri", "internshala"), adapters=both)
    assert [t[0] for t in Adapter.tries] == ["AI Engineer 1", "AI Engineer 2"]  # nothing more on the blocked site
    assert summary["halted_by_safety"] is False and list(summary["blocked_sites"]) == ["naukri"]
    assert tracker.get_job(first)["status"] == "queued" and tracker.get_job(other)["status"] == "review"
    Adapter.tries = []
    again = _run(cfg)  # the block holds for the whole day, so the site is not opened again
    assert again["halted_by_safety"] is True and "captcha" in again["blocked_sites"]["naukri"]
    assert Adapter.tries == []


def test_a_block_during_the_profile_refresh_leaves_only_that_site_out(ws) -> None:
    cfg, _ = ws
    block = CaptchaOrBlockError("naukri", "captcha", "u")
    with (
        patch.object(engine, "maybe_run_weekly_naukri_refresh", side_effect=block),
        patch.object(engine, "maybe_run_periodic_profile_sync") as sync,
        patch.object(engine, "run_pipeline", return_value={"platforms": {}}) as pipeline,
    ):
        engine.run_autopilot({**cfg, "profile_sync_approved": True}, live=True)
    sync.assert_not_called()
    assert list(pipeline.call_args.kwargs["blocked_sites"]) == ["naukri"]


@pytest.mark.parametrize("setting", [None, False, "true"])
def test_a_live_run_leaves_your_site_profiles_alone_without_your_yes(ws, setting: Any) -> None:
    cfg, _ = ws
    with (
        patch.object(engine, "maybe_run_weekly_naukri_refresh") as refresh,
        patch.object(engine, "maybe_run_periodic_profile_sync") as sync,
        patch.object(engine, "run_pipeline", return_value={"platforms": {}}),
    ):
        engine.run_autopilot({**cfg, "profile_sync_approved": setting}, live=True)
    refresh.assert_not_called()
    sync.assert_not_called()


def test_add_job_saves_a_job_without_a_browser_or_a_score(ws, capsys: pytest.CaptureFixture[str]) -> None:
    cfg, tracker = ws

    def add(url: str, title: str = "AI Engineer", company: str = "Acme", site: str = "") -> int:
        with (
            patch.object(cli, "load_config", return_value=cfg), patch.object(cli, "setup_logger"),
            patch.object(engine, "ChromeCDPSession") as browser, patch.object(engine, "evaluate_job") as score,
        ):
            code = cli.main(["add-job", url, "--title", title, "--company", company, "--site", site])
        browser.assert_not_called()
        score.assert_not_called()
        return code

    assert add("https://jobs.example/7?utm_source=x", site="himalayas") == 0
    job = tracker.get_job_by_url("https://jobs.example/7")
    assert (job["status"], job["score"], job["platform"]) == ("found", None, "himalayas")
    assert add("https://www.naukri.com/job-listings-8", "GenAI Developer", "Beta") == 0
    assert tracker.get_job_by_url("https://www.naukri.com/job-listings-8")["platform"] == "naukri"
    capsys.readouterr()
    assert add("https://jobs.example/7", "Other", "Other") == 1 and "already saved" in capsys.readouterr().out
    assert add("https://elsewhere.example/1") == 1 and "already saved" in capsys.readouterr().out
    for bad in ("ftp://jobs.example/9", "javascript:alert(1)", "jobs.example/9", "https://me:pw@jobs.example/9", "https://"):
        assert add(bad, "New", "New") == 1
    assert add("https://jobs.example/9", "New", "New", "linkedin") == 1  # not a LinkedIn link
    assert add("https://www.naukri.com/9", "New", "New", "himalayas") == 1
    assert add("https://jobs.example/9", " ", "New") == 1
    assert len(tracker.list_jobs()) == 2


def test_status_names_places_in_plain_words_and_the_next_step(ws, capsys: pytest.CaptureFixture[str]) -> None:
    cfg, tracker = ws
    tracker.update_status(_add(tracker, 1), "applied", notes="Submitted via Naukri Apply")
    tracker.update_status(_add(tracker, 2), "applied", notes="Submitted via Naukri Apply; the site confirmed it")
    _add(tracker, 3, notes="Apply error: x", lane="")
    counts = engine.print_status(cfg)
    text = capsys.readouterr().out
    assert counts["applied"] == 2 and "Sent, confirmed: 1" in text and "Sent, never confirmed: 1" in text
    assert "Waiting for you: 1" in text and "main.py kits" in text and "dry_run_ok" not in text


def test_jobs_that_wait_for_you_are_on_the_hand_list_whatever_their_lane(ws) -> None:
    cfg, tracker = ws
    old = _add(tracker, 1, notes="External site has a CAPTCHA", lane="")
    review = _add(tracker, 2, notes="The form broke", lane="review")
    remark = _add(tracker, 3, notes="x", question="Page is blank or elements are not yet loaded", lane="")
    failed = _add(tracker, 4, notes="Broken", lane="")
    tracker.update_status(failed, "failed", notes="Broken")
    asks = _add(tracker, 5, notes="x", question="Notice period?", lane="")
    listed = {j["id"] for j in tracker.list_you_apply_jobs()}
    assert listed == {old, review, remark, failed} and open_questions(tracker) == [("Notice period?", 1)] and asks


def test_the_mark_of_a_possible_application_survives_new_notes(tmp_path: Path) -> None:
    tracker = JobTracker(tmp_path / "t.db")
    old = _add(tracker, 1, notes="x")
    with tracker._connect() as conn:  # a database from before the mark, with only its notes to go by
        conn.execute("ALTER TABLE jobs DROP COLUMN maybe_sent")
        conn.execute("UPDATE jobs SET notes = ?, first_failure = '' WHERE id = ?", (UNVERIFIED, old))
    tracker = JobTracker(tmp_path / "t.db")
    assert tracker.get_job(old)["maybe_sent"] == 1
    tracker.update_status(old, "dry_run_ok", notes="Filled")
    job = tracker.get_job(old)
    assert job["maybe_sent"] == 1 and engine.approvals._may_have_been_sent(job)


def test_silence_counts_only_for_confirmed_applications(tmp_path: Path) -> None:
    from jobpilot.outcomes import applied_with_outcomes, learned_buckets, outcome_cfg, record_outcome

    tracker = JobTracker(tmp_path / "t.db")
    notes = ("Submitted via Internshala Apply", UNVERIFIED, "Submitted; the site confirmed it",
             f"Applied by hand (was: {UNVERIFIED})", "Submitted via Naukri Apply")
    ids = [_add(tracker, n, notes="x") for n in range(1, 6)]
    for job_id, note in zip(ids, notes, strict=True):
        tracker.update_status(job_id, "applied", notes=note, applied_at="2026-01-01T10:00:00+05:30")
    record_outcome(tracker, ids[4], "reply")
    rows = applied_with_outcomes(tracker)
    assert [r["outcome"] for r in rows] == ["unverified", "unverified", "no_response", "no_response", "reply"]
    assert learned_buckets(rows, outcome_cfg({}))["resolved"] == 3


def test_a_live_run_takes_a_dry_run_job_only_after_approval(ws) -> None:
    cfg, tracker = ws
    job_id = _add(tracker, 1)
    Adapter.results = [ApplyResult("dry_run_ok", "Dry run")]
    _run(cfg, live=False)
    Adapter.postings = [
        JobPosting("naukri", "https://naukri.example/j1", "AI Engineer 1", "Co1", "India", "Python and RAG")
    ]
    _run(cfg)
    assert not any(live for *_, live in Adapter.tries) and tracker.get_job(job_id)["status"] == "dry_run_ok"
    assert tracker.approve_jobs([job_id]) == 1  # the older mark lets nothing be sent
    _run(cfg)
    assert [live for *_, live in Adapter.tries] == [False] * len(Adapter.tries)
    say_yes(cfg, job_id)
    Adapter.postings = []
    _run(cfg)
    assert Adapter.tries[-1][2] is True and tracker.get_job(job_id)["status"] == "applied"


def _lock_path(cfg: dict[str, Any]) -> Path:
    return Path(cfg["_project_root"]) / "data" / "jobpilot.db.live.lock"


def test_two_live_runs_cannot_run_at_once(ws) -> None:
    cfg, tracker = ws
    _add(tracker, 1)
    other = subprocess.Popen([sys.executable, "-I", "-c", "import time; time.sleep(60)"])
    try:
        started = engine._process_started(other.pid)
        assert started
        _lock_path(cfg).write_text(json.dumps({"pid": other.pid, "started": started}), encoding="utf-8")
        assert _run(cfg)["blocked_by_lock"] is True and Adapter.tries == []
        assert engine.run_manual_queue(cfg, live=True, respect_active_hours=False)["blocked_by_lock"] is True
        assert engine.run_single_job(cfg, "https://naukri.example/j1", live=True)["status"] == "not_started"
        assert "blocked_by_lock" not in _run(cfg, live=False)  # a dry run sends nothing
        # The same id with another start time is another program: that lock is stale.
        _lock_path(cfg).write_text(json.dumps({"pid": other.pid, "started": "1"}), encoding="utf-8")
        with engine._live_lock(cfg, True):
            assert json.loads(_lock_path(cfg).read_text())["pid"] == os.getpid()
    finally:
        other.kill()
        other.wait()
    assert not _lock_path(cfg).exists()


def test_a_lock_left_by_a_dead_process_is_taken_over_and_released(ws) -> None:
    cfg, tracker = ws
    dead = subprocess.Popen([sys.executable, "-I", "-c", "pass"])
    started = engine._process_started(dead.pid) or "1"
    dead.wait()
    _lock_path(cfg).write_text(json.dumps({"pid": dead.pid, "started": started}), encoding="utf-8")
    _add(tracker, 1)
    assert "blocked_by_lock" not in _run(cfg) and len(Adapter.tries) == 1
    assert not _lock_path(cfg).exists()

    with pytest.raises(KeyboardInterrupt), engine._live_lock(cfg, True):
        with engine._live_lock(cfg, True):  # autopilot holds it while the pipeline runs inside
            pass
        assert _lock_path(cfg).exists()
        raise KeyboardInterrupt
    assert not _lock_path(cfg).exists()
    _lock_path(cfg).write_text("{", encoding="utf-8")  # half-written: held while fresh, stale afterwards
    with pytest.raises(engine.RunLockedError), engine._live_lock(cfg, True):
        pass
    os.utime(_lock_path(cfg), (time.time() - 60,) * 2)
    with engine._live_lock(cfg, True):
        pass


def test_the_daemon_rests_only_the_blocked_site(ws) -> None:
    cfg, _ = ws
    cfg["platforms"] = {"naukri": {"enabled": True}, "internshala": {"enabled": True}}
    calls: list[Any] = []

    def autopilot(**kwargs: Any) -> dict[str, Any]:
        calls.append(kwargs["platforms"])
        if len(calls) == 2:
            raise KeyboardInterrupt
        return {"halted_by_safety": False, "blocked_sites": {"naukri": "captcha"}}

    with (
        patch.object(engine, "run_autopilot", side_effect=autopilot),
        patch.object(engine.time, "sleep"),
        patch.object(engine, "is_within_active_hours", return_value=True),
        pytest.raises(KeyboardInterrupt),
    ):
        engine.run_daemon(cfg, live=False)
    assert calls == [None, ["internshala"]]


def test_the_ai_client_is_always_handed_on(ws) -> None:
    """Without a client the scorer, the letter and the form answers all fall back to "no AI"."""
    source = Path(engine.__file__).read_text(encoding="utf-8")
    for call in re.findall(
        r"\b(?:tailor_for_job|evaluate_job|_EngineAnswerer|AIBrowserAgent)\((?!FormAnswerer)[^\n]*(?:\n[^\n]*){0,2}",
        source,
    ):
        if "import" not in call:
            assert "gemini=" in call, call


# --- Findings of the engine review ---


def test_a_question_you_answered_before_does_not_stop_a_job_for_good(ws) -> None:
    """The box could not be filled although the answer is saved: that is a page fault, not a question for you."""
    cfg, tracker = ws
    (Path(cfg["_project_root"]) / "data" / "answers.yaml").write_text("personal:\n  city: Mysuru\n", encoding="utf-8")
    job_id = _add(tracker, 1)
    question = "What is your current city?"
    fault = ApplyResult("manual", f"Naukri chat: no answer box found for: {question}", missing_question=question)
    for _ in range(6):
        Adapter.results = [fault]
        _run(cfg)
    job = tracker.get_job(job_id)
    assert job["missing_question"] == "" and question in job["notes"]
    assert job["lane"] == "you_apply" and Path(job["kit_path"]).exists()
    assert len(Adapter.tries) == 1  # it is yours now; before, it was tried six times


def test_jobs_that_passed_a_dry_run_are_listed_with_what_to_do_next(ws, capsys) -> None:
    cfg, tracker = ws
    job_id = _add(tracker, 1)
    summary = _run(cfg, live=False)
    assert "python main.py today" in summary["next_step"]
    text = (Path(cfg["_project_root"]) / "data" / "daily_summary.md").read_text(encoding="utf-8")
    assert "Passed A Dry Run" in text and f"python main.py approve-today {job_id}" in text
    with patch.object(cli, "load_config", return_value=cfg):
        assert cli.main(["review"]) == 0
        out = capsys.readouterr().out
        assert f"#{job_id}" in out and "passed a dry run" in out and "approve-today" in out
        assert cli.main(["today"]) == 0
        assert f"Job {job_id}, naukri" in capsys.readouterr().out
        assert cli.main(["approve-today", str(job_id)]) == 0
        assert "Nothing was sent" in capsys.readouterr().out
    assert engine.approvals.approved_today(tracker.db_path) == [job_id]


@pytest.mark.parametrize("reason", ["Heuristic match: 20%", "No AI/GenAI/LLM stack keywords detected in the posting"])
def test_a_low_score_from_counting_keywords_is_not_a_lasting_skip(ws, reason: str) -> None:
    cfg, tracker = ws
    Adapter.postings = [JobPosting("naukri", "https://naukri.example/n1", "AI Engineer", "Co", "India", "Python")]
    low = MatchDecision(20, 0.0, reason, "skipped", "Skipped: low score", "low_score", [], [])
    with patch.object(engine, "evaluate_job", return_value=low):
        _run(cfg)
    job = tracker.list_jobs()[0]
    assert (job["status"], job["skip_category"], job["decision_key"]) == ("found", "", "")
    with patch.object(engine, "evaluate_job", side_effect=_good):
        _run(cfg)
    assert tracker.get_job(job["id"])["status"] == "review"  # the scorer is back


def test_retry_is_only_promised_when_a_later_run_takes_the_job(ws) -> None:
    cfg, tracker = ws
    retried, yours = _add(tracker, 1), _add(tracker, 2)
    Adapter.results = [
        ApplyResult("manual", "Naukri Apply button not found"), ApplyResult("manual", "Something nobody has seen before")
    ]
    _run(cfg)
    assert (tracker.get_job(retried)["lane"], tracker.get_job(yours)["lane"]) == ("retry", "you_apply")
    assert requeue_retryable_manual_jobs(tracker, "naukri", 3, 10) == 1
    assert tracker.get_job(retried)["status"] == "queued"


def test_a_job_the_adapter_found_to_be_external_is_saved_as_external(ws) -> None:
    cfg, tracker = ws
    job_id = _add(tracker, 1)

    class Leaving(Adapter):
        def apply(self, page, job, *args, **kwargs):
            job["apply_type"] = "external"
            return ApplyResult("manual", "External site error")

    _run(cfg, adapters={"naukri": Leaving})
    assert tracker.get_job(job_id)["apply_type"] == "external"
