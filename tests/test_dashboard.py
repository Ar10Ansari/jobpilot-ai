"""The dashboard: every page, every button and every safety rule, on a temporary database."""

from __future__ import annotations

import json
import re
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
import yaml
from flask.testing import FlaskClient
from jobpilot import approvals, dashboard
from jobpilot.engine import _LiveRunLock
from jobpilot.outcomes import mark_applied_by_hand, record_outcome
from jobpilot.tracker import JobTracker

ORIGIN = "http://localhost"
UNVERIFIED = "NOT verified: Submit was clicked but no confirmation was seen."
PHONE = "9000000001"


class Browser(FlaskClient):
    """A client that posts the way the page does: with its token and its own address as Origin."""

    def post(self, *args: Any, **kwargs: Any) -> Any:
        token = re.search(r'name="csrf_token" value="([^"]+)"', self.get("/").text)
        headers = {"Origin": ORIGIN, **({"X-CSRF-Token": token[1]} if token else {}), **(kwargs.pop("headers", None) or {})}
        return super().post(*args, headers=headers, **kwargs)


class Site:
    """One temporary workspace with its own database, answers and CV."""

    def __init__(self, root: Path) -> None:
        self.root, self.n = root, 0
        (root / "data" / "resumes").mkdir(parents=True)
        (root / "data" / "resume.pdf").write_bytes(b"%PDF-1.4 general")
        self.answers = root / "data" / "answers.yaml"
        self.save({"personal": {"full_name": "Asha Devi Rao", "phone": PHONE}, "login": {"portal_password": "hunter2"}})
        self.cfg: dict[str, Any] = {
            "_project_root": str(root), "platforms": {"linkedin": {}, "naukri": {}, "indeed": {"enabled": False}},
            "candidate": {"resume_path": "data/resume.pdf", "answers_path": "data/answers.yaml",
                          "profile_path": "data/profile.json"},
        }
        self.profile({"name": "Asha Devi Rao"})
        self.db = root / "data" / "t.db"
        self.tracker = JobTracker(self.db)
        self.app = dashboard.create_app(self.db, self.answers, root, config=self.cfg)
        self.app.test_client_class = Browser
        self.client = self.app.test_client()

    def save(self, answers: dict[str, Any]) -> None:
        self.answers.write_text(yaml.safe_dump(answers), encoding="utf-8")

    def profile(self, profile: dict[str, Any]) -> None:
        (self.root / "data" / "profile.json").write_text(json.dumps(profile), encoding="utf-8")

    def job(self, status: str = "queued", site: str = "linkedin", **fields: Any) -> int:
        self.n += 1
        text = {k: fields.pop(k) for k in ("title", "company", "url") if k in fields}
        job_id, _ = self.tracker.upsert_discovered_job(
            site, text.get("url", f"https://jobs.example/{self.n}"), text.get("title", f"AI Engineer {self.n}"),
            text.get("company", f"Company {self.n}"), "Remote",
        )
        values = {"status": status, "score": 80 + self.n % 10, "cover_note": f"Letter {chr(64 + self.n % 26)}", **fields}
        with self.tracker._connect() as conn:
            conn.execute(f"UPDATE jobs SET {', '.join(f'{k} = ?' for k in values)} WHERE id = ?", (*values.values(), job_id))
        return job_id

    def page(self, url: str = "/") -> str:
        reply = self.client.get(url)
        assert reply.status_code == 200, reply.text
        return reply.text

    def press(self, url: str, **data: Any) -> str:
        reply = self.client.post(url, data=data, follow_redirects=True)
        assert reply.status_code == 200, reply.text
        return reply.text

    def build(self) -> str:
        return self.press("/today/build")

    def approve_form(self, page: str) -> dict[str, Any]:
        return {
            "day": re.search(r'name="day" value="([^"]+)"', page)[1],
            "job": re.findall(r'name="job" value="([^"]+)"', page),
        }

    def approved(self) -> list[int]:
        return approvals.approved_today(self.db)


@pytest.fixture
def ws(tmp_path: Path) -> Site:
    return Site(tmp_path)


# --- Pages ---


def test_every_page_has_a_helpful_empty_state(ws: Site) -> None:
    home = ws.page()
    for text in ("There is no list for today yet", "Nothing is waiting for you", "No application was sent yet",
                 "No agent has left a record yet", "Not connected yet", "No jobs are saved yet"):
        assert text in home
    assert "Nothing is waiting for you" in ws.page("/?tab=manual")
    assert "No drafts are waiting" in ws.page("/?tab=followups")
    assert "No jobs are saved yet" in ws.page("/?tab=jobs")
    assert "No job is ready today" in ws.build()


def test_the_sections_come_in_the_agreed_order(ws: Site) -> None:
    order = re.findall(r'<h[12] id="h-(\w+)"', ws.page())
    assert order == ["today", "progress", "needs", "results", "agents", "replies", "jobs"]


def test_opening_pages_changes_nothing(ws: Site) -> None:
    ws.job()
    ws.job("manual", missing_question="Notice period?")
    before = "\n".join(_dump(ws))
    for url in ("/", "/?tab=manual", "/?tab=jobs", "/?tab=followups", "/api/jobs"):
        ws.page(url)
    assert "\n".join(_dump(ws)) == before


def _dump(ws: Site) -> list[str]:
    with ws.tracker._connect() as conn:
        return list(conn.iterdump())


def test_a_job_table_with_filters_pages_and_skip_reasons(ws: Site) -> None:
    for _ in range(27):
        ws.job("skipped", skip_category="too_senior", notes="Asks for 8 years")
    odd = ws.job("queued", "naukri", title="Prompt Writer")
    page = ws.page("/?tab=jobs")
    assert "28 jobs" in page and "Page 1 of 2" in page and "Too senior" in page and "Prompt Writer" in page
    assert "Prompt Writer" not in ws.page("/?tab=jobs&page=2")
    assert ws.page("/?tab=jobs&page=99&platform=naukri").count("<tr>") == 2  # the heading and one job
    assert "1 job," in ws.page("/?q=prompt") and "Prompt Writer" in ws.page("/?status=queued")
    assert "No job matches" in ws.page("/?tab=jobs&q=zzz") and odd
    assert ws.page("/?tab=jobs&page=x")


# --- Today's list ---


def test_the_list_shows_score_link_cv_letter_and_answers(ws: Site) -> None:
    job = ws.job(score=93, review_answers=json.dumps([{"question": "Why us?", "answer": "I built Nestaro"}]))
    page = ws.build()
    assert "Score 93" in page and 'href="https://jobs.example/1"' in page and "Letter A" in page
    assert "Why us?" in page and "I built Nestaro" in page and "forbid automated applying" in page
    assert "Approve this 1 job" in page and ws.approved() == []
    assert ws.client.get(f"/today/{job}/cv").data == b"%PDF-1.4 general"
    # The saved answers belong to the yes as well; a password never shows.
    assert PHONE in page and "hunter2" not in page


def test_approving_uses_the_command_lines_record_and_starts_nothing(ws: Site, monkeypatch: pytest.MonkeyPatch) -> None:
    from jobpilot import engine

    for name in ("run_pipeline", "run_autopilot"):
        monkeypatch.setattr(engine, name, lambda *a, **k: pytest.fail("a run was started"))
    one, two = ws.job(), ws.job()
    page = ws.build()
    assert "Approve all 2 jobs" in page
    page = ws.press("/today/approve", **ws.approve_form(page))
    assert "Approved 2 jobs for today. Nothing was sent." in page and "All jobs on this list are approved" in page
    assert sorted(ws.approved()) == [one, two]
    assert "[approved]" in approvals.show_text(ws.db, one)
    assert {ws.tracker.get_job(j)["status"] for j in (one, two)} == {"queued"}
    assert ws.page().count("Approved</span>") == 2


def test_a_yes_from_the_command_line_shows_on_the_page(ws: Site) -> None:
    job = ws.job()
    approvals.propose(ws.db, ws.cfg)
    assert approvals.approve(ws.db, [job])["approved"] == [job]
    assert "All jobs on this list are approved" in ws.page()


def test_removed_jobs_are_not_approved(ws: Site) -> None:
    keep, drop = ws.job(), ws.job()
    old = ws.approve_form(ws.build())
    assert "Removed from today" in ws.press("/today/remove", job_id=drop)
    # Even the page opened before the job was removed cannot approve it.
    page = ws.press("/today/approve", **old)
    assert ws.approved() == [keep] and "not on today&#39;s list" in page
    assert "not on today" in ws.press("/today/remove", job_id=drop)
    assert "You removed 1 today" in ws.build()


@pytest.mark.parametrize("what", ["letter", "cv", "answers", "own answers", "profile"])
def test_a_yes_covers_only_what_was_shown(ws: Site, what: str) -> None:
    job = ws.job()
    old = ws.approve_form(ws.build())
    if what == "letter":
        ws.tracker.update_tailored(job, "Another letter", "S", "B")
    elif what == "cv":
        (ws.root / "data" / "resume.pdf").write_bytes(b"%PDF-1.4 other")
    elif what == "answers":
        ws.save({"personal": {"full_name": "Asha Devi Rao", "phone": "9000000002"}})
    elif what == "profile":
        ws.profile({"name": "Asha Devi Rao", "skills": ["Python"]})
    else:
        ws.tracker.set_fields(job, review_answers=json.dumps([{"question": "Q?", "answer": "A"}]))
    page = ws.page()
    assert "Changed, look again" in page and "/today/approve" not in page
    assert "Nothing was approved" in ws.press("/today/approve", **old)
    # The list is made again elsewhere: the page opened before that still cannot approve the new version.
    approvals.propose(ws.db, ws.cfg)
    assert "Please look at " in ws.press("/today/approve", **old)
    assert ws.approved() == []
    ws.press("/today/approve", **ws.approve_form(ws.page()))
    assert ws.approved() == [job]


def test_a_change_after_the_yes_shows_as_changed(ws: Site) -> None:
    job = ws.job()
    ws.press("/today/approve", **ws.approve_form(ws.build()))
    ws.tracker.update_tailored(job, "Another letter", "S", "B")
    page = ws.page()
    assert "Changed, look again" in page and "Approved</span>" not in page


def test_a_list_rebuilt_during_the_click_is_not_approved(ws: Site, monkeypatch: pytest.MonkeyPatch) -> None:
    job = ws.job()
    form = ws.approve_form(ws.build())
    real = approvals.approve

    def slow(db: Any, ids: list[int], **kw: Any) -> Any:
        ws.tracker.update_tailored(job, "Another letter", "S", "B")
        approvals.propose(db, ws.cfg)
        return real(db, ids, **kw)

    monkeypatch.setattr(approvals, "approve", slow)
    page = ws.press("/today/approve", **form)
    assert "Nothing was approved" in page and "Please look at it again" in page
    assert ws.approved() == []


def test_a_list_from_another_day_or_a_made_up_one_is_refused(ws: Site) -> None:
    job = ws.job()
    form = ws.approve_form(ws.build())
    assert "from another day" in ws.press("/today/approve", day="2020-01-01", job=form["job"])
    for value in ("", "x:y", f"{job}", f"{job}:", f"{job}:{'0' * 64}", "99999:abc", "\u0665:abc"):
        assert "Nothing was approved" in ws.press("/today/approve", day=form["day"], job=[value])
    assert ws.approved() == []


# A letter that names a skill and a number the profile does not have gets warnings.
CLAIMS = "I led 40 engineers and know Kubernetes."


def test_warnings_show_and_approve_all_leaves_those_jobs_out(ws: Site) -> None:
    plain, one, two = ws.job(), ws.job(cover_note=CLAIMS), ws.job(cover_note=CLAIMS)
    page = ws.build()
    warnings = next(i["warnings"] for i in approvals.todays_list(ws.db) if i["job_id"] == one)
    assert warnings and dashboard.clean(warnings[0])[:20] in page
    assert "Approve all 1 without warnings" in page and "2 jobs have warnings and are left out" in page
    assert page.count("Approve this job despite the warnings</button>") == 2
    forms = [re.findall(r'name="job" value="(\d+):', f) for f in re.findall(r'action="/today/approve">.*?</form>', page, re.S)]
    assert sorted(forms) == sorted([[str(plain)], [str(one)], [str(two)]])
    # Sent together, even with the right fingerprints, only the one without warnings is approved.
    page = ws.press("/today/approve", **ws.approve_form(page))
    assert ws.approved() == [plain] and "It has warnings" in page and "Approve all" not in page
    form = ws.approve_form(page)
    ws.press("/today/approve", day=form["day"], job=[v for v in form["job"] if v.startswith(f"{one}:")])
    assert sorted(ws.approved()) == [plain, one]


@pytest.mark.parametrize("column, value", [
    ("warnings", '["A new warning"]'), ("cv_source", "other"), ("profile_hash", "0" * 64), ("cv_path", "elsewhere.pdf"),
])
def test_a_yes_covers_the_warnings_the_cv_source_and_the_profile(ws: Site, column: str, value: str) -> None:
    ws.job()
    form = ws.approve_form(ws.build())
    with ws.tracker._connect() as conn:
        conn.execute(f"UPDATE daily_approvals SET {column} = ?", (value,))
    assert "Please look at " in ws.press("/today/approve", **form)
    assert ws.approved() == []


def test_a_yes_covers_the_title_place_and_link_on_the_page(ws: Site) -> None:
    job = ws.job()
    for column, value in (("title", "Sales Person"), ("location", "Nagpur"), ("url", "https://other.example/")):
        form = ws.approve_form(ws.build())
        with ws.tracker._connect() as conn:
            conn.execute(f"UPDATE jobs SET {column} = ? WHERE id = ?", (value, job))
        assert "Please look at " in ws.press("/today/approve", **form), column
    assert ws.approved() == []


def test_the_cv_of_any_site_the_place_and_the_whole_letter_show(ws: Site) -> None:
    letter = "Dear team,\n" + "I build things that people use. " * 80 + "\nThe very last line"
    ws.job(site="linkedin", site_cv="site_profile", cover_note=letter)
    page = ws.build()
    assert "The one on your LinkedIn profile" in page and "Naukri profile" not in page and "cannot be shown" not in page
    assert "&middot; Remote" in page and "The very last line" in page and "<details open><summary>The whole letter" in page


def test_a_cv_the_site_keeps_or_no_cv_shows_in_words(ws: Site) -> None:
    ws.job(site_cv="stored:old_cv.pdf")
    ws.job(site_cv="none")
    page = ws.build()
    assert "uses the stored CV old_cv.pdf" in page and "This form takes no CV" in page and "cannot be shown" not in page


def test_cvs_are_served_only_for_jobs_on_the_list(ws: Site) -> None:
    listed, other, quick = ws.job(), ws.job("skipped"), ws.job(site="naukri")
    assert ws.client.get(f"/today/{listed}/cv").status_code == 404  # no list yet
    assert "The one on your Naukri profile" in ws.build()
    assert ws.client.get(f"/today/{listed}/cv").status_code == 200
    for url in (f"/today/{other}/cv", f"/today/{quick}/cv", "/today/../data/t.db", "/today/-1/cv",
                f"/today/{listed}/..%2f..%2ft.db", "/static/../../dashboard.py", "/static/..%2f..%2fdashboard.py"):
        assert ws.client.get(url).status_code == 404, url
    secret = ws.root / "data" / "secret.pdf"
    secret.write_bytes(b"%PDF secret")
    with ws.tracker._connect() as conn:
        for path in (secret, ws.answers, ws.root / "data" / "resumes" / ".." / "secret.pdf"):
            conn.execute("UPDATE daily_approvals SET cv_path = ? WHERE job_id = ?", (str(path), listed))
            conn.commit()
            assert ws.client.get(f"/today/{listed}/cv").status_code == 404


# --- Progress ---


def test_progress_keeps_confirmed_and_unverified_apart(ws: Site) -> None:
    now = datetime.now().astimezone().isoformat()
    ws.job("applied", applied_at=now, notes="Submitted via LinkedIn Easy Apply; the site confirmed it")
    ws.job("manual", notes=UNVERIFIED)
    approvals.stop_site(ws.db, "naukri", "It showed a <b>check</b>")
    page = ws.page()
    assert "1 confirmed, 1 unverified, out of 10" in page and page.count('class="yes"') == 1
    assert "Stopped for today: It showed a &lt;b&gt;check" in page and "Switched off" in page


# --- Needs you ---


def test_jobs_are_grouped_by_what_you_have_to_do(ws: Site) -> None:
    cases = {
        "captcha": {"notes": "External site has CAPTCHA/anti-bot check", "lane": "you_apply"},
        "signin": {"notes": "External site redirected to login/onboarding", "lane": "you_apply"},
        "question": {"notes": "Needs input", "missing_question": "Notice period?"},
        "check": {"notes": UNVERIFIED},
        "retry": {"notes": "Naukri Apply button not found", "lane": "retry"},
        "closed": {"notes": "The job posting has been removed"},
        "hand": {"notes": "The form is not supported", "lane": "you_apply"},
    }
    for kind, fields in cases.items():
        ws.job("manual", title=f"Job for {kind}", **fields)
    ws.job("found", title="Job for held")
    home = ws.page()
    for kind, (name, _) in dashboard.KINDS.items():
        assert name in home
        page = ws.page(f"/?tab=manual&kind={kind}")
        assert re.findall(r"Job for (\w+)</a>", page) == [kind]
    assert "never tried again" in ws.page("/?tab=manual&kind=check")


def test_failed_and_held_back_jobs_show_with_their_reason(ws: Site) -> None:
    ws.job("failed", title="Failed one", notes="The page did not load")
    ws.job("queued", title="Blocked one", notes="External site has CAPTCHA")
    ws.job("queued", title="Low one", score=20)
    ready = ws.job("queued", title="Listed one")
    ws.build()
    page = ws.page("/?tab=manual")
    assert "Failed one" in page and "The page did not load" in page
    assert "Blocked one" in page and "asks for a CAPTCHA" in page and "Low one" not in page
    assert 'Needs you <span class="n">2</span>' in page  # a waiting job asks nothing of you, so it is not counted
    held = ws.page("/?tab=manual&kind=held")
    assert "Low one" in held and "Its score 20 is under your minimum" in held and "Listed one" not in held and ready
    assert page.count("I applied by hand</summary>") == 2 and held.count("I applied by hand</summary>") == 1


def test_a_job_whose_submit_was_started_is_never_offered_again(ws: Site) -> None:
    job = ws.job("queued")
    ws.build()
    with ws.tracker._connect() as conn:
        conn.execute("UPDATE daily_approvals SET submit_started_at = 'x'")
    for state in ("queued", "failed", "manual"):
        with ws.tracker._connect() as conn:
            conn.execute("UPDATE jobs SET status = ?, notes = 'The browser closed', missing_question = 'Q one?', attempts = 3", (state,))
        page = ws.page("/?tab=manual&kind=check")
        assert "Check first, do not apply again.</strong>" in page and "AI Engineer 1" in page, state
    assert "were not reset" in ws.press("/reset-tries", job_id=job)
    ws.press("/answer-manual", job_id=job, question="Q one?", answer="Yes")
    assert ws.tracker.get_job(job)["status"] == "manual"


@pytest.mark.parametrize("status, notes, label", [
    ("manual", "The form is not supported", "I applied by hand"), ("failed", "It did not load", "I applied by hand"),
    ("manual", UNVERIFIED, "I checked, it was sent"),
])
def test_a_job_you_applied_to_by_hand_leaves_the_list(ws: Site, status: str, notes: str, label: str) -> None:
    job = ws.job(status, notes=notes)
    assert f"{label}</summary>" in ws.page("/?tab=manual")
    yesterday = (datetime.now() - timedelta(days=1)).date().isoformat()
    for data in ({}, {"sure": "no"}, {"sure": "yes", "day": "2999-01-01"}, {"sure": "yes", "day": "x"}):
        assert "Nothing was saved" in ws.press("/applied-by-hand", job_id=job, **data)
    assert ws.tracker.get_job(job)["status"] == status
    page = ws.press("/applied-by-hand", job_id=job, sure="yes", day=yesterday)
    assert f"Saved as applied on {yesterday}" in page and "Nothing is waiting for you" in page
    saved = ws.tracker.get_job(job)
    assert saved["status"] == "applied" and saved["applied_at"].startswith(yesterday)
    assert "Applied, unverified" not in ws.page("/?tab=jobs")
    for other in (job, ws.job("skipped"), 999):
        assert "Nothing was saved" in ws.press("/applied-by-hand", job_id=other, sure="yes")


READY = ("queued", "review", "dry_run_ok")


def _submit(ws: Site, job_id: int) -> list[str]:
    """What the engine asks right before the click: the reasons not to send, or nothing."""
    job = ws.tracker.get_job(job_id)
    answers = approvals.job_answers(
        job, approvals.load_answers(ws.answers), approvals._profile_now(ws.root / "data" / "profile.json")
    )
    return approvals.begin_submit(ws.db, job, approvals.job_files(job, ws.cfg), answers, ws.cfg)


def _approved_job(ws: Site, status: str = "queued") -> int:
    job = ws.job(status)
    approvals.propose(ws.db, ws.cfg)
    assert approvals.approve(ws.db, [job])["approved"] == [job]
    return job


@pytest.mark.parametrize("status", READY)
def test_a_listed_job_you_applied_to_by_hand_is_never_sent(ws: Site, status: str) -> None:
    job = _approved_job(ws, status)
    page = ws.page()
    assert page.count("I applied by hand</summary>") == 1 and page.count(f'id="day-{job}"') == 1
    page = ws.press("/applied-by-hand", job_id=job, sure="yes", tab="today")
    assert "Saved as applied on" in page and "h-today" in page
    saved = ws.tracker.get_job(job)
    assert saved["status"] == "applied" and saved["notes"].startswith("Applied by hand")
    assert ws.approved() == [] and _submit(ws, job)
    # Applied today, so it uses one of today's places, as for a job from the "Needs you" list.
    assert approvals.usage_today(ws.db, "linkedin", config=ws.cfg) == {"confirmed": 1, "unverified": 0, "left": 9}
    page = ws.build()
    assert "No job is ready today" in page and "Applied, unverified" not in page and "You removed" not in page
    # A run that had the form open saves its own result afterwards. The job still cannot be sent.
    for late in READY:
        ws.tracker.update_status(job, late, notes="Form filled")
        approvals.propose(ws.db, ws.cfg)
        assert approvals.approve(ws.db, [job])["approved"] == [] and _submit(ws, job), late


def test_a_day_in_the_past_uses_none_of_todays_places(ws: Site) -> None:
    job = _approved_job(ws)
    ws.press("/applied-by-hand", job_id=job, sure="yes", day=(datetime.now() - timedelta(days=1)).date().isoformat())
    assert approvals.usage_today(ws.db, "linkedin", config=ws.cfg) == {"confirmed": 0, "unverified": 0, "left": 10}
    assert _submit(ws, job)


def test_a_job_left_by_a_run_that_was_cut_off_can_be_settled(ws: Site) -> None:
    job = _approved_job(ws)
    assert _submit(ws, job) == []
    assert "Saved as applied" in ws.press("/applied-by-hand", job_id=job, sure="yes")
    assert ws.tracker.get_job(job)["status"] == "applied" and _submit(ws, job)


def test_a_job_being_sent_right_now_is_not_overwritten(ws: Site) -> None:
    job = _approved_job(ws)
    old_page = ws.page()
    assert _submit(ws, job) == []  # the engine is about to click
    before = _dump(ws)
    with _LiveRunLock(ws.db):
        page = ws.press("/applied-by-hand", job_id=job, sure="yes")
        assert "Nothing was saved" in page and "Submit was already started" in page and "I applied by hand" in old_page
        assert _dump(ws) == before and "I applied by hand" not in ws.page()
    assert "I checked, it was sent" in ws.page("/?tab=manual")  # that run was cut off: now only you can say what happened
    ws.tracker.update_status(job, "applied", notes="Submitted, confirmed by the site")
    assert "Nothing was saved" in ws.press("/applied-by-hand", job_id=job, sure="yes")
    assert ws.tracker.get_job(job)["notes"] == "Submitted, confirmed by the site"


def test_marking_during_the_last_check_stops_the_send(ws: Site, monkeypatch: pytest.MonkeyPatch) -> None:
    job, real = _approved_job(ws), approvals.last_check

    def check_then_mark(*args: Any, **kw: Any) -> list[str]:
        reasons = real(*args, **kw)
        mark_applied_by_hand(ws.tracker, job)
        return reasons

    monkeypatch.setattr(approvals, "last_check", check_then_mark)
    assert "started or removed" in _submit(ws, job)[0]
    assert ws.tracker.get_job(job)["status"] == "applied"


def test_only_one_of_the_engine_and_you_wins(ws: Site) -> None:
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    def mark(job: int, start: Barrier) -> bool:
        start.wait()
        try:
            return bool(mark_applied_by_hand(ws.tracker, job))
        except ValueError:
            return False

    def send(job: int, start: Barrier) -> bool:
        start.wait()
        return _submit(ws, job) == []

    with _LiveRunLock(ws.db), ThreadPoolExecutor(2) as pool:  # the engine sends only while its run holds the lock
        for _ in range(8):
            job, start = _approved_job(ws), Barrier(2)
            by_you, by_engine = pool.submit(mark, job, start), pool.submit(send, job, start)
            assert by_you.result() != by_engine.result()
            assert ws.tracker.get_job(job)["status"] == ("applied" if by_you.result() else "queued")


def test_a_kit_opens_only_for_a_job_that_waits_for_you(ws: Site) -> None:
    job, gone = ws.job("manual", lane="you_apply"), ws.job("applied")
    for job_id in (job, gone):
        kit = ws.root / "data" / "manual_kits" / f"job_{job_id}"
        kit.mkdir(parents=True)
        (kit / "resume.pdf").write_bytes(b"%PDF kit")
        (kit / "cover_note.txt").write_text("<script>Dear team", encoding="utf-8")
    page = ws.page("/?tab=manual")
    assert f"/kit/{job}/cv" in page and f"/kit/{job}/notes" not in page
    assert ws.client.get(f"/kit/{job}/cv").data == b"%PDF kit"
    letter = ws.client.get(f"/kit/{job}/letter")
    assert letter.mimetype == "text/plain" and letter.headers["X-Content-Type-Options"] == "nosniff"
    for url in (f"/kit/{gone}/cv", f"/kit/{job}/notes", f"/kit/{job}/resume.pdf", f"/kit/{job}/../../t.db", "/kit/999/cv"):
        assert ws.client.get(url).status_code == 404, url


def test_an_answer_is_saved_and_a_locked_job_gets_its_tries_back(ws: Site) -> None:
    job = ws.job("manual", missing_question="Do you own a bike?", attempts=8, attempts_total=8)
    assert "Your answer gives them back" in ws.page("/?tab=manual")
    page = ws.press("/answer-manual", job_id=job, question="Do you own a bike?", answer="No", kind="question")
    assert "Answer saved" in page
    saved = ws.tracker.get_job(job)
    assert (saved["status"], saved["attempts"], saved["attempts_total"]) == ("queued", 0, 0)
    assert "No" in yaml.safe_load(ws.answers.read_text(encoding="utf-8"))["custom_questions"].values()


def test_answers_that_make_no_sense_are_not_saved(ws: Site) -> None:
    job = ws.job("manual", missing_question="Notice period?", attempts=3)
    blank = ws.job("manual", missing_question="Enter text ...")
    search = ws.job("manual", missing_question="Search by keyword")
    before = ws.answers.read_bytes()
    assert "could not be read" in ws.page("/?tab=manual")
    for data in (
        {"job_id": job, "question": "Notice period?", "answer": "  "},
        {"job_id": job, "question": "Notice period?", "answer": "FILL_ME"},
        {"job_id": job, "question": "Notice period?", "answer": "x" * 5001},
        {"job_id": job, "question": "Another question?", "answer": "A"},
        {"job_id": blank, "question": "Enter text ...", "answer": "A"},
        {"job_id": search, "question": "Search by keyword", "answer": "A"},
        {"job_id": "zzz", "question": "Q", "answer": "A"},
        {},
    ):
        assert "notice bad" in ws.press("/answer-manual", **data)
    for body in ([], "x", {"job_id": "1"}, {"job_id": job}, {"job_id": 10**30, "question": "Q", "answer": "A"}):
        assert ws.client.post("/api/answer-manual", json=body).status_code in (400, 409)
    assert ws.answers.read_bytes() == before and ws.tracker.get_job(job)["attempts"] == 3


def test_a_job_that_may_have_been_sent_never_goes_back_in_line(ws: Site) -> None:
    job = ws.job("manual", notes=UNVERIFIED, missing_question="Notice period?", attempts=3)
    reply = ws.client.post("/api/answer-manual", json={"job_id": job, "question": "Notice period?", "answer": "None"}).get_json()
    assert reply["ok"] and not reply["requeued"]
    assert "were not reset" in ws.press("/reset-tries", job_id=job)
    assert (ws.tracker.get_job(job)["status"], ws.tracker.get_job(job)["attempts"]) == ("manual", 3)


def test_an_answer_says_that_approved_jobs_need_a_new_yes(ws: Site) -> None:
    ws.job()
    ws.press("/today/approve", **ws.approve_form(ws.build()))
    job = ws.job("manual", missing_question="Notice period?")
    page = ws.press("/answer-manual", job_id=job, question="Notice period?", answer="None at all")
    assert "need a new yes" in page and "Changed, look again" in ws.page()


def test_tries_can_be_given_back(ws: Site) -> None:
    job = ws.job("manual", notes="Naukri Apply button not found", attempts=3, lane="you_apply")
    assert "Tries used up" in ws.page("/?tab=manual")
    assert "has its tries back" in ws.press("/reset-tries", job_id=job)
    saved = ws.tracker.get_job(job)
    assert (saved["attempts"], saved["lane"], saved["status"]) == (0, "retry", "manual")


# --- Results, agents, follow-ups ---


def test_unverified_applications_never_count_as_no_reply(ws: Site) -> None:
    old = (datetime.now().astimezone() - timedelta(days=60)).isoformat()
    sure = "Submitted via LinkedIn Easy Apply; the site confirmed it"
    ws.job("applied", applied_at=old, notes=sure, title="AI Engineer")
    ws.job("applied", "naukri", applied_at=old, notes="Submitted via Naukri Apply", title="AI Engineer")
    ws.job("applied", "naukri", applied_at=old, notes=UNVERIFIED, title="AI Engineer")
    ws.job("manual", "naukri", notes=UNVERIFIED, title="AI Engineer")
    answered = ws.job("applied", "naukri", applied_at=old, notes="Submitted via Naukri Apply", title="GenAI Developer")
    record_outcome(ws.tracker, answered, "interview")
    table = {r["name"]: r for r in dashboard.results(ws.tracker, 21)["sites"]}
    assert (table["LinkedIn"]["sent"], table["LinkedIn"]["silent"], table["LinkedIn"]["unverified"]) == (1, 1, 0)
    assert (table["Naukri"]["sent"], table["Naukri"]["silent"], table["Naukri"]["unverified"]) == (1, 0, 3)
    assert table["Naukri"]["reply"] == 1  # a reply proves that it arrived
    page = ws.page()
    assert "Generative AI" in page and "Applied, unverified" in page and "No reply is recorded" not in page


def test_agents_show_their_last_record_and_where_they_got_stuck(ws: Site) -> None:
    folder = ws.root / ".claude" / "agents"
    folder.mkdir(parents=True)
    for name in ("applier", "cv-writer", "scout", "checker"):
        (folder / f"job-{name}.md").write_text("x", encoding="utf-8")
    assert "No agent has left a record yet" in ws.page() and "CV writer" in ws.page()
    ws.tracker.record_run("live", {
        "platforms": {"naukri": {"discovered_new": 4, "applied": 1, "manual": 2, "failed": 1}},
        "blocked_sites": {"linkedin": "<i>security check</i>"},
    })
    report = ws.root / "documents" / "applications" / "acme"
    report.mkdir(parents=True)
    (report / "check_report.md").write_text("fine", encoding="utf-8")
    page = ws.page()
    assert "Real run. 4 new jobs found. Naukri: 1 marked as applied" in page
    assert "LinkedIn: &lt;i&gt;security check" in page and "3 jobs could not be finished" in page
    assert "Saved a check report" in page and "No record of what these did: CV writer." in page
    ws.tracker.record_run("dry_run", ["odd"])  # type: ignore[arg-type]
    assert "Practice run, nothing sent" in ws.page()


def test_followup_drafts_can_be_approved_or_dismissed(ws: Site) -> None:
    ids = []
    for _ in range(2):
        job = ws.job("applied")
        ids.append(ws.tracker.record_recruiter_email("hr@acme.example", job, "Acme", "S", "B", "x", "sent"))
        ws.tracker.save_followup_draft(ids[-1], "Following up", "Hello <there>")
    assert "Hello &lt;there&gt;" in ws.page("/?tab=followups")
    assert "not waiting" in ws.press("/followup-action", email_id=ids[0], action="sent")
    assert "It was not sent" in ws.press("/followup-action", email_id=ids[0], action="followup_approved")
    assert "Draft dismissed" in ws.press("/followup-action", email_id=ids[1], action="dismissed")
    assert "not waiting" in ws.press("/followup-action", email_id=ids[1], action="followup_approved")


# --- Safety ---

POSTS = ("/today/build", "/today/approve", "/today/remove", "/answer-manual", "/api/answer-manual", "/reset-tries", "/applied-by-hand",
         "/followup-action")


def test_every_changing_address_is_a_protected_post(ws: Site) -> None:
    changing = {r.rule for r in ws.app.url_map.iter_rules() if r.methods - {"GET", "HEAD", "OPTIONS"}}
    assert changing == set(POSTS)
    ws.job("manual", missing_question="Q one?", attempts=3)
    before = _dump(ws)
    token = re.search(r'name="csrf_token" value="([^"]+)"', ws.page())[1]
    plain = FlaskClient(ws.app, ws.app.response_class)
    bad = (
        {},
        {"Origin": ORIGIN},
        {"Origin": ORIGIN, "X-CSRF-Token": "wrong"},
        {"Origin": ORIGIN, "X-CSRF-Token": "\u00e9"},
        {"X-CSRF-Token": token},
        {"Origin": "null", "X-CSRF-Token": token},
        {"Origin": "https://evil.example", "X-CSRF-Token": token},
        {"Origin": "http://localhost:9999", "X-CSRF-Token": token},
        {"Origin": "http://localhost.evil.example", "X-CSRF-Token": token},
    )
    for url in POSTS:
        assert plain.get(url).status_code == 405
        for headers in bad:
            assert plain.post(url, data={"job_id": 1}, headers=headers).status_code == 403, (url, headers)
    assert _dump(ws) == before


def test_other_host_names_are_refused(ws: Site) -> None:
    for host in ("evil.example", "127.0.0.1.evil.example", "localhost.evil.example", "192.168.1.5:5000", "0.0.0.0", "", "localhost:x"):
        for url in ("/", "/api/jobs", "/static/style.css"):
            assert ws.client.get(url, headers={"Host": host}).status_code == 403, host
    for host in ("127.0.0.1:5000", "localhost:5000", "localhost"):
        assert ws.client.get("/", headers={"Host": host}).status_code == 200


def test_it_only_ever_listens_on_this_computer(ws: Site, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}
    monkeypatch.setenv("FLASK_HOST", "0.0.0.0")
    monkeypatch.setattr(dashboard.Flask, "run", lambda self, **kw: seen.update(kw))
    dashboard.run_dashboard({**ws.cfg, "storage": {"db_path": "data/t.db"}}, port=5051)
    assert seen == {"host": "127.0.0.1", "port": 5051, "debug": False}


def test_job_text_is_escaped_and_bad_links_are_not_links(ws: Site) -> None:
    evil = '"><script>alert(1)</script><img src=x onerror=alert(1)>'
    fields = {"title": evil, "company": evil, "notes": evil, "match_reason": evil, "recruiter_email": evil}
    ws.job(cover_note=evil, review_answers=json.dumps([{"question": evil, "answer": evil}]), **fields)
    ws.job("manual", missing_question=evil, question_options=json.dumps([evil]), **fields)
    ws.job("skipped", skip_category=evil, **fields)
    bad = ws.job(title="Bad link")
    with ws.tracker._connect() as conn:
        conn.execute("UPDATE jobs SET url = 'javascript:alert(1)', company_url = 'data:text/html,x' WHERE id = ?", (bad,))
    ws.build()
    for url in ("/", "/?tab=manual", "/?tab=jobs", f"/?tab=jobs&q={evil}", "/?note=<script>", "/?tab=<script>"):
        page = ws.page(url)
        assert "<script" not in page and "<img" not in page and "javascript:" not in page and "data:text" not in page
    assert "no safe link" in ws.page()
    for tag in re.findall(r'<a [^>]*href="https?://[^>]*>', ws.page() + ws.page("/?tab=manual")):
        assert 'rel="noopener noreferrer"' in tag


@pytest.mark.parametrize("url", [
    "javascript:alert(1)", " JaVaScript:alert(1)", "java\nscript:alert(1)", "data:text/html,x", "file:///c:/x", "//evil.example",
    "http://", "https://good.example@evil.example/", "http://[bad", "https:\\\\evil.example", "", None,
])
def test_only_plain_web_links_are_links(url: Any) -> None:
    assert dashboard.safe_url(url) == ""


def test_text_tricks_are_taken_out() -> None:
    assert dashboard.clean("a\u202eb\x00c\nd") == "a b c\nd"


def test_a_link_cannot_put_a_message_on_the_page(ws: Site) -> None:
    assert "Send your password" not in ws.page("/?msg=Send your password&note=Send your password")


def test_pages_use_nothing_from_outside_and_no_scripts(ws: Site) -> None:
    ws.job()
    page = ws.build()
    assert re.findall(r'<link rel="stylesheet" href="([^"]+)"', page) == ["/static/style.css"]
    assert "<script" not in page and " style=" not in page and "url(" not in ws.page("/static/style.css")
    reply = ws.client.get("/")
    assert "default-src 'none'" in reply.headers["Content-Security-Policy"]
    assert "frame-ancestors 'none'" in reply.headers["Content-Security-Policy"]
    assert reply.headers["X-Frame-Options"] == "DENY" and reply.headers["Cache-Control"] == "no-store"


def test_the_job_api_keeps_private_things_private(ws: Site) -> None:
    own = json.dumps([{"question": "Why?", "answer": "I grew up near the lake"}])
    ws.job(
        "manual", review_answers=own, cover_note="My private letter", kit_path="C:/Users/asha/kit",
        notes=f"Typed {PHONE}; password=hunter2 access_token: abc123; wrote I grew up near the lake",
        url="https://jobs.example/a?jk=1&session_token=s3cr3t",
    )
    raw = ws.client.get("/api/jobs").text
    for secret in (PHONE, "hunter2", "abc123", "s3cr3t", "near the lake", "private letter", "C:/Users"):
        assert secret not in raw, secret
    data = json.loads(raw)
    assert data["manual_jobs"][0]["kind"] and data["jobs"][0]["url"] == "https://jobs.example/a?jk=1"
    assert set(data["jobs"][0]) == {*dashboard._API_FIELDS, "url", "company_url"}


def test_problems_are_explained_in_plain_words(ws: Site, monkeypatch: pytest.MonkeyPatch) -> None:
    import sqlite3

    assert "There is nothing here" in ws.client.get("/nowhere").text
    assert ws.client.get("/api/nowhere").get_json()["ok"] is False
    assert ws.client.post("/answer-manual", data={"answer": "x" * 300_000}).status_code == 413
    ws.answers.write_text("a: [", encoding="utf-8")
    broken = ws.client.get("/")
    assert broken.status_code == 500 and "typing mistake" in broken.text

    def locked(*_a: Any, **_k: Any) -> Any:
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(JobTracker, "list_jobs", locked)
    reply = ws.client.get("/")
    assert reply.status_code == 503 and "Wait a moment" in reply.text and "locked" not in reply.text
