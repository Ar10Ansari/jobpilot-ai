"""A click on Submit is never recorded as an application unless the site confirms it.

The adapters run in a headless browser against small stand-in sites. The pages are written
for these tests (they are not captures of the real sites): they carry the controls each
adapter looks for, and differ in what happens after the final click.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

import jobpilot.platforms.submission as submission
from jobpilot.engine import _site_warning
from jobpilot.platforms.indeed import IndeedAdapter
from jobpilot.platforms.internshala import InternshalaAdapter, limit_message
from jobpilot.platforms.linkedin import LinkedInAdapter
from jobpilot.platforms.naukri import NaukriAdapter
from jobpilot.platforms.submission import confirm_submission, submission_markers
from jobpilot.platforms.wellfound import WellfoundAdapter
from jobpilot.safety import CaptchaOrBlockError
from jobpilot.tracker import JobTracker

JOB = "<h1>AI Engineer</h1><p>Acme</p><p>Build things. 40 candidates have already applied.</p>"
CLICK = "document.getElementById('after').innerHTML = AFTER; document.querySelectorAll('.gone').forEach(e => e.remove())"

SITES = {
    "naukri": (
        NaukriAdapter,
        "https://www.naukri.com/job-listings-ai-engineer-acme-1",
        f'{JOB}<button id="apply-button" class="gone" onclick="send()">Apply</button>',
        f'{JOB}<span id="already-applied">Applied</span>',
        "You have successfully applied to 'AI Engineer'",
    ),
    "internshala": (
        InternshalaAdapter,
        "https://internshala.com/job/detail/ai-engineer-acme-1",
        f"""{JOB}<button id="easy_apply_button" onclick="document.getElementById('f').style.display='block'">Apply now</button>
        <div id="f" class="gone" style="display:none"><form id="application_form" onsubmit="return false">
        <textarea></textarea><button id="submit" onclick="send()">Submit</button></form></div>""",
        f"{JOB}<p>Already applied</p>",
        "Your application has been submitted.",
    ),
    "wellfound": (
        WellfoundAdapter,
        "https://wellfound.com/jobs/1-ai-engineer",
        f"""{JOB}<button id="a" onclick="document.getElementById('m').style.display='block'">Apply</button>
        <div role="dialog" id="m" class="gone" style="display:none"><textarea></textarea>
        <button onclick="send()">Send application</button></div>""",
        f"{JOB}<button>Applied</button>",
        "Your application was sent!",
    ),
    "indeed": (
        IndeedAdapter,
        "https://in.indeed.com/viewjob?jk=1",
        f"""{JOB}<button id="indeedApplyButton" onclick="document.getElementById('m').style.display='block'">Apply now</button>
        <div id="m" class="gone" style="display:none"><button onclick="send()">Submit your application</button></div>""",
        f"{JOB}<p>Applied on 29 Dec 2026</p>",
        "Your application has been submitted!",
    ),
}


@pytest.fixture(scope="module")
def browser():
    api = pytest.importorskip("playwright.sync_api")
    with api.sync_playwright() as pw:
        for channel in ("msedge", "chrome", None):
            try:
                found = pw.chromium.launch(headless=True, channel=channel) if channel else pw.chromium.launch(headless=True)
                break
            except Exception:
                continue
        else:
            pytest.skip("no Chromium-based browser to run the stand-in sites in")
        yield found
        found.close()


@pytest.fixture
def run(browser, monkeypatch, tmp_path):
    """Apply on a stand-in site: `after` appears on the click, `reopened` is the job page from then on."""
    naps = MagicMock()
    monkeypatch.setattr("time.sleep", naps)
    context = browser.new_context()
    page = context.new_page()
    page.set_default_timeout(4000)

    def go(site: str, after: str = "", reopened: str | None = None):
        adapter, url, form, _, _ = SITES[site]
        sent = {"n": 0}
        script = f"<script>const AFTER={json.dumps(after)}; function send(){{ fetch('/sent'); {CLICK} }}</script>"

        def serve(route):
            if route.request.url.endswith("/sent"):
                sent["n"] += 1
                return route.fulfill(body="ok")
            if route.request.resource_type != "document":
                return route.abort()
            body = reopened if sent["n"] and reopened is not None else form
            return route.fulfill(content_type="text/html", body=f"<title>Job</title><body>{body}<div id=after></div>{script}</body>")

        page.route("**/*", serve)
        monkeypatch.setattr(adapter, "_ensure_logged_in", lambda *a: None, raising=False)
        monkeypatch.setattr(adapter, "_is_logged_in", lambda *a: True, raising=False)
        resume = tmp_path / "cv.pdf"
        resume.write_bytes(b"%PDF-1.4")
        answers = SimpleNamespace(answers={}, profile={}, answer_question=lambda *a, **k: "Yes")
        result = adapter().apply(
            page, {"url": url, "title": "AI Engineer", "company": "Acme", "platform": site},
            SimpleNamespace(cover_note="Hello"), answers, resume, live=True,
        )
        assert sent["n"] == 1, "the final click must happen exactly once"
        return result

    yield go
    context.close()


@pytest.mark.parametrize("site", SITES)
def test_applied_when_the_site_says_so_after_the_click(run, site):
    result = run(site, after=f"<p>{SITES[site][4]}</p>")
    assert result.status == "applied" and "the site confirmed it" in result.notes


@pytest.mark.parametrize("site", SITES)
def test_applied_when_only_the_reopened_job_page_shows_it(run, site):
    result = run(site, reopened=SITES[site][3])
    assert result.status == "applied" and "job page shows it" in result.notes


@pytest.mark.parametrize("site", SITES)
@pytest.mark.parametrize("after", ["", "<p>Please fill in all required fields</p>", "<p>Your application could not be submitted</p>"])
def test_no_confirmation_goes_to_the_user_and_not_to_the_ai_agent(run, site, after):
    result = run(site, after=after)
    assert result.status == "manual" and result.notes.startswith("NOT verified") and result.handoff is False


@pytest.mark.parametrize("site", SITES)
def test_a_safety_check_after_the_click_never_leaves_the_job_in_the_queue(run, site):
    result = run(site, after="<p>Verify you are human</p><p>captcha</p>")
    assert result.status == "manual" and result.notes.startswith("NOT verified") and result.handoff is False


JOB_ROW = {"url": "https://x.com/jobs/1", "platform": "naukri"}


def _page(text: str, url: str = JOB_ROW["url"]) -> MagicMock:
    page = MagicMock(url=url)
    page.title.return_value = ""
    page.locator.side_effect = lambda sel: MagicMock(
        first=MagicMock(inner_text=lambda **k: text, count=lambda: 0, is_visible=lambda **k: False), inner_text=lambda **k: text
    )
    return page


@pytest.mark.parametrize("text", [
    "Once your application is submitted, we will call you",
    "120 candidates have successfully applied",
    "Your application has not been submitted",
    "Has your application been submitted?",
    "Applications submitted here are read by a person",
    "Similar jobs\nYour application was sent",
])
def test_other_wording_is_no_confirmation(text):
    assert submission_markers(_page(text), JOB_ROW) == set()


@pytest.mark.parametrize("text", [
    "Your application has been submitted. We will write if you are selected",
    "Thank you for applying!",
    "Application submitted",
    "Applied 2 minutes ago",
])
def test_confirmation_wording(text):
    assert submission_markers(_page(text), JOB_ROW)


def test_a_list_of_other_applications_is_no_confirmation():
    page = _page("My applications\nApplied 2 days ago\nApplication submitted", url="https://x.com/my-applications")
    assert submission_markers(page, JOB_ROW, badge="span") == set()


def test_wording_that_was_there_before_the_click_does_not_count(monkeypatch):
    monkeypatch.setattr(submission.time, "sleep", lambda s: None)
    page = _page("Thank you for applying to Acme jobs")
    before = submission_markers(page, JOB_ROW)
    assert before and confirm_submission(page, JOB_ROW, before, label="Apply").status == "manual"


def test_a_page_that_breaks_after_the_click_is_unverified_not_an_error(monkeypatch):
    monkeypatch.setattr(submission.time, "sleep", lambda s: None)
    page = _page("")
    page.goto.side_effect = RuntimeError("tab closed")
    result = confirm_submission(page, JOB_ROW, set(), label="Apply")
    assert result.status == "manual" and "NOT verified" in result.notes


def test_unconfirmed_submissions_use_the_daily_cap_and_the_company_cooldown(tmp_path):
    tracker = JobTracker(tmp_path / "t.db")

    def add(n: int, company: str) -> int:
        return tracker.upsert_discovered_job(
            platform="naukri", url=f"https://www.naukri.com/{n}", title=f"Role {n}", company=company, location="", description="",
        )[0]

    sent, ordinary = add(1, "Acme"), add(2, "Beta")
    tracker.update_status(sent, "manual", notes=submission.unverified("Naukri Apply").notes)
    tracker.update_status(ordinary, "manual", notes="Naukri Apply button not found")
    assert tracker.count_today_applications("naukri") == 1
    assert tracker.count_today_applications("naukri", statuses=("dry_run_ok",)) == 0
    assert tracker.was_company_applied_recently("Acme") and not tracker.was_company_applied_recently("Beta")


# --- Which CV goes out, one-click buttons, CAPTCHAs and the site's daily limit ---------------------
# Every page counts the requests that reach it, so "nothing was sent" is not only what a result says.

BOX = '<label>Resume <input type="file"></label>'
SHOW = "document.getElementById('name').textContent = this.files[0].name"
# A styled upload: the file box itself is hidden, and the form writes the name (or never does).
NAMED = f'<input type="file" name="resume" style="display:none" onchange="{SHOW}"><p id="name"></p>'
SILENT = '<input type="file" name="resume" style="display:none">'
COVER = '<label>Cover letter <input type="file"></label>'
PICTURE = '<img src="/captcha.png" width="90" height="30"><input name="captcha_text">'


def _radios(*names: str, checked: int = 0) -> str:
    return "".join(
        f'<div><input type="radio" name="cv" aria-label="{n}" {"checked" if i == checked else ""}><p>{n}</p></div>'
        for i, n in enumerate(names)
    )


def _opens(button: str, form: str, send: str) -> str:
    return (f"""<h1>AI Engineer</h1><p>Acme</p>{button.replace('>', ' onclick="show()">', 1)}
        <div id="m" role="dialog" aria-modal="true" style="display:none">{form}{send}</div>""")


FORM_SITES = {
    "internshala": (InternshalaAdapter, '<button id="easy_apply_button">Apply now</button>', '<button id="submit" onclick="send()">Submit</button>'),
    "indeed": (IndeedAdapter, '<button id="indeedApplyButton">Apply now</button>', '<button onclick="send()">Submit your application</button>'),
    "wellfound": (WellfoundAdapter, "<button>Apply</button>", '<button onclick="send()">Send application</button>'),
    "linkedin": (LinkedInAdapter, "<button>Easy Apply</button>", '<button onclick="send()">Submit application</button>'),
}
URLS = {**{name: site[1] for name, site in SITES.items()}, "linkedin": "https://www.linkedin.com/jobs/view/40000001/"}
SHOW_FORM = "document.getElementById('m').style.display = 'block'"


@pytest.fixture
def attempt(browser, monkeypatch, tmp_path):
    """One attempt on a page: (result, requests that sent something, the _cv_sent of each last check)."""
    monkeypatch.setattr("time.sleep", MagicMock())
    monkeypatch.setattr("jobpilot.platforms.linkedin.upload_through_chooser", MagicMock(side_effect=RuntimeError("no chooser")))
    context = browser.new_context()

    def go(site: str, body: str, *, live=True, refuse=(), after="<p>Your application has been submitted.</p>", show=SHOW_FORM):
        adapter = NaukriAdapter if site == "naukri" else FORM_SITES[site][0]
        monkeypatch.setattr(adapter, "_ensure_logged_in", lambda *a: None, raising=False)
        monkeypatch.setattr(adapter, "_is_logged_in", lambda *a: True, raising=False)
        page, sent, checks = context.new_page(), [], []
        page.set_default_timeout(3000)
        script = f"""<script>const AFTER = {json.dumps(after)}; function show() {{ {show} }}
            function send() {{ fetch('/sent', {{method: 'POST'}}); (document.getElementById('m') || document.getElementById('after')).innerHTML = AFTER; }}</script>"""

        def serve(route):
            if route.request.method == "POST":
                sent.append(route.request.url)
                return route.fulfill(body="ok")
            if route.request.resource_type != "document":
                return route.abort()
            return route.fulfill(content_type="text/html", body=f"<title>Job</title><body>{body}<div id=after></div>{script}</body>")

        page.route("**/*", serve)
        job = {"url": URLS[site], "title": "AI Engineer", "company": "Acme", "platform": site, "_cv_sent": "an old attempt"}

        def last_check():
            assert not sent, "asked after something was sent"
            checks.append(job.get("_cv_sent"))
            return list(refuse)

        if live:
            job["_before_submit"] = last_check
        cv = tmp_path / "resume.pdf"
        cv.write_bytes(b"%PDF-1.4")
        answers = SimpleNamespace(answers={}, profile={}, answer_question=lambda *a, **k: "Yes")
        try:
            result = adapter().apply(page, job, SimpleNamespace(cover_note="Hello"), answers, cv, live=live)
        except CaptchaOrBlockError as exc:
            result = exc
        page.evaluate("fetch('/flush').catch(() => 0)")  # any request made before this one was counted by now
        page.close()
        return result, len(sent), checks

    yield go
    context.close()


def _form(site: str, inside: str = "") -> str:
    return _opens(FORM_SITES[site][1], inside, FORM_SITES[site][2])


@pytest.mark.parametrize("site", FORM_SITES)
@pytest.mark.parametrize("inside", [BOX, NAMED, COVER + BOX])
def test_an_uploaded_cv_is_reported_as_uploaded(attempt, tmp_path, site, inside):
    result, sent, checks = attempt(site, _form(site, inside))
    assert (result.status, sent) == ("applied", 1), result.notes
    assert checks == [{"kind": "uploaded", "name": str(tmp_path / "resume.pdf")}]


@pytest.mark.parametrize("site", FORM_SITES)
def test_an_upload_the_form_does_not_show_stops(attempt, site):
    result, sent, checks = attempt(site, _form(site, SILENT))
    assert (result.status, sent, checks) == ("manual", 0, []), result.notes


@pytest.mark.parametrize("site", FORM_SITES)
@pytest.mark.parametrize("box", [
    '<input type="file" name="resume" webkitdirectory>',  # the browser refuses to put a file in it
    '<input type="file" name="resume" onchange="this.value = null">',  # the form throws the file out
    '<input type="file" name="resume" disabled>',  # a form does not send a disabled box
])
def test_an_optional_upload_that_fails_stops(attempt, site, box):
    # Before, the site's own CV went out and only the log said so.
    result, sent, checks = attempt(site, _form(site, box))
    assert (result.status, sent, checks) == ("manual", 0, []), result.notes


@pytest.mark.parametrize("site", ["internshala", "indeed", "wellfound"])
@pytest.mark.parametrize("inside, cv", [
    ("", {"kind": "site_profile", "name": ""}),
    (COVER, {"kind": "site_profile", "name": ""}),
    ("<p>Asha_2021_old.pdf</p>", {"kind": "site_profile", "name": "Asha_2021_old.pdf"}),
    ("<p>old resume.pdf</p>", {"kind": "site_profile", "name": "old resume.pdf"}),
    ("<p>resume.pdf</p>", {"kind": "stored", "name": "resume.pdf"}),
])
def test_without_a_file_box_the_check_learns_which_cv_the_site_uses(attempt, site, inside, cv):
    result, sent, checks = attempt(site, _form(site, inside), refuse=["another CV"])
    assert checks == [cv] and sent == 0 and result.notes == "Stopped before Submit: another CV"


@pytest.mark.parametrize("inside, cv", [
    ("", {"kind": "none", "name": ""}),
    (_radios("Asha_2021_old.pdf"), {"kind": "stored", "name": "Asha_2021_old.pdf"}),
    (_radios("old resume.pdf"), {"kind": "stored", "name": "old resume.pdf"}),
    (_radios("resume.pdf"), {"kind": "stored", "name": "resume.pdf"}),
    (_radios("Asha_2021_old.pdf", "resume.pdf"), {"kind": "stored", "name": "resume.pdf"}),  # it is selected first
])
def test_linkedin_reports_the_stored_cv(attempt, inside, cv):
    result, sent, checks = attempt("linkedin", _form("linkedin", inside), refuse=["another CV"])
    assert checks == [cv] and sent == 0


def test_linkedin_never_falls_back_to_an_older_cv_when_its_upload_fails(attempt):
    inside = _radios("Asha_2021_old.pdf") + "<button type=button>Upload resume</button>"
    result, sent, checks = attempt("linkedin", _form("linkedin", inside))
    assert (result.status, sent, checks) == ("manual", 0, []) and "another stored CV" in result.notes


def test_naukri_quick_apply_says_that_the_profile_cv_goes_out(attempt):
    result, sent, checks = attempt("naukri", '<h1>AI Engineer</h1><button id="apply-button" onclick="send()">Apply</button>')
    assert (result.status, sent, checks) == ("applied", 1, [{"kind": "site_profile", "name": ""}])


def _page_for(site: str, inside: str = "") -> str:
    return _form(site, inside) if site in FORM_SITES else f'<h1>AI Engineer</h1>{inside}<button id="apply-button" onclick="send()">Apply</button>'


ALL_SITES = [*FORM_SITES, "naukri"]


@pytest.mark.parametrize("site", ALL_SITES)
def test_a_dry_run_sends_nothing(attempt, site):
    result, sent, _ = attempt(site, _page_for(site), live=False)
    assert (result.status, sent) == ("dry_run_ok", 0), result.notes


@pytest.mark.parametrize("site", FORM_SITES)
@pytest.mark.parametrize("live", [True, False])
def test_an_apply_button_that_sends_a_filled_form_is_not_clicked_to_open_one(attempt, site, live):
    button = FORM_SITES[site][1].replace(">", ' onclick="send()">', 1)
    body = f'<h1>AI Engineer</h1><form onsubmit="return false"><input type="email" value="asha@example.com">{button}</form>'
    result, sent, checks = attempt(site, body, live=live)
    assert (sent, checks) == (0, [])
    assert result.status == ("manual" if live or site in ("wellfound", "linkedin") else "dry_run_ok")


@pytest.mark.parametrize("site", ["linkedin", "indeed"])
def test_a_next_button_that_sends_is_not_clicked(attempt, site):
    body = _opens(FORM_SITES[site][1], "<input value=x>", '<button onclick="send()">Confirm and continue / Next</button>')
    result, sent, checks = attempt(site, body.replace("continue", "Continue"))
    assert (result.status, result.handoff, sent, checks) == ("manual", False, 0, [])


@pytest.mark.parametrize("site", ALL_SITES)
def test_nothing_is_sent_while_a_captcha_shows(attempt, site):
    result, sent, checks = attempt(site, _page_for(site, PICTURE))
    assert isinstance(result, CaptchaOrBlockError) and (sent, checks) == (0, [])


LIMITS = [
    "You've reached today's Easy Apply limit. Great effort applying today.",
    "You have exceeded the daily limit of job applications",
    "Your daily apply quota has been exhausted",
    "Too many applications. Please come back later",
]


@pytest.mark.parametrize("site", ALL_SITES)
@pytest.mark.parametrize("said", LIMITS)
def test_a_limit_shown_before_the_click_stops_the_site_for_the_day(attempt, site, said):
    if site in FORM_SITES:  # it comes up in place of the form
        show = f"document.getElementById('after').innerHTML = {json.dumps(f'<p>{said}</p>')}"
        result, sent, checks = attempt(site, _form(site), show=show)
    else:
        result, sent, checks = attempt(site, _page_for(site, f"<p>{said}</p>"))
    assert (result.status, result.handoff, sent, checks) == ("manual", False, 0, [])
    assert not result.notes.startswith("NOT verified") and _site_warning({}, result)


@pytest.mark.parametrize("site", ALL_SITES)
def test_a_limit_shown_after_the_click_stops_the_site_and_is_not_sent_again(attempt, site):
    result, sent, checks = attempt(site, _page_for(site), after=f"<p>{LIMITS[0]}</p>")
    assert (result.status, result.handoff, sent, len(checks)) == ("manual", False, 1, 1)
    assert result.notes.startswith("NOT verified") and _site_warning({}, result)


@pytest.mark.parametrize("text", [
    "You have reached the limit of your current role? Apply today",
    "Handle rate limits and too many requests errors",
    "You have consistently exceeded your sales quota",
    "Design an API with a daily limit for each user",
    "Reach out to us today, there is no limit to what you can build",
])
def test_words_of_a_job_description_are_no_limit(text):
    assert limit_message(_page(text)) == ""
