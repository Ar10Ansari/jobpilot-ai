"""Naukri: the recruiter chat, the 'Applied' badge, company links, discovery, and the stored CV.

The chat runs in a headless browser on stand-in pages. They are invented for these tests, not
captures: the real chat's markup has never been seen, so passing here does not prove it there.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

import jobpilot.platforms.naukri as naukri
import jobpilot.platforms.submission as submission
import jobpilot.profile_optimizer as optimizer
from jobpilot.forms import ManualRequiredError
from jobpilot.platforms.base import ApplyResult, DiscoveryBudget
from jobpilot.platforms.naukri import NaukriAdapter, build_naukri_search_url

URL = "https://www.naukri.com/job-listings-ai-engineer-acme-1"
CV_NOTE = "CV sent: the one on your Naukri profile"


# ---------- the chat ----------

RADIO = """<div class="opts"><div class="ssrc__radio-btn-container"><input type="radio" name="r" id="Yes" value="Yes">
<label class="ssrc__label" for="Yes">Yes</label><input type="radio" name="r" id="No" value="No">
<label class="ssrc__label" for="No">No</label></div></div>"""
CHIPS = """<div class="opts chipsContainer"><div class="chatbot_Chip chipItem" onclick="answer('Yes')"><span>Yes</span></div>
<div class="chatbot_Chip chipItem" onclick="answer('No')"><span>No</span></div>
<div class="chatbot_Chip chipItem" onclick="answer('SKIPPED')"><span>Skip this question</span></div></div>"""
BOX = '<div class="textArea" contenteditable="true" oninput="live()" data-placeholder="Type here"></div>'
INPUT = '<input type="text" oninput="live()">'

# A chat that takes an answer only through a Send that key strokes switched on.
CHAT_JS = """
const steps = STEPS, sent = [];
let at = -1;
const $ = s => document.querySelector(s);
const say = text => { const li = document.createElement('li'); li.className = 'botItem';
  li.innerHTML = '<div class="botMsg"></div>'; li.firstChild.textContent = text; $('#chat').append(li); };
function live() { const b = $('#foot [contenteditable], #foot input'); $('.send').classList.toggle('disabled', !(b.innerText || b.value || '').trim()); }
function next() {
  at += 1;
  const step = steps[at];
  $('#foot').innerHTML = '';
  $('.send').classList.toggle('disabled', true);
  if (!step) { document.querySelector('.chatbot_Drawer').remove(); return; }
  if (step.done) fetch('/done');
  say(step.q);
  if (step.body) setTimeout(() => { $('#foot').innerHTML = step.body; }, step.late || 0);
  if (step.add) setTimeout(() => $('#foot').insertAdjacentHTML('afterbegin', step.add), 700);
  if (step.then) setTimeout(next, 600);
}
function answer(text) { sent.push(text); fetch('/answer?' + encodeURIComponent(text)); next(); }
function save() {
  if ($('.send').classList.contains('disabled')) return;
  const b = $('#foot [contenteditable], #foot input[type=text]'), r = $('#foot input:checked');
  if (window.STUCK) { fetch('/answer?stuck'); return; }
  answer(b ? (b.innerText || b.value) : r.value);
}
document.addEventListener('change', e => { if (e.target.type === 'radio') $('.send').classList.remove('disabled'); });
"""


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
            pytest.skip("no Chromium-based browser to run the stand-in pages in")
        yield found
        found.close()


@pytest.fixture
def chat(browser, monkeypatch):
    """Apply to a job whose Apply button opens a chat; returns (result, answers the site received)."""
    from urllib.parse import unquote

    monkeypatch.setattr(submission, "_POLL_SECONDS", 0.05)
    monkeypatch.setattr(NaukriAdapter, "_ensure_logged_in", lambda *a: None)
    context = browser.new_context()
    page = context.new_page()
    page.set_default_timeout(4000)

    def go(steps, reply="Yes", stuck=False, job=None):
        got, state, asked = [], {"done": False}, []

        def serve(route):
            url = route.request.url
            if "/answer?" in url:
                got.append(unquote(url.split("?", 1)[1]))
                return route.fulfill(body="ok")
            if url.endswith("/done"):
                state["done"] = True
                return route.fulfill(body="ok")
            if route.request.resource_type != "document":
                return route.abort()
            if state["done"]:
                return route.fulfill(content_type="text/html", body='<h1>AI Engineer</h1><span id="already-applied">Applied</span>')
            script = CHAT_JS.replace("STEPS", json.dumps(steps)) + ("window.STUCK = true;" if stuck else "")
            return route.fulfill(content_type="text/html", body=f"""<title>Job</title><h1>AI Engineer</h1>
                <button id="apply-button" onclick="document.querySelector('.chatbot_Drawer').style.display='block'; next()">Apply</button>
                <div class="chatbot_Drawer" style="display:none"><ul id="chat"></ul><div id="foot"></div>
                <div class="sendMsgbtn_container"><div class="send disabled"><div class="sendMsg" onclick="save()">Save</div></div></div></div>
                <script>{script}</script>""")

        page.route("**/*", serve)

        def answer_question(question, options=None, job_context=None, **kwargs):
            asked.append((question, options))
            value = reply(question) if callable(reply) else reply
            if value is None:
                raise ManualRequiredError(question, "No saved answer")
            return value

        row = {"id": 1, "url": URL, "title": "AI Engineer", "company": "Acme", "platform": "naukri", **(job or {})}
        answers = SimpleNamespace(answers={}, profile={}, answer_question=answer_question)
        result = NaukriAdapter().apply(page, row, SimpleNamespace(cover_note=""), answers, None, live=True)
        return result, got, asked

    yield go
    context.close()


DONE = {"q": "Thank you for your responses.", "done": True}


@pytest.mark.parametrize("body, reply", [(RADIO, "Yes"), (CHIPS, "Yes"), (BOX, "https://example.com/demo"), (INPUT, "2")])
def test_each_kind_of_answer_is_given_and_the_application_confirmed(chat, body, reply):
    result, got, asked = chat([{"q": "Question one?", "body": body}, DONE], reply)
    assert got == [reply]
    assert result.status == "applied" and CV_NOTE in result.notes
    if body == CHIPS:
        assert asked == [("Question one?", ["Yes", "No"])]  # skipping is not offered as an answer


def test_a_box_that_comes_late_is_waited_for(chat):
    result, got, _ = chat([{"q": "Years of Git?", "body": BOX, "late": 1800}, DONE], "1")
    assert got == ["1"] and result.status == "applied"


def test_options_that_come_after_the_box_are_not_typed_over(chat):
    result, got, asked = chat([{"q": "Relocate?", "body": BOX, "add": CHIPS}, DONE])
    assert asked[0][1] == ["Yes", "No"] and got == ["Yes"] and result.status == "applied"


def test_greeting_is_not_answered_and_several_questions_are(chat):
    steps = [
        {"q": "Hi Asha, thank you for showing interest. Kindly answer all the recruiter's questions.", "body": BOX, "then": True},
        {"q": "Relocate?", "body": RADIO},
        {"q": "Demo link", "body": BOX},
        DONE,
    ]
    result, got, asked = chat(steps, lambda q: "Yes" if q == "Relocate?" else "https://example.com/x")
    assert [q for q, _ in asked] == ["Relocate?", "Demo link"]
    assert got == ["Yes", "https://example.com/x"] and result.status == "applied"


def test_no_box_stops_with_the_question_in_the_notes(chat):
    result, got, _ = chat([{"q": "Upload <b>your</b> portfolio"}])
    # Not a missing question: with one, the job would be queued again and the question asked again.
    assert (result.status, result.missing_question, result.handoff, got) == ("manual", "", False, [])
    assert result.notes.startswith("Naukri chat: no answer box found for: Upload")


def test_day_month_year_boxes_are_not_filled_with_one_answer(chat):
    result, got, _ = chat([{"q": "Date of birth?", "body": INPUT * 3}])
    assert "no answer box found" in result.notes and got == []


def test_an_unreadable_question_stops_and_asks_nothing(chat):
    result, got, asked = chat([{"q": "", "body": BOX}])
    assert result.status == "manual" and result.handoff is False and "could not be read" in result.notes
    assert asked == [] and got == []


def test_a_question_without_a_saved_answer_goes_to_the_user(chat):
    result, got, _ = chat([{"q": "Notice period?", "body": BOX}], lambda q: None)
    assert (result.status, result.missing_question, got) == ("manual", "Notice period?", [])


def test_an_answer_outside_the_options_clicks_nothing(chat):
    result, got, _ = chat([{"q": "Relocate?", "body": CHIPS}], "Maybe")
    assert result.status == "manual" and result.missing_question == "Relocate?" and got == []


def test_an_answer_the_box_cuts_short_is_not_sent(chat):
    short = '<input type="text" maxlength="5" oninput="live()">'
    result, got, _ = chat([{"q": "Demo link?", "body": short}], "https://example.com")
    assert "did not appear in the box" in result.notes and got == []
    assert result.missing_question == "" and "Demo link?" in result.notes


def test_an_inactive_send_button_is_not_a_missing_question(chat):
    dead = '<input type="text">'  # typing in it never switches Send on
    result, got, _ = chat([{"q": "Years of Git?", "body": dead}], "1")
    assert "no active Send button" in result.notes and (result.missing_question, got) == ("", [])


def test_an_empty_answer_is_a_missing_question(chat):
    result, got, _ = chat([{"q": "Demo link?", "body": BOX}], " ")
    assert (result.missing_question, got) == ("Demo link?", [])


@pytest.mark.parametrize("error", ["browse did not answer: timed out", "Tab 5 isn't a browse tab"])
@pytest.mark.parametrize("where", ["_chat_opened", "_await_chat_prompt"])
def test_an_error_right_after_the_apply_click_is_not_verified(chat, monkeypatch, error, where):
    monkeypatch.setattr(NaukriAdapter, where, MagicMock(side_effect=RuntimeError(error)))
    result, _, _ = chat([{"q": "Relocate?", "body": RADIO}])
    assert result.status == "manual" and result.notes.startswith("NOT verified") and CV_NOTE in result.notes
    assert result.handoff is False and result.tab_lost is False


def test_an_error_while_a_question_is_open_is_an_ordinary_one(chat, monkeypatch):
    lost = MagicMock(side_effect=RuntimeError("Tab 5 isn't a browse tab"))
    monkeypatch.setattr(NaukriAdapter, "_type_answer", lost)
    with pytest.raises(RuntimeError):  # Naukri still waits for the answer, so nothing was sent
        chat([{"q": "Years of Git?", "body": BOX}])


def test_the_last_check_comes_before_the_first_apply_click(chat):
    stop = {"_before_submit": lambda: ["CV is out of date"]}
    result, got, asked = chat([{"q": "Relocate?", "body": RADIO}, DONE], job=stop)
    assert (result.status, result.handoff, result.notes) == ("manual", False, "Stopped before Submit: CV is out of date")
    assert got == [] and asked == []
    assert chat([{"q": "Relocate?", "body": RADIO}, DONE], job={"_before_submit": lambda: []})[0].status == "applied"


@pytest.mark.parametrize("body, reply", [(RADIO, "Yes"), (CHIPS, "Yes"), (BOX, "1")])
def test_no_chat_answer_is_sent_while_a_captcha_shows(chat, body, reply):
    picture = '<img src="/captcha.png" width="90" height="30">'
    result, got, _ = chat([{"q": "Question one?", "body": body + picture}, DONE], reply)
    assert got == [] and result.notes.startswith("NOT verified") and "safety check" in result.notes


def test_no_next_question_after_an_answer_may_mean_it_was_sent(chat):
    result, got, _ = chat([{"q": "Years of Git?", "body": BOX}], "1", stuck=True)
    assert got == ["stuck"]  # sent once, never again
    assert result.status == "manual" and result.notes.startswith("NOT verified") and result.handoff is False


def test_a_chat_that_closes_without_confirmation_is_not_applied(chat):
    result, _, _ = chat([{"q": "Relocate?", "body": RADIO}])
    assert result.status == "manual" and result.notes.startswith("NOT verified")


def test_a_block_page_in_the_chat_stops_at_once(chat):
    result, got, _ = chat([{"q": "Relocate?", "body": RADIO}, {"q": "Verify you are human", "body": BOX}])
    assert got == ["Yes"] and result.notes.startswith("NOT verified") and result.handoff is False


# ---------- the 'Applied' badge and the company link ----------

LINK = "https://careers.example.com/apply/12"


def _page(visible: str) -> MagicMock:
    page = MagicMock(url=URL)

    def locator(sel):
        on = visible in sel
        el = MagicMock(count=lambda: int(on), is_visible=lambda **k: on, inner_text=lambda **k: "AI Engineer")
        return MagicMock(first=el, count=lambda: int(on))

    page.locator.side_effect = locator
    return page


def _apply(job, visible="#already-applied", external=None):
    row = {"url": URL, "title": "AI Engineer", "company": "Acme", **job}
    page = _page(visible)
    with patch.object(naukri.time, "sleep"), patch.object(naukri, "check_page_safety"), \
         patch.object(naukri, "apply_on_external_site", return_value=external or ApplyResult("manual", "stopped")) as ext:
        return NaukriAdapter().apply(page, row, MagicMock(), MagicMock(), None, live=True), ext, row


@pytest.mark.parametrize("job", [{}, {"attempts": 0, "notes": "Queued: score=80"}, {"attempts": 1, "apply_type": "platform"}])
def test_badge_counts_when_nothing_of_ours_could_have_caused_it(job):
    result, ext, _ = _apply(job)
    assert (result.status, result.notes) == ("skipped", "Already applied on Naukri") and not ext.called


@pytest.mark.parametrize("job", [
    {"attempts": 2},
    {"attempts": 1, "notes": "Auto-requeued: 'Date of birth?' now resolves from profile/answers"},
    {"attempts": 1, "notes": "Answered 'CTC?' via dashboard; re-queued"},
    {"attempts": 1, "first_failure": "AI browser agent error: timeout"},
])
def test_badge_after_an_earlier_attempt_is_yours_to_check(job):
    result, ext, _ = _apply(job)
    assert result.status == "manual" and result.notes.startswith("NOT verified") and result.handoff is False
    assert not ext.called


@pytest.mark.parametrize("job", [
    {"company_url": LINK, "attempts": 3, "notes": "Auto-requeued: answer now resolves"},
    {"first_failure": f"External site Submit button not found ({LINK})", "notes": "Auto-requeued: x"},
])
def test_badge_with_a_known_company_link_continues_there(job):
    result, ext, row = _apply(job)
    assert ext.call_args.args[1].get_attribute("href") == LINK
    assert result.company_url == LINK and row["apply_type"] == "external"


@pytest.mark.parametrize("visible", ["#already-applied", "#company-site-button", "#apply-button"])
@pytest.mark.parametrize("field, text", [
    ("notes", "Auto-retry (was: External form submitted (confirmation text not detected))"),
    ("first_failure", "NOT verified: Submit was clicked but no confirmation was seen."),
])
def test_a_job_that_may_have_been_sent_is_never_sent_again(visible, field, text):
    result, ext, _ = _apply({"company_url": LINK, field: text}, visible)
    assert result.status == "manual" and result.notes.startswith("NOT verified") and result.handoff is False
    assert result.company_url == LINK and not ext.called


@pytest.mark.parametrize("external, expected", [
    (ApplyResult("manual", "needs your date of birth", "Date of birth?", company_url=LINK), LINK),
    (ApplyResult("manual", f"External site requires login/account creation: {LINK}"), LINK),
    (ApplyResult("manual", "External site error: x"), ""),
])
def test_the_company_link_is_kept_whatever_stopped_the_form(external, expected):
    result, _, row = _apply({}, "#company-site-button", external)
    assert result.company_url == expected and row.get("company_url", "") == expected
    assert row["apply_type"] == "external"


def test_a_second_try_in_the_same_run_knows_the_button_was_clicked():
    _, _, row = _apply({}, "#company-site-button", ApplyResult("manual", "x", "Date of birth?", company_url=LINK))
    _, ext, _ = _apply(row)
    assert ext.called  # not "Already applied"


# ---------- discovery ----------

def test_remote_is_a_filter_and_not_a_place():
    url = build_naukri_search_url("AI Engineer", "Remote", page_num=2)
    assert "wfhType=2" in url and "in-remote" not in url and "l=Remote" not in url and "pageNo=2" in url
    assert "wfhType" not in build_naukri_search_url("AI Engineer", "India")


def _discover(monkeypatch, cards, roles, locations, budget, pages=3, known=()):
    """cards(search_url) -> titles. Returns (postings, searches opened, jobs opened)."""
    monkeypatch.setattr(naukri.time, "sleep", lambda s: None)
    monkeypatch.setattr(naukri, "check_page_safety", lambda *a: None)
    searches, opened, now = [], [], {"url": ""}

    def goto(url, **kwargs):
        now["url"] = url
        (opened if "job-listings-" in url else searches).append(url)

    def locator(sel):
        url = now["url"]
        if "a.title" in sel:
            titles = cards(url)
            links = [f"https://www.naukri.com/job-listings-{t}".replace(" ", "-") for t in titles]
            els = [MagicMock(inner_text=lambda t=t: t, get_attribute=lambda name, h=h: h) for t, h in zip(titles, links)]
            return MagicMock(count=lambda: len(els), nth=lambda i: els[i])
        text = url.rsplit("job-listings-", 1)[-1].replace("-", " ") if "h1" in sel else ""
        return MagicMock(first=MagicMock(count=lambda: int(bool(text)), inner_text=lambda **k: text))

    page = MagicMock(goto=goto, locator=locator)
    config = {"search": {"max_pages_per_query": pages}, "_discovery_budget": budget, "_known_url_hashes": set(known)}
    return NaukriAdapter().discover(page, roles, locations, 10, config), searches, opened


def _budget(target=10):
    return DiscoveryBudget(target, passes=lambda title, description=None, **k: "AI" in title)


def test_page_one_of_every_role_comes_first_and_worldwide_is_not_searched(monkeypatch):
    _, searches, _ = _discover(monkeypatch, lambda u: ["AI " + u[-40:]], ["AI Engineer", "Prompt Engineer"], ["India", "Worldwide"], _budget(50), pages=2)
    assert [("prompt" in u, "pageNo=2" in u) for u in searches] == [(False, False), (True, False), (False, True), (True, True)]
    assert not any("worldwide" in u.lower() for u in searches)


def test_unfitting_cards_are_not_opened_and_end_that_search(monkeypatch):
    def cards(url):
        return ["Tele Caller", "Drone Pilot"] if "video" in url else ["AI Tester"]

    posts, searches, opened = _discover(monkeypatch, cards, ["AI Video Creator", "AI Engineer"], ["India"], _budget())
    assert [p.title for p in posts] == ["AI Tester"] and len(opened) == 1
    assert sum("video" in u for u in searches) == 1


def test_a_page_of_known_fitting_jobs_does_not_end_the_search(monkeypatch):
    from jobpilot.tracker import compute_url_hash

    known = [compute_url_hash("https://www.naukri.com/job-listings-AI-One")]
    cards = lambda u: ["AI Two"] if "pageNo=2" in u else ["AI One"]
    posts, _, _ = _discover(monkeypatch, cards, ["AI Engineer"], ["India"], _budget(), pages=2, known=known)
    assert [p.title for p in posts] == ["AI Two"]


def test_only_fitting_jobs_use_up_the_target(monkeypatch):
    budget = DiscoveryBudget(1, max_opened=9, passes=lambda title, description=None, **k: description is None or "good" in title)
    posts, _, opened = _discover(monkeypatch, lambda u: ["AI bad", "AI good", "AI later"], ["AI Engineer"], ["India"], budget, pages=1)
    assert [p.title for p in posts] == ["AI bad", "AI good"] and len(opened) == 2
    assert (budget.opened, budget.good) == (2, 1)


def test_years_in_the_address_do_not_use_up_the_target(monkeypatch):
    budget = _budget(1)
    titles = ["AI One 3 to 8 years 251100000001", "AI Two 0 to 1 years 251100000002", "AI Three"]
    posts, _, opened = _discover(monkeypatch, lambda u: titles, ["AI Engineer"], ["India"], budget, pages=1)
    assert len(posts) == len(opened) == 2  # the first is still passed on, so that its skip is saved
    assert (budget.opened, budget.good) == (2, 1)


@pytest.mark.parametrize("lost_on", ["goto", "read"])
def test_a_lost_tab_ends_the_search(monkeypatch, lost_on):
    tried = []

    def read(self, page, job_url, *a):
        tried.append(job_url)
        if lost_on == "goto":
            raise RuntimeError("Tab 3 isn't a browse tab")
        page = MagicMock()
        page.locator.side_effect = RuntimeError("Tab 3 isn't a browse tab")
        return self._first_text(page, ["h1"])

    monkeypatch.setattr(NaukriAdapter, "_read_posting", read)
    with pytest.raises(RuntimeError):
        _discover(monkeypatch, lambda u: ["AI One", "AI Two"], ["AI Engineer"], ["India"], _budget())
    assert len(tried) == 1


# ---------- the CV stored on the profile ----------

@pytest.fixture
def cv(tmp_path, monkeypatch):
    """A resume and a fake Naukri; refresh(...) returns (result, the path handed to the site)."""
    (tmp_path / "data").mkdir()
    resume = tmp_path / "data" / "resume.pdf"
    resume.write_bytes(b"%PDF one")
    config = {"_project_root": str(tmp_path), "platforms": {"naukri": {}}}
    session = MagicMock()
    monkeypatch.setattr(optimizer, "ChromeCDPSession", MagicMock(return_value=session))

    def refresh(**kwargs):
        handed = []

        def fake(self, page, path):
            handed.append(path)
            return True, "Naukri profile refreshed: " + ("re-uploaded resume.pdf" if path else "saved headline tweak")

        monkeypatch.setattr(NaukriAdapter, "refresh_profile", fake)
        return optimizer.maybe_run_weekly_naukri_refresh(config, **kwargs), handed

    return SimpleNamespace(config=config, resume=resume, refresh=refresh, state=tmp_path / "data" / "naukri_refresh_state.json")


def test_changed_cv_is_reported_but_not_uploaded_by_default(cv):
    optimizer._record_naukri_upload(cv.config, optimizer._file_sha256(cv.resume))
    assert optimizer.naukri_cv_status(cv.config)["changed"] is False
    cv.resume.write_bytes(b"%PDF two")
    result, handed = cv.refresh()
    assert result["cv"]["changed"] is True and "has changed" in result["cv"]["message"]
    assert handed == [None]
    assert optimizer.naukri_cv_status(cv.config)["changed"] is True  # still the old one there


def test_changed_cv_is_uploaded_with_the_flag_on_a_live_run_only(cv):
    cv.config["platforms"]["naukri"]["replace_cv_when_changed"] = True
    assert cv.refresh(dry_run=True)[1] == []
    assert cv.refresh(dry_run=True, force=True)[1] == [None]
    cv.state.unlink()
    result, handed = cv.refresh()
    assert handed == [cv.resume] and result["cv"]["changed"] is False
    saved = json.loads(cv.state.read_text(encoding="utf-8"))
    assert saved["resume_sha256"] == optimizer._file_sha256(cv.resume) and saved["last_refreshed_at"]


def test_with_the_flag_a_changed_cv_does_not_wait_for_the_week(cv):
    from datetime import datetime, timedelta

    cv.config["platforms"]["naukri"]["replace_cv_when_changed"] = True
    two_days_ago = (datetime.now().astimezone() - timedelta(days=2)).isoformat()
    cv.state.write_text(json.dumps({"last_refreshed_at": two_days_ago, "resume_sha256": "old"}), encoding="utf-8")
    assert cv.refresh()[1] == [cv.resume]
    assert cv.refresh()[1] == []  # current now: back to weekly


def test_a_refresh_state_from_before_says_not_known(cv):
    cv.state.write_text(json.dumps({"last_refreshed_at": "2026-12-07T10:00:00+05:30"}), encoding="utf-8")
    assert optimizer.naukri_cv_status(cv.config)["changed"] is None


@pytest.mark.parametrize("unattended, sent", [(True, False), (False, True)])
def test_an_unattended_profile_sync_leaves_the_cv_alone(cv, monkeypatch, unattended, sent):
    monkeypatch.setattr(optimizer, "load_profile", lambda p: {})
    report = MagicMock(**{"recommended_copy.model_dump.return_value": {}})
    monkeypatch.setattr(optimizer, "audit_and_generate_profile_copy", lambda **k: report)
    monkeypatch.setattr(optimizer, "print_before_after_diff", lambda *a: None)
    monkeypatch.setattr(optimizer, "load_answers", lambda *a: {})
    monkeypatch.setattr(NaukriAdapter, "read_profile", lambda *a: {})
    fields = []

    def fill(self, page, copy, fields=None, **kwargs):
        seen.extend(fields)
        return True, f"Updated: {fields}; Manual/Failed: []"

    seen = fields
    monkeypatch.setattr(NaukriAdapter, "fill_profile", fill)
    optimizer.optimize_and_fill_profiles(cv.config, auto_confirm=True, platforms=["naukri"], unattended=unattended)
    assert "headline" in seen and ("resume" in seen) is sent
    assert (optimizer.naukri_cv_status(cv.config)["changed"] is False) is sent
