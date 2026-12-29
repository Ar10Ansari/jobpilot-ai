"""What the adapters read from a site is what is saved, and unread questions stop the application.

The pages in this file are invented for the tests: they are not captures of the real sites. They
carry the controls and the text layout the adapters look for.
"""

from __future__ import annotations

import re
from types import SimpleNamespace
from unittest.mock import MagicMock
from urllib.parse import parse_qs, urlsplit

import pytest

import jobpilot.platforms.internshala as internshala
from jobpilot.browse_bridge import BrowseError
from jobpilot.forms import FormAnswerer
from jobpilot.platforms.base import DiscoveryBudget
from jobpilot.platforms.indeed import IndeedAdapter
from jobpilot.platforms.internshala import (
    _EMPTY_REQUIRED_JS,
    InternshalaAdapter,
    _question_text,
    box_question,
    stopped_before_submit,
    submit_and_confirm,
)
from jobpilot.platforms.linkedin import (
    PAST_MONTH,
    PAST_WEEK,
    LinkedInAdapter,
    _card_fields,
    _is_label,
    build_linkedin_search_url,
)
from jobpilot.platforms.wellfound import (
    WellfoundAdapter,
    _open_to_india,
    _read_job_places,
    build_wellfound_search_url,
)
from jobpilot.safety import CaptchaOrBlockError
from jobpilot.tracker import compute_url_hash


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


_TWO_FRAMES_JS = "() => new Promise(done => requestAnimationFrame(() => requestAnimationFrame(() => done(1))))"


@pytest.fixture
def site(browser, monkeypatch):
    """A page on which `serve(url)` gives the body of every document; `visited` lists the addresses."""
    for adapter in (LinkedInAdapter, WellfoundAdapter):
        monkeypatch.setattr(adapter, "_ensure_logged_in", lambda *a: None)
    for adapter in (InternshalaAdapter, IndeedAdapter):
        monkeypatch.setattr(adapter, "_is_logged_in", lambda *a: True)
    context = browser.new_context(viewport={"width": 1000, "height": 700})
    page = context.new_page()
    page.set_default_timeout(3000)
    # Each pause lasts until the page has drawn two frames. A browser sends the scroll event before it
    # draws, so a page that adds cards on scroll has added them, however busy the computer is.
    monkeypatch.setattr("time.sleep", lambda _s: page.evaluate(_TWO_FRAMES_JS))
    visited: list[str] = []

    def start(serve):
        def route(r):
            if r.request.resource_type != "document":
                return r.abort()
            visited.append(r.request.url)
            return r.fulfill(content_type="text/html; charset=utf-8", body=f"<title>Page</title><body>{serve(r.request.url)}</body>")

        page.route("**/*", route)
        return page, visited

    yield start
    context.close()


def _query(url: str) -> dict[str, str]:
    return {k: v[0] for k, v in parse_qs(urlsplit(url).query).items()}


# --- LinkedIn: search address ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("location", "place", "geo", "remote"),
    [
        ("India", "India", "102713980", None),
        ("Remote", "India", "102713980", "2"),
        ("Worldwide", "Worldwide", "92000000", "2"),
        ("United States", "United States", "103644278", None),
        ("Nagpur", "Nagpur", None, None),
    ],
)
def test_linkedin_remote_is_a_filter_not_a_place(location, place, geo, remote):
    query = _query(build_linkedin_search_url("AI Engineer", location))
    assert (query["location"], query.get("geoId"), query.get("f_WT")) == (place, geo, remote)
    assert query["f_TPR"] == PAST_WEEK and query["sortBy"] == "DD"


# --- LinkedIn: labels ------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    ["3 weeks ago", "Posted 3 weeks ago", "Reposted 1 day ago", "Easy Apply", "Viewed", "Saved", "Promoted", "\u00b7", "",
     "Be an early applicant", "How AI search works", "33 school alumni work here", "Over 100 applicants", "Applied 2 days ago"],
)
def test_linkedin_status_lines_are_labels(text):
    assert _is_label(text)


@pytest.mark.parametrize("text", ["Applied AI Engineer", "AI Engineer", "Sample School", "Save the Children", "3D AI Artist", "\u0907\u0902\u091c\u0940\u0928\u093f\u092f\u0930"])
def test_linkedin_real_names_are_not_labels(text):
    assert not _is_label(text)


def test_linkedin_card_fields_leave_status_lines_out():
    lines = ["Selected, AI Artist", "Viewed", "AI Artist", "AI Artist with verification", "Acme", "Nagpur (On-site)", "1 week ago"]
    assert _card_fields(lines) == ("AI Artist", "Acme", "Nagpur (On-site)")


LIST_NOISE = "Filters\nPosted 3 weeks ago\n3 weeks ago\nAI Video Creator \u00b7 Video & Advertising\n"


def test_linkedin_details_come_from_the_line_with_the_age_not_from_the_list():
    page = LinkedInAdapter()
    page._first_text = lambda *a: (  # type: ignore[method-assign]
        LIST_NOISE + "Acme\nAI Visualizer\nNagpur, India \u00b7 2 weeks ago \u00b7 45 applicants\nAbout the job\nDraw things.\nBeta \u00b7 1 day ago"
    )
    assert page._extract_sdui_details(MagicMock())[:3] == ("AI Visualizer", "Acme", "Nagpur, India")
    page._first_text = lambda *a: LIST_NOISE + "About the job\nDraw things."  # type: ignore[method-assign]
    assert page._extract_sdui_details(MagicMock()) == ("", "", "", "Draw things.")


# --- LinkedIn: results page ------------------------------------------------------------------


def _linkedin_page(jobs: list[dict], shown_place: str = "India", batch: int = 10) -> str:
    """A results page that draws `batch` cards, and more each time its list is scrolled to the end."""
    import json

    return f"""
    <input id="jobs-search-box-location-id" value="{shown_place}">
    <div id="list" style="height:300px;overflow-y:auto"></div><main><div class="jobs-search__job-details" id="pane"></div></main>
    <script>
      const jobs = {json.dumps(jobs)}; let drawn = 0; const list = document.getElementById('list');
      function draw() {{
        for (const j of jobs.slice(drawn, drawn + {batch})) {{
          const d = document.createElement('div'); d.className = 'job-card-container'; d.dataset.jobId = j.id;
          d.style.height = '60px'; d.innerText = j.card;
          d.onclick = () => {{ document.getElementById('pane').innerText = j.pane; }};
          list.appendChild(d);
        }}
        drawn += {batch};
      }}
      draw();
      list.addEventListener('scroll', () => {{ if (list.scrollTop + list.clientHeight >= list.scrollHeight - 5) draw(); }});
    </script>"""


def _job(n: int, title: str = "", card: str = "", pane: str = "") -> dict:
    title = title or f"AI Engineer {n}"
    return {
        "id": str(40000000 + n),
        "card": card or f"{title}\nAcme {n}\nNagpur, India\nEasy Apply",
        "pane": pane or f"Acme {n}\n{title}\nNagpur, India \u00b7 2 days ago \u00b7 5 applicants\nAbout the job\nBuild agents.",
    }


def _linkedin_config(**search) -> dict:
    return {"platforms": {"linkedin": {"easy_apply_only": False}}, "search": {"max_pages_per_query": 1, **search}}


def test_linkedin_reads_past_known_and_unwanted_cards(site):
    jobs = [_job(n) for n in range(25)]
    jobs[12] = _job(12, title="Data Analyst")
    config = _linkedin_config(exclude_title_terms=["data analyst"])
    config["_known_url_hashes"] = {compute_url_hash(f"https://www.linkedin.com/jobs/view/{40000000 + n}/") for n in range(12)}
    page, visited = site(lambda url: _linkedin_page(jobs))
    posts = LinkedInAdapter().discover(page, ["AI Engineer"], ["India"], 10, config)
    assert [p.title for p in posts] == [f"AI Engineer {n}" for n in range(13, 23)]
    assert len(visited) == 1, "25 results in the past week need no wider search"
    assert (posts[0].company, posts[0].location, posts[0].description) == ("Acme 13", "Nagpur, India", "Build agents.")


def test_linkedin_widens_to_a_month_when_the_week_has_few_results(site):
    page, visited = site(lambda url: _linkedin_page([_job(n) for n in range(12 if PAST_MONTH in url else 2)]))
    posts = LinkedInAdapter().discover(page, ["AI Engineer"], ["Remote"], 20, _linkedin_config())
    assert [_query(u)["f_TPR"] for u in visited] == [PAST_WEEK, PAST_MONTH]
    assert len(posts) == 12


def test_linkedin_saves_nothing_from_a_page_about_another_place(site):
    page, _ = site(lambda url: _linkedin_page([_job(n) for n in range(12)], shown_place="Indiana, United States"))
    assert LinkedInAdapter().discover(page, ["AI Engineer"], ["Remote"], 10, _linkedin_config()) == []


def test_linkedin_skips_closed_jobs_and_uses_the_card_when_the_pane_shows_labels(site):
    closed = _job(1, pane="Acme\nAI Engineer 1\nNagpur \u00b7 1 month ago\nNo longer accepting applications\nAbout the job\nOld.")
    labels = _job(2, title="AI Artist", pane="Posted 3 weeks ago\n3 weeks ago\nAI Video \u00b7 3 weeks ago\nAbout the job\nMake art.")
    unread = _job(3, card="Viewed\nEasy Apply", pane="Posted 1 week ago\n1 week ago\nAI \u00b7 1 week ago\nAbout the job\nNo title.")
    page, _ = site(lambda url: _linkedin_page([closed, labels, unread], shown_place="Worldwide"))
    posts = LinkedInAdapter().discover(page, ["AI Engineer"], ["Worldwide"], 10, _linkedin_config())
    # "3 weeks ago" is on the pane as if it were a place name's line: the card's values are saved.
    assert [(p.title, p.company, p.location) for p in posts] == [("AI Artist", "Acme 2", "Nagpur, India")]


def test_linkedin_takes_page_one_of_every_role_first(site):
    page, visited = site(lambda url: _linkedin_page([]) if "Second" in url else _linkedin_page([_job(n) for n in range(25)]))
    LinkedInAdapter().discover(page, ["First", "Second"], ["India"], 1, _linkedin_config(max_pages_per_query=3))
    order = [(_query(u)["keywords"], _query(u).get("start", "0")) for u in visited]
    # "Second" has nothing in a week or a month, so its later pages are not opened.
    assert order == [("First", "0"), ("Second", "0"), ("Second", "0"), ("First", "25"), ("First", "50")]


# --- Wellfound -------------------------------------------------------------------------------


def _facts(*lines: str) -> str:
    return "\n".join(["AI Engineer at Acme", "Location", "Our office is near Nagpur station", "Apply now", *lines,
                      "Job type", "Full Time", "Visa sponsorship", "Not Available", "Locations", "India", "Company size"])


@pytest.mark.parametrize(
    ("lines", "expected", "allowed"),
    [
        (("Location", "Santa Monica", "Remote work policy", "In office"), ("Santa Monica", "", "In office"), False),
        (("Hires remotely in", "United States", "Remote work policy", "Remote only", "Company Location", "Bengaluru"),
         ("", "United States", "Remote only"), False),
        (("Location", "Tennessee", "Remote work policy", "Onsite or remote", "Hires remotely", "Everywhere"),
         ("Tennessee", "Everywhere", "Onsite or remote"), True),
        (("Hires remotely in", "India", "Remote work policy", "Remote only"), ("", "India", "Remote only"), True),
        (("Location", "Bengaluru", "Hires remotely in", "United States"), ("Bengaluru", "United States", ""), True),
        (("Location", "London \u2022 Bengaluru"), ("London \u2022 Bengaluru", "", ""), True),
    ],
)
def test_wellfound_places(lines, expected, allowed):
    places = _read_job_places(_facts(*lines))
    assert (places.location, places.hires_in, places.policy) == expected
    assert _open_to_india(places) is allowed


def test_wellfound_unread_place_and_small_indian_town_are_kept():
    assert _open_to_india(_read_job_places("AI Engineer\nBuild things."))
    town = _read_job_places(_facts("Location", "Vapi", "Remote work policy", "In office"))
    assert _open_to_india(town, india_list=True) and not _open_to_india(town)


def test_wellfound_worldwide_uses_the_remote_list():
    assert build_wellfound_search_url("AI Engineer", "Worldwide") == "https://wellfound.com/role/r/ai-engineer"


def _wellfound(site):
    jobs = {
        "1": ("Remote - United States", ("Hires remotely in", "United States", "Remote work policy", "Remote only")),
        "2": ("Remote - India", ("Hires remotely in", "India", "Remote work policy", "Remote only")),
        "3": ("Remote - Everywhere", ("Hires remotely", "Everywhere", "Remote work policy", "Remote only")),
    }

    def serve(url: str) -> str:
        if "/jobs/" in url:
            number = url.rsplit("/", 1)[1].split("-")[0]
            body = _facts(*jobs[number][1]).replace("\n", "<br>")
            return f"<h1>AI Engineer {number} at Acme {number}</h1><main>{body}</main>"
        if "/role/" not in url:
            return ""
        return "".join(f'<div><a href="/jobs/{n}-ai">AI Engineer {n}</a><p>{card}</p></div>' for n, (card, _) in jobs.items())

    return site(serve)


def test_wellfound_saves_the_real_place_and_opens_everywhere_jobs_first(site):
    page, _ = _wellfound(site)
    posts = WellfoundAdapter().discover(page, ["AI Engineer"], ["Remote"], 5, {"search": {}})
    assert [(p.url[-4:], p.location) for p in posts] == [
        ("3-ai", "hires remotely in Everywhere; Remote only"),
        ("2-ai", "hires remotely in India; Remote only"),
    ]


def test_wellfound_keeps_foreign_jobs_when_the_run_searches_abroad(site):
    page, _ = _wellfound(site)
    posts = WellfoundAdapter().discover(page, ["AI Engineer"], ["United States"], 5, {"search": {}})
    assert len(posts) == 3


# --- The shared budget -----------------------------------------------------------------------


def _indeed(url: str) -> str:
    if "viewjob" in url:
        return f"<h1>{_query(url)['jk']}</h1><div id='jobDescriptionText'>Build.</div>"
    return "".join(f'<a data-jk="{_query(url)["q"][:1]}{n}" href="#">Job {n}</a><br>' for n in range(3))


def _internshala(url: str) -> str:
    if "/detail/" in url:
        return "<h1>AI Engineer</h1><main>Build.</main>"
    return "".join(f'<a href="/job/detail/{urlsplit(url).path.split("/")[2]}-{n}">Job {n}</a><br>' for n in range(3))


@pytest.mark.parametrize(("adapter", "serve"), [(IndeedAdapter, _indeed), (InternshalaAdapter, _internshala)])
def test_only_jobs_that_pass_count_towards_the_target(site, adapter, serve):
    page, _ = site(serve)
    passes = lambda title, description, location="", company="": title != "Job 0" and description is None  # noqa: E731
    budget = DiscoveryBudget(target=2, max_opened=4, passes=passes)
    posts = adapter().discover(page, ["Alpha", "Beta"], ["India"], 5, {"search": {}, "_discovery_budget": budget})
    # The card "Job 0" is never opened; the others fail once read, so the ceiling ends the run.
    assert (len(posts), budget.good, budget.opened) == (4, 0, 4)
    assert not any(p.url.endswith("0") for p in posts)


def test_indeed_and_internshala_search_every_role(site):
    page, visited = site(lambda url: "")
    roles = ["One", "Two", "Three", "Four"]
    IndeedAdapter().discover(page, roles, ["India"], 5, {"search": {}})
    InternshalaAdapter().discover(page, roles, ["India"], 5, {"search": {}})
    assert [_query(u)["q"] for u in visited if "indeed" in u] == roles
    assert [u for u in visited if "-jobs/" in u][-4:] == [f"https://internshala.com/jobs/{r.lower()}-jobs/" for r in roles]


# --- Questions -------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    ["Enter text ...", "Enter text here", "Type your response", "Type here", "Write here...", "Your answer", "Additional question",
     "Assessment question 2", "Select an option", "0/500", "Required", "*", "Answer", "Max. 500 characters"],
)
def test_write_here_texts_are_not_questions(text):
    assert _question_text(text) == ""


@pytest.mark.parametrize("text", ["Notice period", "Current CTC", "Why do you want to join us?", "Text editor you use", "Type of visa"])
def test_real_labels_are_questions(text):
    assert _question_text(text) == text


@pytest.mark.parametrize(
    ("html", "expected"),
    [
        ("<div><p>Which vector database have you used?</p><textarea id=x placeholder='Enter text ...'></textarea></div>",
         "Which vector database have you used?"),
        ("<div><div>Question 2</div><div>Why us?</div><div><div>0/500</div><textarea id=x></textarea></div></div>", "Why us?"),
        ("<div><p>First?</p><textarea></textarea><textarea id=x placeholder='Type here'></textarea></div>", ""),
        ("<label>Notice period <input id=x placeholder='Enter text'></label>", "Notice period"),
        ("<h2>Contact</h2><input id=x placeholder='Phone number'>", "Phone number"),
        ("<div><h2>Contact</h2><input id=x placeholder='Phone number'></div>", "Phone number"),
        ("<div><p>Your portfolio link</p><input id=x placeholder='https://'></div>", "Your portfolio link"),
        ("<div><label><input type=radio>No, I am busy</label><p>When can you start?</p><textarea id=x></textarea></div>",
         "When can you start?"),
    ],
)
def test_the_question_is_read_from_the_text_above_the_box(browser, html, expected):
    page = browser.new_page()
    page.set_content(f"<body>{html}</body>")
    assert box_question(page, page.locator("#x")) == expected
    page.close()


def _apply(site, tmp_path, adapter, url: str, form: str, answerer=None, job=None):
    """Apply on a stand-in job page holding `form`; returns the result, the questions asked and the Submit clicks."""
    page, _ = site(lambda _: f"<h1>AI Engineer</h1>{form}")
    asked: list[str] = []

    def answer(question, *a, **k):
        asked.append(question)
        return "My answer"

    resume = tmp_path / "cv.pdf"
    resume.write_bytes(b"%PDF-1.4")
    result = adapter().apply(
        page, {"url": url, "title": "AI Engineer", "company": "Acme", **(job or {})}, SimpleNamespace(cover_note="Hello"),
        answerer or SimpleNamespace(answers={}, profile={}, answer_question=answer), resume, live=True,
    )
    return result, asked, page.evaluate("window.sent || 0")


SEND = "window.sent = (window.sent || 0) + 1; document.body.insertAdjacentHTML('beforeend', '<p>Your application has been submitted.</p>')"
FORMS = {
    "internshala": (
        InternshalaAdapter, "https://internshala.com/job/detail/x-1",
        f"""<button id="easy_apply_button">Apply now</button><form id="application_form" onsubmit="return false">
        <div><h4>Cover letter</h4><p>Why should you be hired for this role?</p><textarea></textarea></div>
        BOXES<button id="submit" onclick="{SEND}">Submit</button></form>""",
    ),
    "indeed": (
        IndeedAdapter, "https://in.indeed.com/viewjob?jk=1",
        f'<button id="indeedApplyButton">Apply now</button><section>BOXES</section><button onclick="{SEND}">Submit your application</button>',
    ),
    "wellfound": (
        WellfoundAdapter, "https://wellfound.com/jobs/1-x",
        f"""<button>Apply</button><div role="dialog" aria-modal="true"><div><p>What interests you?</p><textarea></textarea></div>
        BOXES<button onclick="{SEND}">Send application</button></div>""",
    ),
}
TWO_QUESTIONS = """<div><p>Which vector database have you used?</p><textarea placeholder="Enter text ..."></textarea></div>
<div><p>When can you start?</p><textarea placeholder="Enter text ..."></textarea></div>"""


@pytest.mark.parametrize("name", FORMS)
def test_each_box_is_answered_for_its_own_question(site, tmp_path, name):
    adapter, url, form = FORMS[name]
    result, asked, sent = _apply(site, tmp_path, adapter, url, form.replace("BOXES", TWO_QUESTIONS))
    assert asked == ["Which vector database have you used?", "When can you start?"]
    assert (result.status, sent) == ("applied", 1)


@pytest.mark.parametrize("name", FORMS)
@pytest.mark.parametrize(
    ("boxes", "reason"),
    [
        ('<div><textarea placeholder="Enter text ..."></textarea></div>', "could not be read"),
        ('<div><p>Tell us more</p><textarea></textarea></div><div><p>Tell us more</p><textarea></textarea></div>', "same text"),
    ],
)
def test_an_unclear_question_stops_before_submit(site, tmp_path, name, boxes, reason):
    adapter, url, form = FORMS[name]
    result, _, sent = _apply(site, tmp_path, adapter, url, form.replace("BOXES", boxes))
    assert (result.status, result.missing_question, result.handoff, sent) == ("manual", "", False, 0)
    assert reason in result.notes


def test_wellfound_dropdown_without_a_question_stops(site, tmp_path):
    adapter, url, form = FORMS["wellfound"]
    select = '<div><select name="q_81723"><option>Yes</option><option>No</option></select></div>'
    result, asked, sent = _apply(site, tmp_path, adapter, url, form.replace("BOXES", select))
    assert (result.status, asked, sent) == ("manual", [], 0) and "dropdown" in result.notes


def test_internshala_first_box_that_is_a_question_gets_no_cover_letter(site, tmp_path):
    adapter, url, form = FORMS["internshala"]
    form = form.replace("Cover letter", "Assessment question").replace("Why should you be hired for this role?", "Which model do you use?")
    result, asked, _ = _apply(site, tmp_path, adapter, url, form.replace("BOXES", ""))
    assert (result.status, asked) == ("applied", ["Which model do you use?"])


# --- Boxes that do not take the answer, and the last check before Submit -----------------------

LINKEDIN = (
    LinkedInAdapter, "https://www.linkedin.com/jobs/view/40000001/",
    f"""<button onclick="document.getElementById('d').style.display='block'">Easy Apply</button>
    <div role="dialog" id="d" style="display:none">BOXES<button onclick="{SEND}">Submit application</button></div>""",
)
ALL_FORMS = {**FORMS, "linkedin": LINKEDIN}
YEARS_BOX = "<div><label for=y>Total experience</label><input id=y type=number></div>"


@pytest.mark.parametrize("name", ["indeed", "wellfound", "linkedin"])
def test_a_number_box_gets_a_number(site, tmp_path, name):
    adapter, url, form = ALL_FORMS[name]
    years = {"experience": {"full_time_years": "0", "freelance_years": "2", "total_years": "2"}}
    keep = f"{SEND}; window.sent = 'sent with ' + document.getElementById('y').value"
    form = form.replace("BOXES", YEARS_BOX).replace(SEND, keep)
    _, _, sent = _apply(site, tmp_path, adapter, url, form, FormAnswerer(years, {}, MagicMock()))
    assert sent == "sent with 0"


def test_a_number_box_is_never_sent_empty(site, tmp_path):
    for_words = SimpleNamespace(answers={}, profile={}, answer_question=lambda *a, **k: "about two years")
    for name in ("indeed", "wellfound"):
        adapter, url, form = ALL_FORMS[name]
        result, _, sent = _apply(site, tmp_path, adapter, url, form.replace("BOXES", YEARS_BOX), for_words)
        assert (result.status, result.missing_question, result.handoff, sent) == ("manual", "", False, 0)
        assert "Total experience" in result.notes


@pytest.mark.parametrize("name", ALL_FORMS)
@pytest.mark.parametrize(
    "box",
    [
        "<label>Shift <select required><option value=''>Select an option</option><option>Day</option></select></label>",
        "<fieldset><legend>Shift</legend><label><input type=radio name=s required>Day</label></fieldset>",
        "<label><input type=checkbox required>Shift work is fine for me</label>",
    ],
)
def test_a_required_control_left_empty_stops_before_submit(site, tmp_path, name, box):
    adapter, url, form = ALL_FORMS[name]
    no_choice = SimpleNamespace(
        answers={}, profile={}, answer_question=lambda *a, **k: "Select an option",
        _lookup_custom_question=lambda q: "No",
    )
    result, _, sent = _apply(site, tmp_path, adapter, url, form.replace("BOXES", box), no_choice)
    assert (result.status, sent) == ("manual", 0)


def test_the_empty_box_check_reads_what_a_person_sees(browser):
    page = browser.new_page()
    page.set_content("""<label>Name <input required></label><label>Full <input required value=x></label>
      <label>Nickname <input></label><div style="display:none"><input required name=hidden></div>
      <input type=search required name=search><input role=combobox required name=picker>
      <fieldset><legend>Relocate?</legend><input type=radio name=r required>Yes<input type=radio name=r>No</fieldset>
      <fieldset><legend>Remote?</legend><input type=radio name=q required>Yes
        <input type=radio name=q checked>No</fieldset>
      <label>Shift <select aria-required=true><option>Select an option</option><option>Day</option></select></label>""")
    assert page.evaluate(_EMPTY_REQUIRED_JS) == ["Name", "Relocate?", "Shift"]
    page.close()


@pytest.mark.parametrize("name", ALL_FORMS)
@pytest.mark.parametrize(
    ("hook", "sent_times"), [(lambda: ["The company is on your cooldown list"], 0), (lambda: [], 1)]
)
def test_the_engine_can_stop_the_final_click(site, tmp_path, name, hook, sent_times):
    adapter, url, form = ALL_FORMS[name]
    result, _, sent = _apply(site, tmp_path, adapter, url, form.replace("BOXES", ""), job={"_before_submit": hook})
    assert sent == sent_times
    if not sent_times:
        assert (result.status, result.handoff) == ("manual", False)
        assert result.notes == "Stopped before Submit: The company is on your cooldown list"


def test_a_captcha_before_submit_does_not_use_up_the_approval(monkeypatch):
    blocked = CaptchaOrBlockError(platform="x", reason="captcha", url="")
    monkeypatch.setattr(internshala, "check_page_safety", MagicMock(side_effect=blocked))
    hook, button = MagicMock(return_value=[]), MagicMock()
    with pytest.raises(CaptchaOrBlockError):
        submit_and_confirm(MagicMock(url=""), {"url": "https://x.test/1", "_before_submit": hook}, button, label="Site")
    assert not hook.called and not button.click.called


def test_a_last_check_that_fails_means_no_click():
    def broken():
        raise RuntimeError("database is locked")

    result = stopped_before_submit({"_before_submit": broken})
    assert result.status == "manual" and result.handoff is False and result.notes.startswith("Stopped before Submit")
    assert stopped_before_submit({}) is None


def _lost_answer() -> BrowseError:
    exc = BrowseError("Error: click did not finish within 25 s: the browser stopped answering")
    exc.may_submit = True
    return exc


def test_a_final_click_without_an_answer_is_read_from_the_page(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda s: None)
    monkeypatch.setattr(internshala, "check_page_safety", lambda *a: None)
    page = MagicMock(url="https://x.test/1")
    page.goto.side_effect = BrowseError("Tab 5 isn't a browse tab")
    button = MagicMock()
    button.click.side_effect = _lost_answer()
    result = submit_and_confirm(page, {"url": "https://x.test/1"}, button, label="Site Apply")
    assert result.notes.startswith("NOT verified") and result.handoff is False and button.click.call_count == 1
    button.click.side_effect = BrowseError("Error: No element matches selector")
    with pytest.raises(BrowseError):  # never started: an ordinary error
        submit_and_confirm(page, {"url": "https://x.test/1"}, button, label="Site Apply")


def test_linkedin_error_after_submit_is_not_verified(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda s: None)
    monkeypatch.setattr("jobpilot.platforms.linkedin.check_page_safety", lambda *a: None)
    adapter = LinkedInAdapter()
    adapter._submit_proof = MagicMock(side_effect=BrowseError("Tab 5 isn't a browse tab"))  # type: ignore[method-assign]
    result = adapter._submit_easy_apply(MagicMock(), MagicMock(), set())
    assert result.notes.startswith("NOT verified") and result.handoff is False and not result.tab_lost


# --- A lost tab ends the search, so that the engine can go on in a new one ----------------------


@pytest.mark.parametrize("adapter", [WellfoundAdapter, IndeedAdapter, InternshalaAdapter, LinkedInAdapter])
def test_a_lost_tab_is_not_swallowed_by_the_search(monkeypatch, adapter):
    monkeypatch.setattr("time.sleep", lambda s: None)
    page = MagicMock(url="about:blank")
    page.goto.side_effect = BrowseError("Tab 3 isn't a browse tab")
    with pytest.raises(BrowseError):
        adapter().discover(page, ["AI Engineer", "ML Engineer"], ["India"], 5, {"search": {}})
    assert page.goto.call_count == 1


@pytest.mark.parametrize(
    ("adapter", "serve"),
    [
        (IndeedAdapter, _indeed),
        (InternshalaAdapter, _internshala),
        (WellfoundAdapter, lambda url: '<a href="/jobs/1-ai">AI Engineer</a>'),
    ],
)
@pytest.mark.parametrize("lost_on", ["goto", "read"])
def test_a_tab_lost_while_reading_a_job_is_not_swallowed(site, monkeypatch, adapter, serve, lost_on):
    page, _ = site(serve)
    real_goto, opened = page.goto, []

    def goto(url, **kwargs):
        if re.search(r"/detail/|viewjob|/jobs/\d", url):
            opened.append(url)
            if lost_on == "goto":
                raise BrowseError("Tab 3 isn't a browse tab")
            page.locator = MagicMock(side_effect=BrowseError("Tab 3 isn't a browse tab"))
        return real_goto(url, **kwargs)

    monkeypatch.setattr(page, "goto", goto)
    with pytest.raises(BrowseError):
        adapter().discover(page, ["AI Engineer"], ["India"], 5, {"search": {}})
    assert len(opened) == 1
