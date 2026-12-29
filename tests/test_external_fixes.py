"""Company-site applications: forms that were not found, dead Apply links, CAPTCHAs, logins and receipts.

Everything runs in a headless browser against small stand-in pages. They are invented for these
tests, not captures of real sites: each shows only the one thing the test is about.
"""

from __future__ import annotations

import json
import re
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from jobpilot import ai_browser_agent as aba
from jobpilot import safety
from jobpilot.browse_bridge import BrowsePage
from jobpilot.forms import FormAnswerer
from jobpilot.platforms import external_apply as ext
from jobpilot.platforms.base import TailoredContent
from jobpilot.safety import CaptchaOrBlockError, check_page_safety, detect_captcha_or_block, find_captcha

from tests.test_submission_proof import browser  # noqa: F401 - the shared headless browser

TAILORED = TailoredContent(cover_note="Hello from Asha.", email_subject="s", email_body="b")
PROFILE = {"name": "Asha Devi Rao", "email": "asha.rao@example.com"}
ANSWERS = {"personal": {"email": "asha.rao@example.com", "full_name": "Asha Devi Rao"}}
REAL_LOCK_SECONDS = safety.LOCK_SECONDS
BOARD = "https://www.naukri.com/job-listings-ai-engineer-acme-1"
SITE = "https://careers.acme.test"
FORM = """<form id=f onsubmit="return false"><label for=e>Email</label><input id=e type=email>
<label for=cv>Resume</label><input id=cv type=file>{extra}
<button id=s type=submit onclick="fetch('/sent'); {after}">Submit application</button></form>"""
THANKS = "document.body.innerHTML='<p>Your application has been received.</p>'"
CHECKBOX = '<iframe src="https://www.google.com/recaptcha/api2/anchor?k=1&size=normal" width=304 height=78></iframe>'
BADGE = """<div class="grecaptcha-badge" style="position:fixed;right:0;bottom:0;width:256px;height:60px">
<iframe src="https://www.google.com/recaptcha/api2/anchor?k=1&size=invisible" width=256 height=60></iframe></div>
<div style="visibility:hidden;position:absolute;top:-10000px">
<iframe src="https://www.google.com/recaptcha/api2/bframe?k=1" width=400 height=580></iframe></div>"""
CHALLENGE = "<div><iframe src='https://www.google.com/recaptcha/api2/bframe?k=1' width=400 height=580></iframe></div>"


def form(extra: str = "", after: str = THANKS) -> str:
    return FORM.format(extra=extra, after=after.replace('"', "&quot;"))


@pytest.fixture
def site(browser, monkeypatch, tmp_path):  # noqa: F811
    """Serve {path: html} as the employer's site; `go` applies from a job board page that links to it."""
    context = browser.new_context()
    context.set_default_timeout(3000)

    def nap(seconds):  # short, but the page's own code gets a turn
        if context.pages:
            context.pages[-1].wait_for_timeout(min(seconds * 1000, 40))

    monkeypatch.setattr("time.sleep", nap)
    # Shorter to save test time; the pages that send late are tested with the real time.
    monkeypatch.setattr(safety, "LOCK_SECONDS", 0.15)
    box = SimpleNamespace(pages={}, sent=0, saved=0, context=context, resume=tmp_path / "cv.pdf")
    box.resume.write_bytes(b"%PDF-1.4")

    def serve(route):
        url = route.request.url
        path = url.removeprefix(SITE).split("?")[0]
        if path.endswith("/sent"):
            box.sent += 1
            return route.fulfill(content_type="text/html", body="<p>Your application has been received.</p>")
        if path == "/saved":
            box.saved += 1
            return route.fulfill(body="ok")
        if url.startswith(BOARD):
            return route.fulfill(content_type="text/html", body=f'<a id=go target=_blank href="{box.start}">Apply on company site</a>')
        key = url.removeprefix(SITE)
        body = box.pages.get(key) or box.pages.get(url)
        if body is None:
            return route.fulfill(content_type="text/html", body="<p>other frame</p>")
        return route.fulfill(content_type="text/html; charset=utf-8", body=f"<title>Acme</title><body>{body}</body>")

    context.route("**/*", serve)

    def go(
        pages: dict[str, str], *, start: str = "/apply", live: bool = True, title: str = "AI Engineer", notes: str = "",
        before_submit=None,
    ):
        box.pages, box.start = pages, start if start.startswith("http") else SITE + start
        page = context.new_page()
        page.goto(BOARD)
        answerer = FormAnswerer(ANSWERS, PROFILE, gemini=None, exclude_terms=[])
        job = {"url": BOARD, "title": title, "company": "Acme", "platform": "naukri", "notes": notes}
        if before_submit:
            job["_before_submit"] = before_submit
        return ext.apply_on_external_site(page, page.locator("#go"), job, TAILORED, answerer, box.resume, live=live)

    box.go = go
    yield box
    context.close()


def open_tabs(site) -> list[str]:
    return [p.url for p in site.context.pages if p.url.startswith(SITE)]


# --- CAPTCHA -----------------------------------------------------------------------------------

def test_a_form_with_a_captcha_box_is_filled_and_left_open(site):
    res = site.go({"/apply": form(CHECKBOX)})
    assert res.status == "manual" and res.keep_tab_open and res.handoff is False
    assert res.notes == f"External site has CAPTCHA: form filled, waiting for you to solve it and press Submit ({SITE}/apply)"
    assert site.sent == 0 and open_tabs(site) == [f"{SITE}/apply"]
    tab = next(p for p in site.context.pages if p.url.startswith(SITE))
    assert tab.locator("#e").input_value() == "asha.rao@example.com"
    assert res.company_url == f"{SITE}/apply"


def test_a_dry_run_on_a_captcha_form_keeps_no_tab(site):
    res = site.go({"/apply": form(CHECKBOX)}, live=False)
    assert res.status == "dry_run_ok" and not res.keep_tab_open and site.sent == 0 and open_tabs(site) == []


def test_a_typed_captcha_is_left_empty_and_the_rest_is_filled(site):
    res = site.go({"/apply": form('<p>Type below image text</p><input id=c placeholder="Enter captcha">')})
    assert res.keep_tab_open and site.sent == 0
    tab = next(p for p in site.context.pages if p.url.startswith(SITE))
    assert tab.locator("#c").input_value() == "" and tab.locator("#e").input_value()


def test_an_invisible_badge_does_not_stop_the_application(site):
    res = site.go({"/apply": form() + BADGE})
    assert res.status == "applied" and site.sent == 1, res.notes


def test_a_challenge_after_submit_is_not_verified(site):
    after = f"document.body.insertAdjacentHTML('beforeend', `{CHALLENGE}`)"
    res = site.go({"/apply": form(after=after) + BADGE})
    assert res.status == "manual" and res.notes.startswith("NOT verified") and res.handoff is False and site.sent == 1


@pytest.mark.parametrize("body", [
    f"<h1>One more step</h1>{CHECKBOX}",
    "<p>Our systems have detected unusual traffic from your computer network.</p>" + form(),
    form() + CHALLENGE,
])
def test_a_block_or_full_page_check_stops_with_nothing_filled(site, monkeypatch, body):
    filled = MagicMock()
    monkeypatch.setattr(ext, "_fill_external_form", filled)
    res = site.go({"/apply": body})
    assert res.status == "manual" and "CAPTCHA/anti-bot check" in res.notes and not res.keep_tab_open
    filled.assert_not_called()


def test_job_boards_still_stop_on_a_visible_box_but_not_on_a_badge(site):
    page = site.context.new_page()
    page.set_content(BADGE)
    assert find_captcha(page) is None and check_page_safety(page, "linkedin") == ""
    page.set_content('<button class="g-recaptcha" data-sitekey=x>Submit</button>')
    assert find_captcha(page) is None
    page.set_content(BADGE + CHECKBOX)
    with pytest.raises(CaptchaOrBlockError):
        check_page_safety(page, "linkedin")
    assert check_page_safety(page, "external", widget_ok=True)


def test_unusual_traffic_is_a_block_and_a_job_about_traffic_is_not():
    assert detect_captcha_or_block("https://x.com", "", "We detected unusual traffic from your network")
    assert detect_captcha_or_block("https://x.com", "", "You will study unusual traffic patterns") is None


# --- finding the form --------------------------------------------------------------------------

LIST = """<h1>Careers</h1>
<div class="job-card"><h3>Sales Manager</h3><a href="/sales">Apply Now</a></div>
<div class="job-card"><h3>Senior AI Engineer</h3><a href="/senior">Apply Now</a></div>
<div class="job-card"><h3>AI Engineer (Remote)</h3><a href="/ai">Apply Now</a></div>"""


def test_the_matching_opening_is_picked_from_a_list(site):
    res = site.go({"/careers": LIST, "/ai": form()}, start="/careers")
    assert res.status == "applied" and res.company_url == f"{SITE}/ai", res.notes


def test_no_other_opening_is_applied_to_when_none_matches(site):
    res = site.go({"/careers": LIST, "/sales": form(), "/ai": form(), "/senior": form()}, start="/careers", title="Prompt Engineer Intern")
    assert res.status == "manual" and site.sent == 0 and res.company_url == f"{SITE}/careers"


def test_two_openings_that_fit_equally_well_are_not_guessed():
    rows = [{"i": 0, "text": "Apply", "head": "AI Engineer Nagpur"}, {"i": 1, "text": "Apply", "head": "AI Engineer Noida"}]
    assert ext._pick_opening(rows, "AI Engineer") is None
    assert ext._pick_opening(rows, "AI Engineer - Noida") == 1


def test_a_title_link_and_then_its_apply_link_are_followed(site):
    pages = {
        "/careers": "<h1>Openings</h1><ul><li><a href='/x'>Data Analyst</a></li><li><a href='/job'>AI Engineer</a></li></ul>",
        "/job": "<h1>AI Engineer</h1><p>Build.</p><a href='/form' target=_blank>Apply Now</a>",
        "/form": form(),
    }
    res = site.go(pages, start="/careers")
    assert res.status == "applied" and res.company_url == f"{SITE}/form", res.notes


def test_a_covered_apply_link_is_opened_by_its_address(site):
    job = "<h1>AI Engineer</h1><a href='/form'>Apply Now</a><div style='position:fixed;inset:0;background:#fff8'></div>"
    res = site.go({"/job": job, "/form": form()}, start="/job")
    assert res.status == "applied", res.notes


def test_a_form_in_an_iframe_wins_over_a_newsletter_frame(site):
    pages = {
        "/apply": "<h1>AI Engineer</h1><iframe src='/news'></iframe><iframe src='/embed' width=600 height=400></iframe>",
        "/news": "<input type=email id=n><button type=submit>Subscribe</button>",
        "/embed": form(after="document.body.innerHTML='<p>Thank you for applying!</p>'"),
    }
    res = site.go(pages)
    assert res.status == "applied" and site.sent == 1, res.notes


def test_a_form_that_loads_late_is_waited_for(site, monkeypatch):
    late = f"<input placeholder=Search><div id=x></div><script>window.late=()=>{{document.getElementById('x').innerHTML=`{form()}`}}</script>"
    polls = {"n": 0}

    def nap(_s):
        polls["n"] += 1
        for page in site.context.pages:
            if polls["n"] == 6 and page.url.startswith(SITE):
                page.evaluate("window.late && window.late()")

    monkeypatch.setattr("time.sleep", nap)
    res = site.go({"/apply": late})
    assert res.status == "applied", res.notes


def test_an_email_only_page_says_so_and_sends_nothing(site):
    res = site.go({"/job": "<h1>AI Engineer</h1><p>Send your CV to jobs@acme.test</p><a href='mailto:jobs@acme.test'>Apply</a>"}, start="/job")
    assert res.status == "manual" and res.notes.startswith("Apply by email") and "jobs@acme.test" in res.notes


# --- logins ------------------------------------------------------------------------------------

@pytest.mark.parametrize("url", [
    "https://account.ycombinator.com/?continue=x",
    "https://acme.wd3.myworkdayjobs.com/en-US/job/1",
    "https://fa-x.fa.ocs.oraclecloud.com/hcmUI/job/545",
])
def test_account_sites_ask_you_to_sign_in(site, url):
    res = site.go({url: "<h1>Welcome</h1>"}, start=url)
    assert res.status == "manual" and "requires login/account creation" in res.notes and res.company_url == url


def test_a_signed_in_account_site_is_filled(site):
    url = "https://acme.wd3.myworkdayjobs.com/en-US/job/1"
    res = site.go({url: form()}, start=url)
    assert res.status == "applied", res.notes


def test_a_password_field_is_never_filled(site):
    res = site.go({"/apply": "<form><input id=e type=email><input type=password><button type=submit>Go</button></form>"})
    assert "requires login" in res.notes and res.company_url == f"{SITE}/apply" and site.sent == 0


# --- receipts ----------------------------------------------------------------------------------

@pytest.mark.parametrize("notes", ["NOT verified: Submit was clicked", "External form filled but confirmation not detected (u)"])
def test_a_job_that_may_be_sent_is_only_looked_at(site, notes):
    res = site.go({"/apply": form()}, notes=notes)
    assert res.notes.startswith("NOT verified") and res.handoff is False and site.sent == 0
    assert site.go({"/apply": "<p>Your application has been received.</p>"}, notes=notes).status == "applied"


@pytest.mark.parametrize(("text", "confirmed"), [
    ("Thank you for your application, we will read it.", True),
    ("Your response has been recorded.", True),
    ("Once your application has been submitted, we will call you.", False),
    ("Your form could not be successfully submitted.", False),
    ("Your form was not successfully submitted.", False),
    ("Has your application been received?", False),
])
def test_confirmation_wording(text, confirmed):
    assert bool(ext._confirmations(text)) is confirmed


def test_a_refused_form_is_not_called_unverified(site):
    res = site.go({"/apply": form(after="document.querySelector('form').insertAdjacentHTML('beforeend','<p>Phone is required</p>')")})
    assert res.status == "manual" and "was not accepted: phone is required" in res.notes and "NOT verified" not in res.notes


GOOGLE = "https://docs.google.com/forms/d/e/1/viewform"
G_FORM = """<div role=listitem><div role=heading>Email</div><input type=text></div>
<div role=button onclick="fetch('/sent'); history.pushState({{}}, '', '/forms/d/e/1/formResponse'); document.body.innerHTML='{after}'">Submit</div>"""


@pytest.mark.parametrize(("after", "status"), [
    ("<p>We will call you.</p><a href=viewform?usp=form_confirm>Submit another response</a>", "applied"),
    ("<p>We will call you.</p>", "manual"),
    ("<div role=listitem>This is a required question</div>", "manual"),
])
def test_google_forms_with_a_message_of_their_own(site, after, status):
    res = site.go({GOOGLE: G_FORM.format(after=after)}, start=GOOGLE)
    assert res.status == status and (status == "applied" or res.notes.startswith("NOT verified")), res.notes


# --- the question a box asks -------------------------------------------------------------------

@pytest.mark.parametrize("hint", ["Enter text ...", "Type your response", "Type here", "Write here...", "Your answer", "Enter your answer here"])
def test_the_question_beside_the_box_is_read_not_its_hint(site, hint):
    page = site.context.new_page()
    page.set_content(f"<div class=q><div>Why do you like maps?</div><div><textarea placeholder='{hint}' name=text_1></textarea></div></div>")
    assert ext._field_label(page, page.locator("textarea")) == "Why do you like maps?"
    page.set_content(f"<textarea placeholder='{hint}' name='cards[0a1b2c3d][field0]'></textarea>")
    assert ext._field_label(page, page.locator("textarea")) == ""


@pytest.mark.parametrize(("html", "label"), [
    ("<input placeholder='City'>", "City"),
    ("<input name='candidate[email]'>", "email"),
    ("<label>Notice period <input placeholder='Type here'></label>", "Notice period"),
    ("<p id=q>Which editor?</p><input aria-labelledby=q placeholder='Type here'>", "Which editor?"),
    ("<label for=x>Email</label><input id=y placeholder='Type here'><input id=x>", ""),
    ("<div><label>Phone</label><select><option>+91</select><input placeholder='Type here'></div>", "Phone"),
    ("<fieldset><legend>Details</legend><div>City</div><input placeholder='Type here'><div>State</div><input></fieldset>", "City"),
    (f"<div>{'Tell us how you would test this product ' * 5}?</div><input placeholder='Type here'>", None),
])
def test_other_labels(site, html, label):
    page = site.context.new_page()
    page.set_content(html)
    got = ext._field_label(page, page.locator("input").first)
    assert got == label if label is not None else got.startswith("Tell us how")


def test_boxes_with_the_same_label_stop_the_form(site):
    box = "<textarea aria-label='Additional information'></textarea>"
    res = site.go({"/apply": form(box + box)})
    assert res.status == "manual" and site.sent == 0 and "same label" in res.notes


def test_a_required_box_without_a_question_stops_the_form(site):
    res = site.go({"/apply": form("<textarea required placeholder='Type here'></textarea>").replace("Resume", "")})
    assert res.status == "manual" and site.sent == 0 and "no readable question" in res.notes and not res.missing_question


# --- the AI browser agent ----------------------------------------------------------------------

def run_agent(page, actions, *, live=True, max_steps=15, job=None, answers=ANSWERS):
    """Actions name a control by its text; a callable or list is played one per step, the last one repeated."""
    seen = []
    script = list(actions)

    def decide(prompt, **_k):
        seen.append(prompt)
        action = script.pop(0) if len(script) > 1 else script[0]
        action = dict(action)
        target = action.pop("on", None)
        if target:
            elements = [e for p in page.context.pages for e in (aba._extract_elements(p) if p is agent._page else [])]
            action["element_id"] = next((e["idx"] for e in elements if target in f"{e['label']} {e['value']}"), 999)
        return aba.BrowserAction(**action)

    agent = aba.AIBrowserAgent(SimpleNamespace(generate_json=decide), PROFILE, answers, max_steps=max_steps)
    res, _ = agent.apply_on_page(page, job or {"title": "AI Engineer"}, TAILORED, __file__, live=live)
    return res, seen


@pytest.fixture
def tab(site):
    def open_page(pages, path="/job"):
        site.pages, site.start = pages, SITE
        page = site.context.new_page()
        page.goto(path if path.startswith("http") else SITE + path)
        return page

    return open_page


def test_the_agent_follows_an_apply_link_into_its_new_tab(tab, monkeypatch):
    """The browse bridge lists only the page itself in context.pages, so expect_page has to see the tab."""
    page = tab({"/job": "<a href='/form' target=_blank>Opening in new tab<br>APPLY</a><input placeholder=Search>", "/form": form()})
    monkeypatch.setattr(aba, "_open_tabs", lambda p: [p])
    res, seen = run_agent(page, [{"action": "click", "on": "APPLY"}, {"action": "need_human", "missing_question": "Notice period?"}])
    assert f"Current Page URL: {SITE}/form" in seen[1]
    assert res.missing_question == "Notice period?" and res.company_url == f"{SITE}/form"


def test_an_apply_link_is_not_taken_for_a_submit_button():
    search = [{"tag": "input", "type": "text", "label": "Search"}]
    assert not aba._is_final_form_button("Opening in new tab | APPLY", search)
    assert not aba._is_final_form_button("Apply now", search, link=True)
    assert aba._is_final_form_button("Apply now", search)


def test_a_dead_link_is_opened_by_its_address(tab):
    page = tab({"/job": "<a href='/form' onclick='return false'>Apply</a>", "/form": form()})
    res, seen = run_agent(page, [{"action": "click", "on": "Apply"}] * 3 + [{"action": "need_human", "missing_question": "Q?"}])
    assert res.company_url == f"{SITE}/form", res.notes


def test_steps_go_on_while_the_form_moves_forward(tab):
    wizard = "<p id=n>Step 1</p><button onclick=\"n.innerText='Step '+(++i); this.innerText='Next to '+i\">Next to 1</button><script>var i=1</script>"
    page = tab({"/job": wizard})
    res, seen = run_agent(page, [{"action": "click", "on": "Next to"}], max_steps=5)
    assert len(seen) == 10 and "max steps (10)" in res.notes


def test_no_progress_stops_early_and_the_model_is_told(tab):
    page = tab({"/job": "<p>Upload done</p><button>Continue</button>"})
    res, seen = run_agent(page, [{"action": "scroll"}])
    assert len(seen) == 6 and "stuck" in res.notes and "changed nothing" in seen[2]


def test_a_refused_answer_names_its_field(tab):
    html = "<label for=a>Expected salary</label><input id=a aria-invalid=true aria-describedby=x value=Negotiable><p id=x>Enter a whole number</p><p>Step 1 of 2</p><button>Review</button>"
    res, _ = run_agent(tab({"/job": html}), [{"action": "click", "on": "Review"}])
    assert res.missing_question == "Expected salary" and "Enter a whole number" in res.notes


def test_the_agent_fills_a_captcha_form_and_leaves_submit_to_you(tab, site):
    steps = [{"action": "fill", "on": "Email", "value": "asha.rao@example.com"}, {"action": "click", "on": "Submit application"}]
    res, _ = run_agent(tab({"/job": form(CHECKBOX)}), steps)
    assert res.keep_tab_open and res.notes.startswith("External site has CAPTCHA: form filled") and site.sent == 0
    res, _ = run_agent(tab({"/job": form(CHECKBOX)}), steps, live=False)
    assert res.status == "dry_run_ok" and not res.keep_tab_open and site.sent == 0


def test_a_check_after_the_agents_submit_is_not_verified(tab, site):
    page = tab({"/job": form(after=f"document.body.insertAdjacentHTML('beforeend', `{CHALLENGE}`)")})
    res, _ = run_agent(page, [{"action": "click", "on": "Submit application"}])
    assert res.notes.startswith("NOT verified") and res.handoff is False and site.sent == 1


@pytest.mark.parametrize("remark", [
    "Page failed to load any interactive elements or is blank",
    "No interactive elements are currently visible on the page to proceed with the application.",
    "Page is blank or elements are not loaded yet.",
    "The page content is empty and no interactive elements are loaded to begin the application form.",
])
def test_a_blank_page_is_never_a_question(tab, remark):
    res, _ = run_agent(tab({"/job": "<p>x</p>"}), [{"action": "need_human", "missing_question": remark}])
    assert res.missing_question == "" and "AI browser agent error" in res.notes and not res.tab_lost


def test_a_lost_tab_is_reported_as_lost():
    page = MagicMock(url=f"{SITE}/job")
    gone = RuntimeError("Error: Tab 12 isn't a browse tab")
    page.evaluate.side_effect = gone
    page.locator.return_value.first.inner_text.side_effect = gone
    gemini = MagicMock()
    res, _ = aba.AIBrowserAgent(gemini, {}, {}).apply_on_page(page, {}, TAILORED, "r.pdf", live=True)
    assert res.tab_lost and res.status == "manual" and not res.missing_question
    gemini.generate_json.assert_not_called()


def test_a_dry_run_on_a_job_marked_applied_is_explained(tab):
    res, _ = run_agent(tab({"/job": "<p>AI Engineer</p><p>Already applied</p>"}), [{"action": "done_applied"}], live=False)
    assert res.status == "manual" and "dry run sent nothing" in res.notes and "before the run started" in res.notes


def test_the_agent_only_looks_at_a_job_that_may_be_sent(tab, site):
    page = tab({"/job": form()})
    res, seen = run_agent(page, [{"action": "click", "on": "Submit"}], job={"title": "x", "notes": "NOT verified: clicked"})
    assert seen == [] and res.notes.startswith("NOT verified") and site.sent == 0


@pytest.mark.parametrize(("url", "kept"), [
    (f"{SITE}/jobs/1", True), ("https://docs.google.com/forms/d/1/viewform", True), ("https://www.linkedin.com/jobs/view/1", False),
    ("https://www.google.com/url?q=x", False), ("https://lnkd.in/abc", False), ("about:blank", False),
])
def test_only_employer_pages_are_kept(url, kept):
    assert bool(aba.employer_url(url)) is kept


# --- one gate before every click that can send a form ------------------------------------------

EMAIL_BOX = "<label for=e>Email</label><input id=e type=email>"
SEND = "onclick=\"fetch('/sent')\""
FINAL_BUTTONS = [
    f"<button type=submit {SEND}>Apply for this job</button>",
    f"<button type=submit {SEND}>Apply for this position</button>",
    f"<button type=submit {SEND}>Send my application</button>",
    f"<button {SEND}>Let's go</button>",
    f"<button type=submit {SEND}></button>",
    f"<button type=submit {SEND}>Yes</button>",
    f"<button type=button {SEND}>Apply for this role</button>",
    f"<input type=submit {SEND} value='Hand it over'>",
    f"<input type=image {SEND} alt=Go width=40 height=20>",
    f"<div role=button {SEND}>Send my application</div>",
    f"<a href='#' {SEND}>Send application</a>",
    f"<button type=submit {SEND}>Bewerbung absenden</button>",
    f"<button type=button {SEND}>Envoyer ma candidature</button>",
    f"<button type=button {SEND}>Enviar</button>",
    f"<button type=button {SEND}>\u0906\u0935\u0947\u0926\u0928 \u0915\u0930\u0947\u0902</button>",
    f"<button type=submit {SEND}>Save and submit</button>",
]
QUIET = '<form id=f onsubmit="return false">{}</form>'


def click_the_button(page, **kwargs):
    """Let the agent press the page's last button again and again."""

    def last_control(prompt, **_k):
        elements = aba._extract_elements(page)
        buttons = [e["idx"] for e in elements if e["tag"] != "input" or e["type"] in ("submit", "image")]
        return aba.BrowserAction(action="click", element_id=buttons[-1])

    agent = aba.AIBrowserAgent(SimpleNamespace(generate_json=last_control), PROFILE, ANSWERS)
    return agent.apply_on_page(page, kwargs.pop("job", {"title": "AI Engineer"}), TAILORED, __file__, **kwargs)[0]


@pytest.mark.parametrize("button", FINAL_BUTTONS)
@pytest.mark.parametrize("wrap", [QUIET, "<div>{}</div>"])
def test_the_agent_stops_a_dry_run_before_any_button_that_sends(tab, site, button, wrap):
    empty = click_the_button(tab({"/job": wrap.format(EMAIL_BOX + button)}), live=False)
    assert site.sent == 0 and empty.status == "manual", empty.notes  # nothing was filled in: that is no good dry run
    res = click_the_button(tab({"/job": wrap.format(EMAIL_BOX.replace("type=email", "type=email value=a@b.test") + button)}), live=False)
    # A bare "Yes" is first of all a question to you.
    assert site.sent == 0 and res.status == ("manual" if ">Yes<" in button else "dry_run_ok"), res.notes


@pytest.mark.parametrize("button", FINAL_BUTTONS[:5] + FINAL_BUTTONS[8:10])
def test_the_agent_presses_it_once_live_and_never_past_a_captcha(tab, site, button):
    res = click_the_button(tab({"/job": QUIET.format(EMAIL_BOX + button)}), live=True)
    assert site.sent == 1 and res.notes.startswith("NOT verified") and res.handoff is False
    for live in (True, False):
        site.sent = 0
        res = click_the_button(tab({"/job": QUIET.format(EMAIL_BOX + CHECKBOX + button)}), live=live)
        assert site.sent == 0 and "CAPTCHA" in res.notes


def test_an_unknown_button_is_final_once_the_form_is_filled(tab, site):
    page = tab({"/job": f"<div>{EMAIL_BOX}</div><p>x</p><button type=button {SEND}>Beam me up</button>"})
    steps = [{"action": "fill", "on": "Email", "value": "asha.rao@example.com"}, {"action": "click", "on": "Beam"}]
    res, _ = run_agent(page, steps, live=False)
    assert res.status == "dry_run_ok" and site.sent == 0


@pytest.mark.parametrize("label", [
    "Next", "Continue", "Save and continue", "Save", "Next: Experience", "Weiter", "Suivant", "Back",
])
@pytest.mark.parametrize("kind", ["type=submit name=submit", "type=button", ""])
def test_step_buttons_still_work(tab, label, kind):
    """The page says that a step follows; without that, the only button of a form is its final one (see STEPS below)."""
    move = "f.insertAdjacentHTML('beforeend','<p>Step two</p>')"
    page = tab({"/job": QUIET.format("<p>Step 1 of 3</p>" + EMAIL_BOX + f'<button {kind} onclick="{move}">{label}</button>')})
    steps = [
        {"action": "fill", "on": "Email", "value": "asha.rao@example.com"},
        {"action": "click", "on": label},
        {"action": "need_human", "missing_question": "Notice period?"},
    ]
    res, seen = run_agent(page, steps, live=False)
    assert res.missing_question == "Notice period?" and "Step two" in seen[-1], res.notes


@pytest.mark.parametrize("control", [
    "<button type=button>Upload CV</button>",
    "<button aria-haspopup=listbox>Country</button>",
    "<button type=button>+ Add another</button>",
    "<div role=radiogroup aria-label=Shift><button type=button>Day</button><button type=button>Night</button></div>",
    "<a href='/terms'>Terms</a>",
    "<button type=button>Apply filters</button>",
])
def test_small_tools_of_a_form_are_not_final(tab, control):
    page = tab({"/job": QUIET.format("<input type=email aria-label=Email value=asha.rao@example.com>" + control)})
    meta = aba._extract_elements(page)[-1]
    assert not aba.control_sends_form(meta, has_fields=True, filled=True), meta


def test_an_apply_button_of_a_job_page_opens_the_form(tab, site):
    """A search box and a newsletter box do not turn a job page into a form."""
    job = (
        "<header><input placeholder=Search></header><main><h1>AI Engineer</h1><button type=button "
        "onclick=\"location='/form'\">Apply for this job</button></main>"
        "<footer><form>Newsletter <input type=email></form></footer>"
    )
    page = tab({"/job": job, "/form": form()})
    steps = [{"action": "click", "on": "Apply for"}, {"action": "need_human", "missing_question": "Q?"}]
    res, seen = run_agent(page, steps, live=False)
    assert res.missing_question == "Q?" and f"{SITE}/form" in seen[-1], res.notes
    assert site.go({"/job": job, "/form": form()}, start="/job").status == "applied"


def test_a_check_seen_on_an_earlier_step_keeps_the_gate_shut(tab, site):
    leave = "<button type=button onclick=\"c.remove()\">Next</button>"
    step = QUIET.format(EMAIL_BOX + f"<div id=c>{CHECKBOX}</div>" + leave)
    page = tab({"/job": step + f"<button type=button {SEND}>Submit application</button>"})
    steps = [
        {"action": "fill", "on": "Email", "value": "asha.rao@example.com"},
        {"action": "click", "on": "Next"},
        {"action": "click", "on": "Submit"},
    ]
    res, _ = run_agent(page, steps)
    assert site.sent == 0 and res.keep_tab_open


def test_the_agent_leaves_a_typed_captcha_to_you(tab, site):
    page = tab({"/job": form("<p>Enter the characters</p><input id=c>")})
    steps = [{"action": "fill", "on": "Email", "value": "asha.rao@example.com"}, {"action": "click", "on": "Submit"}]
    res, _ = run_agent(page, steps)
    assert site.sent == 0 and res.keep_tab_open


# The form engine: a Google-like form, landing buttons and the last check.
G_LIKE = (
    "<div role=listitem><div role=heading>Email</div><input type=text></div>"
    "<div role=listitem><div role=heading>Full name</div><input type=text></div>{}"
    f"<button type=submit onclick=\"fetch('/sent'); {THANKS}\">Submit</button>"
)


@pytest.mark.parametrize("path", ["/apply", GOOGLE])
@pytest.mark.parametrize("check", [CHECKBOX, "<p>Enter the characters</p><input id=c>"])
def test_a_google_like_form_with_a_captcha_is_left_to_you(site, path, check):
    res = site.go({path: G_LIKE.format(check)}, start=path)
    assert site.sent == 0 and res.status == "manual" and res.keep_tab_open, res.notes
    assert res.notes.startswith("External site has CAPTCHA: form filled")
    res = site.go({path: G_LIKE.format(check)}, start=path, live=False)
    assert site.sent == 0 and res.status == "dry_run_ok" and "before the CAPTCHA" in res.notes
    assert site.go({path: G_LIKE.format("")}, start=path).status == "applied" and site.sent == 1


@pytest.mark.parametrize("button", [
    f"<button type=button {SEND}>Apply Now</button>", f"<button type=button {SEND}>Apply for this job</button>",
    f"<a href='#' {SEND}>Apply Now</a>", f"<button {SEND}>I'm interested</button>",
])
@pytest.mark.parametrize("wrap", [QUIET, "<div>{}</div>", "<section>{}</section><p>x</p>"])
@pytest.mark.parametrize("box", [EMAIL_BOX, "<label for=cv>Resume</label><input id=cv type=file>"])
def test_the_button_of_a_form_is_not_taken_for_the_link_to_it(site, button, wrap, box):
    site.go({"/apply": wrap.format(box + button)}, live=False)
    assert site.sent == 0


def test_a_landing_button_that_changes_nothing_is_pressed_once(site):
    site.go({"/job": f"<h1>AI Engineer</h1><button type=button {SEND}>I'm interested</button>"}, start="/job")
    assert site.sent == 1


@pytest.mark.parametrize("pages", [{"/apply": form()}, {"/apply": G_LIKE.format("")}])
def test_the_last_check_can_stop_the_form(site, pages):
    asked = []

    def refuse():
        asked.append(1)
        return ["the job is closed", "wrong CV"]

    res = site.go(pages, before_submit=refuse)
    assert res.notes == "Stopped before Submit: the job is closed; wrong CV"
    assert res.status == "manual" and res.handoff is False and not res.keep_tab_open and site.sent == 0 and asked == [1]
    assert site.go(pages, live=False, before_submit=refuse).status == "dry_run_ok" and asked == [1]
    assert site.go(pages, before_submit=lambda: 1 / 0).notes.startswith("Stopped before Submit: the last check")
    assert site.sent == 0 and site.go(pages, before_submit=lambda: []).status == "applied" and site.sent == 1


def test_the_last_check_can_stop_the_agent(tab, site):
    pages = {"/job": form().replace("type=email", "type=email value=a@b.test")}
    job = {"title": "AI Engineer", "_before_submit": lambda: ["wrong CV"]}
    res = click_the_button(tab(pages), live=True, job=job)
    assert res.notes == "Stopped before Submit: wrong CV" and res.handoff is False and site.sent == 0
    assert click_the_button(tab(pages), live=False, job=job).status == "dry_run_ok"
    assert click_the_button(tab(pages), live=True, job={**job, "_before_submit": lambda: []}).status == "applied"


def test_the_agent_may_type_the_number_a_number_box_asks_for():
    years = {"total_years": "0", "full_time_years": "0", "freelance_years": "2"}
    agent = aba.AIBrowserAgent(MagicMock(), PROFILE, {**ANSWERS, "experience": years})

    def refused(kind, value):
        meta = {"label": "Total experience", "question": "Total experience", "type": kind}
        return agent._unsupported_value(meta, value, {"title": "AI Engineer"}, "")

    both = FormAnswerer(agent.answers, PROFILE).answer_question("Total experience")
    assert both != "0" and refused("text", both) == ""
    assert refused("number", "0") == "" and refused("text", "0") == ""
    assert refused("number", "7") and refused("text", "7") and refused("number", both)


# --- the one click function: which pages can make a click send something --------------------------

NAME = "<label for=n>Full name</label><input id=n name=full_name>"
TEXT_EMAIL = "<label for=m>Email address</label><input id=m name=mail>"
PHONE = "<label for=t>Phone</label><input id=t type=tel>"
CV_BOX = "<label for=cv>Resume</label><input id=cv type=file>"
GO = f"onclick=\"fetch('/sent'); {THANKS}\""
STILL = SEND  # sends, and the page stays as it is
F = '<form onsubmit="return false">{}</form>'

# Pages where the form engine finds the final button itself.
FORM_PAGES = {
    # The landing step used to press these before anything was filled in.
    "text boxes, type=button": F.format(NAME + TEXT_EMAIL + f"<button type=button {GO}>Apply Now</button>"),
    "text boxes, role=button": F.format(NAME + TEXT_EMAIL + f"<div role=button {GO}>Apply Now</div>"),
    "text boxes, no form": f"<div>{NAME}{TEXT_EMAIL}</div><button {GO}>Apply Now</button>",
    "text boxes, apply for this job": F.format(NAME + TEXT_EMAIL + f"<button type=button {GO}>Apply for this job</button>"),
    "button in body": F.format(EMAIL_BOX + PHONE) + f"<button {GO}>Apply Now</button>",
    "button in footer": F.format(EMAIL_BOX + PHONE) + f"<footer><button {GO}>Apply for this job</button></footer>",
    "button far away": f"<main>{F.format(EMAIL_BOX + PHONE)}<div><div><div><div><button {GO}>Apply Now</button></div></div></div></div></main>",
    "sticky button": F.format(NAME + EMAIL_BOX) + f"<div style='position:fixed;bottom:0'><button {GO}>Submit application</button></div>",
    "button tied by form=": f"<form id=a onsubmit='return false'>{EMAIL_BOX}</form><button form=a type=button {GO}>Apply</button>",
    "text area only": F.format(f"<label for=w>Cover letter</label><textarea id=w></textarea><button type=button {GO}>Apply Now</button>"),
    "cv only": F.format(CV_BOX + f"<button type=button {GO}>Apply Now</button>"),
    "native submit": F.format(NAME + EMAIL_BOX + f"<button {GO}>Submit</button>"),
    "input submit": F.format(EMAIL_BOX + f"<input type=submit value=Apply {GO}>"),
    "input button": F.format(EMAIL_BOX + f"<input type=button value=Send {GO}>"),
    # A step label on the only button.
    "submit Continue": F.format(NAME + EMAIL_BOX + PHONE + f"<button type=submit {GO}>Continue</button>"),
    "submit Next": F.format(NAME + EMAIL_BOX + f"<button type=submit {GO}>Next</button>"),
    "submit Proceed": F.format(NAME + EMAIL_BOX + f"<button type=submit {GO}>Proceed</button>"),
    "button Continue": F.format(NAME + EMAIL_BOX + f"<button type=button {GO}>Continue</button>"),
    "role Next": F.format(EMAIL_BOX + f"<div role=button {GO}>Next</div>"),
    "input Continue": F.format(EMAIL_BOX + f"<input type=submit value=Continue {GO}>"),
    "silent Continue": F.format(EMAIL_BOX + f"<button type=submit {STILL}>Continue</button>"),
    "Continue beside Back": F.format(EMAIL_BOX + f"<button type=button>Back</button><button type=submit {GO}>Continue</button>"),
    "Continue on the last step": F.format(f"<p>Step 3 of 3</p>{EMAIL_BOX}<button type=button>Back</button><button {GO}>Continue</button>"),
    "Continue below the hiring process": "<p>Step 1 of 3: apply</p><p>Step 2 of 3: interview</p>"
    + F.format(EMAIL_BOX + f"<button {GO}>Continue</button>"),
    "Continue above an interview stepper": "<ul class=steps><li class=active>Apply</li><li>Interview</li></ul>"
    + F.format(EMAIL_BOX + f"<button type=button>Back</button><button {GO}>Continue</button>"),
    "frame, text boxes": ("<h1>AI Engineer</h1><iframe src='/embed' width=600 height=400></iframe>",
                          F.format(NAME + EMAIL_BOX + f"<button type=button {GO}>Apply Now</button>")),
    "frame, Continue": ("<h1>AI Engineer</h1><iframe src='/embed' width=600 height=400></iframe>",
                        F.format(EMAIL_BOX + f"<button {GO}>Continue</button>")),
    "newsletter beside the form": F.format(NAME + EMAIL_BOX + f"<button type=button {GO}>Apply Now</button>")
    + "<footer><form>Newsletter <input type=email></form></footer>",
}


def pages_of(page) -> dict[str, str]:
    return {"/apply": page} if isinstance(page, str) else {"/apply": page[0], "/embed": page[1]}


@pytest.mark.parametrize("name", FORM_PAGES)
def test_no_layout_sends_before_the_gate(site, name):
    pages = pages_of(FORM_PAGES[name])
    asked = []

    def answer(*reasons):
        return lambda: asked.append(1) or list(reasons)

    res = site.go(pages, live=False, before_submit=answer())
    assert site.sent == 0 and asked == [] and res.status == "dry_run_ok", res.notes
    res = site.go(pages, before_submit=answer("not approved"))
    assert site.sent == 0 and asked == [1] and res.notes.startswith("Stopped before Submit: not approved"), res.notes
    with_check = {key: html.replace("</label>", f"</label>{CHECKBOX}", 1) for key, html in pages.items()}
    res = site.go(with_check, before_submit=answer())
    assert site.sent == 0 and "CAPTCHA" in res.notes, res.notes
    asked.clear()
    res = site.go(pages, before_submit=answer())
    assert site.sent == 1 and asked == [1], res.notes
    assert res.status == "applied" or res.notes.startswith("NOT verified"), res.notes


# Buttons the AI agent may choose to press, each on a form whose email box is filled.
AGENT_BUTTONS = {
    "Continue": f"<button type=submit {SEND}>Continue</button>",
    "Next": f"<button type=submit {SEND}>Next</button>",
    "Proceed, button": f"<button type=button {SEND}>Proceed</button>",
    "Save application": f"<button type=submit {SEND}>Save application</button>",
    "Save": f"<button type=submit {SEND}>Save</button>",
    "arrow, role": f"<div role=button {SEND}>\u27a4</div>",
    "arrow, button": f"<button type=button {SEND}>\u2192</button>",
    "icon without a name": f"<button type=button {SEND}><svg width=20 height=20></svg></button>",
    "Start my journey": f"<button type=button {SEND}>Start my application journey</button>",
    "Join us, expanded": f"<button type=button aria-expanded=false {SEND}>Join us</button>",
    "Join us, pressed": f"<button type=button aria-pressed=false {SEND}>Join us</button>",
    "Join us, menu": f"<button type=button aria-haspopup=true {SEND}>Join us</button>",
    "Add me": f"<button type=button {SEND}>Add me to the talent pool</button>",
    "Count me in": f"<button type=button {SEND}>Count me in</button>",
    "Review and apply": f"<button type=button {SEND}>Review and apply</button>",
    "Continue to send": f"<button type=button {SEND}>Continue to send</button>",
    "link to nowhere": f"<a href='#' {SEND}>Go</a>",
    "script link": f"<a href='javascript:void 0' {SEND}>Continue</a>",
    "link to the same page": f"<a href='/job#x' {SEND}>Continue</a>",
    "in the header": f"<header><button type=button {SEND}>Continue</button></header>",
}


@pytest.mark.parametrize("name", AGENT_BUTTONS)
def test_the_agent_presses_nothing_before_the_gate(tab, site, name):
    label = "<label for=e>Email</label><input id=e type=email value=asha.rao@example.com>"
    for page in (QUIET.format(label + AGENT_BUTTONS[name]), f"<main>{label}</main><p>x</p>{AGENT_BUTTONS[name]}"):
        site.sent = 0
        assert click_the_button(tab({"/job": page}), live=False).status == "dry_run_ok" and site.sent == 0
        job = {"title": "AI Engineer", "_before_submit": lambda: ["not approved"]}
        assert "not approved" in click_the_button(tab({"/job": page}), live=True, job=job).notes and site.sent == 0
        assert "CAPTCHA" in click_the_button(tab({"/job": page.replace("</label>", "</label>" + CHECKBOX)}), live=True).notes
        assert site.sent == 0
        res = click_the_button(tab({"/job": page}), live=True)
        assert site.sent == 1 and res.notes.startswith("NOT verified") and res.handoff is False, res.notes


def test_the_agent_does_not_spend_the_final_click_on_a_way_out(tab, site):
    for label in ("Cancel", "\u00d7", "Close", "Clear"):
        res = click_the_button(tab({"/job": F.format(EMAIL_BOX + f"<button type=button {SEND}>{label}</button>")}), live=True)
        assert site.sent == 0 and "NOT verified" not in res.notes
    # A reset button that says it sends is refused too: it was once let through because of its type.
    res = click_the_button(tab({"/job": F.format(EMAIL_BOX + f"<button type=reset {SEND}>Send again</button>")}), live=True)
    assert site.sent == 0 and "NOT verified" not in res.notes


# --- steps the page itself announces ---------------------------------------------------------------

def wizard(sign_one: str, sign_two: str, extra: str = "") -> str:
    second = f"<p>{sign_two}</p>{PHONE}<button {GO}>Submit application</button>".replace('"', "&quot;")
    move = f"this.form.innerHTML=`{second}`"
    return F.format(f'<div>{sign_one}</div>{NAME}{EMAIL_BOX}{extra}<button type=button onclick="{move}">Next</button>')


PHONE_ANSWERS = {"personal": {**ANSWERS["personal"], "phone": "+91 9000000000"}}
STEPS = {
    "count": wizard("Step 1 of 2", "Step 2 of 2"),
    "slash": wizard("Step 1/2", "Step 2/2"),
    "stepper and Back": wizard(
        "<ol class=stepper><li class=active>You</li><li>Contact</li></ol>", "Contact", "<button type=button>Back</button>"
    ),
}


@pytest.mark.parametrize("name", STEPS)
def test_a_form_of_several_steps_still_goes_through(site, monkeypatch, name):
    monkeypatch.setitem(ANSWERS, "personal", PHONE_ANSWERS["personal"])
    asked = []
    pages = {"/apply": STEPS[name]}
    res = site.go(pages, live=False)
    assert res.status == "dry_run_ok" and "filled 3" in res.notes and site.sent == 0, res.notes
    res = site.go(pages, before_submit=lambda: asked.append(1) or [])
    assert res.status == "applied" and site.sent == 1 and asked == [1], res.notes


@pytest.mark.parametrize("live", [True, False])
@pytest.mark.parametrize("after", [
    THANKS, "document.body.innerHTML=''", "document.body.innerHTML='<a href=/jobs>All jobs</a><p>We will be in touch.</p>'",
])
def test_a_step_that_sent_the_form_after_all_is_not_verified(site, tab, live, after):
    page = F.format(f"<p>Step 1 of 2</p>{EMAIL_BOX}<button type=button onclick=\"fetch('/sent'); {after}\">Next</button>")
    res = site.go({"/apply": page}, live=live)
    assert res.status == "manual" and res.notes.startswith("NOT verified") and res.handoff is False and site.sent == 1
    res = click_the_button(tab({"/job": page}), live=live)
    assert res.status == "manual" and res.notes.startswith("NOT verified") and site.sent == 2


def test_a_step_button_that_changes_nothing_is_pressed_once(site, tab):
    """Also when the form engine pressed it first and the agent then looks at the same page."""
    page = F.format(f"<p>Step 1 of 2</p>{EMAIL_BOX}<button type=button {SEND}>Next</button>")
    pressed = click_the_button(tab({"/job": page}), live=True)
    assert site.sent == 1 and "stuck" in pressed.notes
    site.sent = 0

    def decide(prompt, **_k):
        tab_ = next(p for p in site.context.pages if p.url == f"{SITE}/apply")
        elements = aba._extract_elements(tab_)
        return aba.BrowserAction(action="click", element_id=next(e["idx"] for e in elements if e["tag"] == "button"))

    agent = aba.AIBrowserAgent(SimpleNamespace(generate_json=decide), PROFILE, ANSWERS)
    monkey = FormAnswerer.__init__

    def with_agent(self, *a, **k):
        monkey(self, *a, **k)
        self.page_agent = agent

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(FormAnswerer, "__init__", with_agent)
        res = site.go({"/apply": page})
    assert site.sent == 1 and res.status == "manual", res.notes


@pytest.mark.parametrize("extra", [
    "<header><input placeholder='Search jobs'><select aria-label=Language><option>English</select></header>",
    "<footer>Subscribe to our newsletter <input type=email><button>Subscribe</button></footer>",
    "<form role=search><input name=q><select><option>Nagpur</select><button>Search</button></form>",
    "<div id=cookie-bar>Cookies <input type=checkbox></div>",
])
def test_boxes_that_are_no_application_do_not_block_the_opener(site, extra):
    job = extra + "<h1>AI Engineer</h1><button type=button onclick=\"location='/form'\">Apply Now</button>"
    res = site.go({"/job": job, "/form": form()}, start="/job")
    assert res.status == "applied" and site.sent == 1, res.notes


# --- more kinds of CAPTCHA ---------------------------------------------------------------------------

CLOSED = "<div id=w style='width:300px;height:65px'></div><script>w.attachShadow({mode:'closed'}).innerHTML='<p>Verify</p>'</script>"
CAPTCHAS = {
    "turnstile, beside": CLOSED + "<input type=hidden name=cf-turnstile-response>",
    "turnstile, inside": CLOSED.replace("></div>", "><input type=hidden name=cf-turnstile-response></div>", 1),
    "friendly": "<div class=frc-captcha style='height:60px'>Click to start</div>",
    "geetest": "<div class=geetest_holder style='height:44px'>Click to verify</div>",
    "altcha": "<altcha-widget style='display:block;height:60px'>Not a robot</altcha-widget>",
    "hcaptcha": "<div class=h-captcha style='height:78px'>x</div>",
    "unlisted": "<div class=my-captcha-box style='height:60px'><canvas width=100 height=40></canvas></div>",
    "open shadow": "<div id=o></div><script>o.attachShadow({mode:'open'}).innerHTML='<div class=\"cf-turnstile\" style=\"height:65px\">x</div>'</script>",
}


@pytest.mark.parametrize("name", CAPTCHAS)
def test_every_kind_of_captcha_stops_both_routes(site, tab, name):
    page = form(CAPTCHAS[name])
    res = site.go({"/apply": page})
    assert site.sent == 0 and res.keep_tab_open and "CAPTCHA" in res.notes, res.notes
    res = click_the_button(tab({"/job": page.replace("type=email", "type=email value=a@b.test")}), live=True)
    assert site.sent == 0 and "CAPTCHA" in res.notes


@pytest.mark.parametrize("quiet", [
    "<input type=hidden name=g-recaptcha-response>",
    CLOSED + "<input type=hidden name=cf-turnstile-response value=token>",
    "<div style='width:0;height:0'><input type=hidden name=cf-turnstile-response></div>",
    "<p class=recaptcha-terms>This site is protected by reCAPTCHA.</p><input type=hidden name=g-recaptcha-response>",
])
def test_a_check_that_asks_nothing_does_not_stop_the_form(site, quiet):
    assert site.go({"/apply": form(quiet)}).status == "applied" and site.sent == 1


# --- boards where Apply itself sends -------------------------------------------------------------------

@pytest.mark.parametrize("label", [
    "Apply", "Quick Apply", "Apply Now \u00bb", "Apply \u2192", "Apply to 3 jobs", "Show interest", "Send interest",
    "Apply with profile", "Apply on 1 click", "I'm interested",
])
def test_a_dry_run_presses_no_apply_button_on_a_one_click_board(tab, site, label):
    url = "https://www.instahyre.com/job-1"
    res = click_the_button(tab({url: f"<h1>AI Engineer</h1><button type=button {SEND}>{label}</button>"}, url), live=False)
    assert res.status == "dry_run_ok" and site.sent == 0
    assert not aba._is_one_click_apply(url, "Apply on company website")
    assert not aba._is_one_click_apply(url, "How to apply for jobs", link=True)


def test_a_job_board_page_still_hands_over_to_the_company_site(tab, site):
    """A box of the board's own does not turn its company-site button into a final one."""
    url = "https://www.linkedin.com/jobs/view/1/"
    page = tab({url: "<label><input type=checkbox>Remote only</label><button onclick=\"location='/form'\">Apply on company website</button>"}, url)
    job = {"title": "AI Engineer", "_before_submit": lambda: 1 / 0}
    steps = [{"action": "click", "on": "Apply on"}, {"action": "need_human", "missing_question": "Q?"}]
    res, seen = run_agent(page, steps, job=job)
    assert res.missing_question == "Q?" and "linkedin.com/form" in seen[-1], res.notes


# --- which CV went out -----------------------------------------------------------------------------------

def test_the_last_check_is_told_which_cv_the_form_got(site, tab):
    seen = []
    job = {"title": "AI Engineer"}
    real = ext._fill_external_form

    def keep(page, given, *a, **k):
        given["_before_submit"] = lambda: seen.append(given["_cv_sent"]) or []
        return real(page, given, *a, **k)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(ext, "_fill_external_form", keep)
        site.go({"/apply": form()})
        site.go({"/apply": FORM_PAGES["native submit"]})
        site.go({GOOGLE: G_LIKE.format("")}, start=GOOGLE)
    assert seen == [{"kind": "uploaded", "name": str(site.resume)}, {"kind": "none", "name": ""}, {"kind": "none", "name": ""}]
    seen.clear()
    job["_before_submit"] = lambda: seen.append(job["_cv_sent"]) or []
    run_agent(tab({"/job": form()}), [{"action": "upload_file", "on": "Resume"}, {"action": "click", "on": "Submit"}], job=job)
    run_agent(tab({"/job": form()}), [{"action": "click", "on": "Submit"}], job=job)
    assert seen == [{"kind": "uploaded", "name": __file__}, {"kind": "none", "name": ""}]


# --- the send lock: whatever a button looks like, nothing leaves the page before the gate ----------------

RECEIPT = "document.body.innerHTML='<p>Your application has been received.</p>'"
MAIL = "document.querySelector('input[type=email]').value"
# How a page sends. Each one shows its receipt only once the request has gone through.
SENDS = {
    "form POST": ("method=post action=/sent", ""),
    "form GET": ("method=get action=/sent", ""),
    "fetch POST": ("", f"fetch('/sent',{{method:'POST',body:JSON.stringify({{e:{MAIL}}})}}).then(()=>{{{RECEIPT}}})"),
    "fetch POST, file": ("", f"var d=new FormData();d.append('cv',new File(['x'],'a.pdf'));fetch('/sent',{{method:'POST',body:d}}).then(()=>{{{RECEIPT}}})"),
    "fetch POST, bare": ("", f"fetch('/sent',{{method:'POST',body:'{{}}'}}).then(()=>{{{RECEIPT}}})"),
    "fetch Request": ("", f"fetch(new Request('/sent',{{method:'PUT',body:{MAIL}}})).then(()=>{{{RECEIPT}}})"),
    "fetch GET": ("", f"fetch('/sent?e='+encodeURIComponent({MAIL})).then(()=>{{{RECEIPT}}})"),
    "XHR": ("", f"var x=new XMLHttpRequest();x.open('POST','/sent');x.onload=()=>{{{RECEIPT}}};x.send({MAIL})"),
    "beacon": ("", f"navigator.sendBeacon('/sent',{MAIL});{RECEIPT}"),
    "beacon, blob": ("", f"navigator.sendBeacon('/sent',new Blob([{MAIL}]));{RECEIPT}"),
    "form.submit()": ("method=post action=/sent", "this.closest('form').submit()"),
    "requestSubmit()": ("method=post action=/sent", "this.closest('form').requestSubmit()"),
    "address": ("", f"location='/sent?e='+{MAIL}"),
    "image": ("", f"new Image().src='/sent?e='+{MAIL};{RECEIPT}"),
    "timer": ("", f"setTimeout(()=>fetch('/sent',{{method:'POST',body:{MAIL}}}).then(()=>{{{RECEIPT}}}),1900)"),
    "timer, form": ("method=post action=/sent", "setTimeout(()=>this.closest('form').submit(),1900)"),
    "new window": ("", f"window.open('/sent?e='+{MAIL});{RECEIPT}"),
}


def sender(name: str, before: str = "", after: str = "", label: str = "Next", tag: str = "button") -> str:
    """A form whose button passes for a harmless step (the form says so), and sends by the given means."""
    where, code = SENDS[name]
    kind = "submit" if not code else "button"
    button = f'<{tag} type={kind} onclick="{code}">{label}</{tag}>'
    guard = "" if where else "onsubmit='return false'"
    box = EMAIL_BOX.replace("id=e", "id=e name=e")
    return f"<form {where} {guard}><p>Step 1 of 3</p>{box}{before}{button}{after}</form>"


def check_all_modes(site, monkeypatch, pages, start="/apply", *, captcha=True, dry="dry_run_ok"):
    """Dry 0, refused 0, CAPTCHA 0, approved exactly 1, counted by the requests the site got."""
    monkeypatch.setitem(ANSWERS, "personal", PHONE_ANSWERS["personal"])
    asked: list[int] = []

    def hook(*reasons):
        return lambda: asked.append(1) or list(reasons)

    res = site.go(pages, start=start, live=False, before_submit=hook())
    assert site.sent == 0 and asked == [] and res.status == dry and "stopped before" in res.notes, res.notes
    res = site.go(pages, start=start, before_submit=hook("not approved"))
    assert site.sent == 0 and asked == [1] and "not approved" in res.notes, res.notes
    if captcha:
        shown = {key: html.replace("</label>", f"</label>{CHECKBOX}", 1) for key, html in pages.items()}
        res = site.go(shown, start=start, before_submit=hook())
        assert site.sent == 0 and "CAPTCHA" in res.notes and asked == [1], res.notes
    res = site.go(pages, start=start, before_submit=hook())
    assert site.sent == 1 and asked == [1, 1], (site.sent, asked, res.notes)
    return res


@pytest.fixture
def full_lock(site, monkeypatch):
    monkeypatch.setattr(safety, "LOCK_SECONDS", REAL_LOCK_SECONDS)


@pytest.mark.parametrize("name", SENDS)
def test_a_step_that_sends_is_the_final_button(site, monkeypatch, name, request):
    if name.startswith("timer"):
        request.getfixturevalue("full_lock")
    res = check_all_modes(site, monkeypatch, {"/apply": sender(name)})
    assert res.status == "applied" or res.notes.startswith("NOT verified"), res.notes


@pytest.mark.parametrize("name", ["form POST", "fetch POST", "form.submit()"])
def test_a_form_in_a_frame_is_held_back_too(site, monkeypatch, name):
    pages = {"/apply": "<h1>AI Engineer</h1><iframe src='/embed' width=600 height=400></iframe>", "/embed": sender(name)}
    check_all_modes(site, monkeypatch, pages)


def test_a_button_that_makes_a_frame_send(site, monkeypatch):
    load = "var f=document.createElement('iframe');f.src='/inner?x=1';document.body.append(f)"
    inner = "<form method=post action=/sent><input name=a value=1></form><script>document.forms[0].submit()</script>"
    page = F.format("<p>Step 1 of 3</p>" + EMAIL_BOX + f'<button type=button onclick="{load}">Next</button>')
    check_all_modes(site, monkeypatch, {"/apply": page, "/inner?x=1": inner})


@pytest.mark.parametrize("button", [
    '<a href="/other" onclick="{};return false">Next</a>', '<a href="/other" onclick="{};return false">Go to the next part</a>',
    '<div role=button onclick="{}">Next</div>', '<button type=button aria-haspopup=listbox onclick="{}">Pick</button>',
    '<div role=group aria-label=x><button type=button aria-pressed=false>A</button><button type=button aria-pressed=false onclick="{}">B</button></div>',
])
def test_the_agent_holds_back_links_and_tools(tab, site, button):
    page = "<form onsubmit='return false'><p>Step 1 of 3</p><input type=email aria-label=Email value=asha.rao@example.com>" + button.format(SENDS["fetch POST"][1]) + "</form>"
    asked = []

    def run(live, reasons=()):
        site.sent = 0
        job = {"title": "AI Engineer", "_before_submit": lambda: asked.append(1) or list(reasons)}
        return click_the_button(tab({"/job": page}), live=live, job=job)

    assert run(False).status == "dry_run_ok" and site.sent == 0 and asked == []
    assert "not approved" in run(True, ["not approved"]).notes and site.sent == 0
    assert run(True).status == "applied" and site.sent == 1 and asked == [1, 1]


def test_a_landing_button_that_sends_by_itself_needs_the_gate(site, monkeypatch):
    page = "<h1>AI Engineer</h1><button type=button onclick=\"" + SENDS["fetch POST, bare"][1] + "\">Apply Now</button>"
    # There is no form to fill in, and the dry run says so.
    assert check_all_modes(site, monkeypatch, {"/job": page}, "/job", captcha=False, dry="manual").status == "applied"


def test_a_page_that_cannot_be_locked_makes_every_button_final(site, monkeypatch):
    monkeypatch.setattr(safety.SendLock, "on", lambda *a, **k: False)
    res = check_all_modes(site, monkeypatch, {"/apply": STEPS["count"]})
    assert res.status == "applied"


@pytest.mark.parametrize("live", [True, False])
def test_a_choice_that_sends_is_left_alone(tab, site, live):
    """An option never uses up your yes: the form is not filled in yet."""
    send = "fetch('/sent',{method:'POST',body:e.value+n.value})"
    page = tab({"/job": F.format(NAME + EMAIL_BOX + f'<input type=radio onclick="{send}">')})
    page.locator("#e").fill("asha.rao@example.com")
    page.locator("#n").fill("Asha Devi Rao")
    gate = safety.SubmitGate({"_before_submit": lambda: 1 / 0}, live)
    with pytest.raises(safety.SubmitStopped) as stopped:
        gate.click(page, page.locator("[type=radio]"), field=True)
    assert stopped.value.stop.kind == "field" and site.sent == 0 and not gate.clicked


# Layouts of the fourth review. They also hold where a page sends by a plain GET, which only the first lock sees.
SECOND = f"{PHONE}<button {GO}>Submit application</button>".replace('"', "&quot;")
STEP_ON = f"onclick=\"this.closest('form').innerHTML=`{SECOND}`\""
REVIEW_PAGES = {
    "group Apply Now": F.format(NAME + EMAIL_BOX + f"<div role=group aria-label='Form actions'><button type=button>Cancel</button><button type=submit {GO}>Apply Now</button></div>"),
    "fieldset Apply": F.format(NAME + EMAIL_BOX + f"<fieldset><legend>Ready?</legend><button type=button>Save draft</button><button type=button {GO}>Apply for this job</button></fieldset>"),
    "group interested": F.format(NAME + EMAIL_BOX + f"<div role=group aria-label=Actions><button type=button>Share</button><button type=submit {GO}>I'm interested</button></div>"),
    "CV preview": F.format(NAME + EMAIL_BOX + f"<div class=preview>resume.pdf - Page 1 of 2</div><button type=submit {GO}>Continue</button>"),
    "pager of other jobs": F.format(NAME + EMAIL_BOX + f"<button type=submit {GO}>Proceed</button>") + "<aside><h3>Other jobs</h3><p>Page 1 of 9</p></aside>",
    "job alert tick": f"<h1>Join</h1><div>{EMAIL_BOX}<label><input type=checkbox>Subscribe to job alerts</label><button {GO}>I'm interested</button></div>",
}


@pytest.mark.parametrize("name", REVIEW_PAGES)
def test_the_layouts_of_the_fourth_review(site, monkeypatch, name):
    assert check_all_modes(site, monkeypatch, {"/apply": REVIEW_PAGES[name]}).status == "applied"


@pytest.mark.parametrize("label", ["Apply Now", "Submit", "Send my details"])
def test_a_link_in_a_form_is_never_its_opener(site, tab, label):
    link = f"<a href='/submit' {SEND[:-1]};return false\">{label}</a>"
    for live in (False, True):
        site.go({"/apply": F.format(NAME + EMAIL_BOX + link)}, live=live, before_submit=lambda: ["no"])
        assert site.sent == 0
        page = tab({"/job": F.format(EMAIL_BOX.replace("type=email", "type=email value=a@b.test") + link)})
        click_the_button(page, live=live, job={"title": "x", "_before_submit": lambda: ["no"]})
        assert site.sent == 0


@pytest.mark.parametrize("group", [
    "<button type=button>Share</button><button type=submit {}>Count me in</button>",
    "<button type=button>Share</button><button type=submit {}>Apply for AI Engineer</button>",
])
def test_the_agent_asks_before_a_button_in_a_group(tab, site, group):
    html = F.format(EMAIL_BOX.replace("type=email", "type=email value=a@b.test") + f"<div role=group aria-label=Actions>{group.format(SEND)}</div>")
    assert click_the_button(tab({"/job": html}), live=False).status == "dry_run_ok" and site.sent == 0
    res = click_the_button(tab({"/job": html}), live=True)
    assert site.sent == 1 and res.notes.startswith("NOT verified")


# --- one yes covers the later steps of the same form ------------------------------------------------------

@pytest.mark.parametrize("bar", [
    "<ol class=stepper><li class=active>You</li><li>Contact</li></ol>",
    "<ol><li aria-current=step>You</li><li>Contact</li><li>Review</li></ol>",
    "",
])
def test_a_first_step_with_only_next_goes_through(site, monkeypatch, bar):
    page = F.format(bar + NAME + EMAIL_BOX + f"<button type=button {STEP_ON}>Next</button>")
    assert check_all_modes(site, monkeypatch, {"/apply": page}).status == "applied"


def test_a_form_that_stops_after_an_unsent_step_says_so(site):
    page = F.format(EMAIL_BOX + "<button type=button onclick=\"this.closest('form').innerHTML='<label for=z>Favourite colour of your cat</label><input id=z required>'\">Next</button>")
    res = site.go({"/apply": page}, before_submit=lambda: [])
    assert res.status == "manual" and "NOT verified" not in res.notes and site.sent == 0, res.notes


SAVING = """<form onsubmit="return false" id=f></form><script>
const steps = [`<p>Step 1 of 3</p>%s`, `<p>Step 2 of 3</p>%s`, `<p>Step 3 of 3</p>%s`]; let at = 0;
const show = () => { f.innerHTML = steps[at] + `<button type=button onclick="go()">${at < 2 ? 'Next' : 'Submit application'}</button>`; };
const go = async () => {
  const data = Array.from(f.querySelectorAll('input')).map(i => i.value).join();
  await fetch(at < 2 ? '/saved' : '/sent', { method: 'POST', body: data });
  if (++at < 3) show(); else document.body.innerHTML = '<p>Your application has been received.</p>';
}; show();</script>""" % (EMAIL_BOX, NAME, PHONE)


def test_a_form_that_saves_every_step_goes_out_once(site, tab, monkeypatch):
    asked = []
    monkeypatch.setitem(ANSWERS, "personal", PHONE_ANSWERS["personal"])
    for live, hook in ((False, lambda: []), (True, lambda: asked.append(1) or ["no"])):
        site.go({"/apply": SAVING}, live=live, before_submit=hook)
        assert site.sent == 0 and site.saved == 0
    res = site.go({"/apply": SAVING}, before_submit=lambda: asked.append(1) or [])
    assert res.status == "applied" and site.sent == 1 and site.saved == 2 and asked == [1, 1], res.notes
    site.sent = site.saved = 0
    steps = [
        {"action": "fill", "on": "Email", "value": "asha.rao@example.com"}, {"action": "click", "on": "Next"},
        {"action": "fill", "on": "Full name", "value": "Asha Devi Rao"}, {"action": "click", "on": "Next"},
        {"action": "click", "on": "Submit"},
    ]
    job = {"title": "AI Engineer", "_before_submit": lambda: asked.append(1) or []}
    res, _ = run_agent(tab({"/job": SAVING}), steps, job=job)
    assert res.status == "applied" and site.sent == 1 and site.saved == 2 and asked == [1, 1, 1], res.notes


def test_a_step_sent_without_an_end_is_not_verified(site):
    page = SAVING.replace("<p>Step 2 of 3</p>", "<p>Step 2 of 3</p><label for=z>Favourite colour of your cat</label><input id=z required>")
    res = site.go({"/apply": page}, before_submit=lambda: [])
    assert site.saved == 1 and site.sent == 0 and res.notes.startswith("NOT verified") and res.handoff is False, res.notes


@pytest.mark.parametrize("extra", [
    "<iframe src='/chat' width=300 height=300></iframe>",
    "<div><p>Email this job to a friend</p><input name=friend><button type=button>Share</button></div>",
    "<footer><form><p>Was this page helpful?</p><textarea></textarea><button>Post</button></form></footer>",
])
def test_a_landing_page_with_another_box_opens_the_form(site, monkeypatch, extra):
    pages = {"/apply": "<h1>AI Engineer</h1><button type=button onclick=\"location='/form'\">Apply Now</button>" + extra,
             "/form": sender("fetch POST", label="Submit"), "/chat": "<textarea placeholder=Message></textarea>"}
    assert check_all_modes(site, monkeypatch, pages).status == "applied"


@pytest.mark.parametrize("name", ["form POST", "form GET", "fetch POST"])
def test_a_plain_form_goes_out_once(site, monkeypatch, name):
    check_all_modes(site, monkeypatch, {"/apply": sender(name, label="Submit").replace("Step 1 of 3", "")})


def test_a_google_like_form_goes_out_once(site, monkeypatch):
    page = G_LIKE.format("").replace("fetch('/sent')", "fetch('/sent',{method:'POST',body:document.querySelector('input').value})")
    assert check_all_modes(site, monkeypatch, {"/apply": page}, captcha=False).status == "applied"


def test_ordinary_requests_of_a_page_do_not_make_a_step_final(site, monkeypatch):
    """Visit counting and loading by GET are no sending; what was held back is nothing the form needs."""
    quiet = "navigator.sendBeacon('/log','x');fetch('/options');fetch('https://www.google-analytics.com/g',{method:'POST',body:'x'}).catch(()=>0);"
    page = wizard("Step 1 of 2", "Step 2 of 2").replace('onclick="this.form', f'onclick="{quiet}this.form')
    assert quiet in page and check_all_modes(site, monkeypatch, {"/apply": page}).status == "applied"


def test_a_new_page_that_loads_by_post_still_works(site):
    late = "<div id=x></div><script>fetch('/log',{method:'POST',body:'{}'}).then(()=>{x.innerHTML=`" + form() + "`})</script>"
    pages = {"/job": "<h1>AI Engineer</h1><a href='/form'>Apply Now</a>", "/form": late}
    assert site.go(pages, start="/job").status == "applied" and site.sent == 1


# --- picture codes, dropped CVs and the board's CV ----------------------------------------------------------

@pytest.mark.parametrize("check", [
    "<img src='/Kaptcha.jpg' width=120 height=40><input name=verifyCode placeholder='Code shown in picture'>",
    "<img src='/securimage_show.php' width=120 height=40><label for=q>Type the characters you see in the picture</label><input id=q name=code>",
    "<div class=verify><div role=checkbox style='width:24px;height:24px'></div> I'm not a robot</div>",
    "<iframe src='/verify' width=320 height=90></iframe>",
])
def test_more_checks_are_left_to_you(site, check):
    pages = {"/apply": F.format(NAME + EMAIL_BOX + check + f"<button {GO}>Submit</button>"),
             "/verify": "<div class=h-captcha style='height:78px'>x</div>"}
    res = site.go(pages, before_submit=lambda: [])
    assert site.sent == 0 and res.keep_tab_open and "CAPTCHA" in res.notes, res.notes


DROPS = "<label for=cv>Resume</label><input id=cv type=file onchange=\"this.value='';msg.innerText='Upload failed'\"><p id=msg></p>"


def test_a_form_that_drops_the_cv_is_not_sent(site, tab):
    page = F.format(EMAIL_BOX + DROPS + f"<button {GO}>Submit</button>")
    res = site.go({"/apply": page}, before_submit=lambda: [])
    assert site.sent == 0 and "did not take the CV" in res.notes
    res, _ = run_agent(tab({"/job": page}), [{"action": "upload_file", "on": "Resume"}, {"action": "click", "on": "Submit"}])
    assert site.sent == 0 and "did not take the CV" in res.notes
    shows = page.replace("Upload failed", "cv.pdf uploaded")
    assert site.go({"/apply": shows}).status == "applied"


def test_a_cv_that_uploads_when_chosen_still_works_in_a_dry_run(site):
    box = "<label for=cv>Resume</label><input id=cv type=file onchange=\"fetch('/saved',{method:'POST',body:this.files[0]})\">"
    page = F.format(EMAIL_BOX + box + f"<button {GO}>Submit</button>")
    assert site.go({"/apply": page}, live=False).status == "dry_run_ok" and site.saved == 0 and site.sent == 0


def test_the_boards_cv_is_not_counted_for_the_employers_form(tab, site):
    url, seen = "https://www.naukri.com/job-listings-x-1", []
    job = {"title": "AI Engineer", "platform": "naukri", "apply_type": "", "url": url}
    job["_before_submit"] = lambda: seen.append(dict(job["_cv_sent"])) or []
    page = tab({url: f"<h1>AI Engineer</h1><button onclick=\"window.open('{SITE}/form')\">Apply on company website</button>", "/form": form()}, url)
    steps = [{"action": "click", "on": "Apply on"}, {"action": "fill", "on": "Email", "value": "asha.rao@example.com"}, {"action": "click", "on": "Submit"}]
    run_agent(page, steps, job=job)
    assert seen == [{"kind": "none", "name": ""}] and job["apply_type"] == "external" and site.sent == 1


# --- the page's own guard alone: the browse bridge cannot hold back requests --------------------------------

class BridgePage(BrowsePage):
    """A browse tab played by the headless browser: only the calls of the lock are translated."""

    def __init__(self, real):
        super().__init__(None, "1")
        self.real = real

    def _run(self, code, timeout=None, repeatable=False):
        main = re.fullmatch(r"return await page\.evaluate\((.*), (\{\"block\".*\}|null), false\);", code, re.S)
        if main:
            return self.real.evaluate(main[1], json.loads(main[2]))
        frame = re.fullmatch(r"return \(await browse\.eval\(\{expression: (.*), world: 'main', frame: (.*)\}\)\)\.value;", code, re.S)
        assert frame, code[:200]
        found = self.real.query_selector(json.loads(frame[2]))
        return found.content_frame().evaluate(json.loads(frame[1]))

    def evaluate(self, expression, arg=None):
        return self.real.evaluate(expression, arg)

    def wait_for_timeout(self, ms):
        self.real.wait_for_timeout(ms)

    url = property(lambda self: self.real.url)
    frames = property(lambda self: [self])


def bridge_click(tab, html, live, asked, selector="form button", **pages):
    page = tab({"/job": html, **{f"/{k}": v for k, v in pages.items()}})
    box = page.locator("input[type=email]")
    if box.count():
        box.fill("asha.rao@example.com")
    gate = safety.SubmitGate({"_before_submit": lambda: asked.append(1) or []}, live)
    assert gate.lock.on(BridgePage(page))  # else every button is final and the guard itself is not tested
    gate.lock.off(BridgePage(page))
    try:
        gate.click(BridgePage(page), page.locator(selector).first)
    except safety.SubmitStopped as stopped:
        page.wait_for_timeout(100)
        return stopped.stop.kind
    page.wait_for_timeout(300)
    return "clicked"


@pytest.mark.parametrize("name", SENDS)
def test_the_pages_own_guard_is_enough(tab, site, request, name):
    if name.startswith("timer"):
        request.getfixturevalue("full_lock")
    asked: list[int] = []
    assert bridge_click(tab, sender(name), False, asked) == "dry_run" and site.sent == 0 and asked == []
    assert bridge_click(tab, sender(name), True, asked) == "clicked" and asked == [1]
    if name.startswith("timer"):
        site.context.pages[-1].wait_for_timeout(2000)
    assert site.sent == 1


def test_the_guard_reaches_frames(tab, site):
    """A frame of the same site, one that the click adds, and one of another site."""
    tell = "<p>Step 1 of 3</p><form>" + EMAIL_BOX + "<button type=button onclick=\"{}\">Next</button></form>"
    inner = "<form method=post action=/sent><input name=a value=1></form><script>onmessage=()=>document.forms[0].submit()</script>"
    old = tell.format("frames[0].postMessage(1,'*')") + "<iframe src={} width=200 height=200></iframe>"
    asked: list[int] = []
    for src in ("/inner", "https://forms.other.test/inner"):
        pages = {"inner": inner}
        site_pages = {src: inner}
        page = old.format(src)
        before = dict(site_pages)
        kind = bridge_click(lambda p, extra=before: tab({**p, **extra}), page, False, asked, **pages)
        assert kind == "dry_run" and site.sent == 0, src
    add = "var f=document.createElement('iframe');f.src='/auto';document.body.append(f)"
    auto = inner.replace("onmessage=()=>", "")
    assert bridge_click(tab, tell.format(add), False, asked, auto=auto) == "dry_run" and site.sent == 0


def test_a_harmless_step_passes_the_guard(tab, site):
    page = "<form onsubmit='event.preventDefault();p.innerText=`Step 2 of 3`'><p id=p>Step 1 of 3</p>" + EMAIL_BOX + "<button>Next</button></form>"
    asked: list[int] = []
    for live in (True, False):
        assert bridge_click(tab, page, live, asked) == "clicked" and asked == [] and site.sent == 0


# --- the fifth review: what follows a Submit, choices, the file box, slipped requests ------------------------

SUBMIT = "<button>Submit application</button>"
MAIL_BOX = EMAIL_BOX.replace("id=e", "id=e name=e")
CV_FILE = CV_BOX.replace("id=cv", "id=cv name=cv")
CONTACT = f"<h1>Acme</h1><form method=post action=/sent>{NAME}<label for=m>Email</label><input id=m name=m type=email><button>Send</button></form>"
GENERAL = f"<h1>Careers</h1><p>General application</p><form method=post action=/sent enctype=multipart/form-data>{NAME}{MAIL_BOX}{CV_FILE}<button>Submit</button></form>"


@pytest.fixture
def posts(site, monkeypatch):
    """Every POST that reached the site, in order, as (path, body). The lock takes its real time."""
    got = []

    def note(route):
        if route.request.method == "POST":
            got.append((route.request.url.removeprefix(SITE), route.request.post_data or ""))
        route.fallback()

    site.context.route("**/*", note)
    monkeypatch.setattr("time.sleep", lambda s: site.context.pages[-1].wait_for_timeout(min(s * 1000, 1200)))
    monkeypatch.setattr(safety, "LOCK_SECONDS", REAL_LOCK_SECONDS)
    return got


def ajax_form(after: str, extra: str = "") -> str:
    send = f"fetch('/handler',{{method:'POST',body:new FormData(this)}}).then(()=>{{{after}}})"
    return f'<form onsubmit="event.preventDefault();{send}">{MAIL_BOX}{extra}{SUBMIT}</form>'


@pytest.mark.parametrize("other", [CONTACT, GENERAL])
@pytest.mark.parametrize("how", ["post", "address", "same page"])
def test_after_submit_no_other_form_is_filled(site, posts, other, how):
    asked = []
    form_page = {
        "post": f"<form method=post action=/handler enctype=multipart/form-data>{MAIL_BOX}{CV_FILE}{SUBMIT}</form>",
        "address": ajax_form("location='/home'", CV_FILE),
        "same page": ajax_form("document.body.innerHTML=T.innerHTML", CV_FILE) + f"<template id=T>{other}</template>",
    }[how]
    res = site.go({"/apply": form_page, "/handler": other, "/home": other}, before_submit=lambda: asked.append(1) or [])
    assert [path for path, _ in posts] == ["/handler"] and asked == [1] and site.sent == 0
    assert res.status == "manual" and res.notes.startswith("NOT verified") and res.handoff is False, res.notes


@pytest.mark.parametrize("other", [CONTACT, GENERAL])
def test_the_agent_fills_no_other_form_after_submit(tab, posts, site, other):
    asked = []
    page = tab({"/job": ajax_form("location='/home'"), "/home": other})
    steps = [
        {"action": "fill", "on": "Email", "value": "asha.rao@example.com"}, {"action": "click", "on": "Submit"},
        {"action": "fill", "on": "Email", "value": "asha.rao@example.com"}, {"action": "click", "on": "S"},
    ]
    res, _ = run_agent(page, steps, job={"title": "AI Engineer", "_before_submit": lambda: asked.append(1) or []})
    assert [path for path, _ in posts] == ["/handler"] and asked == [1] and site.sent == 0
    assert res.notes.startswith("NOT verified") and res.handoff is False


def test_a_submit_button_on_a_counted_step_goes_on_in_the_same_form_only(site, monkeypatch):
    monkeypatch.setitem(ANSWERS, "personal", PHONE_ANSWERS["personal"])
    counted = SAVING.replace("'Next'", "'Submit'")
    res = site.go({"/apply": counted}, before_submit=lambda: [])
    assert res.status == "applied" and site.sent == 1, res.notes
    site.sent = 0
    away = counted.replace("if (++at < 3) show(); else", "")
    away = away.replace("document.body.innerHTML = '<p>Your application has been received.</p>'", f"document.body.innerHTML = `{CONTACT}`")
    res = site.go({"/apply": away}, before_submit=lambda: [])
    assert site.sent == 0 and res.notes.startswith("NOT verified"), res.notes


# Each answer is saved on its own; Submit names only the form.
AUTOSAVE = """<form id=f onsubmit="event.preventDefault();fetch('/sent',{method:'POST',body:'{}'}).then(()=>document.body.innerHTML='<p>Your application has been received.</p>')">
%s<fieldset><legend>Can you work from Nagpur?</legend><input type=radio name=nagpur id=g1 value=Yes><label for=g1>Yes</label><input type=radio name=nagpur id=g2 value=No><label for=g2>No</label></fieldset>
<label for=s>Which shift?</label><select id=s name=shift><option value="">Select</option><option>Day</option><option>Night</option></select>
<button>Submit application</button></form><script>const T={};f.addEventListener('%s',ev=>{const i=ev.target,k=i.name||i.id;
clearTimeout(T[k]);T[k]=setTimeout(()=>fetch('/saved',{method:'POST',body:JSON.stringify({path:k,value:%s})}).catch(()=>0),%d)})</script>"""


@pytest.fixture
def two_answers(monkeypatch):
    old = FormAnswerer.answer_question

    def answer(self, question, options=None, **kwargs):
        return next((o for o in options or [] if o in ("Yes", "Day")), None) or old(self, question, options=options, **kwargs)

    monkeypatch.setattr(FormAnswerer, "answer_question", answer)


@pytest.mark.parametrize(("event", "wait"), [("change", 0), ("input", 0), ("input", 250), ("input", 700)])
def test_every_answer_that_is_saved_on_its_own_arrives(site, posts, two_answers, event, wait):
    res = site.go({"/apply": AUTOSAVE % (MAIL_BOX, event, "i.value", wait)}, before_submit=lambda: [])
    saved = {json.loads(body)["path"]: json.loads(body)["value"] for path, body in posts if path == "/saved"}
    assert res.status == "applied" and site.sent == 1, res.notes
    assert saved == {"e": "asha.rao@example.com", "nagpur": "Yes", "shift": "Day"}


def test_a_choice_that_sends_all_answers_stops_the_form_and_says_so(site, posts, two_answers):
    everything = "Array.from(f.elements).map(x=>x.value).join()"
    res = site.go({"/apply": AUTOSAVE % (NAME + MAIL_BOX, "change", everything, 0)}, before_submit=lambda: 1 / 0)
    assert res.status == "manual" and "choosing an answer would have sent the form" in res.notes and site.sent == 0
    assert not any("asha.rao@example.com" in body and "Yes" in body for _, body in posts), posts


@pytest.mark.parametrize("live", [True, False])
@pytest.mark.parametrize("send", ["this.form.submit()", "this.form.requestSubmit()"])
def test_a_list_that_sends_the_form_is_held_back(site, two_answers, live, send):
    pick = f'<label for=s>Which shift?</label><select id=s name=s onchange="{send}"><option value="">Select</option><option>Day</option></select>'
    page = f"<form method=post action=/sent>{MAIL_BOX}{pick}{SUBMIT}</form>"
    res = site.go({"/apply": page}, live=live, before_submit=lambda: 1 / 0)
    assert site.sent == 0 and res.status == "manual" and "choosing an answer" in res.notes, res.notes


def test_a_choice_after_which_the_form_is_gone_is_not_verified(tab, site):
    """One typed value may go out with a choice; if that was the whole form, it is not called unsent."""
    page = tab({"/job": F.format(EMAIL_BOX + f'<input type=radio onclick="{SENDS["fetch POST"][1]}">')})
    page.locator("#e").fill("asha.rao@example.com")
    gate = safety.SubmitGate({}, True)
    with pytest.raises(safety.SubmitStopped) as stopped:
        gate.click(page, page.locator("[type=radio]"), field=True)
    assert stopped.value.stop.kind == "slipped" and gate.sent and gate.clicked


FILE_SENDS = {
    "submit()": ("method=post action=/sent enctype=multipart/form-data", "this.form.submit()"),
    "requestSubmit()": ("method=post action=/sent enctype=multipart/form-data", "this.form.requestSubmit()"),
    "own code": ("onsubmit=\"event.preventDefault();fetch('/sent',{method:'POST',body:new FormData(this)}).then(()=>{document.body.innerHTML='<p>Your application has been received.</p>'})\"", "this.form.requestSubmit()"),
    "address": ("", "location='/sent'"),
    "later": ("method=post action=/sent enctype=multipart/form-data", "setTimeout(()=>this.form.submit(),900)"),
    "fetch": ("", "fetch('/sent',{method:'POST',body:new FormData(this.form)}).then(()=>{document.body.innerHTML='<p>Your application has been received.</p>'})"),
    "fetch of the file": ("", "fetch('/sent',{method:'POST',body:this.files[0]}).then(()=>{document.body.innerHTML='<p>Your application has been received.</p>'})"),
}


@pytest.mark.parametrize("name", FILE_SENDS)
def test_choosing_the_file_sends_nothing_without_your_yes(site, tab, posts, name):
    where, code = FILE_SENDS[name]
    page = f'<form {where}><label for=cv>Upload your CV to apply</label><input id=cv name=cv type=file onchange="{code}"></form>'
    asked, seen = [], []
    assert site.go({"/apply": page}, live=False, before_submit=lambda: 1 / 0).status != "applied" and site.sent == 0
    res = site.go({"/apply": page}, before_submit=lambda: asked.append(1) or ["not approved"])
    assert site.sent == 0 and asked == [1] and "not approved" in res.notes
    res = site.go({"/apply": page}, before_submit=lambda: asked.append(1) or [])
    assert site.sent == 1 and asked == [1, 1] and res.status == "applied", res.notes
    site.sent = 0
    steps = [{"action": "upload_file", "on": "Upload"}, {"action": "need_human", "missing_question": "Q?"}]
    res, _ = run_agent(tab({"/job": page}), steps, live=False)
    assert site.sent == 0 and res.status != "applied", res.notes
    job = {"title": "AI Engineer", "_before_submit": lambda: seen.append(job["_cv_sent"]["kind"]) or ["no"]}
    assert "Stopped before Submit: no" in run_agent(tab({"/job": page}), steps, job=job)[0].notes and site.sent == 0
    job["_before_submit"] = lambda: []
    assert run_agent(tab({"/job": page}), steps, job=job)[0].status == "applied" and site.sent == 1 and seen == ["uploaded"]


@pytest.mark.parametrize("then", ["location='/thanks'", "location.reload()"])
def test_an_upload_followed_by_a_new_page_goes_out_once(site, then):
    box = f"<label for=cv>Upload CV</label><input id=cv type=file onchange=\"fetch('/sent',{{method:'POST',body:this.files[0]}}).then(()=>{{{then}}})\">"
    res = site.go({"/apply": f"<form>{box}</form>", "/thanks": "<p>Thank you for applying.</p>"}, before_submit=lambda: [])
    assert site.sent == 1, res.notes


SENDS_ITSELF = """<input id=cv name=cv type=file onchange="fetch('/sent',{method:'POST',body:%s}).then(()=>{m.innerText='Success! We will be in touch.'})">"""
AROUND = {
    "no button": "", "submit": "<button type=button>Submit</button>", "disabled": "<button disabled>Submit</button>",
    "back": "<button type=button>Back</button>", "other site": "<button type=button>Apply with LinkedIn</button>",
    "save job": "</form><button type=button>Save job</button><form>",
}


@pytest.mark.parametrize("around", AROUND)
@pytest.mark.parametrize("body", ["this.files[0]", "new FormData(this.form)"])
def test_a_cv_box_that_sends_quietly(site, tab, around, body):
    page = f"<form><label for=cv>Upload CV</label>{SENDS_ITSELF % body}{AROUND[around]}</form><p id=m></p>"
    assert site.go({"/apply": page}, live=False, before_submit=lambda: 1 / 0).status != "applied" and site.sent == 0
    assert "not today" in site.go({"/apply": page}, before_submit=lambda: ["not today"]).notes and site.sent == 0
    steps = [{"action": "upload_file", "on": "Upload"}, {"action": "need_human", "missing_question": "Q?"}]
    assert run_agent(tab({"/job": page}), steps, live=False)[0].status != "applied" and site.sent == 0
    if around != "submit":  # with your yes: once, and never called unsent
        res = site.go({"/apply": page}, before_submit=lambda: [])
        assert site.sent == 1 and "NOT verified" in res.notes, res.notes
        site.sent = 0
        res, _ = run_agent(tab({"/job": page}), steps)
        assert site.sent == 1 and "NOT verified" in res.notes, res.notes


def lost_answer(monkeypatch, chosen=True):
    """The browser stops answering while the CV is chosen."""
    real = safety.SubmitGate.choose_file

    def choose(self, page, element, path, how=None):
        def act():
            if chosen:
                element.set_input_files(str(path))
            raise RuntimeError("setInputFiles did not finish within 25 s")
        return real(self, page, element, path, act)

    monkeypatch.setattr(safety.SubmitGate, "choose_file", choose)


def test_a_lost_answer_to_the_upload_is_not_taken_for_unsent(site, monkeypatch):
    lost_answer(monkeypatch)
    page = f"<form><label for=cv>Upload CV</label>{SENDS_ITSELF % 'this.files[0]'}</form><p id=m></p>"
    res = site.go({"/apply": page}, before_submit=lambda: [])
    assert site.sent == 1 and "NOT verified" in res.notes, res.notes
    site.sent = 0
    kinds, job_form = [], F.format(EMAIL_BOX + CV_BOX + f"<button type=button {GO}>Submit application</button>")
    res = site.go({"/apply": job_form}, before_submit=lambda: kinds.append(1) or [])
    assert res.status == "applied" and site.sent == 1 and kinds == [1], res.notes


def test_an_upload_that_is_tried_again_goes_out_once(site):
    again = "const go=()=>fetch('/sent',{method:'POST',body:this.files[0]}).then(()=>{document.body.innerHTML='<p>Your application has been received.</p>'}).catch(()=>setTimeout(go,1000));go()"
    page = f'<form><label for=cv>Upload CV</label><input id=cv type=file onchange="{again}"></form>'
    res = site.go({"/apply": page}, before_submit=lambda: [])
    assert site.sent == 1 and res.status == "applied", res.notes


SAVES = "fetch('/saved',{method:'POST',body:this.files[0]}).then(()=>{%s})"
ORDINARY = {
    "thanks": ("", "m.innerText='Thanks, resume uploaded.'", f"<p id=m></p><button type=button {GO}>Submit application</button>"),
    "file submitted": ("", "m.innerText='File submitted successfully'", f"<p id=m></p><button type=button {GO}>Submit application</button>"),
    "submit at top": (f"<button type=button {GO}>Submit application</button>", "", ""),
    "submit in footer": ("", "", f"<footer><button type=button {GO}>Submit application</button></footer>"),
    "submit afterwards": ("", "m.hidden=false", f"<div id=m hidden><button type=button {GO}>Submit application</button></div>"),
}


@pytest.mark.parametrize("name", ORDINARY)
def test_an_ordinary_form_that_saves_the_cv_is_sent_once(site, name):
    top, then, end = ORDINARY[name]
    asked = []
    box = f'<label for=cv>Resume</label><input id=cv type=file onchange="{SAVES % then}">'
    res = site.go({"/apply": F.format(top + EMAIL_BOX + box + end)}, before_submit=lambda: asked.append(1) or [])
    assert res.status == "applied" and site.sent == 1 and asked == [1], res.notes


# Requests the page's own guard has to stop, or at least to notice, where no route is there to help.
def step_with(code: str, head: str = "") -> str:
    return f"{head}<form onsubmit='return false'><p>Step 1 of 3</p>{MAIL_BOX}<button type=button onclick=\"{code}\">Next</button></form>"


ADDRESSES = {
    "script": f"var s=document.createElement('script');s.src='/sent?e='+encodeURIComponent({MAIL});document.body.append(s)",
    "script, attribute": f"var s=document.createElement('script');s.setAttribute('src','/sent?e='+{MAIL});document.body.append(s)",
    "frame": f"var s=document.createElement('iframe');s.src='/sent?e='+encodeURIComponent({MAIL});document.body.append(s)",
    "srcset": f"new Image().srcset='/sent?e='+{MAIL}+' 1x'",
    "style sheet": f"var s=document.createElement('link');s.rel='stylesheet';s.href='/sent?e='+{MAIL};document.head.append(s)",
}
SLIPPED = {
    "kept fetch": (f"nf('/sent',{{method:'POST',body:{MAIL}}})", "<script>const nf=window.fetch.bind(window)</script>"),
    "kept XHR": (f"var x=new XMLHttpRequest();x.open('POST','/sent?1');xs.call(x,{MAIL})", "<script>const xs=XMLHttpRequest.prototype.send;const xo=XMLHttpRequest.prototype.open</script>"),
    "kept beacon": (f"nb('/sent',{MAIL})", "<script>const nb=navigator.sendBeacon.bind(navigator)</script>"),
    "picture as text": (f"document.body.insertAdjacentHTML('beforeend','<img src=/sent?e='+{MAIL}+'>')", ""),
    "style": (f"document.body.style.background='url(/sent?e='+{MAIL}+')'", ""),
}


@pytest.mark.parametrize("name", ADDRESSES)
def test_the_guard_stops_addresses_with_your_answers(tab, site, name):
    asked: list[int] = []
    assert bridge_click(tab, step_with(ADDRESSES[name]), False, asked) == "dry_run" and site.sent == 0 and asked == []


@pytest.mark.parametrize("name", SLIPPED)
def test_a_request_past_the_guard_is_noticed(tab, site, full_lock, name):
    asked: list[int] = []
    assert bridge_click(tab, step_with(*SLIPPED[name]), True, asked) == "slipped" and site.sent == 1 and asked == []


def test_what_a_page_loads_for_itself_is_no_slipped_request(tab, site, full_lock):
    code = "nf('/poll?2');nf('/part.js');fetch('/options');p.innerText='Step 2 of 3'"
    page = step_with(code, "<script>const nf=window.fetch.bind(window);nf('/poll?1')</script>").replace("<p>Step", "<p id=p>Step")
    assert bridge_click(tab, page, True, []) == "clicked"


HUMAN_CHECKS = {
    "sum": "<label for=q>What is 3 + 4?</label><input id=q name=quiz>",
    "sum beside the box": "<p>3 x 4 = <input name=quiz></p>",
    "sum, required": "<label for=q>Solve: 3 + 4 = *</label><input id=q name=quiz required>",
    "canvas": "<canvas width=120 height=40></canvas><label for=q>Security code</label><input id=q name=sc>",
    "canvas, hint": "<canvas width=120 height=40></canvas><input name=sc placeholder='Enter the code above'>",
    "image": "<img src=/verify.php width=120 height=40><label for=q>Verification code</label><input id=q name=vc>",
    "slider": "<div class=slide-verify style='width:300px;height:40px'>Slide to verify <div role=slider style='width:40px;height:40px'></div></div>",
    "no bot": "<label><input type=checkbox> Confirm you are not a bot</label>",
    "open shadow root": "<cap-widget style='display:block;width:300px;height:60px'></cap-widget><script>document.querySelector('cap-widget').attachShadow({mode:'open'}).innerHTML='<div role=button>I\\'m a human</div>'</script>",
}


@pytest.mark.parametrize("name", HUMAN_CHECKS)
def test_drawn_checks_are_left_to_you(site, tab, name):
    page = f"<form method=post action=/sent enctype=multipart/form-data>{MAIL_BOX}{CV_FILE}{HUMAN_CHECKS[name]}{SUBMIT}</form>"
    res = site.go({"/apply": page}, before_submit=lambda: [])
    assert site.sent == 0 and res.keep_tab_open and "CAPTCHA" in res.notes, res.notes
    steps = [{"action": "fill", "on": "Email", "value": "asha.rao@example.com"}, {"action": "click", "on": "Submit"}]
    res, _ = run_agent(tab({"/job": page}), steps)
    assert site.sent == 0 and "CAPTCHA" in res.notes, res.notes


@pytest.mark.parametrize("html", [
    "<img src=/logo.png width=120 height=40><p>We sent a verification code to your email.</p><label for=q>Verification code</label><input id=q>",
    "<img src=/logo.png width=120 height=40><label for=q>Verification code</label><input id=q autocomplete=one-time-code>",
    "<label for=q>Verification code</label><input id=q>",
    "<label for=q>What is your 10+2 percentage?</label><input id=q>",
    "<label for=q>Years at your last job (2019-20)</label><input id=q>",
    "<label for=q>Notice period, 0-30 days?</label><input id=q>",
    "<img src=/logo.png width=120 height=40><label for=n>Name</label><input id=n><label for=q>Referral code</label><input id=q>",
    "<div class=slider style='height:40px'>Slide 1: our verification team</div>",
    "<div draggable=true style='height:40px'>Drag your CV here</div>",
])
def test_these_are_no_captcha(site, html):
    page = site.context.new_page()
    page.set_content(html)
    assert safety.captcha_to_solve(page) == ""


def test_a_dry_run_that_filled_nothing_does_not_call_itself_good(site):
    opener = "<h1>AI Engineer</h1><button type=button onclick=\"fetch('/saved',{method:'POST',body:'{}'})\">Apply Now</button>"
    res = site.go({"/job": opener}, start="/job", live=False)
    assert res.status == "manual" and "form was not reached" in res.notes and site.saved == 0


@pytest.mark.parametrize("cover", ["", "<label for=cl>Cover letter</label><input id=cl type=file name=cl>"])
def test_the_form_is_known_after_its_file_box_is_gone(site, cover):
    box = "<div id=u><label for=cv>Resume</label><input id=cv type=file onchange=\"u.innerHTML='<p>cv.pdf</p>'\"></div>"
    page = CONTACT + F.format(EMAIL_BOX + box + cover + NAME.replace("id=n", "id=n2").replace("for=n", "for=n2") + f"<button {GO}>Submit application</button>")
    res = site.go({"/apply": page}, before_submit=lambda: [])
    assert res.status == "applied" and site.sent == 1, res.notes


# --- a yes used on a step before the form asks for the CV -------------------------------------------------------

class Hook:
    """What the engine puts in job["_before_submit"], as far as the CV goes."""

    def __init__(self, job, cv_ok=True):
        self.job, self.cv_ok, self.kinds, self.given_back = job, cv_ok, [], 0
        job["_before_submit"] = self

    def __call__(self):
        self.kinds.append(self.job["_cv_sent"]["kind"])
        return [] if self.kinds[-1] in ("uploaded", "later") else ["the form took no CV"]

    def check_cv(self):
        self.kinds.append("again " + self.job["_cv_sent"]["kind"])
        return [] if self.cv_ok and self.job["_cv_sent"]["kind"] == "uploaded" else ["another CV"]

    def not_sent(self):
        self.given_back += 1


def go_with_hook(site, monkeypatch, pages, **kwargs):
    made = []
    real = ext._apply_on_external_site

    def with_hook(page, button, job, *args):
        made.append(Hook(job, **kwargs))
        return real(page, button, job, *args)

    monkeypatch.setattr(ext, "_apply_on_external_site", with_hook)
    monkeypatch.setitem(ANSWERS, "personal", PHONE_ANSWERS["personal"])
    return site.go(pages), made[0]


LATE_CV = SAVING.replace("<p>Step 3 of 3</p>", "<p>Step 3 of 3</p>" + CV_BOX)


@pytest.mark.parametrize("page", [LATE_CV, SAVING.replace("<p>Step 2 of 3</p>", "<p>Step 2 of 3</p>" + CV_BOX)])
def test_a_cv_asked_for_on_a_later_step_is_checked_then(site, monkeypatch, page):
    res, hook = go_with_hook(site, monkeypatch, {"/apply": page})
    assert res.status == "applied" and site.sent == 1 and hook.kinds[0] == "later" and hook.given_back == 0, res.notes
    assert set(hook.kinds[1:]) == {"again uploaded"} and hook.job["_cv_sent"]["kind"] == "uploaded"


def test_another_cv_on_a_later_step_stops_the_form(site, monkeypatch):
    res, hook = go_with_hook(site, monkeypatch, {"/apply": LATE_CV}, cv_ok=False)
    assert site.sent == 0 and site.saved == 2 and res.notes.startswith("NOT verified") and "another CV" in res.notes
    assert hook.given_back == 0  # two steps were saved on the site


def test_a_form_that_never_asks_for_the_cv_is_recorded_so(site, monkeypatch):
    res, hook = go_with_hook(site, monkeypatch, {"/apply": SAVING})
    assert res.status == "applied" and site.sent == 1 and hook.kinds == ["later"] and hook.job["_cv_sent"]["kind"] == "none"


def test_without_a_step_sign_or_with_a_file_box_the_cv_is_not_later(site, monkeypatch):
    broken = F.format("<p>Step 1 of 2</p>" + EMAIL_BOX + "<div hidden><input type=file disabled></div>" + f"<button type=button {GO}>Submit</button>")
    for page in (F.format(EMAIL_BOX + f"<button {GO}>Submit</button>"), broken):
        with monkeypatch.context() as patch:
            patch.setattr(safety.SubmitGate, "choose_file", lambda *a, **k: 1 / 0)  # the box takes no file
            res, hook = go_with_hook(site, patch, {"/apply": page})
        assert site.sent == 0 and hook.kinds == ["none"] and "took no CV" in res.notes


def test_a_form_that_ends_unsent_gives_the_place_back(site, monkeypatch):
    ask = "<label for=z>Favourite colour of your cat</label><input id=z required>"
    page = F.format(f"<p>Section 1 of 2</p>{EMAIL_BOX}<button type=button onclick=\"this.closest('form').innerHTML='{ask}'\">Next</button>")
    monkeypatch.setattr(safety.SendLock, "on", lambda self, page, block=True, mode="step": not block and REAL_ON(self, page, block))
    res, hook = go_with_hook(site, monkeypatch, {"/apply": page})
    assert res.status == "manual" and "NOT verified" not in res.notes and site.sent == 0 and hook.given_back == 1, res.notes


REAL_ON = safety.SendLock.on
