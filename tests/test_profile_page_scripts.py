"""The page scripts behind profile filling, run in a real browser engine on small static pages.

A headless Edge or Chrome with its own empty profile is started for this (never the user's
browser, no debug port, no network). Without one installed these tests are skipped.
"""

from __future__ import annotations

import pytest

import jobpilot.platforms.base as base_mod
import jobpilot.platforms.indeed as indeed_mod
import jobpilot.platforms.internshala as internshala_mod
from jobpilot.platforms.base import click_checked, locate_steady, upload_through_chooser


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
            pytest.skip("no Chromium-based browser to run page scripts in")
        yield found
        found.close()


@pytest.fixture
def page(browser):
    pg = browser.new_page(viewport={"width": 900, "height": 600})
    pg.set_default_timeout(5000)
    yield pg
    pg.close()


LOG = "<script>window.log=[]; addEventListener('click', e => log.push(e.target.id));</script>"


def test_probe_finds_the_exact_visible_uncovered_control_far_down_the_page(page):
    page.set_content(LOG + """<button id=hidden style="display:none">Save</button><div style="height:3000px"></div>
      <button id=long>Save and delete</button><button id=save><b>  Save </b></button><button id=del>Delete</button>""")
    assert click_checked(page, "button", "save") is True
    assert page.evaluate("log")[-1] in ("save", "")  # "" is the <b> inside it
    assert page.evaluate("document.activeElement.id") == "save"
    assert click_checked(page, "button") is False  # three buttons: ambiguous
    assert len(page.evaluate("log")) == 1


def test_probe_refuses_a_covered_control(page):
    page.set_content(LOG + """<button id=save>Save</button><div style="position:fixed;inset:0"></div>""")
    assert locate_steady(page, "#save", tries=2) is None
    assert click_checked(page, "#save", tries=2) is False and page.evaluate("log") == []


MENU = LOG + """<ul id=menu><li role=option id=dl>Download</li><li role=option id=rep>Replace file</li><li role=option id=del>Delete</li></ul>
<script>rep.onclick = () => { const i = document.createElement('input'); i.type = 'file';
  i.onchange = () => { window.got = i.files[0].name; }; i.click(); };</script>"""


def test_guard_swallows_a_stray_click_and_lets_the_upload_through(page, tmp_path):
    cv = tmp_path / "Asha_Rao_Resume.pdf"
    cv.write_bytes(b"%PDF-1.4 test")
    page.set_content(MENU)
    assert page.evaluate(base_mod._CLICK_GUARD_JS, {"sel": '#menu [role="option"]', "text": "Replace file"}) is True
    page.locator("#del").click()
    assert page.evaluate("log") == []  # Delete never heard of it
    page.evaluate(base_mod._CLICK_GUARD_OFF_JS)

    upload_through_chooser(page, '#menu [role="option"]', cv, text="Replace file")
    page.wait_for_function("window.got")
    assert page.evaluate("got") == "Asha_Rao_Resume.pdf"
    page.locator("#dl").click()
    assert page.evaluate("log")[-1] == "dl"  # the guard is gone again


def test_upload_button_is_found_by_the_start_of_its_text(page, tmp_path):
    cv = tmp_path / "cv.pdf"
    cv.write_bytes(b"%PDF-1.4 test")
    page.set_content(LOG + """<button id=up><b>Upload a resume</b><br><small>PDF, .doc or .docx file under 5 MB.</small></button><button>Build a resume</button>
      <script>up.onclick = () => { const i = document.createElement('input'); i.type = 'file'; i.onchange = () => { window.got = i.files[0].name; }; i.click(); };</script>""")
    assert locate_steady(page, "button", "Upload a resume") is None  # the whole text is longer
    upload_through_chooser(page, "button", cv, text="Upload a resume", starts=True)
    page.wait_for_function("window.got")
    assert page.evaluate("got") == "cv.pdf"


def test_preferences_script_separates_filled_and_empty_sections(page):
    page.set_content("""<div data-testid="preferences-tab-panel"><div>
      <section><div><h2>Job titles</h2><button aria-label="Edit job titles"></button></div><div>
        <div data-testid="edit-chip-0">AI Engineer</div><div data-testid="edit-chip-1">LLM Engineer</div></div></section>
      <section><div><h2>Remote</h2><button aria-label="Edit remote preference"></button></div><p>Remote</p><p>Hybrid work</p></section>
      <section><div><h2>Relocation</h2><button aria-label="Add relocation"></button></div></section>
      <section><h2>Availability</h2><div>Available<button role="switch" aria-checked="false"></button></div></section></div></div>""")
    raw = page.evaluate(indeed_mod._PREFERENCES_JS)
    prefs = indeed_mod.parse_indeed_preferences(raw["sections"])
    assert raw["ready"] is False  # Job types is not drawn yet
    page.evaluate("document.querySelector('section').insertAdjacentHTML('afterend', '<section><h2>Job types</h2></section>')")
    assert page.evaluate(indeed_mod._PREFERENCES_JS)["ready"] is True
    assert prefs["job_titles"] == ["AI Engineer", "LLM Engineer"]
    assert prefs["remote"] == ["Remote", "Hybrid work"] and prefs["relocation"] == "" and prefs["available_immediately"] is False
    assert prefs["open_buttons"] == {"job_titles": "Edit job titles", "remote": "Edit remote preference", "relocation": "Add relocation"}


def test_header_contact_and_editor_scripts_read_indeeds_controls(page):
    page.set_content("""<div data-testid="resume-tab-panel"></div><div aria-label="Contact Information">Asha Rao</div>
      <button aria-label="Location">Nagpur, Maharashtra</button><button aria-label="Sourcing status: Hidden"></button>
      <button aria-label="Preview resume cv.pdf"></button><button data-testid="modal-back-button">Back</button>
      <button aria-label="Save this remote preference">Save</button><button aria-label="Delete this remote preference">Delete</button>
      <div role="radio" aria-checked="true">Only remote</div><div role="option" style="display:none">old</div>
      <input data-testid="first-name-input" value="Asha"><button data-testid="contact-info-save">Save</button>""")
    head = page.evaluate(indeed_mod._HEADER_JS)
    assert head["ready"] and (head["name"], head["location"], head["visibility"], head["resume_file"]) == ("Asha Rao", "Nagpur, Maharashtra", "Hidden", "cv.pdf")
    editor = page.evaluate(indeed_mod._EDITOR_JS)
    assert editor["open"] and editor["save_labels"] == ["Save this remote preference"] and editor["options"] == []
    assert editor["radios"] == [{"text": "Only remote", "on": True}]
    form = page.evaluate(indeed_mod._CONTACT_FORM_JS)
    assert form["ready"] and form["first"] == "Asha" and form["last"] is None


def test_resume_script_reads_internshalas_hidden_fields(page):
    page.set_content("""<div id="skills-section"><div class="prefilled-skills-details-row"><input type=hidden id="student_skill_name" value="Python"></div></div>
      <div id="career_objective_9_description">Ships AI.</div>
      <div id="resume-job"><div id="experience_container_7">
        <input type=hidden id="experience_type_job_7" value="job"><input type=hidden id="experience_designation_job_7" value="Freelancer">
        <input type=hidden id="experience_organization_job_7" value="Self-employed"><input type=hidden id="experience_start_date_job_7" value="2024-04-01">
        <input type=hidden id="experience_is_on_going_job_7" value="1"></div></div>
      <div id="resume-project"><div id="project_container_3"><input type=hidden id="project_title_3" value="Roomly"><input type=hidden id="project_start_date_3" value="2025-02"></div></div>
      <input type=hidden id="work_sample_resume_github" value="https://github.com/asha">""")
    got = page.evaluate(internshala_mod._RESUME_JS)
    assert got["ready"] and got["objective"] == "Ships AI." and got["skills"] == ["Python"] and got["open_modals"] == []
    job = got["experience"][0]
    assert (job["designation"], job["organization"], job["start"], job["ongoing"]) == ("Freelancer", "Self-employed", "2024-04-01", True)
    assert got["projects"][0]["title"] == "Roomly" and got["links"] == {"github": "https://github.com/asha", "portfolio": ""}


COOKIE_BUTTONS = "<button id=accept>Accept all</button><button id=reject>Reject all</button>"


def test_cookie_banner_is_only_ever_declined(page):
    page.set_content(LOG + f"<div class=cookie-banner>We use cookies. {COOKIE_BUTTONS}</div>")
    assert base_mod.decline_cookie_banner(page) is True
    assert page.evaluate("log") == ["reject"]


@pytest.mark.parametrize(
    "html",
    [
        "<div class=cookie-banner>We use cookies. <button>Accept all</button><button>Manage</button></div>",
        f"<form><div class=cookie-consent>Cookie research consent {COOKIE_BUTTONS}</div></form>",
        f"<div class=consent>I consent to a background check {COOKIE_BUTTONS}</div>",
        f"<div id=cookie-wrap>Cookie policy <input type=text> {COOKIE_BUTTONS}</div>",
    ],
)
def test_cookie_decline_leaves_everything_else_alone(page, html):
    page.set_content(LOG + html)
    assert base_mod.decline_cookie_banner(page) is False
    assert page.evaluate("log") == []
