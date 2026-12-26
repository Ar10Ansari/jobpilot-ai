"""Profile sync states only what you configured, and never replaces a choice already on the site.

The adapters run against static mock pages in a headless browser (no network, no account).
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from jobpilot.platforms.naukri import NaukriAdapter
from jobpilot.platforms.wellfound import WellfoundAdapter
from jobpilot.profile_optimizer import ProfileAuditReport, ProfileCopy, optimize_and_fill_profiles
from test_profile_page_scripts import browser  # noqa: F401  (fixture)
from test_streaming_and_profiles import _make_config


def _radios(name: str, values: list[str], checked: str = "") -> str:
    return "".join(
        f'<input type=radio name="{name}" id="{name}--{v}" {"checked" if v == checked else ""}>' for v in values
    )


def _dropdown(input_id: str, options: list[str], selected: str = "") -> str:
    chosen = f'<span class="select__single-value">{selected}</span>' if selected else ""
    offered = "|".join(options)
    return (
        f'<div class="select__control">{chosen}<input id="{input_id}" data-options="{offered}" '
        'onfocus="openMenu(this)" onclick="openMenu(this)"></div>'
    )


# Like react-select, the options exist only while the menu is open.
PICK = """<script>
function openMenu(input) {
  document.querySelectorAll('.menu').forEach(m => m.remove());
  const menu = document.createElement('div'); menu.className = 'menu';
  input.dataset.options.split('|').forEach((text, i) => {
    const o = document.createElement('div'); o.id = `react-select-${input.id}-option-${i}`; o.textContent = text;
    o.onclick = () => { const s = document.createElement('span'); s.className = 'select__multi-value'; s.textContent = text;
      input.parentNode.prepend(s); menu.remove(); };
    menu.append(o);
  });
  input.parentNode.after(menu);
}</script>"""


def _wellfound_pages(filled: bool) -> dict[str, str]:
    yn = ["true", "false"]
    roles = ["Data Engineer", "Backend Engineer", "Machine Learning Engineer"]
    return {
        "edit": PICK
        + _dropdown("react-select-form-input--primaryRole-input", roles, "Designer" if filled else "")
        + _dropdown("react-select-form-input--roleIds-input", roles, "Designer" if filled else ""),
        "preferences": _radios("form-input--requireSponsorship", yn, "false" if filled else "")
        + _radios("form-input--usAuthorized", yn, "true" if filled else "")
        + _radios("form-input--618157", ["very_interested", "interested", "not_interested"]),
        "culture": PICK
        + f'<textarea id="form-input--criteria">{"my own words" if filled else ""}</textarea>'
        + _radios("form-input--1", ["638172"])
        + _dropdown("react-select-form-input--11-input", ["Developer Tools", "Enterprise Software"], "Games" if filled else ""),
    }


_STATE = """() => ({
  picked: [...document.querySelectorAll('[class*="-value"]')].map(e => e.textContent),
  checked: [...document.querySelectorAll('input:checked')].map(e => e.id),
  goal: document.querySelector('textarea')?.value || '' })"""


def _run_wellfound(browser, filled: bool, answers: dict, config: dict) -> tuple[dict, str]:
    pages = _wellfound_pages(filled)
    page = browser.new_page()
    seen: dict[str, dict] = {}
    real_goto = page.goto

    def goto(url: str, **_):
        _snapshot()
        name = url.rstrip("/").rsplit("/", 1)[-1]
        page.route(url, lambda route: route.fulfill(content_type="text/html", body=pages[name]))
        real_goto(url)
        page.current = name

    def _snapshot() -> None:
        if getattr(page, "current", ""):
            seen[page.current] = page.evaluate(_STATE)

    page.goto = goto
    adapter = WellfoundAdapter()
    with patch("jobpilot.platforms.wellfound.check_page_safety"), patch.object(adapter, "_ensure_logged_in"):
        _, msg = adapter.fill_profile(
            page, {}, fields=["roles", "preferences", "culture"], answers=answers, config=config
        )
    _snapshot()
    page.close()
    return seen, msg


ANSWERS = {
    "logistics": {"require_us_visa_sponsorship": "Yes", "work_authorization_us": "No"},
    "wellfound": {"career_goal": "Backend work", "markets": ["Developer Tools"]},
}
CONFIG = {"search": {"roles": ["Backend Engineer", "Data Engineer"]}}


def test_wellfound_writes_only_what_was_configured(browser) -> None:
    seen, _ = _run_wellfound(browser, filled=False, answers=ANSWERS, config=CONFIG)

    assert sorted(seen["edit"]["picked"]) == ["Backend Engineer", "Backend Engineer", "Data Engineer"]
    assert seen["preferences"]["checked"] == ["form-input--requireSponsorship--true", "form-input--usAuthorized--false"]
    assert seen["culture"] == {"picked": ["Developer Tools"], "checked": [], "goal": "Backend work"}


def test_wellfound_skips_everything_when_unset(browser) -> None:
    # A non-US home country and India-only visa answers say nothing about the US.
    answers = {"personal": {"country": "India"}, "logistics": {"require_visa_sponsorship": "No"}}
    seen, msg = _run_wellfound(browser, filled=False, answers=answers, config={})

    assert all(not s["picked"] and not s["checked"] and not s["goal"] for s in seen.values()), seen
    assert "Updated Wellfound sections: []" in msg


def test_wellfound_never_replaces_choices_already_on_the_site(browser) -> None:
    seen, msg = _run_wellfound(browser, filled=True, answers=ANSWERS, config=CONFIG)

    assert seen["edit"]["picked"] == ["Designer", "Designer"]
    assert seen["preferences"]["checked"] == ["form-input--requireSponsorship--false", "form-input--usAuthorized--true"]
    assert seen["culture"] == {"picked": ["Games"], "checked": [], "goal": "my own words"}
    assert "Updated Wellfound sections: []" in msg


def _naukri_page(rows: dict[str, tuple[str, str, str]]) -> str:
    """An IT skills section whose dialog records each save as name|years|months|last used."""
    buttons = "".join(
        f"<button aria-label='Edit {name}' onclick='openRow(\"{name}\",\"{y}\",\"{m}\",\"{last}\")'>edit</button>{name}"
        for name, (y, m, last) in rows.items()
    )
    return f"""<div id=lazyITSkills>IT skills {buttons}<span class=add onclick="openRow('','','','')">Add</span></div>
    <div role=dialog id=dlg hidden>
      <input id=FIELD_SUGGESTER_SKILL_SOFTWARE_NAME placeholder="Skill / Software name">
      <input id=itskills-exp-years-droopeFor readonly onclick="menu(this, ['1 Year','2 Years','3 Years'])">
      <input id=itskills-exp-months-droopeFor readonly onclick="menu(this, ['0 Month','6 Months'])">
      <input id=FIELD-DROPDOWN-LAST-USEDFor readonly onclick="menu(this, ['2024','2025'])">
      <ul id=m></ul><button onclick="save()">Save</button><button onclick="dlg.hidden=true">Cancel</button>
    </div>
    <script>
      window.saved = [];
      const f = [...dlg.querySelectorAll('input')];
      function openRow(...v) {{ f.forEach((el, i) => el.value = v[i]); m.innerHTML = ''; dlg.hidden = false; }}
      function menu(input, items) {{
        m.innerHTML = '';
        items.forEach(t => {{ const li = document.createElement('li'); li.textContent = t;
          li.onclick = () => {{ input.value = t; m.innerHTML = ''; }}; m.append(li); }});
      }}
      function save() {{ saved.push(f.map(el => el.value).join('|')); dlg.hidden = true; }}
    </script>"""


def _run_naukri(browser, rows: dict, answers: dict) -> list[str]:
    page = browser.new_page()
    page.route("**/*", lambda route: route.fulfill(content_type="text/html", body=_naukri_page(rows)))
    adapter = NaukriAdapter()
    profile = {"skills": ["Python", "Prompt Engineering", "Git"]}
    with (
        patch("jobpilot.platforms.naukri.check_page_safety"),
        patch("jobpilot.platforms.naukri.time.sleep"),
        patch.object(adapter, "_ensure_logged_in"),
        patch.object(adapter, "_scroll_profile"),
    ):
        ok, msg = adapter.fill_profile(page, {}, fields=["it_skills"], profile=profile, answers=answers)
    saved = page.evaluate("window.saved || []") if page.url.startswith("http") else []
    page.close()
    return saved


def test_naukri_it_skills_uses_only_the_listed_years(browser) -> None:
    rows = {"Java": ("0 Year", "0 Month", ""), "SQL": ("", "", ""), "Docker": ("0 Year", "6 Months", "2024")}
    skills = {"SQL": 2, "Docker": 3, "Terraform": {"years": 1, "last_used": 2025}, "Rust": "FILL_ME"}

    saved = _run_naukri(browser, rows, {"experience": {"python_years": 3, "skill_years": skills}})

    # SQL: blank row completed, no last-used date invented. Docker: your own entry stays.
    # Terraform: added. Java, Python, Git and the unfilled entry: untouched.
    assert saved == ["SQL|2 Years|0 Month|", "Terraform|1 Year|0 Month|2025"]


def test_naukri_it_skills_does_nothing_without_a_skill_map(browser) -> None:
    rows = {"SQL": ("", "", "")}
    assert _run_naukri(browser, rows, {"experience": {"python_years": 3}}) == []


@pytest.mark.parametrize("unattended", [True, False])
def test_unattended_sync_leaves_wellfound_wishes_alone(tmp_path, unattended: bool) -> None:
    cfg = _make_config(tmp_path)
    report = ProfileAuditReport(
        recommended_copy=ProfileCopy(
            linkedin_headline="h", linkedin_about="a", naukri_headline="h", naukri_summary="s",
            naukri_skills=["Python"], wellfound_bio="b",
        )
    )
    with (
        patch("jobpilot.profile_optimizer.ChromeCDPSession", return_value=MagicMock()),
        patch("jobpilot.profile_optimizer.WellfoundAdapter.read_profile", return_value={}),
        patch("jobpilot.profile_optimizer.audit_and_generate_profile_copy", return_value=report),
        patch("jobpilot.profile_optimizer.WellfoundAdapter.fill_profile", return_value=(True, "ok")) as fill,
    ):
        optimize_and_fill_profiles(cfg, auto_confirm=True, platforms=["wellfound"], unattended=unattended)

    wishes = {"roles", "preferences", "culture"}
    assert wishes & set(fill.call_args.kwargs["fields"]) == (set() if unattended else wishes)
    assert fill.call_args.kwargs["config"] is cfg
