"""The opencode browser bridge: Python page/locator calls become `browse execute` scripts."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
from playwright.sync_api import Error as PwError
from playwright.sync_api import TimeoutError as PwTimeout

from jobpilot import browse_bridge as bb


class FakeRunner:
    """Records every script; answers from a queue (default None) and reports tab 77."""

    executable = "browse"

    def __init__(self, answers: list | None = None) -> None:
        self.calls: list[tuple[str, object]] = []
        self.answers = list(answers or [])
        self.opened: set[str] = set()
        self.upload_dir: Path | None = None
        self.group = "jobpilot-test"
        self.keep_open = False

    def new_tab(self, url: str = "about:blank") -> str:
        self.opened.add("77")
        return "77"

    def run(self, code: str, tab=None, timeout_ms: int = 60000, repeatable: bool = False):
        self.calls.append((code, tab))
        self.repeatable = repeatable
        self.timeout_ms = timeout_ms
        value = self.answers.pop(0) if self.answers else None
        return (str(tab) if tab else "77"), value

    @property
    def last(self) -> str:
        return self.calls[-1][0]


def test_locator_chain_builds_playwright_javascript():
    page = bb.BrowsePage(FakeRunner(), tab="5")
    loc = page.locator("button", has_text="Apply").first.locator("span").nth(2)
    assert loc._expr == 'page.locator("button", {hasText: "Apply"}).first().locator("span").nth(2)'
    assert page._runner.calls == []  # building a locator talks to nobody

    filtered = page.locator("li").filter(has=page.locator("a"), has_text=re.compile("apply now", re.I))
    assert filtered._expr == 'page.locator("li").filter({has: page.locator("a"), hasText: new RegExp("apply now", "i")})'
    assert page.get_by_role("button", name="Next", exact=True)._expr == 'page.getByRole("button", {name: "Next", exact: true})'


def test_actions_run_one_script_with_camel_case_options():
    runner = FakeRunner([True, 3, "hello"])
    page = bb.BrowsePage(runner, tab="5")
    assert page.locator("#a").first.is_visible(timeout=1200) is True
    assert runner.last == 'return await page.locator("#a").first().isVisible({timeout: 1200});'
    assert page.locator("p").count() == 3
    assert page.locator("p").last.inner_text() == "hello"
    page.locator("#go").scroll_into_view_if_needed(timeout=500)
    assert "scrollIntoViewIfNeeded({timeout: 500})" in runner.last
    page.goto("https://x.test/job", wait_until="domcontentloaded")
    assert runner.last == 'await page.goto("https://x.test/job", {waitUntil: "domcontentloaded"});'
    assert all(tab == "5" for _code, tab in runner.calls)


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("document.title", "(() => (document.title))"),
        ("() => location.href", "(() => location.href)"),
        ("el => el.value", "(el => el.value)"),
        ("(a, b) => a + b", "((a, b) => a + b)"),
        ("async () => 1", "(async () => 1)"),
        ("function () { return 1; }", "(function () { return 1; })"),
    ],
)
def test_js_function_accepts_expressions_and_functions(source, expected):
    assert bb.js_function(source) == expected


def test_first_goto_adopts_the_new_tab():
    runner = FakeRunner()
    page = bb.BrowsePage(runner)
    assert page.url == "about:blank" and runner.calls == []  # no tab yet: nothing to ask
    page.goto("https://x.test/")
    assert page._tab == "77" and runner.opened == {"77"}
    page.close()
    assert page.is_closed() and runner.opened == set()
    with pytest.raises(PwError, match="closed"):  # a closed page never quietly opens a new tab
        page.locator("a").count()
    assert page.url == "https://x.test/" or page.url == "about:blank"


def test_expect_page_returns_the_tab_the_click_opened():
    runner = FakeRunner([{"popup": "91"}])
    page = bb.BrowsePage(runner, tab="5")
    with page.context.expect_page(timeout=4000) as info:
        page.locator("a.apply").click()
    assert "context.pages()" in runner.last and 'page.locator("a.apply").click()' in runner.last
    assert info.value._tab == "91" and "91" in runner.opened


def test_expect_page_times_out_like_playwright_when_no_tab_opens():
    page = bb.BrowsePage(FakeRunner([{"popup": ""}]), tab="5")
    with pytest.raises(PwTimeout):
        with page.context.expect_page(timeout=400):
            page.locator("a.apply").click()
    assert page._expecting is None


def _completed(stdout: str, code: int = 0):
    return SimpleNamespace(stdout=stdout, stderr="", returncode=code)


@pytest.fixture
def real_runner(monkeypatch, tmp_path):
    exe = tmp_path / "browse.exe"
    exe.write_text("")
    return bb.BrowseRunner(str(exe))


def test_runner_reads_the_tab_and_the_value(real_runner, monkeypatch):
    seen = {}

    def fake_run(cmd, **kwargs):
        seen["cmd"], seen["script"] = cmd, kwargs["input"]
        return _completed('tab: 4242\n\n{"v":{"n":3}}\n\nPage: 1 navigation\n')

    monkeypatch.setattr(subprocess, "run", fake_run)
    assert real_runner.run("return {n: 3};", tab="4242") == ("4242", {"n": 3})
    assert seen["cmd"][1:4] == ["execute", "--file", "-"] and seen["cmd"][-2:] == ["--tab", "4242"]
    assert "return {n: 3};" in seen["script"]


def test_runner_raises_playwright_compatible_errors(real_runner, monkeypatch):
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: _completed('tab: 1\n\nTimeoutError: No element matches "#x"', 1))
    with pytest.raises(PwTimeout):
        real_runner.run("await page.locator('#x').click();", tab="1")
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: _completed("Error: net::ERR_NAME_NOT_RESOLVED", 1))
    with pytest.raises(PwError) as err:
        real_runner.run("await page.goto('https://nope.invalid');")
    assert not isinstance(err.value, PwTimeout) and "ERR_NAME_NOT_RESOLVED" in str(err.value)


def test_upload_is_staged_inside_the_browse_file_root(tmp_path):
    cv = tmp_path / "cv_job_9.pdf"
    cv.write_bytes(b"%PDF-1.4 test")
    root = tmp_path / "root"
    root.mkdir()
    runner = FakeRunner([str(root), None])
    page = bb.BrowsePage(runner, tab="5")
    page.locator("input[type=file]").first.set_input_files(str(cv))
    staged = root / "jobpilot-uploads-jobpilot-test" / "cv_job_9.pdf"
    assert staged.read_bytes() == b"%PDF-1.4 test"
    assert "setInputFiles(" in runner.last and "jobpilot-uploads" in runner.last


def test_session_closes_its_own_tab_group_and_nothing_else(real_runner, monkeypatch, tmp_path):
    commands = []

    def fake_run(cmd, **kwargs):
        commands.append(cmd[1:])
        return _completed("{}")

    monkeypatch.setattr(subprocess, "run", fake_run)
    session = bb.BrowseSession()
    session.runner = real_runner
    real_runner.upload_dir = tmp_path / "staged"
    real_runner.upload_dir.mkdir()
    session.__exit__(None, None, None)
    assert commands == [["tabs", "--action", "close", "--group", real_runner.group]]
    assert not (tmp_path / "staged").exists()


def test_captcha_or_sign_in_sessions_leave_their_tabs_open(real_runner, monkeypatch):
    commands = []
    monkeypatch.setattr(subprocess, "run", lambda cmd, **k: commands.append(cmd) or _completed("{}"))

    class CaptchaOrBlockError(Exception):
        pass

    blocked = bb.BrowseSession()
    blocked.runner = real_runner
    blocked.__exit__(CaptchaOrBlockError, CaptchaOrBlockError("captcha"), None)  # the user clears it in that tab
    sign_in = bb.BrowseSession(keep_tabs=True)
    sign_in.runner = real_runner
    sign_in.__exit__(None, None, None)
    assert commands == []


def test_session_reuses_only_its_own_tabs(real_runner, monkeypatch):
    listing = {"tabs": [
        {"tab": 1, "url": "https://www.naukri.com/x", "group": "another-agent"},
        {"tab": 2, "url": "https://www.naukri.com/y", "lent": True, "group": real_runner.group},
        {"tab": 3, "url": "https://www.naukri.com/z", "group": bb.SIGN_IN_GROUP},
        {"tab": 4, "url": "https://www.linkedin.com/feed/", "group": real_runner.group},
    ]}
    monkeypatch.setattr(subprocess, "run", lambda cmd, **k: _completed(__import__("json").dumps(listing)))
    session = bb.BrowseSession()
    session.runner = real_runner
    # A sign-in tab is not used for applying: its pop-ups would inherit "keep open" and pile up.
    assert session.get_or_open_tab("naukri.com")._tab == ""
    mine = session.get_or_open_tab("linkedin.com")
    assert mine._tab == "4" and mine._last_url == "https://www.linkedin.com/feed/"

    real_runner.group = bb.SIGN_IN_GROUP  # a sign-in session does reuse the sign-in tabs
    assert session.get_or_open_tab("naukri.com")._tab == "3"


def test_exit_also_closes_popups_filed_under_another_group(real_runner, monkeypatch):
    commands = []

    def fake_run(cmd, **kwargs):
        commands.append(cmd[1:])
        # After the group is closed, tab 32 (a pop-up browse filed elsewhere) is still listed.
        return _completed('{"tabs": [{"tab": 32, "group": "jobpilot-signin"}, {"tab": 7, "group": "another-agent"}]}')

    monkeypatch.setattr(subprocess, "run", fake_run)
    session = bb.BrowseSession()
    session.runner = real_runner
    real_runner.opened.update({"31", "32"})
    session.__exit__(None, None, None)
    assert commands[0] == ["tabs", "--action", "close", "--group", real_runner.group]
    assert commands[1] == ["tabs"]  # what is still open
    assert commands[2:] == [["tabs", "--action", "close", "--tab", "32"]]  # only ours, only if still there


def test_a_blocked_run_marks_its_tabs_keep_open(real_runner, monkeypatch):
    import json

    commands, open_ids = [], set()

    def fake_run(cmd, **kwargs):
        args = cmd[1:]
        commands.append(args)
        if args == ["tabs"]:  # the listing: only tabs that are still open
            return _completed(json.dumps({"tabs": [{"tab": 55, "id": name} for name in sorted(open_ids)]}))
        if "--id" in args:
            open_ids.add(args[args.index("--id") + 1])
        return _completed('{"tab": 55}')

    monkeypatch.setattr(subprocess, "run", fake_run)
    session = bb.BrowseSession()
    session.runner = real_runner
    tab = real_runner.new_tab("https://www.naukri.com/")
    name = real_runner.tab_names[tab]
    assert commands[-1][-2:] == ["--id", name] and "--keepOpen" not in commands[-1]
    # A tab that was closed since (by the engine or by hand) must not be asked for again:
    # browse would open a blank tab under that id.
    real_runner.tab_names["99"] = "jobpilot-closed-earlier"
    session.leave_open()  # what the engine calls when a site shows a captcha
    marks = [c for c in commands if "--keepOpen" in c]
    assert marks == [["tabs", "--action", "new", "--id", name, "--keepOpen"]]
    commands.clear()
    session.__exit__(None, None, None)
    assert commands == []  # nothing is closed


def test_tab_ids_are_unique_and_forgotten_when_a_page_closes(real_runner, monkeypatch):
    monkeypatch.setattr(subprocess, "run", lambda cmd, **k: _completed('{"tab": 55}'))
    first = real_runner.new_tab("https://a.test/")
    name_1 = real_runner.tab_names[first]
    real_runner.tab_names.clear()
    real_runner.new_tab("https://b.test/")
    name_2 = next(iter(real_runner.tab_names.values()))
    # Unique for good, not only within one process: sign-in tabs of an earlier run are still open.
    assert name_1 != name_2 and bb.SIGN_IN_GROUP not in name_1
    assert __import__("re").fullmatch(r"[a-z][a-z0-9-]+", name_1)  # what browse accepts as an id

    monkeypatch.setattr(real_runner, "run", lambda code, tab=None, **k: (str(tab), None))
    page = bb.BrowsePage(real_runner, tab="55")
    page.close()
    assert "55" not in real_runner.tab_names and "55" not in real_runner.opened


def test_frame_url_falls_back_to_the_listed_address():
    class Flaky(FakeRunner):
        def run(self, code, tab=None, timeout_ms=60000, repeatable=False):
            if "f.url()" in code and "map" not in code:
                raise bb.BrowseError("the browser stopped answering")
            return super().run(code, tab, timeout_ms, repeatable)

    frames = bb.BrowsePage(Flaky([["https://a.test/", "https://boards.greenhouse.io/f"]]), tab="5").frames
    assert getattr(frames[1], "url", "") == "https://boards.greenhouse.io/f"


def test_long_answers_come_back_through_a_file(real_runner, monkeypatch, tmp_path):
    spilled = tmp_path / "answer.json"
    spilled.write_text('{"v": "' + "x" * 200000 + '"}', encoding="utf-8")
    monkeypatch.setattr(subprocess, "run", lambda cmd, **k: _completed('tab: 9\n\n{"f": ' + __import__("json").dumps(str(spilled)) + "}"))
    assert len(real_runner.run("return document.body.innerText;", tab="9")[1]) == 200000
    assert not spilled.exists()


def test_cut_or_unreadable_answer_is_an_error_not_none(real_runner, monkeypatch):
    monkeypatch.setattr(subprocess, "run", lambda cmd, **k: _completed('tab: 9\n\n{"v":"xxxx (the text shows its start)'))
    with pytest.raises(PwError, match="Unreadable"):
        real_runner.run("return 'x';", tab="9")


def test_page_url_never_raises():
    class Failing(FakeRunner):
        def run(self, code, tab=None, timeout_ms=60000, repeatable=False):
            raise bb.BrowseError("tab is gone")

    assert bb.BrowsePage(Failing(), tab="5").url == "about:blank"


def test_config_driver_selects_the_opencode_browser(monkeypatch):
    from jobpilot.browser import ChromeCDPSession, ChromeNotRunningError, uses_browse
    from jobpilot.config import get_cdp_url

    monkeypatch.delenv("JOBPILOT_BROWSER_DRIVER", raising=False)
    monkeypatch.delenv("CHROME_CDP_URL", raising=False)
    assert get_cdp_url({}) == "http://localhost:9222"
    url = get_cdp_url({"browser": {"driver": "browse", "cdp_url": "http://localhost:9222"}})
    assert uses_browse(url) and not uses_browse("http://localhost:9222")

    class FakeSession:
        def __init__(self, keep_tabs=False):
            self.keep_tabs = keep_tabs

        def __enter__(self):
            return self

        def __exit__(self, *a):
            FakeSession.exited = True

        def get_or_open_tab(self, domain, fallback_url=None, navigate_if_new=True):
            return ("tab-for", domain)

    monkeypatch.setattr(bb, "BrowseSession", FakeSession)
    with ChromeCDPSession(cdp_url=url) as session:
        assert session.get_or_open_tab("naukri.com") == ("tab-for", "naukri.com")
    assert FakeSession.exited is True

    def not_ready(self):
        raise bb.BrowseNotReadyError("no browser")

    monkeypatch.setattr(FakeSession, "__enter__", not_ready)
    with pytest.raises(ChromeNotRunningError, match="opencode browser"):
        ChromeCDPSession(cdp_url=url).__enter__()


def test_frames_are_found_again_by_address_not_only_by_position():
    runner = FakeRunner([["https://jobs.x.test/apply", "about:blank", "https://boards.greenhouse.io/f", "about:blank"]])
    frames = bb.BrowsePage(runner, tab="5").frames
    assert len(frames) == 4
    assert 'f.url() === "https://boards.greenhouse.io/f")[0] || fs[2]' in frames[2]._expr
    assert 'f.url() === "about:blank")[1] || fs[3]' in frames[3]._expr  # second frame with that address
    frames[2].locator("input").count()
    assert runner.last.startswith("return await ((fs) => fs.filter(") and '.locator("input").count()' in runner.last


def test_names_plain_camel_casing_gets_wrong_and_trailing_semicolons():
    assert bb.camel("inner_html") == "innerHTML" and bb.camel("wait_for_url") == "waitForURL"
    assert bb.js_function("window.scrollTo(0, 0);") == "(() => (window.scrollTo(0, 0)))"


def test_only_reads_are_repeated_after_a_relay_hiccup(real_runner, monkeypatch):
    monkeypatch.setattr(bb.time, "sleep", lambda _s: None)
    answers = []

    def fake_run(cmd, **kwargs):
        answers.append(kwargs["input"])
        if len(answers) == 1:
            return _completed("tab: 9\n\nError: count did not finish within 25 s: the browser stopped answering", 1)
        return _completed('tab: 9\n\n{"v": 4}')

    monkeypatch.setattr(subprocess, "run", fake_run)
    assert real_runner.run("return await page.locator('a').count();", tab="9", repeatable=True) == ("9", 4)
    assert len(answers) == 2

    # An action after a long idle gap is preceded by a harmless wake-up read, and is itself sent once.
    answers.clear()
    real_runner.last_ok -= 600
    assert real_runner.run("await page.locator('#submit').click();", tab="9") == ("9", 4)
    # (the fake drops the first request, so the wake-up read is sent twice; the click once)
    assert ["#submit" in a for a in answers] == [False, False, True] and "return 1;" in answers[0]

    answers.clear()
    with pytest.raises(PwError, match="stopped answering"):  # a click is never sent twice
        real_runner.run("await page.locator('#submit').click();", tab="9")
    assert len(answers) == 1

    page = bb.BrowsePage(FakeRunner([1, None]), tab="5")
    page.locator("a").count()
    assert page._runner.repeatable is True
    page.locator("#submit").click()
    assert page._runner.repeatable is False
    for act in (lambda: page.locator("#q").fill("x"), lambda: page.locator("#q").press("Enter"), lambda: page.evaluate("() => 1"),
                lambda: page.locator("select").select_option(label="A"), lambda: page.keyboard.press("Enter")):
        act()
        assert page._runner.repeatable is False
    page.goto("https://x.test/")
    assert page._runner.repeatable is True  # navigating again is harmless


def test_opening_a_tab_is_retried_with_the_same_id(real_runner, monkeypatch):
    monkeypatch.setattr(bb.time, "sleep", lambda _s: None)
    commands = []

    def fake_run(cmd, **kwargs):
        commands.append(cmd[1:])
        if len(commands) < 3:
            return _completed("Could not attach to this tab: attaching timed out", 1)
        return _completed('{"tab": 61}')

    monkeypatch.setattr(subprocess, "run", fake_run)
    assert real_runner.new_tab("https://x.test/") == "61"
    ids = [c[c.index("--id") + 1] for c in commands]
    assert len(commands) == 3 and len(set(ids)) == 1  # never a second tab for the same page


def test_a_failed_click_may_have_landed_unless_browse_says_it_never_started():
    landed = bb.action_may_have_landed

    def from_a_click(exc):
        exc.may_submit = True
        return exc

    for text in (
        "Error: click did not finish within 25 s: the browser stopped answering (the relay or extension may be restarting)",
        "The click was sent, but another extension's popup took over the page before browse heard back",
        "click was cut off when another extension's UI took the debugger; it may already have run",
        "Extension command timed out after 30000ms: Input.dispatchMouseEvent",
        "Unreadable answer from browse: ''",
        "Target crashed: tab 12",
        "some wording browse may add later",
    ):
        assert landed(from_a_click(bb.BrowseError(text))), text
    assert landed(from_a_click(bb.BrowseTimeoutError("Timeout 5000ms exceeded waiting for browse to answer")))

    # browse says the click never started: the page saw nothing.
    for text in (
        'TimeoutError: No element matches selector "#go" (waited 5000 ms)',
        "Can't reach button \"Submit\": div.modal is on top of it at (10, 20)",
        "Ref e12 (button) is hidden (waited 3000 ms for it to become visible)",
        "Could not attach to this tab: attaching timed out",
        "The page did not answer within 10 s while browse set up its helpers",
        "Target page has been closed",
        "Tab 7 is gone (the tab was closed in the browser)",
        'button "Apply" keeps moving (it is animating)',
        'button "Apply" has no visible box to click',
        "The element's document changed while checking it",
        "TimeoutError: button is not visible; waited 2500 ms",
    ):
        assert not landed(from_a_click(bb.BrowseError(text))), text

    # Not from a click or key press (a read, a wait, navigation, typing): never "may have landed".
    assert not landed(bb.BrowseError("goto did not finish within 25 s: the browser stopped answering"))
    assert not landed(RuntimeError("anything from another driver"))


def test_only_click_and_key_press_errors_are_marked():
    class Failing(FakeRunner):
        def run(self, code, tab=None, timeout_ms=60000, repeatable=False):
            raise bb.BrowseError("Error: did not finish within 25 s: the browser stopped answering")

    page = bb.BrowsePage(Failing(), tab="5")
    marked = {}
    for name, act in (
        ("click", lambda: page.locator("#go").click()),
        ("press", lambda: page.locator("#q").press("Enter")),
        ("keyboard", lambda: page.keyboard.press("Enter")),
        ("fill", lambda: page.locator("#q").fill("x")),
        ("scroll", lambda: page.locator("#q").scroll_into_view_if_needed()),
        ("goto", lambda: page.goto("https://x.test/")),
        ("count", lambda: page.locator("#q").count()),
    ):
        with pytest.raises(bb.BrowseError) as caught:
            act()
        marked[name] = bb.action_may_have_landed(caught.value)
    assert marked == {"click": True, "press": True, "keyboard": True, "fill": False, "scroll": False, "goto": False, "count": False}


class _AddressFails(FakeRunner):
    """Every read of the tab's address fails; everything else answers."""

    def run(self, code, tab=None, timeout_ms=60000, repeatable=False):
        if "page.url()" in code:
            raise bb.BrowseError("Error: the browser stopped answering")
        return super().run(code, tab, timeout_ms, repeatable)


def test_goto_target_is_never_reported_as_the_address():
    page = bb.BrowsePage(_AddressFails(), tab="5")
    page._last_url = "https://www.linkedin.com/login"  # the last address actually read
    page.goto("https://www.linkedin.com/feed/")  # the site may redirect: the target proves nothing
    assert page.url == "https://www.linkedin.com/login"
    with pytest.raises(bb.BrowseError):
        page.fresh_url()


def test_login_check_fails_closed_when_the_address_cannot_be_read(monkeypatch):
    from jobpilot import browser

    monkeypatch.setattr(browser.time, "sleep", lambda _s: None)
    page = bb.BrowsePage(_AddressFails(), tab="5")
    ok, detail = browser.check_site_login(page, "linkedin")
    assert ok is False and "could not be read" in detail

    # With a readable address the verdict follows the page really shown.
    shown = bb.BrowsePage(FakeRunner(), tab="6")
    shown._run = lambda code, *a, **k: "https://www.linkedin.com/uas/login?session_redirect=x" if "page.url()" in code else None
    assert browser.check_site_login(shown, "linkedin")[0] is False
    shown._run = lambda code, *a, **k: "https://www.linkedin.com/feed/" if "page.url()" in code else None
    assert browser.check_site_login(shown, "linkedin")[0] is True


def test_a_start_page_that_does_not_load_is_reported_not_raised(real_runner, monkeypatch):
    monkeypatch.setattr(real_runner, "list_tabs", lambda: [])
    monkeypatch.setattr(real_runner, "new_tab", lambda url="about:blank": "9")

    def run(code, tab=None, timeout_ms=60000, repeatable=False):
        if "page.goto" in code:
            raise bb.BrowseTimeoutError("TimeoutError: page.goto: Timeout 20000ms exceeded")
        return str(tab), None

    monkeypatch.setattr(real_runner, "run", run)
    session = bb.BrowseSession()
    session.runner = real_runner
    page = session.get_or_open_tab("linkedin.com", fallback_url="https://www.linkedin.com/feed/")
    assert page is not None and "Timeout 20000ms" in session.start_error


def test_listing_tabs_is_retried_after_a_relay_hiccup(real_runner, monkeypatch):
    monkeypatch.setattr(bb.time, "sleep", lambda _s: None)
    answers = [_completed("Extension command timed out after 30000ms: tabs.query", 1), _completed('{"tabs": [{"tab": 4}]}')]
    monkeypatch.setattr(subprocess, "run", lambda cmd, **k: answers.pop(0))
    assert real_runner.list_tabs() == [{"tab": 4}]

    def never_answers(cmd, **kwargs):
        raise subprocess.TimeoutExpired(cmd, 60)

    monkeypatch.setattr(subprocess, "run", never_answers)
    with pytest.raises(bb.BrowseError, match="did not answer within 60 s"):
        real_runner.list_tabs(retry=False)


def test_mouse_moves_and_clicks_at_a_point_without_looking_up_an_element():
    runner = FakeRunner()
    page = bb.BrowsePage(runner, tab="5")
    page.mouse.move(120, 340)
    assert runner.last.endswith("await page.mouse.move(120, 340);")
    page.mouse.click(120, 340)
    assert runner.last.endswith("await page.mouse.click(120, 340);")
    assert runner.repeatable is False  # a click is never sent twice
    assert "locator(" not in runner.last and len(runner.calls) == 2  # one script each, nothing scrolled or searched


def test_a_failed_point_click_may_have_landed_but_a_failed_move_has_not():
    class Failing(FakeRunner):
        def run(self, code, tab=None, timeout_ms=60000, repeatable=False):
            raise bb.BrowseError("Error: did not finish within 25 s: the browser stopped answering")

    page = bb.BrowsePage(Failing(), tab="5")
    with pytest.raises(bb.BrowseError) as click:
        page.mouse.click(10, 20)
    with pytest.raises(bb.BrowseError) as move:
        page.mouse.move(10, 20)
    assert bb.action_may_have_landed(click.value) and not bb.action_may_have_landed(move.value)


def test_chooser_upload_stages_the_file_and_hands_it_to_the_control(tmp_path):
    cv = tmp_path / "Asha_Rao_Resume.pdf"
    cv.write_bytes(b"%PDF-1.4 test")
    root = tmp_path / "root"
    root.mkdir()
    answer = {"target": "button", "files": 1, "via": "copy", "url": "https://site.test/review"}
    runner = FakeRunner([str(root), answer])
    page = bb.BrowsePage(runner, tab="5")
    selector = 'button:has-text("Upload a resume")'
    assert page.upload_via_chooser(selector, cv, timeout=60000) == answer
    staged = root / "jobpilot-uploads-jobpilot-test" / "Asha_Rao_Resume.pdf"  # the site shows the file's own name
    assert staged.read_bytes() == b"%PDF-1.4 test"
    assert runner.last.endswith(f"return await browse.upload({{selector: {bb.js(selector)}, files: {bb.js([str(staged)])}}});")
    assert runner.repeatable is False and runner.timeout_ms >= 60000
    assert "setInputFiles(" not in runner.last  # there is no file input: the control opens the chooser


def test_a_failed_chooser_upload_is_treated_like_a_failed_click(tmp_path):
    cv = tmp_path / "cv.pdf"
    cv.write_bytes(b"%PDF-1.4 test")
    root = tmp_path / "root"
    root.mkdir()

    class UploadFails(FakeRunner):
        message = ""

        def run(self, code, tab=None, timeout_ms=60000, repeatable=False):
            if "browse.upload(" in code:
                raise bb.BrowseError(self.message)
            return super().run(code, tab, timeout_ms, repeatable)

    stalled = UploadFails([str(root)])
    stalled.message = "upload did not finish within 25 s: the browser stopped answering"
    with pytest.raises(bb.BrowseError) as caught:
        bb.BrowsePage(stalled, tab="5").upload_via_chooser("button.up", cv)
    assert bb.action_may_have_landed(caught.value)  # the control may have been clicked: do not click it again blindly

    missing = UploadFails([str(root)])
    missing.message = 'No element matches selector "button.up"'
    with pytest.raises(bb.BrowseError) as caught:
        bb.BrowsePage(missing, tab="5").upload_via_chooser("button.up", cv)
    assert not bb.action_may_have_landed(caught.value)  # browse says nothing was clicked
