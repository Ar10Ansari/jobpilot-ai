"""Indeed and Internshala profile filling, run against small fake sites.

The fakes hold the profile as plain state and answer the same page reads the adapters make
(header, preferences, contact form, editor, resume page). A click reaches the fake only through
the checked click (probe twice, then click that point), so every test also proves that nothing is
clicked blindly. Probing a Delete control or the visibility control fails the test outright.
"""

from __future__ import annotations

import html
import json
import re
import tempfile
from pathlib import Path
from typing import Any

import pytest

import jobpilot.platforms.base as base_mod
import jobpilot.platforms.indeed as indeed_mod
import jobpilot.platforms.internshala as internshala_mod
from jobpilot.gemini_client import ExcludedTermError
from jobpilot.platforms.base import click_checked, evaluate_read, locate_steady, mask_phone, upload_through_chooser
from jobpilot.platforms.indeed import IndeedAdapter
from jobpilot.platforms.internshala import InternshalaAdapter
from jobpilot.profile_optimizer import describe_profile_sections

PROFILE = {
    "name": "Asha Devi Rao",
    "location": "Nagpur, Maharashtra, India",
    "phone": "+91-98765-43210",
    "summary": "AI engineer who ships full-stack products. Builds RAG and LLM features with Python and LangChain.",
    "skills": ["Python", "LangChain", "LangGraph", "AWS S3", "Generative AI"],
    "links": ["linkedin.com/in/asha", "github.com/asha", "roomly.example.app", "github.com/asha/roomly"],
    "projects": [{"name": "Roomly: Room Booking App", "description": "App for booking meeting rooms.", "highlights": ["Built the matching engine."], "tech_stack": ["React"]}],
    "experience": [{"role": "Freelance AI Content Automation Specialist", "company": "Self-employed", "duration": "Apr 2024 \u2013 Present", "highlights": ["Produced AI-generated marketing assets using generative image models."]}],
}
CONFIG = {
    "search": {"roles": ["AI Engineer", "Generative AI Engineer", "LLM Engineer"]},
    "platforms": {"indeed": {"profile_job_types": ["Full-time", "Internship"]}},
}
ANSWERS = {
    "personal": {"first_name": "Asha Devi", "last_name": "Rao"},
    "logistics": {"willing_to_relocate": "Yes", "comfortable_remote": "Yes", "comfortable_hybrid": "Yes", "comfortable_onsite": "Yes"},
    "availability": {"available_immediately": "Yes"},
}


@pytest.fixture(autouse=True)
def _quiet(monkeypatch, tmp_path):
    monkeypatch.setattr(base_mod.time, "sleep", lambda _s: None)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(indeed_mod, "check_page_safety", lambda *_a, **_k: None)
    monkeypatch.setattr(internshala_mod, "check_page_safety", lambda *_a, **_k: None)


# --- fake browser pieces ---------------------------------------------------------------------


class _Mouse:
    def __init__(self, page: "_FakeSite") -> None:
        self._page = page

    def move(self, x: float, y: float) -> None:
        pass

    def click(self, x: float, y: float) -> None:
        self._page._click_point((x, y))


class _Keyboard:
    def __init__(self, page: "_FakeSite") -> None:
        self._page = page

    def press(self, key: str, **_: Any) -> None:
        self._page.keys.append(key)
        self._page.on_key(key)

    def type(self, text: str, **_: Any) -> None:
        self._page.keys.append(f"type:{text}")
        self._page.on_type(text)


class _Locator:
    def __init__(self, page: "_FakeSite", selector: str) -> None:
        self._page, self._selector = page, selector

    @property
    def first(self) -> "_Locator":
        return self

    def count(self) -> int:
        return 0  # no "Sign in" control: the fakes are signed in unless the URL says otherwise

    def is_visible(self, **_: Any) -> bool:
        return False

    def fill(self, value: str, **_: Any) -> None:
        self._page.fills.append((self._selector, value))
        self._page.on_fill(self._selector, value)

    def press_sequentially(self, text: str, **_: Any) -> None:
        self._page.typed.append((self._selector, text))
        self._page.on_fill(self._selector, text, typed=True)

    def input_value(self, **_: Any) -> str:
        return self._page.value_of(self._selector)

    def is_checked(self, **_: Any) -> bool:
        return bool(self._page.value_of(self._selector))

    def select_option(self, value: Any, **_: Any) -> None:
        self._page.on_select(self._selector, str(value))


class _FakeSite:
    """What both fakes share: checked clicks, recorded fills, and a guard on dangerous controls."""

    FORBIDDEN = re.compile(r"delete|sourcing status|privacy", re.I)

    def __init__(self) -> None:
        self.url = "about:blank"
        self.gotos: list[str] = []
        self.clicks: list[tuple[str, str | None]] = []
        self.fills: list[tuple[str, str]] = []
        self.typed: list[tuple[str, str]] = []
        self.keys: list[str] = []
        self.uploads: list[tuple[str, str]] = []
        self.mouse = _Mouse(self)
        self.keyboard = _Keyboard(self)
        self._points: dict[tuple[int, int], tuple[str, str | None]] = {}
        self.guard: tuple[str, str | None] | None = None

    def title(self) -> str:
        return "fake"

    def locator(self, selector: str, **_: Any) -> _Locator:
        return _Locator(self, selector)

    def goto(self, url: str, **_: Any) -> None:
        self.gotos.append(url)
        self.url = url
        self.on_goto(url)

    def evaluate(self, script: str, arg: Any = None) -> Any:
        if script == base_mod._CLICK_PROBE_JS:
            selector, text = arg["sel"], arg["text"]
            if arg["starts"]:
                text = f"{text}..."
            assert not self.FORBIDDEN.search(f"{selector} {text or ''}"), f"probed a control that must never be used: {selector} {text}"
            count = self.matches(selector, text)
            if not count:
                return {"found": False, "n": 0}
            point = next((p for p, target in self._points.items() if target == (selector, text)), None)
            if point is None:
                point = (100 + len(self._points), 200)
                self._points[point] = (selector, text)
            return {"found": True, "n": count, "x": point[0], "y": point[1], "hit": True}
        if script == base_mod._CLICK_GUARD_JS:
            self.guard = (arg["sel"], arg["text"])
            return True
        if script == base_mod._CLICK_GUARD_OFF_JS:
            self.guard = None
            return True
        return self.read(script, arg)

    def _click_point(self, point: tuple[float, float]) -> None:
        selector, text = self._points[(int(point[0]), int(point[1]))]
        assert self.matches(selector, text) == 1, f"clicked something that is not there: {selector} {text}"
        self.clicks.append((selector, text))
        self.on_click(selector, text)

    # hooks
    def on_goto(self, url: str) -> None: ...
    def on_key(self, key: str) -> None: ...
    def on_type(self, text: str) -> None: ...
    def on_select(self, selector: str, value: str) -> None: ...
    def on_fill(self, selector: str, value: str, typed: bool = False) -> None: ...
    def value_of(self, selector: str) -> Any: return ""
    def matches(self, selector: str, text: str | None) -> int: return 0
    def on_click(self, selector: str, text: str | None) -> None: ...
    def read(self, script: str, arg: Any) -> Any: return None


# --- shared helpers --------------------------------------------------------------------------


class _ScriptedPage:
    """A page whose probe answers come from a list (for the click helper's own tests)."""

    def __init__(self, probes: list[Any]) -> None:
        self.probes = list(probes)
        self.clicked: list[tuple[float, float]] = []
        self.mouse = self

    def evaluate(self, script: str, arg: Any = None) -> Any:
        return self.probes.pop(0) if self.probes else {"found": False, "n": 0}

    def move(self, x: float, y: float) -> None:
        pass

    def click(self, x: float, y: float) -> None:
        self.clicked.append((x, y))


def _seen(x: int, y: int, n: int = 1, hit: bool = True) -> dict[str, Any]:
    return {"found": True, "n": n, "x": x, "y": y, "hit": hit}


def test_checked_click_needs_two_equal_reads_of_a_hit_point():
    page = _ScriptedPage([_seen(10, 20), _seen(10, 20), _seen(10, 20)])
    assert click_checked(page, "#save") is True
    assert page.clicked == [(10, 20)]


def test_checked_click_waits_for_a_moving_page_and_gives_up_without_clicking():
    settling = _ScriptedPage([_seen(10, 300), _seen(10, 180), _seen(10, 180), _seen(10, 180)])
    assert click_checked(settling, "#save") is True
    assert settling.clicked == [(10, 180)]

    # Steady at first, then the values load and push everything down just before the click.
    shifting = _ScriptedPage([_seen(10, 180), _seen(10, 180), _seen(10, 240), _seen(10, 240), _seen(10, 240), _seen(10, 240)])
    assert click_checked(shifting, "#save") is True
    assert shifting.clicked == [(10, 240)]

    moving = _ScriptedPage([_seen(10, 20 + i * 7) for i in range(9)])
    assert click_checked(moving, "#save") is False
    assert moving.clicked == []


def test_checked_click_refuses_a_covered_or_ambiguous_element():
    covered = _ScriptedPage([_seen(10, 20, hit=False)] * 6)
    assert click_checked(covered, "#save") is False and covered.clicked == []

    two = _ScriptedPage([_seen(10, 20, n=2)] * 6)
    assert click_checked(two, "button") is False and two.clicked == []

    first_of_two = _ScriptedPage([_seen(10, 20, n=2)] * 6)
    assert click_checked(first_of_two, ".close", unique=False) is True
    assert locate_steady(_ScriptedPage([]), "#gone") is None


def test_read_is_repeated_after_a_hiccup_but_a_block_is_not():
    class Flaky:
        def __init__(self) -> None:
            self.calls = 0

        def evaluate(self, script: str, arg: Any = None) -> Any:
            self.calls += 1
            if self.calls < 3:
                raise RuntimeError("the browser stopped answering")
            return {"ok": True}

    flaky = Flaky()
    assert evaluate_read(flaky, "() => 1") == {"ok": True} and flaky.calls == 3

    class CaptchaOrBlockError(Exception):
        pass

    class Blocked:
        calls = 0

        def evaluate(self, script: str, arg: Any = None) -> Any:
            Blocked.calls += 1
            raise CaptchaOrBlockError("captcha")

    with pytest.raises(CaptchaOrBlockError):
        evaluate_read(Blocked(), "() => 1")
    assert Blocked.calls == 1


def test_upload_goes_through_the_bridge_method_or_playwrights_chooser(tmp_path):
    def _steady_and_guarded(log: list[str], script: str) -> Any:
        if script == base_mod._CLICK_PROBE_JS:
            return _seen(10, 20)
        log.append("guard on" if script == base_mod._CLICK_GUARD_JS else "guard off")
        return True

    class BridgePage:
        def __init__(self) -> None:
            self.sent: list[tuple[str, str]] = []
            self.log: list[str] = []
            self.fails = False

        def evaluate(self, script: str, arg: Any = None) -> Any:
            return _steady_and_guarded(self.log, script)

        def upload_via_chooser(self, selector: str, path: str, timeout: float | None = None) -> None:
            self.log.append("upload")
            if self.fails:
                raise RuntimeError("the browser stopped answering")
            self.sent.append((selector, path))

    bridge = BridgePage()
    upload_through_chooser(bridge, "button.up", tmp_path / "cv.pdf", text="Upload")
    assert bridge.sent == [('button.up:has-text("Upload")', str(tmp_path / "cv.pdf"))]
    assert bridge.log == ["guard on", "upload", "guard off"]

    broken = BridgePage()
    broken.fails = True
    with pytest.raises(RuntimeError):
        upload_through_chooser(broken, "button.up", tmp_path / "cv.pdf")
    assert broken.log == ["guard on", "upload", "guard off"]  # the page is usable again after a failure

    class Chooser:
        def __init__(self) -> None:
            self.files: list[str] = []
            self.value = self

        def __enter__(self) -> "Chooser":
            return self

        def __exit__(self, *_: Any) -> None:
            return None

        def set_files(self, path: str) -> None:
            self.files.append(path)

    class PlaywrightPage:
        def __init__(self) -> None:
            self.chooser = Chooser()
            self.clicked: list[str] = []

        def evaluate(self, script: str, arg: Any = None) -> Any:
            return _steady_and_guarded([], script)

        def expect_file_chooser(self, timeout: float = 0) -> Chooser:
            return self.chooser

        def locator(self, selector: str) -> Any:
            page = self

            class Loc:
                first = None

                def click(self) -> None:
                    page.clicked.append(selector)

            loc = Loc()
            loc.first = loc
            return loc

    pw = PlaywrightPage()
    upload_through_chooser(pw, "button.up", tmp_path / "cv.pdf")
    assert pw.clicked == ["button.up"] and pw.chooser.files == [str(tmp_path / "cv.pdf")]


def test_phone_is_masked_in_reports():
    assert mask_phone("+91-98765-43210") == "+91 ********10"
    assert "98765" not in mask_phone("+91-98765-43210")
    assert mask_phone("") == "(none)"


# --- Indeed ----------------------------------------------------------------------------------

_REMOTE_LINES = {
    indeed_mod.REMOTE_ALL: ["Remote", "Hybrid work", "In-person"],
    indeed_mod.REMOTE_ONLY: ["Remote"],
    indeed_mod.REMOTE_NONE: ["Hybrid work", "In-person"],
}
_SAVE_LABELS = {
    "job_titles": "Save this desired job titles",
    "remote": "Save this remote preference",
    "job_types": "Save this job types",
    "relocation": "Save this relocation",
}
_OPEN_WORDS = {"job_titles": "job titles", "remote": "remote preference", "job_types": "job types", "relocation": "relocation"}


class FakeIndeed(_FakeSite):
    def __init__(self, **state: Any) -> None:
        super().__init__()
        self.s: dict[str, Any] = {
            "signed_in": True, "first": "Asha Devi", "last": "Rao", "code": "+91", "phone": "9876543210",
            "location": "Nagpur, Maharashtra", "resume": "Asha_Devi_Rao_Resume.pdf", "visibility": "Employers can't find you",
            "job_titles": ["AI Engineer"], "remote": indeed_mod.REMOTE_ALL, "job_types": ["Full-time"],
            "relocation": indeed_mod.RELOCATE_ANYWHERE, "available": True,
        }
        self.s.update(state)
        self.form: dict[str, Any] = {}
        self.editor: dict[str, Any] | None = None
        self.menu_open = self.code_list_open = False
        self.review_file = ""
        self.options: list[str] = []
        self.focus = ""
        self.suggestions: dict[str, list[str]] = {}
        self.location_options = ["Nagpur, Maharashtra", "Nagpur Cantonment, Maharashtra"]
        self.wrong_editor_once: dict[str, str] = {}
        self.parse_spoils_contact = True
        self.saved_editors: list[str] = []
        self.header_ready = True
        self.edit_label_on_empty = False
        self.no_code_option = False
        self.upload_problem = ""  # "raises" | "no review" | "no save" | "not saved"
        self.staged: Path | None = None

    # navigation
    def on_goto(self, url: str) -> None:
        self.editor, self.menu_open, self.code_list_open, self.options = None, False, False, []
        if not self.s["signed_in"]:
            self.url = "https://secure.indeed.com/auth?continue=profile"
        elif url == indeed_mod.INDEED_CONTACT_URL:
            self.form = {k: self.s[k] for k in ("first", "last", "code", "phone", "location")}

    def _on(self, url: str) -> bool:
        return self.url == url

    # reads
    def read(self, script: str, arg: Any) -> Any:
        s = self.s
        if script == indeed_mod._HEADER_JS:
            return {
                "url": self.url, "name": f"{s['first']} {s['last']}".strip(), "location": s["location"],
                "phone": f"{s['code']}{s['phone']}", "email": "someone@example.com", "visibility": s["visibility"],
                "resume_file": s["resume"], "upload_button": not s["resume"], "ready": self.header_ready,
            }
        if script == indeed_mod._CONTACT_FORM_JS:
            f = self.form
            return {"url": self.url, "first": f.get("first"), "last": f.get("last"), "phone": f.get("phone"),
                    "location": f.get("location"), "code": f"Country code, {f.get('code')}", "ready": self._on(indeed_mod.INDEED_CONTACT_URL)}
        if script == indeed_mod._PREFERENCES_JS:
            return {"url": self.url, "ready": self._on(indeed_mod.INDEED_PREFERENCES_URL), "sections": self._sections()}
        if script == indeed_mod._EDITOR_JS:
            e = self.editor
            if not e:
                return {"open": False, "save_labels": [], "titles": [], "radios": [], "checks": [], "options": []}
            radios = {"remote": list(_REMOTE_LINES), "relocation": [indeed_mod.RELOCATE_NO, indeed_mod.RELOCATE_ANYWHERE, "I am only willing to relocate to specific locations"]}
            return {
                "open": True, "save_labels": [_SAVE_LABELS[e["key"]]], "titles": list(e.get("rows", [])),
                "radios": [{"text": t, "on": e.get("radio") == t} for t in radios.get(e["key"], [])],
                "checks": [{"text": t, "on": t in e.get("checks", set())} for t in indeed_mod.INDEED_JOB_TYPES] if e["key"] == "job_types" else [],
                "options": list(self.options),
            }
        raise AssertionError(f"unexpected read: {script[:60]}")

    def _sections(self) -> list[dict[str, Any]]:
        s = self.s

        def sec(heading: str, key: str, values: list[str], chips: bool = False) -> dict[str, Any]:
            verb = "Edit" if values or self.edit_label_on_empty else "Add"
            return {"heading": heading, "lines": [heading, *values], "buttons": [f"{verb} {_OPEN_WORDS[key]}", *(f"Edit {v}" for v in values if chips)],
                    "chips": values if chips else [], "switch_on": None}

        relocation = {indeed_mod.RELOCATE_ANYWHERE: ["Willing to relocate anywhere"], indeed_mod.RELOCATE_NO: ["Not willing to relocate"]}.get(s["relocation"], [])
        return [
            sec("Job titles", "job_titles", list(s["job_titles"]), chips=True),
            {"heading": "Minimum base pay", "lines": ["Minimum base pay"], "buttons": ["Add minimum base pay"], "chips": [], "switch_on": None},
            {"heading": "Commute", "lines": ["Commute"], "buttons": ["Add commute"], "chips": [], "switch_on": None},
            sec("Remote", "remote", _REMOTE_LINES.get(s["remote"], [])),
            sec("Job types", "job_types", list(s["job_types"]), chips=True),
            {"heading": "Work schedule", "lines": ["Work schedule"], "buttons": ["Add work schedule"], "chips": [], "switch_on": None},
            sec("Relocation", "relocation", relocation),
            {"heading": "Availability", "lines": ["Availability", "I am available to start immediately", "Let employers know."],
             "buttons": ["I am available to start immediately"], "chips": [], "switch_on": s["available"]},
        ]

    # controls
    def _editor_for(self, selector: str) -> str:
        found = re.match(r'button\[aria-label="(Add|Edit) (.+)"\]$', selector)
        if not found:
            return ""
        return next((k for k, words in _OPEN_WORDS.items() if words == found.group(2)), "")

    def matches(self, selector: str, text: str | None) -> int:
        e = self.editor
        if selector == '[data-testid="modal-back-button"]':
            return int(bool(e))
        if selector.startswith('button[aria-label="Save this'):
            return int(bool(e) and selector == f'button[aria-label="{_SAVE_LABELS[e["key"]]}"]')
        if e:
            if selector == '[role="radio"]':
                return int(e["key"] in ("remote", "relocation") and text is not None)
            if selector.startswith('[role="checkbox"][aria-label='):
                return int(e["key"] == "job_types")
            if selector == "button" and text == "Add another":
                return int(e["key"] == "job_titles" and len(e["rows"]) < 10 and not self.options)
            row = re.match(r'\[data-testid="preferred-job-titles-row-(\d+)-input-autocomplete-input"\]$', selector)
            if row:
                return int(e["key"] == "job_titles" and int(row.group(1)) < len(e["rows"]))
            if selector == '[role="option"]':
                return sum(1 for o in self.options if o.lower() == str(text).lower())
            return 0
        if self._on(indeed_mod.INDEED_PREFERENCES_URL):
            key = self._editor_for(selector)
            if key:
                verb = "Edit" if self.s[key] else "Add"
                return int(selector == f'button[aria-label="{verb} {_OPEN_WORDS[key]}"]')
            return int(selector == '[data-testid="availability-toggle"]')
        if self._on(indeed_mod.INDEED_CONTACT_URL):
            if selector == '[data-testid="phone-input-area-code-combobox-option-IN"]':
                return int(self.code_list_open and not self.no_code_option)
            if selector == '[role="option"]':
                return sum(1 for o in self.options if o == text)
            return int(selector in ('[data-testid="contact-info-save"]', '[data-testid="phone-input-area-code-combobox-trigger"]',
                                    '[data-testid="location-input-autocomplete-input"]'))
        if "/document/review" in self.url:
            return int(selector == "button" and text == "Save resume" and self.upload_problem != "no save")
        if selector == "button" and text == "Upload a resume...":  # its text goes on: "PDF, .doc or .docx file under 5 MB."
            return int(not self.s["resume"])
        if selector == 'button[aria-label="Open resume options"]':
            return int(bool(self.s["resume"]))
        if selector == '[data-testid="container-resumeOptionsList"] [role="option"]':
            return int(self.menu_open and text == "Replace file")
        return 0

    def on_click(self, selector: str, text: str | None) -> None:
        e = self.editor
        if selector == '[data-testid="modal-back-button"]':
            self.editor, self.options = None, []
        elif selector.startswith('button[aria-label="Save this'):
            key = e["key"]
            self.s[key] = ([r for r in e["rows"] if r] if key == "job_titles" else sorted(e["checks"]) if key == "job_types" else e["radio"])
            self.saved_editors.append(key)
            self.editor, self.options = None, []
        elif e and selector == '[role="radio"]':
            e["radio"] = text
        elif e and selector.startswith('[role="checkbox"]'):
            e["checks"] ^= {re.search(r'aria-label="(.+)"\]$', selector).group(1)}
        elif e and selector == "button":
            e["rows"].append("")
        elif e and selector.startswith('[data-testid="preferred-job-titles-row-'):
            self.focus = selector
        elif e and selector == '[role="option"]':
            e["rows"][self._row()] = next(o for o in self.options if o.lower() == str(text).lower())
            self.options = []
        elif self._editor_for(selector):
            key = self.wrong_editor_once.pop(self._editor_for(selector), self._editor_for(selector))
            self.editor = {"key": key, "rows": list(self.s["job_titles"]) or [""], "radio": None, "checks": set(self.s["job_types"])}
        elif selector == '[data-testid="availability-toggle"]':
            self.s["available"] = not self.s["available"]
        elif selector == '[data-testid="contact-info-save"]':
            self.s.update(self.form)
            self.url = indeed_mod.INDEED_PROFILE_URL
        elif selector == '[data-testid="phone-input-area-code-combobox-trigger"]':
            self.code_list_open = True
        elif selector == '[data-testid="phone-input-area-code-combobox-option-IN"]':
            self.form["code"], self.code_list_open = "+91", False
        elif selector == '[data-testid="location-input-autocomplete-input"]':
            self.focus = selector
        elif selector == '[role="option"]':
            self.form["location"], self.options = text, []
        elif selector == "button" and text == "Save resume" and self.upload_problem == "not saved":
            pass  # the click is swallowed: the page stays on the review
        elif selector == "button" and text == "Save resume":
            assert self.staged and self.staged.exists(), "the file must be kept until Indeed has saved it"
            self.s["resume"] = self.review_file
            if self.parse_spoils_contact:  # Indeed re-reads the name and phone from the file
                self.s.update({"first": "Asha", "code": "+1", "phone": "919876543210"})
            self.url = indeed_mod.INDEED_PROFILE_URL
        elif selector == 'button[aria-label="Open resume options"]':
            self.menu_open = True
        else:
            raise AssertionError(f"unexpected click: {selector} {text}")

    def _row(self) -> int:
        return int(re.search(r"row-(\d+)-", self.focus).group(1))

    def on_fill(self, selector: str, value: str, typed: bool = False) -> None:
        names = {'[data-testid="first-name-input"]': "first", '[data-testid="last-name-input"]': "last", '[data-testid="phone-input-input"]': "phone"}
        if selector in names:
            self.form[names[selector]] = value
        elif selector == '[data-testid="location-input-autocomplete-input"]':
            self.form["location"] = value
            self.options = list(self.location_options) if typed else []
        elif self.editor and "preferred-job-titles-row-" in selector:
            self.focus = selector
            self.editor["rows"][self._row()] = value
        else:
            raise AssertionError(f"unexpected fill: {selector}")

    def value_of(self, selector: str) -> Any:
        if self.editor and "preferred-job-titles-row-" in selector:
            return self.editor["rows"][int(re.search(r"row-(\d+)-", selector).group(1))]
        if selector == '[data-testid="location-input-autocomplete-input"]':
            return self.form.get("location", "")
        return ""

    def on_key(self, key: str) -> None:
        if self.editor and self.editor["key"] == "job_titles" and self.focus:
            if key == "Backspace":
                self.editor["rows"][self._row()] = self.editor["rows"][self._row()][:-1]
            elif key == "Tab":
                self.options = []

    def on_type(self, text: str) -> None:
        if self.editor and self.editor["key"] == "job_titles" and self.focus:
            self.editor["rows"][self._row()] += text
            self.options = list(self.suggestions.get(self.editor["rows"][self._row()].lower(), []))

    def upload_via_chooser(self, selector: str, path: str, timeout: float | None = None) -> None:
        assert Path(path).exists(), "the file must still exist when it is handed to the browser"
        if "Replace file" in selector:
            assert self.menu_open and selector == '[data-testid="container-resumeOptionsList"] [role="option"]:has-text("Replace file")'
        else:
            assert selector == 'button:has-text("Upload a resume")' and not self.s["resume"]
        self.uploads.append((selector, Path(path).name))
        assert self.guard and self.guard[1] in selector, "stray clicks must be blocked while the driver clicks"
        self.review_file, self.menu_open, self.staged = Path(path).name, False, Path(path)
        if self.upload_problem == "no review":
            return
        self.url = "https://profile.indeed.com/document/review"
        if self.upload_problem == "raises":  # the file arrived and was read, the answer got lost
            self.s.update({"first": "Asha", "code": "+1", "phone": "919876543210"})
            raise RuntimeError("the browser stopped answering")


def _fill_indeed(page: FakeIndeed, tmp_path: Path, **kwargs: Any) -> tuple[bool, str]:
    resume = tmp_path / "resume.pdf"
    resume.write_bytes(b"%PDF-1.4 test")
    kwargs.setdefault("config", CONFIG)
    kwargs.setdefault("answers", ANSWERS)
    return IndeedAdapter().fill_profile(page, {}, profile=PROFILE, resume_path=resume, exclude_terms=["Acme Loans"], **kwargs)


def test_indeed_facts_come_from_the_profile_config_and_answers():
    assert indeed_mod.split_full_name("Asha Devi Rao", ANSWERS) == ("Asha Devi", "Rao")
    assert indeed_mod.split_full_name("Asha Devi Rao") == ("Asha Devi", "Rao")
    assert indeed_mod.split_full_name("Asha Devi Rao", {"personal": {"first_name": "Someone", "last_name": "Else"}}) == ("Asha Devi", "Rao")
    assert indeed_mod.indeed_location("Nagpur, Maharashtra, India") == "Nagpur, Maharashtra"
    assert indeed_mod.phone_parts("+91-98765-43210") == ("IN", "9876543210")
    assert indeed_mod.phone_parts("0091 98765 43210") == ("IN", "9876543210")
    assert indeed_mod.phone_parts("098765 43210", "Nagpur, India") == ("IN", "9876543210")
    assert indeed_mod.phone_parts("98765 43210") == ("", "9876543210")  # country unknown: the code is left alone
    assert indeed_mod.same_location("Nagpur, Maharashtra", "nagpur,  maharashtra") and not indeed_mod.same_location("Nagpur", "Nagpur, Maharashtra")
    assert indeed_mod.desired_job_titles({"search": {"roles": [f"Role {i}" for i in range(14)] + ["role 0"]}}) == [f"Role {i}" for i in range(10)]
    assert indeed_mod.desired_job_types({"platforms": {"indeed": {"profile_job_types": ["full-time", "Wizard", "Internship"]}}}) == ["Full-time", "Internship"]
    assert indeed_mod.desired_job_types({}) == []  # nothing configured: job types are not invented
    assert indeed_mod.desired_remote_choice(ANSWERS) == indeed_mod.REMOTE_ALL
    assert indeed_mod.desired_remote_choice({"logistics": {"comfortable_remote": "Yes", "comfortable_hybrid": "No", "comfortable_onsite": "No"}}) == indeed_mod.REMOTE_ONLY
    # An unanswered mode is not a "no": nothing is chosen rather than hiding the profile from office jobs.
    assert indeed_mod.desired_remote_choice({"logistics": {"comfortable_remote": "Yes"}}) == ""
    assert indeed_mod.desired_remote_choice({"logistics": {"comfortable_remote": "Yes", "comfortable_onsite": "No"}}) == ""
    assert indeed_mod.desired_remote_choice({}) == "" and indeed_mod.desired_relocation_choice({}) == ""
    assert indeed_mod.desired_relocation_choice({"logistics": {"willing_to_relocate": "No"}}) == indeed_mod.RELOCATE_NO
    assert indeed_mod.desired_available_now({"availability": {"notice_period_days": "0"}}) and not indeed_mod.desired_available_now({})
    assert indeed_mod.resume_upload_name(PROFILE, Path("data/resume.pdf")) == "Asha_Devi_Rao_Resume.pdf"


def test_indeed_preferences_are_parsed_from_the_tab_as_it_is_drawn():
    prefs = indeed_mod.parse_indeed_preferences(FakeIndeed(job_titles=["AI Engineer", "LLM Engineer"])._sections())
    assert prefs["job_titles"] == ["AI Engineer", "LLM Engineer"]
    assert prefs["remote"] == ["Remote", "Hybrid work", "In-person"]  # the value "Remote" under the heading "Remote" is kept
    assert prefs["job_types"] == ["Full-time"] and prefs["relocation"] == "Willing to relocate anywhere"
    assert prefs["available_immediately"] is True and prefs["minimum_base_pay"] == "" and prefs["work_schedule"] == []
    assert prefs["open_buttons"] == {"job_titles": "Edit job titles", "remote": "Edit remote preference", "job_types": "Edit job types", "relocation": "Edit relocation"}

    empty = indeed_mod.parse_indeed_preferences(FakeIndeed(job_titles=[], remote="", job_types=[], relocation="", available=False)._sections())
    assert empty["job_titles"] == [] and empty["remote"] == [] and empty["job_types"] == [] and empty["relocation"] == ""
    assert empty["available_immediately"] is False and empty["open_buttons"]["job_titles"] == "Add job titles"


def test_indeed_read_gives_sections_and_never_the_whole_phone():
    profile = IndeedAdapter().read_profile(FakeIndeed())
    assert profile["logged_in"] is True
    assert profile["contact"] == {"name": "Asha Devi Rao", "location": "Nagpur, Maharashtra", "phone": "+91 ********10", "email_on_file": True}
    assert profile["resume"] == {"present": True, "file_name": "Asha_Devi_Rao_Resume.pdf"}
    assert profile["visibility"] == "Employers can't find you"
    assert profile["preferences"]["job_titles"] == ["AI Engineer"] and "open_buttons" not in profile["preferences"]
    assert "9876543210" not in json.dumps(profile) and "example.com" not in json.dumps(profile)
    lines = describe_profile_sections("indeed", profile)
    assert any(line.startswith("Resume: Asha_Devi_Rao_Resume.pdf") for line in lines)
    assert any("never changes it" in line for line in lines) and any("minimum base pay" in line for line in lines)

    signed_out = IndeedAdapter().read_profile(FakeIndeed(signed_in=False))
    assert signed_out["logged_in"] is False and "Not signed in" in signed_out["error"]
    assert describe_profile_sections("indeed", signed_out) == [f"could not be read: {signed_out['error']}"]


def test_indeed_complete_profile_is_left_exactly_as_it_is(tmp_path):
    page = FakeIndeed()
    before = dict(page.s)
    ok, message = _fill_indeed(page, tmp_path)
    assert ok is False and "updated nothing" in message and "failed nothing" in message
    assert "contact (name, phone, location)" in message and "resume (Asha_Devi_Rao_Resume.pdf)" in message
    for part in ("job titles", "remote", "job types", "relocation", "availability"):
        assert part in message
    assert page.clicks == [] and page.fills == [] and page.uploads == [] and page.keys == []
    assert page.s == before


def test_indeed_never_edits_a_section_that_already_has_a_value(tmp_path):
    # One title where config has three, another remote choice: both are the user's and stay.
    page = FakeIndeed(job_titles=["Data Analyst"], remote=indeed_mod.REMOTE_ONLY)
    ok, message = _fill_indeed(page, tmp_path, fields=["preferences"])
    assert ok is False and page.clicks == []
    assert page.s["job_titles"] == ["Data Analyst"] and page.s["remote"] == indeed_mod.REMOTE_ONLY


def test_indeed_fills_empty_preferences_and_saves_each_in_its_own_editor(tmp_path):
    page = FakeIndeed(job_titles=[], remote="", job_types=[], relocation="", available=False)
    page.suggestions = {"ai engineer": ["AI Engineer", "AI Engineer Intern"], "llm engineer": ["LLM Developer"]}
    ok, message = _fill_indeed(page, tmp_path, fields=["preferences"])
    assert ok is True, message
    assert page.s["job_titles"] == ["AI Engineer", "Generative AI Engineer", "LLM Engineer"]
    assert page.s["remote"] == indeed_mod.REMOTE_ALL and page.s["relocation"] == indeed_mod.RELOCATE_ANYWHERE
    assert page.s["job_types"] == ["Full-time", "Internship"] and page.s["available"] is True
    assert page.saved_editors == ["job_titles", "remote", "job_types", "relocation"]
    assert ('[role="option"]', "AI Engineer") in page.clicks  # Indeed's own entry is taken when it has the exact title
    assert "Tab" in page.keys  # a title it does not offer stays as typed, with the list closed
    assert page.s["visibility"] == "Employers can't find you"
    for part in ("job titles", "remote", "job types", "relocation", "availability"):
        assert part in message.split("already in place")[0]


def test_indeed_leaves_out_preferences_it_has_no_fact_for(tmp_path):
    page = FakeIndeed(job_titles=[], remote="", job_types=[], relocation="", available=False)
    ok, message = _fill_indeed(page, tmp_path, fields=["preferences"], config={}, answers={})
    assert ok is False and page.clicks == [] and page.saved_editors == []
    assert "no search.roles in config.yaml" in message and "no platforms.indeed.profile_job_types" in message
    assert "answers.yaml does not say available immediately" in message


def test_indeed_backs_out_when_a_click_opens_the_wrong_editor(tmp_path):
    page = FakeIndeed(remote="", job_types=["Full-time"])
    page.wrong_editor_once = {"remote": "relocation"}  # the click lands on a neighbouring section once
    ok, message = _fill_indeed(page, tmp_path, fields=["preferences"])
    assert ok is True, message
    assert page.s["remote"] == indeed_mod.REMOTE_ALL
    assert page.s["relocation"] == indeed_mod.RELOCATE_ANYWHERE and page.saved_editors == ["remote"]
    assert page.clicks.count(('[data-testid="modal-back-button"]', None)) == 1


def test_indeed_uploads_a_resume_only_when_there_is_none_then_repairs_the_contact_line(tmp_path):
    page = FakeIndeed(resume="")
    ok, message = _fill_indeed(page, tmp_path, fields=["resume"])  # contact was not asked for
    assert ok is True, message
    assert page.uploads == [('button:has-text("Upload a resume")', "Asha_Devi_Rao_Resume.pdf")]
    assert ("button", "Save resume") in page.clicks
    # Indeed replaced the name and phone with its own reading of the file: both are put back.
    assert (page.s["first"], page.s["last"], page.s["code"], page.s["phone"]) == ("Asha Devi", "Rao", "+91", "9876543210")
    assert "resume (uploaded Asha_Devi_Rao_Resume.pdf)" in message and "contact (country code, phone, first name)" in message
    assert page.staged and tmp_path in page.staged.parents and not page.staged.parent.exists()  # no copy is left behind


def test_indeed_replaces_an_existing_resume_only_on_request(tmp_path):
    kept = FakeIndeed()
    _fill_indeed(kept, tmp_path, fields=["resume"])
    assert kept.uploads == [] and kept.clicks == []

    page = FakeIndeed(resume="old_cv.pdf")
    page.parse_spoils_contact = False
    ok, message = _fill_indeed(page, tmp_path, fields=["resume"], replace_resume=True)
    assert ok is True, message
    assert page.uploads == [('[data-testid="container-resumeOptionsList"] [role="option"]:has-text("Replace file")', "Asha_Devi_Rao_Resume.pdf")]
    assert page.s["resume"] == "Asha_Devi_Rao_Resume.pdf" and "replaced with" in message


@pytest.mark.parametrize("problem, words", [
    ("raises", "resume (the browser stopped answering)"),
    ("no review", "did not show its review page"),
    ("no save", "Save resume button was not found"),
])
def test_indeed_repairs_the_contact_line_even_when_the_upload_goes_wrong(tmp_path, problem, words):
    page = FakeIndeed(resume="", first="Asha", code="+1", phone="919876543210")
    page.upload_problem = problem
    ok, message = _fill_indeed(page, tmp_path, fields=["resume"])
    assert ok is False and words in message.split("failed")[-1]
    assert (page.s["first"], page.s["code"], page.s["phone"]) == ("Asha Devi", "+91", "9876543210")
    assert len(page.uploads) == 1 and page.guard is None


def test_indeed_does_not_claim_a_replacement_that_was_not_saved(tmp_path):
    page = FakeIndeed()  # the old resume has the same file name as the new one
    page.upload_problem = "not saved"
    ok, message = _fill_indeed(page, tmp_path, fields=["resume"], replace_resume=True)
    assert ok is False and "probably not saved" in message and "replaced with" not in message


def test_indeed_section_with_an_edit_button_is_not_empty_whatever_the_text_says(tmp_path):
    page = FakeIndeed(job_titles=[])
    page.edit_label_on_empty = True  # the values were not drawn yet, but the button knows
    ok, message = _fill_indeed(page, tmp_path, fields=["preferences"])
    assert ok is False and page.clicks == [] and "job titles (not saved)" in message


def test_indeed_waits_for_values_that_are_drawn_after_the_headings(tmp_path):
    page = FakeIndeed()
    real, reads = page.read, []

    def late(script, arg):
        answer = real(script, arg)
        if script == indeed_mod._PREFERENCES_JS:
            reads.append(1)
            if len(reads) == 1:  # headings are there, values are not
                return {**answer, "sections": FakeIndeed(job_titles=[], remote="", job_types=[], relocation="", available=False)._sections()}
        return answer

    page.read = late
    ok, message = _fill_indeed(page, tmp_path, fields=["preferences"])
    assert ok is False and page.clicks == [] and "failed nothing" in message and len(reads) >= 3


def test_indeed_unattended_run_does_not_turn_availability_back_on(tmp_path):
    page = FakeIndeed(available=False)
    ok, message = _fill_indeed(page, tmp_path, unattended=True)
    assert ok is False and page.clicks == [] and page.s["available"] is False and "availability (off;" in message
    ok, _message = _fill_indeed(page, tmp_path)
    assert ok is True and page.s["available"] is True


def test_indeed_page_that_does_not_load_is_an_error_not_an_empty_profile(tmp_path):
    page = FakeIndeed(resume="")
    page.header_ready = False
    assert "did not finish loading" in IndeedAdapter().read_profile(page)["error"]
    ok, message = _fill_indeed(page, tmp_path, fields=["resume"])
    assert ok is False and page.uploads == [] and "did not finish loading" in message
    unread = {"logged_in": True, "preferences": {"read_ok": False, "job_titles": []}}
    lines = describe_profile_sections("indeed", unread)
    assert any("could not be read" in line for line in lines) and not any(line.startswith("Job titles") for line in lines)


def test_indeed_phone_of_unknown_country_is_not_called_in_place(tmp_path):
    page = FakeIndeed()
    resume = tmp_path / "resume.pdf"
    resume.write_bytes(b"%PDF-1.4 test")
    ok, message = IndeedAdapter().fill_profile(
        page, {}, fields=["contact"], profile=dict(PROFILE, phone="+1 5551234567"), resume_path=resume, exclude_terms=[], answers=ANSWERS)
    assert ok is False and "contact (name, location)" in message and "does not say which country" in message and page.fills == []


def test_indeed_keeps_the_phone_when_its_country_code_cannot_be_set(tmp_path):
    page = FakeIndeed(first="Asha", code="+1", phone="5550100200")
    page.no_code_option = True
    ok, message = _fill_indeed(page, tmp_path, fields=["contact"])
    assert ok is False and "phone left as it was" in message
    assert (page.s["code"], page.s["phone"]) == ("+1", "5550100200")  # never the Indian digits under +1
    assert page.s["first"] == "Asha Devi"  # the rest is still corrected

    only_code = FakeIndeed(code="+1")
    only_code.no_code_option = True
    _ok, message = _fill_indeed(only_code, tmp_path, fields=["contact"])
    assert "already in place nothing" in message


def test_indeed_corrects_a_contact_line_that_differs_from_the_profile(tmp_path):
    page = FakeIndeed(first="Asha", code="+1", phone="919876543210", location="")
    ok, message = _fill_indeed(page, tmp_path, fields=["contact"])
    assert ok is True, message
    assert (page.s["first"], page.s["code"], page.s["phone"], page.s["location"]) == ("Asha Devi", "+91", "9876543210", "Nagpur, Maharashtra")
    assert ('[role="option"]', "Nagpur, Maharashtra") in page.clicks  # Indeed's own entry for the city, not free text
    assert page.typed == [('[data-testid="location-input-autocomplete-input"]', "Nagpur")]


def test_indeed_reports_a_location_indeed_does_not_offer_without_saving_it(tmp_path):
    page = FakeIndeed(location="")
    page.location_options = ["Nagpur Cantonment, Maharashtra"]
    ok, message = _fill_indeed(page, tmp_path, fields=["contact"])
    assert ok is False and "location: Indeed offered no entry" in message
    assert "already in place nothing" in message  # not reported as fine and as failed at once
    assert page.s["location"] == "" and ('[data-testid="contact-info-save"]', None) not in page.clicks


def test_indeed_signed_out_or_excluded_term_changes_nothing(tmp_path):
    page = FakeIndeed(signed_in=False, resume="", job_titles=[])
    ok, message = _fill_indeed(page, tmp_path)
    assert ok is False and "Not signed in to Indeed" in message
    assert page.clicks == [] and page.fills == [] and page.uploads == []

    blocked = FakeIndeed(job_titles=[])
    with pytest.raises(ExcludedTermError):
        _fill_indeed(blocked, tmp_path, config={"search": {"roles": ["Acme Loans Officer"]}})
    assert blocked.gotos == []  # refused before the browser is touched


def test_indeed_old_field_names_are_reported_not_acted_on(tmp_path):
    page = FakeIndeed()
    ok, message = _fill_indeed(page, tmp_path, fields=["headline", "summary", "skills"])
    assert ok is False and "Indeed has no such section" in message and page.clicks == [] and page.fills == []


# --- Internshala -----------------------------------------------------------------------------

_JOB = {"type": "job", "designation": "Freelance AI Content Automation Specialist", "organization": "Self-employed", "profile": "Generative AI",
        "start": "2024-04-01", "end": "", "ongoing": True}
_PROJECT = {"title": "Roomly: Room Booking App", "start": "2025-02", "end": "2026-11", "link": "https://roomly.example.app", "ongoing": False}


class FakeInternshala(_FakeSite):
    def __init__(self, **state: Any) -> None:
        super().__init__()
        self.s: dict[str, Any] = {
            "signed_in": True, "objective": "AI engineer who ships.", "education": ["B.Sc. Computer Science | Example University | 2019 - 2023"],
            "experience": [dict(_JOB)], "trainings": [{"name": "Data Science", "organization": "Example Academy", "start": "2025-10-01", "end": "", "ongoing": True}],
            "projects": [dict(_PROJECT)], "skills": ["Python", "LangChain", "Amazon S3", "Generative AI Development", "MS-Excel"],
            "links": {"github": "https://github.com/asha", "portfolio": "https://roomly.example.app"},
        }
        self.s.update(state)
        self.modals: list[str] = []
        self.form: dict[str, Any] = {}
        self.offered: dict[str, list[str]] = {}
        self.query = ""
        self.picker: dict[str, str] = {}
        self.sample_kind = ""
        self.list_silent = False
        self.editable = ""

    def on_goto(self, url: str) -> None:
        self.modals, self.form = [], {}
        if not self.s["signed_in"]:
            self.url = "https://internshala.com/login/user"

    def read(self, script: str, arg: Any) -> Any:
        if script == internshala_mod._RESUME_JS:
            keys = ("objective", "education", "experience", "trainings", "projects", "skills", "links")
            return {"url": self.url, "ready": True, "objective_add": not self.s["objective"], "open_modals": list(self.modals), **{k: self.s[k] for k in keys}}
        if script == internshala_mod._MODAL_OPEN_JS:
            return arg in self.modals
        if script == internshala_mod._SKILL_OFFERS_JS:
            if "skill-modal" not in self.modals or not self.query or self.list_silent:
                return []
            return list(self.offered.get(self.query.lower(), ["No match found"]))
        if script == internshala_mod._FIELD_VALUE_JS:
            return self.form.get(arg, "")
        raise AssertionError(f"unexpected read: {script[:60]}")

    @property
    def top(self) -> str:
        return self.modals[-1] if self.modals else ""

    OPENERS = {"#career-objective-form-modal": "career-objective-modal", "#skill-form-modal": "skill-modal", "#project-resume": "project-modal",
               "#job": "internship-job-modal", "#work-modal": "work-samples-modal"}

    def matches(self, selector: str, text: str | None) -> int:
        if selector in self.OPENERS:
            if selector == "#career-objective-form-modal":
                return int(not self.modals and not self.s["objective"])
            return int(not self.modals)
        if selector == "ul.ui-autocomplete li.ui-menu-item":
            return sum(1 for o in self.offered.get(self.query.lower(), []) if o.lower() == str(text).lower())
        if selector == "#ui-datepicker-div td a":
            return int(bool(self.picker) and text == "1")
        if not selector.startswith(f"#{self.top}") or not self.top:
            return 0
        return 1

    def on_click(self, selector: str, text: str | None) -> None:
        if selector in self.OPENERS:
            self.modals.append(self.OPENERS[selector])
            self.form, self.query = {}, ""
        elif selector.endswith(" .close"):
            self.modals.pop()
        elif selector == "#skill-modal #skill":
            pass
        elif selector == "ul.ui-autocomplete li.ui-menu-item":
            self.s["skills"].append(next(o for o in self.offered[self.query.lower()] if o.lower() == str(text).lower()))
        elif selector == "#career-objective-modal #career-objective-submit":
            self.s["objective"] = self.form["career_objective_description"]
            self.modals.pop()
        elif "_date" in selector and "label" not in selector:
            self.picker = {"field": selector.split("#")[-1]}
        elif selector == "#ui-datepicker-div td a":
            self.form[self.picker["field"]] = f"{self.picker['year']}-{int(self.picker['month']) + 1:02d}-01"
            self.picker = {}
        elif 'label[for="other_experiences_title"]' in selector:  # a click elsewhere closes the month picker
            if self.picker.get("year"):
                self.form[self.picker["field"]] = f"{self.picker['year']}-{int(self.picker['month']) + 1:02d}"
            self.picker = {}
        elif "label[for=" in selector:
            box = re.search(r'label\[for="(.+)"\]', selector).group(1)
            self.form[box] = not self.form.get(box)
        elif selector.endswith(".note-editable"):
            pass
        elif selector == "#project-modal #project-submit":
            f = self.form
            if f.get("other_experiences_title") and f.get("other_experiences_project_start_date") and (f.get("other_experiences_project_end_date") or f.get("other_experiences_project_is_on_going")):
                self.s["projects"].append({"title": f["other_experiences_title"], "start": f["other_experiences_project_start_date"], "end": f.get("other_experiences_project_end_date", ""),
                                           "link": f.get("other_experiences_project_link", ""), "ongoing": bool(f.get("other_experiences_project_is_on_going")), "description": f.get("other_experiences_project_description", "")})
                self.modals.pop()
        elif selector == "#internship-job-modal #internship-job-submit":
            f = self.form
            if f.get("experience_designation") and f.get("experience_organization") and f.get("experience_start_date") and (f.get("experience_end_date") or f.get("experience_on_going")):
                self.s["experience"].append({"type": "job", "designation": f["experience_designation"], "organization": f["experience_organization"], "profile": f.get("experience_profile", ""),
                                             "start": f["experience_start_date"], "end": f.get("experience_end_date", ""), "ongoing": bool(f.get("experience_on_going")),
                                             "remote": bool(f.get("experience_is_work_from_home")), "description": f.get("experience_description", "")})
                self.modals.pop()
        elif selector.startswith("#work-samples-modal #to_add_"):
            self.sample_kind = selector.split("#to_add_")[-1]
            self.modals.append("work-sample-single-modal")
        elif selector == "#work-sample-single-modal #work-sample-submit":
            self.s["links"][self.sample_kind] = self.form["link"]
            self.modals.pop()
        else:
            raise AssertionError(f"unexpected click: {selector} {text}")

    def on_fill(self, selector: str, value: str, typed: bool = False) -> None:
        assert self.top and selector.startswith(f"#{self.top}"), f"filled outside the open form: {selector}"
        if selector == "#skill-modal #skill":
            self.query = value
        elif selector.endswith(".note-editable"):
            self.editable = value  # the field behind it follows only a real key press
        else:
            self.form[selector.split("#")[-1]] = value

    def on_key(self, key: str) -> None:
        if key == "Backspace" and self.editable:
            field = "other_experiences_project_description" if self.top == "project-modal" else "experience_description"
            self.form[field] = html.escape(self.editable, quote=False)  # as the live editor stores it

    def on_select(self, selector: str, value: str) -> None:
        self.picker["year" if "year" in selector else "month"] = value

    def value_of(self, selector: str) -> Any:
        if selector.endswith("ui-datepicker-month"):
            return self.picker.get("month", "0")
        return self.form.get(selector.split("#")[-1], "")


def _fill_internshala(page: FakeInternshala, **kwargs: Any) -> tuple[bool, str]:
    kwargs.setdefault("profile", PROFILE)
    return InternshalaAdapter().fill_profile(page, {}, exclude_terms=["Acme Loans"], **kwargs)


def test_internshala_texts_dates_and_links_come_from_the_profile():
    assert internshala_mod.parse_duration("Apr 2024 \u2013 Present") == ("2024-04", "", True)
    assert internshala_mod.parse_duration("February 2025 - Nov. 2026") == ("2025-02", "2026-11", False)
    assert internshala_mod.parse_duration("2024") == ("", "", False)
    assert internshala_mod.github_profile_link(PROFILE) == "https://github.com/asha"  # the profile, not the repository
    assert internshala_mod.project_key(PROFILE["projects"][0]) == "Roomly"
    assert internshala_mod.project_link(PROFILE["projects"][0], PROFILE) == "https://roomly.example.app"
    assert internshala_mod.project_link({"name": "Other Thing"}, PROFILE) == ""
    assert internshala_mod.job_profile_label("Freelance AI Content Automation Specialist", ["used generative image models"]) == "Generative AI"
    assert internshala_mod.job_profile_label("Freelance Illustrator") == "Illustrator"
    long_text = "First sentence is here. " * 30
    cut = internshala_mod.cut_text(long_text, 300)
    assert len(cut) <= 300 and cut.endswith(".")
    assert internshala_mod.internshala_objective({"naukri_summary": long_text}, PROFILE) == PROFILE["summary"]  # the resume's own words win
    assert len(internshala_mod.internshala_objective({"naukri_summary": long_text}, {})) <= 300
    assert internshala_mod.skill_names_to_try("AWS S3") == ["AWS S3", "Amazon S3"]
    assert internshala_mod.skill_on_resume("AWS S3", ["Amazon S3"]) and internshala_mod.skill_on_resume("Generative AI", ["Generative AI Development"])
    assert not internshala_mod.skill_on_resume("LangGraph", ["LangChain", "Python"])


def test_internshala_read_gives_sections():
    profile = InternshalaAdapter().read_profile(FakeInternshala())
    assert profile["logged_in"] is True and profile["objective"] == "AI engineer who ships."
    assert profile["experience"][0]["designation"] == "Freelance AI Content Automation Specialist"
    assert profile["projects"][0]["title"] == "Roomly: Room Booking App" and len(profile["skills"]) == 5
    assert profile["links"] == {"github": "https://github.com/asha", "portfolio": "https://roomly.example.app"}
    lines = describe_profile_sections("internshala", profile)
    assert any(line.startswith("Skills (5): Python") for line in lines) and any("Roomly" in line for line in lines)
    assert InternshalaAdapter().read_profile(FakeInternshala(signed_in=False))["logged_in"] is False


def test_internshala_complete_resume_is_left_exactly_as_it_is(tmp_path):
    state = tmp_path / "skills.json"
    page = FakeInternshala()
    page.offered = {}  # LangGraph is on the resume file but not in Internshala's list
    before = json.loads(json.dumps(page.s))
    ok, message = _fill_internshala(page, skill_state_path=state)
    assert ok is False and "updated nothing" in message and "failed nothing" in message
    assert page.s == before and page.modals == []
    assert "skills Internshala's list does not offer: LangGraph" in message
    # Only the skill search was opened and closed again; nothing was submitted.
    assert {c[0] for c in page.clicks} == {"#skill-form-modal", "#skill-modal #skill", "#skill-modal .close"}
    assert json.loads(state.read_text(encoding="utf-8"))["not_offered"].keys() == {"langgraph"}

    again = FakeInternshala()
    _fill_internshala(again, skill_state_path=state)
    assert again.clicks == [] and again.typed == []  # searched a moment ago: not searched again


def test_internshala_adds_a_skill_only_under_the_exact_name_the_list_offers(tmp_path):
    page = FakeInternshala()
    page.offered = {"langgraph": ["LangGraph Studio", "LangGraph"]}
    ok, message = _fill_internshala(page, fields=["skills"], skill_state_path=tmp_path / "s.json")
    assert ok is True and "skills (added LangGraph)" in message
    assert page.s["skills"][-1] == "LangGraph" and page.modals == []

    near = FakeInternshala()
    near.offered = {"langgraph": ["LangGraph Studio", "Graph Theory"]}
    ok, message = _fill_internshala(near, fields=["skills"])
    assert ok is False and "LangGraph" not in near.s["skills"] and "LangGraph Studio" not in near.s["skills"]


def test_internshala_writes_a_missing_objective_within_the_limit():
    page = FakeInternshala(objective="")
    ok, message = _fill_internshala(page, fields=["summary"])
    assert ok is True and "career objective" in message
    assert page.s["objective"] == PROFILE["summary"] and len(page.s["objective"]) <= 300

    kept = FakeInternshala(objective="My own words.")
    _fill_internshala(kept, fields=["summary"])
    assert kept.s["objective"] == "My own words." and kept.clicks == []


def test_internshala_silent_skill_list_is_a_failure_not_a_missing_skill(tmp_path):
    state = tmp_path / "s.json"
    page = FakeInternshala()
    page.list_silent = True
    ok, message = _fill_internshala(page, fields=["skills"], skill_state_path=state)
    assert ok is False and "did not answer" in message and "does not offer" not in message
    assert not state.exists() and page.modals == []  # searched again next time


def test_internshala_reports_skills_added_before_a_later_one_failed(tmp_path):
    page = FakeInternshala(skills=["Python", "Amazon S3", "Generative AI Development"])
    page.offered = {"langchain": ["LangChain"], "langgraph": ["LangGraph"]}
    adapter, real = InternshalaAdapter(), InternshalaAdapter._add_skill

    def add(self, pg, skill, have):
        if skill == "LangGraph":
            raise RuntimeError("the form #skill-modal did not open")
        return real(self, pg, skill, have)

    adapter._add_skill = add.__get__(adapter)
    ok, message = adapter.fill_profile(page, {}, fields=["skills"], profile=PROFILE, exclude_terms=[], skill_state_path=tmp_path / "s.json")
    assert ok is False and "skills (added LangChain)" in message and "skill LangGraph (the form" in message


def test_internshala_says_which_skills_were_not_searched_yet(tmp_path, monkeypatch):
    monkeypatch.setattr(internshala_mod, "MAX_SKILL_LOOKUPS", 1)
    page = FakeInternshala(skills=[])
    _ok, message = _fill_internshala(page, fields=["skills"], skill_state_path=tmp_path / "s.json")
    assert len(page.typed) == 1 and "left for the next run" in message
    searched, waiting = message.split("does not offer: ")[1].split("skills left for the next run")
    assert "Python" in searched + waiting and "LangGraph" in searched + waiting
    assert searched.count(",") == 1  # one name, then the separator: only the searched skill is called "not offered"


def test_internshala_related_skills_are_each_searched_and_text_is_not_repeated():
    skills = ["Text Classification", "NLTK", "TF-IDF", "Claude", "Claude Code", "GitHub Actions", "Git", "git"]
    assert internshala_mod.resume_skills({"skills": skills}) == skills[:-1]
    assert not internshala_mod.skill_on_resume("Text Classification", ["NLTK"]) and not internshala_mod.skill_on_resume("Git", ["GitHub"])
    text = internshala_mod.project_description({"description": "Built it.", "highlights": ["Built it.", "Shipped it."]})
    assert text == "Built it. Shipped it."


def test_internshala_symbols_keep_skills_apart():
    on = internshala_mod.skill_on_resume
    assert not on("C++", ["C", "C#"]) and not on(".NET", ["Net"]) and on("C++", ["C++"]) and on("Node.js", ["Node.js"])


def test_internshala_same_job_under_another_title_is_not_added_twice():
    page = FakeInternshala(experience=[dict(_JOB, designation="AI Content Automation Specialist")])
    ok, message = _fill_internshala(page, fields=["experience"])
    assert ok is False and page.clicks == [] and "job Freelance AI Content Automation Specialist" in message.split("skipped")[0]

    unnamed = dict(PROFILE, experience=[{"role": "Data Intern", "duration": "Jan 2024 - Mar 2024"}])
    page = FakeInternshala(experience=[])
    ok, message = _fill_internshala(page, fields=["experience"], profile=unnamed)
    assert ok is False and page.clicks == [] and "names no employer" in message


def test_internshala_text_with_symbols_reaches_the_form_and_a_wrong_month_does_not():
    text = "Produced R&D images for sellers <10 at a time."
    prof = dict(PROFILE, experience=[dict(PROFILE["experience"][0], highlights=[text])])
    page = FakeInternshala(experience=[])
    ok, message = _fill_internshala(page, fields=["experience"], profile=prof)
    assert ok is True, message

    page = FakeInternshala(experience=[])
    pick = page.on_select
    page.on_select = lambda sel, value: pick(sel, "0" if "month" in sel else value)  # the month choice is lost
    ok, message = _fill_internshala(page, fields=["experience"])
    assert ok is False and "month of 2024-04 was not taken" in message and page.s["experience"] == [] and page.modals == []


def test_internshala_adds_a_missing_job_from_the_profile():
    page = FakeInternshala(experience=[])
    ok, message = _fill_internshala(page, fields=["experience"])
    assert ok is True, message
    job = page.s["experience"][0]
    assert (job["designation"], job["organization"], job["profile"]) == ("Freelance AI Content Automation Specialist", "Self-employed", "Generative AI")
    assert job["start"] == "2024-04-01" and job["ongoing"] is True and job["remote"] is True and job["end"] == ""
    assert job["description"] == PROFILE["experience"][0]["highlights"][0]


def test_internshala_does_not_invent_dates_or_a_location():
    undated = dict(PROFILE, experience=[{"role": "Freelance Designer", "company": "Self-employed", "highlights": ["x"]}])
    page = FakeInternshala(experience=[], projects=[])
    ok, message = _fill_internshala(page, fields=["experience", "projects"], profile=undated)
    assert ok is False and page.clicks == [] and page.s["experience"] == [] and page.s["projects"] == []
    assert "profile.json has no dates for it" in message and "it needs start and end months and profile.json has none" in message

    office = dict(PROFILE, experience=[{"role": "Analyst", "company": "Globex", "duration": "Jan 2023 - Mar 2024", "highlights": ["x"]}])
    page = FakeInternshala(experience=[])
    ok, message = _fill_internshala(page, fields=["experience"], profile=office)
    assert ok is False and page.clicks == [] and "it needs a work location" in message


def test_internshala_adds_a_missing_project_when_the_profile_gives_its_dates():
    dated = dict(PROFILE, projects=[dict(PROFILE["projects"][0], duration="Feb 2025 - Nov 2026")])
    page = FakeInternshala(projects=[])
    ok, message = _fill_internshala(page, fields=["projects"], profile=dated)
    assert ok is True, message
    project = page.s["projects"][0]
    assert (project["title"], project["start"], project["end"]) == ("Roomly: Room Booking App", "2025-02", "2026-11")
    assert project["link"] == "https://roomly.example.app" and project["description"].startswith("App for booking meeting rooms.")


def test_internshala_adds_missing_links_and_keeps_the_ones_that_are_there():
    page = FakeInternshala(links={"github": "", "portfolio": "https://my-own-site.example"})
    ok, message = _fill_internshala(page, fields=["links"])
    assert ok is True, message
    assert page.s["links"] == {"github": "https://github.com/asha", "portfolio": "https://my-own-site.example"}
    assert page.modals == [] and "portfolio link (https://my-own-site.example)" in message


def test_internshala_a_refused_form_is_closed_and_reported():
    page = FakeInternshala(experience=[])
    page.on_select = lambda selector, value: None  # the date picker takes no value
    ok, message = _fill_internshala(page, fields=["experience"])
    assert ok is False and "experience (" in message and page.s["experience"] == [] and page.modals == []


def test_internshala_signed_out_or_excluded_term_changes_nothing():
    page = FakeInternshala(signed_in=False, objective="")
    ok, message = _fill_internshala(page)
    assert ok is False and "Not signed in to Internshala" in message and page.clicks == []

    blocked = FakeInternshala(objective="")
    with pytest.raises(ExcludedTermError):
        _fill_internshala(blocked, profile=dict(PROFILE, summary="Worked at Acme Loans."))
    assert blocked.gotos == []
