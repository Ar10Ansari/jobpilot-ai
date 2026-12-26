"""Regression tests for two profile-fill defects found while completing the live profiles.

- Wellfound does not save the bio / "What I've built" text on blur: the form shows a
  Save button after a change, and the text is lost on reload unless it is clicked.
- Internshala's /student/resume can redirect to the job that was last being applied to.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock

import jobpilot.platforms.internshala as internshala_mod
import jobpilot.platforms.wellfound as wellfound_mod
from jobpilot.platforms.internshala import InternshalaAdapter
from jobpilot.platforms.wellfound import WellfoundAdapter


class _RedirectingPage:
    """Fake page whose /student/resume lands on `redirect_to` (when given)."""

    def __init__(self, redirect_to: str = "") -> None:
        self.url = ""
        self.gotos: list[str] = []
        self._redirect_to = redirect_to

    def goto(self, url: str, **_: Any) -> None:
        self.gotos.append(url)
        if url.endswith("/student/resume") and self._redirect_to:
            self.url = self._redirect_to
        elif url.endswith("/student/interstitial"):
            self.url = "https://internshala.com/student/resume?detail_source=resume_direct"
        else:
            self.url = url


def test_internshala_resume_page_falls_back_to_edit_resume_link(monkeypatch) -> None:
    monkeypatch.setattr(internshala_mod.time, "sleep", lambda _s: None)
    page = _RedirectingPage(redirect_to="https://internshala.com/job/detail/some-job-123")

    InternshalaAdapter()._open_resume_page(page)

    assert page.gotos == [
        "https://internshala.com/student/resume",
        "https://internshala.com/student/interstitial",
    ]
    assert "/student/resume" in page.url


def test_internshala_resume_page_no_fallback_when_it_opens(monkeypatch) -> None:
    monkeypatch.setattr(internshala_mod.time, "sleep", lambda _s: None)
    page = _RedirectingPage()

    InternshalaAdapter()._open_resume_page(page)

    assert page.gotos == ["https://internshala.com/student/resume"]


def test_wellfound_clicks_the_form_save_button_after_a_text_change(monkeypatch) -> None:
    monkeypatch.setattr(wellfound_mod.time, "sleep", lambda _s: None)
    save_btn = MagicMock()
    save_btn.count.return_value = 1
    page = MagicMock()
    page.locator.return_value.first = save_btn

    saved = WellfoundAdapter()._save_textarea_form(page, "#form-input--whatIveBuilt")

    assert saved is True
    save_btn.click.assert_called_once()
    selector = page.locator.call_args.args[0]
    assert "form:has(#form-input--whatIveBuilt)" in selector
    assert "Save" in selector


def test_wellfound_save_is_skipped_when_no_save_button_shows(monkeypatch) -> None:
    monkeypatch.setattr(wellfound_mod.time, "sleep", lambda _s: None)
    save_btn = MagicMock()
    save_btn.count.return_value = 0
    page = MagicMock()
    page.locator.return_value.first = save_btn

    saved = WellfoundAdapter()._save_textarea_form(page, "#form-input--bio")

    assert saved is False
    save_btn.click.assert_not_called()
