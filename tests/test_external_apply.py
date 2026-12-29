"""Tests for safe external company-site ATS form handling."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from jobpilot.forms import FormAnswerer
from jobpilot.platforms.external_apply import apply_on_external_site
from jobpilot.tailor import TailoredContent


class _FakeLocator:
    def __init__(self, count: int = 0, visible: bool = True, text: str = "", value: str = "", attrs: dict | None = None):
        self._count = count
        self._visible = visible
        self._text = text
        self._value = value
        self._attrs = attrs or {}
        self.clicked = False
        self.filled_values: list[str] = []
        self.uploaded_files: list[str] = []

    @property
    def first(self):
        return self

    def count(self) -> int:
        return self._count

    def nth(self, _idx: int):
        return self

    def is_visible(self, timeout: int = 0) -> bool:
        return self._visible

    def inner_text(self, timeout: int = 0) -> str:
        return self._text

    def input_value(self, timeout: int = 0) -> str:
        return self._value

    def get_attribute(self, name: str) -> str | None:
        return self._attrs.get(name)

    def click(self) -> None:
        self.clicked = True

    def fill(self, val: str) -> None:
        self.filled_values.append(val)

    def set_input_files(self, path: str) -> None:
        self.uploaded_files.append(path)


class _FakeExternalPage:
    def __init__(self, url: str, body_text: str, after_submit_text: str = ""):
        self.url = url
        self._body_text = body_text
        self._after_submit_text = after_submit_text
        self._submitted = False
        self.closed = False
        self._file_loc = _FakeLocator(count=1)
        self._email_loc = _FakeLocator(count=1, attrs={"name": "email", "aria-label": "Email"})
        self._submit_loc = _FakeLocator(count=1)
        self._empty_loc = _FakeLocator(count=0, visible=False)

        orig_click = self._submit_loc.click

        def _on_submit_click():
            orig_click()
            self._submitted = True
            if self._after_submit_text:
                self._body_text = self._after_submit_text

        self._submit_loc.click = _on_submit_click

    def title(self) -> str:
        return "Careers"

    def wait_for_load_state(self, *_args, **_kwargs) -> None:
        pass

    def close(self) -> None:
        self.closed = True

    def locator(self, sel: str):
        if sel == "body":
            return _FakeLocator(count=1, text=self._body_text)
        if 'input[type="file"]' in sel and "form" not in sel:
            return self._file_loc
        if "form input" in sel:
            return _FakeLocator(count=1)
        if "textarea" in sel and "input" in sel:
            return self._email_loc
        if "Submit" in sel or 'input[type="submit"]' in sel:
            return self._submit_loc
        return self._empty_loc


def _make_answerer() -> FormAnswerer:
    return FormAnswerer(
        answers={"personal": {"email": "asha.rao@example.com"}},
        profile={"name": "Asha Devi Rao"},
        gemini=None,
    )


def _make_tailored() -> TailoredContent:
    return TailoredContent(
        cover_note="Excited to apply.",
        email_subject="Application",
        email_body="Hello",
    )


def test_external_apply_dry_run_fills_but_never_submits(tmp_path: Path):
    """Dry runs open the external site and fill the form, but stop before the final Submit."""
    from unittest.mock import patch

    import jobpilot.platforms.external_apply as ext

    ext_page = _FakeExternalPage("https://company.com/apply", "Apply for AI Engineer")
    btn = _FakeLocator(count=1)
    page = SimpleNamespace(url="https://www.naukri.com/job/123", context=None)
    with patch.object(ext, "_advance_past_redirect_or_landing", return_value=(ext_page, False)),          patch.object(ext, "_has_already_applied_marker", return_value=False),          patch.object(ext, "_fill_external_form", return_value=(True, "Dry run filled 3 field(s)", "")) as fill,          patch.object(ext.time, "sleep"):
        res = apply_on_external_site(
            page, btn, {"url": "https://www.naukri.com/job/123"}, _make_tailored(), _make_answerer(), tmp_path / "r.pdf", live=False
        )
    assert res.status == "dry_run_ok"
    assert fill.call_args.kwargs["submit"] is False


def test_external_apply_stops_on_captcha(tmp_path: Path):
    ext_page = _FakeExternalPage("https://company.com/apply", "Please verify you are human")

    class _Ctx:
        def expect_page(self, timeout=5000):
            class _CM:
                def __enter__(self_cm):
                    return SimpleNamespace(value=ext_page)

                def __exit__(self_cm, *args):
                    return False

            return _CM()

    btn = _FakeLocator(count=1)
    page = SimpleNamespace(url="https://www.naukri.com/job/123", context=_Ctx())
    res = apply_on_external_site(
        page, btn, {"url": "https://www.naukri.com/job/123"}, _make_tailored(), _make_answerer(), tmp_path / "r.pdf", live=True
    )
    assert res.status == "manual"
    assert "CAPTCHA" in res.notes
    assert ext_page.closed is True


def test_external_apply_submits_direct_form(tmp_path: Path):
    resume = tmp_path / "resume.pdf"
    resume.write_bytes(b"%PDF-1.4")
    ext_page = _FakeExternalPage(
        "https://company.com/careers/apply",
        "Apply for AI Engineer",
        after_submit_text="Thank you for applying! Your application has been submitted.",
    )

    class _Ctx:
        def expect_page(self, timeout=5000):
            class _CM:
                def __enter__(self_cm):
                    return SimpleNamespace(value=ext_page)

                def __exit__(self_cm, *args):
                    return False

            return _CM()

    btn = _FakeLocator(count=1)
    page = SimpleNamespace(url="https://www.naukri.com/job/123", context=_Ctx())
    res = apply_on_external_site(
        page, btn, {"url": "https://www.naukri.com/job/123", "title": "AI Engineer", "company": "Acme"},
        _make_tailored(), _make_answerer(), resume, live=True
    )
    assert res.status == "applied"
    assert ext_page._file_loc.uploaded_files == [str(resume)]
    assert ext_page._email_loc.filled_values == ["asha.rao@example.com"]
    assert ext_page.closed is True


def _submit_external(tmp_path: Path, url: str, before: str, after: str):
    resume = tmp_path / "resume.pdf"
    resume.write_bytes(b"%PDF-1.4")
    ext_page = _FakeExternalPage(url, before, after_submit_text=after)

    class _Ctx:
        def expect_page(self, timeout=5000):
            class _CM:
                def __enter__(self_cm):
                    return SimpleNamespace(value=ext_page)

                def __exit__(self_cm, *args):
                    return False

            return _CM()

    page = SimpleNamespace(url="https://www.naukri.com/job/123", context=_Ctx())
    return apply_on_external_site(
        page, _FakeLocator(count=1), {"url": "https://www.naukri.com/job/123", "title": "AI Engineer", "company": "Acme"},
        _make_tailored(), _make_answerer(), resume, live=True,
    )


def test_external_submit_is_not_confirmed_by_a_word_that_was_already_in_the_url(tmp_path: Path):
    # "success" is part of the job slug, and the form came back with validation errors.
    res = _submit_external(
        tmp_path,
        "https://company.com/careers/ai-customer-success-engineer/apply",
        "Apply for AI Customer Success Engineer",
        "Phone number is required. Please enter a valid phone number.",
    )
    assert res.status != "applied", res.notes


def test_external_submit_is_not_confirmed_by_wording_that_was_there_before_the_click(tmp_path: Path):
    text = "Send us your resume and we will get back to you. Apply for AI Engineer"
    res = _submit_external(tmp_path, "https://company.com/careers/apply", text, text + " ")
    assert res.status != "applied" or "confirmation text not detected" in res.notes, res.notes


def test_external_submit_that_lands_on_an_error_page_is_not_applied(tmp_path: Path):
    res = _submit_external(
        tmp_path, "https://company.com/careers/apply", "Apply for AI Engineer",
        "Something went wrong (500). Try again later.",
    )
    assert res.status == "manual"
    assert "error after Submit" in res.notes
