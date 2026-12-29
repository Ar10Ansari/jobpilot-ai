"""Guards that keep made-up or stale text away from employers: the LinkedIn CV upload and the fallback cover note."""

from __future__ import annotations

import pytest


class _FakeInputs:
    def __init__(self, n: int, fail: bool):
        self.n, self.fail, self.sent = n, fail, []

    def count(self) -> int:
        return self.n

    def nth(self, _idx: int) -> _FakeInputs:
        return self

    def set_input_files(self, path: str) -> None:
        if self.fail:
            raise RuntimeError("upload refused")
        self.sent.append(path)


class _FakeResumeModal:
    def __init__(self, inputs: _FakeInputs, text: str = ""):
        self.inputs, self.text = inputs, text

    def locator(self, _selector: str) -> _FakeInputs:
        return self.inputs

    def inner_text(self, timeout: int = 0) -> str:
        return self.text


def test_linkedin_stops_when_the_cv_upload_fails(tmp_path):
    # LinkedIn pre-selects an older stored CV; a failed upload must not let Submit send that one.
    from jobpilot.forms import ManualRequiredError
    from jobpilot.platforms.linkedin import LinkedInAdapter

    adapter = LinkedInAdapter.__new__(LinkedInAdapter)
    cv = tmp_path / "cv_job_7.pdf"
    with pytest.raises(ManualRequiredError):
        adapter._attach_resume(_FakeResumeModal(_FakeInputs(1, fail=True)), cv, live=True)


def test_linkedin_stops_on_a_stored_cv_with_no_upload_field(tmp_path):
    from jobpilot.forms import ManualRequiredError
    from jobpilot.platforms.linkedin import LinkedInAdapter

    adapter = LinkedInAdapter.__new__(LinkedInAdapter)
    cv = tmp_path / "cv_job_7.pdf"
    # Any other stored CV would replace this job's tailored one: no question, so a manual kit is built.
    for stored in ("cv_job_391.pdf", "asha_devi_rao_resume.pdf"):
        with pytest.raises(ManualRequiredError) as err:
            adapter._attach_resume(_FakeResumeModal(_FakeInputs(0, fail=False), f"Resume\n{stored}"), cv, live=True)
        assert err.value.question == "" and "not submitting" in err.value.reason
    # For an untailored file, a stored one is reported by name; the gate then refuses any but the listed file.
    adapter._attach_resume(_FakeResumeModal(_FakeInputs(0, fail=False), "Resume\nmine.pdf"), tmp_path / "resume.pdf", live=True)
    assert adapter._cv_sent == {"kind": "stored", "name": "mine.pdf"}
    # Its own file name on the review step is fine, and so is a step with no CV on it at all.
    adapter._attach_resume(_FakeResumeModal(_FakeInputs(0, fail=False), "Resume\ncv_job_7.pdf"), cv, live=True)
    adapter._attach_resume(_FakeResumeModal(_FakeInputs(0, fail=False), "Contact info"), cv, live=True)


def test_linkedin_uploads_the_cv_and_dry_run_uploads_nothing(tmp_path):
    from jobpilot.platforms.linkedin import LinkedInAdapter

    adapter = LinkedInAdapter.__new__(LinkedInAdapter)
    cv = tmp_path / "cv_job_7.pdf"
    live_inputs, dry_inputs = _FakeInputs(1, fail=False), _FakeInputs(1, fail=False)
    adapter._attach_resume(_FakeResumeModal(live_inputs), cv, live=True)
    adapter._attach_resume(_FakeResumeModal(dry_inputs), cv, live=False)
    assert live_inputs.sent == [str(cv)] and dry_inputs.sent == []


def test_fallback_cover_note_describes_nestaro_as_the_resume_does():
    from jobpilot.tailor import _fallback_tailored

    profile = {"name": "A", "skills": ["Python"], "projects": [{"name": "Nestaro: Recipe Sharing Marketplace Live Product"}]}
    note = _fallback_tailored({"title": "AI Engineer", "company": "Acme"}, profile, []).cover_note
    assert "e-commerce" not in note and "I built Nestaro" in note


def _guard_profile() -> dict:
    return {
        "name": "A",
        "skills": ["Python", "LangChain", "Retrieval-Augmented Generation (RAG)", "NestJS", "PostgreSQL", "React"],
        "projects": [{"name": "Nestaro: Recipe Sharing Marketplace Live Product", "tech_stack": ["React", "NestJS", "PostgreSQL"],
                      "highlights": ["Backend: NestJS 11 REST API.", "Database: PostgreSQL 16 with Prisma ORM."]}],
    }


def test_claim_check_flags_puffery_and_a_skill_the_project_did_not_use():
    from jobpilot.tailor import unsupported_claims

    profile = _guard_profile()
    assert unsupported_claims("I built Nestaro with NestJS and PostgreSQL. I also work with RAG and LangChain.", profile) == []
    assert unsupported_claims("I built Nestaro, a marketplace using RAG and LangChain.", profile) == ["nestaro + langchain", "nestaro + rag"]
    assert "proven track record" in unsupported_claims("I have a proven track record of scalable systems.", profile)


def test_ai_note_with_an_unsupported_claim_is_replaced_by_the_fact_only_note():
    from unittest.mock import MagicMock

    from jobpilot.tailor import TailoredContent, tailor_for_job, unsupported_claims

    gemini = MagicMock()
    gemini.generate_json.return_value = TailoredContent(
        cover_note="I built Nestaro, a high-traffic marketplace using RAG.", email_subject="S", email_body="Body"
    )
    profile = _guard_profile()
    out = tailor_for_job({"title": "AI Engineer", "company": "Acme", "description": "RAG"}, profile, gemini=gemini, exclude_terms=[])
    assert "high-traffic" not in out.cover_note and "I built Nestaro with React" in out.cover_note
    assert unsupported_claims(f"{out.cover_note}\n{out.email_body}", profile) == []  # the fact-only note passes its own check
