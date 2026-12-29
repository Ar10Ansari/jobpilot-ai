"""No personal details in the engine: facts come from the profile."""

from jobpilot.profile_facts import education_years, portfolio_link, project_link, short_institution
from jobpilot.tailor import _fallback_tailored, profile_for_job

PROFILE = {
    "name": "Asha Devi Rao",
    "email": "asha.rao@example.com",
    "phone": "+91-90000-00000",
    "links": ["github.com/asharao", "nestaro.example.app"],
    "skills": ["Python", "SQL"],
    "projects": [{"name": "Nestaro: Recipe Box", "tech_stack": ["React", "NestJS"]}],
    "education": [{"degree": "B.Sc. in Physics", "institution": "Example State University", "year": "Oct 2018 - Oct 2021"}],
}
JOB = {"title": "AI Engineer", "company": "Acme"}


def test_fallback_copy_states_only_what_the_profile_has():
    full = _fallback_tailored(JOB, PROFILE, [])
    assert "B.Sc. in Physics (2021)" in full.cover_note and "Nestaro with React, NestJS" in full.cover_note
    assert full.email_body.endswith("Asha Devi Rao")

    bare = _fallback_tailored(JOB, {"name": "Asha Devi Rao"}, [])
    text = " ".join((bare.cover_note, bare.email_body, bare.tailored_summary or ""))
    for invented in ("B.S.", "Physics", "RAG", "LangChain", "NestJS", "I built", "Built", "http"):
        assert invented not in text


def test_facts_from_the_profile():
    edu = PROFILE["education"][0]
    assert short_institution(edu) == "state university" and education_years(edu) == ("2018", "2021")
    assert education_years({"year": "2021"}) == ("", "2021") and education_years({}) == ("", "")
    assert project_link(PROFILE["projects"][0], PROFILE) == "https://nestaro.example.app"
    assert portfolio_link({"links": ["github.com/asharao"]}) == ""


def test_creative_cv_adds_the_link_named_after_the_project():
    profile = {**PROFILE, "creative": {"summary": "Video work"}}
    shaped = profile_for_job({"title": "AI Video Editor"}, profile)
    assert shaped["projects"][0]["url"] == "nestaro.example.app"
    assert "url" not in PROFILE["projects"][0]
