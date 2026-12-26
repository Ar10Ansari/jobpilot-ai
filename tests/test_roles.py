"""The relevance gate and the generated wording follow search.roles."""

from __future__ import annotations

import re
from unittest.mock import MagicMock

from jobpilot.ats_resume import render_jake_onepage_tex
from jobpilot.forms import FormAnswerer
from jobpilot.gemini_client import GeminiAPIError
from jobpilot.matcher import evaluate_job, get_exclude_title_terms, is_relevant_job, uses_ai_wording
from jobpilot.platforms.internshala import build_internshala_search_urls
from jobpilot.platforms.wellfound import _build_wellfound_discovery_urls
from jobpilot.profile_optimizer import audit_and_generate_profile_copy
from jobpilot.roles import title_matches_role
from jobpilot.tailor import draft_followup_email, tailor_for_job

AI_WORDS = re.compile(r"(?<![a-z])(ai|genai|generative|llms?)(?![a-z])", re.I)
ROLES = ["Backend Developer", "Data Analyst"]
PROFILE = {
    "name": "Ravi Kumar",
    "skills": ["Java", "Spring Boot", "SQL"],
    "projects": [{"name": "Ledger", "tech_stack": ["Java", "SQL"]}],
}
JOB = {"title": "Back-end Engineer", "company": "Acme", "location": "Remote", "description": "Java, Spring Boot and SQL services."}


def _config(roles: list[str]) -> dict:
    return {"search": {"roles": roles}, "matching": {}}


def _down() -> MagicMock:
    client = MagicMock()
    client.generate_json.side_effect = GeminiAPIError("503")
    return client


def test_title_matching_of_roles() -> None:
    assert title_matches_role("Back-end Engineer II", ["Backend Developer"])
    assert title_matches_role("Analyst - Data", ["Data Analyst"])
    assert title_matches_role("Backend Developer", ["Junior Backend Developer"])
    assert not title_matches_role("Frontend Developer", ["Backend Developer"])
    assert not title_matches_role("Technical Support Engineer", ["Backend Developer"])


def test_gate_follows_the_configured_roles() -> None:
    assert is_relevant_job(JOB["title"], JOB["description"], ROLES)[0]
    assert not is_relevant_job("Generative AI Engineer", "Build RAG agents.", ROLES)[0]
    assert not is_relevant_job(JOB["title"], JOB["description"], ["AI Engineer"])[0]
    mixed = ["AI Engineer", "Backend Developer"]
    assert is_relevant_job(JOB["title"], JOB["description"], mixed)[0]
    assert is_relevant_job("Generative AI Engineer", "Build RAG agents.", mixed)[0]


def test_non_ai_roles_score_without_ai_wording_and_beat_the_default_excludes() -> None:
    cfg = _config(ROLES)
    client = _down()
    decision = evaluate_job(dict(JOB), PROFILE, gemini=client, config=cfg)
    assert decision.status == "queued"
    assert decision.reason.startswith("Heuristic") and not AI_WORDS.search(decision.reason)
    sent = client.generate_json.call_args.kwargs
    assert not AI_WORDS.search(sent["prompt"] + sent["system_instruction"])

    assert "data analyst" not in get_exclude_title_terms(cfg)
    assert "data analyst" in get_exclude_title_terms(_config(["AI Engineer"]))
    analyst = evaluate_job({**JOB, "title": "Data Analyst"}, PROFILE, gemini=_down(), config=cfg)
    assert analyst.status == "queued"
    manager = {**JOB, "title": "Product Manager"}
    assert evaluate_job(manager, PROFILE, gemini=_down(), config=_config(["Product Manager"])).status == "queued"
    senior = {**JOB, "title": "Senior Product Manager"}
    assert evaluate_job(senior, PROFILE, gemini=_down(), config=_config(["Product Manager"])).skip_category == "senior_title"


def test_cover_note_email_followup_and_cv_have_no_ai_wording() -> None:
    client = _down()
    tailored = tailor_for_job(JOB, PROFILE, gemini=client, exclude_terms=[], roles=ROLES)
    followup = draft_followup_email(
        {"job_title": JOB["title"], "company": "Acme"}, PROFILE, gemini=_down(), exclude_terms=[], roles=ROLES
    )
    written = "\n".join(
        [tailored.cover_note, tailored.email_subject, tailored.email_body, tailored.tailored_summary, followup.body]
    )
    assert not AI_WORDS.search(written) and "Java" in written
    tex = render_jake_onepage_tex(PROFILE, JOB, tailored, roles=ROLES)
    assert "Generative" not in tex and "Java" in tex

    ai = tailor_for_job({"title": "AI Engineer", "company": "Acme"}, PROFILE, gemini=_down(), exclude_terms=[], roles=["AI Engineer"])
    assert "AI engineering initiatives" in ai.cover_note


def test_composed_form_answer_has_no_ai_wording() -> None:
    profile = {**PROFILE, "certifications": ["Java Foundations"]}
    answerer = FormAnswerer({}, profile, gemini=_down(), exclude_terms=[], roles=ROLES)
    answer = answerer.answer_question("What are you learning right now?", job_context=JOB)
    assert "Java Foundations" in answer and not AI_WORDS.search(answer)


def test_profile_copy_uses_the_configured_roles(tmp_path) -> None:
    client = _down()
    report = audit_and_generate_profile_copy(
        PROFILE, {}, {}, tmp_path / "copy.md", gemini=client, exclude_terms=[], roles=ROLES
    )
    assert report.recommended_copy.wellfound_target_roles == ROLES
    sent = client.generate_json.call_args.kwargs
    for text in ((tmp_path / "copy.md").read_text(encoding="utf-8"), sent["prompt"], sent["system_instruction"]):
        assert not AI_WORDS.search(text) and "Backend Developer" in text


def test_discovery_feeds_follow_the_roles() -> None:
    urls = build_internshala_search_urls(["Backend Developer"], ["Remote"])
    urls += [u for u, _ in _build_wellfound_discovery_urls(["Backend Developer"], ["India"])]
    assert urls and not any("artificial-intelligence" in u or "ai-engineer" in u or "full-stack" in u for u in urls)
    ai = build_internshala_search_urls(["AI Engineer"], ["India"])
    assert any("artificial-intelligence" in u for u in ai)
    retail = _build_wellfound_discovery_urls(["Retail Associate"], ["India"])
    assert retail[0][0].endswith("/retail-associate/india")


def test_ai_family_roles_keep_the_ai_gate_and_their_own_titles() -> None:
    for role in ("Machine Learning Engineer", "ML Engineer", "Data Scientist", "Deep Learning Engineer",
                 "Computer Vision Engineer"):
        assert is_relevant_job("Generative AI Engineer", "Build LLM and RAG systems.", [role])[0], role
        assert is_relevant_job(role, "Train and ship models.", [role])[0], role
        assert uses_ai_wording([role]), role
        assert not is_relevant_job(JOB["title"], JOB["description"], [role])[0], role
    cfg = _config(["Machine Learning Engineer"])
    cfg["search"]["exclude_title_terms"] = ["machine learning engineer", "sales"]
    assert get_exclude_title_terms(cfg) == ["sales"]
