"""Matching faults 2, 4, 5, 6 and 12 of 29 Dec 2026, and the pure functions other modules rely on.

Every posting here is invented for the test; the two site footers repeat the sites' standard wording.
"""

from __future__ import annotations

import copy
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from jobpilot.matcher import (
    MatchEvaluation,
    cooldown_blocks,
    decision_fingerprint,
    evaluate_job,
    is_ai_relevant_job,
    is_creative_job,
    is_staffing_spam,
    is_us_only_work_auth,
    job_region,
    passes_free_checks,
    strip_site_footer,
)
from jobpilot.tracker import JobTracker

PROFILE = {
    "name": "Asha Devi Rao",
    "email": "asha@example.com",
    "skills": ["Python", "RAG", "Runway", "ComfyUI", "Video editing"],
    "projects": [{"name": "Nestaro", "stack": ["React"]}],
}
CFG = {
    "search": {"roles": ["AI Engineer", "AI Video Creator"], "fullstack_titles": True},
    "matching": {"max_years_experience": 2, "review_max_years_experience": 2, "min_match_score": 65,
                 "company_cooldown_days": 30},
}
US_CFG = {**CFG, "search": {**CFG["search"], "require_sponsorship_offer": True}}

AI_VIDEO_TEXT = "Edit short videos for our channels. You will use AI tools such as Runway, Kling and ElevenLabs every day."
PLAIN_VIDEO_TEXT = "Edit wedding videos in Premiere Pro and After Effects, make reels and thumbnails, colour grading."
NAUKRI_FOOTER = (
    "\nBeware of imposters!\nNaukri.com does not promise a job or an interview in exchange of money. Fraudsters may ask "
    "you to pay in the pretext of registration fee, Refundable Fee\u2026Read more\nJobs you might be interested in\n"
    "AI Engineer - LangChain, RAG\nOther Company\nBengaluru"
)
INTERNSHALA_FOOTER = (
    "\nSave yourself from fraud!\n\nIf an employer asks you to pay any security deposit, registration fee, laptop fee, "
    "etc., do not pay and notify us immediately.\nInternship by Places\nInternship in Delhi"
)


def _gemini(score: int = 80, years: float = 0.0) -> MagicMock:
    gemini = MagicMock()
    gemini.generate_json.return_value = MatchEvaluation(score=score, years_required=years, reason="Fit")
    return gemini


def _job(title: str = "AI Engineer", description: str = "Build RAG apps with LangChain", **more) -> dict:
    return {"title": title, "company": "Acme", "location": "Bengaluru", "description": description, **more}


# --- Creative or tech ---


@pytest.mark.parametrize(
    ("title", "description", "creative"),
    [
        ("AI Video Creator", "", True),
        ("Video Editor", AI_VIDEO_TEXT, True),
        ("Graphic Designer & Vedio Editor", "Midjourney and Adobe Firefly for campaign images", True),
        ("Motion Graphics Designer", "Work with ComfyUI, Stable Diffusion and After Effects", True),
        ("Video Editor", PLAIN_VIDEO_TEXT, False),  # no AI tool named
        ("Video Editor", "Edit videos. Our startup has a long cash runway.", False),  # not the tool
        ("Media Associate", "AI video, image generation, storyboards and reels for brands", True),
        ("Media Associate", "Reels, storyboards, Photoshop and thumbnails", False),  # no AI at all
        ("Software Engineer", "Python and React. One feature is AI video generation.", False),
        ("AI Engineer", "Build text-to-video, image generation and AI avatars with Python and PyTorch", False),
        ("Full-Stack Engineer - Creative Tools", "React, Node, ElevenLabs, Runway and Kling APIs", False),
        ("AI Video Engineer", "Python, FastAPI, Docker and AWS services", False),
        ("Prompt Engineer", "Write prompts for Midjourney, Runway and Kling; storyboards", True),
        ("Prompt Engineer", "Write prompts for LLM and RAG apps in Python", False),
        ("Video Editing Trainer", "Teach Runway, Kling and Midjourney", False),
        ("Academy Ambassador", "Use AI-powered tools and AI tools for content creation and reels", False),
        ("", "", False),
    ],
)
def test_creative_or_tech(title: str, description: str, creative: bool) -> None:
    assert is_creative_job(title, description) is creative


def test_creative_job_ignores_the_other_jobs_a_site_lists_below_the_posting() -> None:
    others = "\nSimilar jobs to Associate at Acme\nAI video, Runway, Kling, storyboards\n"
    assert is_creative_job("Associate", "Keep the accounts." + others) is False


def test_video_editor_who_uses_ai_tools_reaches_the_creative_scorer() -> None:
    assert is_ai_relevant_job("Video Editor", AI_VIDEO_TEXT) == (True, "")
    assert is_ai_relevant_job("Video Editor", PLAIN_VIDEO_TEXT)[0] is False
    gemini = _gemini()
    assert evaluate_job(_job("Video Editor", AI_VIDEO_TEXT), PROFILE, gemini, CFG).status == "queued"
    call = gemini.generate_json.call_args.kwargs
    assert "AI video / creative technology role" in call["prompt"] and "AI video and creative" in call["system_instruction"]

    senior = evaluate_job(_job("Senior Video Editor", AI_VIDEO_TEXT), PROFILE, _gemini(), CFG)
    assert senior.skip_category == "senior_title"


# --- Fraud warnings ---


@pytest.mark.parametrize(
    "text",
    [
        "Build RAG apps." + NAUKRI_FOOTER,
        "Build RAG apps." + INTERNSHALA_FOOTER,
        "Acme and its agencies will never charge a candidate a registration fee, hiring fee, or any other fee.",
        "We do not ask for a security deposit at any stage. There is no registration fee.",
        "No joining fee, registration fee or security deposit.",
        "Fraudsters may use our name and demand a registration fee.",
    ],
)
def test_a_warning_about_fees_is_not_spam(text: str) -> None:
    assert is_staffing_spam("AI Engineer", "Acme", text) == (False, "")


@pytest.mark.parametrize(
    "text",
    [
        "A registration fee of Rs. 500 is payable before the interview.",
        "Refundable security deposit required on joining.",
        "The registration fee is not refundable.",
        "We do not charge for training but a registration fee applies.",
        "We never charge a registration fee. Pay the registration fee of Rs 999 to HR.",
        "Registration fee: 1000 rupees" + NAUKRI_FOOTER,
        "Beware of imposters! Pay the registration fee today.",  # the heading alone is not the site's footer
        "Unpaid training for three months",
    ],
)
def test_a_real_demand_for_money_is_still_spam(text: str) -> None:
    assert is_staffing_spam("AI Engineer", "Acme", text)[0] is True


def test_site_footer_is_cut_and_the_posting_is_kept() -> None:
    assert strip_site_footer("Build RAG apps." + NAUKRI_FOOTER) == "Build RAG apps."
    assert strip_site_footer("Build RAG apps." + INTERNSHALA_FOOTER) == "Build RAG apps."
    assert strip_site_footer("Beware of imposters in our field.") == "Beware of imposters in our field."
    assert strip_site_footer("") == ""
    # The other jobs in the footer do not make this one an AI job.
    assert is_ai_relevant_job("Software Engineer", "Maintain billing in Java." + NAUKRI_FOOTER)[0] is False


# --- Visa rule ---


@pytest.mark.parametrize(
    ("location", "description", "region"),
    [
        ("Greater Chennai Area", "", "india"),
        ("Nagpur Division, Maharashtra", "", "india"),
        ("Remote", "Our office is in Gurugram. Salary 6 LPA.", "india"),
        ("Remote", "Build agents.", ""),
        ("Worldwide", "Build agents.", ""),
        ("AI Engineer", "Trusted by customers in the United States.", ""),  # garbled card; customers, not the job
        ("Remote", "This role is based in San Francisco.", "abroad"),
        ("Austin, TX", "", "abroad"),
        ("United States (Remote)", "", "abroad"),
        ("United States", "Work from anywhere in the world.", ""),
        ("United States", "Work from anywhere in the US. Customers worldwide.", "abroad"),
        ("Hyderabad, Pakistan", "", "abroad"),
    ],
)
def test_job_region(location: str, description: str, region: str) -> None:
    assert job_region(location, description) == region


@pytest.mark.parametrize(
    ("location", "extra", "category"),
    [
        ("Greater Chennai Area", "", ""),
        ("Remote", "", ""),
        ("Worldwide", "", ""),
        ("Austin, TX", "", "work_authorization"),
        ("Austin, TX", "Visa sponsorship is available.", ""),
        ("Remote", "We are unable to sponsor visas.", "work_authorization"),
    ],
)
def test_sponsorship_is_required_only_outside_india(location: str, extra: str, category: str) -> None:
    text = "Build LLM and RAG features with LangChain for our product. " * 15 + extra
    assert evaluate_job(_job(description=text, location=location), PROFILE, _gemini(), US_CFG).skip_category == category


def test_us_only_wording_does_not_reject_a_job_in_india_or_one_that_sponsors() -> None:
    text = "Candidates for the US team must be authorized to work in the United States."
    assert is_us_only_work_auth("Greater Chennai Area", text)[0] is False
    assert is_us_only_work_auth("Remote", text)[0] is True
    offered = _job(description=f"RAG and LLM work. {text} Visa sponsorship is available.", location="New York")
    assert evaluate_job(offered, PROFILE, _gemini(), CFG).status == "queued"


# --- One company, several roles ---


def _tracker_with(*rows: dict) -> MagicMock:
    tracker = MagicMock()
    tracker.recent_company_applications.return_value = [
        {"id": n, "score": 80, "status": "applied", **row} for n, row in enumerate(rows, 1)
    ]
    tracker.get_job.return_value = None
    return tracker


@pytest.mark.parametrize(
    ("title", "earlier", "blocked"),
    [
        ("AI Engineer", "AI Engineer", True),
        ("AI Engineer", "Junior AI/ML Engineer", True),
        ("Generative AI Developer", "AI Engineer (Fresher)", True),
        ("AI Video Editor", "AI Video Creator", True),
        ("AI Engineer", "3+ years", True),  # an unreadable title is not proof of a different role
        ("AI Video Creator", "AI Engineer", False),
        ("Prompt Engineer", "AI Engineer (Junior)", False),
        ("Full Stack Developer", "Python Developer", False),
    ],
)
def test_only_a_similar_role_is_blocked(title: str, earlier: str, blocked: bool) -> None:
    assert bool(cooldown_blocks(_tracker_with({"title": earlier}), title, "Acme", CFG)) is blocked


def test_two_different_roles_per_company_by_default() -> None:
    tracker = _tracker_with({"title": "AI Engineer"}, {"title": "GenAI Developer"}, {"title": "AI Video Creator"})
    assert "2 different roles" in cooldown_blocks(tracker, "Python Developer", "Acme", CFG)
    three = copy.deepcopy(CFG)
    three["matching"]["max_roles_per_company"] = 3
    assert cooldown_blocks(tracker, "Python Developer", "Acme", three) == ""


def test_unscored_application_that_fails_todays_rules_does_not_block_but_not_verified_does() -> None:
    old = {"title": "AI Engineer", "score": None}
    tracker = _tracker_with(old)
    tracker.get_job.return_value = {"title": "AI Engineer", "description": "RAG", "url": "https://x.example/a-4-to-8-years-1"}
    assert cooldown_blocks(tracker, "AI Engineer", "Acme", CFG) == ""
    tracker.recent_company_applications.return_value[0]["status"] = "manual"  # NOT verified: it may have been sent
    assert cooldown_blocks(tracker, "AI Engineer", "Acme", CFG)
    # Unscored, but a job today's rules would accept.
    tracker = _tracker_with(old)
    tracker.get_job.return_value = {"title": "AI Engineer", "description": "RAG"}
    assert cooldown_blocks(tracker, "AI Engineer", "Acme", CFG)


def test_tracker_without_the_new_method_keeps_the_old_company_rule() -> None:
    old_tracker = MagicMock(spec=["was_company_applied_recently"])
    old_tracker.was_company_applied_recently.return_value = True
    assert "within last 30 days" in cooldown_blocks(old_tracker, "AI Video Creator", "Acme", CFG)
    old_tracker.was_company_applied_recently.return_value = False
    assert cooldown_blocks(old_tracker, "AI Engineer", "Acme", CFG) == ""
    assert cooldown_blocks(old_tracker, "AI Engineer", " ", CFG) == ""


@pytest.mark.skipif(not hasattr(JobTracker, "recent_company_applications"), reason="tracker method not there yet")
def test_cooldown_with_the_real_tracker(tmp_path: Path) -> None:
    tracker = JobTracker(tmp_path / "t.db")
    first, _ = tracker.upsert_discovered_job("naukri", "https://naukri.example/1", "AI Engineer", "Acme Pvt Ltd", "", "RAG")
    tracker.update_match(first, score=80, years_required=0, match_reason="Fit", status="queued")
    tracker.update_status(first, "applied")
    assert cooldown_blocks(tracker, "Junior AI Engineer", "Acme", CFG)
    assert cooldown_blocks(tracker, "AI Video Creator", "Acme", CFG) == ""


# --- Free checks, fingerprint, no AI ---


@pytest.mark.parametrize(
    ("title", "description", "ok"),
    [
        ("Video Editor", None, True),  # only the description can tell
        ("Video Editor", PLAIN_VIDEO_TEXT, False),
        ("Video Editor", AI_VIDEO_TEXT, True),
        ("Senior AI Engineer", None, False),
        ("AI Sales Executive", None, False),
        ("Telecaller", None, False),
        ("AI Engineer (3-6 Years)", None, False),
        ("Software Engineer", None, True),
        ("Software Engineer", "Java billing", False),
        ("AI Engineer", "RAG\nExperience\n5+ years\n", False),
        ("AI Engineer", "RAG. Pay the registration fee.", False),
    ],
)
def test_passes_free_checks(title: str, description: str | None, ok: bool) -> None:
    assert passes_free_checks(title, description, "Bengaluru", "Acme", CFG) is ok
    assert passes_free_checks(title=title, description=description, config=CFG) is ok


def test_fingerprint_follows_what_scoring_uses_and_nothing_else() -> None:
    base = decision_fingerprint(CFG, PROFILE)

    def changed(section: str, key: str, value) -> bool:
        cfg = copy.deepcopy(CFG)
        cfg.setdefault(section, {})[key] = value
        return decision_fingerprint(cfg, PROFILE) != base

    assert changed("matching", "max_years_experience", 1)
    assert changed("search", "exclude_title_terms", ["sales"])
    assert changed("search", "fullstack_titles", False)
    assert changed("search", "require_sponsorship_offer", True)
    assert not changed("search", "max_jobs_per_query", 99)
    assert not changed("browser", "driver", "cdp")
    assert not changed("matching", "company_cooldown_days", 7)
    assert not changed("search", "roles", list(reversed(CFG["search"]["roles"])))
    assert decision_fingerprint(CFG, {**PROFILE, "skills": ["Python"]}) != base
    assert decision_fingerprint(CFG, {**PROFILE, "email": "new@example.com", "_resume_sha256": "x"}) == base
    assert decision_fingerprint(None, None) == decision_fingerprint({}, {})


def test_without_a_client_no_ai_is_built_and_the_keyword_scorer_decides() -> None:
    with patch("jobpilot.matcher.GeminiClient") as built:
        tech = evaluate_job(_job(), PROFILE, None, CFG)
        creative = evaluate_job(_job("Video Editor", AI_VIDEO_TEXT), PROFILE, None, CFG)
    built.assert_not_called()
    assert tech.status == "queued" and tech.reason.startswith("Heuristic")
    assert creative.reason.startswith("Heuristic") and creative.matched_skills == ["Runway"]
