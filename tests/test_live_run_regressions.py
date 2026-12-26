"""Regressions found in the 23-24 Dec live run.

1. Internshala's promo line "150+ candidates have already applied" was read as "you already applied".
2. Naukri keeps the experience range in the URL, so 3-8 and 5-10 year jobs were scored as 0 years.
3. A login page (it has inputs and a submit button) was treated as an application form.
"""

from __future__ import annotations

import copy
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from jobpilot.matcher import MatchEvaluation, evaluate_job, extract_url_min_years
from jobpilot.platforms import external_apply as ext
from jobpilot.platforms.internshala import InternshalaAdapter
from jobpilot.workflow import page_says_you_applied, preflight_job
from tests.test_matcher import BASE_CONFIG, SAMPLE_PROFILE

PROMO = (
    "AI Engineer\nAignite Technologies\nPosted 4 days ago\nFresher Job\n1000+ applicants\nApply now\n"
    "150+ candidates have already applied. Increase your profile visibility to get noticed\nGet\n"
    "About the job\n" + "Build agentic AI products with Python and LangChain. " * 4
)
REAL_BADGE = PROMO.replace("Apply now\n", "") + "\nActivity on Internshala\nHiring since December 2026\nAlready applied\nSimilar jobs"


# ---------- 1. "already applied" ----------

@pytest.mark.parametrize(
    ("body", "expected"),
    [
        (PROMO, False),
        (REAL_BADGE, True),
        ("Starlight\nOperations Executive\nApplied 2 hours ago\nAbout the job", True),
        ("You have already applied to this job.", True),
        ("Application submitted\nAbout the job", True),
        ("AI Engineer\nApply now\nAbout the job\nPeople who already applied liked it", False),
        ("", False),
    ],
)
def test_page_says_you_applied_ignores_other_peoples_applications(body: str, expected: bool) -> None:
    assert page_says_you_applied(body) is expected


def _selector_page(body: str, visible: tuple[str, ...] = ()) -> MagicMock:
    page = MagicMock()

    def locator(selector: str) -> MagicMock:
        loc = MagicMock()
        is_body = selector == "body"
        hit = is_body or any(v in selector for v in visible)
        loc.first.count.return_value = 1 if hit else 0
        loc.first.is_visible.return_value = hit
        loc.first.inner_text.return_value = body if is_body else ""
        loc.count.return_value = 1 if hit else 0
        return loc

    page.locator.side_effect = locator
    return page


def test_preflight_does_not_skip_popular_internshala_jobs() -> None:
    with patch("jobpilot.workflow.time.sleep"):
        pre = preflight_job(_selector_page(PROMO, visible=('has-text("Apply")',)), {"url": "https://internshala.com/job/detail/x"})
    assert pre.kind == "platform"


def test_preflight_still_detects_the_real_applied_badge() -> None:
    with patch("jobpilot.workflow.time.sleep"):
        pre = preflight_job(_selector_page(REAL_BADGE), {"url": "https://internshala.com/job/detail/x"})
    assert pre.kind == "already_applied"


def test_internshala_adapter_does_not_skip_on_the_promo_line(tmp_path: Path) -> None:
    page = _selector_page(PROMO)  # no Apply button in this fake page
    with patch("jobpilot.platforms.internshala.time.sleep"), patch("jobpilot.platforms.internshala.check_page_safety"):
        res = InternshalaAdapter().apply(page, {"url": "https://internshala.com/job/detail/x"}, MagicMock(), MagicMock(), tmp_path / "r.pdf")
    assert res.notes != "Already applied on Internshala"
    assert res.status == "manual"  # falls through to "Apply button not found"


def test_internshala_adapter_skips_on_the_real_badge(tmp_path: Path) -> None:
    page = _selector_page(REAL_BADGE)
    with patch("jobpilot.platforms.internshala.time.sleep"), patch("jobpilot.platforms.internshala.check_page_safety"):
        res = InternshalaAdapter().apply(page, {"url": "https://internshala.com/job/detail/x"}, MagicMock(), MagicMock(), tmp_path / "r.pdf")
    assert (res.status, res.notes) == ("skipped", "Already applied on Internshala")


# ---------- 2. experience range in the URL ----------

NAUKRI = "https://www.naukri.com/job-listings-generative-ai-engineer-mesh-dynamics-bengaluru-{lo}-to-{hi}-years-251126000234"


def test_extract_url_min_years() -> None:
    assert extract_url_min_years(NAUKRI.format(lo=3, hi=8)) == 3.0
    assert extract_url_min_years(NAUKRI.format(lo=0, hi=1)) == 0.0
    assert extract_url_min_years("https://www.linkedin.com/jobs/view/9000000005") is None
    assert extract_url_min_years("") is None


def _gemini(years: float = 0.0) -> MagicMock:
    gemini = MagicMock()
    gemini.generate_json.return_value = MatchEvaluation(
        score=85, years_required=years, reason="Good fit", matched_skills=["Python"], missing_skills=[]
    )
    return gemini


def _job(lo: int, hi: int) -> dict:
    return {
        "title": "Generative AI Engineer",
        "company": "Mesh Dynamics",
        "location": "Bengaluru",
        "description": "Develop GenAI applications and agentic workflows using Python, RAG and LangChain.",
        "url": NAUKRI.format(lo=lo, hi=hi),
    }


def test_matcher_skips_job_whose_url_says_three_plus_years_even_if_scorer_says_zero() -> None:
    cfg = copy.deepcopy(BASE_CONFIG)
    cfg["matching"]["review_max_years_experience"] = 2
    gemini = _gemini(0.0)
    decision = evaluate_job(job=_job(3, 8), profile=SAMPLE_PROFILE, gemini=gemini, config=cfg)
    assert decision.status == "skipped" and decision.skip_category == "years_required"
    assert decision.years_required == 3.0
    gemini.generate_json.assert_not_called()


def test_matcher_sends_two_year_url_jobs_to_review_and_leaves_fresher_ranges_alone() -> None:
    cfg = copy.deepcopy(BASE_CONFIG)
    cfg["matching"]["review_max_years_experience"] = 2

    two = evaluate_job(job=_job(2, 5), profile=SAMPLE_PROFILE, gemini=_gemini(0.0), config=cfg)
    assert two.status == "queued" and two.years_required == 2.0 and "needs review" in two.notes

    fresher = evaluate_job(job=_job(0, 3), profile=SAMPLE_PROFILE, gemini=_gemini(0.0), config=cfg)
    assert fresher.status == "queued" and fresher.years_required == 0.0 and "needs review" not in fresher.notes


# ---------- 3. login pages ----------

def _login_page(url: str, password_visible: bool) -> MagicMock:
    page = MagicMock()
    page.url = url

    def locator(selector: str) -> MagicMock:
        loc = MagicMock()
        is_pw = 'type="password"' in selector
        loc.first.count.return_value = 1 if (is_pw and password_visible) else 0
        loc.first.is_visible.return_value = is_pw and password_visible
        loc.count.return_value = 1 if (is_pw and password_visible) else 0
        loc.nth.return_value.is_visible.return_value = is_pw and password_visible
        return loc

    page.locator.side_effect = locator
    return page


@pytest.mark.parametrize(
    ("url", "password_visible", "expected"),
    [
        ("https://vaultly.darwinbox.in/ms/candidatev2/main/auth/login", False, True),
        ("https://careers.acme.com/signin?next=/apply", False, True),
        ("https://careers.acme.com/jobs/123/apply", True, True),
        ("https://careers.acme.com/jobs/123/apply", False, False),
        ("https://jobs.ashbyhq.com/acme/416c/application", False, False),
    ],
)
def test_looks_like_login_page(url: str, password_visible: bool, expected: bool) -> None:
    assert ext._looks_like_login_page(_login_page(url, password_visible)) is expected


def test_external_login_page_goes_manual_and_is_never_filled() -> None:
    page = _login_page("https://vaultly.darwinbox.in/ms/candidatev2/main/auth/login", password_visible=True)
    page.context = MagicMock(spec=[])
    page.frames = [page]
    trigger = MagicMock()
    trigger.get_attribute.return_value = ""
    with patch.object(ext, "check_page_safety"), \
         patch.object(ext, "_advance_past_redirect_or_landing", return_value=(page, False)), \
         patch.object(ext, "_body_text_lower", return_value="sign in to continue  email  password"), \
         patch.object(ext, "_has_already_applied_marker", return_value=False), \
         patch.object(ext, "_fill_external_form") as fill, \
         patch.object(ext.time, "sleep"):
        res = ext.apply_on_external_site(page, trigger, {"url": "u"}, MagicMock(), MagicMock(), Path("r.pdf"), live=False)
    assert res.status == "manual"
    assert "requires login/account creation" in res.notes
    fill.assert_not_called()


# ---------- 4. review findings: sentences and other jobs' cards are not your status ----------

@pytest.mark.parametrize(
    "line",
    [
        "Note: Kindly ignore this post if you have already applied in the last 3 months.",
        "If you've already applied to another role at Acme you are still welcome to apply here.",
        "Every application submitted through this page is reviewed.",
        "Candidates who applied 6 months ago are welcome to apply again.",
    ],
)
def test_description_sentences_are_not_read_as_you_applied(line: str) -> None:
    assert page_says_you_applied(f"Acme AI\nJunior GenAI Engineer\nEasy Apply\nSave\nAbout the job\n{line}") is False


@pytest.mark.parametrize("line", ["Already applied.", "\u2713 Already applied", "Applied 3 days ago", "Application submitted"])
def test_status_lines_are_read_as_you_applied(line: str) -> None:
    assert page_says_you_applied(f"Acme AI\nJunior GenAI Engineer\n{line}\nAbout the job\nBuild things.") is True


def test_another_jobs_badge_under_similar_jobs_does_not_count() -> None:
    body = "Acme AI\nAI Engineer\nApply now\nAbout the job\n" + "Build agents. " * 300
    body += "\nSimilar jobs\nML Intern\nOther Co\nAlready applied\nData Intern\nThird Co\nApply now"
    assert page_says_you_applied(body) is False


def test_url_range_at_the_end_of_the_slug_wins_over_one_in_the_title() -> None:
    url = "https://www.naukri.com/job-listings-ai-engineer-0-to-1-years-2025-batch-acme-nagpur-3-to-6-years-151226000538"
    assert extract_url_min_years(url) == 3.0
    assert extract_url_min_years(url.replace("years", "Years")) == 3.0


# ---------- 5. Naukri's "Applied" badge after a company-site hand-off ----------

def _naukri_badge_apply(tmp_path: Path, job: dict):
    from jobpilot.platforms.naukri import NaukriAdapter

    page = _selector_page("AI Engineer\nAcme\nApplied", visible=("#already-applied",))
    sentinel = MagicMock(name="external_result")
    with patch("jobpilot.platforms.naukri.time.sleep"), patch("jobpilot.platforms.naukri.check_page_safety"), \
         patch("jobpilot.platforms.naukri.apply_on_external_site", return_value=sentinel) as ext_apply:
        res = NaukriAdapter().apply(page, job, MagicMock(), MagicMock(), tmp_path / "r.pdf", live=True)
    return res, ext_apply, sentinel


def test_naukri_badge_after_our_own_handoff_goes_back_to_the_company_form(tmp_path: Path) -> None:
    job = {"url": "https://www.naukri.com/job-listings-x-0-to-1-years-1", "notes": "Form filled, waiting for your approval. "
           "Dry run filled 4 field(s); stopped before Submit (https://careers.acme.com/apply/12)"}
    res, ext_apply, sentinel = _naukri_badge_apply(tmp_path, job)
    assert res is sentinel
    assert ext_apply.call_args.args[1].get_attribute("href") == "https://careers.acme.com/apply/12"


def test_naukri_badge_on_a_company_site_job_without_a_known_address_is_yours_to_finish(tmp_path: Path) -> None:
    job = {"url": "https://www.naukri.com/job-listings-x-0-to-1-years-1", "notes": "Auto-requeued: answer now resolves", "apply_type": "external"}
    res, ext_apply, _ = _naukri_badge_apply(tmp_path, job)
    assert res.status == "manual" and "company site" in res.notes
    ext_apply.assert_not_called()


def test_naukri_badge_on_an_ordinary_job_still_means_already_applied(tmp_path: Path) -> None:
    res, ext_apply, _ = _naukri_badge_apply(tmp_path, {"url": "https://www.naukri.com/job-listings-x-0-to-1-years-1", "notes": "Queued: score=90"})
    assert (res.status, res.notes) == ("skipped", "Already applied on Naukri")
    ext_apply.assert_not_called()


# --- Review round 2: jobs the matcher let through ---------------------------------------------

from jobpilot.matcher import (  # noqa: E402
    extract_labeled_min_years,
    is_ai_relevant_job,
    is_mass_intake_ngo_internship,
    is_senior_title,
)

NGO_POSTING = "About the internship\nNumber of openings\n25\nPerks\nCertificate\n181523 candidates hired\n"


@pytest.mark.parametrize(
    ("title", "senior"),
    [
        ("Cheif AI Officer", True),
        ("CTO", True),
        ("Co-Founder & CTO", True),
        ("President - AI Products", True),
        ("AI Engineer", False),
        ("Founding AI Engineer", False),
        ("AI Builder - Founder's Office", False),
    ],
)
def test_executive_titles_are_senior_whatever_list_config_supplies(title, senior):
    assert is_senior_title(title, ["senior"]) is senior


@pytest.mark.parametrize(
    ("title", "description", "relevant"),
    [
        ("AI Trainer_Campus Cohort", "Teach AI to students", False),
        ("SEO & GEO Specialist - AI Search Optimization", "Rank content", False),
        ("AI Telecaller", "Call leads", False),
        ("School Lab Assistant", "Skills: Agentic AI", False),
        ("Software Engineer", "Maintain billing services in Java. " * 30 + "Skills: Agentic AI", False),  # one passing mention
        ("Software Engineer", "Skills: Agentic AI", True),  # a search-card snippet: judged again on the full posting
        ("Software Engineer", "Build RAG pipelines with LangChain", True),
        ("AI Engineer (Sales Automation)", "", True),  # an engineering role about sales
        ("Generative AI Engineer", "", True),
    ],
)
def test_ai_relevance_needs_an_engineering_role_not_just_the_word_ai(title, description, relevant):
    assert is_ai_relevant_job(title, description)[0] is relevant


def test_mass_intake_ngo_internship_is_skipped_before_scoring():
    assert is_mass_intake_ngo_internship("Example Foundation\nNGO", NGO_POSTING)[0] is True
    assert is_mass_intake_ngo_internship("Example Foundation", NGO_POSTING)[0] is False  # no NGO badge
    assert is_mass_intake_ngo_internship("Small Trust\nNGO", "Number of openings\n2\n")[0] is False
    # "candidates hired" is the organisation's lifetime total, not this posting's intake.
    assert is_mass_intake_ngo_internship("Big Trust\nNGO", "Number of openings\n1\n166243 candidates hired")[0] is False

    gemini = _gemini(0.0)
    job = {"title": "Artificial Intelligence (AI)", "company": "Example Foundation\nNGO", "location": "Remote",
           "url": "https://internshala.com/internship/detail/x", "description": NGO_POSTING}
    decision = evaluate_job(job=job, profile=SAMPLE_PROFILE, gemini=gemini, config=copy.deepcopy(BASE_CONFIG))
    assert decision.status == "skipped" and decision.skip_category == "volunteer_internship"
    gemini.generate_json.assert_not_called()

    allowed = copy.deepcopy(BASE_CONFIG)
    allowed.setdefault("matching", {})["allow_ngo_internships"] = True
    assert evaluate_job(job=job, profile=SAMPLE_PROFILE, gemini=_gemini(0.0), config=allowed).skip_category != "volunteer_internship"


@pytest.mark.parametrize(
    ("text", "years"),
    [
        ("Relocation\nAllowed\nExperience\n3+ years\nSkills\nPython", 3.0),  # Wellfound prints two lines
        ("Experience: 3\u20135 years, with startup experience", 3.0),
        ("Experience: Freshers/Entry-Level/0-2 Years", 0.0),
        ("Experience: Fresh graduates to 4 years", 0.0),
        ("Experience: 4 8 years Location: Remote", 4.0),  # a range that lost its dash
        ("Experience: 25 Years", None),  # "2-5" with the dash lost: unreadable, not 25
        ("Work Experience\nJob description", None),
        ("Experience\nWe want 3 years of Python", None),  # a heading followed by prose
    ],
)
def test_experience_field_is_read_from_the_posting(text, years):
    assert extract_labeled_min_years(text) == years


def test_experience_field_beyond_the_scorer_window_still_gates_the_job():
    cfg = copy.deepcopy(BASE_CONFIG)
    cfg.setdefault("matching", {}).update(max_years_experience=1, review_max_years_experience=2)
    long_text = "Build LLM and RAG features with LangChain. " * 200 + "\nExperience\n3+ years\nSkills\nPython\n"
    job = {"title": "AI Engineer", "company": "Acme", "location": "Remote",
           "url": "https://wellfound.com/jobs/123-ai-engineer", "description": long_text}
    decision = evaluate_job(job=job, profile=SAMPLE_PROFILE, gemini=_gemini(0.0), config=cfg)
    assert decision.status == "skipped" and decision.skip_category == "years_required"


# --- Review round 2: keyword-scored jobs and repeated re-queues --------------------------------

from jobpilot import engine as _engine  # noqa: E402
from jobpilot.matcher import MatchDecision  # noqa: E402


def _decision(status: str, reason: str, score: int = 80, notes: str = "", category: str = "") -> MatchDecision:
    return MatchDecision(score=score, years_required=0.0, reason=reason, status=status, notes=notes,
                         skip_category=category, matched_skills=[], missing_skills=[])


def test_job_scored_by_the_ai_scorer_is_not_scored_again():
    tracker = MagicMock()
    with patch.object(_engine, "evaluate_job") as scorer:
        assert _engine._confirm_heuristic_score({"id": 1, "match_reason": "Good fit"}, {}, MagicMock(), {}, tracker) == ""
    scorer.assert_not_called()


def test_keyword_scored_job_waits_while_the_scorer_is_still_down():
    tracker = MagicMock()
    job = {"id": 2, "match_reason": "Heuristic match on AI/GenAI stack (ai)", "score": 92}
    still_down = _decision("queued", "Heuristic match on AI/GenAI stack (ai)", score=92)
    with patch.object(_engine, "evaluate_job", return_value=still_down):
        reason = _engine._confirm_heuristic_score(job, {}, MagicMock(), {}, tracker)
    assert reason.startswith("Deferred")
    tracker.update_match.assert_not_called()  # stays queued for a later run
    tracker.set_fields.assert_not_called()


def test_keyword_scored_job_is_skipped_or_kept_by_the_real_score():
    job = {"id": 3, "match_reason": "Heuristic match on AI/GenAI stack (ai)", "score": 92}
    tracker = MagicMock()
    low = _decision("skipped", "Classroom trainer role", score=20, notes="Skipped: match score 20 < min 65", category="low_score")
    with patch.object(_engine, "evaluate_job", return_value=low):
        assert _engine._confirm_heuristic_score(dict(job), {}, MagicMock(), {}, tracker) == "Skipped: match score 20 < min 65"
    assert tracker.update_match.call_args.kwargs["status"] == "skipped"

    tracker = MagicMock()
    good = _decision("queued", "Strong GenAI fit", score=84)
    with patch.object(_engine, "evaluate_job", return_value=good):
        assert _engine._confirm_heuristic_score(job, {}, MagicMock(), {}, tracker) == ""
    assert tracker.set_fields.call_args.kwargs["score"] == 84 and job["match_reason"] == "Strong GenAI fit"


def test_requeue_leaves_refusals_hard_blocks_kits_and_over_tried_jobs_alone():
    rows = [
        {"id": 1, "title": "a", "platform": "internshala", "missing_question": "Notice period", "lane": "you_apply", "notes": "", "attempts": 1},
        {"id": 2, "title": "b", "platform": "internshala", "missing_question": "Notice period", "lane": "", "notes": "CAPTCHA shown", "attempts": 1},
        {"id": 3, "title": "c", "platform": "internshala", "missing_question": "Notice period", "lane": "", "notes": "", "attempts": 3},
        {"id": 4, "title": "d", "platform": "internshala", "missing_question": "Location eligibility mismatch: Bhopal only", "lane": "", "notes": "", "attempts": 1},
        {"id": 5, "title": "e", "platform": "internshala", "missing_question": "Notice period", "lane": "", "notes": "", "attempts": 1},
    ]
    tracker = MagicMock()
    tracker.list_manual_jobs.return_value = rows
    answerer = MagicMock()
    answerer.answer_question.return_value = "Jaipur"  # every question "resolves", as the city mapping did
    assert _engine.requeue_resolved_manual_jobs(tracker, answerer, max_attempts=3) == 1
    assert [c.kwargs["job_id"] for c in tracker.update_status.call_args_list] == [5]
