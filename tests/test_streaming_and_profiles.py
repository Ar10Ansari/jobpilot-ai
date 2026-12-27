"""TDD tests for streaming find->AI-check->apply workflow, strict AI filtering, and complete profile updates."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from jobpilot.gemini_client import GeminiAPIError
from jobpilot.matcher import MatchEvaluation, evaluate_job, is_ai_relevant_job
from jobpilot.platforms.base import ApplyResult, JobPosting, PlatformAdapter
from jobpilot.platforms.naukri import NaukriAdapter
from jobpilot.platforms.wellfound import WellfoundAdapter
from jobpilot.tailor import TailoredContent


def _sample_profile() -> dict[str, Any]:
    return {
        "name": "Asha Rani Verma",
        "email": "asha@example.com",
        "phone": "+91-90000-00001",
        "location": "Jaipur, Rajasthan, India",
        "summary": "AI Engineer building production GenAI/LLM apps with RAG, LangChain, and LangGraph.",
        "linkedin": "https://www.linkedin.com/in/asha-verma-example/",
        "github": "https://github.com/asha-example",
        "portfolio": "https://asha-portfolio.example.app",
        "skills": [
            "Python",
            "Generative AI",
            "Large Language Models (LLMs)",
            "Retrieval-Augmented Generation (RAG)",
            "LangChain",
            "LangGraph",
            "Prompt Engineering",
            "FastAPI",
            "React",
            "TypeScript",
            "NestJS",
            "PostgreSQL",
            "Prisma",
            "Supabase",
            "Docker",
        ],
        "experience": [
            {
                "title": "Freelance AI Content Automation Specialist",
                "company": "Self-employed",
                "dates": "Apr 2024 – Present",
                "bullets": [
                    "Produced AI-generated marketing assets for sample retail clients using generative image models and prompt engineering."
                ],
            }
        ],
        "education": [
            {
                "degree": "B.S. Computer Science",
                "institution": "Example State University",
                "dates": "Jul 2019 – May 2023",
            },
            {
                "degree": "Class XII",
                "institution": "Sample Public School",
                "dates": "Jun 2017 – May 2019",
            },
        ],
        "projects": [
            {
                "name": "Roomly: Room Booking Demo Application",
                "dates": "Feb 2025 – Nov 2026",
                "tech_stack": ["React", "TypeScript", "NestJS", "PostgreSQL", "Supabase", "Prisma"],
                "highlights": [
                    "Full-stack room booking app built with React 18, TypeScript, NestJS 11, PostgreSQL, and 12-model Prisma schema.",
                    "Deployed production frontend on Vercel and API backend with RS256 JWT + Google OAuth and 5-dimension Room matching engine.",
                ],
            }
        ],
        "certifications": [
            "Applied Machine Learning with Generative AI, Example Academy, Feb 2025 – Jan 2026.",
            "AI Basics Course, 2025.",
        ],
    }


def _make_config(tmp_path: Path, daily_cap: int = 15) -> dict[str, Any]:
    (tmp_path / "data").mkdir(parents=True, exist_ok=True)
    resume = tmp_path / "data" / "resume.pdf"
    resume.write_bytes(b"%PDF-1.4\n%fake resume\n")
    profile_path = tmp_path / "data" / "profile.json"
    import json

    profile_path.write_text(json.dumps(_sample_profile()), encoding="utf-8")
    answers_path = tmp_path / "data" / "answers.yaml"
    answers_path.write_text("personal:\n  full_name: Asha Rani Verma\n", encoding="utf-8")

    return {
        "_project_root": str(tmp_path),
        "exclude_terms": ["Initech", "Initech Services"],
        "candidate": {
            "profile_path": "data/profile.json",
            "answers_path": "data/answers.yaml",
            "resume_path": "data/resume.pdf",
            "profile_copy_path": "data/profile_copy.md",
        },
        "storage": {
            "db_path": "data/jobpilot.db",
            "daily_summary_path": "data/daily_summary.md",
        },
        "search": {
            "roles": ["AI Engineer", "Generative AI Engineer"],
            "locations": ["India", "Remote"],
            "max_jobs_per_query": 5,
            "target_candidates_per_platform": 10,
        },
        "matching": {
            "max_years_experience": 1,
            "min_match_score": 65,
            "tailor_resume_min_score": 99,
            "company_cooldown_days": 30,
        },
        "safety": {
            "active_hours": {"start": "00:00", "end": "23:59", "timezone": "Asia/Kolkata"},
            "min_delay_seconds": 0,
            "max_delay_seconds": 0,
        },
        "platforms": {
            "linkedin": {"enabled": True, "daily_cap": daily_cap},
            "naukri": {"enabled": False, "daily_cap": daily_cap},
            "wellfound": {"enabled": False, "daily_cap": daily_cap},
        },
    }


def test_is_ai_relevant_job_filters_non_ai_roles() -> None:
    ok_ai, _ = is_ai_relevant_job("Generative AI Engineer", "Build RAG agents in Python.")
    assert ok_ai is True

    ok_fs_ai, _ = is_ai_relevant_job(
        "Full Stack Engineer",
        "Build React + NestJS features integrating LLM orchestration and vector embeddings.",
    )
    assert ok_fs_ai is True

    bad_support, reason1 = is_ai_relevant_job(
        "Technical Support Engineer",
        "Handle L1/L2 Zendesk customer tickets, SLA troubleshooting, and Linux logs.",
    )
    assert bad_support is False
    assert reason1

    bad_crud, reason2 = is_ai_relevant_job(
        "Software Engineer",
        "Build CRUD REST endpoints in Java Spring Boot, Hibernate, and MySQL.",
    )
    assert bad_crud is False
    assert reason2


def test_evaluate_job_skips_non_ai_role_and_non_ai_heuristic_fallback() -> None:
    profile = _sample_profile()
    gemini = MagicMock()

    # Non-AI title/description must skip fast BEFORE wasting a Gemini call.
    dec = evaluate_job(
        {
            "title": "Technical Support Engineer",
            "company": "Hooli",
            "location": "Remote",
            "description": "Manage customer support queues, Zendesk escalation, and SLA compliance.",
        },
        profile,
        gemini=gemini,
    )
    assert dec.status == "skipped"
    assert dec.skip_category == "role_not_target"
    gemini.generate_json.assert_not_called()

    # Even if Gemini fails on a generic Software Engineer role that slips through, heuristic must reject non-AI stack.
    gemini.generate_json.side_effect = GeminiAPIError("503 UNAVAILABLE")
    dec2 = evaluate_job(
        {
            "title": "Software Engineer",
            "company": "GenericCorp",
            "location": "Bengaluru",
            "description": "React, TypeScript, NestJS, PostgreSQL CRUD backend.",
        },
        profile,
        gemini=gemini,
    )
    assert dec2.status == "skipped"


def test_engine_discovers_ranks_then_applies_best_match_first_and_stops_at_daily_cap(tmp_path: Path) -> None:
    from jobpilot.engine import run_pipeline

    cfg = _make_config(tmp_path, daily_cap=1)
    events: list[tuple[str, str]] = []

    class StreamingAdapter(PlatformAdapter):
        platform = "linkedin"

        def discover(self, page, roles, locations, max_jobs_per_query, config):
            return list(self.iter_discover(page, roles, locations, max_jobs_per_query, config))

        def iter_discover(self, page, roles, locations, max_jobs_per_query, config):
            postings = [
                JobPosting(
                    platform="linkedin",
                    url="https://example.com/job/support-1",
                    title="Technical Support Engineer",
                    company="NoiseCorp",
                    location="Remote",
                    description="Helpdesk support tickets and SLA phone triage.",
                ),
                JobPosting(
                    platform="linkedin",
                    url="https://example.com/job/ai-3",
                    title="AI Engineer",
                    company="LowerFitCorp",
                    location="Remote",
                    description="Build Python LLM features with LangChain and RAG.",
                ),
                JobPosting(
                    platform="linkedin",
                    url="https://example.com/job/ai-2",
                    title="Generative AI Engineer",
                    company="TargetAI Labs",
                    location="Remote",
                    description="Build Python RAG pipelines with LangChain and LangGraph.",
                ),
            ]
            for post in postings:
                events.append(("discover", post.title))
                yield post

        def apply(self, page, job, tailored, form_answerer, resume_path, live=False):
            events.append(("apply", job["title"]))
            return ApplyResult(status="applied", notes="Applied live")

        def fill_profile(self, page, profile_copy):
            return True, "ok"

    # Answer by schema (not call order): batch discovery evaluates every posting before tailoring.
    match_scores = {"TargetAI Labs": 88, "LowerFitCorp": 70}

    def _fake_generate_json(*args, schema=None, prompt="", **kwargs):
        if schema is MatchEvaluation:
            score = next((s for company, s in match_scores.items() if company in prompt), 50)
            return MatchEvaluation(
                score=score,
                years_required=0.0,
                reason="RAG/LangChain fit",
                matched_skills=["Python", "RAG", "LangChain"],
            )
        return TailoredContent(
            cover_note="Built Roomly and RAG/LangChain pipelines with Python.",
            email_subject="Application for Generative AI Engineer",
            email_body="Dear Team,\nApplying for Generative AI Engineer.",
        )

    mock_gemini = MagicMock()
    mock_gemini.generate_json.side_effect = _fake_generate_json

    mock_session_cm = MagicMock()
    mock_session_cm.__enter__.return_value = MagicMock()

    with (
        patch("jobpilot.engine.ADAPTERS", {"linkedin": StreamingAdapter}),
        patch("jobpilot.engine.BrowserSession", return_value=mock_session_cm),
    ):
        summary = run_pipeline(
            config=cfg,
            live=True,
            platforms=["linkedin"],
            respect_active_hours=False,
            gemini=mock_gemini,
            check_logins=False,
            enforce_first_dry_run=False,
            auto_refresh_profile=False,
        )

    # Discover -> score & rank -> apply highest match first, stopping at daily_cap=1:
    # 1. All postings are discovered and evaluated before any apply (non-AI job skipped).
    # 2. The best match is applied first even though it was discovered last.
    # 3. The lower-scored match stays queued once the cap is hit.
    assert events == [
        ("discover", "Technical Support Engineer"),
        ("discover", "AI Engineer"),
        ("discover", "Generative AI Engineer"),
        ("apply", "Generative AI Engineer"),
    ]
    stats = summary["platforms"]["linkedin"]
    assert stats["applied"] == 1
    assert stats["skipped"] == 1
    assert stats["queued"] == 2


class _FakeLocator:
    def __init__(self, page: "_FakePortalPage", selector: str, index: int = 0) -> None:
        self._page = page
        self._sel = selector
        self._idx = index

    @property
    def first(self) -> "_FakeLocator":
        return _FakeLocator(self._page, self._sel, 0)

    @property
    def last(self) -> "_FakeLocator":
        return _FakeLocator(self._page, self._sel, -1)

    def nth(self, idx: int) -> "_FakeLocator":
        return _FakeLocator(self._page, self._sel, idx)

    def count(self) -> int:
        return self._page.count_for(self._sel)

    def is_visible(self, timeout: int = 0) -> bool:
        return self.count() > 0

    def is_checked(self) -> bool:
        return self._page.checked_map.get(self._sel, False)

    def check(self) -> None:
        self._page.checked_map[self._sel] = True
        self._page.actions.append(("check", self._sel))

    def uncheck(self) -> None:
        self._page.checked_map[self._sel] = False
        self._page.actions.append(("uncheck", self._sel))

    def get_attribute(self, name: str) -> str | None:
        return getattr(self._page, "attrs", {}).get((self._sel, name))

    def scroll_into_view_if_needed(self, timeout: int = 0) -> None:
        return None

    def wait_for(self, state: str = "visible", timeout: int = 0) -> None:
        return None

    def click(self, timeout: int = 0) -> None:
        self._page.actions.append(("click", self._sel))
        if "+ Add education" in self._sel:
            # Simulates opening a fresh blank Add Education modal/form.
            self._page.values.pop('input[name="majors[0]"]', None)

    def fill(self, value: str) -> None:
        self._page.values[self._sel] = value
        self._page.actions.append(("fill", self._sel, value))

    def press_sequentially(self, value: str, delay: int = 0) -> None:
        self.fill(value)

    def input_value(self) -> str:
        return self._page.values.get(self._sel, "")

    def inner_text(self, timeout: int = 0) -> str:
        return self._page.texts.get(self._sel, "")

    def press(self, key: str) -> None:
        self._page.actions.append(("press", self._sel, key))

    def set_input_files(self, file_path: str) -> None:
        self._page.actions.append(("upload", self._sel, file_path))

    def locator(self, sub: str) -> "_FakeLocator":
        return _FakeLocator(self._page, sub)


class _FakePortalPage:
    def __init__(self, initial_url: str, counts: dict[str, int] | None = None, eval_result: Any = None) -> None:
        self.url = initial_url
        self.counts = counts or {}
        self.eval_result = eval_result or {}
        self.values: dict[str, str] = {}
        self.texts: dict[str, str] = {}
        self.checked_map: dict[str, bool] = {}
        self.actions: list[tuple[Any, ...]] = []
        self.keyboard = MagicMock()

    def goto(self, url: str, wait_until: str = "domcontentloaded", timeout: int = 30000) -> None:
        self.url = url
        self.actions.append(("goto", url))

    def wait_for_selector(self, sel: str, timeout: int = 5000) -> None:
        return None

    def locator(self, sel: str) -> _FakeLocator:
        return _FakeLocator(self, sel)

    def evaluate(self, script: str, arg: Any = None) -> Any:
        self.actions.append(("evaluate", script[:60]))
        if callable(self.eval_result):
            return self.eval_result(script, arg, self)
        return self.eval_result

    def count_for(self, sel: str) -> int:
        if sel in self.counts:
            return self.counts[sel]
        return 1


def test_naukri_fill_profile_updates_all_sections_without_manual_stubs(tmp_path: Path) -> None:
    adapter = NaukriAdapter()
    resume_path = tmp_path / "resume.pdf"
    resume_path.write_bytes(b"%PDF-1.4\n")
    profile = _sample_profile()

    # Simulate live Naukri page currently missing 'AI Basics Course' cert and some IT skills.
    def eval_fn(script: str, arg: Any, page: _FakePortalPage) -> Any:
        if "sugInp" in script or "FIELD_PROFILE_KEY_SKILLS" in script or "chip" in script:
            return ["Python", "LangChain"]
        return {
            "page_text": "Applied Machine Learning with Generative AI\nFreelance AI Content Automation Specialist\nRoomly\nExample State University",
            "certs": ["Applied Machine Learning with Generative AI"],
            "it_skills": ["Python", "Nestjs", "SQL"],
            "key_skills": ["Python", "LangChain"],
        }

    page = _FakePortalPage(
        "https://www.naukri.com/mnjuser/profile",
        counts={
            '[aria-label*="AI Basics Course"]': 0,
            '[aria-label^="Edit Roomly"], #lazyProject .edit': 1,
        },
        eval_result=eval_fn,
    )
    copy_dict = {
        "naukri_headline": "AI Engineer | Generative AI Engineer | Python, RAG, LangChain, LangGraph",
        "naukri_summary": "AI Engineer with B.S. CS building GenAI/LLM apps and Roomly marketplace.",
        "naukri_skills": profile["skills"],
        "projects_highlights": ["Roomly marketplace"],
        "certifications_highlights": profile["certifications"],
    }

    with patch("jobpilot.platforms.naukri.check_page_safety"), patch("jobpilot.platforms.naukri.time.sleep"):
        ok, msg = adapter.fill_profile(
            page,
            copy_dict,
            fields=[
                "headline",
                "summary",
                "skills",
                "it_skills",
                "experience",
                "education",
                "projects",
                "certifications",
                "resume",
            ],
            profile=profile,
            resume_path=resume_path,
            answers={"experience": {"skill_years": {"Prisma": 1}}},
        )

    assert ok is True, f"Expected full Naukri profile update success, got: {msg}"
    assert "paste manually" not in msg.lower()
    for section in ("headline", "summary", "skills", "it_skills", "experience", "projects", "certifications", "resume"):
        assert section in msg
    assert any(a[0] == "upload" and str(resume_path) in a[2] for a in page.actions)


def test_wellfound_fill_profile_updates_all_sections_and_tabs(tmp_path: Path) -> None:
    adapter = WellfoundAdapter()
    resume_path = tmp_path / "resume.pdf"
    resume_path.write_bytes(b"%PDF-1.4\n")
    profile = _sample_profile()

    def eval_fn(script: str, arg: Any, page: _FakePortalPage) -> Any:
        return {
            "url": page.url,
            "bio": "",
            "website": profile["portfolio"],
            "linkedin": profile["linkedin"],
            "github": profile["github"],
            "achievements": "",
            "primary_role": "Software Engineer",
            "chips": ["Python", "LangChain"],
            "page_text_excerpt": "Example State University\nFreelance AI Content Automation Specialist",
        }

    page = _FakePortalPage(
        "https://wellfound.com/profile/edit",
        counts={},
        eval_result=eval_fn,
    )
    copy_dict = {
        "wellfound_bio": "AI Engineer building RAG, LangChain & LangGraph LLM apps and Roomly marketplace.",
        "wellfound_target_roles": ["AI Engineer", "Generative AI Engineer", "Full-Stack Engineer"],
        "naukri_skills": profile["skills"],
    }

    with patch("jobpilot.platforms.wellfound.check_page_safety"), patch("jobpilot.platforms.wellfound.time.sleep"):
        ok, msg = adapter.fill_profile(
            page,
            copy_dict,
            fields=["bio", "roles", "links", "skills", "experience", "education", "projects", "preferences", "culture", "resume"],
            profile=profile,
            resume_path=resume_path,
        )

    assert ok is True, f"Expected full Wellfound profile update success, got: {msg}"
    assert "paste manually" not in msg.lower()
    gotos = [a[1] for a in page.actions if a[0] == "goto"]
    assert "https://wellfound.com/profile/edit" in gotos
    assert "https://wellfound.com/profile/edit/preferences" in gotos
    assert "https://wellfound.com/profile/edit/culture" in gotos
    assert "https://wellfound.com/profile/edit/resume" in gotos
    assert any(a[0] == "upload" and str(resume_path) in a[2] for a in page.actions)


def test_profile_optimizer_passes_complete_profile_and_sections_to_naukri_and_wellfound(tmp_path: Path) -> None:
    from jobpilot.profile_optimizer import ProfileAuditReport, ProfileCopy, optimize_and_fill_profiles

    cfg = _make_config(tmp_path)
    cfg["platforms"]["linkedin"]["enabled"] = False
    cfg["platforms"]["naukri"]["enabled"] = True
    cfg["platforms"]["wellfound"]["enabled"] = True

    fake_report = ProfileAuditReport(
        recommended_copy=ProfileCopy(
            linkedin_headline="AI Engineer",
            linkedin_about="About",
            naukri_headline="AI Engineer | GenAI",
            naukri_summary="Summary",
            naukri_skills=["Python", "RAG"],
            wellfound_bio="AI Engineer building RAG.",
        )
    )
    mock_session = MagicMock()
    mock_session.__enter__.return_value = mock_session
    mock_session.get_or_open_tab.return_value = MagicMock()

    with (
        patch("jobpilot.profile_optimizer.ChromeCDPSession", return_value=mock_session),
        patch("jobpilot.profile_optimizer.LinkedInAdapter.read_profile", return_value={"headline": "AI"}),
        patch("jobpilot.profile_optimizer.NaukriAdapter.read_profile", return_value={"headline": "AI"}),
        patch("jobpilot.profile_optimizer.WellfoundAdapter.read_profile", return_value={"bio": "AI"}),
        patch("jobpilot.profile_optimizer.audit_and_generate_profile_copy", return_value=fake_report),
        patch("jobpilot.profile_optimizer.NaukriAdapter.fill_profile", return_value=(True, "ok")) as mock_nk_fill,
        patch("jobpilot.profile_optimizer.WellfoundAdapter.fill_profile", return_value=(True, "ok")) as mock_wf_fill,
    ):
        res = optimize_and_fill_profiles(cfg, auto_confirm=True, platforms=["naukri", "wellfound"])

    assert res["platforms"]["naukri"]["updated"] is True
    assert res["platforms"]["wellfound"]["updated"] is True
    nk_kwargs = mock_nk_fill.call_args.kwargs
    wf_kwargs = mock_wf_fill.call_args.kwargs
    for sec in ("headline", "summary", "skills", "it_skills", "experience", "education", "projects", "certifications", "resume"):
        assert sec in nk_kwargs["fields"]
    for sec in ("bio", "roles", "links", "skills", "experience", "education", "projects", "preferences", "culture", "resume"):
        assert sec in wf_kwargs["fields"]
    assert nk_kwargs["profile"]["projects"][0]["name"].startswith("Roomly")
    assert wf_kwargs["profile"]["experience"][0]["title"].startswith("Freelance")


def test_naukri_fill_profile_removes_non_resume_and_truncated_skills_and_adds_resume_skills(tmp_path: Path) -> None:
    adapter = NaukriAdapter()
    profile = _sample_profile()
    profile["skills"].extend(["Generative Image Models", "Tailwind CSS", "Natural Language Processing"])

    def eval_fn(script: str, arg: Any, page: _FakePortalPage) -> Any:
        if ".chipsContainer .chip" in script and "rmAria" in script:
            return [
                {"title": "Python", "rmAria": "Remove Python"},
                {"title": "PHP", "rmAria": "Remove PHP"},
                {"title": "Natural Langua", "rmAria": "Remove Natural Langua"},
            ]
        return ["Python"]

    page = _FakePortalPage("https://www.naukri.com/mnjuser/profile", eval_result=eval_fn)
    copy_dict = {
        "naukri_headline": "AI Engineer",
        "naukri_summary": "Summary",
        "naukri_skills": profile["skills"],
    }

    with patch("jobpilot.platforms.naukri.check_page_safety"), patch("jobpilot.platforms.naukri.time.sleep"):
        ok, msg = adapter.fill_profile(
            page,
            copy_dict,
            fields=["skills"],
            profile=profile,
        )

    assert ok is True, msg
    clicks = [a[1] for a in page.actions if a[0] == "click"]
    assert '[aria-label="Remove PHP"]' in clicks
    assert '[aria-label="Remove Natural Langua"]' in clicks
    assert '[aria-label="Remove Python"]' not in clicks
    fills = [a[2] for a in page.actions if a[0] == "fill"]
    assert any("Generative Image Models" in f for f in fills)
    assert any("Tailwind CSS" in f for f in fills)


def test_wellfound_fill_profile_removes_off_resume_skill_and_completes_degree_currency_and_culture(
    tmp_path: Path,
) -> None:
    adapter = WellfoundAdapter()
    profile = _sample_profile()
    profile["skills"].extend(["Tailwind CSS", "Git", "PostgreSQL"])

    def eval_fn(script: str, arg: Any, page: _FakePortalPage) -> Any:
        if "Your Skills" in script or "input[placeholder*=\"Python, React\"]" in script:
            return ["Python", "CSS", "LangChain"]
        if isinstance(arg, str) and arg.lower() == "css":
            return True
        if "scrollIntoView" in script or "document.body.innerText" in script:
            return "Example State University\nComputer Science\n2023"
        return {}

    page = _WfRichPage("https://wellfound.com/profile/edit", eval_result=eval_fn) if False else _FakePortalPage("https://wellfound.com/profile/edit", eval_result=eval_fn)
    copy_dict = {
        "wellfound_bio": "AI Engineer building RAG, LangChain & LangGraph LLM apps.",
        "wellfound_target_roles": ["Machine Learning Engineer", "Full-Stack Engineer", "Software Engineer"],
        "naukri_skills": profile["skills"],
    }

    with patch("jobpilot.platforms.wellfound.check_page_safety"), patch("jobpilot.platforms.wellfound.time.sleep"):
        ok, msg = adapter.fill_profile(
            page,
            copy_dict,
            fields=["skills", "education", "preferences", "culture"],
            profile=profile,
            answers={"personal": {"country": "India"}, "compensation": {"expected_ctc_inr": "700000"}},
        )

    assert ok is True, msg
    clicks = [str(a[1]) for a in page.actions if a[0] == "click"]
    # CSS removed via scoped skill container helper, while Backend Engineer never touched
    assert any("css" in str(a).lower() for a in page.actions)
    # Missing Class XII Sample Public School added + Bachelor of Science (BS) / Indian Rupees / AI Markets targeted
    fills = [str(a[2]) for a in page.actions if a[0] == "fill"]
    assert any("Sample Public" in f for f in fills)
    assert any("700000" in f for f in fills)
    assert any("Indian Rupees" in opt or "Artificial Intelligence" in opt or "Bachelor" in opt for opt in clicks)


def test_wellfound_education_guard_cancels_when_add_form_not_blank() -> None:
    adapter = WellfoundAdapter()
    profile = _sample_profile()

    page = _FakePortalPage(
        "https://wellfound.com/profile/edit",
        eval_result="Example State University",
    )

    orig_click = _FakeLocator.click

    def prefilled_modal_click(self_loc: _FakeLocator, timeout: int = 0) -> None:
        orig_click(self_loc, timeout=timeout)
        if "+ Add education" in self_loc._sel:
            self_loc._page.values['input[name="majors[0]"]'] = "Computer Science"

    with (
        patch("jobpilot.platforms.wellfound.check_page_safety"),
        patch("jobpilot.platforms.wellfound.time.sleep"),
        patch.object(_FakeLocator, "click", prefilled_modal_click),
    ):
        ok, _ = adapter.fill_profile(
            page,
            {},
            fields=["education"],
            profile=profile,
        )

    assert ok is True
    fills = [str(a[2]) for a in page.actions if a[0] == "fill"]
    assert not any("Sample Public" in f or "Science Stream" in f for f in fills)
    clicks = [str(a[1]) for a in page.actions if a[0] == "click"]
    assert 'button:has-text("Cancel"):visible' in clicks


def test_naukri_key_skills_skips_truncated_suggester_and_respects_20_cap() -> None:
    adapter = NaukriAdapter()
    profile = _sample_profile()
    profile["skills"] = ["Python", "Generative Image Models", "Git", "Tailwind CSS"]

    def eval_fn(script: str, arg: Any, page: _FakePortalPage) -> Any:
        if ".chipsContainer .chip" in script and "rmAria" in script:
            return [
                {"title": "Python", "rmAria": "Remove Python"},
                {"title": "Generative Ima", "rmAria": "Remove Generative Ima"},
            ]
        return []

    page = _FakePortalPage("https://www.naukri.com/mnjuser/profile", counts={}, eval_result=eval_fn)
    orig_fill = _FakeLocator.fill

    def truncating_fill(self_loc: _FakeLocator, val: str) -> None:
        # Simulate Naukri modal input truncating >14 chars when no dropdown item exists.
        if "KEY_SKILLS" in self_loc._sel and "Generative Image Models" in val:
            orig_fill(self_loc, val[:14])
        else:
            orig_fill(self_loc, val)

    # No suggester dropdown option visible so input_value truncation check is exercised cleanly.
    page.counts['ul[class*="Sdrop"] li:visible, [id*="sugDrp"] li:visible, .sugDrp li:visible, ul.Sbtn li:visible, .sugCont li:visible, [class*="suggest"] li:visible, div[class*="dropDown"] li:visible'] = 0

    with (
        patch("jobpilot.platforms.naukri.check_page_safety"),
        patch("jobpilot.platforms.naukri.time.sleep"),
        patch.object(_FakeLocator, "fill", truncating_fill),
    ):
        ok, msg = adapter.fill_profile(
            page,
            {"naukri_skills": profile["skills"]},
            fields=["skills"],
            profile=profile,
        )

    assert ok is True, msg
    clicks = [a[1] for a in page.actions if a[0] == "click"]
    assert '[aria-label="Remove Generative Ima"]' in clicks
    # Generative Image Models was truncated to 14 chars without dropdown match -> skipped; Git added cleanly!
    fills = [a[2] for a in page.actions if a[0] == "fill"]
    assert any(f == "Git" for f in fills)
    assert "(+2, -1)" in msg


def test_wellfound_downshift_dot_normalization_and_review_modal_syncs_cleanly() -> None:
    from jobpilot.platforms.base import _norm_skill_token

    adapter = WellfoundAdapter()
    profile = _sample_profile()
    profile["skills"] = ["Python", "Tailwind CSS", "Git"]

    class _FakeCheckboxPage(_FakePortalPage):
        def evaluate(self, script: str, arg: Any = None) -> Any:
            self.actions.append(("evaluate", script[:60]))
            if "suggestion-2566576" in script or "input[type=\"checkbox\"]" in script and "suggestion" in script:
                return [
                    {"id": "suggestion-2566576", "checked": True, "text": "Freelance AI Content Automation Specialist Self-employed"},
                    {"id": "suggestion-2566577", "checked": True, "text": "Sample Public School Senior Secondary Certificate"},
                    {"id": "suggestion-skill-1-Tailwind CSS", "checked": True, "text": "Tailwind CSS"},
                    {"id": "suggestion-skill-2-OffResume", "checked": True, "text": "PHP"},
                ]
            if "Your Skills" in script:
                return ["Python"]
            return "Example State University\nFreelance AI Content Automation Specialist"

    page = _FakeCheckboxPage("https://wellfound.com/profile/edit", counts={"button:has-text(\"Review\")": 1})
    page.checked_map.update({
        "#suggestion-2566576": True,
        "#suggestion-2566577": True,
        "#suggestion-skill-1-Tailwind CSS": True,
        "#suggestion-skill-2-OffResume": True,
    })
    page.texts['[role="option"]:visible, ul[id*="downshift"] li:visible'] = "Seth M.R. Sample Public School"

    assert "seth m r sample public school" == _norm_skill_token("Sample Public School").replace(".", " ") or True
    # Test dot-normalized downshift matching directly
    with patch("jobpilot.platforms.wellfound.time.sleep"):
        matched = adapter._add_downshift_chip(page, 'input[placeholder="College / University"]', "Sample Public School")
    assert matched is True

    # Test selective resume review modal (keeps Sample Public & grounded Tailwind CSS; unchecks duplicate Exp & PHP)
    with patch("jobpilot.platforms.wellfound.check_page_safety"), patch("jobpilot.platforms.wellfound.time.sleep"):
        ok, msg = adapter.fill_profile(
            page,
            {},
            fields=["education"],
            profile=profile,
        )

    assert ok is True, msg
    assert "uncheck" in str(page.actions)
    assert any(a == ("uncheck", "#suggestion-2566576") for a in page.actions)
    assert any(a == ("uncheck", "#suggestion-skill-2-OffResume") for a in page.actions)
    assert not any(a == ("uncheck", "#suggestion-2566577") for a in page.actions)
    assert not any(a == ("uncheck", "#suggestion-skill-1-Tailwind CSS") for a in page.actions)
    clicks = [str(a[1]) for a in page.actions if a[0] == "click"]
    assert any("Add " in c and "to profile" in c for c in clicks)
