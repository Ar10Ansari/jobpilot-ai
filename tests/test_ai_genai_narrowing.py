"""Tests verifying JobPilot is strictly narrowed to AI/GenAI target roles."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

from jobpilot.config import load_config
from jobpilot.matcher import MatchEvaluation, evaluate_job, get_exclude_title_terms
from jobpilot.platforms.naukri import NaukriAdapter
from jobpilot.platforms.wellfound import WellfoundAdapter
from jobpilot.profile_optimizer import ProfileAuditReport, ProfileCopy, audit_and_generate_profile_copy
from jobpilot.tracker import compute_url_hash


def test_config_search_roles_and_exclude_title_terms() -> None:
    cfg = load_config()
    search = cfg["search"]

    assert search["roles"] == [
        "AI Engineer",
        "Generative AI Engineer",
        "GenAI Engineer",
        "GenAI Developer",
        "LLM Engineer",
        "LLM Application Developer",
        "Prompt Engineer",
        "AI Application Developer",
        "AI Developer",
    ]
    for removed in ("Data Scientist", "Junior Data Scientist", "Data Analyst", "Machine Learning Engineer"):
        assert removed not in search["roles"]

    assert search["exclude_title_terms"] == [
        "data analyst",
        "business analyst",
        "data scientist",
        "bi developer",
        "power bi",
        "data engineer",
        "machine learning engineer",
        "computer vision",
        "sales",
        "recruiter",
    ]
    assert get_exclude_title_terms(cfg) == search["exclude_title_terms"]


def test_discovery_skips_excluded_title_terms_on_naukri_and_wellfound() -> None:
    cfg = load_config()

    # Naukri discovery mock: card 1 is excluded ('Data Analyst'), card 2 is target ('Generative AI Engineer')
    nk_page = MagicMock()
    nk_page.url = "https://www.naukri.com/ai-engineer-jobs"
    nk_page.title.return_value = "AI Engineer Jobs"

    card_excluded = MagicMock()
    card_excluded.get_attribute.return_value = "https://www.naukri.com/job-listings-1"
    card_excluded.inner_text.return_value = "Junior Data Analyst"

    card_target = MagicMock()
    card_target.get_attribute.return_value = "https://www.naukri.com/job-listings-2"
    card_target.inner_text.return_value = "Generative AI Engineer"

    anchors = MagicMock()
    anchors.count.return_value = 2
    anchors.nth.side_effect = lambda i: [card_excluded, card_target][i]

    no_el = MagicMock(count=lambda: 0, is_visible=lambda **kw: False)
    body_el = MagicMock(inner_text=lambda **kw: "AI Jobs")
    h1_el = MagicMock(count=lambda: 1, inner_text=lambda **kw: "Generative AI Engineer")
    desc_el = MagicMock(count=lambda: 1, inner_text=lambda **kw: "Build RAG and LangChain LLM apps")

    def nk_locator(sel: str):
        if sel == "body":
            return MagicMock(first=body_el)
        if "a.title" in sel:
            return anchors
        if "h1" in sel:
            return MagicMock(first=h1_el)
        if "job-desc" in sel:
            return MagicMock(first=desc_el)
        return MagicMock(first=no_el)

    nk_page.locator.side_effect = nk_locator

    nk_posts = NaukriAdapter().discover(nk_page, ["AI Engineer"], ["Remote"], 5, cfg)
    assert len(nk_posts) == 1
    assert nk_posts[0].title == "Generative AI Engineer"
    assert nk_posts[0].url == "https://www.naukri.com/job-listings-2"

    # Wellfound discovery mock: card 1 is excluded ('Sales Engineer'), card 2 is target ('LLM Application Developer')
    wf_page = MagicMock()
    wf_page.url = "https://wellfound.com/jobs"
    wf_page.title.return_value = "Wellfound Jobs"

    wf_excl = MagicMock()
    wf_excl.get_attribute.return_value = "/jobs/10"
    wf_excl.inner_text.return_value = "AI Sales Representative"

    wf_target = MagicMock()
    wf_target.get_attribute.return_value = "/jobs/11"
    wf_target.inner_text.return_value = "LLM Application Developer"

    wf_links = MagicMock()
    wf_links.count.return_value = 2
    wf_links.nth.side_effect = lambda i: [wf_excl, wf_target][i]

    wf_h1 = MagicMock(count=lambda: 1, inner_text=lambda **kw: "LLM Application Developer")
    wf_main = MagicMock(count=lambda: 1, inner_text=lambda **kw: "Python LangGraph RAG")

    def wf_locator(sel: str):
        if sel == "body":
            return MagicMock(first=body_el)
        if 'a[href*="/jobs/"]' in sel:
            return wf_links
        if sel == "h1":
            return MagicMock(first=wf_h1)
        if sel == "main":
            return MagicMock(first=wf_main)
        return MagicMock(first=no_el)

    wf_page.locator.side_effect = wf_locator

    wf_posts = WellfoundAdapter().discover(wf_page, ["LLM Application Developer"], ["Remote"], 5, cfg)
    assert len(wf_posts) == 1
    assert wf_posts[0].title == "LLM Application Developer"


def test_matcher_prompt_targets_ai_genai_work() -> None:
    cfg = load_config()
    mock_gemini = MagicMock()
    mock_gemini.generate_json.return_value = MatchEvaluation(
        score=91,
        years_required=0.0,
        reason="Strong fit for RAG, LangChain, Python, and full-stack AI app Roomly.",
        matched_skills=["Python", "LangChain", "RAG"],
        missing_skills=[],
    )
    decision = evaluate_job(
        job={
            "title": "Prompt Engineer",
            "company": "GenAI Labs",
            "location": "Remote",
            "description": "Build RAG pipelines with LangChain and Python.",
        },
        profile={"name": "Asha Rani Verma", "skills": ["Python", "LangChain", "RAG"]},
        gemini=mock_gemini,
        config=cfg,
    )
    assert decision.status == "queued"
    prompt_sent = mock_gemini.generate_json.call_args.kwargs["prompt"]
    assert "AI/Generative AI role" in prompt_sent
    assert "LangChain" in prompt_sent


def test_profile_copy_targets_ai_genai_roles(tmp_path: Path) -> None:
    out_md = tmp_path / "profile_copy.md"
    mock_gemini = MagicMock()
    mock_gemini.generate_json.return_value = ProfileAuditReport(
        recommended_copy=ProfileCopy(
            linkedin_headline="AI Engineer | Generative AI Engineer | RAG, LangChain, Python",
            linkedin_about="Para 1.\n\nPara 2.\n\nPara 3.",
            naukri_headline="AI Engineer | Generative AI Engineer",
            naukri_summary="Summary text.",
            naukri_skills=["Python", "LangChain", "RAG"],
            wellfound_bio="Building GenAI apps.",
            wellfound_target_roles=["AI Engineer", "Generative AI Engineer", "GenAI/LLM Application Developer"],
        )
    )
    audit_and_generate_profile_copy(
        profile={"name": "Asha Rani Verma", "skills": ["Python", "LangChain"]},
        current_linkedin={},
        current_naukri={},
        output_md_path=out_md,
        gemini=mock_gemini,
    )
    content = out_md.read_text(encoding="utf-8")
    assert "AI Engineer, Generative AI Engineer, GenAI/LLM Application Developer" in content
    assert "Data Scientist" not in content


def test_smart_discovery_skips_known_urls_and_stops_at_target_candidates() -> None:
    cfg = load_config()
    cfg["search"]["target_candidates_per_platform"] = 1
    cfg["_known_url_hashes"] = {compute_url_hash("https://www.naukri.com/job-listings-known")}

    nk_page = MagicMock()
    nk_page.url = "https://www.naukri.com/ai-engineer-jobs"
    nk_page.title.return_value = "AI Engineer Jobs"

    card_known = MagicMock()
    card_known.get_attribute.return_value = "https://www.naukri.com/job-listings-known"
    card_known.inner_text.return_value = "AI Engineer"

    card_fresh = MagicMock()
    card_fresh.get_attribute.return_value = "https://www.naukri.com/job-listings-fresh"
    card_fresh.inner_text.return_value = "GenAI Engineer"

    anchors = MagicMock()
    anchors.count.return_value = 2
    anchors.nth.side_effect = lambda i: [card_known, card_fresh][i]

    no_el = MagicMock(count=lambda: 0, is_visible=lambda **kw: False)
    body_el = MagicMock(inner_text=lambda **kw: "AI Jobs")
    h1_el = MagicMock(count=lambda: 1, inner_text=lambda **kw: "GenAI Engineer")
    desc_el = MagicMock(count=lambda: 1, inner_text=lambda **kw: "Build RAG apps")

    def nk_locator(sel: str):
        if sel == "body":
            return MagicMock(first=body_el)
        if "a.title" in sel:
            return anchors
        if "h1" in sel:
            return MagicMock(first=h1_el)
        if "job-desc" in sel:
            return MagicMock(first=desc_el)
        return MagicMock(first=no_el)

    nk_page.locator.side_effect = nk_locator

    posts = NaukriAdapter().discover(nk_page, ["AI Engineer", "Prompt Engineer"], ["India", "Remote"], 5, cfg)
    assert len(posts) == 1
    assert posts[0].url == "https://www.naukri.com/job-listings-fresh"
    # Stopped after 1 query once target_candidates=1 was reached
    assert nk_page.goto.call_count == 2  # 1 search page + 1 fresh detail page (known skipped without goto)


def test_wellfound_role_urls_and_naukri_already_applied(tmp_path: Path) -> None:
    from jobpilot.forms import FormAnswerer
    from jobpilot.platforms.wellfound import build_wellfound_search_url
    from jobpilot.tailor import TailoredContent

    assert build_wellfound_search_url("AI Engineer", "India") == "https://wellfound.com/role/l/ai-engineer/india"
    assert build_wellfound_search_url("Generative AI Engineer", "Remote") == "https://wellfound.com/role/r/ai-engineer"
    assert build_wellfound_search_url("Full-Stack Engineer", "India") == "https://wellfound.com/role/l/full-stack-engineer/india"

    nk_page = MagicMock()
    nk_page.url = "https://www.naukri.com/job-listings-123"
    nk_page.title.return_value = "AI Engineer"
    already_el = MagicMock()
    already_el.count.return_value = 1
    already_el.is_visible.return_value = True
    no_el = MagicMock(count=lambda: 0, is_visible=lambda **kw: False)

    def nk_loc(sel: str):
        if sel == "body":
            return MagicMock(first=MagicMock(inner_text=lambda **kw: "AI Engineer"))
        if "already-applied" in sel:
            return MagicMock(first=already_el)
        return MagicMock(first=no_el)

    nk_page.locator.side_effect = nk_loc
    res = NaukriAdapter().apply(
        nk_page,
        {"url": "https://www.naukri.com/job-listings-123", "title": "AI Engineer", "company": "Co"},
        TailoredContent(cover_note="Note", email_subject="Subj", email_body="Body"),
        FormAnswerer({}, {}, MagicMock()),
        tmp_path / "r.pdf",
        live=True,
    )
    assert res.status == "skipped"
    assert "Already applied" in res.notes


def test_wellfound_disabled_textarea_returns_manual(tmp_path: Path) -> None:
    from jobpilot.forms import FormAnswerer
    from jobpilot.platforms.wellfound import WellfoundAdapter
    from jobpilot.tailor import TailoredContent

    no_el = MagicMock(count=lambda: 0, is_visible=lambda **kw: False)
    apply_btn = MagicMock(count=lambda: 1, is_visible=lambda **kw: True)
    close_btn = MagicMock(count=lambda: 1, is_visible=lambda **kw: True)
    disabled_ta = MagicMock(is_visible=lambda **kw: True, is_disabled=lambda: True)
    disabled_ta.fill.side_effect = AssertionError("Should not fill a disabled textarea")

    wf_dialog = MagicMock(count=lambda: 1, is_visible=lambda **kw: True)

    def dialog_loc(sel: str):
        if sel == "textarea":
            return MagicMock(count=lambda: 1, nth=lambda i: disabled_ta)
        if "Close" in sel or "Cancel" in sel:
            return MagicMock(first=close_btn, count=lambda: 1)
        return MagicMock(count=lambda: 0, first=no_el)

    wf_dialog.locator.side_effect = dialog_loc

    wf_page = MagicMock()
    wf_page.url = "https://wellfound.com/jobs/9000011-founding-ai-engineer"
    wf_page.title.return_value = "Founding AI Engineer"

    def wf_loc(sel: str):
        if sel == "body":
            return MagicMock(first=MagicMock(inner_text=lambda **kw: "Founding AI Engineer"))
        if 'text-is("Applied")' in sel:
            return MagicMock(first=no_el)
        if "Apply" in sel:
            return MagicMock(first=apply_btn)
        if "dialog" in sel:
            return MagicMock(first=wf_dialog)
        return MagicMock(first=no_el)

    wf_page.locator.side_effect = wf_loc

    res = WellfoundAdapter().apply(
        wf_page,
        {"url": wf_page.url, "title": "Founding AI Engineer", "company": "Northwind Technologies"},
        TailoredContent(cover_note="Note", email_subject="Subj", email_body="Body"),
        FormAnswerer({}, {}, MagicMock()),
        tmp_path / "r.pdf",
        live=True,
    )
    assert res.status == "manual"
    assert "disabled" in res.notes.lower()
    close_btn.click.assert_called_once()
