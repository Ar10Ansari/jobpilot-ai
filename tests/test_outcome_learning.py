"""Outcome learning: recording outcomes for applied jobs and the capped score adjustment built from them."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from jobpilot.matcher import MatchEvaluation, evaluate_job
from jobpilot.outcomes import (
    applied_with_outcomes,
    learned_buckets,
    outcome_cfg,
    record_outcome,
    score_adjustment,
    title_family,
)
from jobpilot.tracker import JobTracker

CFG = outcome_cfg({})


def _applied(tracker: JobTracker, n: int, platform: str = "naukri", title: str = "AI Engineer", days_ago: int = 1) -> int:
    job_id, _ = tracker.upsert_discovered_job(platform, f"https://{platform}.example/job/{n}", title, f"Company {n}")
    when = (datetime.now().astimezone() - timedelta(days=days_ago)).isoformat(timespec="seconds")
    tracker.update_status(job_id, "applied", applied_at=when)
    return job_id


def _has_outcome_table(tracker: JobTracker) -> bool:
    with tracker._connect() as conn:
        return conn.execute("SELECT 1 FROM sqlite_master WHERE name = 'job_outcomes'").fetchone() is not None


def test_record_outcome_saves_and_replaces(tmp_path: Path) -> None:
    tracker = JobTracker(tmp_path / "t.db")
    job_id = _applied(tracker, 1)

    record_outcome(tracker, job_id, "reply", note="HR asked for availability")
    record_outcome(tracker, job_id, "interview")

    rows = applied_with_outcomes(tracker)
    assert [(r["id"], r["outcome"]) for r in rows] == [(job_id, "interview")]
    assert tracker.get_job(job_id)["status"] == "applied"  # the job row itself is not touched


def test_record_outcome_refuses_bad_input(tmp_path: Path) -> None:
    tracker = JobTracker(tmp_path / "t.db")
    queued, _ = tracker.upsert_discovered_job("naukri", "https://naukri.example/job/9", "AI Engineer", "Acme")
    applied = _applied(tracker, 1)

    with pytest.raises(ValueError, match="not applied"):
        record_outcome(tracker, queued, "reply")
    with pytest.raises(ValueError, match="Invalid outcome"):
        record_outcome(tracker, applied, "ghosted")
    with pytest.raises(ValueError, match="No tracked job"):
        record_outcome(tracker, 9999, "reply")


def test_no_response_is_worked_out_from_age_and_reading_changes_nothing(tmp_path: Path) -> None:
    tracker = JobTracker(tmp_path / "t.db")
    fresh, old = _applied(tracker, 1, days_ago=3), _applied(tracker, 2, days_ago=30)

    by_id = {r["id"]: r["outcome"] for r in applied_with_outcomes(tracker, no_response_days=21)}

    assert by_id == {fresh: "pending", old: "no_response"}
    assert not _has_outcome_table(tracker)  # nothing is created until an outcome is recorded


def test_title_family_buckets() -> None:
    assert title_family("AI Engineering Intern (Agentic Workflows)") == "intern/trainee"
    assert title_family("Junior Generative AI Engineer") == "genai/llm"
    assert title_family("Artificial Intelligence Engineer") == "ai"
    assert title_family("Junior React / Node.js Developer") == "full-stack/web"
    assert title_family("Software Engineer") == "software"
    assert title_family("Operations Associate") == "other"


def _rows(platform: str, title: str, positive: int, negative: int) -> list[dict[str, str]]:
    return [{"platform": platform, "title": title, "outcome": "reply"} for _ in range(positive)] + [
        {"platform": platform, "title": title, "outcome": "no_response"} for _ in range(negative)
    ]


def test_adjustment_needs_enough_results() -> None:
    rows = _rows("wellfound", "AI Engineer", 2, 0) + _rows("naukri", "AI Engineer", 0, 2)
    assert score_adjustment({"platform": "wellfound", "title": "AI Engineer"}, rows, CFG) == (0, "")


def test_adjustment_follows_the_better_platform_and_is_capped_per_bucket() -> None:
    rows = _rows("wellfound", "AI Engineer", 6, 4) + _rows("naukri", "AI Engineer", 0, 10)

    up, why = score_adjustment({"platform": "wellfound", "title": "AI Engineer"}, rows, CFG)
    down, _ = score_adjustment({"platform": "naukri", "title": "AI Engineer"}, rows, CFG)

    assert (up, down) == (3, -3)  # the raw difference is worth 4; one bucket may move 3
    assert why == "wellfound 6/10 positive vs 30% overall"
    # Every result has the same title family, so the title says nothing.
    assert learned_buckets(rows, CFG)["buckets"][("title", "ai")]["step"] == 0


def test_total_adjustment_is_capped() -> None:
    rows = _rows("wellfound", "AI Engineering Intern", 6, 4) + _rows("naukri", "AI Engineer", 0, 10)

    up, why = score_adjustment({"platform": "wellfound", "title": "ML Intern"}, rows, CFG)
    down, _ = score_adjustment({"platform": "naukri", "title": "AI Engineer"}, rows, CFG)

    assert (up, down) == (5, -5)  # +3 and +3 would be 6
    assert "wellfound 6/10" in why and "intern/trainee 6/10" in why


def test_a_few_results_in_a_bucket_do_not_count() -> None:
    rows = _rows("linkedin", "AI Engineer", 4, 0) + _rows("naukri", "AI Engineer", 0, 12)
    assert score_adjustment({"platform": "linkedin", "title": "AI Engineer"}, rows, CFG)[0] == 0


def test_pending_applications_are_ignored() -> None:
    rows = _rows("naukri", "AI Engineer", 0, 3) + [{"platform": "naukri", "title": "AI Engineer", "outcome": "pending"}] * 9
    assert learned_buckets(rows, CFG)["resolved"] == 3


def _gemini(score: int) -> MagicMock:
    gemini = MagicMock()
    gemini.generate_json.return_value = MatchEvaluation(score=score, years_required=0.0, reason="Fits the stack")
    return gemini


def _seeded_tracker(tmp_path: Path) -> JobTracker:
    """Wellfound: 6 replies out of 10. Naukri: 10 applications, all silent for 30 days."""
    tracker = JobTracker(tmp_path / "t.db")
    for n in range(10):
        job_id = _applied(tracker, n, platform="wellfound", days_ago=30)
        if n < 6:
            record_outcome(tracker, job_id, "reply")
        _applied(tracker, 100 + n, platform="naukri", days_ago=30)
    return tracker


def _job(platform: str, title: str = "AI Engineer") -> dict[str, str]:
    return {"platform": platform, "title": title, "company": "Brand New Co", "location": "Remote", "description": "", "url": ""}


MATCH_CFG = {"matching": {"max_years_experience": 1, "min_match_score": 65, "company_cooldown_days": 30}}


def test_matcher_lifts_a_borderline_job_on_the_platform_that_replies(tmp_path: Path) -> None:
    tracker = _seeded_tracker(tmp_path)

    decision = evaluate_job(_job("wellfound"), {}, gemini=_gemini(63), config=MATCH_CFG, tracker=tracker)

    assert (decision.status, decision.score) == ("queued", 66)
    assert decision.notes == (
        "Queued: score=66, years_required=0 (outcome learning +3 from 63: wellfound 6/10 positive vs 30% overall)"
    )


def test_matcher_lowers_a_borderline_job_on_the_silent_platform(tmp_path: Path) -> None:
    tracker = _seeded_tracker(tmp_path)

    decision = evaluate_job(_job("naukri"), {}, gemini=_gemini(66), config=MATCH_CFG, tracker=tracker)

    assert (decision.status, decision.score, decision.skip_category) == ("skipped", 63, "low_score")
    assert "outcome learning -3 from 66: naukri 0/10 positive vs 30% overall" in decision.notes


def test_outcome_learning_can_be_switched_off(tmp_path: Path) -> None:
    tracker = _seeded_tracker(tmp_path)
    cfg = {"matching": {**MATCH_CFG["matching"], "outcome_learning": {"enabled": False}}}

    decision = evaluate_job(_job("wellfound"), {}, gemini=_gemini(63), config=cfg, tracker=tracker)

    assert (decision.status, decision.score) == ("skipped", 63)
    assert "outcome learning" not in decision.notes


def test_outcome_learning_never_rescues_a_hard_skip(tmp_path: Path) -> None:
    tracker = _seeded_tracker(tmp_path)
    gemini = _gemini(95)

    decision = evaluate_job(_job("wellfound", "Senior AI Engineer"), {}, gemini=gemini, config=MATCH_CFG, tracker=tracker)

    assert (decision.status, decision.skip_category, decision.score) == ("skipped", "senior_title", 0)
    gemini.generate_json.assert_not_called()


def test_without_outcomes_the_score_and_notes_are_unchanged(tmp_path: Path) -> None:
    tracker = JobTracker(tmp_path / "t.db")
    _applied(tracker, 1, days_ago=2)

    decision = evaluate_job(_job("naukri"), {}, gemini=_gemini(80), config=MATCH_CFG, tracker=tracker)

    assert (decision.status, decision.score, decision.notes) == ("queued", 80, "Queued: score=80, years_required=0")


def test_cli_records_an_outcome_and_reports_what_was_learned(tmp_path: Path, monkeypatch, capsys) -> None:
    import main as cli

    monkeypatch.setattr(cli, "setup_logger", lambda **_: None)
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text("storage:\n  db_path: data/t.db\n", encoding="utf-8")
    tracker = JobTracker(tmp_path / "data" / "t.db")
    for n in range(10):
        _applied(tracker, 100 + n, platform="naukri", days_ago=30)
    ids = [_applied(tracker, n, platform="wellfound", title="AI Engineer", days_ago=2) for n in range(10)]

    for job_id in ids[:6]:
        assert cli.main(["--config", str(cfg_path), "outcome", str(job_id), "reply", "--note", "HR mail"]) == 0
    assert cli.main(["--config", str(cfg_path), "outcome", "9999", "reply"]) == 1
    assert "Not recorded: No tracked job with id 9999" in capsys.readouterr().out

    assert cli.main(["--config", str(cfg_path), "outcomes", "--search", "company 10"]) == 0
    out = capsys.readouterr().out

    assert "Applied jobs: 20 (reply: 6, no_response: 10, pending: 4)" in out
    assert "Resolved: 16, positive: 6 (38%)" in out
    assert "+3  platform wellfound: 6/6 positive" in out and "-3  platform naukri: 0/10 positive" in out
    assert "Without a recorded outcome: 10" in out  # the ten naukri jobs are "Company 100".."Company 109"
    assert "[counted as no response]" in out


def test_an_unreadable_applied_date_is_never_counted_as_no_response(tmp_path: Path) -> None:
    tracker = JobTracker(tmp_path / "t.db")
    job_id, _ = tracker.upsert_discovered_job("naukri", "https://naukri.example/job/1", "AI Engineer", "Acme")
    tracker.update_status(job_id, "applied", applied_at="some time in November")

    assert [r["outcome"] for r in applied_with_outcomes(tracker)] == ["pending"]


# --- The two places the engine scores a queued job again ---

from jobpilot import engine as _engine  # noqa: E402


def _queued(tracker: JobTracker, platform: str, company: str, description: str = "") -> dict:
    url = f"https://{platform}.example/queued/{company.replace(' ', '-')}"
    job_id, _ = tracker.upsert_discovered_job(platform, url, "AI Engineer", company, "Remote", description)
    tracker.update_match(
        job_id, score=72, years_required=0.0, match_reason="Heuristic match on AI/GenAI stack (ai)",
        status="queued", notes="Queued: score=72, years_required=0",
    )
    return tracker.get_job(job_id)


def test_keyword_scored_job_gets_the_outcome_adjustment_when_scored_again(tmp_path: Path) -> None:
    tracker = _seeded_tracker(tmp_path)
    applied_id, _ = tracker.upsert_discovered_job("naukri", "https://naukri.example/job/fresh", "AI Engineer", "Fresh Co")
    tracker.update_status(applied_id, "applied")  # same company and title, applied today
    job = _queued(tracker, "wellfound", "Fresh Co")

    reason = _engine._confirm_heuristic_score(job, {}, _gemini(70), MATCH_CFG, tracker)

    stored = tracker.get_job(job["id"])
    assert reason == "" and stored["status"] == "queued"  # the cooldown and duplicate checks stay off here
    assert (stored["score"], job["score"]) == (73, 73)
    assert stored["notes"] == (
        "Queued: score=73, years_required=0 (outcome learning +3 from 70: wellfound 6/10 positive vs 30% overall)"
    )
    # Scored with the full tracker, the same job is stopped by the company cooldown instead.
    full_check = evaluate_job(job, {}, gemini=_gemini(70), config=MATCH_CFG, tracker=tracker)
    assert full_check.skip_category == "recent_company"


def test_keyword_scored_job_keeps_its_notes_when_nothing_was_learned(tmp_path: Path) -> None:
    tracker = JobTracker(tmp_path / "t.db")
    job = _queued(tracker, "wellfound", "Fresh Co")

    assert _engine._confirm_heuristic_score(job, {}, _gemini(70), MATCH_CFG, tracker) == ""

    stored = tracker.get_job(job["id"])
    assert (stored["score"], stored["notes"]) == (70, "Queued: score=72, years_required=0")  # notes as before this change


def test_rescoring_with_the_full_description_uses_the_outcome_adjustment(tmp_path: Path) -> None:
    tracker = _seeded_tracker(tmp_path)
    full = "We build LLM products for support teams and ship every week. " * 5
    silent = _queued(tracker, "naukri", "Quiet Co", full)
    replies = _queued(tracker, "wellfound", "Lively Co", full)

    dropped = _engine._rescore_with_full_description(silent, 0, {}, _gemini(66), MATCH_CFG, tracker)
    kept = _engine._rescore_with_full_description(replies, 0, {}, _gemini(63), MATCH_CFG, tracker)

    assert dropped == "Skipped: match score 63 < min 65 (outcome learning -3 from 66: naukri 0/10 positive vs 30% overall)"
    assert tracker.get_job(silent["id"])["status"] == "skipped"
    assert kept == "" and tracker.get_job(replies["id"])["status"] == "queued"


# --- Jobs you applied to yourself (from a kit) ---

from jobpilot.outcomes import mark_applied_by_hand  # noqa: E402


def _kit_job(tracker: JobTracker, company: str = "Kit Co") -> int:
    job_id, _ = tracker.upsert_discovered_job("linkedin", f"https://linkedin.example/kit/{company.replace(' ', '-')}", "AI Engineer", company)
    tracker.update_status(job_id, "manual", notes="Hard block: captcha on the company site")
    tracker.set_fields(job_id, lane="you_apply", kit_path="data/manual_kits/job_1")
    return job_id


def test_a_kit_job_marked_applied_by_hand_can_get_an_outcome(tmp_path: Path) -> None:
    tracker = JobTracker(tmp_path / "t.db")
    job_id = _kit_job(tracker)
    long_ago = (datetime.now() - timedelta(days=30)).strftime("%Y-%m-%d")

    done = mark_applied_by_hand(tracker, job_id, applied_on=long_ago)

    job = tracker.get_job(job_id)
    assert job["status"] == "applied" and job["applied_at"].startswith(long_ago) and done["applied_at"] == job["applied_at"]
    assert job["notes"] == "Applied by hand from the kit (was: Hard block: captcha on the company site)"
    assert tracker.list_you_apply_jobs() == []  # it leaves the list of kits still to do
    # With no outcome recorded it counts as silence after 21 days, like any other application.
    assert [r["outcome"] for r in applied_with_outcomes(tracker)] == ["no_response"]

    record_outcome(tracker, job_id, "interview")
    assert [r["outcome"] for r in applied_with_outcomes(tracker)] == ["interview"]


def test_marking_applied_today_starts_the_company_cooldown(tmp_path: Path) -> None:
    tracker = JobTracker(tmp_path / "t.db")
    job_id = _kit_job(tracker)

    mark_applied_by_hand(tracker, job_id)

    assert tracker.was_company_applied_recently("Kit Co", days=30)
    assert [r["outcome"] for r in applied_with_outcomes(tracker)] == ["pending"]


def test_mark_applied_by_hand_refuses_bad_input(tmp_path: Path) -> None:
    tracker = JobTracker(tmp_path / "t.db")
    kit = _kit_job(tracker)
    skipped, _ = tracker.upsert_discovered_job("naukri", "https://naukri.example/job/9", "AI Engineer", "Acme")
    tracker.update_status(skipped, "skipped")
    tomorrow = (datetime.now() + timedelta(days=1)).strftime("%Y-%m-%d")

    with pytest.raises(ValueError, match="is 'skipped'; only a job that is new, ready or waiting for you"):
        mark_applied_by_hand(tracker, skipped)
    with pytest.raises(ValueError, match="No tracked job"):
        mark_applied_by_hand(tracker, 9999)
    with pytest.raises(ValueError, match="Date must look like"):
        mark_applied_by_hand(tracker, kit, applied_on="20 Dec")
    with pytest.raises(ValueError, match="in the future"):
        mark_applied_by_hand(tracker, kit, applied_on=tomorrow)
    assert tracker.get_job(kit)["status"] == "manual"  # nothing changed on a refusal

    mark_applied_by_hand(tracker, kit)
    with pytest.raises(ValueError, match="is 'applied'"):
        mark_applied_by_hand(tracker, kit)  # a second time is refused, so the date cannot be overwritten


@pytest.mark.parametrize("status", ["manual", "skipped", "dry_run_ok"])
def test_a_run_does_not_write_over_what_you_did_by_hand(tmp_path: Path, status: str) -> None:
    tracker = JobTracker(tmp_path / "t.db")
    kit = _kit_job(tracker)
    mark_applied_by_hand(tracker, kit)
    tracker.update_status(kit, status, notes="Form not finished")
    tracker.update_match(kit, 10, None, "Low", "skipped", notes="Low score")  # a search that runs at the same time
    tracker.set_fields(kit, notes="Nothing was sent", lane="you_apply")
    assert tracker.get_job(kit)["status"] == "applied" and tracker.get_job(kit)["notes"].startswith("Applied by hand")


@pytest.mark.parametrize("status", ["found", "queued", "review", "dry_run_ok"])
def test_a_ready_job_can_be_marked_applied_by_hand(tmp_path: Path, status: str) -> None:
    tracker = JobTracker(tmp_path / "t.db")  # no list was ever made here, so there is no approval table yet
    job_id, _ = tracker.upsert_discovered_job("naukri", "https://naukri.example/job/9", "AI Engineer", "Acme")
    tracker.update_status(job_id, status, notes="Form filled")
    tracker.approve_jobs([job_id])

    mark_applied_by_hand(tracker, job_id)

    job = tracker.get_job(job_id)
    assert (job["status"], job["notes"], job["approved"]) == ("applied", "Applied by hand (was: Form filled)", 0)
    assert [r["outcome"] for r in applied_with_outcomes(tracker)] == ["pending"]  # not "unverified"


@pytest.mark.parametrize("fields", [{"notes": "NOT verified: Submit was clicked"}, {"resume_sent": "cv.pdf"}])
def test_a_ready_job_that_may_have_been_sent_is_still_refused(tmp_path: Path, fields: dict) -> None:
    tracker = JobTracker(tmp_path / "t.db")
    job_id, _ = tracker.upsert_discovered_job("naukri", "https://naukri.example/job/9", "AI Engineer", "Acme")
    tracker.update_status(job_id, "queued")
    tracker.set_fields(job_id, **fields)
    before = tracker.get_job(job_id)

    with pytest.raises(ValueError, match="may already have been sent"):
        mark_applied_by_hand(tracker, job_id)
    assert tracker.get_job(job_id) == before


def test_cli_mark_applied_then_outcome(tmp_path: Path, monkeypatch, capsys) -> None:
    import main as cli

    monkeypatch.setattr(cli, "setup_logger", lambda **_: None)
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text("storage:\n  db_path: data/t.db\n", encoding="utf-8")
    tracker = JobTracker(tmp_path / "data" / "t.db")
    job_id = _kit_job(tracker)

    assert cli.main(["--config", str(cfg_path), "mark-applied", str(job_id), "--date", "2026-12-01"]) == 0
    assert f"Marked #{job_id} AI Engineer - Kit Co as applied on 2026-12-01." in capsys.readouterr().out
    assert cli.main(["--config", str(cfg_path), "outcome", str(job_id), "interview"]) == 0
    assert cli.main(["--config", str(cfg_path), "mark-applied", str(job_id)]) == 1
    assert "Not recorded: Job #" in capsys.readouterr().out
    assert tracker.get_job(job_id)["applied_at"].startswith("2026-12-01")
