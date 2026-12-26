"""Unit tests for jobpilot.tracker."""

from __future__ import annotations

from pathlib import Path

import pytest

from jobpilot.tracker import JobTracker, canonicalize_url, compute_url_hash


def test_url_canonicalization_and_deduplication(tmp_path: Path) -> None:
    db = tmp_path / "test.db"
    tracker = JobTracker(db_path=db)

    u1 = "https://www.linkedin.com/jobs/view/123456789/?utm_source=feed&trackingId=abc"
    u2 = "https://www.linkedin.com/jobs/view/123456789?refId=xyz#details"

    assert canonicalize_url(u1) == canonicalize_url(u2)
    assert compute_url_hash(u1) == compute_url_hash(u2)

    job_id_1, is_new_1 = tracker.upsert_discovered_job(
        platform="linkedin",
        url=u1,
        title="AI Engineer",
        company="Acme",
        location="Remote",
        description="",
    )
    job_id_2, is_new_2 = tracker.upsert_discovered_job(
        platform="linkedin",
        url=u2,
        title="AI Engineer",
        company="Acme",
        location="Remote",
        description="Full description added on second pass",
    )

    assert is_new_1 is True
    assert is_new_2 is False
    assert job_id_1 == job_id_2
    assert tracker.job_exists(u1) is True

    stored = tracker.get_job(job_id_1)
    assert stored is not None
    assert "Full description" in stored["description"]


def test_status_updates_filtering_and_daily_cap_counts(tmp_path: Path) -> None:
    tracker = JobTracker(db_path=tmp_path / "test.db")

    id1, _ = tracker.upsert_discovered_job("linkedin", "https://linkedin.com/jobs/view/1", "GenAI Engineer", "A", "Remote", "desc")
    id2, _ = tracker.upsert_discovered_job("linkedin", "https://linkedin.com/jobs/view/2", "LLM Engineer", "B", "Bengaluru", "desc")
    id3, _ = tracker.upsert_discovered_job("naukri", "https://naukri.com/job-listings-3", "AI Developer", "C", "Delhi", "desc")

    tracker.update_match(id1, score=85, years_required=0.0, match_reason="Good fit", status="queued", notes="Queued")
    tracker.update_match(id2, score=40, years_required=2.0, match_reason="Too senior", status="skipped", notes="Skipped")
    tracker.update_match(id3, score=90, years_required=0.0, match_reason="Great fit", status="queued", notes="Queued")

    tracker.update_tailored(id1, "cover", "subj", "body", recruiter_email="hr@a.com")
    tracker.update_status(id1, "dry_run_ok", notes="Dry run ok")
    tracker.update_status(id3, "applied", notes="Applied live", email_sent=True)

    counts = tracker.get_status_counts()
    assert counts["total"] == 3
    assert counts["dry_run_ok"] == 1
    assert counts["skipped"] == 1
    assert counts["applied"] == 1

    assert tracker.count_today_applications("linkedin", statuses=("dry_run_ok",)) == 1
    assert tracker.count_today_applications("linkedin", statuses=("applied",)) == 0
    assert tracker.count_today_applications("naukri", statuses=("applied",)) == 1

    filtered = tracker.list_jobs(platform="linkedin", status="dry_run_ok", search="GenAI")
    assert len(filtered) == 1
    assert filtered[0]["recruiter_email"] == "hr@a.com"

    with pytest.raises(ValueError):
        tracker.update_status(id1, "invalid_status")
