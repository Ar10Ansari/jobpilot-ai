"""Outcome learning: record what happened to applied jobs and turn it into a small, capped score adjustment.

Outcomes live in their own table (`job_outcomes`), created the first time one is recorded.
Reading never creates or changes anything, so the apply flow is untouched until you record one.
"""

from __future__ import annotations

import re
from datetime import datetime, timedelta
from typing import Any

from jobpilot.tracker import JobTracker, is_unproven

VALID_OUTCOMES = ("reply", "interview", "offer", "rejected")
POSITIVE_OUTCOMES = frozenset({"reply", "interview", "offer"})

_TITLE_FAMILIES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("intern/trainee", re.compile(r"(?<![a-z])(intern(?:ship)?|trainee|apprentice)(?![a-z])", re.I)),
    ("genai/llm", re.compile(r"(?<![a-z0-9])(generative\s+ai|gen\s?ai|llms?|prompt|rag|agentic|agents?)(?![a-z0-9])", re.I)),
    ("ai", re.compile(r"(?<![a-z0-9])(ai|a\.i\.|artificial\s+intelligence|ml|machine\s+learning|nlp)(?![a-z0-9])", re.I)),
    ("full-stack/web", re.compile(r"(?<![a-z])(full[\s-]?stack|front[\s-]?end|back[\s-]?end|react|node(?:\.js)?)(?![a-z])", re.I)),
    ("software", re.compile(r"(?<![a-z])(software|developer|engineer|programmer|sde|swe)(?![a-z])", re.I)),
)


def title_family(title: str) -> str:
    """Coarse title bucket; the first family that matches wins."""
    for name, pattern in _TITLE_FAMILIES:
        if pattern.search(title or ""):
            return name
    return "other"


def outcome_cfg(config: dict[str, Any] | None) -> dict[str, Any]:
    cfg = ((config or {}).get("matching") or {}).get("outcome_learning") or {}
    return {
        "enabled": bool(cfg.get("enabled", True)),
        "no_response_days": int(cfg.get("no_response_days", 21)),
        "min_samples": max(1, int(cfg.get("min_samples", 5))),
        "max_per_bucket": abs(int(cfg.get("max_per_bucket", 3))),
        "max_adjustment": abs(int(cfg.get("max_adjustment", 5))),
    }


def _has_table(conn: Any) -> bool:
    return conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='job_outcomes'").fetchone() is not None


def record_outcome(tracker: JobTracker, job_id: int, outcome: str, note: str = "") -> dict[str, Any]:
    """Save the latest outcome for an applied job. Recording again replaces the earlier one."""
    if outcome not in VALID_OUTCOMES:
        raise ValueError(f"Invalid outcome: {outcome!r} (use one of {', '.join(VALID_OUTCOMES)})")
    job = tracker.get_job(job_id)
    if job is None:
        raise ValueError(f"No tracked job with id {job_id}")
    if job["status"] != "applied":
        raise ValueError(f"Job #{job_id} is '{job['status']}', not applied; only applied jobs have outcomes")
    now = datetime.now().astimezone().isoformat(timespec="seconds")
    with tracker._connect() as conn:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS job_outcomes ("
            "job_id INTEGER PRIMARY KEY, outcome TEXT NOT NULL, note TEXT NOT NULL DEFAULT '', recorded_at TEXT NOT NULL)"
        )
        conn.execute(
            "INSERT INTO job_outcomes (job_id, outcome, note, recorded_at) VALUES (?, ?, ?, ?) "
            "ON CONFLICT(job_id) DO UPDATE SET outcome = excluded.outcome, note = excluded.note, recorded_at = excluded.recorded_at",
            (job_id, outcome, note.strip(), now),
        )
    return {"job_id": job_id, "outcome": outcome, "note": note.strip(), "recorded_at": now}


def mark_applied_by_hand(tracker: JobTracker, job_id: int, applied_on: str = "") -> dict[str, Any]:
    """Record that you applied to a job yourself (from its kit, or after checking the site).

    A job waiting for you ('manual' or 'failed') can be marked, and one that is new or ready ('found', 'queued',
    'review' or 'dry_run_ok') unless it may already have been sent. It becomes 'applied' from the given day (YYYY-MM-DD,
    default today), so it leaves the kit list and today's list, starts the no-response clock and counts
    like any other application for the company cooldown and the daily cap.
    """
    # Not at the top: both need the matcher, which needs this file.
    from jobpilot import approvals
    from jobpilot.engine import live_run_active

    now = datetime.now().astimezone()
    when = now
    if applied_on.strip():
        try:
            when = datetime.strptime(applied_on.strip(), "%Y-%m-%d").replace(hour=12).astimezone()
        except ValueError:
            raise ValueError(f"Date must look like 2026-12-20, not {applied_on!r}") from None
        if when.date() > now.date():
            raise ValueError(f"{applied_on.strip()} is in the future")
        when = min(when, now)
    applied_at = when.isoformat(timespec="seconds")
    # One step under the write lock that begin_submit takes too: either the engine has started to send
    # this job and nothing is changed here, or its yes is gone and the engine cannot start any more.
    with approvals._connect(tracker, write=True) as conn:
        job = approvals._job(conn, job_id)
        if job is None:
            raise ValueError(f"No tracked job with id {job_id}")
        waits = job["status"] in ("manual", "failed")
        if not waits and job["status"] not in (*approvals._READY, "found"):
            raise ValueError(f"Job #{job_id} is '{job['status']}'; only a job that is new, ready or waiting for you can be marked as applied by hand")
        # A run that was cut off after its Submit began leaves the job like this for ever; then you say what happened.
        if not waits and approvals._started_before(conn, job_id) and live_run_active(tracker.db_path):
            raise ValueError(f"Submit was already started for job #{job_id}, maybe just now. Look on the site first")
        if not waits and approvals._may_have_been_sent(job):
            raise ValueError(f"Job #{job_id} may already have been sent. Look on the site first")
        how = "Applied by hand from the kit" if waits and job.get("lane") in ("you_apply", "retry") else "Applied by hand"
        earlier = " ".join(str(job.get("notes") or "").split())[:160]
        notes = f"{how} (was: {earlier})" if earlier else how
        # maybe_sent stays for ever: a run that had this form open may save its own result over this
        # one later, and the job must not be sent even then.
        conn.execute(
            "UPDATE jobs SET status = 'applied', notes = ?, applied_at = ?, updated_at = ?, approved = 0, maybe_sent = 1 "
            "WHERE id = ?", (notes, applied_at, now.isoformat(timespec="seconds"), job_id),
        )
        conn.execute(
            "UPDATE daily_approvals SET state = 'dropped', approved_at = '' "
            "WHERE job_id = ? AND state IN ('shown', 'approved') AND submit_started_at = ''", (job_id,),
        )
    return {"job_id": job_id, "applied_at": applied_at, "notes": notes}


def applied_with_outcomes(tracker: JobTracker, no_response_days: int = 21, now: datetime | None = None) -> list[dict[str, Any]]:
    """Every applied job with its outcome: a recorded one, 'unverified' when nothing proves that it was sent,
    'no_response' once it is old enough, else 'pending'."""
    cutoff = (now or datetime.now().astimezone()) - timedelta(days=no_response_days)

    def silent_long_enough(stamp: Any) -> bool:
        try:
            when = datetime.fromisoformat(str(stamp))
        except ValueError:
            return False  # an unreadable date is never counted against a job
        return (when if when.tzinfo else when.astimezone()) <= cutoff

    with tracker._connect() as conn:
        join = "LEFT JOIN job_outcomes o ON o.job_id = j.id" if _has_table(conn) else ""
        cols = "o.outcome AS outcome, o.note AS outcome_note" if join else "NULL AS outcome, '' AS outcome_note"
        rows = conn.execute(
            f"SELECT j.id, j.status, j.notes, j.platform, j.title, j.company, j.score, COALESCE(j.applied_at, j.updated_at) AS applied_at, {cols} "
            f"FROM jobs j {join} WHERE j.status = 'applied' ORDER BY j.id"
        ).fetchall()
    out = []
    for row in rows:
        item = dict(row)
        if not item["outcome"] and is_unproven(item):
            item["outcome"] = "unverified"  # silence says nothing about a job that may never have arrived
        elif not item["outcome"]:
            item["outcome"] = "no_response" if silent_long_enough(item["applied_at"]) else "pending"
        out.append(item)
    return out


_POINTS_PER_RATE = 20  # a bucket 15 percentage points above the overall rate is worth +3


def _clamp(value: int, cap: int) -> int:
    return max(-cap, min(cap, value))


def learned_buckets(rows: list[dict[str, Any]], cfg: dict[str, Any]) -> dict[str, Any]:
    """Positive-outcome rate per platform and per title family, with the score step each one earns.

    A bucket earns a step only with `min_samples` resolved outcomes, and its rate is pulled
    toward the overall rate by the same number of imaginary average results, so a handful of
    replies cannot swing it. A bucket holding every result has nothing to be compared with.
    """
    resolved = [r for r in rows if r.get("outcome") and r["outcome"] not in ("pending", "unverified")]
    total = len(resolved)
    positive = sum(1 for r in resolved if r["outcome"] in POSITIVE_OUTCOMES)
    base = positive / total if total else 0.0
    learned: dict[str, Any] = {"resolved": total, "positive": positive, "base_rate": base, "buckets": {}}
    prior = cfg["min_samples"]
    if total < prior:
        return learned
    keys = (
        ("platform", lambda r: str(r.get("platform") or "").lower()),
        ("title", lambda r: title_family(str(r.get("title") or ""))),
    )
    for kind, key in keys:
        counts: dict[str, list[int]] = {}
        for r in resolved:
            tally = counts.setdefault(key(r), [0, 0])
            tally[0] += 1 if r["outcome"] in POSITIVE_OUTCOMES else 0
            tally[1] += 1
        for name, (pos, n) in counts.items():
            step = 0
            if prior <= n < total:
                shrunk = (pos + prior * base) / (n + prior)
                step = _clamp(round((shrunk - base) * _POINTS_PER_RATE), cfg["max_per_bucket"])
            learned["buckets"][(kind, name)] = {"positive": pos, "total": n, "step": step}
    return learned


def score_adjustment(job: dict[str, Any], rows: list[dict[str, Any]], cfg: dict[str, Any]) -> tuple[int, str]:
    """Points to add to a job's match score (never beyond +/- max_adjustment) and the reason in words."""
    learned = learned_buckets(rows, cfg)
    delta, parts = 0, []
    for kind, name in (
        ("platform", str(job.get("platform") or "").lower()),
        ("title", title_family(str(job.get("title") or ""))),
    ):
        bucket = learned["buckets"].get((kind, name))
        if bucket and bucket["step"]:
            delta += bucket["step"]
            parts.append(f"{name} {bucket['positive']}/{bucket['total']} positive vs {learned['base_rate']:.0%} overall")
    return _clamp(delta, cfg["max_adjustment"]), "; ".join(parts)


def outcomes_report(tracker: JobTracker, cfg: dict[str, Any], search: str = "", limit: int = 30) -> list[str]:
    """Lines for `python main.py outcomes`: counts, the adjustments in use, and jobs still without an outcome."""
    rows = applied_with_outcomes(tracker, no_response_days=cfg["no_response_days"])
    learned = learned_buckets(rows, cfg)
    counts: dict[str, int] = {}
    for r in rows:
        counts[r["outcome"]] = counts.get(r["outcome"], 0) + 1
    order = (*VALID_OUTCOMES, "no_response", "pending", "unverified")
    lines = [
        f"Applied jobs: {len(rows)} (" + ", ".join(f"{k}: {counts[k]}" for k in order if counts.get(k)) + ")",
        f"Resolved: {learned['resolved']}, positive: {learned['positive']} ({learned['base_rate']:.0%}). "
        f"No reply after {cfg['no_response_days']} days counts as no response, for confirmed applications only.",
    ]
    steps = sorted((kind, name, b) for (kind, name), b in learned["buckets"].items() if b["step"])
    if not cfg["enabled"]:
        lines.append("Outcome learning is switched off (matching.outcome_learning.enabled).")
    elif steps:
        lines.append(f"Score adjustments in use (at most {cfg['max_adjustment']:+d} or -{cfg['max_adjustment']} per job):")
        lines.extend(f"  {b['step']:+d}  {kind} {name}: {b['positive']}/{b['total']} positive" for kind, name, b in steps)
    else:
        lines.append(
            f"No score adjustments yet: a platform or title family needs {cfg['min_samples']} resolved "
            "applications and a rate that differs from the overall one."
        )
    needle = search.strip().lower()
    open_rows = [
        r for r in reversed(rows)
        if r["outcome"] in ("pending", "no_response", "unverified") and needle in f"{r['title']} {r['company']}".lower()
    ]
    lines.append(f"Without a recorded outcome: {len(open_rows)} (newest first, showing {min(limit, len(open_rows))})")
    for r in open_rows[:limit]:
        label = " ".join(f"{r['title']} - {r['company']}".split())
        silent = {
            "no_response": "  [counted as no response]", "unverified": "  [never confirmed, so not counted]"
        }.get(r["outcome"], "")
        lines.append(f"  #{r['id']} [{r['platform']}] {label} (applied {str(r['applied_at'] or '')[:10]}){silent}")
    return lines
