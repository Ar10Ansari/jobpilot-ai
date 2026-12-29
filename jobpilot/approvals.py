"""Your daily yes: which jobs may be sent today, and the last check before Submit.

An approval covers one job, one calendar day (this computer's time) and the exact CV, letter,
answers and profile it was given for. When any of them changes, or the day ends, there is no approval.

    python -m jobpilot.approvals today                    build or show today's list
    python -m jobpilot.approvals show <job_id>            one job in full
    python -m jobpilot.approvals remove <job_id> [...]    take jobs off today's list
    python -m jobpilot.approvals approve <job_id> [...]   or: approve --all-shown
    python -m jobpilot.approvals status                   per site: confirmed, unverified, left

Nothing in this file opens a website, starts a run or submits anything.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sqlite3
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any

from yaml import YAMLError

from jobpilot.ats_resume import verify_ats_pdf
from jobpilot.config import DEFAULT_PROJECT_ROOT, is_fill_me, load_answers, load_config, resolve_path
from jobpilot.document_checks import check_posting, fact_warnings
from jobpilot.forms import is_consent_box, is_placeholder_question, is_plain_consent
from jobpilot.matcher import cooldown_blocks
from jobpilot.resume_parser import extract_pdf_text, load_profile
from jobpilot.tracker import JobTracker, is_unconfirmed, is_unproven
from jobpilot.workflow import is_hard_blocked, keyword_scored, load_review_answers

# The most applications one site may get in a day. Config may lower it, never raise it.
MAX_PER_SITE = 10
# These stand in the place of a CV path when no file of ours goes out. Older lists hold
# "naukri-profile-cv" for every site; that reads as the profile of the job's own site.
_PROFILE_CV = "-profile-cv"  # after the site's name
NO_CV = "no-cv"
_STORED_CV = "stored-cv:"  # before the name of a file the site already had
# The only source answer_allowed accepts: a fact you confirmed, saved in your answers file.
SAVED = "saved"

LINKEDIN_NOTICE = (
    "Please note: LinkedIn's rules forbid automated applying. LinkedIn may limit or close an account that does it."
)

_SCHEMA = (
    """CREATE TABLE IF NOT EXISTS daily_approvals (
        day TEXT NOT NULL,
        job_id INTEGER NOT NULL,
        site TEXT NOT NULL,
        site_limit INTEGER NOT NULL,
        state TEXT NOT NULL,
        cv_path TEXT NOT NULL,
        answers_path TEXT NOT NULL,
        cv_hash TEXT NOT NULL,
        letter_hash TEXT NOT NULL,
        answers_hash TEXT NOT NULL,
        changed INTEGER NOT NULL DEFAULT 0,
        shown_at TEXT NOT NULL,
        approved_at TEXT NOT NULL DEFAULT '',
        submit_started_at TEXT NOT NULL DEFAULT '',
        profile_path TEXT NOT NULL DEFAULT '',
        profile_hash TEXT NOT NULL DEFAULT '',
        cv_source TEXT NOT NULL DEFAULT 'file',
        warnings TEXT NOT NULL DEFAULT '[]',
        location TEXT NOT NULL DEFAULT '',
        PRIMARY KEY (day, job_id)
    )""",
    """CREATE TABLE IF NOT EXISTS site_stops (
        day TEXT NOT NULL,
        site TEXT NOT NULL,
        reason TEXT NOT NULL,
        stopped_at TEXT NOT NULL,
        PRIMARY KEY (day, site)
    )""",
)
# Columns a list made by an earlier version may lack. Without its profile hash an old yes does not hold.
_ADDED = {
    "profile_path": "''", "profile_hash": "''", "cv_source": "'file'", "warnings": "'[]'", "location": "''",
}
_COVERED = {"cv_hash": "CV is", "letter_hash": "letter is", "answers_hash": "answers are", "profile_hash": "profile is"}
_READY = ("queued", "review", "dry_run_ok")

# Where a job is to be found. Every job is in exactly one of these places.
TODAY, NEEDS_YOU, WAITING, SENT, SKIPPED = "today's list", "needs you", "waiting for a run", "sent", "skipped"

_CLOSED_RE = re.compile(
    r"no longer (?:accepting|available)|not currently accepting|"
    r"\b(?:job|posting|position|listing|applications?)\b[^.|]{0,40}\b(?:closed|expired|removed)\b",
    re.I,
)
_ASSESSMENT_RE = re.compile(
    r"\bassessments?\b|\b(?:coding|aptitude|online|skills?) (?:test|challenge)\b|hackerrank|codility|take[- ]home", re.I
)
# After you answered a question the notes only tell what an earlier try met.
_ANSWERED_RE = re.compile(r"^\s*(?:auto-requeued:|answered ')", re.I)
# The form's own words inside a note. They say nothing about the job.
_QUESTION_TEXT_RE = re.compile(r"\(question: (['\"]).*?\1\)|needs your yes first:.*", re.I | re.S)
_LOGIN_RE = re.compile(r"\b(?:sign|log)[\s-]?in\b|\blogin\b|account creation", re.I)
# Binding promises, declarations and permission to work: a saved "yes" is not enough for these.
_LEGAL_RE = re.compile(
    r"\b(?:legal\w*|law\w*|agree\w*|bond|terms|polic(?:y|ies)|consent\w*|certify|declar\w*|attest\w*|acknowledg\w*|"
    r"confirm\s+that|authori[sz]\w*|visa|sponsor\w*|citizen\w*|right\s+to\s+work|criminal|convict\w*|felony|"
    r"background\s+(?:check|verification|screening)|drug|non[\s-]?(?:compete|disclosure)|nda|arbitration|waiv\w*|"
    r"signature|lock[\s-]*in|commit\w*|penalty|privacy|gdpr|data\s+(?:processing|protection)|"
    r"personal\s+(?:data|information))\b",
    re.I,
)


# --- Small helpers ---


def _local(now: datetime | None) -> datetime:
    """`now` in this computer's time; a time without a zone is taken as local already."""
    return (now or datetime.now()).astimezone()


def _day(now: datetime | None) -> str:
    return _local(now).date().isoformat()


def _stamp(now: datetime | None) -> str:
    return _local(now).isoformat(timespec="seconds")


def _line(text: object, limit: int = 160) -> str:
    """Job text on one clean line, so that a posting cannot add lines of its own to the list."""
    clean = " ".join("".join(c if c.isprintable() else " " for c in str(text or "")).split())
    if len(clean) <= limit:
        return clean
    cut = clean[: limit - 3]
    return (cut if clean[limit - 3] == " " else cut.rpartition(" ")[0] or cut).rstrip() + "..."


def _db_path(db: Any) -> Path:
    return Path(getattr(db, "db_path", db))


@contextmanager
def _connect(db: Any, write: bool = False) -> Iterator[sqlite3.Connection]:
    """Reading opens the file read-only. Writing takes the write lock at once, so two processes take turns."""
    uri = f"{_db_path(db).resolve().as_uri()}?mode={'rw' if write else 'ro'}"
    conn = sqlite3.connect(uri, uri=True, timeout=30.0, isolation_level=None)
    conn.row_factory = sqlite3.Row
    try:
        if write:
            conn.execute("BEGIN IMMEDIATE")
            for ddl in _SCHEMA:
                conn.execute(ddl)
            there = {row["name"] for row in conn.execute("PRAGMA table_info(daily_approvals)")}
            for col, default in _ADDED.items():
                if col not in there:
                    conn.execute(f"ALTER TABLE daily_approvals ADD COLUMN {col} TEXT NOT NULL DEFAULT {default}")
        yield conn
        if write:
            conn.execute("COMMIT")
    except BaseException:
        if conn.in_transaction:
            conn.execute("ROLLBACK")
        raise
    finally:
        conn.close()


class _ReadTracker(JobTracker):
    """The tracker's own look-ups on a read-only connection: no table is made and no file is moved."""

    def __init__(self, db: Any) -> None:
        self.db_path = _db_path(db)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        with _connect(self.db_path) as conn:
            yield conn


def _rows(conn: sqlite3.Connection, table: str, where: str, params: tuple[Any, ...]) -> list[dict[str, Any]]:
    """Rows of one of our own tables; none when no write command has made the table yet."""
    if conn.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (table,)).fetchone() is None:
        return []
    return [dict(r) for r in conn.execute(f"SELECT * FROM {table} WHERE {where}", params)]


def _job(conn: sqlite3.Connection, job_id: Any) -> dict[str, Any] | None:
    row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
    return dict(row) if row is not None else None


# --- Limits, stops and what was sent today ---


def _site_cfg(config: dict[str, Any], site: str) -> dict[str, Any]:
    cfg = (config.get("platforms") or {}).get(site)
    return cfg if isinstance(cfg, dict) else {}


def site_limit(config: dict[str, Any] | None, site: str) -> int:
    """Today's maximum for a site: 10, or less when config says so. An unreadable setting allows nothing."""
    value = _site_cfg(config or {}, site).get("daily_cap", MAX_PER_SITE)
    try:
        return min(MAX_PER_SITE, max(0, int(value)))
    except (TypeError, ValueError):
        return 0


def switched_off(config: dict[str, Any], site: str) -> bool:
    """A site with enabled: false in config.yaml is never searched, requeued or sent to."""
    return not _site_cfg(config, site).get("enabled", True)


def _may_have_been_sent(job: dict[str, Any]) -> bool:
    """Submit was clicked at some time and the site never confirmed it."""
    if job["status"] == "applied":
        return is_unproven(job)
    # resume_sent is only ever saved for an application that went, or may have gone, out.
    marked = job.get("maybe_sent") or job.get("resume_sent")
    return bool(marked) or any(is_unconfirmed(job.get(k)) for k in ("notes", "first_failure"))


def _sent_today(conn: sqlite3.Connection, site: str, day: str) -> dict[int, bool]:
    """job id -> did the site confirm it, for everything that used up one of today's places."""
    sent: dict[int, bool] = {}
    for row in conn.execute(
        "SELECT * FROM jobs WHERE platform = ? AND ((status = 'applied' AND COALESCE(applied_at, updated_at) LIKE ?) "
        "OR (status IN ('manual', 'failed') AND updated_at LIKE ?))",
        (site, f"{day}%", f"{day}%"),
    ):
        job = dict(row)
        if job["status"] == "applied":
            sent[job["id"]] = not _may_have_been_sent(job)
        elif is_unconfirmed(job["notes"]):
            sent[job["id"]] = False
    # Submit was started and no result was saved, for example because the program was killed.
    for item in _rows(conn, "daily_approvals", "day = ? AND site = ? AND submit_started_at != ''", (day, site)):
        sent.setdefault(item["job_id"], False)
    return sent


def usage_today(
    db: Any, site: str, now: datetime | None = None, config: dict[str, Any] | None = None
) -> dict[str, int]:
    """Today's applications on a site: confirmed, unverified, and how many places are left.

    A job sent through a company website counts for the site it was found on. Without config the
    places left are counted from 10.
    """
    site = site.lower()
    with _connect(db) as conn:
        sent = _sent_today(conn, site, _day(now))
    confirmed = sum(sent.values())
    left = max(0, site_limit(config, site) - len(sent))
    return {"confirmed": confirmed, "unverified": len(sent) - confirmed, "left": left}


def stop_site(db: Any, site: str, reason: str, now: datetime | None = None) -> None:
    """Stop a site until the day ends, after a block, a security check or a limit warning."""
    with _connect(db, write=True) as conn:
        conn.execute(
            "INSERT OR IGNORE INTO site_stops (day, site, reason, stopped_at) VALUES (?, ?, ?, ?)",
            (_day(now), site.lower(), _line(reason) or "no reason given", _stamp(now)),
        )


def _stop_reason(conn: sqlite3.Connection, site: str, day: str) -> str:
    stops = _rows(conn, "site_stops", "day = ? AND site = ?", (day, site))
    return stops[0]["reason"] if stops else ""


def site_stopped(db: Any, site: str, now: datetime | None = None) -> str:
    """Why this site is stopped for today, or "" when it is not."""
    with _connect(db) as conn:
        return _stop_reason(conn, site.lower(), _day(now))


# --- What would be sent ---


def is_naukri_quick(job: dict[str, Any]) -> bool:
    """Naukri's own Apply button, which sends the CV on your Naukri profile."""
    return job.get("platform") == "naukri" and job.get("apply_type") != "external"


_APPLY_TYPE_UNKNOWN = (
    "Apply type not checked yet: the job page was not opened. If it says 'apply on company website', "
    "the profile CV is not sent and this yes does not cover it."
)


def cv_note(job: dict[str, Any]) -> str:
    """What the list cannot know yet about the CV, or ""."""
    return _APPLY_TYPE_UNKNOWN if is_naukri_quick(job) and not job.get("apply_type") else ""


def cv_choice(sent: Any) -> str:
    """What an adapter says about the CV of a form (job["_cv_sent"]), as it is kept in job["site_cv"].

    "" our own file, "site_profile", "none", "stored:<name>", or "unknown", which can never be approved.
    """
    kind, name = (sent.get("kind"), _line(sent.get("name"))) if isinstance(sent, dict) else (None, "")
    if kind == "stored":
        return f"stored:{name}" if name else "unknown"
    return {"uploaded": "", "site_profile": "site_profile", "none": "none"}.get(str(kind), "unknown")


def site_name(site: str) -> str:
    return "LinkedIn" if site.lower() == "linkedin" else site.capitalize()


def site_cv(job: dict[str, Any]) -> str:
    """What stands for the CV of a job whose form takes no file of ours, or "" when our file goes out."""
    choice = "site_profile" if is_naukri_quick(job) else str(job.get("site_cv") or "")
    if choice == "site_profile":
        return f"{job.get('platform')}{_PROFILE_CV}"
    if choice.startswith("stored:"):
        return _STORED_CV + choice.removeprefix("stored:")
    return NO_CV if choice == "none" else ""


def is_site_cv(cv: Any) -> bool:
    """Not a file of ours, but what site_cv() put in its place."""
    return isinstance(cv, str) and (cv == NO_CV or cv.endswith(_PROFILE_CV) or cv.startswith(_STORED_CV))


def _site_cv_text(cv: str, site: str) -> str:
    """In words, what the form does instead of taking our file."""
    name = site_name(site)
    if cv == NO_CV:
        return "this form takes no CV"
    if cv.startswith(_STORED_CV):
        return f"{name} uses the stored CV {cv.removeprefix(_STORED_CV)}"
    return f"{name} uses the CV on your {name} profile"


def _root(config: dict[str, Any]) -> Path:
    return Path(config.get("_project_root") or DEFAULT_PROJECT_ROOT)


def _answers_path(config: dict[str, Any]) -> Path:
    return resolve_path((config.get("candidate") or {}).get("answers_path", "data/answers.yaml"), _root(config))


def _profile_path(config: dict[str, Any]) -> Path:
    return resolve_path((config.get("candidate") or {}).get("profile_path", "data/profile.json"), _root(config))


def _profile_now(path: str | Path) -> dict[str, Any]:
    try:
        return load_profile(path) if path else {}
    except (OSError, ValueError):
        return {}


def job_files(job: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    """The CV and letter saved for a job, as they are now: {"cv": path or site_cv(job), "letter": text}."""
    letter = str(job.get("cover_note") or "")
    if site_cv(job):
        return {"cv": site_cv(job), "letter": letter}
    root = _root(config)
    tailored = root / "data" / "resumes" / f"cv_job_{job['id']}.pdf"
    if tailored.exists():
        try:
            # A CV that failed its check stays on disk, so its existence alone proves nothing.
            if verify_ats_pdf(tailored)[0]:
                return {"cv": tailored, "letter": letter}
        except Exception:
            pass  # an unreadable PDF: the general CV is used, and the list says so
    base = resolve_path((config.get("candidate") or {}).get("resume_path", "data/resume.pdf"), root)
    return {"cv": base, "letter": letter}


def job_answers(
    job: dict[str, Any], saved: dict[str, Any], profile: dict[str, Any] | None = None
) -> dict[str, Any]:
    """What fills the form: your saved answers, those written for this job alone, and your profile."""
    return {"saved": saved, "job": load_review_answers(job), "profile": profile or {}}


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _data_hash(data: Any) -> str:
    return _sha(json.dumps(data, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8"))


def _cv_hash(cv: Any) -> str:
    """"" when there is no such file."""
    if is_site_cv(cv):
        return cv
    try:
        return _sha(Path(cv).read_bytes()) if cv else ""
    except OSError:
        return ""


def _hashes(files: dict[str, Any], answers: dict[str, Any]) -> dict[str, str]:
    letter = files.get("letter") or ""
    text = letter.read_text(encoding="utf-8") if isinstance(letter, Path) else str(letter)
    given = {k: v for k, v in answers.items() if k != "profile"}
    return {
        "cv_hash": _cv_hash(files.get("cv")),
        "letter_hash": _sha(text.encode("utf-8")),
        "answers_hash": _data_hash(given),
        "profile_hash": _data_hash(answers.get("profile") or {}),
    }


def _hashes_now(item: dict[str, Any], job: dict[str, Any], read: dict[str, Any] | None = None) -> dict[str, str]:
    """The hashes of a listed job as its files and answers are at this moment; {} when they cannot be read.

    read: files already read for another job on the same list.
    """
    read = {} if read is None else read
    answers_path, profile_path = item["answers_path"], item.get("profile_path") or ""
    # Which CV the form takes may have come out after the list was made.
    cv = "" if is_site_cv(item["cv_path"]) else item["cv_path"]
    try:
        if ("answers", answers_path) not in read:
            read["answers", answers_path] = load_answers(answers_path)
        if ("profile", profile_path) not in read:
            read["profile", profile_path] = _profile_now(profile_path)
        answers = job_answers(job, read["answers", answers_path], read["profile", profile_path])
        return _hashes({"cv": site_cv(job) or cv, "letter": job["cover_note"]}, answers)
    except (OSError, ValueError, YAMLError):
        return {}


def _not_as_approved(item: dict[str, Any], job: dict[str, Any], hashes: dict[str, str]) -> list[str]:
    """What is another one now than on the list. The one rule for every place that asks this."""
    out = [f"The {what} not what you approved." for k, what in _COVERED.items() if not hashes.get(k) or hashes[k] != item.get(k)]
    if str(job["location"] or "") != (item.get("location") or ""):
        out.append("The location is not what you approved.")
    return out


def _warnings(job: dict[str, Any], files: dict[str, Any], profile: dict[str, Any]) -> list[str]:
    """What you should look at before a yes: claims your facts do not contain, and odd things in the job post."""
    try:
        texts = {"Letter": files["letter"]}
        if Path(files["cv"]).stem.startswith("cv_job_"):
            texts["CV"] = extract_pdf_text(files["cv"])
        found = fact_warnings(texts, profile, job["company"])
    except Exception as exc:
        found = [f"The letter and CV could not be compared with your facts ({type(exc).__name__})."]
    if is_site_cv(files["cv"]) and not is_naukri_quick(job):
        text = _site_cv_text(files["cv"], job["platform"])
        found.insert(0, f"{text[0].upper()}{text[1:]}. Your yes means that you accept this.")
    return found + list(check_posting(str(job["description"] or ""))[1])


# --- Which jobs may be on the list ---


def _not_ready(job: dict[str, Any]) -> str:
    """Why a job cannot be sent whatever you approve, judged on what is saved about it, or ""."""
    notes = str(job["notes"] or "")
    if _may_have_been_sent(job):
        return "An earlier application may already have gone through. Please check the site or your email."
    if job["status"] == "applied":
        return "You already applied to this job."
    notes = "" if _ANSWERED_RE.match(notes) else _QUESTION_TEXT_RE.sub(" ", notes)
    if _CLOSED_RE.search(notes):
        return "The job is closed."
    notes = notes.split("| was:", 1)[0]  # what an earlier try met is no barrier now
    if "captcha" in notes.lower() or "anti-bot" in notes.lower():
        return "The site asks for a CAPTCHA, which only you may do."
    if _ASSESSMENT_RE.search(notes):
        return "The job asks for an assessment, which only you may do."
    if is_hard_blocked(notes) or _LOGIN_RE.search(notes):
        return "The site asks you to sign in or needs your help."
    if str(job.get("missing_question") or "").strip():
        return "A question on the form still needs your answer."
    if job["status"] not in _READY:
        return f"The job is not ready to send (its status is '{job['status']}')."
    return ""


def _started_before(conn: sqlite3.Connection, job_id: int) -> bool:
    return bool(_rows(conn, "daily_approvals", "job_id = ? AND submit_started_at != ''", (job_id,)))


def _sent_elsewhere(conn: sqlite3.Connection, job: dict[str, Any]) -> bool:
    """The same job, found on another site, was already applied to."""
    signature = str(job.get("dedup_signature") or "")
    if not signature:
        return False
    twins = conn.execute("SELECT * FROM jobs WHERE dedup_signature = ? AND id != ?", (signature, job["id"]))
    return any(
        t["status"] == "applied" or _may_have_been_sent(dict(t)) or _started_before(conn, t["id"]) for t in twins
    )


def _own_block(conn: sqlite3.Connection, job: dict[str, Any]) -> str:
    """A reason in the job itself that only you can clear, or ""."""
    if job["status"] == "found":
        return _not_ready(job) if _may_have_been_sent(job) else ""
    reason = _not_ready(job)
    if not reason and _started_before(conn, job["id"]):
        return "Submit was already started for this job and no result was saved. Please check the site."
    return reason


def _history_block(conn: sqlite3.Connection, job: dict[str, Any]) -> str:
    reason = _own_block(conn, job)
    if reason or job["status"] == "found":
        return reason or _not_ready(job)
    if _sent_elsewhere(conn, job):
        return "You already applied to the same job on another site."
    return ""


def _unprepared(job: dict[str, Any]) -> str:
    """What a run still has to do before you can say yes to this job, or ""."""
    if not is_naukri_quick(job) and not str(job.get("cover_note") or "").strip():
        return "Its letter is not written yet. A run writes it: python main.py run"
    if keyword_scored(job.get("match_reason")):
        return "Its score only counts keywords. The next run has the AI scorer check it first."
    return ""


def _sort_jobs(
    db: Any, config: dict[str, Any], day: str, prepared: bool = True
) -> tuple[list[dict[str, Any]], dict[int, tuple[str, str]]]:
    """The jobs today's list may hold, best first, and (place, reason) for each other job that waits.

    With prepared=False a job counts although its letter or its real score is still missing.
    """
    threshold = int((config.get("matching") or {}).get("min_match_score", 65))
    tracker = _ReadTracker(db)
    picked: list[dict[str, Any]] = []
    held: dict[int, tuple[str, str]] = {}
    signatures: set[str] = set()
    with _connect(db) as conn:
        marks = ", ".join("?" for _ in _READY)
        rows = conn.execute(f"SELECT * FROM jobs WHERE status IN ('found', {marks}) ORDER BY score DESC, id", _READY)
        jobs = [dict(r) for r in rows]
        states = {i["job_id"]: i["state"] for i in _rows(conn, "daily_approvals", "day = ?", (day,))}
        # What you approved keeps its place when a better job turns up later in the day.
        jobs.sort(key=lambda j: states.get(j["id"]) != "approved")
        sites = {j["platform"] for j in jobs}
        left = {site: site_limit(config, site) - len(_sent_today(conn, site, day)) for site in sites}
        stopped = {site: _stop_reason(conn, site, day) for site in sites}

        def waits(job: dict[str, Any]) -> str:
            site, score = job["platform"], job["score"]
            if switched_off(config, site):
                return f"{site} is switched off in config.yaml."
            if job["status"] == "found":
                if site in (config.get("platforms") or {}):
                    return "It has no score yet. The next run scores it."
                return "No daily run visits its site. Score and prepare it with: python main.py apply-url LINK --live"
            if score is None:
                return "It has no score. Give it one with: python main.py apply-url LINK --live"
            if score < threshold:
                return f"Its score {score} is under your minimum of {threshold}."
            if _sent_elsewhere(conn, job):
                return "You already applied to the same job on another site."
            if states.get(job["id"]) == "removed":
                return "You took it off today's list. It can be listed again tomorrow."
            if stopped[site]:
                return f"{site} is stopped for today: {stopped[site]}"
            rule = cooldown_blocks(tracker, job["title"], job["company"], config)
            if rule:
                return f"{rule}."
            if prepared and (missing := _unprepared(job)):
                return missing
            if job["dedup_signature"] and job["dedup_signature"] in signatures:
                return "The same job from another site is already on the list."
            if left[site] <= 0:
                return f"{site} has no more places today (the limit is {site_limit(config, site)})."
            return ""

        for job in jobs:
            barrier = _own_block(conn, job)
            reason = barrier or waits(job)
            if reason:
                held[job["id"]] = (NEEDS_YOU if barrier else WAITING, reason)
                continue
            picked.append(job)
            signatures.add(job["dedup_signature"])
            left[job["platform"]] -= 1
    return sorted(picked, key=lambda j: (-j["score"], j["id"])), held


def places(db: Any, config: dict[str, Any], now: datetime | None = None) -> dict[int, tuple[str, str]]:
    """Every saved job with the one place where you find it, and why it is there."""
    listed = {i["job_id"]: i["state"] for i in todays_list(db, now)}
    _, held = _sort_jobs(db, config, _day(now))
    out = {}
    with _connect(db) as conn:
        for row in conn.execute("SELECT * FROM jobs ORDER BY id"):
            job, status = dict(row), row["status"]
            if status == "applied":
                out[job["id"]] = (SENT, "not confirmed by the site" if is_unproven(job) else "confirmed")
            elif status == "skipped":
                out[job["id"]] = (SKIPPED, job["notes"] or job["skip_category"] or "no reason was saved")
            elif status in ("manual", "failed"):
                out[job["id"]] = (NEEDS_YOU, job["missing_question"] or job["notes"] or "no reason was saved")
            elif job["id"] in listed:
                out[job["id"]] = (TODAY, "approved" if listed[job["id"]] == "approved" else "waits for your yes")
            else:
                out[job["id"]] = held.get(job["id"], (WAITING, "It is ready for a list. Make it: python main.py today"))
    return out


def held_back(db: Any, config: dict[str, Any], now: datetime | None = None) -> dict[int, tuple[str, str]]:
    """Jobs found or prepared that are not on today's list, each with its place and the reason."""
    with _connect(db) as conn:
        done = "('applied', 'skipped', 'manual', 'failed')"
        settled = {r["id"] for r in conn.execute(f"SELECT id FROM jobs WHERE status IN {done}")}
    found = places(db, config, now)
    return {i: where for i, where in found.items() if i not in settled and where[0] != TODAY}


def why_not_listed(db: Any, config: dict[str, Any], job_id: int, now: datetime | None = None) -> str:
    """Why this job cannot be on today's list, or "" when it is there or may be."""
    return _sort_jobs(db, config, _day(now))[1].get(job_id, ("", ""))[1]


# --- The daily list ---


def _save_item(conn: sqlite3.Connection, day: str, item: dict[str, Any], now: datetime | None) -> None:
    """List a job. A yes given earlier today stays only when what it covers is the same, without a new warning."""
    old = _rows(conn, "daily_approvals", "day = ? AND job_id = ?", (day, item["job_id"]))
    if old:
        if old[0]["state"] == "removed" or old[0]["submit_started_at"]:
            return  # removed or started by another process a moment ago
        same = all(old[0][k] == item[k] for k in (*_COVERED, "location"))
        same = same and set(json.loads(item["warnings"])) <= set(json.loads(old[0]["warnings"]))
        if same and old[0]["state"] != "dropped" and old[0]["site_limit"] == item["site_limit"]:
            return
        if same and old[0]["state"] == "approved":
            conn.execute(
                "UPDATE daily_approvals SET site_limit = ? WHERE day = ? AND job_id = ?",
                (item["site_limit"], day, item["job_id"]),
            )
            return
        item = {**item, "changed": int(not same or old[0]["changed"])}
    row = {"changed": 0, **item, "day": day, "state": "shown", "shown_at": _stamp(now), "approved_at": ""}
    conn.execute(
        f"INSERT OR REPLACE INTO daily_approvals ({', '.join(row)}) VALUES ({', '.join('?' for _ in row)})",
        tuple(row.values()),
    )


def propose(db: Any, config: dict[str, Any], now: datetime | None = None) -> list[dict[str, Any]]:
    """Build or refresh today's list and return it, best first. Whoever calls this must show it to you.

    It may be called again at any time: jobs you removed stay away for the day, and a job whose CV,
    letter or answers changed is listed again without its approval.
    """
    day, answers_path, profile_path = _day(now), _answers_path(config), _profile_path(config)
    saved, profile = load_answers(answers_path), _profile_now(profile_path)
    items = []
    for job in _sort_jobs(db, config, day)[0]:
        files = job_files(job, config)
        hashes = _hashes(files, job_answers(job, saved, profile))
        if not hashes["cv_hash"]:
            continue  # no CV to send
        items.append(
            {
                "job_id": job["id"], "site": job["platform"], "site_limit": site_limit(config, job["platform"]),
                "cv_path": str(files["cv"]), "answers_path": str(answers_path), **hashes,
                "profile_path": str(profile_path), "location": str(job["location"] or ""),
                "cv_source": "site_profile" if is_naukri_quick(job) else (job["site_cv"] or "file").split(":")[0],
                "warnings": json.dumps(_warnings(job, files, profile), ensure_ascii=False),
            }
        )
    with _connect(db, write=True) as conn:
        for item in items:
            _save_item(conn, day, item, now)
        keep = {i["job_id"] for i in items}
        for old in _rows(conn, "daily_approvals", "day = ? AND state IN ('shown', 'approved')", (day,)):
            if old["job_id"] not in keep and not old["submit_started_at"]:
                conn.execute(
                    "UPDATE daily_approvals SET state = 'dropped', approved_at = '' WHERE day = ? AND job_id = ?",
                    (day, old["job_id"]),
                )
    return todays_list(db, now)


def _cv_text(cv_path: str, site: str) -> str:
    if cv_path.endswith(_PROFILE_CV):
        return f"CV sent: the one on your {site_name(site)} profile"
    if is_site_cv(cv_path):
        return f"CV: {_site_cv_text(cv_path, site)}"
    path = Path(cv_path)
    kind = "written for this job" if path.stem.startswith("cv_job_") else "your general CV"
    return f"CV: {kind} ({path})"


def _view(item: dict[str, Any], job: dict[str, Any], read: dict[str, Any] | None = None) -> dict[str, Any]:
    """Everything a page has to show of a listed job, with the fingerprint of exactly that.

    stale: something changed after the list was made, so a yes is refused until it is made again.
    """
    shown = {
        "job_id": job["id"], "site": item["site"], "title": job["title"], "company": job["company"],
        "location": job["location"], "url": job["url"], "cv": _cv_text(item["cv_path"], item["site"]),
        "cv_path": item["cv_path"], "cv_source": item.get("cv_source") or "file", "letter": job["cover_note"],
        "answers": [{"question": q, "answer": a} for q, a in load_review_answers(job).items()],
        "warnings": json.loads(item.get("warnings") or "[]"),
    }
    hashes = _hashes_now(item, job, read)
    return {
        **shown, "score": job["score"], "state": item["state"], "changed": bool(item["changed"]),
        "cv_note": cv_note(job),  # outside the fingerprint: a yes covers what it covered before
        "stale": bool(_not_as_approved(item, job, hashes)), "fingerprint": _data_hash([item["day"], shown, hashes]),
    }


def todays_list(db: Any, now: datetime | None = None) -> list[dict[str, Any]]:
    """Today's list as it was last built, best first. Changes nothing.

    The command line and the dashboard both show these items, and nothing else, and hand the
    fingerprint back to approve(). A job that can no longer be sent today is left out.
    """
    out, day, read = [], _day(now), {}
    with _connect(db) as conn:
        listed = "day = ? AND state IN ('shown', 'approved') AND submit_started_at = ''"
        for item in _rows(conn, "daily_approvals", listed, (day,)):
            job = _job(conn, item["job_id"])
            if job is None or job["status"] not in _READY or _may_have_been_sent(job):
                continue
            if not _stop_reason(conn, item["site"], day):
                out.append(_view(item, job, read))
    out.sort(key=lambda i: (-(i["score"] or 0), i["job_id"]))
    return [{"number": n, **item} for n, item in enumerate(out, 1)]


def end_outdated_yes(db: Any, config: dict[str, Any], job_id: int, now: datetime | None = None) -> bool:
    """Ask for a new yes when a job is not what today's yes was for, so that no page still calls it approved."""
    with _connect(db) as conn:
        job = _job(conn, job_id)
        items = _rows(conn, "daily_approvals", "day = ? AND job_id = ? AND state = 'approved'", (_day(now), job_id))
    if job is None or not items:
        return False
    answers = job_answers(job, load_answers(_answers_path(config)), _profile_now(_profile_path(config)))
    if not _not_as_approved(items[0], job, _hashes(job_files(job, config), answers)):
        return False
    with _connect(db, write=True) as conn:
        cur = conn.execute(
            "UPDATE daily_approvals SET state = 'shown', approved_at = '', changed = 1 WHERE day = ? AND job_id = ? "
            "AND state = 'approved' AND approved_at = ? AND submit_started_at = ''",
            (_day(now), job_id, items[0]["approved_at"]),
        )
        return bool(cur.rowcount)


def cancel_today(db: Any, now: datetime | None = None) -> int:
    """End every yes of today that was not used yet; returns how many. The list has to be made again."""
    with _connect(db, write=True) as conn:
        return conn.execute(
            "UPDATE daily_approvals SET state = 'dropped', approved_at = '' "
            "WHERE day = ? AND state = 'approved' AND submit_started_at = ''", (_day(now),),
        ).rowcount


def profile_changed(db: Any, now: datetime | None = None) -> bool:
    """Is your profile another one than when you said yes today?"""
    with _connect(db) as conn:
        items = _rows(
            conn, "daily_approvals", "day = ? AND state = 'approved' AND submit_started_at = ''", (_day(now),)
        )
    current = {path: _data_hash(_profile_now(path)) for path in {i.get("profile_path") or "" for i in items}}
    return any(i.get("profile_hash") != current[i.get("profile_path") or ""] for i in items)


def remove(db: Any, job_ids: list[int], now: datetime | None = None) -> list[int]:
    """Take jobs off today's list, approved or not; returns those taken off."""
    done = []
    with _connect(db, write=True) as conn:
        for job_id in job_ids:
            cur = conn.execute(
                "UPDATE daily_approvals SET state = 'removed', approved_at = '' WHERE day = ? AND job_id = ? "
                "AND state IN ('shown', 'approved') AND submit_started_at = ''",
                (_day(now), job_id),
            )
            done += [job_id] if cur.rowcount else []
    return done


def _why_not_approved(conn: sqlite3.Connection, job_id: int, day: str) -> str:
    items = _rows(conn, "daily_approvals", "day = ? AND job_id = ?", (day, job_id))
    if not items or items[0]["state"] not in ("shown", "approved"):
        return "It is not on today's list."
    item, job = items[0], _job(conn, job_id)
    if job is None:
        return "The job is not saved any more."
    reason = _history_block(conn, job) or _unprepared(job)
    if reason:
        return reason
    if _stop_reason(conn, item["site"], day):
        return f"{item['site']} is stopped for today."
    if _not_as_approved(item, job, _hashes_now(item, job)):
        return "Its CV, letter, answers, location or your profile changed after you saw the list. Please look at the list again."
    waiting = _rows(conn, "daily_approvals", "day = ? AND site = ? AND state = 'approved'", (day, item["site"]))
    taken = set(_sent_today(conn, item["site"], day)) | {w["job_id"] for w in waiting if w["job_id"] != job_id}
    if len(taken) >= item["site_limit"]:
        return f"{item['site']} has no places left today (the limit is {item['site_limit']})."
    return ""


def approve(
    db: Any, job_ids: list[int], now: datetime | None = None, all_shown: bool = False,
    seen: dict[int, str] | None = None,
) -> dict[str, Any]:
    """Record your yes for these jobs, for today only. It starts nothing.

    all_shown: the jobs were not named one by one. Then those with warnings are refused.
    seen: the fingerprint of each job as the page showed it. A job that is another one now is refused.

    Returns {"approved": [ids], "refused": {id: reason}}.
    """
    approved: list[int] = []
    refused: dict[int, str] = {}
    with _connect(db, write=True) as conn:
        for job_id in dict.fromkeys(job_ids):
            reason = _why_not_approved(conn, job_id, _day(now))
            if not reason:
                item = _rows(conn, "daily_approvals", "day = ? AND job_id = ?", (_day(now), job_id))[0]
                if seen is not None and _view(item, _job(conn, job_id) or {})["fingerprint"] != seen.get(job_id):
                    reason = "It changed after you opened the list. Please look at it again."
                elif all_shown and item["state"] == "shown" and json.loads(item["warnings"]):
                    reason = f"It has warnings. Read them, then approve it by its number: {job_id}"
            if reason:
                refused[job_id] = reason
                continue
            conn.execute(
                "UPDATE daily_approvals SET state = 'approved', approved_at = ? "
                "WHERE day = ? AND job_id = ? AND state = 'shown'",
                (_stamp(now), _day(now), job_id),
            )
            approved.append(job_id)
    return {"approved": approved, "refused": refused}


def approved_today(db: Any, site: str | None = None, now: datetime | None = None) -> list[int]:
    """Jobs with today's yes that were not sent yet, best first. A live run may touch no others."""
    items = todays_list(db, now)
    return [i["job_id"] for i in items if i["state"] == "approved" and site in (None, i["site"])]


def listed_today(db: Any, job_id: int, now: datetime | None = None) -> str:
    """"approved", "shown", or "" when the job is not on today's list."""
    with _connect(db) as conn:
        items = _rows(conn, "daily_approvals", "day = ? AND job_id = ?", (_day(now), job_id))
    return items[0]["state"] if items and items[0]["state"] in ("shown", "approved") else ""


def may_be_listed(db: Any, config: dict[str, Any], job_id: int, now: datetime | None = None) -> bool:
    """Would today's list hold this job? Others need no letter or CV yet."""
    return any(job["id"] == job_id for job in _sort_jobs(db, config, _day(now), prepared=False)[0])


# --- The last check, right before Submit ---


def last_check(
    db: Any, job: dict[str, Any], files: dict[str, Any], answers: dict[str, Any], config: dict[str, Any],
    now: datetime | None = None,
) -> list[str]:
    """Plain reasons why this job may not be submitted now; an empty list means it may.

    files: what is about to be sent, {"cv": path or site_cv(job), "letter": text}.
    answers: what is about to be used, as job_answers() builds it.
    """
    day = _day(now)
    with _connect(db) as conn:
        row = _job(conn, job.get("id"))
        if row is None:
            return ["The job is not in the job list."]
        site = row["platform"]
        items = _rows(conn, "daily_approvals", "job_id = ? AND state = 'approved' ORDER BY day DESC", (row["id"],))
        blocked, stopped = _history_block(conn, row) or _unprepared(row), _stop_reason(conn, site, day)
        used = len(_sent_today(conn, site, day))
    reasons = [blocked] if blocked else []
    today = [i for i in items if i["day"] == day]
    if today:
        reasons += _not_as_approved(today[0], row, _hashes(files, answers))
    elif items:
        reasons.append(f"Your approval was for {items[0]['day']} and has ended.")
    else:
        reasons.append("You have not approved this job today.")
    if stopped:
        reasons.append(f"{site} is stopped for today: {stopped}")
    if switched_off(config, site):
        reasons.append(f"{site} is switched off in config.yaml.")
    limit = site_limit(config, site)
    if used >= limit:
        reasons.append(f"{site} reached today's limit: {used} of {limit}, counting unverified ones.")
    company_rule = cooldown_blocks(_ReadTracker(db), row["title"], row["company"], config)
    return reasons + ([f"{company_rule}."] if company_rule else [])


def begin_submit(
    db: Any, job: dict[str, Any], files: dict[str, Any], answers: dict[str, Any], config: dict[str, Any],
    now: datetime | None = None,
) -> list[str]:
    """last_check, and when it passes the approval is used up: one yes is one Submit.

    From here on the job counts as unverified until a result is saved, so a program that dies
    right after the click neither forgets the application nor sends it again.
    """
    reasons = last_check(db, job, files, answers, config, now)
    if reasons:
        return reasons
    day = _day(now)
    with _connect(db, write=True) as conn:
        # Looked at again under the write lock: another process may have taken the last place just now.
        items = _rows(
            conn, "daily_approvals", "day = ? AND job_id = ? AND state = 'approved' AND submit_started_at = ''",
            (day, job["id"]),
        )
        if not items:
            return ["Another process has just started or removed this job."]
        if len(_sent_today(conn, items[0]["site"], day)) >= site_limit(config, items[0]["site"]):
            return [f"{items[0]['site']} has just reached today's limit."]
        conn.execute(
            "UPDATE daily_approvals SET submit_started_at = ? WHERE day = ? AND job_id = ?",
            (_stamp(now), day, job["id"]),
        )
    return []


def cancel_submit(db: Any, job_id: int) -> bool:
    """Give a place back, only when it is certain that Submit was not clicked.

    Refused when the saved result says the application went, or may have gone, out.
    """
    with _connect(db, write=True) as conn:
        job = _job(conn, job_id)
        if job is None or job["status"] == "applied" or _may_have_been_sent(job):
            return False
        cur = conn.execute(
            "UPDATE daily_approvals SET submit_started_at = '' WHERE job_id = ? AND submit_started_at != ''", (job_id,)
        )
        return bool(cur.rowcount)


class SubmitGate:
    """The last check of one live application. The engine puts it in job["_before_submit"].

    Every adapter, and the AI agent, calls it directly before the click that may send:

        job["_before_submit"]()    returns the reasons not to click; an empty list means go ahead

    Just before that it sets job["_cv_sent"] = {"kind": ..., "name": ...}, which CV really goes out:
    "uploaded" (name: our file), "stored" (name: a file the site had), "site_profile", "none", or
    "later": the page shows that more steps follow and has not asked for a CV yet.
    It must be the CV the list showed. Passing uses up the approval, so a second click in the same
    attempt is refused as well. Where the CV is uploaded it is called before the file is chosen, because some
    pages send it at once. check_cv() is asked before the final button, and once a CV follows a "later"; not_sent() says that the attempt ended before anything went out.
    """

    def __init__(self, db: Any, config: dict[str, Any], job: dict[str, Any], letter: str, cv: Any, answerer: Any):
        self.db, self.config, self.job, self.answerer = db, config, job, answerer
        self.letter, self.cv = letter, cv
        self.passed = False  # Submit may have been clicked from here on
        self.refused: list[str] = []  # why the last call said no
        # The CV choice of the form, as cv_choice() names it, when it is not the approved one.
        self.other_cv: str | None = None

    def _unseen_text(self) -> list[str]:
        """Text the AI wrote while filling this form was never shown to you."""
        approved = load_review_answers(self.job)
        for used in getattr(self.answerer, "ai_answers", None) or []:
            if approved.get(used.get("question", "")) != used.get("answer"):
                return ["The form was filled with an AI-written answer you have not seen."]
        return []

    def _another_cv(self, cv: Any) -> list[str]:
        sent, site = self.job.get("_cv_sent"), str(self.job.get("platform") or "the site")
        if isinstance(sent, dict) and sent.get("kind") == "later" and (cv == NO_CV or not is_site_cv(cv)):
            return []
        choice, name = cv_choice(sent), str(sent.get("name") or "") if isinstance(sent, dict) else ""
        instead = site_cv({"platform": site, "apply_type": "external", "site_cv": choice})
        ours = not is_site_cv(cv)
        if choice == "unknown":
            same = False
        elif choice:  # a site may keep our own file and offer it again
            same = instead == cv or (ours and instead == _STORED_CV + Path(cv).name)
        else:
            same = ours and (Path(name) == Path(cv) if Path(name).is_absolute() else name == Path(cv).name)
        if same:
            return []
        self.other_cv = choice
        if choice == "unknown":
            return ["It is not known which CV this form sends, so nothing was sent."]
        said = _site_cv_text(instead, site) if choice else f"the form took the file {_line(Path(name).name) or 'without a name'}"
        said += ", and you approved one." if choice == "none" else ", not the CV you approved."
        return [said[0].upper() + said[1:]]

    def __call__(self, *_args: Any, **_kwargs: Any) -> list[str]:
        # Asked now, not at the start: the site may just have sent a quick apply to a company page.
        cv, self.other_cv = site_cv(self.job) or self.cv, None
        answers = job_answers(
            self.job, getattr(self.answerer, "answers", None) or {}, getattr(self.answerer, "profile", None)
        )
        self.refused = self._unseen_text() or self._another_cv(cv) or begin_submit(
            self.db, self.job, {"cv": cv, "letter": self.letter}, answers, self.config
        )
        self.passed = self.passed or not self.refused
        return self.refused

    def check_cv(self) -> list[str]:
        """After your yes was used: is it the CV you saw, and is every AI-written answer one you saw?"""
        cv, self.other_cv = site_cv(self.job) or self.cv, None
        self.refused = self._unseen_text() or self._another_cv(cv)
        if not self.refused and not is_site_cv(cv):
            with _connect(self.db) as conn:
                items = _rows(
                    conn, "daily_approvals", "job_id = ? AND submit_started_at != '' ORDER BY day DESC", (self.job["id"],)
                )
            if not items or items[0]["cv_hash"] != _cv_hash(cv):
                self.refused = ["The CV is not what you approved."]
        return self.refused

    def not_sent(self) -> None:
        """The form ended before anything went out: the place of today is free again."""
        cancel_submit(self.db, self.job["id"])
        self.passed = False


def answer_allowed(question: str, answer: str, source: str) -> bool:
    """May this answer go into a form without being shown to you first?

    Only a confirmed fact from your saved answers may (source SAVED). Anything written by AI, new,
    legal or about consent stops the application and goes on the next list.
    """
    if source != SAVED or is_fill_me(answer) or is_placeholder_question(question):
        return False
    return not (_LEGAL_RE.search(question) or is_consent_box(question) or is_plain_consent(question))


# --- Text for you ---

_MOST_REASONS = 20


def _item_text(item: dict[str, Any]) -> list[str]:
    note = " [approved]" if item["state"] == "approved" else ""
    note += " [its CV, letter, answers or your profile changed after an earlier list today]" if item["changed"] else ""
    note += " [changed after this list was made: make the list again]" if item["stale"] else ""
    letter = [_line(text, 2000) for text in str(item["letter"] or "").splitlines() if text.strip()]
    lines = [
        f"{item['number']}. {_line(item['title'])} - {_line(item['company']) or 'company not named'}{note}",
        f"   Job {item['job_id']}, {item['site']}, score {item['score']}",
        f"   Location: {_line(item['location']) or 'not given'}",
        f"   Link: {_line(item['url'], 500)}",
        f"   {item['cv']}",
        *([f"   {item['cv_note']}"] if item.get("cv_note") else []),
        "   Recruiter email: none is sent",
        *(["   Letter:", *(f"     {text}" for text in letter)] if letter else ["   Letter: none is sent"]),
        "   Answers: your saved answers" + (", and these for this job:" if item["answers"] else ""),
    ]
    for qa in item["answers"]:
        lines += [f"     Question: {_line(qa['question'], 300)}", f"     Answer: {_line(qa['answer'], 1000)}"]
    if item["warnings"]:
        lines += ["   Warnings. Read these before you say yes:", *(f"     - {_line(w, 300)}" for w in item["warnings"])]
    return lines


def _held_text(held: dict[int, tuple[str, str]]) -> list[str]:
    """Jobs that are not on the list, grouped by reason, those that need you first."""
    groups: dict[tuple[str, str], list[int]] = {}
    for job_id, where in held.items():
        groups.setdefault(where, []).append(job_id)
    order = sorted(groups.items(), key=lambda g: (g[0][0] != NEEDS_YOU, -len(g[1]), g[0][1]))
    lines = []
    for (place, reason), ids in order[:_MOST_REASONS]:
        names = ", ".join(map(str, ids[:5])) + (f" and {len(ids) - 5} more" if len(ids) > 5 else "")
        lines.append(f"  {'Needs you' if place == NEEDS_YOU else 'Waits'}: {_line(reason, 200)} (job {names})")
    rest = sum(len(ids) for _, ids in order[_MOST_REASONS:])
    return lines + ([f"  {rest} more jobs wait for other reasons."] if rest else [])


def status_text(db: Any, config: dict[str, Any], now: datetime | None = None) -> str:
    lines = [f"Applications on {_day(now)}, at most {MAX_PER_SITE} a site:"]
    for site in config.get("platforms") or {}:
        if switched_off(config, site):
            lines.append(f"  {site}: switched off")
            continue
        use, stopped = usage_today(db, site, now, config), site_stopped(db, site, now)
        limit = site_limit(config, site)
        lines.append(
            f"  {site}: {use['confirmed']} confirmed, {use['unverified']} unverified, {use['left']} left out of {limit}"
            + (f". Stopped for today: {stopped}" if stopped else "")
        )
    return "\n".join(lines)


def list_text(db: Any, config: dict[str, Any], items: list[dict[str, Any]], now: datetime | None = None) -> str:
    """The numbered list, as you read it before you say yes."""
    lines = [f"Jobs for your yes on {_day(now)}", LINKEDIN_NOTICE, ""]
    for item in items:
        lines += [*_item_text(item), ""]
    if not items:
        lines += ["No job is ready today. A run has to find and prepare jobs first: python main.py run", ""]
    held = held_back(db, config, now)
    if held:
        lines += [f"Not on this list: {len(held)} other job{'s' * (len(held) != 1)}", *_held_text(held), ""]
    lines += [
        status_text(db, config, now),
        "",
        "Nothing is sent by this list. The job pages were not opened to make it, so a job may have closed since.",
    ]
    if items:
        lines += [
            "The job id is the number after the word Job.",
            "See one job alone: python -m jobpilot.approvals show <job id>",
            "Take jobs off: python -m jobpilot.approvals remove <job id>",
            "Say yes: python -m jobpilot.approvals approve <job id>, or approve --all-shown",
            "--all-shown leaves out jobs with warnings: name those by their job id.",
        ]
    return "\n".join(lines)


def show_text(db: Any, job_id: int, now: datetime | None = None) -> str:
    item = next((i for i in todays_list(db, now) if i["job_id"] == job_id), None)
    if item is None:
        return f"Job {job_id} is not on today's list."
    return "\n".join(_item_text(item))


# --- Command line ---


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m jobpilot.approvals", description="Your daily list. Never submits.")
    parser.add_argument("--config", default=None, help="Config file (default: config.yaml)")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("today", help="Build or show today's list")
    sub.add_parser("status", help="Per site: confirmed, unverified and left")
    sub.add_parser("show", help="One job in full").add_argument("job_id", type=int)
    sub.add_parser("remove", help="Take jobs off today's list").add_argument("job_ids", type=int, nargs="+")
    yes = sub.add_parser("approve", help="Say yes to jobs on today's list. Starts nothing")
    yes.add_argument("job_ids", type=int, nargs="*")
    yes.add_argument("--all-shown", action="store_true", help="Every job on the list as last shown, without warnings")
    return parser


def _approve_command(db: Path, args: argparse.Namespace, now: datetime | None) -> int:
    if args.all_shown == bool(args.job_ids):
        print("Give job ids, or --all-shown.")
        return 2
    ids = [i["job_id"] for i in todays_list(db, now)] if args.all_shown else args.job_ids
    result = approve(db, ids, now, all_shown=args.all_shown)
    print(f"Approved for today: {', '.join(map(str, result['approved'])) or 'none'}. Nothing was sent.")
    for job_id, reason in result["refused"].items():
        print(f"Not approved: job {job_id}. {reason}")
    return 1 if result["refused"] or not ids else 0


def main(argv: list[str] | None = None, config: dict[str, Any] | None = None, now: datetime | None = None) -> int:
    args = _parser().parse_args(argv)
    config = config if config is not None else load_config(args.config)
    db = resolve_path((config.get("storage") or {}).get("db_path", "data/jobpilot.db"), _root(config))
    if not db.exists():
        print(f"No job list found at {db}.")
        return 1
    if args.command == "today":
        print(list_text(db, config, propose(db, config, now), now))
    elif args.command == "status":
        print(status_text(db, config, now))
    elif args.command == "show":
        print(show_text(db, args.job_id, now))
    elif args.command == "remove":
        done = remove(db, args.job_ids, now)
        print(f"Taken off today's list: {', '.join(map(str, done)) or 'none'}.")
        return 0 if len(done) == len(set(args.job_ids)) else 1
    else:
        return _approve_command(db, args, now)
    return 0


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")  # a job title may hold a letter this window cannot show
    sys.exit(main())
