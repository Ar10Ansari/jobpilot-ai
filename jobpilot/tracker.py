"""SQLite job tracker with deduplication, ranking, skip analytics, and email/follow-up tracking."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Iterator
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

from jobpilot.logger import get_logger

logger = get_logger("tracker")

VALID_STATUSES = (
    "found",
    "queued",
    "skipped",
    "applied",
    "dry_run_ok",
    "review",
    "manual",
    "failed",
)

# Lanes: 'auto' (submitted without asking), 'review' (form filled, waits for your
# approval), 'you_apply' (blocked for the agent; a prepared kit waits for you).
VALID_LANES = ("", "auto", "review", "you_apply")
_EXTRA_FIELDS = (
    "apply_type", "lane", "attempts", "approved", "review_answers", "kit_path", "description", "years_required",
    "score", "match_reason", "notes",
)

_TRACKING_PARAM_PREFIXES = ("utm_",)
_TRACKING_PARAMS = {
    "refid",
    "trackingid",
    "trk",
    "trkinfo",
    "eb",
    "lipi",
    "licu",
    "midtoken",
    "midsig",
    "original_referer",
    "src",
}

_COMPANY_LEGAL_SUFFIXES = re.compile(
    r"\b(private\s+limited|pvt\.?\s*ltd\.?|limited|ltd\.?|inc\.?|llc|llp|corp\.?|corporation|gmbh|plc)\b",
    re.I,
)


def canonicalize_url(url: str) -> str:
    """Normalize a job URL by stripping tracking params and fragments."""
    raw = (url or "").strip()
    if not raw:
        return ""
    parsed = urlparse(raw)
    scheme = (parsed.scheme or "https").lower()
    netloc = parsed.netloc.lower()
    path = parsed.path.rstrip("/") or "/"

    kept_params = []
    for k, v in parse_qsl(parsed.query, keep_blank_values=False):
        kl = k.lower()
        if kl in _TRACKING_PARAMS or any(kl.startswith(p) for p in _TRACKING_PARAM_PREFIXES):
            continue
        kept_params.append((k, v))
    kept_params.sort()
    query = urlencode(kept_params)
    return urlunparse((scheme, netloc, path, "", query, ""))


def compute_url_hash(url: str) -> str:
    """Compute a deterministic SHA-256 hash of the canonicalized job URL."""
    canonical = canonicalize_url(url)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def normalize_company(company: str) -> str:
    """Normalize company name for 30-day cooldown and cross-platform deduplication."""
    text = (company or "").lower().strip()
    text = _COMPANY_LEGAL_SUFFIXES.sub(" ", text)
    text = re.sub(r"[^a-z0-9]+", " ", text).strip()
    return text


def normalize_title(title: str) -> str:
    """Normalize job title for cross-platform duplicate detection."""
    text = (title or "").lower().strip()
    text = re.sub(r"\([^)]*\)", " ", text)
    text = re.sub(r"\b(remote|hybrid|onsite|on-site|entry\s*level|fresher|india)\b", " ", text)
    text = re.sub(r"[^a-z0-9]+", " ", text).strip()
    return text


def compute_dedup_signature(title: str, company: str) -> str:
    """Compute cross-platform deduplication signature from normalized company and title."""
    comp = normalize_company(company)
    tit = normalize_title(title)
    if not comp or not tit:
        return ""
    return f"{comp}::{tit}"


def _now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


class JobTracker:
    """SQLite persistence layer for jobs, recruiter emails, follow-ups, and run history."""

    def __init__(self, db_path: str | Path = "data/jobpilot.db") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._ensure_healthy_db()
        self.init_db()

    def _backup_corrupt_db(self, reason: str) -> Path:
        """Move a corrupt SQLite DB (and its WAL/SHM sidecars) to backup_corrupt/."""
        backup_dir = self.db_path.parent / "backup_corrupt"
        backup_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        moved_main = self.db_path

        for suffix in ("", "-wal", "-shm"):
            src = Path(f"{self.db_path}{suffix}")
            if src.exists():
                dest = backup_dir / f"{src.name}.{stamp}"
                if not (backup_dir / src.name).exists():
                    dest = backup_dir / src.name
                shutil.move(str(src), str(dest))
                if suffix == "":
                    moved_main = dest

        msg = (
            f"SQLite database {self.db_path} failed integrity check ({reason}). "
            f"Moved corrupt files to {moved_main} and recreated a fresh database."
        )
        logger.warning(msg)
        print(f"[JobPilot WARNING] {msg}")
        return moved_main

    def _ensure_healthy_db(self) -> None:
        """Verify existing SQLite DB passes PRAGMA integrity_check; back up & recreate if corrupt."""
        if not self.db_path.exists():
            return
        if self.db_path.stat().st_size == 0:
            self._backup_corrupt_db("0-byte empty database file")
            return

        conn: sqlite3.Connection | None = None
        try:
            conn = sqlite3.connect(self.db_path, timeout=30.0)
            conn.execute("PRAGMA busy_timeout=30000;")
            rows = conn.execute("PRAGMA integrity_check;").fetchall()
            if not rows or rows[0][0] != "ok":
                conn.close()
                conn = None
                self._backup_corrupt_db(f"integrity_check returned {rows}")
        except sqlite3.DatabaseError as exc:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass
                conn = None
            self._backup_corrupt_db(str(exc))
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA busy_timeout=30000;")
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            yield conn
            conn.commit()
        finally:
            conn.close()

    def init_db(self) -> None:
        """Create tables and migrate missing v2 columns safely."""
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS jobs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    url_hash TEXT NOT NULL UNIQUE,
                    platform TEXT NOT NULL,
                    url TEXT NOT NULL,
                    title TEXT NOT NULL,
                    company TEXT NOT NULL DEFAULT '',
                    company_norm TEXT NOT NULL DEFAULT '',
                    dedup_signature TEXT NOT NULL DEFAULT '',
                    location TEXT NOT NULL DEFAULT '',
                    description TEXT NOT NULL DEFAULT '',
                    score INTEGER,
                    years_required REAL,
                    match_reason TEXT NOT NULL DEFAULT '',
                    skip_category TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL DEFAULT 'found',
                    notes TEXT NOT NULL DEFAULT '',
                    missing_question TEXT NOT NULL DEFAULT '',
                    recruiter_email TEXT NOT NULL DEFAULT '',
                    cover_note TEXT NOT NULL DEFAULT '',
                    email_subject TEXT NOT NULL DEFAULT '',
                    email_body TEXT NOT NULL DEFAULT '',
                    email_sent INTEGER NOT NULL DEFAULT 0,
                    applied_at TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                """
            )

            # Safe migration for existing v1 databases.
            existing_cols = {
                row["name"] for row in conn.execute("PRAGMA table_info(jobs)").fetchall()
            }
            migrations = {
                "company_norm": "TEXT NOT NULL DEFAULT ''",
                "dedup_signature": "TEXT NOT NULL DEFAULT ''",
                "skip_category": "TEXT NOT NULL DEFAULT ''",
                "missing_question": "TEXT NOT NULL DEFAULT ''",
                "apply_type": "TEXT NOT NULL DEFAULT ''",
                "lane": "TEXT NOT NULL DEFAULT ''",
                "attempts": "INTEGER NOT NULL DEFAULT 0",
                "approved": "INTEGER NOT NULL DEFAULT 0",
                "review_answers": "TEXT NOT NULL DEFAULT ''",
                "kit_path": "TEXT NOT NULL DEFAULT ''",
            }
            for col, ddl in migrations.items():
                if col not in existing_cols:
                    conn.execute(f"ALTER TABLE jobs ADD COLUMN {col} {ddl};")

            conn.execute("CREATE INDEX IF NOT EXISTS idx_jobs_status ON jobs(status);")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_jobs_platform ON jobs(platform);")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_jobs_url_hash ON jobs(url_hash);")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_jobs_dedup ON jobs(dedup_signature);")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_jobs_company_norm ON jobs(company_norm);")

            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS recruiter_emails (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    recruiter_email TEXT NOT NULL,
                    job_id INTEGER NOT NULL,
                    company TEXT NOT NULL DEFAULT '',
                    subject TEXT NOT NULL,
                    body TEXT NOT NULL,
                    method TEXT NOT NULL DEFAULT 'dry_run',
                    status TEXT NOT NULL DEFAULT 'dry_run_ok',
                    sent_at TEXT,
                    followup_subject TEXT NOT NULL DEFAULT '',
                    followup_body TEXT NOT NULL DEFAULT '',
                    followup_created_at TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY(job_id) REFERENCES jobs(id)
                );
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_rec_email ON recruiter_emails(recruiter_email);")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_rec_status ON recruiter_emails(status);")

            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS runs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    mode TEXT NOT NULL,
                    started_at TEXT NOT NULL,
                    finished_at TEXT NOT NULL,
                    summary_json TEXT NOT NULL DEFAULT '{}'
                );
                """
            )

    def upsert_discovered_job(
        self,
        platform: str,
        url: str,
        title: str,
        company: str = "",
        location: str = "",
        description: str = "",
        recruiter_email: str = "",
    ) -> tuple[int, bool]:
        """Insert a job if unseen (by url_hash), or return existing ID."""
        url_hash = compute_url_hash(url)
        canonical = canonicalize_url(url)
        now = _now_iso()
        comp_norm = normalize_company(company)
        dedup_sig = compute_dedup_signature(title, company)

        with self._connect() as conn:
            existing = conn.execute(
                "SELECT id, description, recruiter_email FROM jobs WHERE url_hash = ?",
                (url_hash,),
            ).fetchone()
            if existing is not None:
                updates: dict[str, Any] = {}
                if description and not (existing["description"] or "").strip():
                    updates["description"] = description
                if recruiter_email and not (existing["recruiter_email"] or "").strip():
                    updates["recruiter_email"] = recruiter_email
                if updates:
                    updates["updated_at"] = now
                    set_clause = ", ".join(f"{k} = ?" for k in updates)
                    conn.execute(
                        f"UPDATE jobs SET {set_clause} WHERE id = ?",
                        (*updates.values(), existing["id"]),
                    )
                return int(existing["id"]), False

            cur = conn.execute(
                """
                INSERT INTO jobs (
                    url_hash, platform, url, title, company, company_norm, dedup_signature,
                    location, description, status, recruiter_email, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'found', ?, ?, ?)
                """,
                (
                    url_hash,
                    platform.lower(),
                    canonical or url,
                    title.strip(),
                    company.strip(),
                    comp_norm,
                    dedup_sig,
                    location.strip(),
                    description.strip(),
                    recruiter_email.strip(),
                    now,
                    now,
                ),
            )
            return int(cur.lastrowid), True

    def job_exists(self, url: str) -> bool:
        """Return True if a job with this canonical URL hash is already tracked."""
        url_hash = compute_url_hash(url)
        with self._connect() as conn:
            row = conn.execute("SELECT 1 FROM jobs WHERE url_hash = ?", (url_hash,)).fetchone()
            return row is not None

    def get_known_url_hashes(self, platform: str | None = None) -> set[str]:
        """Return known url_hash values so discovery skips already-seen URLs without extra clicks."""
        with self._connect() as conn:
            if platform:
                rows = conn.execute(
                    "SELECT url_hash FROM jobs WHERE platform = ?",
                    (platform.lower(),),
                ).fetchall()
            else:
                rows = conn.execute("SELECT url_hash FROM jobs").fetchall()
            return {str(r["url_hash"]) for r in rows}

    def find_cross_platform_duplicate(
        self,
        title: str,
        company: str,
        exclude_job_id: int | None = None,
    ) -> dict[str, Any] | None:
        """Find another tracked job with the same normalized company + title."""
        sig = compute_dedup_signature(title, company)
        if not sig:
            return None
        with self._connect() as conn:
            if exclude_job_id is not None:
                row = conn.execute(
                    """
                    SELECT * FROM jobs
                    WHERE dedup_signature = ? AND id != ?
                      AND status IN ('queued', 'applied', 'dry_run_ok', 'manual')
                    ORDER BY id ASC LIMIT 1
                    """,
                    (sig, exclude_job_id),
                ).fetchone()
            else:
                row = conn.execute(
                    """
                    SELECT * FROM jobs
                    WHERE dedup_signature = ?
                      AND status IN ('queued', 'applied', 'dry_run_ok', 'manual')
                    ORDER BY id ASC LIMIT 1
                    """,
                    (sig,),
                ).fetchone()
            return dict(row) if row is not None else None

    def was_company_applied_recently(self, company: str, days: int = 30) -> bool:
        """Return True if an application was submitted to this company within `days`."""
        comp_norm = normalize_company(company)
        if not comp_norm:
            return False
        cutoff = (datetime.now().astimezone() - timedelta(days=days)).isoformat(timespec="seconds")
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT 1 FROM jobs
                WHERE company_norm = ?
                  AND status = 'applied'
                  AND COALESCE(applied_at, updated_at) >= ?
                LIMIT 1
                """,
                (comp_norm, cutoff),
            ).fetchone()
            return row is not None

    def get_job(self, job_id: int) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
            return dict(row) if row is not None else None

    def get_job_by_url(self, url: str) -> dict[str, Any] | None:
        url_hash = compute_url_hash(url)
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE url_hash = ?", (url_hash,)).fetchone()
            return dict(row) if row is not None else None

    def update_match(
        self,
        job_id: int,
        score: int | None,
        years_required: float | None,
        match_reason: str,
        status: str,
        notes: str = "",
        skip_category: str = "",
    ) -> None:
        """Record match score, extracted experience requirement, skip category, and status."""
        if status not in VALID_STATUSES:
            raise ValueError(f"Invalid status: {status!r}")
        now = _now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE jobs
                SET score = ?, years_required = ?, match_reason = ?,
                    skip_category = ?, status = ?, notes = ?, updated_at = ?
                WHERE id = ?
                """,
                (score, years_required, match_reason, skip_category, status, notes, now, job_id),
            )

    def update_tailored(
        self,
        job_id: int,
        cover_note: str,
        email_subject: str,
        email_body: str,
        recruiter_email: str | None = None,
    ) -> None:
        now = _now_iso()
        with self._connect() as conn:
            if recruiter_email is not None:
                conn.execute(
                    """
                    UPDATE jobs
                    SET cover_note = ?, email_subject = ?, email_body = ?,
                        recruiter_email = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (cover_note, email_subject, email_body, recruiter_email, now, job_id),
                )
            else:
                conn.execute(
                    """
                    UPDATE jobs
                    SET cover_note = ?, email_subject = ?, email_body = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (cover_note, email_subject, email_body, now, job_id),
                )

    def update_status(
        self,
        job_id: int,
        status: str,
        notes: str | None = None,
        applied_at: str | None = None,
        email_sent: bool | None = None,
        recruiter_email: str | None = None,
        missing_question: str | None = None,
    ) -> None:
        if status not in VALID_STATUSES:
            raise ValueError(f"Invalid status: {status!r}")

        fields: dict[str, Any] = {"status": status, "updated_at": _now_iso()}
        if notes is not None:
            fields["notes"] = notes
        if applied_at is not None:
            fields["applied_at"] = applied_at
        elif status in ("applied", "dry_run_ok"):
            fields["applied_at"] = _now_iso()
        if email_sent is not None:
            fields["email_sent"] = 1 if email_sent else 0
        if recruiter_email is not None:
            fields["recruiter_email"] = recruiter_email
        if missing_question is not None:
            fields["missing_question"] = missing_question

        set_clause = ", ".join(f"{k} = ?" for k in fields)
        with self._connect() as conn:
            conn.execute(
                f"UPDATE jobs SET {set_clause} WHERE id = ?",
                (*fields.values(), job_id),
            )

    def set_fields(self, job_id: int, **fields: Any) -> None:
        """Update workflow columns (apply_type, lane, attempts, approved, review_answers, kit_path, description)."""
        clean = {k: v for k, v in fields.items() if k in _EXTRA_FIELDS and v is not None}
        if not clean:
            return
        if "lane" in clean and clean["lane"] not in VALID_LANES:
            raise ValueError(f"Invalid lane: {clean['lane']!r}")
        clean["updated_at"] = _now_iso()
        set_clause = ", ".join(f"{k} = ?" for k in clean)
        with self._connect() as conn:
            conn.execute(f"UPDATE jobs SET {set_clause} WHERE id = ?", (*clean.values(), job_id))

    def increment_attempts(self, job_id: int) -> None:
        with self._connect() as conn:
            conn.execute("UPDATE jobs SET attempts = attempts + 1 WHERE id = ?", (job_id,))

    def list_review_jobs(self, platform: str | None = None, approved: bool | None = None, limit: int = 200) -> list[dict[str, Any]]:
        """Jobs whose form is filled and waiting for approval (or approved and waiting for submit)."""
        clauses = ["status = 'review'"]
        params: list[Any] = []
        if platform:
            clauses.append("platform = ?")
            params.append(platform.lower())
        if approved is not None:
            clauses.append("approved = ?")
            params.append(1 if approved else 0)
        params.append(limit)
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM jobs WHERE {' AND '.join(clauses)} ORDER BY COALESCE(score, 0) DESC, id ASC LIMIT ?",
                params,
            ).fetchall()
            return [dict(r) for r in rows]

    def approve_jobs(self, job_ids: list[int] | None = None) -> int:
        """Approve review-lane jobs for live submission. None approves every waiting job."""
        with self._connect() as conn:
            if job_ids is None:
                cur = conn.execute("UPDATE jobs SET approved = 1, updated_at = ? WHERE status = 'review'", (_now_iso(),))
            else:
                if not job_ids:
                    return 0
                marks = ",".join("?" for _ in job_ids)
                cur = conn.execute(
                    f"UPDATE jobs SET approved = 1, updated_at = ? WHERE status = 'review' AND id IN ({marks})",
                    (_now_iso(), *job_ids),
                )
            return int(cur.rowcount or 0)

    def list_you_apply_jobs(self, limit: int = 200) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM jobs WHERE status = 'manual' AND lane = 'you_apply' ORDER BY COALESCE(score, 0) DESC, id DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]

    def list_jobs(
        self,
        status: str | None = None,
        platform: str | None = None,
        search: str | None = None,
        limit: int = 500,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if status:
            clauses.append("status = ?")
            params.append(status)
        if platform:
            clauses.append("platform = ?")
            params.append(platform.lower())
        if search:
            like = f"%{search.strip()}%"
            clauses.append("(title LIKE ? OR company LIKE ? OR location LIKE ? OR notes LIKE ?)")
            params.extend([like, like, like, like])

        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM jobs {where} ORDER BY id DESC LIMIT ?"
        params.append(limit)
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
            return [dict(r) for r in rows]

    def list_queued_ranked(
        self,
        platform: str | None = None,
        limit: int = 200,
        include_dry_run_ok: bool = False,
    ) -> list[dict[str, Any]]:
        """Return queued (and optionally dry_run_ok when running live) jobs ranked highest score first."""
        status_clause = (
            "(status IN ('queued', 'dry_run_ok') OR (status = 'review' AND approved = 1))"
            if include_dry_run_ok
            else "status = 'queued'"
        )
        with self._connect() as conn:
            if platform:
                rows = conn.execute(
                    f"""
                    SELECT * FROM jobs
                    WHERE {status_clause} AND platform = ?
                    ORDER BY COALESCE(score, 0) DESC, id ASC
                    LIMIT ?
                    """,
                    (platform.lower(), limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    f"""
                    SELECT * FROM jobs
                    WHERE {status_clause}
                    ORDER BY COALESCE(score, 0) DESC, id ASC
                    LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
            return [dict(r) for r in rows]

    def list_manual_jobs(self, limit: int = 200) -> list[dict[str, Any]]:
        """Return jobs marked manual for the 'Needs your answer' dashboard tab."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM jobs
                WHERE status = 'manual'
                ORDER BY updated_at DESC, id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_top_skipped_reasons(self, limit: int = 10) -> list[dict[str, Any]]:
        """Aggregate top skipped categories and reasons for dashboard/daily summary."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT
                    CASE WHEN skip_category != '' THEN skip_category ELSE 'other' END AS category,
                    COUNT(*) AS count,
                    MAX(COALESCE(NULLIF(notes, ''), match_reason)) AS sample_reason
                FROM jobs
                WHERE status = 'skipped'
                GROUP BY category
                ORDER BY count DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_status_counts(self, platform: str | None = None) -> dict[str, int]:
        counts: dict[str, int] = {s: 0 for s in VALID_STATUSES}
        counts["total"] = 0
        with self._connect() as conn:
            if platform:
                rows = conn.execute(
                    "SELECT status, COUNT(*) AS cnt FROM jobs WHERE platform = ? GROUP BY status",
                    (platform.lower(),),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT status, COUNT(*) AS cnt FROM jobs GROUP BY status"
                ).fetchall()
            for r in rows:
                s = r["status"]
                c = int(r["cnt"])
                counts[s] = c
                counts["total"] += c
        return counts

    def count_today_applications(
        self,
        platform: str,
        statuses: tuple[str, ...] = ("applied",),
        date_prefix: str | None = None,
    ) -> int:
        today = date_prefix or datetime.now().astimezone().strftime("%Y-%m-%d")
        placeholders = ", ".join("?" for _ in statuses)
        with self._connect() as conn:
            row = conn.execute(
                f"""
                SELECT COUNT(*) AS cnt
                FROM jobs
                WHERE platform = ?
                  AND status IN ({placeholders})
                  AND COALESCE(applied_at, updated_at) LIKE ?
                """,
                (platform.lower(), *statuses, f"{today}%"),
            ).fetchone()
            return int(row["cnt"]) if row is not None else 0

    # --- Recruiter email & 7-day follow-up tracking ---

    def record_recruiter_email(
        self,
        recruiter_email: str,
        job_id: int,
        company: str,
        subject: str,
        body: str,
        method: str,
        status: str,
        sent_at: str | None = None,
    ) -> int:
        now = _now_iso()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO recruiter_emails (
                    recruiter_email, job_id, company, subject, body, method, status,
                    sent_at, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    recruiter_email.strip().lower(),
                    job_id,
                    company.strip(),
                    subject,
                    body,
                    method,
                    status,
                    sent_at or (now if status == "sent" else None),
                    now,
                    now,
                ),
            )
            return int(cur.lastrowid)

    def was_recruiter_emailed_recently(self, recruiter_email: str, days: int = 30) -> bool:
        email = (recruiter_email or "").strip().lower()
        if not email:
            return False
        cutoff = (datetime.now().astimezone() - timedelta(days=days)).isoformat(timespec="seconds")
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT 1 FROM recruiter_emails
                WHERE recruiter_email = ?
                  AND status IN ('sent', 'followup_draft', 'followup_approved', 'followup_sent')
                  AND COALESCE(sent_at, created_at) >= ?
                LIMIT 1
                """,
                (email, cutoff),
            ).fetchone()
            return row is not None

    def count_today_emails_sent(self, date_prefix: str | None = None) -> int:
        today = date_prefix or datetime.now().astimezone().strftime("%Y-%m-%d")
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT COUNT(*) AS cnt
                FROM recruiter_emails
                WHERE status IN ('sent', 'followup_sent')
                  AND COALESCE(sent_at, updated_at) LIKE ?
                """,
                (f"{today}%",),
            ).fetchone()
            return int(row["cnt"]) if row is not None else 0

    def list_emails_due_for_followup(self, days: int = 7) -> list[dict[str, Any]]:
        cutoff = (datetime.now().astimezone() - timedelta(days=days)).isoformat(timespec="seconds")
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT re.*, j.title AS job_title, j.url AS job_url
                FROM recruiter_emails re
                JOIN jobs j ON j.id = re.job_id
                WHERE re.status = 'sent'
                  AND re.followup_created_at IS NULL
                  AND re.sent_at IS NOT NULL
                  AND re.sent_at <= ?
                ORDER BY re.sent_at ASC
                """,
                (cutoff,),
            ).fetchall()
            return [dict(r) for r in rows]

    def save_followup_draft(self, email_id: int, followup_subject: str, followup_body: str) -> None:
        now = _now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE recruiter_emails
                SET followup_subject = ?, followup_body = ?, followup_created_at = ?,
                    status = 'followup_draft', updated_at = ?
                WHERE id = ?
                """,
                (followup_subject, followup_body, now, now, email_id),
            )

    def list_followup_drafts(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT re.*, j.title AS job_title, j.url AS job_url
                FROM recruiter_emails re
                JOIN jobs j ON j.id = re.job_id
                WHERE re.status = 'followup_draft'
                ORDER BY re.followup_created_at DESC
                """
            ).fetchall()
            return [dict(r) for r in rows]

    def update_followup_status(self, email_id: int, status: str) -> None:
        now = _now_iso()
        with self._connect() as conn:
            conn.execute(
                "UPDATE recruiter_emails SET status = ?, updated_at = ? WHERE id = ?",
                (status, now, email_id),
            )

    # --- Run history & first-run dry-run guard ---

    def record_run(self, mode: str, summary: dict[str, Any], started_at: str | None = None) -> int:
        now = _now_iso()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO runs (mode, started_at, finished_at, summary_json)
                VALUES (?, ?, ?, ?)
                """,
                (mode, started_at or now, now, json.dumps(summary, ensure_ascii=False)),
            )
            return int(cur.lastrowid)

    def has_completed_dry_run(self) -> bool:
        """Return True if at least one dry_run (or prior run) has been recorded."""
        with self._connect() as conn:
            r1 = conn.execute("SELECT 1 FROM runs WHERE mode = 'dry_run' LIMIT 1").fetchone()
            if r1 is not None:
                return True
            r2 = conn.execute("SELECT 1 FROM jobs WHERE status IN ('dry_run_ok', 'applied') LIMIT 1").fetchone()
            return r2 is not None
