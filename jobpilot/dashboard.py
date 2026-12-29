"""The dashboard: today's list, progress, what needs you, results, agents and the job table.

Runs on this computer only. Approving here uses the same record as the command line
(jobpilot.approvals) and starts nothing.

- A page or a link never changes anything: every change is a POST with this program's token,
  sent from this dashboard's own address.
- Job text is somebody else's text. It is escaped, and only http and https links are shown as links.
- CVs and letters are looked up by job id. No address accepts a file name.
"""

from __future__ import annotations

import json
import os
import re
import secrets
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import yaml
from flask import Flask, Response, abort, jsonify, redirect, render_template, request, send_file, url_for
from werkzeug.exceptions import HTTPException

from jobpilot import approvals
from jobpilot.config import (
    DEFAULT_PROJECT_ROOT,
    is_fill_me,
    load_answers,
    load_env,
    resolve_path,
    save_answers,
)
from jobpilot.engine import live_run_active
from jobpilot.forms import is_placeholder_question, save_manual_answer
from jobpilot.outcomes import (
    POSITIVE_OUTCOMES,
    applied_with_outcomes,
    mark_applied_by_hand,
    outcome_cfg,
    title_family,
)
from jobpilot.tracker import MAX_TOTAL_ATTEMPTS, VALID_STATUSES, JobTracker, is_unproven
from jobpilot.workflow import is_page_remark, is_retryable, load_review_answers, requeue_job, workflow_cfg

HOST = "127.0.0.1"  # never configurable: the pages show personal details
_OWN_NAMES = ("127.0.0.1", "localhost")
_PER_PAGE = 25
_TOP = 5  # how many jobs of each kind the first page shows
_MAX_ANSWER = 5000

SITE_NAMES = {
    "linkedin": "LinkedIn", "naukri": "Naukri", "wellfound": "Wellfound", "indeed": "Indeed",
    "internshala": "Internshala",
}
STATUS_NAMES = {
    "found": "Found", "queued": "Ready", "skipped": "Skipped", "applied": "Applied", "dry_run_ok": "Practice run passed",
    "review": "Waiting for your yes", "manual": "Needs you", "failed": "Failed",
}
FAMILY_NAMES = {
    "intern/trainee": "Internships and trainee jobs", "genai/llm": "Generative AI", "ai": "Other AI and machine learning",
    "full-stack/web": "Web and full-stack", "software": "Other software", "other": "Everything else",
}
# Why a job waits for you: name, and what you can do about it.
KINDS = {
    "question": ("Questions to answer", "Answer once. It is saved for other jobs too, and the job goes back in line."),
    "captcha": ("CAPTCHAs", "The site wants to see a person. Open the job and apply there yourself."),
    "signin": ("Sign-ins", "Sign in or create the account yourself on the site, then apply there."),
    "hand": ("Apply by hand", "The form could not be filled in for you. Open the job and apply there yourself."),
    "check": ("Check first, do not apply again", "Submit was clicked, but the site gave no proof. Look on the site or in your email."),
    "retry": ("May be tried again", "A passing fault. A later run may try again, or you can apply yourself."),
    "closed": ("Probably closed", "The site said that the job is closed or gone. There is nothing to do."),
    "held": ("Left off the list", "Nothing is asked of you here. Each job says why it waits."),
}
KIT_FILES = {"cv": "resume.pdf", "letter": "cover_note.txt", "notes": "README.md"}

# The page's own search box, once saved as if the form had asked it.
_SEARCH_BOX_RE = re.compile(r"(?:search|filter)\b[^?]*$", re.I)
_SECRET_NAME_RE = re.compile(r"pass(?:word|code|wd)|token|secret|api[\s_-]?key|credential|\bpin\b|\botp\b|cookie|session|auth(?!or)", re.I)
_SECRET_TEXT_RE = re.compile(
    r"((?:password|passcode|passwd|(?:access[\s_-]?|refresh[\s_-]?)?token|secret|api[\s_-]?key|otp)\s*[=:]\s*)\S+", re.I
)
# All the job API ever says about a job. Letters, answers, file paths and email text stay out.
_API_FIELDS = (
    "id", "platform", "title", "company", "location", "score", "years_required", "status", "lane", "apply_type",
    "match_reason", "skip_category", "notes", "missing_question", "recruiter_email", "attempts", "applied_at",
    "created_at", "updated_at",
)


# --- Text and links from job posts ---


def clean(text: object) -> str:
    """Text without control characters or ones that reverse the reading direction; new lines stay."""
    return "".join(c if c.isprintable() or c == "\n" else " " for c in str(text or "").replace("\r\n", "\n"))


def safe_url(url: object) -> str:
    """The link when it is a plain http or https one, else ""."""
    text = str(url or "").strip()
    if not text.isprintable() or "\\" in text or " " in text:
        return ""
    try:
        parts = urlsplit(text)
        ok = parts.scheme.lower() in ("http", "https") and parts.hostname and "@" not in parts.netloc
    except ValueError:
        return ""
    return text if ok else ""


def _url_without_secrets(url: object) -> str:
    text = safe_url(url)
    if not text:
        return ""
    parts = urlsplit(text)
    query = [(k, v) for k, v in parse_qsl(parts.query, keep_blank_values=True) if not _SECRET_NAME_RE.search(k)]
    return urlunsplit((parts.scheme, parts.netloc, parts.path, urlencode(query), ""))


def _flat(answers: Any, name: str = "") -> list[tuple[str, str]]:
    """Every saved answer as (name, value)."""
    if isinstance(answers, dict):
        return [pair for k, v in answers.items() for pair in _flat(v, str(k))]
    if isinstance(answers, list):
        return [(name, ", ".join(str(v) for v in answers))]
    return [(name, "" if answers is None else str(answers))]


def _hider(answers: dict[str, Any]) -> Any:
    """A function that takes your saved details, and anything like a password, out of a text."""
    values = {v.strip() for k, v in _flat(answers) if _SECRET_NAME_RE.search(k) and v.strip()}
    # "Yes" and "Python" say nothing about you; numbers, addresses and longer texts do.
    values |= {
        v.strip() for _, v in _flat(answers)
        if len(v.strip()) >= 5 and (len(v.strip()) >= 20 or re.search(r"[\d@]", v)) and not is_fill_me(v)
    }
    pattern = re.compile("|".join(re.escape(v) for v in sorted(values, key=len, reverse=True)), re.I) if values else None

    def hide(text: object) -> str:
        out = _SECRET_TEXT_RE.sub(r"\1[hidden]", str(text or ""))
        return pattern.sub("[hidden]", out) if pattern else out

    return hide


def when(stamp: object) -> str:
    try:
        at = datetime.fromisoformat(str(stamp)).astimezone()
    except ValueError:
        return ""
    return f"{at.day} {at:%b %Y}, {at:%H:%M}"


# --- What a job's record means ---


def real_question(job: dict[str, Any]) -> str:
    """The question you can answer for this job, or "" when there is none that could be read."""
    question = str(job.get("missing_question") or "").strip()
    unreadable = is_page_remark(question) or is_placeholder_question(question) or _SEARCH_BOX_RE.match(question)
    return "" if not question or unreadable else question


def kind_of(job: dict[str, Any], maybe_sent: bool) -> str:
    """Why this job waits for you: a key of KINDS."""
    notes = str(job["notes"] or "")
    if maybe_sent:
        return "check"
    if "captcha" in notes.lower() or "anti-bot" in notes.lower():
        return "captcha"
    if job["status"] == "manual" and real_question(job):
        return "question"
    if approvals._CLOSED_RE.search(notes):
        return "closed"
    if approvals._LOGIN_RE.search(notes) or "requires login" in notes.lower():
        return "signin"
    # Only manual jobs are ever taken up again by a run.
    if job["status"] == "manual" and job.get("lane") != "you_apply" and is_retryable(notes, job.get("missing_question") or ""):
        return "retry"
    return "hand"


def _options(job: dict[str, Any]) -> list[str]:
    """The choices the form offered, when they were saved."""
    try:
        raw = json.loads(job.get("question_options") or "[]")
    except ValueError:
        return []
    raw = raw.get("options") if isinstance(raw, dict) else raw
    return [str(o) for o in raw if isinstance(o, (str, int, float))][:30] if isinstance(raw, list) else []


def results(tracker: JobTracker, no_response_days: int) -> dict[str, Any]:
    """Sent applications by site and by job type. Unproven ones are only counted, never as "no reply"."""
    rows = applied_with_outcomes(tracker, no_response_days)
    with tracker._connect() as conn:
        stuck = [dict(r) for r in conn.execute("SELECT * FROM jobs WHERE status IN ('manual', 'failed')")]
    rows += [{**j, "outcome": "unverified"} for j in stuck if approvals._may_have_been_sent(j)]

    def table(name_of: Any) -> list[dict[str, Any]]:
        lines: dict[str, dict[str, Any]] = {}
        for row in rows:
            name = name_of(row)
            line = lines.setdefault(
                name, {"name": name, "sent": 0, "reply": 0, "rejected": 0, "silent": 0, "waiting": 0, "unverified": 0}
            )
            outcome = row["outcome"]
            line["sent"] += outcome != "unverified"
            key = "reply" if outcome in POSITIVE_OUTCOMES else {"no_response": "silent", "pending": "waiting"}.get(outcome, outcome)
            line[key] += 1
        return sorted(lines.values(), key=lambda x: (-x["reply"], -x["sent"], -x["unverified"], x["name"]))

    return {
        "sites": table(lambda r: SITE_NAMES.get(r["platform"], r["platform"])),
        "types": table(lambda r: FAMILY_NAMES.get(title_family(r["title"]), "Everything else")),
        "replies": sum(r["outcome"] in (*POSITIVE_OUTCOMES, "rejected") for r in rows),
        "days": no_response_days,
    }


def agents(tracker: JobTracker, root: Path) -> dict[str, Any]:
    """What each agent did last, from the records that exist. Agents without one are only named."""
    seen: list[dict[str, Any]] = []
    with tracker._connect() as conn:
        run = conn.execute("SELECT * FROM runs ORDER BY id DESC LIMIT 1").fetchone()
    if run is not None:
        try:
            summary = json.loads(run["summary_json"] or "{}")
        except ValueError:
            summary = {}
        summary = summary if isinstance(summary, dict) else {}
        sites = summary.get("platforms")
        sites = {k: v for k, v in sites.items() if isinstance(v, dict)} if isinstance(sites, dict) else {}
        blocked = summary.get("blocked_sites")
        stuck = [f"{SITE_NAMES.get(s, s)}: {why}" for s, why in blocked.items()] if isinstance(blocked, dict) else []
        if not stuck and summary.get("safety_error"):
            stuck = [str(summary["safety_error"])]
        needs = sum(int(st.get("manual") or 0) + int(st.get("failed") or 0) for st in sites.values())
        if needs:
            stuck.append(f"{needs} job{'s' * (needs != 1)} could not be finished and went to Needs you")
        found = sum(int(st.get("discovered_new") or 0) for st in sites.values())
        done = [f"{SITE_NAMES.get(s, s)}: {int(st.get('applied') or 0)} marked as applied" for s, st in sites.items()]
        practice = run["mode"] != "live"
        seen.append({
            "name": "Scout and applier", "when": when(run["finished_at"]),
            "did": f"{'Practice run, nothing sent' if practice else 'Real run'}. {found} new jobs found. " + "; ".join(done),
            "stuck": stuck,
        })
    traces = (
        ("Researcher", "company_research", "*.md", "Saved company research. Files so far: {n}"),
        ("Checker", "documents/applications", "*/check_report.md", "Saved a check report. Reports so far: {n}"),
    )
    for name, folder, pattern, text in traces:
        files = [f for f in (root / folder).glob(pattern) if f.is_file() and f.name.lower() != "readme.md"]
        if files:
            newest = max(f.stat().st_mtime for f in files)
            stamp = datetime.fromtimestamp(newest).astimezone().isoformat()
            seen.append({"name": name, "when": when(stamp), "did": text.format(n=len(files)), "stuck": []})
    recorded = {"scout", "applier"} if run is not None else set()
    recorded |= {item["name"].lower() for item in seen}
    names = [p.stem.removeprefix("job-").replace("-", " ") for p in sorted((root / ".claude" / "agents").glob("job-*.md"))]
    silent = [n.replace("cv ", "CV ").replace("linkedin", "LinkedIn") for n in names if n not in recorded]
    return {"seen": seen, "silent": [n[:1].upper() + n[1:] for n in silent]}


# --- The app ---


def create_app(
    db_path: str | Path = "data/jobpilot.db",
    answers_path: str | Path = "data/answers.yaml",
    project_root: Path | None = None,
    max_attempts: int = 3,
    max_total_attempts: int = MAX_TOTAL_ATTEMPTS,
    config: dict[str, Any] | None = None,
) -> Flask:
    """Create the dashboard. Without a config the standard limits and sites are used."""
    app = Flask(__name__, template_folder="dashboard_files", static_folder="dashboard_files/static")
    app.config["MAX_CONTENT_LENGTH"] = 256 * 1024
    app.jinja_env.trim_blocks = app.jinja_env.lstrip_blocks = True
    root = Path(project_root or DEFAULT_PROJECT_ROOT)
    answers_file = resolve_path(answers_path, root)
    cfg = {"_project_root": str(root), "platforms": {s: {} for s in SITE_NAMES}, **(config or {})}
    cfg["candidate"] = {**(cfg.get("candidate") or {}), "answers_path": str(answers_file)}
    kits_root = (root / workflow_cfg(cfg)["kits_dir"]).resolve()
    resume_file = resolve_path(cfg["candidate"].get("resume_path", "data/resume.pdf"), root).resolve()
    tracker = JobTracker(db_path=db_path)
    db = tracker.db_path
    # A new one each start. Other websites cannot read this page, so they cannot know it.
    csrf_token = secrets.token_urlsafe(32)
    notices: dict[str, dict[str, Any]] = {}

    # --- Safety ---

    @app.before_request
    def only_from_this_dashboard() -> None:
        host = request.headers.get("Host", "").lower()
        if not re.fullmatch(rf"(?:{'|'.join(map(re.escape, _OWN_NAMES))})(?::\d{{1,5}})?", host):
            abort(403, "This dashboard only opens at http://127.0.0.1 on this computer.")
        if request.method in ("GET", "HEAD", "OPTIONS"):
            return
        if request.headers.get("Origin", "").lower() != f"http://{host}":
            abort(403, "This request did not come from the dashboard, so nothing was changed.")
        sent = request.headers.get("X-CSRF-Token") or request.form.get("csrf_token") or ""
        if not secrets.compare_digest(sent.encode(), csrf_token.encode()):
            abort(403, "This page is out of date, so nothing was changed. Open the dashboard again and retry.")

    @app.after_request
    def safe_headers(response: Response) -> Response:
        policy = "default-src 'none'; style-src 'self'; img-src 'self' data:; form-action 'self'; base-uri 'none'; "
        if response.mimetype == "application/pdf":
            policy = ""  # the browser's own PDF viewer needs its scripts and styles
        response.headers["Content-Security-Policy"] = policy + "frame-ancestors 'none'"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "same-origin"
        response.headers["Cross-Origin-Resource-Policy"] = "same-origin"
        response.headers["Cross-Origin-Opener-Policy"] = "same-origin"
        if request.endpoint != "static":
            response.headers["Cache-Control"] = "no-store"
        return response

    def problem(code: int, message: str) -> Any:
        if request.path.startswith("/api/"):
            return jsonify({"ok": False, "error": message}), code
        return render_template("error.html", message=message, code=code), code

    @app.errorhandler(HTTPException)
    def http_problem(exc: HTTPException) -> Any:
        plain = {
            404: "There is nothing here. The job may have left the list.",
            405: "This address only works through a button on the dashboard.",
            413: "That is too much text to save.",
            500: "Something went wrong. Nothing more was done.",
        }
        return problem(exc.code or 500, plain.get(exc.code or 500) or str(exc.description or "Something went wrong."))

    @app.errorhandler(sqlite3.Error)
    def db_problem(exc: sqlite3.Error) -> Any:
        app.logger.warning("Job list problem: %s", exc)
        return problem(503, "The job list is busy or cannot be read. Wait a moment, then try again.")

    @app.errorhandler(yaml.YAMLError)
    def answers_problem(exc: yaml.YAMLError) -> Any:
        app.logger.warning("Answers file problem at %s", getattr(exc, "problem_mark", None) and exc.problem_mark.line)
        return problem(500, "Your saved answers (answers.yaml) cannot be read. The file has a typing mistake in it.")

    # --- Small helpers ---

    def go(text: str, *lines: str, bad: bool = False, tab: str = "", kind: str = "") -> Any:
        """Back to the page with a message. The text is kept here, so that a link cannot put words on the page."""
        key = secrets.token_urlsafe(9)
        notices[key] = {"text": text, "lines": lines, "bad": bad}
        while len(notices) > 50:
            notices.pop(next(iter(notices)))
        return redirect(url_for("index", tab=tab or None, kind=kind if kind in KINDS else None, note=key), code=303)

    def used_up(job: dict[str, Any]) -> bool:
        return int(job["attempts"] or 0) >= max_attempts or int(job["attempts_total"] or 0) >= max_total_attempts

    def kit_file(job_id: int, what: str) -> Path | None:
        """A file from the kit prepared for this job. The path is made from the id alone."""
        path = (kits_root / f"job_{int(job_id)}" / KIT_FILES[what]).resolve()
        return path if path.is_relative_to(kits_root) and path.is_file() else None

    def started() -> set[int]:
        """Jobs whose Submit was started at any time: they may have arrived, whatever was saved later."""
        with approvals._connect(db) as conn:
            return {r["job_id"] for r in approvals._rows(conn, "daily_approvals", "submit_started_at != ''", ())}

    def maybe_sent(job: dict[str, Any]) -> bool:
        return approvals._may_have_been_sent(job) or job["id"] in started()

    def waiting_jobs() -> list[dict[str, Any]]:
        """Jobs that wait for you, and those that today's list left out, best score first."""
        clicked, held = started(), approvals.held_back(db, cfg)
        jobs = [j for s in ("manual", "failed") for j in tracker.list_jobs(status=s, limit=100000)]
        jobs += [j for j in map(tracker.get_job, held) if j]
        for job in jobs:
            place, job["reason"] = held.get(job["id"], ("", job["notes"] if job["status"] == "failed" else ""))
            job["kind"] = kind_of(job, approvals._may_have_been_sent(job) or job["id"] in clicked)
            if job["kind"] != "check" and place == approvals.WAITING:
                job["kind"] = "held"
            job["unconfirmed"] = job["kind"] == "check"
            # Those that can be marked as applied by hand, as mark_applied_by_hand decides it.
            job["yours"] = job["status"] in ("manual", "failed") or (
                job["status"] in approvals._READY and not approvals._may_have_been_sent(job)
                and not (job["id"] in clicked and live_run_active(db))
            )
            job["tries_used_up"] = job["status"] == "manual" and not job["unconfirmed"] and used_up(job)
        return sorted(jobs, key=lambda j: (-(j["score"] or 0), -j["id"]))

    def for_page(jobs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        for job in jobs:
            job["question"] = real_question(job) if job["status"] == "manual" else ""
            job["options"] = _options(job)
            kit = job["status"] == "manual" and not job["unconfirmed"]
            job["kit"] = [w for w in KIT_FILES if kit and kit_file(job["id"], w)]
        return jobs

    def cv_file(item: dict[str, Any]) -> Path | None:
        """The CV of a listed job: your general one, or one written for a job. Never any other file."""
        path = Path(item["cv_path"]).resolve()
        ours = path == resume_file or path.parent == (root / "data" / "resumes").resolve()
        return path if ours and path.suffix.lower() == ".pdf" and path.is_file() else None

    def todays_view() -> dict[str, Any]:
        day, saved = approvals._day(None), load_answers(answers_file, root)
        with approvals._connect(db) as conn:
            states = [r["state"] for r in approvals._rows(conn, "daily_approvals", "day = ?", (day,))]
        items = approvals.todays_list(db)
        for item in items:
            if item["stale"]:
                item["state"] = "stale"
            item["has_cv"], item["site_cv"] = cv_file(item) is not None, approvals.is_site_cv(item["cv_path"])
            item["cv_name"] = item["cv"].partition(": ")[2].removesuffix(f" ({item['cv_path']})")
        waiting = [i for i in items if i["state"] == "shown"]
        details = [
            (name.replace("_", " "), "hidden" if _SECRET_NAME_RE.search(name) else value if not is_fill_me(value) else "")
            for name, value in _flat(saved)
        ]
        return {
            "day": day, "items": items, "made": bool(states), "saved_answers": details,
            "waiting": waiting, "plain": [i for i in waiting if not i["warnings"]],
            "warned": [i for i in waiting if i["warnings"]],
            "approved": sum(i["state"] == "approved" for i in items),
            "stale": sum(i["state"] == "stale" for i in items),
            "removed": states.count("removed"),
            "notice": approvals.LINKEDIN_NOTICE if any(i["site"] == "linkedin" for i in items) else "",
        }

    def progress() -> list[dict[str, Any]]:
        out = []
        for site in cfg.get("platforms") or {}:
            limit, off = approvals.site_limit(cfg, site), approvals.switched_off(cfg, site)
            use = approvals.usage_today(db, site, config=cfg)
            sent = use["confirmed"] + use["unverified"]
            boxes = ["yes"] * use["confirmed"] + ["maybe"] * use["unverified"] + [""] * max(0, limit - sent)
            out.append({**use, "name": SITE_NAMES.get(site, site), "limit": limit, "off": off, "boxes": boxes,
                        "stopped": approvals.site_stopped(db, site)})
        return out

    def pages(jobs: list[Any]) -> tuple[list[Any], int, int]:
        last = max(1, -(-len(jobs) // _PER_PAGE))
        page = min(max(1, request.args.get("page", 1, type=int)), last)
        return jobs[(page - 1) * _PER_PAGE : page * _PER_PAGE], page, last

    app.jinja_env.filters.update(
        clean=clean, safe_url=safe_url, when=when, site=lambda s: SITE_NAMES.get(s, s),
        capfirst=lambda s: s[:1].upper() + s[1:],
        words=lambda s: str(s or "").replace("_", " ").strip().capitalize(),
    )

    @app.context_processor
    def for_every_page() -> dict[str, Any]:
        return {"csrf_token": csrf_token, "kinds": KINDS, "status_names": STATUS_NAMES, "unproven": is_unproven, "today_date": approvals._day(None)}

    # --- Pages ---

    @app.get("/")
    def index() -> Any:
        args = {k: (request.args.get(k) or "").strip() for k in ("tab", "status", "platform", "q", "kind")}
        tab = args["tab"] or ("jobs" if args["status"] or args["platform"] or args["q"] else "today")
        waiting = waiting_jobs()
        drafts = tracker.list_followup_drafts()
        counts = tracker.get_status_counts()
        by_kind = {k: [j for j in waiting if j["kind"] == k] for k in KINDS}
        base = {
            "tab": tab, "notice": notices.pop(request.args.get("note", ""), None), "total": counts["total"],
            "waiting_count": len(waiting) - len(by_kind["held"]), "drafts": drafts, "by_kind": by_kind,
        }
        if tab == "manual":
            kind = args["kind"] if args["kind"] in KINDS else ""
            shown, page, last = pages(by_kind[kind] if kind else [j for j in waiting if j["kind"] != "held"])
            return render_template(
                "needs.html", **base, kind=kind, jobs=for_page(shown), page=page, last=last, max_attempts=max_attempts
            )
        if tab == "followups":
            return render_template("followups.html", **base)
        if tab == "jobs":
            jobs = tracker.list_jobs(
                status=args["status"] or None, platform=args["platform"] or None, search=args["q"] or None, limit=100000
            )
            shown, page, last = pages(jobs)
            return render_template(
                "jobs.html", **base, jobs=shown, found=len(jobs), page=page, last=last, args=args,
                counts=tracker.get_status_counts(platform=args["platform"] or None), statuses=VALID_STATUSES,
                sites=list(dict.fromkeys([*SITE_NAMES, *(cfg.get("platforms") or {})])),
                top_skipped=tracker.get_top_skipped_reasons(limit=8),
            )
        return render_template(
            "today.html", **base, today=todays_view(), progress=progress(),
            top={k: for_page(jobs[:_TOP]) for k, jobs in by_kind.items()}, max_attempts=max_attempts,
            results=results(tracker, outcome_cfg(cfg)["no_response_days"]), agents=agents(tracker, root),
            jobs=tracker.list_jobs(limit=10),
        )

    @app.get("/today/<int:job_id>/cv")
    def todays_cv(job_id: int) -> Any:
        item = next((i for i in approvals.todays_list(db) if i["job_id"] == job_id), None)
        path = cv_file(item) if item else None
        if path is None:
            abort(404)
        return send_file(path, mimetype="application/pdf", download_name=f"cv_{job_id}.pdf", max_age=0)

    @app.get("/kit/<int:job_id>/<any(cv, letter, notes):what>")
    def kit(job_id: int, what: str) -> Any:
        job = tracker.get_job(job_id)
        path = kit_file(job_id, what) if job and job["status"] == "manual" else None
        if path is None:
            abort(404)
        if what == "cv":
            return send_file(path, mimetype="application/pdf", download_name=f"cv_{job_id}.pdf", max_age=0)
        return Response(clean(path.read_text(encoding="utf-8", errors="replace")), mimetype="text/plain")

    # --- Today's list. The record is the command line's own; nothing here starts a run ---

    @app.post("/today/build")
    def build_today() -> Any:
        count = len(approvals.propose(db, cfg))
        if not count:
            return go("No job is ready today.")
        return go(f"Today's list is ready: {count} job{'s' * (count != 1)}. Nothing was approved or sent.")

    @app.post("/today/approve")
    def approve_today() -> Any:
        if request.form.get("day") != approvals._day(None):
            return go("That list was from another day, so nothing was approved. This is today's.", bad=True)
        seen: dict[int, str] = {}
        for value in request.form.getlist("job"):
            job_id, _, shown = value.partition(":")
            if job_id.isascii() and job_id.isdigit() and len(job_id) < 12:
                seen[int(job_id)] = shown
        # More than one at a time is "approve all", which never covers a job with warnings.
        done = approvals.approve(db, list(seen), all_shown=len(seen) != 1, seen=seen)
        count = len(done["approved"])
        lines = [f"{(tracker.get_job(i) or {}).get('title') or 'Job'} ({i}): {why}" for i, why in done["refused"].items()]
        if not count:
            return go("Nothing was approved.", *lines, bad=True)
        return go(f"Approved {count} job{'s' * (count != 1)} for today. Nothing was sent.", *lines, bad=bool(lines))

    @app.post("/today/remove")
    def remove_today() -> Any:
        done = approvals.remove(db, [request.form.get("job_id", 0, type=int)])
        if not done:
            return go("That job is not on today's list any more.", bad=True)
        return go("Removed from today's list. It will not be sent today.")

    # --- What needs you ---

    def answer_job(job_id: int, question: str, answer: str) -> tuple[int, str, bool]:
        """Save your answer and free the job: (status code, message, was it put back in line)."""
        job = tracker.get_job(job_id) or {}
        if not question or not answer or is_fill_me(answer):
            return 400, "Please type an answer first.", False
        if len(answer) > _MAX_ANSWER:
            return 400, "That answer is too long to save.", False
        if job.get("status") != "manual" or str(job.get("missing_question") or "").strip() != question:
            return 409, "This job is not waiting for that question any more. Nothing was saved.", False
        if not real_question(job):
            return 400, "The real question could not be read from the site. Please open the job to see it.", False
        answers = load_answers(answers_file, root)
        try:
            choices = [str(choice) for choice in json.loads(job.get("question_options") or "[]")]
        except (TypeError, ValueError):
            choices = []
        save_manual_answer(answers, question, answer, choices)  # a choice from this form is not a general fact
        save_answers(answers, answers_file, root)
        note = " Your approved jobs need a new yes, because your answers changed." if approvals.approved_today(db) else ""
        if maybe_sent(job):
            return 200, "Answer saved. The job stays here, because it may already have been sent." + note, False
        if approvals.switched_off(cfg, str(job.get("platform") or "")):
            return 200, "Answer saved. The job stays here: its site is switched off in config.yaml." + note, False
        if used_up(job):
            tracker.reset_tries(job_id)  # your answer also opens a job whose tries had all been used
        if not requeue_job(tracker, job, f"Answered '{question}' via dashboard; re-queued"):
            return 200, "Answer saved. The job could not go back in line." + note, False
        tracker.grant_tries(job_id, question, max_total_attempts)
        return 200, "Answer saved. The job is back in line and has its tries back." + note, True

    @app.post("/answer-manual")
    def answer_manual_form() -> Any:
        form = request.form
        code, message, _ = answer_job(
            form.get("job_id", 0, type=int), (form.get("question") or "").strip(), (form.get("answer") or "").strip()
        )
        return go(message, bad=code != 200, tab="manual", kind=form.get("kind", ""))

    @app.post("/api/answer-manual")
    def api_answer_manual() -> Any:
        payload = request.get_json(silent=True)
        payload = payload if isinstance(payload, dict) else {}
        job_id = payload.get("job_id")
        job_id = job_id if isinstance(job_id, int) and 0 < job_id < 2**62 else 0
        code, message, requeued = answer_job(
            job_id, str(payload.get("question") or "").strip(), str(payload.get("answer") or "").strip()
        )
        body = {"ok": code == 200, "job_id": job_id, "requeued": requeued, "message": message}
        return jsonify(body if code == 200 else {**body, "error": message}), code

    @app.post("/reset-tries")
    def reset_tries() -> Any:
        """Give a job its tries back. It is not queued here: a later run decides that as usual."""
        job_id = request.form.get("job_id", 0, type=int)
        kind = request.form.get("kind", "")
        if job_id in started() or not tracker.reset_tries(job_id):
            return go("Its tries were not reset: it is not waiting, or it may already have been sent.", bad=True, tab="manual", kind=kind)
        job = tracker.get_job(job_id) or {}
        if is_retryable(job["notes"], job["missing_question"]):
            tracker.set_fields(job_id, lane="retry")  # "a later run may try again" is only said when one will
        return go("The job has its tries back.", tab="manual", kind=kind)

    @app.post("/applied-by-hand")
    def applied_by_hand() -> Any:
        form, kind = request.form, request.form.get("kind", "")
        tab = "" if form.get("tab") == "today" else "manual"
        if form.get("sure") != "yes":
            return go("Nothing was saved. Please confirm that the application was sent.", bad=True, tab=tab, kind=kind)
        try:
            done = mark_applied_by_hand(tracker, form.get("job_id", 0, type=int), form.get("day") or "")
        except ValueError as exc:
            return go("Nothing was saved.", str(exc), bad=True, tab=tab, kind=kind)
        job = tracker.get_job(done["job_id"]) or {}
        return go(f"Saved as applied on {done['applied_at'][:10]}: {job.get('title')}. It left this list.", tab=tab, kind=kind)

    @app.post("/followup-action")
    def followup_action() -> Any:
        email_id, action = request.form.get("email_id", 0, type=int), request.form.get("action")
        if action not in ("followup_approved", "dismissed") or email_id not in {d["id"] for d in tracker.list_followup_drafts()}:
            return go("That draft is not waiting any more.", bad=True, tab="followups")
        tracker.update_followup_status(email_id, action)
        text = "Draft approved. It was not sent." if action == "followup_approved" else "Draft dismissed."
        return go(text, tab="followups")

    # --- The job API: for reading, without letters, answers or anything secret ---

    @app.get("/api/jobs")
    def api_jobs() -> Any:
        hide = _hider(load_answers(answers_file, root))
        personal = {"match_reason", "notes", "missing_question"}

        def public(job: dict[str, Any]) -> dict[str, Any]:
            own = _flat(load_review_answers(job)) if job.get("review_answers") else []
            hide_own = _hider({f"answer {n}": v for n, (_, v) in enumerate(own)}) if own else str
            out = {k: hide_own(hide(job.get(k))) if k in personal else job.get(k) for k in _API_FIELDS}
            return {**out, "url": _url_without_secrets(job["url"]), "company_url": _url_without_secrets(job["company_url"])}

        status, platform, search = ((request.args.get(k) or "").strip() or None for k in ("status", "platform", "q"))
        drafts = [
            {
                "id": d["id"], "job_id": d["job_id"], "company": d["company"], "job_title": d["job_title"],
                "job_url": _url_without_secrets(d["job_url"]), "recruiter_email": d["recruiter_email"],
                "followup_subject": hide(d["followup_subject"]), "followup_body": hide(d["followup_body"]),
            }
            for d in tracker.list_followup_drafts()
        ]
        skipped = [{**s, "sample_reason": hide(s["sample_reason"])} for s in tracker.get_top_skipped_reasons(limit=10)]
        return jsonify(
            {
                "counts": tracker.get_status_counts(platform=platform), "top_skipped": skipped,
                "manual_jobs": [{**public(j), "kind": j["kind"], "tries_used_up": j["tries_used_up"]} for j in waiting_jobs() if j["kind"] != "held"],
                "followup_drafts": drafts,
                "jobs": [public(j) for j in tracker.list_jobs(status=status, platform=platform, search=search)],
            }
        )

    return app


def run_dashboard(config: dict[str, Any], port: int | None = None) -> None:
    """Start the dashboard on this computer only, whatever FLASK_HOST says."""
    root = Path(config.get("_project_root", DEFAULT_PROJECT_ROOT))
    load_env(root)
    storage_cfg = config.get("storage") or {}
    cand_cfg = config.get("candidate") or {}
    wf = workflow_cfg(config)
    app = create_app(
        db_path=resolve_path(storage_cfg.get("db_path", "data/jobpilot.db"), root),
        answers_path=resolve_path(cand_cfg.get("answers_path", "data/answers.yaml"), root), project_root=root,
        max_attempts=wf["max_attempts"], max_total_attempts=wf["max_total_attempts"], config=config,
    )
    app.run(host=HOST, port=int(port or os.getenv("FLASK_PORT", "5000")), debug=False)
