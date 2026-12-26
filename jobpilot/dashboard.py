"""Flask dashboard for JobPilot v2: tracker, skip analytics, 'Needs your answer', and follow-ups."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from flask import Flask, jsonify, redirect, render_template_string, request, url_for

from jobpilot.config import DEFAULT_PROJECT_ROOT, load_answers, load_env, resolve_path, save_answers
from jobpilot.forms import save_manual_answer
from jobpilot.tracker import VALID_STATUSES, JobTracker

_DASHBOARD_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>JobPilot v2 Dashboard</title>
  <style>
    :root {
      --bg: #0f172a;
      --surface: #1e293b;
      --border: #334155;
      --text: #e2e8f0;
      --muted: #94a3b8;
      --accent: #38bdf8;
      --ok: #22c55e;
      --warn: #f59e0b;
      --err: #ef4444;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      padding: 24px;
    }
    .container { max-width: 1380px; margin: 0 auto; }
    header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 16px; flex-wrap: wrap; gap: 12px; }
    h1 { margin: 0; font-size: 1.6rem; }
    .subtitle { color: var(--muted); font-size: 0.9rem; }
    .tabs { display: flex; gap: 8px; margin-bottom: 18px; border-bottom: 1px solid var(--border); padding-bottom: 10px; }
    .tab {
      padding: 8px 14px;
      border-radius: 8px;
      text-decoration: none;
      color: var(--muted);
      background: var(--surface);
      border: 1px solid var(--border);
      font-weight: 600;
      font-size: 0.9rem;
    }
    .tab.active { background: var(--accent); color: #0f172a; border-color: var(--accent); }
    .badge-count {
      display: inline-block;
      margin-left: 6px;
      padding: 1px 7px;
      border-radius: 999px;
      font-size: 0.78rem;
      background: rgba(15, 23, 42, 0.25);
    }
    .cards {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(125px, 1fr));
      gap: 10px;
      margin-bottom: 18px;
    }
    .card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 12px 14px;
    }
    .card .label { font-size: 0.76rem; text-transform: uppercase; color: var(--muted); letter-spacing: 0.04em; }
    .card .val { font-size: 1.55rem; font-weight: 700; margin-top: 4px; }
    .panel {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 14px 16px;
      margin-bottom: 18px;
    }
    .panel h3 { margin: 0 0 10px 0; font-size: 1rem; }
    .skip-list { display: flex; flex-wrap: wrap; gap: 10px; }
    .skip-chip {
      background: var(--bg);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 8px 12px;
      font-size: 0.85rem;
    }
    form.filters {
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
      background: var(--surface);
      border: 1px solid var(--border);
      padding: 12px;
      border-radius: 10px;
      margin-bottom: 18px;
    }
    select, input[type="text"], textarea, button, a.btn {
      background: var(--bg);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 8px 12px;
      font-size: 0.9rem;
    }
    button.primary { background: var(--accent); color: #0f172a; border-color: var(--accent); font-weight: 600; cursor: pointer; }
    button.warn { background: rgba(245, 158, 11, 0.2); color: #fbbf24; border-color: rgba(245, 158, 11, 0.4); cursor: pointer; }
    a.btn { text-decoration: none; display: inline-flex; align-items: center; }
    table {
      width: 100%;
      border-collapse: collapse;
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 10px;
      overflow: hidden;
      font-size: 0.9rem;
    }
    th, td { padding: 10px 12px; border-bottom: 1px solid var(--border); text-align: left; vertical-align: top; }
    th { background: #162033; color: var(--muted); font-weight: 600; font-size: 0.8rem; text-transform: uppercase; }
    tr:hover td { background: rgba(56, 189, 248, 0.05); }
    a.job-link { color: var(--accent); text-decoration: none; font-weight: 600; }
    a.job-link:hover { text-decoration: underline; }
    .pill {
      display: inline-block;
      padding: 2px 8px;
      border-radius: 999px;
      font-size: 0.78rem;
      font-weight: 600;
      border: 1px solid var(--border);
    }
    .pill-applied { background: rgba(34, 197, 94, 0.15); color: #4ade80; border-color: rgba(34, 197, 94, 0.35); }
    .pill-dry_run_ok { background: rgba(56, 189, 248, 0.15); color: #7dd3fc; border-color: rgba(56, 189, 248, 0.35); }
    .pill-manual { background: rgba(245, 158, 11, 0.15); color: #fbbf24; border-color: rgba(245, 158, 11, 0.35); }
    .pill-failed { background: rgba(239, 68, 68, 0.15); color: #f87171; border-color: rgba(239, 68, 68, 0.35); }
    .pill-skipped { color: var(--muted); }
    .notes { color: var(--muted); font-size: 0.84rem; max-width: 340px; }
    .manual-card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 16px;
      margin-bottom: 14px;
    }
    .manual-form { display: flex; gap: 10px; margin-top: 10px; flex-wrap: wrap; }
    .manual-form input[type="text"] { flex: 1; min-width: 260px; }
    .flash {
      background: rgba(34, 197, 94, 0.15);
      border: 1px solid rgba(34, 197, 94, 0.4);
      color: #4ade80;
      padding: 10px 14px;
      border-radius: 8px;
      margin-bottom: 14px;
    }
  </style>
</head>
<body>
  <div class="container">
    <header>
      <div>
        <h1>JobPilot v2 Dashboard</h1>
        <div class="subtitle">Local automated job-search &amp; application tracker</div>
      </div>
      <div class="subtitle">Showing {{ jobs|length }} tracked job(s)</div>
    </header>

    {% if flash_msg %}
    <div class="flash">{{ flash_msg }}</div>
    {% endif %}

    <div class="tabs">
      <a class="tab {% if active_tab == 'jobs' %}active{% endif %}" href="/?tab=jobs">All Jobs <span class="badge-count">{{ counts.total }}</span></a>
      <a class="tab {% if active_tab == 'manual' %}active{% endif %}" href="/?tab=manual">Needs your answer <span class="badge-count">{{ manual_jobs|length }}</span></a>
      <a class="tab {% if active_tab == 'followups' %}active{% endif %}" href="/?tab=followups">Follow-up Drafts <span class="badge-count">{{ followup_drafts|length }}</span></a>
    </div>

    {% if active_tab == 'manual' %}
      <div class="panel">
        <h3>Jobs Needing Your Answer</h3>
        <div class="subtitle">Type an answer once to save it to <code>data/answers.yaml</code> for future jobs and re-queue this job.</div>
      </div>
      {% for job in manual_jobs %}
      <div class="manual-card">
        <div>
          <a class="job-link" href="{{ job.url }}" target="_blank" rel="noopener noreferrer">{{ job.title }}</a>
          <span class="subtitle"> &mdash; {{ job.company or 'Unknown company' }} ({{ job.platform }})</span>
        </div>
        <div style="margin-top: 8px;">
          <strong>Question / Blocker:</strong>
          <span>{{ job.missing_question or job.notes or 'Manual input required' }}</span>
        </div>
        {% if job.notes and job.missing_question %}
        <div class="subtitle" style="margin-top: 4px;">Detail: {{ job.notes }}</div>
        {% endif %}
        <form class="manual-form" method="post" action="/answer-manual">
          <input type="hidden" name="job_id" value="{{ job.id }}" />
          <input type="hidden" name="question" value="{{ job.missing_question or job.notes }}" />
          <input type="text" name="answer" placeholder="Type your real answer (saved to answers.yaml)..." required />
          <button type="submit" class="primary">Save to answers.yaml &amp; Re-queue</button>
        </form>
      </div>
      {% else %}
      <div class="panel" style="text-align:center; color: var(--muted); padding: 28px;">
        No manual jobs waiting for your answer right now.
      </div>
      {% endfor %}

    {% elif active_tab == 'followups' %}
      <div class="panel">
        <h3>7-Day Recruiter Follow-up Drafts (Queued for Your Approval)</h3>
        <div class="subtitle">Follow-ups are drafted automatically after 7 days with no reply and never auto-sent.</div>
      </div>
      {% for f in followup_drafts %}
      <div class="manual-card">
        <div><strong>To:</strong> {{ f.recruiter_email }} &mdash; <a class="job-link" href="{{ f.job_url }}" target="_blank">{{ f.job_title }}</a> ({{ f.company }})</div>
        <div style="margin-top: 6px;"><strong>Subject:</strong> {{ f.followup_subject }}</div>
        <pre style="white-space: pre-wrap; background: var(--bg); padding: 10px; border-radius: 6px; border: 1px solid var(--border);">{{ f.followup_body }}</pre>
        <form method="post" action="/followup-action" style="display:flex; gap:10px;">
          <input type="hidden" name="email_id" value="{{ f.id }}" />
          <button type="submit" name="action" value="followup_approved" class="primary">Mark Approved</button>
          <button type="submit" name="action" value="dismissed" class="warn">Dismiss</button>
        </form>
      </div>
      {% else %}
      <div class="panel" style="text-align:center; color: var(--muted); padding: 28px;">
        No 7-day follow-up drafts queued yet.
      </div>
      {% endfor %}

    {% else %}
      <div class="cards">
        <div class="card"><div class="label">Total</div><div class="val">{{ counts.total }}</div></div>
        {% for st in statuses %}
        <div class="card"><div class="label">{{ st }}</div><div class="val">{{ counts[st] }}</div></div>
        {% endfor %}
      </div>

      {% if top_skipped %}
      <div class="panel">
        <h3>Top Skipped Reasons (Outcome Learning)</h3>
        <div class="skip-list">
          {% for item in top_skipped %}
          <div class="skip-chip">
            <strong>{{ item.category }}</strong>: {{ item.count }}
            <div class="subtitle">{{ item.sample_reason[:90] }}</div>
          </div>
          {% endfor %}
        </div>
      </div>
      {% endif %}

      <form class="filters" method="get" action="/">
        <input type="hidden" name="tab" value="jobs" />
        <select name="platform">
          <option value="">All platforms</option>
          {% for p in ['linkedin', 'naukri', 'wellfound'] %}
          <option value="{{ p }}" {% if selected_platform == p %}selected{% endif %}>{{ p|capitalize }}</option>
          {% endfor %}
        </select>
        <select name="status">
          <option value="">All statuses</option>
          {% for st in statuses %}
          <option value="{{ st }}" {% if selected_status == st %}selected{% endif %}>{{ st }}</option>
          {% endfor %}
        </select>
        <input type="text" name="q" value="{{ search_q }}" placeholder="Search title, company, location, notes..." style="flex:1; min-width: 220px;" />
        <button type="submit" class="primary">Filter</button>
        <a class="btn" href="/">Reset</a>
      </form>

      <table>
        <thead>
          <tr>
            <th>ID</th>
            <th>Platform</th>
            <th>Role &amp; Company</th>
            <th>Location</th>
            <th>Score</th>
            <th>Exp</th>
            <th>Status</th>
            <th>Recruiter Email</th>
            <th>Notes</th>
          </tr>
        </thead>
        <tbody>
          {% for job in jobs %}
          <tr>
            <td>{{ job.id }}</td>
            <td>{{ job.platform }}</td>
            <td>
              <a class="job-link" href="{{ job.url }}" target="_blank" rel="noopener noreferrer">{{ job.title }}</a>
              <div class="subtitle">{{ job.company or '—' }}</div>
            </td>
            <td>{{ job.location or '—' }}</td>
            <td>{% if job.score is not none %}{{ job.score }}/100{% else %}—{% endif %}</td>
            <td>{% if job.years_required is not none %}{{ job.years_required }}y{% else %}—{% endif %}</td>
            <td><span class="pill pill-{{ job.status }}">{{ job.status }}</span></td>
            <td>{{ job.recruiter_email or '—' }}</td>
            <td class="notes">{{ job.notes or job.match_reason or '—' }}</td>
          </tr>
          {% else %}
          <tr>
            <td colspan="9" style="text-align:center; color: var(--muted); padding: 28px;">
              No tracked jobs match the selected filters yet.
            </td>
          </tr>
          {% endfor %}
        </tbody>
      </table>
    {% endif %}
  </div>
</body>
</html>
"""


def create_app(
    db_path: str | Path = "data/jobpilot.db",
    answers_path: str | Path = "data/answers.yaml",
    project_root: Path | None = None,
) -> Flask:
    """Create and configure the Flask v2 dashboard app."""
    app = Flask(__name__)
    root = project_root or DEFAULT_PROJECT_ROOT
    tracker = JobTracker(db_path=db_path)

    @app.get("/")
    def index() -> str:
        active_tab = (request.args.get("tab") or "jobs").strip()
        status = (request.args.get("status") or "").strip() or None
        platform = (request.args.get("platform") or "").strip() or None
        search_q = (request.args.get("q") or "").strip()
        flash_msg = (request.args.get("msg") or "").strip()

        counts = tracker.get_status_counts(platform=platform)
        jobs = tracker.list_jobs(status=status, platform=platform, search=search_q or None)
        manual_jobs = tracker.list_manual_jobs()
        followup_drafts = tracker.list_followup_drafts()
        top_skipped = tracker.get_top_skipped_reasons(limit=8)

        return render_template_string(
            _DASHBOARD_HTML,
            active_tab=active_tab,
            counts=counts,
            jobs=jobs,
            manual_jobs=manual_jobs,
            followup_drafts=followup_drafts,
            top_skipped=top_skipped,
            statuses=VALID_STATUSES,
            selected_status=status or "",
            selected_platform=platform or "",
            search_q=search_q,
            flash_msg=flash_msg,
        )

    @app.post("/answer-manual")
    def answer_manual_form() -> Any:
        job_id = int(request.form.get("job_id", "0"))
        question = (request.form.get("question") or "").strip()
        answer = (request.form.get("answer") or "").strip()
        if job_id and question and answer:
            ans_dict = load_answers(answers_path, root)
            save_manual_answer(ans_dict, question, answer)
            save_answers(ans_dict, answers_path, root)
            tracker.update_status(
                job_id,
                status="queued",
                notes=f"Answered '{question}' via dashboard; re-queued",
                missing_question="",
            )
            return redirect(url_for("index", tab="manual", msg=f"Saved answer for job #{job_id} and re-queued."))
        return redirect(url_for("index", tab="manual", msg="Please provide a valid non-empty answer."))

    @app.post("/api/answer-manual")
    def api_answer_manual() -> Any:
        payload = request.get_json(silent=True) or {}
        job_id = int(payload.get("job_id", 0))
        question = str(payload.get("question", "")).strip()
        answer = str(payload.get("answer", "")).strip()
        if not (job_id and question and answer):
            return jsonify({"ok": False, "error": "job_id, question, and answer are required"}), 400
        ans_dict = load_answers(answers_path, root)
        save_manual_answer(ans_dict, question, answer)
        saved_file = save_answers(ans_dict, answers_path, root)
        tracker.update_status(
            job_id,
            status="queued",
            notes=f"Answered '{question}' via dashboard; re-queued",
            missing_question="",
        )
        return jsonify({"ok": True, "job_id": job_id, "answers_path": str(saved_file)})

    @app.post("/followup-action")
    def followup_action() -> Any:
        email_id = int(request.form.get("email_id", "0"))
        action = (request.form.get("action") or "").strip()
        if email_id and action in ("followup_approved", "dismissed"):
            tracker.update_followup_status(email_id, action)
        return redirect(url_for("index", tab="followups", msg=f"Updated follow-up #{email_id} -> {action}"))

    @app.get("/api/jobs")
    def api_jobs() -> Any:
        status = (request.args.get("status") or "").strip() or None
        platform = (request.args.get("platform") or "").strip() or None
        search_q = (request.args.get("q") or "").strip() or None
        return jsonify(
            {
                "counts": tracker.get_status_counts(platform=platform),
                "top_skipped": tracker.get_top_skipped_reasons(limit=10),
                "manual_jobs": tracker.list_manual_jobs(),
                "followup_drafts": tracker.list_followup_drafts(),
                "jobs": tracker.list_jobs(status=status, platform=platform, search=search_q),
            }
        )

    return app


def run_dashboard(config: dict[str, Any], port: int | None = None) -> None:
    """Start the local Flask dashboard server."""
    root = Path(config.get("_project_root", DEFAULT_PROJECT_ROOT))
    load_env(root)
    storage_cfg = config.get("storage") or {}
    cand_cfg = config.get("candidate") or {}
    db_path = resolve_path(storage_cfg.get("db_path", "data/jobpilot.db"), root)
    answers_path = resolve_path(cand_cfg.get("answers_path", "data/answers.yaml"), root)
    host = os.getenv("FLASK_HOST", "127.0.0.1")
    resolved_port = int(port or os.getenv("FLASK_PORT", "5000"))
    app = create_app(db_path=db_path, answers_path=answers_path, project_root=root)
    app.run(host=host, port=resolved_port, debug=False)
