"""Self-training Q&A memory: learns from user answers, saves to answers.yaml, and requeues manual jobs."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import yaml

from jobpilot.config import DEFAULT_PROJECT_ROOT, get_exclude_terms, load_answers, resolve_path
from jobpilot.roles import configured_roles
from jobpilot.forms import FormAnswerer, is_placeholder_question, normalize_question_key, note_choice
from jobpilot.logger import get_logger
from jobpilot.resume_parser import load_profile
from jobpilot.tracker import JobTracker

logger = get_logger("self_trainer")


def save_learned_answer(
    answers_path: Path,
    question: str,
    answer: str,
    form_answerer: FormAnswerer | None = None,
    options: list[str] | None = None,
) -> str:
    """Persist a learned question->answer mapping into data/answers.yaml (custom_questions).

    Returns "" when nothing was saved. An answer to "Enter text ..." belongs to a question nobody could read,
    and saved it would be given to the next unreadable one. `options` are the choices the form offered: an
    answer picked from them is saved as such and does not replace the fact on other forms.
    """
    if is_placeholder_question(question):
        logger.warning("Not learned: %r is only a placeholder, not a question", question)
        return ""
    clean_q = normalize_question_key(question)
    clean_a = (answer or "").strip()
    if not clean_q or not clean_a:
        return ""

    data: dict[str, Any] = {}
    if answers_path.exists():
        loaded = yaml.safe_load(answers_path.read_text(encoding="utf-8")) or {}
        if isinstance(loaded, dict):
            data = loaded

    custom = data.get("custom_questions")
    if not isinstance(custom, dict):
        custom = {}
    custom[clean_q] = clean_a
    data["custom_questions"] = custom
    note_choice(data, question, clean_a, options)

    answers_path.parent.mkdir(parents=True, exist_ok=True)
    answers_path.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")

    if form_answerer is not None:
        if not isinstance(form_answerer.answers.get("custom_questions"), dict):
            form_answerer.answers["custom_questions"] = {}
        form_answerer.answers["custom_questions"][clean_q] = clean_a
        note_choice(form_answerer.answers, question, clean_a, options)

    logger.info("Learned new Q&A into %s: %r -> %r", answers_path, clean_q, clean_a)
    return clean_a


def ask_user_if_interactive(
    question: str,
    answers_path: Path,
    form_answerer: FormAnswerer | None = None,
    job_context: dict[str, Any] | None = None,
    options: list[str] | None = None,
) -> str | None:
    """Prompt the user in an interactive terminal for a missing answer and learn it permanently."""
    q = (question or "").strip()
    if is_placeholder_question(q):
        return None
    if not (sys.stdin and sys.stdin.isatty()):
        return None

    job_label = ""
    if job_context:
        job_label = f" (for {job_context.get('title', '')} at {job_context.get('company', '')})"
    print(f"\n[JobPilot Needs Your Answer]{job_label}")
    print(f"  Question: {q}")
    _show_choices(options)
    try:
        resp = input("  Your answer (or press Enter to skip): ").strip()
    except (EOFError, KeyboardInterrupt):
        return None
    if not resp:
        return None
    return save_learned_answer(answers_path, q, resp, form_answerer=form_answerer, options=options)


def _show_choices(options: list[str] | None) -> None:
    if options:
        print("  The form offers: " + " | ".join(options))


def _choices(job: dict[str, Any]) -> list[str]:
    try:
        found = json.loads(job.get("question_options") or "[]")
    except ValueError:
        return []
    return [str(o) for o in found] if isinstance(found, list) else []


def collect_pending_questions(tracker: JobTracker, limit: int = 100) -> list[dict[str, Any]]:
    """Return deduplicated pending missing_question items from manual jobs."""
    seen: dict[str, dict[str, Any]] = {}
    for job in tracker.list_manual_jobs(limit=limit):
        q = (job.get("missing_question") or "").strip()
        if is_placeholder_question(q):  # no question to ask you about
            continue
        norm = normalize_question_key(q)
        if norm not in seen:
            seen[norm] = {
                "question": q,
                "norm_key": norm,
                "count": 1,
                "options": [],
                "jobs": [],
                "sample_job": f"{job.get('title', '')} ({job.get('company', '')})",
            }
        else:
            seen[norm]["count"] += 1
        seen[norm]["jobs"].append(job)
        seen[norm]["options"] += [o for o in _choices(job) if o not in seen[norm]["options"]]
    return sorted(seen.values(), key=lambda x: x["count"], reverse=True)


def run_interactive_training(config: dict[str, Any]) -> dict[str, Any]:
    """Interactively ask pending manual questions, save to answers.yaml, and requeue jobs."""
    from jobpilot.engine import requeue_resolved_manual_jobs

    root = Path(config.get("_project_root", DEFAULT_PROJECT_ROOT))
    cand_cfg = config.get("candidate") or {}
    db_path = resolve_path((config.get("storage") or {}).get("db_path", "data/jobpilot.db"), root)
    profile_path = resolve_path(cand_cfg.get("profile_path", "data/profile.json"), root)
    answers_path = resolve_path(cand_cfg.get("answers_path", "data/answers.yaml"), root)

    tracker = JobTracker(db_path=db_path)
    profile = load_profile(profile_path)
    answers = load_answers(answers_path, root)
    fa = FormAnswerer(answers=answers, profile=profile, exclude_terms=get_exclude_terms(config), roles=configured_roles(config))

    pending = collect_pending_questions(tracker, limit=500)
    learned = 0
    if not pending:
        print("[JobPilot Train] No pending missing questions in manual queue.")
    else:
        print(f"\n[JobPilot Train] Found {len(pending)} unique unanswered question(s):")
        for item in pending:
            print(f"\n  [{item['count']} job(s)] e.g. {item['sample_job']}")
            print(f"  Question: {item['question']}")
            _show_choices(item["options"])
            if not (sys.stdin and sys.stdin.isatty()):
                continue
            try:
                ans = input("  Answer (Enter to skip, 'q' to quit): ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if ans.lower() == "q":
                break
            if ans and save_learned_answer(answers_path, item["question"], ans, form_answerer=fa, options=item["options"]):
                learned += 1
                still = sum(not fa.can_answer(item["question"], _choices(job) or None, job) for job in item["jobs"])
                if still:
                    print(f"  Saved, but it does not fit the form of {still} of these jobs. Please open those yourself.")

    requeued = requeue_resolved_manual_jobs(tracker, fa, config=config)
    print(f"\n[JobPilot Train] Learned {learned} answer(s); re-queued {requeued} manual job(s).")
    return {"pending_questions": len(pending), "learned": learned, "requeued": requeued}
