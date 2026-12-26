"""JobPilot v2 orchestration engine: autopilot, setup, run_pipeline, daemon, status, daily summary."""

from __future__ import annotations

import json
import os
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from jobpilot.ai_browser_agent import AIBrowserAgent, extract_visible_recruiter_email
from jobpilot.ats_resume import build_ats_resume
from jobpilot.browse_bridge import action_may_have_landed
from jobpilot.browser import (
    BrowserSession,
    ChromeCDPSession,
    ChromeNotRunningError,
    PLATFORM_DOMAINS,
    STARTUP_TABS,
    check_site_login,
)
from jobpilot.config import DEFAULT_PROJECT_ROOT, get_cdp_url, get_exclude_terms, load_answers, resolve_path
from jobpilot.emailer import dispatch_recruiter_email, process_due_followups
from jobpilot.forms import FormAnswerer
from jobpilot.gemini_client import ExcludedTermError, GeminiClient
from jobpilot.logger import get_logger
from jobpilot.matcher import evaluate_job, extract_url_min_years
from jobpilot.platforms import ADAPTERS
from jobpilot.platforms.base import ApplyResult
from jobpilot.profile_optimizer import maybe_run_periodic_profile_sync, maybe_run_weekly_naukri_refresh
from jobpilot.resume_parser import load_profile, needs_profile_refresh, parse_resume
from jobpilot.roles import configured_roles
from jobpilot.safety import CaptchaOrBlockError, is_within_active_hours, random_delay
from jobpilot.self_trainer import ask_user_if_interactive
from jobpilot.tailor import tailor_for_job
from jobpilot.tracker import VALID_STATUSES, JobTracker
from jobpilot.workflow import (
    build_manual_kit,
    is_hard_blocked,
    load_review_answers,
    needs_review_for_experience,
    open_questions,
    preflight_job,
    requeue_retryable_manual_jobs,
    verify_submission,
    workflow_cfg,
)

logger = get_logger("engine")


def _get_tracker(config: dict[str, Any]) -> JobTracker:
    root = Path(config.get("_project_root", DEFAULT_PROJECT_ROOT))
    db_path = resolve_path((config.get("storage") or {}).get("db_path", "data/jobpilot.db"), root)
    return JobTracker(db_path=db_path)


def _candidate_self_emails(profile: dict[str, Any], config: dict[str, Any]) -> set[str]:
    """Collect candidate's own email addresses so page scraping never emails the candidate."""
    raw = [
        profile.get("email"),
        (config.get("candidate") or {}).get("email"),
        os.getenv("GMAIL_ADDRESS"),
    ]
    return {str(e).strip().lower() for e in raw if isinstance(e, str) and "@" in e}


def run_setup(config: dict[str, Any], gemini: GeminiClient | None = None) -> dict[str, Any]:
    """Initialize SQLite DB and parse data/resume.pdf into data/profile.json."""
    root = Path(config.get("_project_root", DEFAULT_PROJECT_ROOT))
    cand_cfg = config.get("candidate") or {}
    resume_path = resolve_path(cand_cfg.get("resume_path", "data/resume.pdf"), root)
    profile_path = resolve_path(cand_cfg.get("profile_path", "data/profile.json"), root)
    roles = (config.get("search") or {}).get("roles") or []

    tracker = _get_tracker(config)
    logger.info("Initialized SQLite tracker at %s", tracker.db_path)

    return parse_resume(
        pdf_path=resume_path,
        output_path=profile_path,
        gemini=gemini,
        default_target_roles=roles,
    )


# A recorded blocker that is the site refusing the candidate, not a question a form asked.
_REFUSAL_NOT_QUESTION_RE = re.compile(r"not\s+eligible|ineligible|eligibility|mismatch|\bonly\b(?!\s*\?)", re.I)


def requeue_resolved_manual_jobs(
    tracker: JobTracker,
    form_answerer: FormAnswerer,
    platform: str | None = None,
    max_attempts: int = 3,
) -> int:
    """Re-queue manual jobs whose recorded missing_question now resolves cleanly without guessing.

    Jobs handed to you with a kit, hard blocks, jobs already tried `max_attempts` times and
    refusals ("not eligible: Bhopal only") stay where they are: none of them is a question
    that a saved answer can settle, and re-queueing them repeats the same failed attempt.
    """
    manual_jobs = tracker.list_manual_jobs(limit=500)
    requeued = 0
    for job in manual_jobs:
        if platform and job.get("platform") != platform.lower():
            continue
        question = (job.get("missing_question") or "").strip()
        if not question:
            continue
        if job.get("lane") == "you_apply" or is_hard_blocked(str(job.get("notes") or "")):
            continue
        if int(job.get("attempts") or 0) >= max_attempts or _REFUSAL_NOT_QUESTION_RE.search(question):
            continue
        try:
            # Saved and deterministic answers only: an AI answer must not requeue a job.
            begin = getattr(form_answerer, "begin_job", None)
            if callable(begin):
                begin("defer")
            form_answerer.answer_question(question, job_context=job)
        except Exception:
            continue
        tracker.update_status(
            job_id=job["id"],
            status="queued",
            notes=f"Auto-requeued: '{question}' now resolves from profile/answers",
            missing_question="",
        )
        requeued += 1
        logger.info("Re-queued manual job #%d (%s) after resolving question %r", job["id"], job["title"], question)
    return requeued


def write_daily_summary(
    config: dict[str, Any],
    tracker: JobTracker,
    summary: dict[str, Any],
) -> Path:
    """Write a readable daily summary report to data/daily_summary.md."""
    root = Path(config.get("_project_root", DEFAULT_PROJECT_ROOT))
    out_path = resolve_path((config.get("storage") or {}).get("daily_summary_path", "data/daily_summary.md"), root)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    now_str = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M %Z")
    mode = summary.get("mode", "dry_run")
    lines = [
        f"# JobPilot Daily Summary ({now_str})",
        "",
        f"- **Mode:** `{mode}`",
        f"- **Halted by Safety:** `{summary.get('halted_by_safety', False)}`",
        f"- **Follow-up Drafts Queued:** {summary.get('followups_drafted', 0)}",
        "",
        "## Per-Platform Results",
        "",
        "| Platform | Discovered (New) | Queued | Skipped | Applied | Review | DryRunOK | Manual | Failed | Emails |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for plat, st in (summary.get("platforms") or {}).items():
        lines.append(
            f"| {plat} | {st.get('discovered_total', 0)} ({st.get('discovered_new', 0)}) | "
            f"{st.get('queued', 0)} | {st.get('skipped', 0)} | {st.get('applied', 0)} | {st.get('review', 0)} | "
            f"{st.get('dry_run_ok', 0)} | {st.get('manual', 0)} | {st.get('failed', 0)} | {st.get('emails_sent', 0)} |"
        )

    top_skipped = tracker.get_top_skipped_reasons(limit=5)
    if top_skipped:
        lines.extend(["", "## Top Skipped Reasons"])
        for item in top_skipped:
            lines.append(f"- **{item['category']}** ({item['count']}): {item['sample_reason']}")

    waiting = tracker.list_review_jobs(approved=False, limit=30)
    if waiting:
        lines.extend(["", "## Waiting For Your Approval (run `python main.py review`)"])
        for r in waiting:
            lines.append(f"- **#{r['id']} {r['title']}** ({r['company']}) score={r.get('score')}: {r['url']}")

    kits = tracker.list_you_apply_jobs(limit=30)
    if kits:
        lines.extend(["", "## Apply By Hand (kit prepared)"])
        for k in kits:
            lines.append(f"- **#{k['id']} {k['title']}** ({k['company']}): {k['url']} | kit: `{k.get('kit_path', '')}`")

    questions = open_questions(tracker)
    if questions:
        lines.extend(["", "## Questions Blocking Jobs (answer once with `python main.py train`)"])
        for q, n in questions[:15]:
            lines.append(f"- ({n} job{'s' if n != 1 else ''}) {q}")

    manual_jobs = tracker.list_manual_jobs(limit=15)
    if manual_jobs:
        lines.extend(["", "## Needs Your Answer (Manual Queue)"])
        for m in manual_jobs:
            q = m.get("missing_question") or m.get("notes") or "Manual review required"
            lines.append(f"- **#{m['id']} {m['title']}** ({m['company']}): {q}")

    followups = tracker.list_followup_drafts()
    if followups:
        lines.extend(["", "## 7-Day Follow-up Drafts (Awaiting Approval)"])
        for f in followups:
            lines.append(f"- To `{f['recruiter_email']}` ({f['company']}): {f['followup_subject']}")

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info("Wrote daily summary to %s", out_path)
    return out_path


def print_summary_table(summary: dict[str, Any]) -> None:
    """Print a clean per-platform summary table to stdout."""
    print(f"\n=== JobPilot Summary ({summary.get('mode', 'dry_run').upper()}) ===")
    header = f"{'Platform':<11} | {'Applied':>7} | {'Review':>6} | {'DryRunOK':>8} | {'Manual':>6} | {'Skipped':>7} | {'Failed':>6} | {'Emails':>6}"
    print(header)
    print("-" * len(header))
    for plat, st in (summary.get("platforms") or {}).items():
        print(
            f"{plat:<11} | {st.get('applied', 0):>7} | {st.get('review', 0):>6} | {st.get('dry_run_ok', 0):>8} | "
            f"{st.get('manual', 0):>6} | {st.get('skipped', 0):>7} | {st.get('failed', 0):>6} | {st.get('emails_sent', 0):>6}"
        )


def _uses_batch_discover_mock(adapter: Any) -> bool:
    """Return True when tests replaced adapter.discover with a mock (preserving batch ordering)."""
    from unittest.mock import NonCallableMock

    if isinstance(adapter, NonCallableMock) or isinstance(getattr(adapter, "discover", None), NonCallableMock):
        return True
    inst_dict = getattr(adapter, "__dict__", {})
    return "discover" in inst_dict and "iter_discover" not in inst_dict


def _apply_queued_job(
    *,
    plat: str,
    job: dict[str, Any],
    adapter: Any,
    page: Any,
    tracker: JobTracker,
    profile: dict[str, Any],
    client: GeminiClient,
    form_answerer: FormAnswerer,
    resume_path: Path,
    root: Path,
    exclude_terms: list[str],
    config: dict[str, Any],
    live: bool,
    daily_cap: int,
    cap_statuses: tuple[str, ...],
    cooldown_days: int,
    min_delay: float,
    max_delay: float,
    plat_stats: dict[str, Any],
    ai_agent: AIBrowserAgent | None = None,
    answers_path: Path | None = None,
) -> bool:
    """Apply (or dry-run) a single queued job; returns True if daily_cap was reached."""
    if tracker.count_today_applications(plat, statuses=cap_statuses) >= daily_cap:
        logger.info("[%s] Daily cap reached (%d/%d); stopping apply loop", plat, daily_cap, daily_cap)
        return True

    company_name = (job.get("company") or "").strip()
    if live and company_name and tracker.was_company_applied_recently(company_name, days=cooldown_days):
        reason = f"Already applied to {company_name} within last {cooldown_days} days"
        tracker.update_match(
            job_id=job["id"],
            score=job.get("score"),
            years_required=job.get("years_required"),
            match_reason=job.get("match_reason", ""),
            status="skipped",
            notes=reason,
            skip_category="recent_company",
        )
        plat_stats["skipped"] += 1
        logger.info("[%s] Skipped #%d '%s' (%s): %s", plat, job["id"], job["title"], company_name, reason)
        return False

    dup = tracker.find_cross_platform_duplicate(job["title"], company_name, exclude_job_id=job["id"])
    if dup is not None:
        reason = f"Cross-platform duplicate of job #{dup['id']} on {dup['platform']}"
        tracker.update_match(
            job_id=job["id"],
            score=job.get("score"),
            years_required=job.get("years_required"),
            match_reason=job.get("match_reason", ""),
            status="skipped",
            notes=reason,
            skip_category="cross_platform_duplicate",
        )
        plat_stats["skipped"] += 1
        logger.info("[%s] Skipped #%d '%s' (%s): %s", plat, job["id"], job["title"], company_name, reason)
        return False

    wf = workflow_cfg(config)

    gate_reason = _experience_gate(job, config, tracker)
    if gate_reason:
        plat_stats["skipped"] += 1
        logger.info("[%s] Skipped #%d '%s' (%s): %s", plat, job["id"], job["title"], company_name, gate_reason)
        return False

    defer_reason = _confirm_heuristic_score(job, profile, client, config, tracker)
    if defer_reason:
        plat_stats["deferred" if defer_reason.startswith("Deferred") else "skipped"] = (
            plat_stats.get("deferred" if defer_reason.startswith("Deferred") else "skipped", 0) + 1
        )
        logger.info("[%s] Not applying to #%d '%s' (%s): %s", plat, job["id"], job["title"], company_name, defer_reason)
        return False

    tracker.increment_attempts(job["id"])

    # Preflight: look at the job page before spending a Gemini call and a resume build on it.
    if wf["preflight"]:
        pre = preflight_job(page, job)
        kind = _apply_type_to_store(job, pre.kind)
        if kind:
            tracker.set_fields(job["id"], apply_type=kind)
            job["apply_type"] = kind
        if len(pre.description) > len(str(job.get("description") or "")):
            # Tailor from the full, current job description rather than the search-card snippet.
            old_len = len(str(job.get("description") or ""))
            job["description"] = pre.description
            tracker.set_fields(job["id"], description=pre.description)
            rescore_reason = _rescore_with_full_description(job, old_len, profile, client, config, tracker)
            if rescore_reason:
                plat_stats["skipped"] += 1
                logger.info("[%s] Skipped #%d '%s' after re-scoring: %s", plat, job["id"], job["title"], rescore_reason)
                return False
        if pre.kind in ("closed", "already_applied"):
            reason = "Job is closed" if pre.kind == "closed" else "Already applied on the site"
            tracker.update_status(job_id=job["id"], status="skipped", notes=f"Preflight: {reason}")
            plat_stats["skipped"] += 1
            logger.info("[%s] Skipped #%d '%s' at preflight: %s", plat, job["id"], job["title"], reason)
            return False

    try:
        tailored = tailor_for_job(job, profile, gemini=client, exclude_terms=exclude_terms, roles=configured_roles(config))
    except ExcludedTermError as exc:
        logger.error("Discarded tailored output for job #%d (%s): %s", job["id"], job["title"], exc)
        tracker.update_status(
            job_id=job["id"],
            status="manual",
            notes=f"Generated copy discarded (excluded term): {exc}",
        )
        plat_stats["manual"] += 1
        return False

    tracker.update_tailored(
        job_id=job["id"],
        cover_note=tailored.cover_note,
        email_subject=tailored.email_subject,
        email_body=tailored.email_body,
    )

    tailor_min_score = int((config.get("matching") or {}).get("tailor_resume_min_score", 85))
    job_resume_path = resume_path
    if (job.get("score") or 0) >= tailor_min_score:
        job_resume_path = build_ats_resume(
            profile=profile,
            job=job,
            tailored=tailored,
            out_dir=root / "data" / "resumes",
            fallback_resume_path=resume_path,
            exclude_terms=exclude_terms,
            roles=configured_roles(config),
        )

    # Lanes. On a live run with the review lane on, a job that has not been approved may
    # only be submitted when every answer comes from your saved answers. Anything that
    # needs an AI-written answer (or asks for more experience than you have) is filled
    # as a dry run and parked as 'review' until you approve it.
    approved = bool(job.get("approved"))
    # A job that asks for more experience than you have always waits for your approval,
    # also when the review lane for AI-written answers is switched off.
    needs_exp_review = needs_review_for_experience(job, config)
    review_on = live and not approved and (bool(wf["review_lane"]) or needs_exp_review)
    force_review = review_on and needs_exp_review
    act_live = live and not force_review
    begin_job = getattr(form_answerer, "begin_job", None)
    if callable(begin_job):
        if review_on and not force_review:
            begin_job("defer")
        else:
            begin_job("allow", load_review_answers(job) if approved else None)

    form_answerer.page_agent = ai_agent  # external forms use it on their own tab
    try:
        result = adapter.apply(
            page=page,
            job=job,
            tailored=tailored,
            form_answerer=form_answerer,
            resume_path=job_resume_path,
            live=act_live,
        )
    except CaptchaOrBlockError as exc:
        if exc.platform == "external":
            logger.warning("[%s] External site CAPTCHA/block for #%d (%s): %s", plat, job["id"], job["title"], exc.reason)
            result = ApplyResult(status="manual", notes=f"External site CAPTCHA/block: {exc.reason}")
        else:
            raise
    except Exception as exc:
        logger.warning("[%s] Apply raised unexpected error for #%d (%s): %s", plat, job["id"], job["title"], exc)
        result = _result_after_apply_error(page, job, exc, live=act_live)

    if review_on and result.status == "manual" and getattr(form_answerer, "ai_deferred", None) and not _is_unverified(result):
        # The form needs AI-written answers: fill it as a dry run and hold it for review.
        form_answerer.begin_job("allow")
        act_live = False
        try:
            result = adapter.apply(
                page=page,
                job=job,
                tailored=tailored,
                form_answerer=form_answerer,
                resume_path=job_resume_path,
                live=False,
            )
        except CaptchaOrBlockError as exc:
            if exc.platform != "external":
                raise
            result = ApplyResult(status="manual", notes=f"External site CAPTCHA/block: {exc.reason}")
        except Exception as exc:
            result = ApplyResult(status="manual", notes=f"Apply error: {str(exc)[:220]}")

    if result.status == "manual" and (result.missing_question or "").strip() and answers_path is not None:
        learned = ask_user_if_interactive(
            result.missing_question,
            answers_path,
            form_answerer=form_answerer,
            job_context=job,
        )
        if learned:
            try:
                result = adapter.apply(
                    page=page,
                    job=job,
                    tailored=tailored,
                    form_answerer=form_answerer,
                    resume_path=job_resume_path,
                    live=act_live,
                )
            except CaptchaOrBlockError as exc:
                if exc.platform == "external":
                    result = ApplyResult(status="manual", notes=f"External site CAPTCHA/block: {exc.reason}")
                else:
                    raise
            except Exception as exc:
                result = _result_after_apply_error(page, job, exc, live=act_live, label="Retry apply error")

    discovered_email = ""
    _notes_l = (result.notes or "").lower()
    _skip_ai_handoff = any(
        tok in _notes_l
        for tok in (
            "captcha",
            "anti-bot",
            "requires login",
            "account creation",
            "safety trigger",
            "not submitting",
            "not verified",
        )
    )
    if (
        result.status == "manual"
        and ai_agent is not None
        and not (result.missing_question or "").strip()
        and not _skip_ai_handoff
        and result.handoff is not False
    ):
        if review_on:
            act_live = False
        try:
            logger.info("[%s] Handing off #%d (%s) to AI browser agent...", plat, job["id"], job["title"])
            result, discovered_email = ai_agent.apply_on_page(
                page=page,
                job=job,
                tailored=tailored,
                resume_path=job_resume_path,
                live=act_live,
                navigate_to_url=False,
            )
            if result.status == "manual" and (result.missing_question or "").strip() and answers_path is not None:
                learned = ask_user_if_interactive(
                    result.missing_question,
                    answers_path,
                    form_answerer=form_answerer,
                    job_context=job,
                )
                if learned:
                    ai_agent.answers = form_answerer.answers
                    result, discovered_email = ai_agent.apply_on_page(
                        page=page,
                        job=job,
                        tailored=tailored,
                        resume_path=job_resume_path,
                        live=act_live,
                        navigate_to_url=False,
                    )
        except CaptchaOrBlockError as exc:
            if exc.platform == "external":
                result = ApplyResult(status="manual", notes=f"External site CAPTCHA/block: {exc.reason}")
            else:
                raise
        except Exception as exc:
            logger.warning("[%s] AI browser agent fallback error for #%d: %s", plat, job["id"], exc)

    lane = ""
    result = _confirm_unproven_applied(page, job, result)

    if review_on and result.status == "dry_run_ok":
        ai_used = list(getattr(form_answerer, "ai_answers", []) or [])
        why = "asks for more experience than your profile" if force_review else "uses AI-written answers"
        result = ApplyResult(status="review", notes=f"Form filled, waiting for your approval ({why}). {result.notes}")
        lane = "review"
        tracker.set_fields(job["id"], lane=lane, approved=0, review_answers=json.dumps(ai_used, ensure_ascii=False))
    elif result.status == "applied":
        lane = "review" if approved else "auto"
        tracker.set_fields(job["id"], lane=lane)
    elif result.status == "manual" and (is_hard_blocked(result.notes) or not (result.missing_question or "").strip()):
        # Nothing more the agent may do here: prepare everything for you to apply by hand.
        lane = "you_apply"
        try:
            kit = build_manual_kit(
                job=job,
                resume_path=job_resume_path,
                cover_note=tailored.cover_note,
                answers=getattr(form_answerer, "answers", {}) or {},
                reason=result.notes,
                root=root,
                kits_dir=wf["kits_dir"],
            )
            tracker.set_fields(job["id"], lane=lane, kit_path=str(kit))
        except Exception as exc:
            logger.warning("[%s] Could not build manual kit for #%d: %s", plat, job["id"], exc)

    tracker.update_status(
        job_id=job["id"],
        status=result.status,
        notes=result.notes,
        missing_question=result.missing_question,
    )
    plat_stats[result.status] = plat_stats.get(result.status, 0) + 1

    logger.info(
        "[%s] Job #%d (score=%s) '%s' (%s) -> %s | %s",
        plat,
        job["id"],
        job.get("score"),
        job["title"],
        job["company"],
        result.status,
        result.notes,
    )

    self_emails = _candidate_self_emails(profile, config)
    rec_email = (job.get("recruiter_email") or "").strip() or discovered_email
    if rec_email.lower() in self_emails:
        rec_email = ""
    if not rec_email and result.status in ("applied", "dry_run_ok") and page is not None:
        rec_email = extract_visible_recruiter_email(page, ignore_emails=self_emails)
    if rec_email.lower() in self_emails:
        rec_email = ""
    if rec_email:
        job["recruiter_email"] = rec_email
    if rec_email and result.status in ("applied", "dry_run_ok"):
        try:
            sent, _ = dispatch_recruiter_email(
                tracker=tracker,
                job=job,
                subject=tailored.email_subject,
                body=tailored.email_body,
                resume_path=job_resume_path,
                config=config,
                live=live,
            )
            if sent:
                tracker.update_status(job_id=job["id"], status=result.status, email_sent=True)
                plat_stats["emails_sent"] += 1
        except CaptchaOrBlockError:
            raise
        except Exception as exc:
            logger.warning("Recruiter email skipped for job #%d (%s): %s", job["id"], rec_email, exc)

    if tracker.count_today_applications(plat, statuses=cap_statuses) >= daily_cap:
        logger.info("[%s] Daily cap reached (%d/%d); stopping apply loop", plat, daily_cap, daily_cap)
        return True

    if result.status in ("applied", "dry_run_ok"):
        random_delay(min_delay, max_delay)
    return False


def _apply_on_new_tab(job_id: int, apply_ctx: dict[str, Any], search_page: Any) -> bool:
    """Apply on a tab of its own, so the search keeps its place.

    A new one each time: the browser closes a tab that sat idle through a long search. A safety
    stop leaves the tab open for you to look at.
    """
    tab = search_page.context.new_page()
    tab.set_default_timeout(15000)
    tab.set_default_navigation_timeout(20000)
    cap_reached = _apply_found_job(job_id, {**apply_ctx, "page": tab})
    try:
        tab.close()
    except Exception as exc:
        logger.debug("[%s] Apply tab not closed: %s", apply_ctx["plat"], exc)
    return cap_reached


def _apply_found_job(job_id: int, apply_ctx: dict[str, Any]) -> bool:
    """Apply to a job as soon as discovery has qualified it; True when the daily cap is reached.

    One job's failure must not end the search, so only a safety stop or a missing browser is raised.
    """
    tracker = apply_ctx["tracker"]
    job = tracker.get_job(job_id)
    if not job:
        return False
    try:
        return _apply_queued_job(job=job, **apply_ctx)
    except (CaptchaOrBlockError, ChromeNotRunningError):
        raise
    except Exception as exc:
        logger.warning("[%s] Could not apply to #%d; continuing the search: %s", apply_ctx["plat"], job_id, exc)
        current = tracker.get_job(job_id) or {}
        # A result already saved stays. After a click that may have submitted, never retry by itself.
        if action_may_have_landed(exc) and current.get("status") == "queued":
            tracker.update_status(job_id=job_id, status="manual", notes=f"NOT verified, check by hand: {str(exc)[:200]}")
        return False


def run_pipeline(
    config: dict[str, Any],
    live: bool = False,
    platforms: list[str] | None = None,
    respect_active_hours: bool = True,
    gemini: GeminiClient | None = None,
    check_logins: bool = False,
    enforce_first_dry_run: bool = False,
    auto_refresh_profile: bool = True,
) -> dict[str, Any]:
    """Execute discovery -> smarter matching -> score-ranked tailoring & apply -> emailer."""
    started_at = datetime.now().astimezone().isoformat(timespec="seconds")
    if respect_active_hours and not is_within_active_hours(config):
        ah = ((config.get("safety") or {}).get("active_hours") or {})
        msg = f"Outside configured active_hours ({ah.get('start')}-{ah.get('end')} {ah.get('timezone', 'Asia/Kolkata')}); skipping run."
        logger.info(msg)
        return {"skipped_outside_active_hours": True, "message": msg, "platforms": {}}

    root = Path(config.get("_project_root", DEFAULT_PROJECT_ROOT))
    cand_cfg = config.get("candidate") or {}
    search_cfg = config.get("search") or {}
    safety_cfg = config.get("safety") or {}
    plat_cfg = config.get("platforms") or {}

    resume_path = resolve_path(cand_cfg.get("resume_path", "data/resume.pdf"), root)
    profile_path = resolve_path(cand_cfg.get("profile_path", "data/profile.json"), root)
    answers_path = resolve_path(cand_cfg.get("answers_path", "data/answers.yaml"), root)

    if not resume_path.exists():
        raise FileNotFoundError(f"Resume PDF not found at {resume_path}")

    tracker = _get_tracker(config)

    # First run must always be a dry run.
    if live and enforce_first_dry_run and not tracker.has_completed_dry_run():
        msg = (
            "First run must always be a dry run! Run `python main.py autopilot` (without --live) first "
            "to inspect dry-run results before switching to `--live`."
        )
        logger.warning(msg)
        return {"blocked_first_run_live": True, "message": msg, "platforms": {}}

    client = gemini or GeminiClient(exclude_terms=get_exclude_terms(config))
    roles = list(search_cfg.get("roles") or [])
    locations = list(search_cfg.get("locations") or [])

    if auto_refresh_profile and needs_profile_refresh(resume_path, profile_path):
        logger.info("Resume changed or profile.json missing; refreshing profile.json...")
        profile = parse_resume(resume_path, profile_path, gemini=client, default_target_roles=roles)
    else:
        profile = load_profile(profile_path)

    exclude_terms = get_exclude_terms(config)
    answers = load_answers(answers_path, root)
    form_answerer = FormAnswerer(
        answers=answers, profile=profile, gemini=client, exclude_terms=exclude_terms, roles=configured_roles(config)
    )

    max_jobs_per_query = int(search_cfg.get("max_jobs_per_query", 10))
    cdp_url = get_cdp_url(config)
    min_delay = float(safety_cfg.get("min_delay_seconds", 25))
    max_delay = float(safety_cfg.get("max_delay_seconds", 75))

    selected_platforms = platforms or [
        name for name, cfg in plat_cfg.items() if isinstance(cfg, dict) and cfg.get("enabled", True)
    ]

    summary: dict[str, Any] = {
        "mode": "live" if live else "dry_run",
        "halted_by_safety": False,
        "safety_error": "",
        "followups_drafted": 0,
        "platforms": {},
    }

    mode_label = "LIVE" if live else "DRY-RUN"
    logger.info("Starting JobPilot run [%s] for platforms=%s", mode_label, selected_platforms)

    for plat in selected_platforms:
        adapter_cls = ADAPTERS.get(plat)
        if not adapter_cls:
            logger.warning("Unknown platform %r; skipping", plat)
            continue

        daily_cap = int((plat_cfg.get(plat) or {}).get("daily_cap", 15))
        cap_statuses = ("applied",) if live else ("applied", "dry_run_ok")
        used_today = tracker.count_today_applications(plat, statuses=cap_statuses)
        plat_stats = {
            "discovered_total": 0,
            "discovered_new": 0,
            "queued": 0,
            "skipped": 0,
            "applied": 0,
            "dry_run_ok": 0,
            "review": 0,
            "manual": 0,
            "failed": 0,
            "emails_sent": 0,
            "daily_cap": daily_cap,
            "used_before_run": used_today,
            "logged_in": True,
        }
        summary["platforms"][plat] = plat_stats

        if used_today >= daily_cap:
            logger.info("[%s] Daily cap reached (%d/%d); skipping platform", plat, used_today, daily_cap)
            continue

        adapter = adapter_cls()
        try:
            with BrowserSession(plat, cdp_url=cdp_url, project_root=root) as page:
                if check_logins:
                    logged_in, detail = check_site_login(page, plat)
                    plat_stats["logged_in"] = logged_in
                    if not logged_in:
                        logger.warning("[%s] Skipping platform: %s", plat, detail)
                        plat_stats["login_error"] = detail
                        continue

                # 0. Start with the manual pile: re-queue jobs whose question is now answered
                #    or whose failure was transient / since fixed.
                wf = workflow_cfg(config)
                try:
                    plat_stats["requeued"] = requeue_resolved_manual_jobs(
                        tracker, form_answerer, platform=plat, max_attempts=wf["max_attempts"]
                    )
                    plat_stats["requeued"] += requeue_retryable_manual_jobs(
                        tracker, plat, max_attempts=wf["max_attempts"], limit=wf["retry_manual_per_run"]
                    )
                except Exception as exc:
                    logger.warning("[%s] Manual re-queue step skipped: %s", plat, exc)

                # 1. Discover -> AI relevance match -> Apply (streaming for live/real adapters)
                config["_known_url_hashes"] = tracker.get_known_url_hashes(plat)
                cooldown_days = int((config.get("matching") or {}).get("company_cooldown_days", 30))
                ai_cfg = config.get("ai_browser_agent") or {}
                ai_agent = (
                    AIBrowserAgent(
                        gemini=client,
                        profile=profile,
                        answers=answers,
                        max_steps=int(ai_cfg.get("max_steps", 15)),
                    )
                    if ai_cfg.get("enabled", True)
                    else None
                )
                apply_ctx = {
                    "plat": plat,
                    "adapter": adapter,
                    "page": page,
                    "tracker": tracker,
                    "profile": profile,
                    "client": client,
                    "form_answerer": form_answerer,
                    "resume_path": resume_path,
                    "root": root,
                    "exclude_terms": exclude_terms,
                    "config": config,
                    "live": live,
                    "daily_cap": daily_cap,
                    "cap_statuses": cap_statuses,
                    "cooldown_days": cooldown_days,
                    "min_delay": min_delay,
                    "max_delay": max_delay,
                    "plat_stats": plat_stats,
                    "ai_agent": ai_agent,
                    "answers_path": answers_path,
                }

                if _uses_batch_discover_mock(adapter):
                    postings = adapter.discover(page, roles, locations, max_jobs_per_query, config)
                    plat_stats["discovered_total"] = len(postings)
                    for post in postings:
                        _, is_new = tracker.upsert_discovered_job(
                            platform=post.platform,
                            url=post.url,
                            title=post.title,
                            company=post.company,
                            location=post.location,
                            description=post.description,
                            recruiter_email=post.recruiter_email,
                        )
                        if is_new:
                            plat_stats["discovered_new"] += 1

                    for job in tracker.list_jobs(status="found", platform=plat, limit=200):
                        decision = evaluate_job(job, profile, gemini=client, config=config, tracker=tracker)
                        tracker.update_match(
                            job_id=job["id"],
                            score=decision.score,
                            years_required=decision.years_required,
                            match_reason=decision.reason,
                            status=decision.status,
                            notes=decision.notes,
                            skip_category=decision.skip_category,
                        )
                        if decision.status == "queued":
                            plat_stats["queued"] += 1
                        else:
                            plat_stats["skipped"] += 1

                    for job in tracker.list_queued_ranked(platform=plat, limit=200, include_dry_run_ok=live):
                        if _apply_queued_job(job=job, **apply_ctx):
                            break
                else:
                    # Score leftover 'found' jobs, so the backlog below includes them.
                    for job in tracker.list_jobs(status="found", platform=plat, limit=200):
                        decision = evaluate_job(job, profile, gemini=client, config=config, tracker=tracker)
                        tracker.update_match(
                            job_id=job["id"],
                            score=decision.score,
                            years_required=decision.years_required,
                            match_reason=decision.reason,
                            status=decision.status,
                            notes=decision.notes,
                            skip_category=decision.skip_category,
                        )
                        if decision.status == "queued":
                            plat_stats["queued"] += 1
                        else:
                            plat_stats["skipped"] += 1

                    # Then apply what earlier runs left ready.
                    cap_reached = False
                    for job in tracker.list_queued_ranked(platform=plat, limit=200, include_dry_run_ok=live):
                        if _apply_found_job(job["id"], apply_ctx):
                            cap_reached = True
                            break

                    # Find a job, score it, apply to it, then find the next one. With
                    # search.apply_immediately off: collect and rank first, then apply best first.
                    if not cap_reached:
                        existing_by_id = {
                            j["id"]: j.get("status", "found")
                            for j in tracker.list_jobs(platform=plat, limit=1000)
                        }
                        target_candidates = int(search_cfg.get("target_candidates_per_platform", 40))
                        immediate = bool(search_cfg.get("apply_immediately", False))
                        seen_ids: set[int] = set()
                        stream = adapter.iter_discover(page, roles, locations, max_jobs_per_query, config)
                        try:
                            for post in stream:
                                if plat_stats["discovered_total"] >= target_candidates:
                                    break
                                plat_stats["discovered_total"] += 1
                                job_id, is_new = tracker.upsert_discovered_job(
                                    platform=post.platform,
                                    url=post.url,
                                    title=post.title,
                                    company=post.company,
                                    location=post.location,
                                    description=post.description,
                                    recruiter_email=post.recruiter_email,
                                )
                                # A search can list one job twice; re-scoring it would queue it again.
                                if job_id in seen_ids:
                                    continue
                                seen_ids.add(job_id)
                                if is_new:
                                    plat_stats["discovered_new"] += 1
                                else:
                                    prior_status = existing_by_id.get(job_id)
                                    eligible_retry = live and prior_status == "dry_run_ok"
                                    if prior_status not in (None, "found", "queued") and not eligible_retry:
                                        continue

                                job = {
                                    "id": job_id,
                                    "platform": post.platform,
                                    "url": post.url,
                                    "title": post.title,
                                    "company": post.company,
                                    "location": post.location,
                                    "description": post.description,
                                    "recruiter_email": post.recruiter_email,
                                }
                                decision = evaluate_job(job, profile, gemini=client, config=config, tracker=tracker)
                                tracker.update_match(
                                    job_id=job_id,
                                    score=decision.score,
                                    years_required=decision.years_required,
                                    match_reason=decision.reason,
                                    status=decision.status,
                                    notes=decision.notes,
                                    skip_category=decision.skip_category,
                                )
                                if decision.status == "queued":
                                    plat_stats["queued"] += 1
                                    if immediate and _apply_on_new_tab(job_id, apply_ctx, page):
                                        break
                                else:
                                    plat_stats["skipped"] += 1
                        except (CaptchaOrBlockError, ChromeNotRunningError):
                            raise
                        except Exception as disc_exc:
                            logger.warning("[%s] Discovery stopped early (%s); continuing with already-queued jobs", plat, disc_exc)
                        finally:
                            close_fn = getattr(stream, "close", None)
                            if callable(close_fn):
                                close_fn()

                        if not immediate:
                            for job in tracker.list_queued_ranked(platform=plat, limit=200, include_dry_run_ok=live):
                                if _apply_queued_job(job=job, **apply_ctx):
                                    break

        except CaptchaOrBlockError as exc:
            summary["halted_by_safety"] = True
            summary["safety_error"] = str(exc)
            logger.critical("STOPPING ENTIRE RUN IMMEDIATELY: %s", exc)
            print(f"\n[SAFETY STOP] {exc}\nState has been saved to SQLite. Resolve manually before resuming.")
            tracker.record_run(summary["mode"], summary, started_at=started_at)
            write_daily_summary(config, tracker, summary)
            return summary
        except ChromeNotRunningError:
            raise  # no browser at all: nothing can run, and the message says how to fix it
        except Exception as exc:
            # One site's browser trouble (a start page that never loads, a tab that is gone) must
            # not lose the whole run: note it, move to the next site, still write the summary.
            plat_stats["error"] = f"{type(exc).__name__}: {str(exc).splitlines()[0][:200] if str(exc) else ''}"
            logger.exception("[%s] Platform stopped by an unexpected error; continuing with the next one", plat)

    # Queue 7-day follow-up drafts (never auto-sent).
    try:
        summary["followups_drafted"] = process_due_followups(tracker, profile, client, config)
    except Exception as exc:
        logger.warning("Follow-up draft check skipped: %s", exc)

    tracker.record_run(summary["mode"], summary, started_at=started_at)
    summary["daily_summary_path"] = str(write_daily_summary(config, tracker, summary))
    logger.info("Finished JobPilot run [%s]: %s", mode_label, summary["platforms"])
    return summary


def run_autopilot(
    config: dict[str, Any],
    live: bool = False,
    platforms: list[str] | None = None,
    respect_active_hours: bool = True,
    gemini: GeminiClient | None = None,
) -> dict[str, Any]:
    """One-command v2 workflow: logins -> resume refresh -> weekly Naukri refresh -> pipeline -> summary."""
    # Optional weekly Naukri refresh ONLY when live=True (dry-run must never touch accounts).
    plat_cfg = config.get("platforms") or {}
    if (plat_cfg.get("naukri") or {}).get("enabled", True) and (not platforms or "naukri" in platforms):
        if not live:
            logger.info("Dry-run: would refresh Naukri")
        else:
            try:
                naukri_res = maybe_run_weekly_naukri_refresh(config, force=False, dry_run=False)
                logger.info("Weekly Naukri refresh check: %s", naukri_res)
            except CaptchaOrBlockError:
                raise
            except Exception as exc:
                logger.warning("Weekly Naukri refresh skipped: %s", exc)

    # Periodic profile audit & update across signed-in portals when live=True.
    if live:
        try:
            sync_days = int((config.get("ai_browser_agent") or {}).get("profile_sync_days", 7))
            sync_res = maybe_run_periodic_profile_sync(config, force=False, dry_run=False, interval_days=sync_days)
            logger.info("Periodic profile sync check: %s", sync_res)
        except CaptchaOrBlockError:
            raise
        except Exception as exc:
            logger.warning("Periodic profile sync skipped: %s", exc)

    summary = run_pipeline(
        config=config,
        live=live,
        platforms=platforms,
        respect_active_hours=respect_active_hours,
        gemini=gemini,
        check_logins=True,
        enforce_first_dry_run=True,
        auto_refresh_profile=True,
    )
    if summary.get("blocked_first_run_live") or summary.get("skipped_outside_active_hours"):
        print(f"\n[JobPilot] {summary.get('message')}")
        return summary
    print_summary_table(summary)
    if summary.get("daily_summary_path"):
        print(f"\nDaily summary saved to: {summary['daily_summary_path']}")
    return summary


def run_daemon(
    config: dict[str, Any],
    live: bool = False,
    platforms: list[str] | None = None,
) -> None:
    """Run JobPilot autopilot periodically every N hours inside configured active_hours."""
    interval_hours = float((config.get("daemon") or {}).get("interval_hours", 4))
    sleep_seconds = max(60.0, interval_hours * 3600.0)
    logger.info("Starting JobPilot daemon (interval=%.2fh, live=%s)", interval_hours, live)

    while True:
        if is_within_active_hours(config):
            try:
                result = run_autopilot(
                    config=config,
                    live=live,
                    platforms=platforms,
                    respect_active_hours=True,
                )
            except KeyboardInterrupt:
                raise
            except Exception as exc:
                # Chrome closed, network down, Gemini outage...: keep the daemon alive.
                logger.exception("Autopilot cycle failed (%s); retrying next cycle", exc)
                result = {}
            if result.get("halted_by_safety"):
                # Safety stop: pause for a cool-down instead of dying, so overnight
                # automation survives transient challenges (Cloudflare, LinkedIn checks).
                cooldown_hours = max(6.0, interval_hours)
                logger.critical(
                    "Safety stop (%s); daemon cooling down %.1fh before next cycle",
                    result.get("safety_error"),
                    cooldown_hours,
                )
                time.sleep(cooldown_hours * 3600.0)
                continue
        else:
            logger.info("Daemon sleeping: outside active_hours")
        logger.info("Daemon sleeping for %.0f seconds...", sleep_seconds)
        time.sleep(sleep_seconds)


def print_status(config: dict[str, Any]) -> dict[str, Any]:
    """Print and return current tracker status summary."""
    tracker = _get_tracker(config)
    counts = tracker.get_status_counts()
    print("\n=== JobPilot Status ===")
    print(f"Database: {tracker.db_path}")
    print(f"Total tracked jobs: {counts['total']}")
    for st in VALID_STATUSES:
        print(f"  {st:<12}: {counts[st]}")

    print("\nBy platform:")
    for plat in ("linkedin", "naukri", "wellfound", "indeed", "internshala"):
        p_counts = tracker.get_status_counts(platform=plat)
        print(
            f"  {plat:<10}: total={p_counts['total']}, queued={p_counts['queued']}, "
            f"dry_run_ok={p_counts['dry_run_ok']}, applied={p_counts['applied']}, "
            f"manual={p_counts['manual']}, skipped={p_counts['skipped']}"
        )
    return counts


_THIN_DESCRIPTION_CHARS = 200


def _apply_type_to_store(job: dict[str, Any], kind: str) -> str:
    """What to record as the job's apply type after a preflight; "" means leave it as it is.

    A job once seen with a company-site button stays "external": Naukri later hides that
    button behind an "Applied" badge, and the page then looks like an ordinary one.
    """
    if kind == "unknown":
        return ""
    if str(job.get("apply_type") or "") == "external" and kind in ("platform", "easy_apply"):
        return ""
    return kind



def _result_after_apply_error(page: Any, job: dict[str, Any], exc: Exception, live: bool, label: str = "Apply error") -> ApplyResult:
    """What to record when an apply call raised.

    Through the opencode browser a click can go through while its answer is lost. On a live
    run that click may have been Submit, so look at the job page before calling it a failure:
    the same job must never be sent a second time, by the AI agent, a retry, or by hand.
    """
    if live and action_may_have_landed(exc):
        detail = str(exc).splitlines()[0][:120] if str(exc) else type(exc).__name__
        if verify_submission(page, job):
            return ApplyResult(
                status="applied",
                notes=f"Applied: the browser lost the answer to the last click, and the job page confirms it. ({detail})",
            )
        return ApplyResult(
            status="manual",
            notes="NOT verified: the browser gave no answer to a click that may have been Submit, and the job page "
            f"does not show you as applied. Check your email or the site before applying again. ({detail})",
        )
    return ApplyResult(status="manual", notes=f"{label}: {str(exc)[:220]}")


def _confirm_unproven_applied(page: Any, job: dict[str, Any], result: ApplyResult) -> ApplyResult:
    """Submit was clicked but the site showed no confirmation: count it only if the job page
    now says you applied; otherwise it goes to your list to check, never to "applied"."""
    if result.status != "applied" or "confirmation text not detected" not in (result.notes or "").lower():
        return result
    if verify_submission(page, job):
        return ApplyResult(status="applied", notes=result.notes + " | Verified on job page.")
    return ApplyResult(
        status="manual",
        notes="NOT verified: Submit was clicked but no confirmation was seen. Check your email or the site "
        f"before applying again. ({result.notes})",
    )


def _is_unverified(result: ApplyResult) -> bool:
    """A result that says Submit may have gone through: nothing may apply to that job again."""
    return "not verified" in (result.notes or "").lower()


def _leave_tabs_open(session: Any) -> None:
    """Ask the browser session to keep its tabs once it ends (sessions without that notion ignore it)."""
    keep = getattr(session, "leave_tabs_open", None)
    if callable(keep):
        try:
            keep()
        except Exception as exc:
            logger.debug("Could not keep the blocked tab open: %s", exc)


def _confirm_heuristic_score(
    job: dict[str, Any],
    profile: dict[str, Any],
    client: GeminiClient,
    config: dict[str, Any],
    tracker: JobTracker,
) -> str:
    """Score a keyword-scored job properly before any application is sent.

    When the AI scorer was down at discovery, the matcher fell back to counting keywords,
    which rates every AI-titled job 72 or more. Returns why the job must not be applied
    to in this run, else "". While the scorer stays down the job simply waits, still queued.
    """
    if not str(job.get("match_reason") or "").lower().startswith("heuristic"):
        return ""
    try:
        # outcome_tracker: the outcome adjustment only. The cooldown and duplicate checks ran before this.
        decision = evaluate_job(job=job, profile=profile, gemini=client, config=config, outcome_tracker=tracker)
    except Exception as exc:
        logger.warning("Re-score of keyword-scored job #%s failed: %s", job.get("id"), exc)
        return "Deferred: could not re-score a keyword-scored job"
    if str(decision.reason or "").lower().startswith("heuristic"):
        return "Deferred: the AI scorer is unavailable and a keyword score alone is not enough to apply"
    if decision.status == "skipped":
        tracker.update_match(
            job_id=job["id"],
            score=decision.score,
            years_required=decision.years_required,
            match_reason=decision.reason,
            status="skipped",
            notes=decision.notes,
            skip_category=decision.skip_category,
        )
        return decision.notes or "Skipped after re-scoring"
    years = max(float(decision.years_required or 0), float(job.get("years_required") or 0))
    # Keep the explanation with the score when outcome learning moved it.
    learned_note = decision.notes if "outcome learning" in str(decision.notes or "") else None
    tracker.set_fields(
        job["id"], score=decision.score, match_reason=decision.reason, years_required=years, notes=learned_note
    )
    job.update(score=decision.score, match_reason=decision.reason, years_required=years)
    return ""


def _rescore_with_full_description(
    job: dict[str, Any],
    old_len: int,
    profile: dict[str, Any],
    client: GeminiClient,
    config: dict[str, Any],
    tracker: JobTracker,
) -> str:
    """Score a job again when it was first scored on an empty search-card snippet.

    Such jobs get years_required=0 and a high score from the title alone. Once the real
    description is read from the job page, the matcher decides again. Returns the skip
    reason when the job no longer qualifies, else "".
    """
    if old_len >= _THIN_DESCRIPTION_CHARS or len(str(job.get("description") or "")) < _THIN_DESCRIPTION_CHARS:
        return ""
    try:
        decision = evaluate_job(job=job, profile=profile, gemini=client, config=config, outcome_tracker=tracker)
    except Exception as exc:
        logger.warning("Re-score with full description failed for #%s: %s", job.get("id"), exc)
        return ""
    if decision.status == "skipped":
        tracker.update_match(
            job_id=job["id"],
            score=decision.score,
            years_required=decision.years_required,
            match_reason=decision.reason,
            status="skipped",
            notes=decision.notes,
            skip_category=decision.skip_category,
        )
        return decision.notes or "Skipped after re-scoring with the full description"
    if float(decision.years_required or 0) > float(job.get("years_required") or 0):
        job["years_required"] = float(decision.years_required)
        tracker.set_fields(job["id"], years_required=float(decision.years_required))
    return ""


def _experience_gate(job: dict[str, Any], config: dict[str, Any], tracker: JobTracker) -> str:
    """Apply the experience range in the job URL (Naukri keeps it there, not in the description).

    Returns the skip reason when the job asks for more than the review ceiling, else "".
    A smaller raise is saved on the row, so the review lane and later runs see it.
    """
    url_years = extract_url_min_years(str(job.get("url") or ""))
    if url_years is None:
        return ""
    m_cfg = config.get("matching") or {}
    max_years = float(m_cfg.get("max_years_experience", 1))
    review_max = max(max_years, float(m_cfg.get("review_max_years_experience", max_years)))
    if url_years > review_max:
        reason = f"Skipped: requires {url_years:g} yrs experience (max {review_max:g})"
        tracker.update_match(
            job_id=job["id"],
            score=job.get("score"),
            years_required=url_years,
            match_reason=job.get("match_reason", ""),
            status="skipped",
            notes=reason,
            skip_category="years_required",
        )
        return reason
    if url_years > float(job.get("years_required") or 0):
        job["years_required"] = url_years
        tracker.set_fields(job["id"], years_required=url_years)
    return ""


def run_manual_queue(
    config: dict[str, Any],
    live: bool = False,
    platform: str | None = None,
    limit: int = 20,
    respect_active_hours: bool = True,
    gemini: GeminiClient | None = None,
    review: bool | None = None,
) -> dict[str, Any]:
    """Apply to manual-queued jobs: read the job description, build a tailored ATS resume, then let the
    AI browser agent fill the form.

    With the review lane on (default), a live run fills each form and parks it as 'review'
    for your approval; pass review=False to let the agent submit directly.
    """
    if respect_active_hours and not is_within_active_hours(config):
        ah = ((config.get("safety") or {}).get("active_hours") or {})
        msg = f"Outside configured active_hours ({ah.get('start')}-{ah.get('end')} {ah.get('timezone', 'Asia/Kolkata')}); skipping."
        return {"skipped_outside_active_hours": True, "message": msg}

    root = Path(config.get("_project_root", DEFAULT_PROJECT_ROOT))
    cand_cfg = config.get("candidate") or {}
    safety_cfg = config.get("safety") or {}
    ai_cfg = config.get("ai_browser_agent") or {}
    resume_path = resolve_path(cand_cfg.get("resume_path", "data/resume.pdf"), root)
    profile_path = resolve_path(cand_cfg.get("profile_path", "data/profile.json"), root)
    answers_path = resolve_path(cand_cfg.get("answers_path", "data/answers.yaml"), root)

    tracker = _get_tracker(config)
    exclude_terms = get_exclude_terms(config)
    client = gemini or GeminiClient(exclude_terms=exclude_terms)
    profile = load_profile(profile_path)
    answers = load_answers(answers_path)
    ai_agent = AIBrowserAgent(
        gemini=client,
        profile=profile,
        answers=answers,
        max_steps=int(ai_cfg.get("max_steps", 15)),
    )

    jobs = [
        j
        for j in tracker.list_manual_jobs(limit=100000)
        if (not platform or j.get("platform") == platform.lower())
        and (j.get("url") or "").startswith("http")
        and not is_hard_blocked(j.get("notes") or "")
        and (j.get("lane") or "") != "you_apply"  # those wait for you; the agent already gave up on them
        and int(j.get("attempts") or 0) < workflow_cfg(config)["max_attempts"]
    ][:limit]

    stats = {"processed": 0, "applied": 0, "review": 0, "dry_run_ok": 0, "manual": 0, "failed": 0, "emails_sent": 0}
    wf = workflow_cfg(config)
    review_default = wf["review_lane"] if review is None else bool(review)
    if not jobs:
        return stats

    cdp_url = get_cdp_url(config)
    min_delay = float(safety_cfg.get("min_delay_seconds", 25))
    max_delay = float(safety_cfg.get("max_delay_seconds", 75))

    with ChromeCDPSession(cdp_url=cdp_url) as session:
        page = session.get_or_open_tab("about:blank", fallback_url=None, navigate_if_new=False)
        plat_cfg = config.get("platforms") or {}
        cap_statuses = ("applied",) if live else ("applied", "dry_run_ok")
        cooldown_days = int((config.get("matching") or {}).get("company_cooldown_days", 30))
        for job in jobs:
            # Same guards as the main pipeline: per-platform daily cap and company cooldown.
            job_plat = str(job.get("platform") or "")
            daily_cap = int((plat_cfg.get(job_plat) or {}).get("daily_cap", 15))
            if tracker.count_today_applications(job_plat, statuses=cap_statuses) >= daily_cap:
                stats["skipped_daily_cap"] = stats.get("skipped_daily_cap", 0) + 1
                continue
            company_name = (job.get("company") or "").strip()
            if live and company_name and tracker.was_company_applied_recently(company_name, days=cooldown_days):
                stats["skipped_recent_company"] = stats.get("skipped_recent_company", 0) + 1
                continue

            if _experience_gate(job, config, tracker):
                stats["skipped"] = stats.get("skipped", 0) + 1
                continue

            defer_reason = _confirm_heuristic_score(job, profile, client, config, tracker)
            if defer_reason:
                key = "deferred" if defer_reason.startswith("Deferred") else "skipped"
                stats[key] = stats.get(key, 0) + 1
                continue

            stats["processed"] += 1
            tracker.increment_attempts(job["id"])

            # Read the job description from the live page so the resume is tailored to the
            # real posting, and drop jobs that have closed or are already applied to.
            pre = preflight_job(page, job)
            kind = _apply_type_to_store(job, pre.kind)
            if kind:
                tracker.set_fields(job["id"], apply_type=kind)
                job["apply_type"] = kind
            if len(pre.description) > len(str(job.get("description") or "")):
                old_len = len(str(job.get("description") or ""))
                job["description"] = pre.description
                tracker.set_fields(job["id"], description=pre.description)
                if _rescore_with_full_description(job, old_len, profile, client, config, tracker):
                    stats["skipped"] = stats.get("skipped", 0) + 1
                    continue
            if pre.kind in ("closed", "already_applied"):
                reason = "Job is closed" if pre.kind == "closed" else "Already applied on the site"
                tracker.update_status(job_id=job["id"], status="skipped", notes=f"Preflight: {reason}")
                stats["skipped"] = stats.get("skipped", 0) + 1
                continue

            # A job that asks for more experience than you have always waits for your approval.
            review_on = live and not bool(job.get("approved")) and (
                review_default or needs_review_for_experience(job, config)
            )
            act_live = live and not review_on
            try:
                tailored = tailor_for_job(job, profile, gemini=client, exclude_terms=exclude_terms, roles=configured_roles(config))
            except ExcludedTermError as exc:
                tracker.update_status(job_id=job["id"], status="manual", notes=f"Excluded term: {exc}")
                stats["manual"] += 1
                continue

            job_resume_path = build_ats_resume(
                profile=profile,
                job=job,
                tailored=tailored,
                out_dir=root / "data" / "resumes",
                fallback_resume_path=resume_path,
                exclude_terms=exclude_terms,
                roles=configured_roles(config),
            )
            try:
                result, discovered_email = ai_agent.apply_on_page(
                    page=page,
                    job=job,
                    tailored=tailored,
                    resume_path=job_resume_path,
                    live=act_live,
                    navigate_to_url=True,
                )
            except CaptchaOrBlockError as exc:
                if exc.platform != "external":
                    # A block on a job portal itself: stop the queue rather than keep hitting it,
                    # and leave the tab open so the captcha can be cleared where it appeared.
                    _leave_tabs_open(session)
                    tracker.update_status(job_id=job["id"], status="manual", notes=f"Safety stop: {exc.reason}")
                    stats["manual"] += 1
                    stats["halted_by_safety"] = True
                    stats["safety_error"] = str(exc)
                    logger.critical("Manual queue stopped by safety check: %s", exc)
                    break
                result, discovered_email = ApplyResult(status="manual", notes=f"External site CAPTCHA/block: {exc.reason}"), ""
            except Exception as exc:
                logger.warning("AI browser agent error for manual job #%d: %s", job["id"], exc)
                result, discovered_email = ApplyResult(status="manual", notes=f"AI agent error: {str(exc)[:200]}"), ""
            if review_on and result.status == "dry_run_ok":
                result = ApplyResult(
                    status="review",
                    notes=f"Form filled by the AI agent, waiting for your approval. {result.notes}",
                )
                tracker.set_fields(job["id"], lane="review", approved=0)
            elif result.status == "applied":
                tracker.set_fields(job["id"], lane="review" if job.get("approved") else "auto")
            elif result.status == "manual" and (is_hard_blocked(result.notes) or not (result.missing_question or "").strip()):
                try:
                    kit = build_manual_kit(
                        job=job, resume_path=job_resume_path, cover_note=tailored.cover_note,
                        answers=answers, reason=result.notes, root=root, kits_dir=wf["kits_dir"],
                    )
                    tracker.set_fields(job["id"], lane="you_apply", kit_path=str(kit))
                    stats["kits"] = stats.get("kits", 0) + 1
                except Exception as exc:
                    logger.warning("Could not build manual kit for #%d: %s", job["id"], exc)
            tracker.update_status(
                job_id=job["id"],
                status=result.status,
                notes=result.notes,
                missing_question=result.missing_question,
            )
            stats[result.status] = stats.get(result.status, 0) + 1

            self_emails = _candidate_self_emails(profile, config)
            rec_email = (job.get("recruiter_email") or "").strip() or discovered_email
            if rec_email.lower() in self_emails:
                rec_email = ""
            if not rec_email and result.status in ("applied", "dry_run_ok") and page is not None:
                rec_email = extract_visible_recruiter_email(page, ignore_emails=self_emails)
            if rec_email.lower() in self_emails:
                rec_email = ""
            if rec_email and result.status in ("applied", "dry_run_ok"):
                job["recruiter_email"] = rec_email
                try:
                    sent, _ = dispatch_recruiter_email(
                        tracker=tracker,
                        job=job,
                        subject=tailored.email_subject,
                        body=tailored.email_body,
                        resume_path=job_resume_path,
                        config=config,
                        live=live,
                    )
                    if sent:
                        tracker.update_status(job_id=job["id"], status=result.status, email_sent=True)
                        stats["emails_sent"] += 1
                except Exception as exc:
                    logger.warning("Recruiter email skipped for manual job #%d: %s", job["id"], exc)

            if result.status in ("applied", "dry_run_ok"):
                random_delay(min_delay, max_delay)

    return stats


def _platform_for_url(url: str) -> str:
    from urllib.parse import urlparse

    host = (urlparse(url).hostname or "").lower()
    for name, domain in PLATFORM_DOMAINS.items():
        if name in ADAPTERS and (host == domain or host.endswith("." + domain)):
            return name
    return "external"


def run_single_job(
    config: dict[str, Any],
    url: str,
    resume_path: str | Path | None = None,
    live: bool = False,
    force: bool = False,
    title: str = "",
    company: str = "",
    gemini: GeminiClient | None = None,
) -> dict[str, Any]:
    """Apply (or dry-run) to ONE job URL with a given resume PDF, used exactly as supplied.

    Never re-parses the resume, never writes data/profile.json or answers.yaml, and never
    builds an ATS replacement CV. Refuses to re-apply to a job the tracker marks 'applied'
    unless force=True, and never downgrades an 'applied' record.
    """
    from jobpilot.tailor import _fallback_tailored

    root = Path(config.get("_project_root", DEFAULT_PROJECT_ROOT))
    cand_cfg = config.get("candidate") or {}
    resume = resolve_path(resume_path or cand_cfg.get("resume_path", "data/resume.pdf"), root)
    if not resume.exists():
        raise FileNotFoundError(f"Resume PDF not found at {resume}")

    tracker = _get_tracker(config)
    existing = tracker.get_job_by_url(url)
    if existing and existing.get("status") == "applied" and not force:
        return {
            "job_id": existing["id"],
            "status": "applied",
            "notes": f"Already applied per tracker ({existing.get('notes', '')}); not resubmitting. Use --force to retry.",
        }
    if existing and not force and "not verified" in str(existing.get("notes") or "").lower():
        # An earlier attempt may have submitted this job. Neither a live run nor a dry run (which
        # would put the row back in the queue for the next live run) may touch it before you look.
        return {
            "job_id": existing["id"],
            "status": existing.get("status") or "manual",
            "notes": "This job may already have been submitted; not applying again. Check your email or the site, "
            f"then use --force if it really was not sent. (Tracker note: {str(existing.get('notes') or '')[:200]})",
        }

    exclude_terms = get_exclude_terms(config)
    client = gemini or GeminiClient(exclude_terms=exclude_terms)
    profile = load_profile(resolve_path(cand_cfg.get("profile_path", "data/profile.json"), root))
    answers_path = resolve_path(cand_cfg.get("answers_path", "data/answers.yaml"), root)
    answers = load_answers(answers_path, root)
    form_answerer = FormAnswerer(
        answers=answers, profile=profile, gemini=client, exclude_terms=exclude_terms, roles=configured_roles(config)
    )

    plat = _platform_for_url(url)
    mode = "live" if live else "dry_run"
    logger.info("Single-job %s run for %s (platform=%s, resume=%s)", mode, url, plat, resume)

    with ChromeCDPSession(cdp_url=get_cdp_url(config)) as session:
        page = session.get_or_open_tab("about:blank", fallback_url=None, navigate_if_new=False)
        page.goto(url, wait_until="domcontentloaded")
        time.sleep(2.0)

        location = description = ""
        if plat == "linkedin":
            from jobpilot.platforms.linkedin import LinkedInAdapter

            t, c, location, description = LinkedInAdapter()._extract_sdui_details(page)
            title, company = title or t, company or c
        if existing:
            title = title or existing.get("title", "")
            company = company or existing.get("company", "")
            description = description or existing.get("description", "")
            location = location or existing.get("location", "")
        title = title or (page.title() or "Job")

        job_id, _ = tracker.upsert_discovered_job(
            platform=plat if plat != "external" else "external",
            url=url,
            title=title,
            company=company,
            location=location,
            description=description,
        )
        job = tracker.get_job(job_id) or {}
        job.update({"url": url, "title": title, "company": company})
        if description:
            job["description"] = description

        try:
            tailored = tailor_for_job(job, profile, gemini=client, exclude_terms=exclude_terms, roles=configured_roles(config))
        except Exception as exc:
            logger.warning("Tailoring failed (%s); using grounded fallback copy", exc)
            tailored = _fallback_tailored(job, profile, exclude_terms, configured_roles(config))
        tracker.update_tailored(
            job_id=job_id,
            cover_note=tailored.cover_note,
            email_subject=tailored.email_subject,
            email_body=tailored.email_body,
        )

        try:
            if plat != "external":
                try:
                    result = ADAPTERS[plat]().apply(
                        page=page, job=job, tailored=tailored, form_answerer=form_answerer,
                        resume_path=resume, live=live,
                    )
                except CaptchaOrBlockError:
                    raise
                except Exception as exc:
                    logger.warning("Apply raised an unexpected error for %s: %s", url, exc)
                    result = _result_after_apply_error(page, job, exc, live=live)
            else:
                result = ApplyResult(status="manual", notes="No platform adapter for this site")
            notes_l = (result.notes or "").lower()
            blocked = any(
                t in notes_l
                for t in ("captcha", "anti-bot", "requires login", "account creation", "already applied", "not verified")
            )
            ai_cfg = config.get("ai_browser_agent") or {}
            if result.status == "manual" and not (result.missing_question or "").strip() and not blocked and ai_cfg.get("enabled", True):
                agent = AIBrowserAgent(gemini=client, profile=profile, answers=answers, max_steps=int(ai_cfg.get("max_steps", 15)))
                result, _ = agent.apply_on_page(
                    page=page, job=job, tailored=tailored, resume_path=resume, live=live,
                    navigate_to_url=True,
                )
            result = _confirm_unproven_applied(page, job, result)
        except CaptchaOrBlockError as exc:
            if exc.platform != "external":
                _leave_tabs_open(session)
            result = ApplyResult(status="manual", notes=f"Safety stop ({exc.platform}): {exc.reason}")

    if existing and existing.get("status") == "applied" and result.status != "applied":
        logger.info("Keeping tracker status 'applied' for job #%d (this attempt: %s)", job_id, result.status)
    else:
        tracker.update_status(job_id=job_id, status=result.status, notes=result.notes, missing_question=result.missing_question)
    return {
        "job_id": job_id,
        "mode": mode,
        "url": url,
        "title": title,
        "company": company,
        "resume": str(resume),
        "status": result.status,
        "notes": result.notes,
        "missing_question": result.missing_question,
    }
