"""JobPilot v2 orchestration engine: autopilot, setup, run_pipeline, daemon, status, daily summary."""

from __future__ import annotations

import copy
import json
import os
import re
import time
from collections.abc import Callable
from contextlib import nullcontext
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from jobpilot import approvals
from jobpilot.ai_browser_agent import AIBrowserAgent, extract_visible_recruiter_email
from jobpilot.ats_resume import build_ats_resume
from jobpilot.browse_bridge import action_may_have_landed
from jobpilot.browser import (
    PLATFORM_DOMAINS,
    BrowserSession,
    ChromeCDPSession,
    ChromeNotRunningError,
    check_site_login,
)
from jobpilot.config import DEFAULT_PROJECT_ROOT, get_cdp_url, get_exclude_terms, load_answers, resolve_path
from jobpilot.emailer import dispatch_recruiter_email, process_due_followups
from jobpilot.forms import FormAnswerer, ManualRequiredError
from jobpilot.gemini_client import ExcludedTermError, GeminiClient
from jobpilot.logger import get_logger
from jobpilot.matcher import (
    MatchDecision,
    cooldown_blocks,
    decision_fingerprint,
    evaluate_job,
    extract_url_min_years,
    passes_free_checks,
)
from jobpilot.platforms import ADAPTERS
from jobpilot.platforms.base import ApplyResult, DiscoveryBudget
from jobpilot.profile_optimizer import maybe_run_periodic_profile_sync, maybe_run_weekly_naukri_refresh
from jobpilot.resume_parser import load_profile, needs_profile_refresh, parse_resume
from jobpilot.roles import configured_roles
from jobpilot.safety import (
    CaptchaOrBlockError,
    is_lost_tab_error,
    is_within_active_hours,
    random_delay,
    tab_is_gone,
)
from jobpilot.self_trainer import ask_user_if_interactive
from jobpilot.tailor import TailoredContent, tailor_for_job
from jobpilot.tracker import MAX_TOTAL_ATTEMPTS, JobTracker, is_unconfirmed
from jobpilot.workflow import (
    build_manual_kit,
    is_hard_blocked,
    is_page_remark,
    is_retryable,
    keyword_scored,
    load_review_answers,
    needs_review_for_experience,
    open_questions,
    preflight_job,
    requeue_job,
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


def _answerable(form_answerer: FormAnswerer, question: str, options: list[str], job: dict[str, Any]) -> bool:
    """Whether a saved answer settles this question today, checked against the choices the form offered."""
    can_answer = getattr(form_answerer, "can_answer", None)
    try:
        if callable(can_answer):
            verdict = can_answer(question, options or None, job)
            if isinstance(verdict, bool):
                return verdict
        # Saved and deterministic answers only: an AI answer must not requeue a job.
        begin = getattr(form_answerer, "begin_job", None)
        if callable(begin):
            begin("defer")
        form_answerer.answer_question(question, options=options or None, job_context=job)
        return True
    except Exception:
        return False


def _saved_options(job: dict[str, Any]) -> list[str]:
    try:
        options = json.loads(job.get("question_options") or "[]")
    except ValueError:
        return []
    return [str(o) for o in options] if isinstance(options, list) else []


def requeue_resolved_manual_jobs(
    tracker: JobTracker,
    form_answerer: FormAnswerer,
    platform: str | None = None,
    max_attempts: int = 3,
    max_total_attempts: int = MAX_TOTAL_ATTEMPTS,
    config: dict[str, Any] | None = None,
) -> int:
    """Re-queue manual jobs whose recorded missing_question now resolves cleanly without guessing.

    A job that used up its tries gets them back once per question, when that question becomes
    answerable; `max_total_attempts` ends it for good. Jobs handed to you with a kit, hard blocks
    and refusals ("not eligible: Bhopal only") stay where they are: none of them is a question
    that a saved answer can settle, and re-queueing them repeats the same failed attempt.
    """
    manual_jobs = tracker.list_manual_jobs(limit=500)
    requeued = 0
    for job in manual_jobs:
        if platform and job.get("platform") != platform.lower():
            continue
        question = (job.get("missing_question") or "").strip()
        if not question or is_page_remark(question):
            continue
        if job.get("lane") == "you_apply" or is_hard_blocked(str(job.get("notes") or "")):
            continue
        if _REFUSAL_NOT_QUESTION_RE.search(question) or int(job.get("attempts_total") or 0) >= max_total_attempts:
            continue
        if not _answerable(form_answerer, question, _saved_options(job), job):
            continue
        used_up = int(job.get("attempts") or 0) >= max_attempts
        if used_up and tracker.grant_tries(job["id"], question, max_total_attempts) is not True:
            continue
        if not requeue_job(tracker, job, f"Auto-requeued: '{question}' now resolves from profile/answers"):
            continue
        requeued += 1
        logger.info("Re-queued manual job #%d (%s) after resolving question %r", job["id"], job["title"], question)
    return requeued


def waiting_for_yes(tracker: JobTracker, platform: str | None = None) -> list[dict[str, Any]]:
    """Jobs without a yes today: those whose form was filled, by a review or a dry run, and today's list."""
    listed = {i["job_id"]: i["state"] for i in approvals.todays_list(tracker.db_path)}
    rows = tracker.list_review_jobs(platform=platform) + tracker.list_jobs(status="dry_run_ok", platform=platform)
    rows += [
        j for j in tracker.list_jobs(status="queued", platform=platform, limit=100000) if listed.get(j["id"]) == "shown"
    ]
    return sorted((j for j in rows if listed.get(j["id"]) != "approved"), key=lambda j: (-(j["score"] or 0), j["id"]))


def _next_step(tracker: JobTracker, summary: dict[str, Any]) -> str:
    """What only you can do after this run: nothing is sent without your yes."""
    waiting = sum(st.get("waiting", 0) for st in summary["platforms"].values())
    if not waiting and not waiting_for_yes(tracker):
        return ""
    return "Jobs wait for your yes. See the list: python main.py today. Then: python main.py approve-today <job id>"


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
        *([f"- **Approvals cancelled:** {summary['approvals_cancelled']}"] if summary.get("approvals_cancelled") else []),
        *(f"- **{p} stopped:** {why}" for p, why in (summary.get("blocked_sites") or {}).items()),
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

    not_sent = [line for st in (summary.get("platforms") or {}).values() for line in st.get("not_sent", [])]
    if not_sent:
        lines.extend(["", "## Approved But Not Sent", *(f"- {line}" for line in not_sent)])

    deferred = sum(st.get("deferred", 0) for st in (summary.get("platforms") or {}).values())
    if deferred:
        lines.extend(["", f"{deferred} job(s) wait because the AI scorer was not available. The next run scores them."])

    held = approvals.held_back(tracker.db_path, config)
    if held:
        lines.extend(["", f"## Not On Today's List ({len(held)})", *approvals._held_text(held)])

    filled = waiting_for_yes(tracker)
    headings = {
        "review": "Waiting For Your Approval", "dry_run_ok": "Passed A Dry Run, Waiting For Your Yes",
        "queued": "On Today's List, Waiting For Your Yes",
    }
    for status, heading in headings.items():
        rows = [j for j in filled if j["status"] == status][:30]
        if rows:
            lines.extend(["", f"## {heading} (run `python main.py today`)"])
            lines.extend(
                f"- **#{j['id']} {j['title']}** ({j['company']}) score={j.get('score')}: {j['url']} | "
                f"yes: `python main.py approve-today {j['id']}`"
                for j in rows
            )

    kits = tracker.list_you_apply_jobs()
    if kits:
        lines.extend(["", f"## Apply By Hand ({len(kits)} in all: `python main.py kits`)"])
        for k in kits[:30]:
            later = " | a later run may try again" if k.get("lane") == "retry" else ""
            lines.append(
                f"- **#{k['id']} {k['title']}** ({k['company']}): {k['url']} | kit: `{k.get('kit_path') or 'none'}`{later}"
            )

    questions = open_questions(tracker)
    if questions:
        lines.extend(["", "## Questions Blocking Jobs (answer once with `python main.py train`)"])
        for q, n in questions[:15]:
            lines.append(f"- ({n} job{'s' if n != 1 else ''}) {q}")

    manual_jobs = tracker.list_manual_jobs(limit=15)
    if manual_jobs:
        total = tracker.get_status_counts()["manual"]
        lines.extend(["", "## Needs Your Answer (Manual Queue)", f"{total} in all, the newest first:"])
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
    for plat, why in (summary.get("blocked_sites") or {}).items():
        print(f"{plat} was stopped by a safety check: {why}")
    if summary.get("approvals_cancelled"):
        print(summary["approvals_cancelled"])
    for st in (summary.get("platforms") or {}).values():
        for line in st.get("not_sent", []):
            print(f"Approved but not sent: {line}")
    if summary.get("next_step"):
        print(summary["next_step"])


def _uses_batch_discover_mock(adapter: Any) -> bool:
    """Return True when tests replaced adapter.discover with a mock (preserving batch ordering)."""
    from unittest.mock import NonCallableMock

    if isinstance(adapter, NonCallableMock) or isinstance(getattr(adapter, "discover", None), NonCallableMock):
        return True
    inst_dict = getattr(adapter, "__dict__", {})
    return "discover" in inst_dict and "iter_discover" not in inst_dict


class TabLostError(RuntimeError):
    """The browser tab was gone twice in a row: stop this site, its next jobs would fail the same way."""


def _new_tab(page: Any) -> Any:
    tab = page.context.new_page()
    tab.set_default_timeout(15000)
    tab.set_default_navigation_timeout(20000)
    return tab


class _JobTab:
    """The browser tab one job is applied on, its one replacement when it is lost, and whether it stays open."""

    def __init__(self, page: Any, own: bool = False) -> None:
        self.page = page
        self._own = own  # opened for this job, so closed after it
        self._lost = False
        self._kept = False
        # Only the opencode browser closes tabs by itself, and only it needs to know which to keep.
        self._can_keep = hasattr(type(page), "keep_open")
        self._before: set[str] = page.open_tabs() if self._can_keep else set()

    def replace(self) -> Any:
        """A new tab for one more try; a second loss raises TabLostError."""
        if self._lost:
            raise TabLostError("the browser tab was lost twice")
        self._lost = True
        try:
            self.page, self._own = _new_tab(self.page), True
        except Exception as exc:
            raise TabLostError(f"no new browser tab could be opened: {str(exc)[:160]}") from exc
        logger.info("The browser tab was lost; trying once more on a new one")
        return self.page

    def keep_open(self) -> None:
        """Leave this tab and what it opened to the user: a filled form is waiting in it."""
        self._kept = True
        if self._can_keep:
            try:
                self.page.keep_open(self._before)
            except Exception as exc:
                logger.warning("Could not mark the filled form's tab to stay open: %s", exc)

    @property
    def used_up(self) -> bool:
        return self._kept or self._lost

    def close(self) -> None:
        if self._kept or not self._own:
            return
        try:
            self.page.close()
        except Exception as exc:
            logger.debug("Job tab not closed: %s", exc)


class _EngineAnswerer(FormAnswerer):
    """FormAnswerer that keeps an application to what you have seen.

    It remembers which choices a form offered for a question it could not answer, and which answers
    need your yes first (legal ones and consent). On an approved application only saved facts and
    answers on the approved list are given; anything else stops it, and no AI is asked.
    """

    refused_options: dict[str, list[str]]
    needs_yes: dict[str, str]  # question -> the saved answer that you have to approve for this job
    approved_only = False

    def begin_job(self, *args: Any, **kwargs: Any) -> None:
        self.refused_options, self.needs_yes, self.approved_only = {}, {}, False
        super().begin_job(*args, **kwargs)

    def begin_approved(self, approved_answers: dict[str, str]) -> None:
        self.begin_job("allow", approved_answers)
        self.approved_only = True

    def require_yes(self, question: str, answer: str, options: list[str] | None = None) -> None:
        """Note an answer that only you may give. On an approved application it also stops the form."""
        key = question.strip()
        if self.approved_answers.get(key.lower()) == answer:
            return
        self.needs_yes[key] = answer
        if self.approved_only:
            raise ManualRequiredError(key, "This answer needs your yes on the daily list first", options)

    def answer_question(self, question: str, options: list[str] | None = None, *args: Any, **kwargs: Any) -> str:
        ai, written = self.gemini, len(self.ai_answers)
        if self.approved_only:
            self.gemini = None  # what an AI writes now is something you never saw
        try:
            answer = super().answer_question(question, options, *args, **kwargs)
        except ManualRequiredError as exc:
            choices = getattr(exc, "options", None) or options or []
            self.__dict__.setdefault("refused_options", {})[exc.question.strip()] = [str(o) for o in choices]
            raise
        finally:
            self.gemini = ai
        by_ai = len(self.ai_answers) > written  # kept in ai_answers already, and shown to you from there
        if not by_ai and not approvals.answer_allowed(question, answer, approvals.SAVED):
            self.require_yes(question, answer, options)
        return answer

    def for_agent(self, answers: dict[str, Any]) -> _EngineAnswerer:
        """The same rules for the AI agent, which may only type what your saved facts say."""
        twin = copy.copy(self)
        twin.answers, twin.gemini, twin.exclude_terms, twin.ai_deferred = answers, None, [], []
        return twin


def _new_agent(
    config: dict[str, Any], client: GeminiClient, profile: dict[str, Any], form_answerer: _EngineAnswerer
) -> AIBrowserAgent | None:
    """The AI browser agent, held to the same answers as the forms; None when it is switched off."""
    ai_cfg = config.get("ai_browser_agent") or {}
    if not ai_cfg.get("enabled", True):
        return None
    agent = AIBrowserAgent(
        gemini=client, profile=profile, answers=form_answerer.answers, max_steps=int(ai_cfg.get("max_steps", 15))
    )
    agent._answerer = lambda: form_answerer.for_agent(agent.answers)
    return agent


def _config_name(config: dict[str, Any]) -> str:
    """Which config made a decision: "main" for config.yaml, "us" for config.us.yaml (set by main.py)."""
    return str(config.get("_config_name") or "main")


def _save_decision(
    tracker: JobTracker, job_id: int, decision: Any, config: dict[str, Any], profile: dict[str, Any] | None
) -> bool:
    """Store a match decision with the rules and the config that made it.

    A skip that only the keyword scorer made is no decision: the job stays 'found', and the next
    run scores it. Returns False in that case.
    """
    settled = decision.status != "skipped" or not keyword_scored(decision.reason)
    tracker.update_match(
        job_id=job_id,
        score=decision.score,
        years_required=decision.years_required,
        match_reason=decision.reason,
        status=decision.status if settled else "found",
        notes=decision.notes if settled else f"Waiting for the AI scorer. Counting keywords said: {decision.notes}",
        skip_category=decision.skip_category if settled else "",
        decision_key=decision_fingerprint(config, profile) if profile is not None and settled else "",
        decided_by=_config_name(config),
    )
    return settled


def _skip_job(
    tracker: JobTracker,
    job: dict[str, Any],
    reason: str,
    category: str,
    config: dict[str, Any],
    profile: dict[str, Any] | None,
    years: float | None = None,
) -> str:
    """Skip a job that was already scored, keeping its score; returns the reason."""
    decision = MatchDecision(
        score=job.get("score"),
        years_required=job.get("years_required") if years is None else years,
        reason=job.get("match_reason", ""),
        status="skipped",
        notes=reason,
        skip_category=category,
        matched_skills=[],
        missing_skills=[],
    )
    _save_decision(tracker, job["id"], decision, config, profile)
    return reason


def _reason_not_to_apply(
    job: dict[str, Any], config: dict[str, Any], profile: dict[str, Any], tracker: JobTracker, live: bool,
    approved: bool = False,
) -> str:
    """The checks made right before an application, on saved facts only. A failing job is marked skipped.

    Of two copies of a job, an approved one is the one you chose; the last check still refuses it
    when the other copy was sent.
    """
    company = (job.get("company") or "").strip()
    reason = cooldown_blocks(tracker, job["title"], company, config) if live and company else ""
    if reason:
        return _skip_job(tracker, job, reason, "recent_company", config, profile)
    dup = None if approved else tracker.find_cross_platform_duplicate(job["title"], company, exclude_job_id=job["id"])
    if dup is not None:
        reason = f"Cross-platform duplicate of job #{dup['id']} on {dup['platform']}"
        return _skip_job(tracker, job, reason, "cross_platform_duplicate", config, profile)
    return _experience_gate(job, config, tracker, profile)


def _tidy_result(result: ApplyResult) -> ApplyResult:
    """One wording for "may have been sent", and no remark about the page saved as a question."""
    if result.status != "manual":
        return result
    if is_unconfirmed(result.notes):
        if not _is_unverified(result):
            result.notes = f"NOT verified: check the site or your email before applying again. ({result.notes})"
        result.missing_question, result.handoff = "", False
    elif is_page_remark(result.missing_question):
        result.notes = f"Apply error: {result.missing_question} ({result.notes})"[:600]
        result.missing_question = ""
    return result


def _save_result_details(
    tracker: JobTracker,
    job: dict[str, Any],
    result: ApplyResult,
    form_answerer: Any,
    resume: Path,
    live: bool,
    max_total: int,
) -> None:
    """What an attempt found out besides its status: company page, blocking question, CV that was sent."""
    if job.get("apply_type") == "external":
        tracker.set_fields(job["id"], apply_type="external")  # the site hides that button once it was clicked
    if isinstance(result.company_url, str) and result.company_url:
        tracker.record_company_url(job["id"], result.company_url)
    question = (result.missing_question or "").strip() if result.status == "manual" else ""
    refused = getattr(form_answerer, "refused_options", None)
    options = refused.get(question, []) if isinstance(refused, dict) and question else []
    tracker.set_fields(job["id"], question_options=json.dumps(options, ensure_ascii=False) if options else "")
    if question and tracker.note_blocking_question(job["id"], question, max_total) is True:
        logger.info("Job #%d got further, to a new question; its tries start again", job["id"])
    if live and (result.status == "applied" or _is_unverified(result)):
        tracker.set_fields(job["id"], resume_sent=_cv_that_went(job, resume))


def _cv_that_went(job: dict[str, Any], resume: Path) -> str:
    """Which CV went out, as the adapter reported it right before the click."""
    sent, site = job.get("_cv_sent") or {}, approvals.site_name(str(job.get("platform") or "site"))
    kind = sent.get("kind") or ("site_profile" if approvals.is_naukri_quick(job) else "uploaded")
    said = {
        "site_profile": f"{site} profile CV", "stored": f"Stored on {site}: {sent.get('name')}", "none": "No CV",
        "later": "No CV: the form ended before it asked for one",
    }
    return said.get(kind, str(resume))


def _manual_lane(tracker: JobTracker, job_id: int, result: ApplyResult, wf: dict[str, Any]) -> str:
    """Who acts next on a manual job: you ('you_apply'), a later run ('retry'), or your answer ('').

    'retry' is only promised when the requeue step would really take the job.
    """
    if is_hard_blocked(result.notes) or result.keep_tab_open:
        return "you_apply"
    if (result.missing_question or "").strip():
        return ""
    row = tracker.get_job(job_id) or {}
    used_up = (
        int(row.get("attempts") or 0) >= wf["max_attempts"]
        or int(row.get("attempts_total") or 0) >= wf["max_total_attempts"]
    )
    return "retry" if is_retryable(result.notes) and not used_up else "you_apply"


# --- The daily yes: nothing is submitted without one ---


def _site_done(tracker: JobTracker, plat: str, config: dict[str, Any], live: bool) -> bool:
    """The site's places for today are used up. Submissions it did not confirm use one as well."""
    limit = approvals.site_limit(config, plat)
    if live:
        full = approvals.usage_today(tracker.db_path, plat, config=config)["left"] <= 0
    else:
        full = tracker.count_today_applications(plat, statuses=("applied", "dry_run_ok")) >= limit
    if full:
        logger.info("[%s] Daily cap reached (%d); nothing more is applied to there today", plat, limit)
    return full


def _stop_site(tracker: JobTracker, plat: str, reason: str) -> None:
    """Leave a site alone until the day ends, after a block, a security check or a limit warning."""
    try:
        approvals.stop_site(tracker.db_path, plat, reason)
    except Exception as exc:
        logger.error("[%s] The stop for today could not be saved: %s", plat, exc)


class SiteLimitError(CaptchaOrBlockError):
    """The site takes no more applications today, and said so before anything was sent."""


_SITE_LIMIT_RE = re.compile(
    r"too many (?:applications|requests)|"
    r"\b(?:daily|weekly|application) limit\b|\blimit\b.{0,40}\breached\b|\breached\b.{0,40}\blimit\b",
    re.I,
)
# The site itself warned, although the attempt ended with a result and not with a CaptchaOrBlockError.
_SITE_WARNING_RE = re.compile(rf"safety check|check appeared after submit|{_SITE_LIMIT_RE.pattern}", re.I)


def _site_warning(job: dict[str, Any], result: ApplyResult) -> str:
    """The job site's own warning in a result, or "". A check on an employer's page is not the site's."""
    notes = result.notes or ""
    if job.get("apply_type") == "external" or "external" in notes.lower():
        return ""
    return notes[:200] if _SITE_WARNING_RE.search(notes) else ""


def _limit_before_submit(job: dict[str, Any], result: ApplyResult) -> bool:
    """The site's daily limit ended this attempt before the click, so the job is as good as untried."""
    return (
        result.status == "manual"
        and not (result.missing_question or "").strip()
        and not _is_unverified(result)
        and not _submit_may_have_run(job)
        and bool(_SITE_LIMIT_RE.search(_site_warning(job, result)))
    )


def _files_to_send(job: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    files = approvals.job_files(job, ctx["config"])
    if ctx.get("own_resume") and not approvals.is_site_cv(files["cv"]):
        files["cv"] = ctx["own_resume"]  # apply-url --resume: it must be the very file you approved
    return files


def _why_not_submit(job: dict[str, Any], ctx: dict[str, Any]) -> list[str]:
    """The last check, asked early so that no page is opened for a job that may not be sent."""
    answers = approvals.job_answers(job, ctx["form_answerer"].answers, ctx["form_answerer"].profile)
    return approvals.last_check(ctx["tracker"].db_path, job, _files_to_send(job, ctx), answers, ctx["config"])


def _cv_needs_reading(config: dict[str, Any]) -> bool:
    """Is data/resume.pdf another file than the one your profile was read from?"""
    root, cand = Path(config.get("_project_root", DEFAULT_PROJECT_ROOT)), config.get("candidate") or {}
    return needs_profile_refresh(
        resolve_path(cand.get("resume_path", "data/resume.pdf"), root),
        resolve_path(cand.get("profile_path", "data/profile.json"), root),
    )


def _cancel_outdated_yes(config: dict[str, Any], tracker: JobTracker, new_cv: bool) -> str:
    """A changed CV or profile ends every yes of today. Returns the message for you, or ""."""
    if new_cv:
        why = "Your CV file is not the one your profile was read from. Read it with: python main.py setup."
    elif approvals.profile_changed(tracker.db_path):
        why = "Your profile changed after you said yes."
    else:
        return ""
    count = approvals.cancel_today(tracker.db_path)
    message = f"{why} Today's approvals were cancelled ({count}). Look at the list again: python main.py today"
    logger.warning("%s", message)
    return message


def _submit_may_have_run(job: dict[str, Any]) -> bool:
    """The last check let a click through in this attempt."""
    gate = job.get("_before_submit")
    return isinstance(gate, approvals.SubmitGate) and gate.passed


def _fills_form_first(job: dict[str, Any], config: dict[str, Any]) -> bool:
    """A live run fills this unapproved form without sending it, so that you see its answers on the list."""
    return bool(workflow_cfg(config)["review_lane"]) or needs_review_for_experience(job, config)


def _needs_preparing(job: dict[str, Any], ctx: dict[str, Any], why: list[str]) -> bool:
    """An unapproved job: is there still something to write before you can say yes to it?"""
    db = ctx["tracker"].db_path
    listed = approvals.listed_today(db, job["id"])
    if listed == "approved":
        _note_not_sent(job, ctx, why)
    if listed and job.get("cover_note"):
        return False  # you have seen these documents, so they stay as they are
    if not approvals.may_be_listed(db, ctx["config"], job["id"]):
        return False
    return _fills_form_first(job, ctx["config"]) or not _documents_current(job, ctx)


def _park_unconfirmed(job: dict[str, Any], ctx: dict[str, Any]) -> None:
    """An old row that was queued again although Submit had been clicked. Only you can check it."""
    note = f"NOT verified: an earlier attempt may have sent this. Check before applying again. ({job['notes']})"
    ctx["tracker"].update_status(job_id=job["id"], status="manual", notes=note[:600], missing_question="")
    ctx["tracker"].set_fields(job["id"], lane="you_apply")
    ctx["plat_stats"]["manual"] += 1
    logger.info("[%s] Not applying to #%d: it may already have been sent", ctx["plat"], job["id"])


def _before_opening(job: dict[str, Any], ctx: dict[str, Any]) -> str:
    """Everything that can be decided from saved facts: "go", "stop", or "cap" when the site is done for today."""
    tracker, config, live, stats = ctx["tracker"], ctx["config"], ctx["live"], ctx["plat_stats"]
    if _site_done(tracker, ctx["plat"], config, live):
        return "cap"
    if approvals._may_have_been_sent(job):
        _park_unconfirmed(job, ctx)
        return "stop"
    if live and (outdated := _cancel_outdated_yes(config, tracker, ctx["watch_cv"] and _cv_needs_reading(config))):
        stats["error"] = outdated
        return "cap"  # the run still holds the old profile
    why_not = _why_not_submit(job, ctx) if live else []
    reason = _reason_not_to_apply(job, config, ctx["profile"], tracker, live, approved=live and not why_not)
    if reason:
        if live and not why_not:
            _note_not_sent(job, ctx, [reason])
        stats["skipped"] += 1
        logger.info("[%s] Skipped #%d '%s' (%s): %s", ctx["plat"], job["id"], job["title"], job["company"], reason)
        return "stop"
    if why_not and not _needs_preparing(job, ctx, why_not):
        stats["waiting"] = stats.get("waiting", 0) + 1
        logger.info("[%s] #%d '%s' is not sent: %s", ctx["plat"], job["id"], job["title"], " ".join(why_not))
        return "stop"
    reason = _confirm_heuristic_score(job, ctx["profile"], ctx["client"], config, tracker)
    if reason:
        if live and not why_not:
            _note_not_sent(job, ctx, [reason])
        _count_drop(stats, reason)
        logger.info("[%s] Not applying to #%d '%s': %s", ctx["plat"], job["id"], job["title"], reason)
        return "stop"
    return "go"


def _count_drop(stats: dict[str, Any], reason: str) -> None:
    key = "deferred" if reason.startswith("Deferred") else "skipped"
    stats[key] = stats.get(key, 0) + 1


# --- The letter and the CV of a job ---


def _documents_key(profile: dict[str, Any]) -> str:
    return decision_fingerprint(None, profile)


def _wants_own_cv(job: dict[str, Any], config: dict[str, Any]) -> bool:
    """None is written for a job whose form takes no file of ours."""
    minimum = int((config.get("matching") or {}).get("tailor_resume_min_score", 85))
    return (job.get("score") or 0) >= minimum and not approvals.site_cv(job)


def _documents_current(job: dict[str, Any], ctx: dict[str, Any]) -> bool:
    """The saved letter and CV exist and were written from today's profile."""
    if not job.get("cover_note") or job.get("documents_key") != _documents_key(ctx["profile"]):
        return False
    own_cv = ctx["root"] / "data" / "resumes" / f"cv_job_{job['id']}.pdf"
    return own_cv.exists() or not _wants_own_cv(job, ctx["config"])


def _saved_documents(job: dict[str, Any], ctx: dict[str, Any]) -> tuple[TailoredContent, Path]:
    cv = _files_to_send(job, ctx)["cv"]
    tailored = TailoredContent(
        cover_note=job.get("cover_note") or "",
        email_subject=job.get("email_subject") or "",
        email_body=job.get("email_body") or "",
    )
    return tailored, ctx["resume_path"] if approvals.is_site_cv(cv) else Path(cv)


def _write_documents(
    job: dict[str, Any], ctx: dict[str, Any], own_cv: bool | None = None
) -> tuple[TailoredContent, Path]:
    """Write and save a new letter, and a CV for this job when it is worth one. May raise ExcludedTermError."""
    tracker, profile = ctx["tracker"], ctx["profile"]
    tailored = tailor_for_job(job, profile, gemini=ctx["client"], exclude_terms=ctx["exclude_terms"])
    text = {
        "cover_note": tailored.cover_note,
        "email_subject": tailored.email_subject,
        "email_body": tailored.email_body,
    }
    tracker.update_tailored(job_id=job["id"], **text)
    key = _documents_key(profile)
    tracker.set_fields(job["id"], documents_key=key)
    job.update(text, documents_key=key)
    resume = ctx["resume_path"]
    if own_cv is None:
        own_cv = _wants_own_cv(job, ctx["config"]) and not ctx.get("own_resume")
    if own_cv:
        resume = build_ats_resume(
            profile=profile,
            job=job,
            tailored=tailored,
            out_dir=ctx["root"] / "data" / "resumes",
            fallback_resume_path=ctx["resume_path"],
            exclude_terms=ctx["exclude_terms"],
            roles=configured_roles(ctx["config"]),
        )
    return tailored, resume


def _documents(
    job: dict[str, Any], ctx: dict[str, Any], rewrite: bool, approved: bool = False
) -> tuple[TailoredContent, Path] | None:
    """The saved documents when you have seen them or they are still right, else new ones.

    None when the new copy had to be thrown away; the job is then marked manual.
    """
    listed = bool(approvals.listed_today(ctx["tracker"].db_path, job["id"]))
    if approved or (listed and job.get("cover_note")) or (not rewrite and _documents_current(job, ctx)):
        return _saved_documents(job, ctx)
    try:
        return _write_documents(job, ctx)
    except ExcludedTermError as exc:
        logger.error("Discarded tailored output for job #%d (%s): %s", job["id"], job["title"], exc)
        note = f"Generated copy discarded (excluded term): {exc}"
        ctx["tracker"].update_status(job_id=job["id"], status="manual", notes=note)
        ctx["plat_stats"]["manual"] += 1
        return None


# --- One application ---

_NO_AGENT_TOKENS = (
    "captcha", "anti-bot", "requires login", "account creation", "safety trigger", "not submitting",
    "stopped before submit", "already applied",
)


class _Application:
    """One try at one job: the site's form, then the AI agent where it may take over.

    live is only true for a job you approved today. Then job["_before_submit"] is the last check,
    which the adapter or the agent asks right before the click that sends the application.
    """

    def __init__(self, job: dict[str, Any], ctx: dict[str, Any], tailored: TailoredContent, resume: Path, live: bool):
        self.job, self.ctx, self.tailored, self.resume, self.live = job, ctx, tailored, resume, live
        self.answerer, self.agent = ctx["form_answerer"], ctx["ai_agent"]
        self.gate: approvals.SubmitGate | None = None
        job.pop("_before_submit", None)
        if live:
            self.gate = job["_before_submit"] = approvals.SubmitGate(
                ctx["tracker"].db_path, ctx["config"], job, tailored.cover_note, resume, self.answerer
            )

    def run(self, page: Any) -> tuple[ApplyResult, str]:
        """One pass over the form; also returns a recruiter address the agent saw."""
        if self.live:
            self.answerer.begin_approved(load_review_answers(self.job))
        else:
            self.answerer.begin_job("allow")
        self.answerer.page_agent = self.agent  # external forms use it on their own tab
        result, email = self._call_adapter(page), ""
        if self._ask_user(result):
            result = self._call_adapter(page, label="Retry apply error")
        if self._agent_may_try(result):
            result, email = self._call_agent(page, result)
        return self._settle(result), email

    def _call_adapter(self, page: Any, label: str = "Apply error") -> ApplyResult:
        job, plat = self.job, self.ctx["plat"]
        try:
            result = self.ctx["adapter"].apply(
                page=page,
                job=job,
                tailored=self.tailored,
                form_answerer=self.answerer,
                resume_path=self.resume,
                live=self.live,
            )
        except CaptchaOrBlockError as exc:
            if exc.platform != "external":
                raise
            logger.warning("[%s] External site check for #%d (%s): %s", plat, job["id"], job["title"], exc.reason)
            result = ApplyResult(status="manual", notes=f"External site CAPTCHA/block: {exc.reason}")
        except Exception as exc:
            logger.warning("[%s] Apply raised unexpected error for #%d (%s): %s", plat, job["id"], job["title"], exc)
            result = _result_after_apply_error(page, job, exc, live=self.live, label=label)
        return _tidy_result(result)

    def _ask_user(self, result: ApplyResult) -> bool:
        """Ask at the keyboard. Never for an approved job: a new answer would not be the one you approved."""
        path, question = self.ctx["answers_path"], (result.missing_question or "").strip()
        if self.live or result.status != "manual" or not question or path is None:
            return False
        choices = (getattr(self.answerer, "refused_options", None) or {}).get(question)
        return bool(
            ask_user_if_interactive(question, path, form_answerer=self.answerer, job_context=self.job, options=choices)
        )

    def _agent_may_try(self, result: ApplyResult) -> bool:
        notes = (result.notes or "").lower()
        return not (
            result.status != "manual"
            or self.agent is None
            or result.tab_lost
            or (result.missing_question or "").strip()
            or result.handoff is False
            or is_unconfirmed(notes)
            or any(token in notes for token in _NO_AGENT_TOKENS)
            or (self.gate is not None and (self.gate.passed or self.gate.refused))
        )

    def _call_agent(self, page: Any, result: ApplyResult) -> tuple[ApplyResult, str]:
        job, plat, email = self.job, self.ctx["plat"], ""
        try:
            logger.info("[%s] Handing off #%d (%s) to AI browser agent...", plat, job["id"], job["title"])
            for _ in range(2):
                result, email = self.agent.apply_on_page(
                    page=page,
                    job=job,
                    tailored=self.tailored,
                    resume_path=self.resume,
                    live=self.live,
                    navigate_to_url=False,
                )
                if not self._ask_user(result):
                    break
                self.agent.answers = self.answerer.answers
        except CaptchaOrBlockError as exc:
            if exc.platform != "external":
                raise
            result = ApplyResult(status="manual", notes=f"External site CAPTCHA/block: {exc.reason}")
        except Exception as exc:
            logger.warning("[%s] AI browser agent fallback error for #%d: %s", plat, job["id"], exc)
            landed = self.live and (action_may_have_landed(exc) or _submit_may_have_run(job))
            if landed or is_lost_tab_error(exc):
                result = _result_after_apply_error(page, job, exc, live=self.live, label="AI agent error")
        return _tidy_result(result), email

    def _settle(self, result: ApplyResult) -> ApplyResult:
        """After the last check said yes, only proof or a new question says what became of the click."""
        if self.gate is None or not self.gate.passed:
            if self.live and result.status == "applied":
                logger.error("[%s] #%d was sent without the last check", self.ctx["plat"], self.job["id"])
            return result
        if result.status == "applied" or _is_unverified(result):
            sent = (self.job.get("_cv_sent") or {}).get("kind")
            if sent in ("none", "later") and not approvals.is_site_cv(approvals.site_cv(self.job)):
                result.notes = f"{result.notes} No CV went with it: the form did not ask for one."
            return result
        if (result.missing_question or "").strip():
            return result
        return _tidy_result(
            ApplyResult(
                status="manual",
                handoff=False,
                company_url=result.company_url,
                notes="NOT verified: Submit may have been clicked and the site did not confirm it. Check the site or "
                f"your email before applying again. ({result.notes})",
            )
        )


def _all_answers(job: dict[str, Any], form_answerer: Any) -> str:
    """The answers to show you with this job, as JSON: kept ones, new AI-written ones, and those needing a yes."""
    found = dict(load_review_answers(job))
    for used in getattr(form_answerer, "ai_answers", None) or []:
        found[used["question"]] = used["answer"]
    found.update(getattr(form_answerer, "needs_yes", None) or {})
    return json.dumps([{"question": q, "answer": a} for q, a in found.items()], ensure_ascii=False)


def _page_not_question(result: ApplyResult, form_answerer: Any, job: dict[str, Any]) -> ApplyResult:
    """A question your saved answers already settle did not stop the form: the page did.

    Kept as a question it would be asked of you for nothing, and the job would be tried again and
    again because it "now resolves".
    """
    question = (result.missing_question or "").strip()
    if result.status != "manual" or not question or question in getattr(form_answerer, "refused_options", {}):
        return result
    if _answerable(form_answerer, question, [], job):
        result.missing_question = ""
        result.notes = f"The page did not take your saved answer to '{question}'. {result.notes}"[:600]
    return result


def _waiting_for_your_yes(result: ApplyResult, form_answerer: Any) -> bool:
    """The form stopped at a question whose saved answer only you may give, such as a legal one."""
    waiting = {q.lower() for q in getattr(form_answerer, "needs_yes", None) or {}}
    return result.status == "manual" and (result.missing_question or "").strip().lower() in waiting


def _to_review(
    result: ApplyResult, form_answerer: Any, job: dict[str, Any], ctx: dict[str, Any], live: bool
) -> ApplyResult:
    """Turn a result that needs your eyes into 'review', with its answers; other results stay as they are."""
    if live and _waiting_for_your_yes(result, form_answerer):
        note = f"Nothing was sent: the form asks something that needs your yes first: {result.missing_question}"
    elif ctx["live"] and not live and result.status == "dry_run_ok":
        more_years = needs_review_for_experience(job, ctx["config"])
        why = "asks for more experience than your profile" if more_years else "uses AI-written answers"
        why = why if more_years or getattr(form_answerer, "ai_answers", None) else "nothing is sent without your yes"
        note = f"Form filled, waiting for your approval ({why}). {result.notes}"
    else:
        return result
    return ApplyResult(status="review", notes=note, company_url=result.company_url)


def _open_and_check(
    job: dict[str, Any], ctx: dict[str, Any], tab: _JobTab, fresh_tab: Callable[[], None]
) -> tuple[str, bool]:
    """Look at the job page before any work is spent on it: (why it is dropped or "", is the description new)."""
    tracker, config = ctx["tracker"], ctx["config"]
    pre = preflight_job(tab.page, job)
    if pre.kind == "unknown" and not pre.description and tab_is_gone(tab.page):
        fresh_tab()
        pre = preflight_job(tab.page, job)
    kind = _apply_type_to_store(job, pre.kind)
    if kind:
        tracker.set_fields(job["id"], apply_type=kind)
        job["apply_type"] = kind
    old_len = len(str(job.get("description") or ""))
    fuller = len(pre.description) > old_len
    if fuller:
        # Write from the full, current job description rather than the search-card snippet.
        job["description"] = pre.description
        tracker.set_fields(job["id"], description=pre.description)
        reason = _rescore_with_full_description(job, old_len, ctx["profile"], ctx["client"], config, tracker)
        if reason:
            return reason, True
    if pre.kind in ("closed", "already_applied"):
        reason = "Preflight: " + ("Job is closed" if pre.kind == "closed" else "Already applied on the site")
        tracker.update_status(job_id=job["id"], status="skipped", notes=reason)
        return reason, fuller
    return "", fuller


def _apply_queued_job(job: dict[str, Any], ctx: dict[str, Any], tab: _JobTab) -> None:
    """Handle one job that _before_opening let through, on its tab.

    A dry run fills the form. A live run sends a job you approved today, with the documents you saw;
    for any other job it only writes the documents (and may fill the form without sending it).
    """
    plat, tracker, config, stats = ctx["plat"], ctx["tracker"], ctx["config"], ctx["plat_stats"]
    approved = ctx["live"] and not _why_not_submit(job, ctx)
    fills_form = approved or not ctx["live"] or _fills_form_first(job, config)
    if fills_form:  # only then is it a try
        tracker.increment_attempts(job["id"])
        job["attempts"] = int(job.get("attempts") or 0) + 1  # the adapters tell a first try from a later one

    def not_tried() -> None:
        if fills_form:
            tracker.uncount_attempt(job["id"])

    def fresh_tab() -> None:
        """One more try on a new tab. A tab that is gone tried nothing, so without one no try is counted."""
        try:
            tab.replace()
        except TabLostError:
            not_tried()
            logger.warning("[%s] Tab lost again at #%d; its try is not counted", plat, job["id"])
            raise

    fuller = False
    if workflow_cfg(config)["preflight"]:
        reason, fuller = _open_and_check(job, ctx, tab, fresh_tab)
        if reason:
            if reason.startswith("Deferred"):
                not_tried()
            if approved:
                _note_not_sent(job, ctx, [reason])
            _count_drop(stats, reason)
            logger.info("[%s] Dropped #%d '%s' at preflight: %s", plat, job["id"], job["title"], reason)
            return
        # The page may have shown that this goes to a company site, which gets another CV than you saw.
        if approved and (why_not := _why_not_submit(job, ctx)):
            not_tried()
            _note_not_sent(job, ctx, why_not)
            return

    documents = _documents(job, ctx, rewrite=fuller, approved=approved)
    if documents is None:
        return
    if not fills_form:
        stats["waiting"] = stats.get("waiting", 0) + 1
        logger.info("[%s] #%d '%s' is ready for your yes; nothing was sent", plat, job["id"], job["title"])
        return
    tailored, resume = documents
    application = _Application(job, ctx, tailored, resume, live=approved)
    result, email = application.run(tab.page)
    if result.tab_lost and not _is_unverified(result):
        fresh_tab()
        result, email = application.run(tab.page)
        if result.tab_lost and not _is_unverified(result):
            fresh_tab()  # raises: the second loss ends this site's run
    if application.gate is not None and application.gate.refused and not application.gate.passed:
        not_tried()
        if job.get("apply_type") == "external":
            tracker.set_fields(job["id"], apply_type="external")
        if application.gate.other_cv is not None:
            _after_other_cv(job, ctx, application.gate, tailored, resume)
        _note_not_sent(job, ctx, application.gate.refused)
        return
    if _limit_before_submit(job, result):
        not_tried()
        why = f"{approvals.site_name(plat)} says that its daily limit is reached. Nothing was sent."
        _keep_waiting(job, ctx, f"{why} The job waits for the next day.")
        if approved:
            _note_not_sent(job, ctx, [why])
        raise SiteLimitError(plat, why, job["url"])

    result = _tidy_result(_confirm_unproven_applied(tab.page, job, result))
    if result.keep_tab_open:
        tab.keep_open()
    result = _record_result(job, ctx, result, tailored, resume, approved)
    _email_recruiter(job, ctx, result, tailored, resume, email, tab.page)
    warning = _site_warning(job, result)
    if warning:
        raise CaptchaOrBlockError(plat, warning, job["url"])
    if result.status in ("applied", "dry_run_ok"):
        random_delay(ctx["min_delay"], ctx["max_delay"])


def _after_other_cv(
    job: dict[str, Any], ctx: dict[str, Any], gate: approvals.SubmitGate, tailored: TailoredContent, resume: Path
) -> None:
    """The form takes another CV than you approved: the next list shows that one, or the job is left to you.

    Each choice is listed once for a job, so a form that keeps changing its mind ends with you.
    """
    tracker, choice = ctx["tracker"], str(gate.other_cv)
    new = choice != "unknown" and choice != (job.get("site_cv") or "") and not approvals.is_naukri_quick(job)
    most = workflow_cfg(ctx["config"])["max_total_attempts"]
    if new and tracker.grant_tries(job["id"], f"CV choice: {choice or 'our file'}", most):
        tracker.set_fields(job["id"], site_cv=choice)
        # Without the name of a stored file: words of the site must not be read as a note of ours.
        _keep_waiting(job, ctx, "Nothing was sent: the form takes another CV. The next list says which one.")
        return
    note = f"{gate.refused[0]} Nothing was sent. Please apply there yourself."
    _record_result(job, ctx, ApplyResult("manual", note, handoff=False), tailored, resume, live=True)


def _keep_waiting(job: dict[str, Any], ctx: dict[str, Any], note: str) -> None:
    """The job keeps its status and goes on a later list. What earlier attempts said is kept: adapters read it."""
    earlier = " ".join(str(job.get("notes") or "").split())
    ctx["tracker"].set_fields(job["id"], notes=f"{note} | was: {earlier[:400]}" if earlier else note)


def _note_not_sent(job: dict[str, Any], ctx: dict[str, Any], why: list[str]) -> None:
    """An approved job that may not be sent after all. It keeps its status, so it can be listed again."""
    approvals.end_outdated_yes(ctx["tracker"].db_path, ctx["config"], job["id"])
    ctx["plat_stats"].setdefault("not_sent", []).append(f"#{job['id']} {job['title']}: {' '.join(why)}")
    logger.warning("[%s] #%d '%s' was not sent: %s", ctx["plat"], job["id"], job["title"], " ".join(why))


def _record_result(
    job: dict[str, Any], ctx: dict[str, Any], result: ApplyResult, tailored: TailoredContent, resume: Path, live: bool
) -> ApplyResult:
    """Save what became of an attempt; returns the result as it was saved."""
    tracker, answerer, stats = ctx["tracker"], ctx["form_answerer"], ctx["plat_stats"]
    wf = workflow_cfg(ctx["config"])
    result = _page_not_question(_to_review(result, answerer, job, ctx, live), answerer, job)
    if result.status in ("review", "dry_run_ok"):
        # Kept so that you see them on the list, and so that the live run sends these very answers.
        tracker.set_fields(job["id"], review_answers=_all_answers(job, answerer))
    tracker.update_status(
        job_id=job["id"], status=result.status, notes=result.notes, missing_question=result.missing_question
    )
    _save_result_details(tracker, job, result, answerer, resume, live, wf["max_total_attempts"])
    if live and result.status != "applied" and not _is_unverified(result):
        # The form stopped at a question, so nothing went out and the place is free again.
        approvals.cancel_submit(tracker.db_path, job["id"])
        approvals.end_outdated_yes(tracker.db_path, ctx["config"], job["id"])
    lane = {"review": "review", "applied": "review" if load_review_answers(job) else "auto"}.get(result.status, "")
    if result.status == "manual":
        lane = _manual_lane(tracker, job["id"], result, wf)
    tracker.set_fields(job["id"], lane=lane)
    if lane in ("you_apply", "retry"):
        _build_kit(job, ctx, result, tailored, resume)
    stats[result.status] = stats.get(result.status, 0) + 1
    logger.info(
        "[%s] Job #%d (score=%s) '%s' (%s) -> %s | %s",
        ctx["plat"], job["id"], job.get("score"), job["title"], job["company"], result.status, result.notes,
    )
    return result


def _build_kit(
    job: dict[str, Any], ctx: dict[str, Any], result: ApplyResult, tailored: TailoredContent, resume: Path
) -> None:
    """The agent cannot finish this one now: prepare everything for you to apply by hand."""
    try:
        kit = build_manual_kit(
            job=job,
            resume_path=resume,
            cover_note=tailored.cover_note,
            answers=ctx["form_answerer"].answers or {},
            reason=result.notes,
            root=ctx["root"],
            kits_dir=workflow_cfg(ctx["config"])["kits_dir"],
        )
        ctx["tracker"].set_fields(job["id"], kit_path=str(kit))
        ctx["plat_stats"]["kits"] = ctx["plat_stats"].get("kits", 0) + 1
    except Exception as exc:
        logger.warning("[%s] Could not build manual kit for #%d: %s", ctx["plat"], job["id"], exc)


def _email_recruiter(
    job: dict[str, Any],
    ctx: dict[str, Any],
    result: ApplyResult,
    tailored: TailoredContent,
    resume: Path,
    discovered: str,
    page: Any,
) -> None:
    """Note a recruiter address in a dry run. A live run emails nobody: the daily list shows no such email."""
    if ctx["live"] or result.status != "dry_run_ok":
        return
    own = _candidate_self_emails(ctx["profile"], ctx["config"])
    address = (job.get("recruiter_email") or "").strip() or discovered
    if not address or address.lower() in own:
        address = extract_visible_recruiter_email(page, ignore_emails=own) if page is not None else ""
    if not address or address.lower() in own:
        return
    job["recruiter_email"] = address
    try:
        sent, _ = dispatch_recruiter_email(
            tracker=ctx["tracker"],
            job=job,
            subject=tailored.email_subject,
            body=tailored.email_body,
            resume_path=resume,
            config=ctx["config"],
            live=False,
        )
        if sent:
            ctx["tracker"].update_status(job_id=job["id"], status=result.status, email_sent=True)
            ctx["plat_stats"]["emails_sent"] += 1
    except CaptchaOrBlockError:
        raise
    except Exception as exc:
        logger.warning("Recruiter email skipped for job #%d (%s): %s", job["id"], address, exc)


def _apply_on_new_tab(job_id: int, ctx: dict[str, Any], search_page: Any) -> bool:
    """Apply on a tab of its own, so the search keeps its place and one lost tab costs one job.

    A new one each time: the browser closes a tab that sat idle through a long search. A safety
    stop, or a filled form waiting for you, leaves the tab open.
    """
    return _apply_found_job(job_id, ctx, lambda: _JobTab(_new_tab(search_page), own=True))


def _ready_ids(ctx: dict[str, Any]) -> list[int]:
    """What you approved today, best first, then the queue. Approved jobs are only taken by a live run."""
    tracker, plat = ctx["tracker"], ctx["plat"]
    approved = approvals.approved_today(tracker.db_path, plat) if ctx["live"] else []
    queued = [j["id"] for j in tracker.list_queued_ranked(platform=plat, limit=200)]
    return approved + [job_id for job_id in queued if job_id not in approved]


def _apply_ready_jobs(ctx: dict[str, Any], search_page: Any) -> bool:
    """Approved and queued jobs, each on its own tab; True when the daily cap is reached."""
    return any(_apply_on_new_tab(job_id, ctx, search_page) for job_id in _ready_ids(ctx))


def _apply_found_job(job_id: int, ctx: dict[str, Any], open_tab: Callable[[], _JobTab]) -> bool:
    """Take one job as far as it may go; True when the site's daily cap is reached.

    One job's failure must not end the search, so only a safety stop, a missing browser or a
    tab that keeps getting lost is raised. A tab is opened only when there is work for it.
    """
    tracker, plat = ctx["tracker"], ctx["plat"]
    job = tracker.get_job(job_id)
    if not job or job["status"] in ("applied", "skipped"):
        return False  # settled since the list was made, by you or by a copy of the same job
    tab = None
    try:
        verdict = _before_opening(job, ctx)
        if verdict != "go":
            return verdict == "cap"
        tab = open_tab()
        _apply_queued_job(job, ctx, tab)
        done = _site_done(tracker, plat, ctx["config"], ctx["live"])
    except (CaptchaOrBlockError, ChromeNotRunningError, TabLostError) as exc:
        _park_after_click(job, ctx, exc)
        raise
    except Exception as exc:
        logger.warning("[%s] Could not apply to #%d; continuing the search: %s", plat, job_id, exc)
        _park_after_click(job, ctx, exc)
        done = False
    if tab is not None:
        tab.close()
    return done


def _park_after_click(job: dict[str, Any], ctx: dict[str, Any], exc: Exception) -> None:
    """An error ended the attempt after a click that may have been Submit: never retry it by itself.

    A result that was already saved stays.
    """
    if not (_submit_may_have_run(job) or action_may_have_landed(exc)):
        return
    current = ctx["tracker"].get_job(job["id"]) or {}
    if current.get("status") in ("queued", "review", "dry_run_ok"):
        note = f"NOT verified, check by hand: {str(exc)[:200]}"
        ctx["tracker"].update_status(job_id=job["id"], status="manual", notes=note)
        ctx["tracker"].set_fields(job["id"], lane="you_apply")


def _score_job(job: dict[str, Any], ctx: dict[str, Any]) -> bool:
    """Score one job and save the decision; True when it is queued."""
    decision = evaluate_job(job, ctx["profile"], gemini=ctx["client"], config=ctx["config"], tracker=ctx["tracker"])
    settled = _save_decision(ctx["tracker"], job["id"], decision, ctx["config"], ctx["profile"])
    outcome = ("queued" if decision.status == "queued" else "skipped") if settled else "deferred"
    ctx["plat_stats"][outcome] = ctx["plat_stats"].get(outcome, 0) + 1
    return outcome == "queued"


def _save_posting(post: Any, ctx: dict[str, Any]) -> tuple[int, bool]:
    job_id, is_new = ctx["tracker"].upsert_discovered_job(
        platform=post.platform,
        url=post.url,
        title=post.title,
        company=post.company,
        location=post.location,
        description=post.description,
        recruiter_email=post.recruiter_email,
    )
    ctx["plat_stats"]["discovered_new"] += is_new
    return job_id, is_new


_NEXT_ROLE_KEY = "next_role:{config}:{plat}"


def _discovery_budget(plat: str, roles: list[str], config: dict[str, Any], tracker: JobTracker) -> DiscoveryBudget:
    """This site's search allowance, starting at the role after the last one an earlier run searched."""
    search_cfg = config.get("search") or {}

    def passes(title: str, description: str | None = None, location: str = "", company: str = "") -> bool:
        return passes_free_checks(title, description, location, company, config)

    saved = tracker.get_state(_NEXT_ROLE_KEY.format(config=_config_name(config), plat=plat))
    return DiscoveryBudget(
        search_cfg.get("target_candidates_per_platform", 40),
        search_cfg.get("max_opened_per_platform"),
        passes=passes,
        first_role=roles.index(saved) if saved in roles else 0,
    )


def _save_next_role(
    plat: str, roles: list[str], budget: DiscoveryBudget, config: dict[str, Any], tracker: JobTracker
) -> None:
    """The role is saved by name, so that editing the list of roles does not shift it."""
    if roles:
        key = _NEXT_ROLE_KEY.format(config=_config_name(config), plat=plat)
        tracker.set_state(key, roles[budget.next_role % len(roles)])


def _discover_and_apply(
    adapter: Any, page: Any, roles: list[str], locations: list[str], max_jobs_per_query: int, ctx: dict[str, Any]
) -> bool:
    """Find a job, score it, apply to it, then find the next one; True when the daily cap is reached.

    With search.apply_immediately off the jobs are only scored here, and applied to later, best first.
    A search whose tab is lost goes on once in a new one, with the next role.
    """
    plat, tracker, plat_stats, config = ctx["plat"], ctx["tracker"], ctx["plat_stats"], ctx["config"]
    immediate = bool((config.get("search") or {}).get("apply_immediately", False))
    status_before = {j["id"]: j.get("status", "found") for j in tracker.list_jobs(platform=plat, limit=100000)}
    seen_ids: set[int] = set()
    budget = _discovery_budget(plat, roles, config, tracker)

    def handle(post: Any) -> bool:
        plat_stats["discovered_total"] += 1
        job_id, is_new = _save_posting(post, ctx)
        # A search can list one job twice; re-scoring it would queue it again.
        if job_id in seen_ids:
            return False
        seen_ids.add(job_id)
        if not is_new and status_before.get(job_id) not in (None, "found", "queued"):
            return False
        # The site may give a thinner page than the one saved: score everything known about the job.
        stored = tracker.get_job(job_id) or {}
        job = {**stored, "title": post.title, "company": post.company, "location": post.location}
        job["description"] = post.description or stored.get("description") or ""
        return _score_job(job, ctx) and immediate and _apply_on_new_tab(job_id, ctx, page)

    try:
        for last_try in (False, True):
            search_config = {
                **config, "_discovery_budget": budget, "_known_url_hashes": tracker.get_known_url_hashes(plat)
            }
            stream = adapter.iter_discover(page, roles, locations, max_jobs_per_query, search_config)
            try:
                opened = budget.opened
                for post in stream:
                    if budget.opened == opened:  # this adapter does not count for itself
                        budget.count(post.title, post.description, post.location, post.company)
                    if handle(post):
                        return True
                    if budget.done:
                        break
                    opened = budget.opened
                return False
            except (CaptchaOrBlockError, ChromeNotRunningError, TabLostError):
                raise
            except Exception as exc:
                if last_try or not is_lost_tab_error(exc):
                    logger.warning("[%s] Discovery stopped early (%s); continuing with already-queued jobs", plat, exc)
                    return False
                logger.warning("[%s] The search tab was lost; going on in a new one", plat)
                page = _new_tab(page)
                budget.first_role = budget.next_role
            finally:
                close_fn = getattr(stream, "close", None)
                if callable(close_fn):
                    close_fn()
        return False
    finally:
        _save_next_role(plat, roles, budget, config, tracker)


def _reopen_other_config_skips(plat: str, config: dict[str, Any], tracker: JobTracker) -> int:
    """A visa rule of one search (the US run) does not bind another: score its skips again under this config."""
    me = _config_name(config)
    ids = [
        j["id"]
        for j in tracker.list_skipped_since(_days_ago_iso(_RESCORE_MAX_AGE_DAYS), ("work_authorization",))
        if j["platform"] == plat and j["decided_by"] not in ("", me)
    ]
    return tracker.reopen_skipped(ids, f"Skipped under another config; scored again for '{me}'") if ids else 0


# --- Skips are not for ever ---

_RESCORE_CATEGORIES = ("years_required", "role_not_target", "low_score", "work_authorization", "staffing_spam")
_RESCORE_MAX_AGE_DAYS = 30


def _days_ago_iso(days: int) -> str:
    return (datetime.now().astimezone() - timedelta(days=days)).isoformat(timespec="seconds")


def rescore_skipped(config: dict[str, Any], apply: bool = False, platform: str | None = None) -> list[dict[str, Any]]:
    """Recent skips made under rules, a config or a profile that have changed since.

    Only lists them, each with "passes_rules" (whether the fixed rules accept it today). With
    apply=True they go back to 'found' and the next run scores them again. Never applies to a job.
    """
    root = Path(config.get("_project_root", DEFAULT_PROJECT_ROOT))
    profile_path = resolve_path((config.get("candidate") or {}).get("profile_path", "data/profile.json"), root)
    tracker = _get_tracker(config)
    key = decision_fingerprint(config, load_profile(profile_path))
    jobs = [
        j
        for j in tracker.list_skipped_since(_days_ago_iso(_RESCORE_MAX_AGE_DAYS), _RESCORE_CATEGORIES)
        if j["decision_key"] != key and (not platform or j["platform"] == platform.lower())
        and not approvals.switched_off(config, j["platform"])
    ]
    for j in jobs:
        j["passes_rules"] = passes_free_checks(
            j["title"], j["description"], j["location"], j["company"], config, j["url"]
        )
    if apply and jobs:
        tracker.reopen_skipped([j["id"] for j in jobs], "Set back to 'found' to be scored again")
    return jobs


# --- One live run at a time ---


def _process_started(pid: int) -> str:
    """When this process started, in the system's own units; "" when no such process is running.

    os.kill(pid, 0) is not used on Windows: there it would send a Ctrl+C.
    """
    if os.name != "nt":
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return ""
        except OSError:
            pass  # it exists, but belongs to someone else
        try:
            return Path(f"/proc/{pid}/stat").read_text(encoding="utf-8").rsplit(")", 1)[1].split()[19]
        except (OSError, IndexError):
            return "running"
    import ctypes
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
    kernel.GetProcessTimes.argtypes = [wintypes.HANDLE, *[ctypes.POINTER(wintypes.FILETIME)] * 4]
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    handle = kernel.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
    if not handle:
        return "running" if ctypes.get_last_error() == 5 else ""  # 5: it runs, but we may not look
    try:
        code = wintypes.DWORD()
        if kernel.GetExitCodeProcess(handle, ctypes.byref(code)) and code.value != 259:  # STILL_ACTIVE
            return ""
        times = [wintypes.FILETIME() for _ in range(4)]
        if not kernel.GetProcessTimes(handle, *[ctypes.byref(t) for t in times]):
            return "running"
        return str((times[0].dwHighDateTime << 32) + times[0].dwLowDateTime)
    finally:
        kernel.CloseHandle(handle)


class RunLockedError(RuntimeError):
    """Another live run is using the job list."""


class _LiveRunLock:
    """A lock file beside the job database, so that two live runs never apply at the same time.

    It holds the process id and when that process started. A lock whose process is gone, or whose
    id now belongs to another program, is stale and is taken over. Within one process it nests.
    """

    def __init__(self, db_path: Path) -> None:
        self.path = db_path.with_name(db_path.name + ".live.lock")
        self._mine = False

    def _read(self) -> str:
        try:
            return self.path.read_text(encoding="utf-8")
        except OSError:
            return ""

    def _holder(self, text: str) -> int | None:
        """The process id in the lock when that process still runs (0: not known yet), else None."""
        try:
            data = json.loads(text)
            pid, started = int(data["pid"]), str(data["started"])
        except (ValueError, KeyError, TypeError):
            try:  # being written this very moment, or left half-written by a crash
                return 0 if time.time() - self.path.stat().st_mtime < 30 else None
            except OSError:
                return None
        now = _process_started(pid)
        return pid if now and (now == started or "running" in (now, started)) else None

    def _remove_stale(self, text: str) -> None:
        """Move the stale file aside first: another run may have replaced it with a lock of its own."""
        aside = self.path.with_name(f"{self.path.name}.{os.getpid()}.stale")
        try:
            os.replace(self.path, aside)
            if aside.read_text(encoding="utf-8") != text and not self.path.exists():
                os.replace(aside, self.path)
                return
            aside.unlink(missing_ok=True)
        except OSError:
            time.sleep(0.2)

    def __enter__(self) -> _LiveRunLock:
        me = {"pid": os.getpid(), "started": _process_started(os.getpid())}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        for _ in range(3):
            try:
                fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except (FileExistsError, PermissionError):
                text = self._read()
                holder = self._holder(text)
                if holder == me["pid"]:
                    return self  # an outer step of this same run holds it
                if holder is not None:
                    break
                logger.warning("Removing a stale lock left by an earlier run: %s", self.path)
                self._remove_stale(text)
                continue
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(me, f)
            self._mine = True
            return self
        raise RunLockedError(f"Another live run is still going (lock file {self.path}); nothing was started.")

    def __exit__(self, *_exc: Any) -> None:
        if self._mine:
            self._mine = False
            try:
                self.path.unlink(missing_ok=True)
            except OSError as exc:
                logger.warning("Could not remove the lock file %s: %s", self.path, exc)


def live_run_active(db_path: Any) -> bool:
    """Whether a live run is using this job list now."""
    lock = _LiveRunLock(Path(db_path))
    text = lock._read()
    return bool(text) and lock._holder(text) is not None


def _live_lock(config: dict[str, Any], live: bool) -> Any:
    """The lock for a live run; a dry run sends nothing and needs none."""
    if not live:
        return nullcontext()
    root = Path(config.get("_project_root", DEFAULT_PROJECT_ROOT))
    return _LiveRunLock(resolve_path((config.get("storage") or {}).get("db_path", "data/jobpilot.db"), root))


def _locked_summary(exc: RunLockedError) -> dict[str, Any]:
    logger.warning("%s", exc)
    return {"blocked_by_lock": True, "message": str(exc), "platforms": {}}


def run_pipeline(
    config: dict[str, Any],
    live: bool = False,
    platforms: list[str] | None = None,
    respect_active_hours: bool = True,
    gemini: GeminiClient | None = None,
    check_logins: bool = False,
    enforce_first_dry_run: bool = False,
    auto_refresh_profile: bool = True,
    blocked_sites: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Execute discovery -> smarter matching -> score-ranked tailoring & apply -> emailer.

    A site that shows a CAPTCHA or a block is stopped at once and left alone for the rest of the
    run; the other sites go on. blocked_sites names sites already stopped before this run.
    """
    try:
        with _live_lock(config, live):
            return _run_pipeline(
                config=config,
                live=live,
                platforms=platforms,
                respect_active_hours=respect_active_hours,
                gemini=gemini,
                check_logins=check_logins,
                enforce_first_dry_run=enforce_first_dry_run,
                auto_refresh_profile=auto_refresh_profile,
                blocked_sites=blocked_sites,
            )
    except RunLockedError as exc:
        return _locked_summary(exc)


def _run_pipeline(
    config: dict[str, Any],
    live: bool = False,
    platforms: list[str] | None = None,
    respect_active_hours: bool = True,
    gemini: GeminiClient | None = None,
    check_logins: bool = False,
    enforce_first_dry_run: bool = False,
    auto_refresh_profile: bool = True,
    blocked_sites: dict[str, str] | None = None,
) -> dict[str, Any]:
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

    new_cv = auto_refresh_profile and _cv_needs_reading(config)
    cancelled = _cancel_outdated_yes(config, tracker, new_cv) if live else ""
    if live and new_cv:  # an AI reads the CV into your profile: that is never done behind your back
        return {"blocked_profile_changed": True, "message": cancelled, "platforms": {}}
    if new_cv:
        logger.info("Resume changed or profile.json missing; refreshing profile.json...")
        profile = parse_resume(resume_path, profile_path, gemini=client, default_target_roles=roles)
    else:
        profile = load_profile(profile_path)

    exclude_terms = get_exclude_terms(config)
    answers = load_answers(answers_path, root)
    form_answerer = _EngineAnswerer(
        answers=answers, profile=profile, gemini=client, exclude_terms=exclude_terms, roles=configured_roles(config)
    )

    max_jobs_per_query = int(search_cfg.get("max_jobs_per_query", 10))
    cdp_url = get_cdp_url(config)
    min_delay = float(safety_cfg.get("min_delay_seconds", 25))
    max_delay = float(safety_cfg.get("max_delay_seconds", 75))

    selected_platforms = platforms or [
        name for name, cfg in plat_cfg.items() if isinstance(cfg, dict) and cfg.get("enabled", True)
    ]
    # Asking for a switched-off site by name does not switch it on.
    for name in [p for p in selected_platforms if approvals.switched_off(config, p)]:
        logger.warning("[%s] Switched off in config.yaml: not searched or applied to", name)
    selected_platforms = [p for p in selected_platforms if not approvals.switched_off(config, p)]

    summary: dict[str, Any] = {
        "mode": "live" if live else "dry_run",
        "halted_by_safety": False,
        "safety_error": "; ".join((blocked_sites or {}).values()),
        "approvals_cancelled": cancelled,
        "blocked_sites": dict(blocked_sites or {}),  # each site stopped by a CAPTCHA or block, and why
        "followups_drafted": 0,
        "platforms": {},
    }

    mode_label = "LIVE" if live else "DRY-RUN"
    logger.info("Starting JobPilot run [%s] for platforms=%s", mode_label, selected_platforms)

    sites_left = 0  # sites that were searched and not stopped by a block
    for plat in selected_platforms:
        if live and (outdated := _cancel_outdated_yes(config, tracker, auto_refresh_profile and _cv_needs_reading(config))):
            summary["approvals_cancelled"] = outdated
            break
        if plat in summary["blocked_sites"]:
            logger.warning("[%s] Left alone in this run: %s", plat, summary["blocked_sites"][plat])
            continue
        adapter_cls = ADAPTERS.get(plat)
        if not adapter_cls:
            logger.warning("Unknown platform %r; skipping", plat)
            continue

        stopped = approvals.site_stopped(tracker.db_path, plat)
        if stopped:
            summary["blocked_sites"][plat] = f"stopped for today: {stopped}"
            logger.warning("[%s] Left alone until tomorrow: %s", plat, stopped)
            continue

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
            "daily_cap": approvals.site_limit(config, plat),
            "used_before_run": tracker.count_today_applications(plat),
            "logged_in": True,
        }
        summary["platforms"][plat] = plat_stats

        if _site_done(tracker, plat, config, live):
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
                        tracker, form_answerer, platform=plat, max_attempts=wf["max_attempts"],
                        max_total_attempts=wf["max_total_attempts"],
                    )
                    plat_stats["requeued"] += requeue_retryable_manual_jobs(
                        tracker,
                        plat,
                        max_attempts=wf["max_attempts"],
                        limit=wf["retry_manual_per_run"],
                        max_total_attempts=wf["max_total_attempts"],
                    )
                    _reopen_other_config_skips(plat, config, tracker)
                except Exception as exc:
                    logger.warning("[%s] Manual re-queue step skipped: %s", plat, exc)

                # 1. Discover -> AI relevance match -> Apply (streaming for live/real adapters)
                apply_ctx = {
                    "plat": plat,
                    "adapter": adapter,
                    "tracker": tracker,
                    "profile": profile,
                    "client": client,
                    "form_answerer": form_answerer,
                    "resume_path": resume_path,
                    "root": root,
                    "exclude_terms": exclude_terms,
                    "config": config,
                    "live": live,
                    "min_delay": min_delay,
                    "max_delay": max_delay,
                    "plat_stats": plat_stats,
                    "ai_agent": _new_agent(config, client, profile, form_answerer),
                    "answers_path": answers_path,
                    "watch_cv": auto_refresh_profile,
                }

                if _uses_batch_discover_mock(adapter):
                    postings = adapter.discover(page, roles, locations, max_jobs_per_query, config)
                    plat_stats["discovered_total"] = len(postings)
                    for post in postings:
                        _save_posting(post, apply_ctx)
                    for job in tracker.list_jobs(status="found", platform=plat, limit=200):
                        _score_job(job, apply_ctx)
                    for job_id in _ready_ids(apply_ctx):
                        if _apply_found_job(job_id, apply_ctx, lambda page=page: _JobTab(page)):
                            break
                else:
                    # Score leftover 'found' jobs, so the backlog below includes them.
                    for job in tracker.list_jobs(status="found", platform=plat, limit=200):
                        _score_job(job, apply_ctx)

                    # First apply what earlier runs left ready, then search for more.
                    if not _apply_ready_jobs(apply_ctx, page):
                        capped = _discover_and_apply(adapter, page, roles, locations, max_jobs_per_query, apply_ctx)
                        if not capped and not search_cfg.get("apply_immediately", False):
                            _apply_ready_jobs(apply_ctx, page)
            sites_left += 1

        except CaptchaOrBlockError as exc:
            summary["blocked_sites"][plat] = str(exc)
            _stop_site(tracker, plat, exc.reason)
            summary["safety_error"] = "; ".join(summary["blocked_sites"].values())
            plat_stats["error"] = f"Stopped by a safety check: {exc.reason}"
            logger.critical("[%s] STOPPING THIS SITE IMMEDIATELY: %s", plat, exc)
            print(
                f"\n[SAFETY STOP] {exc}\nNothing more is done on {plat} in this run; its tab stays open for you. "
                "Other sites go on."
            )
        except TabLostError as exc:
            sites_left += 1
            plat_stats["error"] = f"Stopped: {exc}"
            logger.warning("[%s] Stopped: %s. Its jobs stay queued and no try was counted.", plat, exc)
        except ChromeNotRunningError:
            raise  # no browser at all: nothing can run, and the message says how to fix it
        except Exception as exc:
            # One site's browser trouble (a start page that never loads, a tab that is gone) must
            # not lose the whole run: note it, move to the next site, still write the summary.
            sites_left += 1
            plat_stats["error"] = f"{type(exc).__name__}: {str(exc).splitlines()[0][:200] if str(exc) else ''}"
            logger.exception("[%s] Platform stopped by an unexpected error; continuing with the next one", plat)

    # "Halted" means the whole run: every site that was started ended at a block.
    summary["halted_by_safety"] = bool(summary["blocked_sites"]) and sites_left == 0

    # Queue 7-day follow-up drafts (never auto-sent).
    try:
        summary["followups_drafted"] = process_due_followups(tracker, profile, client, config)
    except Exception as exc:
        logger.warning("Follow-up draft check skipped: %s", exc)

    summary["next_step"] = _next_step(tracker, summary)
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
    """One command: logins -> pipeline -> summary. Your site profiles are changed only when config allows it."""
    try:
        with _live_lock(config, live):
            return _run_autopilot(config, live, platforms, respect_active_hours, gemini)
    except RunLockedError as exc:
        print(f"\n[JobPilot] {exc}")
        return _locked_summary(exc)


def _run_autopilot(
    config: dict[str, Any],
    live: bool,
    platforms: list[str] | None,
    respect_active_hours: bool,
    gemini: GeminiClient | None,
) -> dict[str, Any]:
    blocked: dict[str, str] = {}  # sites that showed a check while a profile was refreshed: left alone in this run
    # A live run changes your profiles on the sites only with profile_sync_approved: true in config.yaml.
    sync_profiles = live and config.get("profile_sync_approved") is True
    plat_cfg = config.get("platforms") or {}
    if (plat_cfg.get("naukri") or {}).get("enabled", True) and (not platforms or "naukri" in platforms):
        if not live:
            logger.info("Dry-run: would refresh Naukri")
        elif sync_profiles:
            try:
                naukri_res = maybe_run_weekly_naukri_refresh(config, force=False, dry_run=False)
                logger.info("Weekly Naukri refresh check: %s", naukri_res)
            except CaptchaOrBlockError as exc:
                logger.critical("Naukri stopped by a safety check during its profile refresh: %s", exc)
                _stop_site(_get_tracker(config), "naukri", exc.reason)
                blocked["naukri"] = str(exc)
            except Exception as exc:
                logger.warning("Weekly Naukri refresh skipped: %s", exc)

    if sync_profiles and not blocked:
        try:
            sync_days = int((config.get("ai_browser_agent") or {}).get("profile_sync_days", 7))
            sync_res = maybe_run_periodic_profile_sync(config, force=False, dry_run=False, interval_days=sync_days)
            logger.info("Periodic profile sync check: %s", sync_res)
        except CaptchaOrBlockError as exc:
            logger.critical("Profile sync stopped by a safety check: %s", exc)
            _stop_site(_get_tracker(config), exc.platform, exc.reason)
            blocked[exc.platform] = str(exc)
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
        blocked_sites=blocked,
    )
    if summary.get("blocked_first_run_live") or summary.get("blocked_by_lock") or summary.get(
        "skipped_outside_active_hours"
    ) or summary.get("blocked_profile_changed"):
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
    # A site that showed a CAPTCHA or block rests this long, while the others go on.
    cooldown_hours = max(6.0, interval_hours)
    resting: dict[str, float] = {}

    while True:
        sites = (config.get("platforms") or {}).items()
        wanted = platforms or [name for name, cfg in sites if isinstance(cfg, dict) and cfg.get("enabled", True)]
        resting = {site: until for site, until in resting.items() if until > time.time()}
        allowed = [site for site in wanted if site not in resting]
        if resting and not allowed:
            logger.info("Daemon sleeping: every site is resting after a safety check")
        elif is_within_active_hours(config):
            try:
                result = run_autopilot(
                    config=config,
                    live=live,
                    platforms=allowed if resting else platforms,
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
                logger.critical(
                    "Safety stop (%s); daemon cooling down %.1fh before next cycle",
                    result.get("safety_error"),
                    cooldown_hours,
                )
                time.sleep(cooldown_hours * 3600.0)
                continue
            for site in result.get("blocked_sites") or {}:
                logger.critical("[%s] resting %.1fh after a safety check", site, cooldown_hours)
                resting[site] = time.time() + cooldown_hours * 3600.0
        else:
            logger.info("Daemon sleeping: outside active_hours")
        logger.info("Daemon sleeping for %.0f seconds...", sleep_seconds)
        time.sleep(sleep_seconds)


def _status_lines(found: list[tuple[str, str]]) -> list[tuple[str, int]]:
    """Plain names for where jobs are, with their number."""
    def count(place: str, why: str = "") -> int:
        return sum(1 for where, reason in found if where == place and why in ("", reason))

    confirmed = count(approvals.SENT, "confirmed")
    return [
        ("Sent, confirmed", confirmed),
        ("Sent, never confirmed", count(approvals.SENT) - confirmed),
        ("On today's list, waiting for your yes", count(approvals.TODAY, "waits for your yes")),
        ("Approved today, not sent yet", count(approvals.TODAY, "approved")),
        ("Waiting for you", count(approvals.NEEDS_YOU)),
        ("Waiting for a run or a list", count(approvals.WAITING)),
        ("Skipped, not a fit", count(approvals.SKIPPED)),
    ]


def print_status(config: dict[str, Any]) -> dict[str, Any]:
    """Print where every job is and what to do next; returns the counts by status."""
    tracker = _get_tracker(config)
    where = approvals.places(tracker.db_path, config)
    total = dict(_status_lines(list(where.values())))
    print("\n=== JobPilot status ===")
    print(f"Jobs saved: {len(where)} (in {tracker.db_path})")
    for name, number in total.items():
        print(f"  {name}: {number}")
    print("\nBy site:")
    platform_of = {j["id"]: j["platform"] for j in tracker.list_jobs(limit=1000000)}
    for plat in sorted(set(platform_of.values())):
        lines = _status_lines([w for i, w in where.items() if platform_of.get(i) == plat])
        print(f"  {plat}: " + (", ".join(f"{n} {name.lower()}" for name, n in lines if n)))
    print("\nNext:")
    if total["Approved today, not sent yet"]:
        print("  Send the jobs you approved today: python main.py run --live")
    if total["On today's list, waiting for your yes"]:
        print("  Read today's list and say yes: python main.py today")
    if total["Waiting for you"]:
        print("  Jobs to do by hand: python main.py kits. Questions to answer: python main.py train")
    print("  Today's list, and why the other jobs are not on it: python main.py today")
    return tracker.get_status_counts()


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



def _result_after_apply_error(
    page: Any, job: dict[str, Any], exc: Exception, live: bool, label: str = "Apply error"
) -> ApplyResult:
    """What to record when an apply call raised.

    Through the opencode browser a click can go through while its answer is lost. On a live
    run that click may have been Submit, so look at the job page before calling it a failure:
    the same job must never be sent a second time, by the AI agent, a retry, or by hand.
    """
    if live and (action_may_have_landed(exc) or _submit_may_have_run(job)):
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
    if is_lost_tab_error(exc) or tab_is_gone(page):
        return ApplyResult(status="manual", notes=f"{label}: the browser tab was lost", handoff=False, tab_lost=True)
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
    if not keyword_scored(job.get("match_reason")):
        return ""
    try:
        # outcome_tracker: the outcome adjustment only. The cooldown and duplicate checks ran before this.
        decision = evaluate_job(job=job, profile=profile, gemini=client, config=config, outcome_tracker=tracker)
    except Exception as exc:
        logger.warning("Re-score of keyword-scored job #%s failed: %s", job.get("id"), exc)
        return "Deferred: could not re-score a keyword-scored job"
    if keyword_scored(decision.reason):
        return "Deferred: the AI scorer is unavailable and a keyword score alone is not enough to apply"
    if decision.status == "skipped":
        _save_decision(tracker, job["id"], decision, config, profile)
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
        if not _save_decision(tracker, job["id"], decision, config, profile):
            return "Deferred: the AI scorer is unavailable; the job is scored again in a later run"
        return decision.notes or "Skipped after re-scoring with the full description"
    if float(decision.years_required or 0) > float(job.get("years_required") or 0):
        job["years_required"] = float(decision.years_required)
        tracker.set_fields(job["id"], years_required=float(decision.years_required))
    return ""


def _experience_gate(
    job: dict[str, Any], config: dict[str, Any], tracker: JobTracker, profile: dict[str, Any] | None = None
) -> str:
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
        return _skip_job(tracker, job, reason, "years_required", config, profile, years=url_years)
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
) -> dict[str, Any]:
    """Let the AI browser agent fill the forms of manual jobs, with a letter and CV written for each.

    It never submits, also not with live=True: a live run parks each filled form as 'review', so
    that it can be on your next daily list. The approved ones are then sent by the ordinary run.
    """
    try:
        with _live_lock(config, live):
            return _run_manual_queue(config, live, platform, limit, respect_active_hours, gemini)
    except RunLockedError as exc:
        return _locked_summary(exc)


def _manual_jobs_for_agent(tracker: JobTracker, config: dict[str, Any], platform: str | None) -> list[dict[str, Any]]:
    """Manual jobs the agent may still try. Those with lane 'you_apply' wait for you; it already gave up on them."""
    return [
        j
        for j in tracker.list_manual_jobs(limit=100000)
        if (not platform or j.get("platform") == platform.lower())
        and not approvals.switched_off(config, str(j.get("platform") or ""))
        and (j.get("url") or "").startswith("http")
        and not is_hard_blocked(j.get("notes") or "")
        and (j.get("lane") or "") != "you_apply"
        and int(j.get("attempts") or 0) < workflow_cfg(config)["max_attempts"]
    ]


def _not_for_manual_queue(job: dict[str, Any], ctx: dict[str, Any]) -> str:
    """The guards of the main run, on saved facts: the counter this job goes to, or "" when it may be opened."""
    tracker, config = ctx["tracker"], ctx["config"]
    if _site_done(tracker, ctx["plat"], config, ctx["live"]):
        return "skipped_daily_cap"
    company = (job.get("company") or "").strip()
    if ctx["live"] and company and cooldown_blocks(tracker, job["title"], company, config):
        return "skipped_recent_company"
    if _experience_gate(job, config, tracker, ctx["profile"]):
        return "skipped"
    reason = _confirm_heuristic_score(job, ctx["profile"], ctx["client"], config, tracker)
    return "" if not reason else "deferred" if reason.startswith("Deferred") else "skipped"


def _fill_manual_job(job: dict[str, Any], ctx: dict[str, Any], tab: _JobTab) -> None:
    """Fill one form with the agent and save what became of it. Nothing is submitted."""
    tracker, stats, answerer = ctx["tracker"], ctx["plat_stats"], ctx["form_answerer"]

    stats["processed"] += 1
    tracker.increment_attempts(job["id"])
    job["attempts"] = int(job.get("attempts") or 0) + 1
    # Read the job description from the live page so the CV is written for the real posting, and
    # drop jobs that have closed or are already applied to.
    reason, _ = _open_and_check(job, ctx, tab, tab.replace)
    if reason:
        _count_drop(stats, reason)
        return
    try:
        tailored, resume = _write_documents(job, ctx, own_cv=True)
    except ExcludedTermError as exc:
        tracker.update_status(job_id=job["id"], status="manual", notes=f"Excluded term: {exc}")
        stats["manual"] += 1
        return

    def drive() -> tuple[ApplyResult, str]:
        answerer.begin_job("allow")
        try:
            return ctx["ai_agent"].apply_on_page(
                page=tab.page, job=job, tailored=tailored, resume_path=resume, live=False, navigate_to_url=True
            )
        except CaptchaOrBlockError as exc:
            if exc.platform != "external":
                raise
            return ApplyResult(status="manual", notes=f"External site CAPTCHA/block: {exc.reason}"), ""
        except Exception as exc:
            logger.warning("AI browser agent error for manual job #%d: %s", job["id"], exc)
            return _result_after_apply_error(tab.page, job, exc, live=False, label="AI agent error"), ""

    result, email = drive()
    if result.tab_lost:
        tab.replace()
        result, email = drive()
        if result.tab_lost:
            tab.replace()  # raises: the second loss ends the queue
    result = _tidy_result(result)
    if result.keep_tab_open:
        tab.keep_open()
    result = _record_result(job, ctx, result, tailored, resume, live=False)
    _email_recruiter(job, ctx, result, tailored, resume, email, tab.page)
    if result.status == "dry_run_ok":
        random_delay(ctx["min_delay"], ctx["max_delay"])


def _run_manual_queue(
    config: dict[str, Any],
    live: bool,
    platform: str | None,
    limit: int,
    respect_active_hours: bool,
    gemini: GeminiClient | None,
) -> dict[str, Any]:
    if respect_active_hours and not is_within_active_hours(config):
        ah = ((config.get("safety") or {}).get("active_hours") or {})
        hours = f"{ah.get('start')}-{ah.get('end')} {ah.get('timezone', 'Asia/Kolkata')}"
        return {"skipped_outside_active_hours": True, "message": f"Outside configured active_hours ({hours}); skipping."}

    tracker = _get_tracker(config)
    ctx = _one_off_context(config, tracker, live, gemini)
    stats = ctx["plat_stats"] = {
        "processed": 0, "applied": 0, "review": 0, "dry_run_ok": 0, "manual": 0, "failed": 0, "emails_sent": 0
    }
    agent_on = {"ai_browser_agent": {**(config.get("ai_browser_agent") or {}), "enabled": True}}  # asked for by name
    ctx["ai_agent"] = _new_agent(agent_on, ctx["client"], ctx["profile"], ctx["form_answerer"])
    jobs = _manual_jobs_for_agent(tracker, config, platform)[:limit]
    if not jobs:
        return stats

    blocked: dict[str, str] = {}
    with ChromeCDPSession(cdp_url=get_cdp_url(config)) as session:
        tab = _JobTab(session.get_or_open_tab("about:blank", fallback_url=None, navigate_if_new=False))
        for job in jobs:
            ctx["plat"] = plat = str(job.get("platform") or "")
            stopped = "" if plat in blocked else approvals.site_stopped(tracker.db_path, plat)
            if stopped:
                blocked[plat] = f"stopped for today: {stopped}"
            if plat in blocked:
                stats["skipped_blocked_site"] = stats.get("skipped_blocked_site", 0) + 1
                continue
            counter = _not_for_manual_queue(job, ctx)
            if counter:
                stats[counter] = stats.get(counter, 0) + 1
                continue
            if tab.used_up:  # kept for you with a filled form, or replaced once already: the next job gets its own
                tab.close()
                tab = _JobTab(_new_tab(tab.page), own=True)
            try:
                _fill_manual_job(job, ctx, tab)
            except TabLostError as exc:
                tracker.uncount_attempt(job["id"])
                stats["error"] = f"Stopped: {exc}"
                logger.warning("Manual queue stopped at #%d: %s. Its try was not counted.", job["id"], exc)
                break
            except CaptchaOrBlockError as exc:
                # A block on a job portal itself: leave that site alone for today, and its tab open so
                # the captcha can be cleared where it appeared.
                _leave_tabs_open(session)
                tab.keep_open()
                tracker.update_status(job_id=job["id"], status="manual", notes=f"Safety stop: {exc.reason}")
                _stop_site(tracker, plat, exc.reason)
                stats["manual"] += 1
                blocked[plat] = str(exc)
                logger.critical("[%s] Manual queue stopped for this site by a safety check: %s", plat, exc)

    if blocked:
        stats["blocked_sites"] = blocked
        stats["safety_error"] = "; ".join(blocked.values())
        # "Halted" means nothing else was left to do: every site in the queue ended at a block.
        if {str(j.get("platform") or "") for j in jobs} <= set(blocked):
            stats["halted_by_safety"] = True
    return stats


def _one_off_context(
    config: dict[str, Any], tracker: JobTracker, live: bool, gemini: GeminiClient | None
) -> dict[str, Any]:
    """What the apply functions need, for a command that works outside the site-by-site run."""
    root = Path(config.get("_project_root", DEFAULT_PROJECT_ROOT))
    cand_cfg, safety_cfg = config.get("candidate") or {}, config.get("safety") or {}
    answers_path = resolve_path(cand_cfg.get("answers_path", "data/answers.yaml"), root)
    exclude_terms = get_exclude_terms(config)
    client = gemini or GeminiClient(exclude_terms=exclude_terms)
    profile = load_profile(resolve_path(cand_cfg.get("profile_path", "data/profile.json"), root))
    form_answerer = _EngineAnswerer(
        answers=load_answers(answers_path, root), profile=profile, gemini=client, exclude_terms=exclude_terms
    )
    return {
        "plat": "",
        "adapter": None,
        "tracker": tracker,
        "profile": profile,
        "client": client,
        "form_answerer": form_answerer,
        "resume_path": resolve_path(cand_cfg.get("resume_path", "data/resume.pdf"), root),
        "root": root,
        "exclude_terms": exclude_terms,
        "config": config,
        "live": live,
        "min_delay": float(safety_cfg.get("min_delay_seconds", 25)),
        "max_delay": float(safety_cfg.get("max_delay_seconds", 75)),
        "plat_stats": dict.fromkeys(("queued", "skipped", "applied", "review", "manual", "emails_sent"), 0),
        "ai_agent": _new_agent(config, client, profile, form_answerer),
        "answers_path": answers_path,
        "watch_cv": True,
    }


def _platform_for_url(url: str) -> str:
    from urllib.parse import urlparse

    host = (urlparse(url).hostname or "").lower()
    for name, domain in PLATFORM_DOMAINS.items():
        if name in ADAPTERS and (host == domain or host.endswith("." + domain)):
            return name
    return "external"


def add_job(config: dict[str, Any], url: str, title: str, company: str, site: str = "") -> tuple[int | None, str]:
    """Save a job you or an agent found, as 'found': no browser, no score. Returns (its id or None, a sentence)."""
    from urllib.parse import urlparse

    url, title, company = url.strip(), " ".join(title.split()), " ".join(company.split())
    try:
        parts = urlparse(url)
        good = parts.scheme.lower() in ("http", "https") and parts.hostname and "@" not in parts.netloc
    except ValueError:
        good = False
    if not good or not url.isprintable() or " " in url:
        return None, "The link must be a plain http or https address."
    if not title or not company:
        return None, "Give the job's title and company."
    known = _platform_for_url(url)
    site = site.strip().lower() or known
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,30}", site):
        return None, "The site name may hold only letters, digits, - and _."
    if site != known and (known != "external" or site in ADAPTERS):
        return None, f"This link does not belong to {site}."
    tracker = _get_tracker(config)
    same = tracker.get_job_by_url(url) or tracker.get_job_by_company_url(url) or tracker.find_same_job(title, company)
    if same:
        return None, f"It is already saved as job {same['id']} ({same['status']}, {same['platform']})."
    job_id, is_new = tracker.upsert_discovered_job(site, url, title, company)
    if not is_new:
        return None, f"It is already saved as job {job_id}."
    return job_id, f"Saved as job {job_id} on {site}. It has no score yet, and nothing was opened or sent."


class _NoAdapter:
    """A company site: open the job page and leave the form to the AI agent."""

    def apply(self, page: Any, job: dict[str, Any], **_rest: Any) -> ApplyResult:
        page.goto(job["url"], wait_until="domcontentloaded")
        return ApplyResult(status="manual", notes="No platform adapter for this site")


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
    """Take ONE job URL through the same checks and steps as the daily run.

    A dry run fills the form with the given resume PDF, used exactly as supplied. A live run sends
    the job only with today's yes; without one it saves the job and writes its letter, so that it
    can be on your list. force lets a dry run try again a job that was, or may have been, sent.
    A live run never sends such a job a second time.
    """
    try:
        with _live_lock(config, live):
            return _run_single_job(config, url, resume_path, live, force, title, company, gemini)
    except RunLockedError as exc:
        return {"job_id": None, "url": url, "status": "not_started", "notes": str(exc), "blocked_by_lock": True}


def _already_sent(job: dict[str, Any]) -> dict[str, Any] | None:
    """The answer for a job that was, or may have been, sent before; None when it is safe to go on."""
    if job.get("status") == "applied":
        note = f"Already applied per tracker ({job.get('notes', '')}); not resubmitting."
        return {"job_id": job["id"], "status": "applied", "notes": note}
    if approvals._may_have_been_sent(job):
        # Neither a live run nor a dry run (which would put the row back in the queue) may touch it.
        note = (
            "This job may already have been submitted; not applying again. Check your email or the site. If it "
            f"really was not sent, apply there by hand. (Tracker note: {str(job.get('notes') or '')[:200]})"
        )
        return {"job_id": job["id"], "status": job.get("status") or "manual", "notes": note}
    return None


def _save_from_page(page: Any, url: str, title: str, company: str, ctx: dict[str, Any]) -> dict[str, Any]:
    """Open a job page nobody saved yet and put the job on the list."""
    page.goto(url, wait_until="domcontentloaded")
    time.sleep(2.0)
    location = description = ""
    if ctx["plat"] == "linkedin":
        from jobpilot.platforms.linkedin import LinkedInAdapter

        found_title, found_company, location, description = LinkedInAdapter()._extract_sdui_details(page)
        title, company = title or found_title, company or found_company
    job_id, _ = ctx["tracker"].upsert_discovered_job(
        platform=ctx["plat"],
        url=url,
        title=title or str(page.title() or "Job"),
        company=company,
        location=location,
        description=description,
    )
    return ctx["tracker"].get_job(job_id) or {}


def _run_single_job(
    config: dict[str, Any],
    url: str,
    resume_path: str | Path | None,
    live: bool,
    force: bool,
    title: str,
    company: str,
    gemini: GeminiClient | None,
) -> dict[str, Any]:
    tracker = _get_tracker(config)
    ctx = _one_off_context(config, tracker, live, gemini)
    if resume_path:
        ctx["own_resume"] = ctx["resume_path"] = resolve_path(resume_path, ctx["root"])
    if not ctx["resume_path"].exists():
        raise FileNotFoundError(f"Resume PDF not found at {ctx['resume_path']}")

    # The employer's own page of a job found on a site belongs to that site's job, limit and history.
    job = tracker.get_job_by_url(url) or tracker.get_job_by_company_url(url)
    if job and (live or not force) and (sent := _already_sent(job)):
        return sent
    ctx["plat"] = plat = job["platform"] if job else _platform_for_url(url)
    ctx["adapter"] = ADAPTERS[plat]() if plat in ADAPTERS else _NoAdapter()
    ctx["min_delay"] = ctx["max_delay"] = 0  # one job: there is no next one to wait for
    result = {"mode": "live" if live else "dry_run", "url": url, "resume": str(ctx["resume_path"])}
    logger.info("Single-job %s run for %s (platform=%s, resume=%s)", result["mode"], url, plat, ctx["resume_path"])
    refused = _single_job_refused(job, ctx)
    if refused:
        return {"job_id": job["id"] if job else None, **result, **refused}

    with ChromeCDPSession(cdp_url=get_cdp_url(config)) as session:
        page = session.get_or_open_tab("about:blank", fallback_url=None, navigate_if_new=False)
        try:
            job = job or _save_from_page(page, url, title, company, ctx)
            job.update({k: v for k, v in (("title", title), ("company", company)) if v})
            outcome = _work_on_single_job(job, ctx, page, force)
        except (CaptchaOrBlockError, TabLostError) as exc:
            _leave_tabs_open(session)
            outcome = _after_single_stop(job, ctx, exc)
        if ctx.get("tab_kept"):
            _leave_tabs_open(session)
    row = tracker.get_job(job["id"]) if job else None
    return {
        "job_id": row["id"] if row else None,
        **result,
        "title": row["title"] if row else title,
        "company": row["company"] if row else company,
        "status": row["status"] if row else "manual",
        "notes": row["notes"] if row else "",
        "missing_question": row["missing_question"] if row else "",
        **outcome,
    }


def _single_job_refused(job: dict[str, Any] | None, ctx: dict[str, Any]) -> dict[str, str] | None:
    """Reasons that need no browser: a stopped or full site, or an approval that does not hold."""
    tracker, plat = ctx["tracker"], ctx["plat"]
    if approvals.switched_off(ctx["config"], plat):
        return {"status": "not_started", "notes": f"{plat} is switched off in config.yaml."}
    stopped = approvals.site_stopped(tracker.db_path, plat)
    if stopped:
        return {"status": "not_started", "notes": f"{plat} is stopped for today: {stopped}"}
    if _site_done(tracker, plat, ctx["config"], ctx["live"]):
        limit = approvals.site_limit(ctx["config"], plat)
        return {"status": "not_started", "notes": f"{plat} reached today's limit of {limit}"}
    outdated = _cancel_outdated_yes(ctx["config"], tracker, _cv_needs_reading(ctx["config"])) if ctx["live"] else ""
    if outdated:
        return {"status": "not_started", "notes": outdated}
    if job and ctx["live"] and approvals.listed_today(tracker.db_path, job["id"]) and job["cover_note"]:
        why = _why_not_submit(job, ctx)
        if why:
            approvals.end_outdated_yes(tracker.db_path, ctx["config"], job["id"])
            return {"status": "needs_approval", "notes": " ".join(why)}
    return None


def _work_on_single_job(job: dict[str, Any], ctx: dict[str, Any], page: Any, force: bool) -> dict[str, str]:
    """One job through the steps of the daily run; returns what to report beside the saved row."""
    tracker, stats, saved = ctx["tracker"], ctx["plat_stats"], dict(job)
    was_sent = saved["status"] == "applied" or approvals._may_have_been_sent(saved)
    if force and not ctx["live"] and was_sent:
        job.update(notes="", first_failure="", resume_sent="", maybe_sent=0)
    if ctx["live"] and (saved["status"] in ("found", "skipped") or saved["score"] is None):
        scored = {**job, "match_reason": ""}
        if not _score_job(scored, ctx):
            return {}
        job = tracker.get_job(job["id"]) or job
    if _before_opening(job, ctx) != "go":
        return _why_single_job_stopped(job, ctx)
    tab = _JobTab(page)
    try:
        _apply_queued_job(job, ctx, tab)
    finally:
        ctx["tab_kept"] = tab.used_up
        if was_sent:  # a forced dry run never takes an application out of the records
            fields = {k: saved[k] or "" for k in ("notes", "applied_at", "missing_question")}
            tracker.update_status(job["id"], saved["status"], **fields)
            tracker.set_fields(job["id"], lane=saved["lane"])
    if not ctx["live"] and saved["score"] is None:
        _score_after_dry_run(job["id"], ctx)
    return _why_single_job_stopped(job, ctx) if stats.get("waiting") or stats.get("not_sent") else {}


def _score_after_dry_run(job_id: int, ctx: dict[str, Any]) -> None:
    """Give a job tried by its link a score, without which it could never be on your list."""
    tracker = ctx["tracker"]
    job = tracker.get_job(job_id) or {}
    if job.get("status") not in ("dry_run_ok", "review", "manual"):
        return
    try:
        # outcome_tracker, not tracker: the job must not count as a copy of itself.
        decision = evaluate_job(
            job=job, profile=ctx["profile"], gemini=ctx["client"], config=ctx["config"], outcome_tracker=tracker
        )
    except Exception as exc:
        logger.warning("Job #%d could not be scored: %s", job_id, exc)
        return
    tracker.set_fields(
        job_id, score=decision.score, match_reason=decision.reason, years_required=decision.years_required
    )


def _why_single_job_stopped(job: dict[str, Any], ctx: dict[str, Any]) -> dict[str, str]:
    """For a live run that sent nothing because your yes is missing or does not hold."""
    if not (ctx["plat_stats"].get("waiting") or ctx["plat_stats"].get("not_sent")):
        return {}
    why = " ".join(_why_not_submit(ctx["tracker"].get_job(job["id"]) or job, ctx))
    unlisted = approvals.why_not_listed(ctx["tracker"].db_path, ctx["config"], job["id"])
    then = f"It cannot be on today's list: {unlisted}" if unlisted else "See the list: python main.py today"
    return {"status": "needs_approval", "notes": f"{why} Nothing was sent. {then}"}


def _after_single_stop(job: dict[str, Any] | None, ctx: dict[str, Any], exc: Exception) -> dict[str, str]:
    """A security check or a lost browser tab ended the run."""
    if isinstance(exc, CaptchaOrBlockError) and exc.platform != "external":
        _stop_site(ctx["tracker"], ctx["plat"], exc.reason)
    if isinstance(exc, SiteLimitError):
        return {"status": "not_started", "notes": f"{exc.reason} The job waits for the next day."}
    note = f"Safety stop ({exc.platform}): {exc.reason}" if isinstance(exc, CaptchaOrBlockError) else f"Stopped: {exc}"
    if job is None:
        return {"status": "manual", "notes": note}
    _park_after_click(job, ctx, exc)
    current = ctx["tracker"].get_job(job["id"]) or {}
    if current.get("status") not in ("applied", "manual"):
        ctx["tracker"].update_status(job_id=job["id"], status="manual", notes=note, missing_question="")
        ctx["tracker"].set_fields(job["id"], lane="you_apply")
    return {}
