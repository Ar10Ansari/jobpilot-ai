"""JobPilot v2 CLI entrypoint."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from jobpilot import approvals
from jobpilot.browser import launch_chrome_session, login_platform
from jobpilot.config import (
    DEFAULT_PROJECT_ROOT,
    get_exclude_terms,
    get_gemini_model,
    live_blockers,
    load_answers,
    load_config,
    resolve_path,
)
from jobpilot.roles import configured_roles
from jobpilot.dashboard import run_dashboard
from jobpilot.doctor import print_doctor_report, run_doctor
from jobpilot.emailer import authenticate_gmail_oauth
from jobpilot.engine import (
    add_job,
    print_status,
    requeue_resolved_manual_jobs,
    rescore_skipped,
    run_autopilot,
    run_daemon,
    run_manual_queue,
    run_pipeline,
    run_setup,
    run_single_job,
    waiting_for_yes,
)
from jobpilot.forms import FormAnswerer
from jobpilot.logger import setup_logger
from jobpilot.outcomes import (
    VALID_OUTCOMES,
    mark_applied_by_hand,
    outcome_cfg,
    outcomes_report,
    record_outcome,
)
from jobpilot.profile_optimizer import maybe_run_weekly_naukri_refresh, optimize_and_fill_profiles
from jobpilot.resume_parser import load_profile
from jobpilot.scheduler import remove_windows_schedule, setup_windows_schedule
from jobpilot.self_trainer import run_interactive_training
from jobpilot.tracker import JobTracker
from jobpilot.workflow import load_review_answers, workflow_cfg

SUPPORTED_PLATFORMS = ["linkedin", "naukri", "wellfound", "indeed", "internshala"]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="jobpilot",
        description="JobPilot v2: local automated job-search and application engine",
    )
    parser.add_argument(
        "--config",
        default="config.yaml",
        help="Path to config.yaml (default: config.yaml)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser(
        "chrome",
        help="Launch installed Chrome with remote debugging (port 9222) and open LinkedIn, Naukri, Wellfound, Gmail tabs",
    )
    sub.add_parser(
        "doctor",
        help="Check Chrome connection, logins on each site, .env keys, resume.pdf, and FILL_ME answers",
    )

    auto_p = sub.add_parser(
        "autopilot",
        help="One-command full cycle (dry-run by default; --live submits)",
    )
    auto_p.add_argument("--live", action="store_true", help="Submit the jobs you approved today; prepare the others")
    auto_p.add_argument(
        "--platform",
        action="append",
        choices=SUPPORTED_PLATFORMS,
        help="Restrict autopilot to specific platform(s)",
    )
    auto_p.add_argument(
        "--ignore-active-hours",
        action="store_true",
        help="Run even if current time is outside config.yaml active_hours",
    )

    sub.add_parser("setup", help="Initialize database and parse data/resume.pdf into data/profile.json")

    login_p = sub.add_parser("login", help="Focus/open a platform tab in Chrome for manual sign-in")
    login_p.add_argument("platform", choices=[*SUPPORTED_PLATFORMS, "gmail"])

    prof_p = sub.add_parser("profiles", help="Audit LinkedIn/Naukri profiles vs resume, show diff, confirm per field, and update")
    prof_p.add_argument(
        "--audit-only",
        action="store_true",
        help="Read live LinkedIn/Naukri profiles, generate data/profile_copy.md, print diff, and stop without editing",
    )
    prof_p.add_argument(
        "--generate-only",
        action="store_true",
        help="Generate data/profile_copy.md without attaching to Chrome",
    )
    prof_p.add_argument(
        "--yes",
        action="store_true",
        help="Skip per-field confirmation prompts and apply updates directly",
    )
    prof_p.add_argument(
        "--platform",
        action="append",
        choices=SUPPORTED_PLATFORMS,
        help="Restrict profile auto-fill to specific platform(s)",
    )
    prof_p.add_argument(
        "--replace-resume",
        action="store_true",
        help="Indeed: replace the resume already on the profile with the local one (by default a resume is only uploaded when the profile has none)",
    )

    nk_p = sub.add_parser("naukri-refresh", help="Run weekly Naukri resume/headline refresh")
    nk_p.add_argument("--force", action="store_true", help="Force refresh even if refreshed within 7 days")

    sub.add_parser("gmail-auth", help="Authenticate Gmail API OAuth locally (data/gmail_credentials.json -> data/gmail_token.json)")

    sched_p = sub.add_parser("schedule-task", help="Configure Windows Task Scheduler daily run inside active_hours")
    sched_p.add_argument("--time", default="10:00", help="Daily run time HH:MM inside active_hours (default: 10:00)")
    sched_p.add_argument("--live", action="store_true", help="Schedule with --live flag (default is dry-run)")
    sched_p.add_argument("--remove", action="store_true", help="Remove existing scheduled task")
    sched_p.add_argument("--print-only", action="store_true", help="Print schtasks command without registering")

    run_p = sub.add_parser("run", help="Run pipeline directly (dry-run by default)")
    run_p.add_argument("--live", action="store_true", help="Submit the jobs you approved today; prepare the others")
    run_p.add_argument(
        "--platform",
        action="append",
        choices=SUPPORTED_PLATFORMS,
        help="Run only specific platform(s)",
    )
    run_p.add_argument("--ignore-active-hours", action="store_true", help="Ignore config.yaml active_hours")

    dash_p = sub.add_parser("dashboard", help="Start the local Flask tracker dashboard")
    dash_p.add_argument("--port", type=int, default=None, help="Port to bind Flask server")

    daemon_p = sub.add_parser("daemon", help="Run autopilot continuously every N hours inside active_hours")
    daemon_p.add_argument("--live", action="store_true", help="Submit the jobs you approved today; prepare the others")
    daemon_p.add_argument(
        "--platform",
        action="append",
        choices=SUPPORTED_PLATFORMS,
        help="Restrict daemon to specific platform(s)",
    )

    retry_p = sub.add_parser("retry-manual", help="Re-queue manual jobs whose missing questions now resolve from profile/answers")
    retry_p.add_argument("--platform", choices=SUPPORTED_PLATFORMS, default=None)

    manual_p = sub.add_parser("apply-manual", help="Let the AI browser agent fill the forms of manual jobs. Never submits")
    manual_p.add_argument("--live", action="store_true", help="Park the filled forms for your next daily list")
    manual_p.add_argument("--platform", choices=SUPPORTED_PLATFORMS, default=None)
    manual_p.add_argument("--limit", type=int, default=20, help="Max manual jobs to process (default: 20)")
    manual_p.add_argument("--ignore-active-hours", action="store_true", help="Ignore config.yaml active_hours")

    sub.add_parser("today", help="Build and show today's list of jobs for your yes. Sends nothing")
    today_p = sub.add_parser("approve-today", help="Say yes to jobs on today's list; a live run then sends them today")
    rev_p = sub.add_parser("review", help="List filled applications waiting for your approval (and their AI-written answers)")
    rev_p.add_argument("--platform", choices=SUPPORTED_PLATFORMS, default=None)

    appr_p = sub.add_parser("approve", help="The same as approve-today")
    for yes_p in (today_p, appr_p):
        yes_p.add_argument("ids", nargs="*", type=int, help="Job ids from today's list")
        yes_p.add_argument("--all-shown", "--all", action="store_true", help="Every job on the list as last shown, without warnings")

    sub.add_parser("kits", help="List jobs to apply to by hand, with their prepared kit folders")

    add_p = sub.add_parser("add-job", help="Save one job by its link. Opens no browser, gives no score, sends nothing")
    add_p.add_argument("url", help="The job's http or https link")
    add_p.add_argument("--title", required=True)
    add_p.add_argument("--company", required=True)
    add_p.add_argument("--site", default="", help="Where it was found, such as himalayas (default: read from the link)")

    one_p = sub.add_parser("apply-url", help="Apply to ONE job URL with a given resume PDF (dry-run by default; --live submits)")
    one_p.add_argument("url", help="Job URL (LinkedIn, Naukri, Wellfound, Indeed, Internshala)")
    one_p.add_argument("--resume", default=None, help="Resume PDF to upload as-is (default: candidate.resume_path)")
    one_p.add_argument(
        "--live", action="store_true", help="Submit it, when you approved it today; else prepare it for the list"
    )
    one_p.add_argument("--force", action="store_true", help="Dry run only: try again although it was, or may have been, sent")
    one_p.add_argument("--title", default="", help="Override job title")
    one_p.add_argument("--company", default="", help="Override company name")

    sub.add_parser("train", help="Answer pending manual questions to train the agent and re-queue jobs")

    out_p = sub.add_parser("outcome", help="Record what happened to an applied job; matching learns from it")
    out_p.add_argument("id", type=int, help="Job id (find it with: python main.py outcomes)")
    out_p.add_argument("result", choices=VALID_OUTCOMES)
    out_p.add_argument("--note", default="", help="Optional short note, e.g. who replied")

    hand_p = sub.add_parser("mark-applied", help="Record that you applied to a job yourself, so it is never sent for you")
    hand_p.add_argument("id", type=int, help="Job id (see: python main.py kits)")
    hand_p.add_argument("--date", default="", help="Day you applied, YYYY-MM-DD (default: today)")

    outs_p = sub.add_parser("outcomes", help="Show outcomes so far, the score adjustments learned, and jobs still waiting")
    outs_p.add_argument("--search", default="", help="Only list jobs whose title or company contains this text")
    outs_p.add_argument("--limit", type=int, default=30, help="How many waiting jobs to list (default: 30)")

    resc_p = sub.add_parser(
        "rescore-skipped",
        help="List recent skipped jobs whose rules, config or profile have changed since (makes no applications)",
    )
    resc_p.add_argument("--apply", action="store_true", help="Set them back to 'found' for the next run to score")
    resc_p.add_argument("--platform", choices=SUPPORTED_PLATFORMS, default=None)

    sub.add_parser("status", help="Show tracked job counts and platform summary")
    return parser


def _show_waiting(config: dict[str, Any], platform: str | None) -> int:
    """Jobs that wait for your yes: forms filled by a review or a dry run, with their answers, and today's list."""
    root = Path(config["_project_root"])
    tracker = JobTracker(resolve_path((config.get("storage") or {}).get("db_path", "data/jobpilot.db"), root))
    jobs = waiting_for_yes(tracker, platform)
    if not jobs:
        print("Nothing is waiting for review.")
        return 0
    for j in jobs:
        states = {"review": "form filled, waiting", "dry_run_ok": "passed a dry run, waiting"}
        state = states.get(j["status"], "on today's list, waiting")
        print(f"\n#{j['id']} [{j['platform']}] {j['title']} - {j['company']} (score {j.get('score')}) [{state}]")
        print(f"   {j['url']}")
        print(f"   {approvals._line(j.get('notes'), 2000)}")
        for question, answer in load_review_answers(j).items():
            print(f"   Q: {question}\n   A: {answer}")
    print(f"\n{len(jobs)} application(s). See today's list first: python main.py today")
    print("Then approve with: python main.py approve-today <id> [<id> ...]")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    cfg_arg = Path(args.config)
    if cfg_arg.is_absolute() or args.config != "config.yaml":
        resolved_cfg = cfg_arg.resolve()
        project_root = resolved_cfg.parent
    else:
        resolved_cfg = (DEFAULT_PROJECT_ROOT / args.config).resolve()
        project_root = DEFAULT_PROJECT_ROOT

    config = load_config(resolved_cfg, project_root=project_root)
    # "main" for config.yaml, "us" for config.us.yaml: saved with every decision to skip a job.
    config["_config_name"] = resolved_cfg.stem.removeprefix("config").strip("._-") or "main"
    log_path = (config.get("storage") or {}).get("log_path", "data/run.log")
    # A schedule preview writes nothing, not even the log file.
    if not (args.command == "schedule-task" and args.print_only):
        setup_logger(log_path=log_path, project_root=Path(config["_project_root"]))

    # Every --live path goes through here, including the daemon and the scheduled task.
    live = getattr(args, "live", False) and not (getattr(args, "remove", False) or getattr(args, "print_only", False))
    # These two edit live accounts without --live.
    edits_profiles = args.command == "naukri-refresh" or (
        args.command == "profiles" and not (args.audit_only or args.generate_only)
    )
    if live or edits_profiles:
        blockers = live_blockers(config)
        if blockers:
            print(f"Refusing {'--live' if live else args.command}: your identity details are not set up.", file=sys.stderr)
            for reason in blockers:
                print(f"  - {reason}", file=sys.stderr)
            print("Put your own values in data/answers.yaml (and check data/profile.json), then run `python main.py doctor`.", file=sys.stderr)
            return 1

    if args.command == "chrome":
        launch_chrome_session(config)
        return 0

    if args.command == "doctor":
        report = run_doctor(config, check_browser_logins=True)
        print_doctor_report(report)
        return 0 if report["healthy"] else 1

    if args.command == "autopilot":
        summary = run_autopilot(
            config,
            live=args.live,
            platforms=args.platform,
            respect_active_hours=not args.ignore_active_hours,
        )
        stopped = ("halted_by_safety", "blocked_first_run_live", "blocked_by_lock", "blocked_profile_changed")
        if any(summary.get(key) for key in stopped):
            return 1
        return 0

    if args.command == "setup":
        try:
            profile = run_setup(config)
        except FileNotFoundError as exc:
            print(f"{exc}. Put your resume there, then run `python main.py setup` again.", file=sys.stderr)
            return 1
        print(f"Setup complete using model={get_gemini_model()}.")
        print(
            f"Parsed candidate: {profile.get('name')} | skills={len(profile.get('skills', []))} "
            f"| keywords={len(profile.get('keywords', []))}"
        )
        return 0

    if args.command == "login":
        login_platform(args.platform, config)
        return 0

    if args.command == "profiles":
        res = optimize_and_fill_profiles(
            config,
            generate_only=args.generate_only,
            audit_only=args.audit_only,
            auto_confirm=args.yes,
            platforms=args.platform,
            replace_resume=args.replace_resume,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    if args.command == "naukri-refresh":
        res = maybe_run_weekly_naukri_refresh(config, force=args.force)
        print(json.dumps(res, indent=2))
        return 0

    if args.command == "gmail-auth":
        email_cfg = config.get("email") or {}
        tok = authenticate_gmail_oauth(
            credentials_path=email_cfg.get("gmail_credentials_path", "data/gmail_credentials.json"),
            token_path=email_cfg.get("gmail_token_path", "data/gmail_token.json"),
            project_root=Path(config["_project_root"]),
        )
        print(f"Gmail OAuth token saved to {tok}")
        return 0

    if args.command == "schedule-task":
        if args.remove:
            print(json.dumps(remove_windows_schedule(print_only=args.print_only), indent=2))
            return 0
        res = setup_windows_schedule(
            config,
            run_time=args.time,
            live=args.live,
            print_only=args.print_only,
        )
        print(json.dumps(res, indent=2))
        return 0

    if args.command == "run":
        summary = run_pipeline(
            config,
            live=args.live,
            platforms=args.platform,
            respect_active_hours=not args.ignore_active_hours,
            enforce_first_dry_run=True,
        )
        if summary.get("blocked_first_run_live"):
            print(f"Refusing --live: {summary.get('message')}", file=sys.stderr)
            return 1
        print(json.dumps(summary, indent=2))
        stopped = ("halted_by_safety", "blocked_by_lock", "blocked_profile_changed")
        return 1 if any(summary.get(key) for key in stopped) else 0

    if args.command == "dashboard":
        run_dashboard(config, port=args.port)
        return 0

    if args.command == "daemon":
        run_daemon(config, live=args.live, platforms=args.platform)
        return 0

    if args.command == "retry-manual":
        root = Path(config["_project_root"])
        cand_cfg = config.get("candidate") or {}
        tracker = JobTracker(resolve_path((config.get("storage") or {}).get("db_path", "data/jobpilot.db"), root))
        profile = load_profile(resolve_path(cand_cfg.get("profile_path", "data/profile.json"), root))
        answers = load_answers(resolve_path(cand_cfg.get("answers_path", "data/answers.yaml"), root), root)
        fa = FormAnswerer(answers=answers, profile=profile, exclude_terms=get_exclude_terms(config), roles=configured_roles(config))
        wf = workflow_cfg(config)
        count = requeue_resolved_manual_jobs(
            tracker, fa, platform=args.platform,
            max_attempts=wf["max_attempts"], max_total_attempts=wf["max_total_attempts"], config=config,
        )
        print(f"Re-queued {count} resolved manual job(s).")
        return 0

    if args.command == "apply-manual":
        stats = run_manual_queue(
            config,
            live=args.live,
            platform=args.platform,
            limit=args.limit,
            respect_active_hours=not args.ignore_active_hours,
        )
        print(json.dumps(stats, indent=2))
        return 1 if stats.get("blocked_by_lock") else 0

    if args.command == "review":
        return _show_waiting(config, args.platform)

    if args.command == "today":
        return approvals.main(["today"], config)

    if args.command in ("approve", "approve-today"):
        return approvals.main(["approve", *map(str, args.ids), *(["--all-shown"] if args.all_shown else [])], config)

    if args.command == "kits":
        root = Path(config["_project_root"])
        tracker = JobTracker(resolve_path((config.get("storage") or {}).get("db_path", "data/jobpilot.db"), root))
        jobs = tracker.list_you_apply_jobs(limit=100000)
        held = approvals.held_back(tracker.db_path, config)
        yours = {i: where for i, where in held.items() if where[0] == approvals.NEEDS_YOU}
        if not jobs and not yours:
            print("No apply-by-hand kits.")
            return 0
        if yours:
            print("\n".join(["Prepared jobs that only you can go on with:", *approvals._held_text(yours), ""]))
        for j in jobs:
            later = " (a later run may try it again)" if j.get("lane") == "retry" else ""
            print(f"#{j['id']} [{j['platform']}] {j['title']} - {j['company']}{later}\n   {j['url']}")
            if j.get("company_url"):
                print(f"   company page: {j['company_url']}")
            print(f"   kit: {j.get('kit_path') or 'none'}\n   why: {approvals._line(j.get('notes'), 2000)}")
        print(f"\n{len(jobs)} job(s). Jobs that wait for an answer of yours are not here: python main.py train")
        print("Applied to one yourself? Record it with: python main.py mark-applied <id> [--date YYYY-MM-DD]")
        return 0

    if args.command == "add-job":
        job_id, message = add_job(config, args.url, args.title, args.company, args.site)
        print(message)
        return 0 if job_id else 1

    if args.command == "apply-url":
        result = run_single_job(
            config,
            url=args.url,
            resume_path=args.resume,
            live=args.live,
            force=args.force,
            title=args.title,
            company=args.company,
        )
        print(json.dumps(result, indent=2))
        return 0 if result.get("status") in ("applied", "dry_run_ok") else 1

    if args.command == "train":
        run_interactive_training(config)
        return 0

    if args.command in ("outcome", "outcomes", "mark-applied"):
        root = Path(config["_project_root"])
        tracker = JobTracker(resolve_path((config.get("storage") or {}).get("db_path", "data/jobpilot.db"), root))
        if args.command == "mark-applied":
            try:
                done = mark_applied_by_hand(tracker, args.id, applied_on=args.date)
            except ValueError as exc:
                print(f"Not recorded: {exc}")
                return 1
            job = tracker.get_job(args.id) or {}
            print(f"Marked #{args.id} {job.get('title', '')} - {job.get('company', '')} as applied on {done['applied_at'][:10]}.")
            print(f"When you hear back: python main.py outcome {args.id} reply|interview|offer|rejected")
            return 0
        if args.command == "outcomes":
            print("\n".join(outcomes_report(tracker, outcome_cfg(config), search=args.search, limit=args.limit)))
            return 0
        try:
            saved = record_outcome(tracker, args.id, args.result, note=args.note)
        except ValueError as exc:
            print(f"Not recorded: {exc}")
            return 1
        job = tracker.get_job(args.id) or {}
        print(f"Recorded '{saved['outcome']}' for #{args.id} {job.get('title', '')} - {job.get('company', '')}.")
        return 0

    if args.command == "rescore-skipped":
        jobs = rescore_skipped(config, apply=args.apply, platform=args.platform)
        for j in jobs:
            fate = "will be scored" if j["passes_rules"] else "still fails a fixed rule"
            label = " ".join(f"{j['title']} - {j['company']}".split())
            print(f"#{j['id']} [{j['platform']}] {label} | skipped as {j['skip_category']} | {fate}")
        worth = sum(1 for j in jobs if j["passes_rules"])
        print(f"\n{len(jobs)} skipped job(s) under 30 days old were decided under other settings.")
        print(f"{worth} of them pass today's fixed rules.")
        if not args.apply:
            print("Nothing was changed. To set them back to 'found': python main.py rescore-skipped --apply")
        else:
            print(f"All {len(jobs)} are back to 'found'. The next run scores them again (about {worth} AI calls).")
        print("This command makes no applications. Jobs that then score well can be on your daily list.")
        return 0

    if args.command == "status":
        print_status(config)
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
