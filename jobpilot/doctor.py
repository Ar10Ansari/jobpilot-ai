"""Diagnostics command (`main.py doctor`) verifying Chrome, logins, .env, resume, and answers."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from jobpilot.browser import (
    ChromeCDPSession,
    PLATFORM_DOMAINS,
    STARTUP_TABS,
    check_site_login,
    is_cdp_ready,
)
from jobpilot.config import (
    DEFAULT_PROJECT_ROOT,
    get_cdp_url,
    get_gemini_api_key,
    get_gemini_model,
    identity_problems,
    list_fill_me_keys,
    load_answers,
    load_env,
    resolve_path,
)
from jobpilot.emailer import has_gmail_oauth_token, has_gmail_smtp_config
from jobpilot.resume_parser import needs_profile_refresh


def run_doctor(config: dict[str, Any], check_browser_logins: bool = True) -> dict[str, Any]:
    """Inspect environment, files, Chrome CDP, and platform logins, and print actionable fixes."""
    root = Path(config.get("_project_root", DEFAULT_PROJECT_ROOT))
    load_env(root)
    cand_cfg = config.get("candidate") or {}
    resume_path = resolve_path(cand_cfg.get("resume_path", "data/resume.pdf"), root)
    double_ext_resume = root / "data" / "resume.pdf.pdf"
    profile_path = resolve_path(cand_cfg.get("profile_path", "data/profile.json"), root)
    answers_path = resolve_path(cand_cfg.get("answers_path", "data/answers.yaml"), root)
    cdp_url = get_cdp_url(config)

    checks: list[dict[str, str]] = []
    fixes: list[str] = []

    # 1. .env & Gemini key
    env_file = root / ".env"
    api_key = get_gemini_api_key()
    model = get_gemini_model()
    if env_file.exists() and api_key and "your_" not in api_key:
        checks.append({"name": "Gemini API (.env)", "status": "OK", "detail": f"Key present, model={model}"})
    elif api_key and "your_" not in api_key:
        checks.append({"name": "Gemini API (env)", "status": "OK", "detail": f"Key present in env, model={model}"})
    else:
        checks.append({"name": "Gemini API (.env)", "status": "MISSING", "detail": "GEMINI_API_KEY not configured"})
        fixes.append("Copy .env.example to .env and set GEMINI_API_KEY=<your_key>.")

    # 2. Gmail configuration
    has_oauth = has_gmail_oauth_token(config)
    has_smtp = has_gmail_smtp_config(root)
    if has_oauth:
        checks.append({"name": "Gmail Delivery", "status": "OK", "detail": "Gmail API OAuth token found"})
    elif has_smtp:
        checks.append({"name": "Gmail Delivery", "status": "OK", "detail": "Gmail SMTP app password configured in .env"})
    else:
        checks.append({
            "name": "Gmail Delivery",
            "status": "WARN",
            "detail": "No OAuth token or SMTP app password; will use Chrome Gmail tab fallback if signed in",
        })
        fixes.append("Optional for recruiter emails: set GMAIL_ADDRESS & GMAIL_APP_PASSWORD in .env, or add data/gmail_credentials.json and run `python main.py gmail-auth`.")

    # 3. Resume PDF
    if resume_path.exists():
        checks.append({"name": "Resume PDF", "status": "OK", "detail": str(resume_path)})
    elif double_ext_resume.exists():
        checks.append({
            "name": "Resume PDF",
            "status": "MISSING",
            "detail": f"Found {double_ext_resume.name} instead of resume.pdf (double .pdf extension!)",
        })
        fixes.append("Rename data/resume.pdf.pdf to data/resume.pdf: Rename-Item data\\resume.pdf.pdf resume.pdf")
    else:
        checks.append({"name": "Resume PDF", "status": "MISSING", "detail": f"Not found at {resume_path}"})
        fixes.append("Place your resume PDF at data/resume.pdf.")

    # 4. Parsed profile.json
    if profile_path.exists():
        if resume_path.exists() and needs_profile_refresh(resume_path, profile_path):
            checks.append({"name": "Parsed profile.json", "status": "WARN", "detail": "Outdated (resume changed; autopilot will auto-refresh)"})
        else:
            checks.append({"name": "Parsed profile.json", "status": "OK", "detail": str(profile_path)})
    else:
        checks.append({"name": "Parsed profile.json", "status": "WARN", "detail": "Not generated yet (autopilot/setup will parse resume)"})

    # 5. answers.yaml FILL_ME keys
    answers = load_answers(answers_path, root)
    missing_answers = list_fill_me_keys(answers)
    if not answers_path.exists():
        checks.append({"name": "data/answers.yaml", "status": "MISSING", "detail": f"Not found at {answers_path}"})
        fixes.append("Copy examples/answers.example.yaml to data/answers.yaml and fill in your own values.")
    elif not missing_answers:
        checks.append({"name": "data/answers.yaml", "status": "OK", "detail": "All fields filled"})
    else:
        checks.append({
            "name": "data/answers.yaml",
            "status": "WARN",
            "detail": f"{len(missing_answers)} FILL_ME placeholder(s): {', '.join(missing_answers)}",
        })
        fixes.append(f"Fill remaining FILL_ME values in data/answers.yaml ({', '.join(missing_answers)}) or answer them via the Dashboard.")

    identity = identity_problems(config)
    if identity:
        checks.append({"name": "Identity values", "status": "MISSING", "detail": "; ".join(identity)})
        fixes.append("Replace the example/FILL_ME name, email, phone and links with your own; --live is refused until then.")

    # 6. Chrome CDP & Site Logins
    cdp_ok = is_cdp_ready(cdp_url)
    via_browse = str(cdp_url).lower().startswith("browse:")
    browser_check = "Opencode browser (browse)" if via_browse else "Chrome CDP (port 9222)"
    logins: dict[str, dict[str, Any]] = {}
    if not cdp_ok:
        checks.append({"name": browser_check, "status": "MISSING", "detail": f"Not reachable at {cdp_url}"})
        fixes.append(
            "Open Chrome with the browse extension and run: browse status"
            if via_browse
            else "Launch Chrome in attach mode: python main.py chrome"
        )
        for site in ("linkedin", "naukri", "wellfound", "gmail"):
            checks.append({"name": f"Login ({site})", "status": "MISSING", "detail": "Chrome not running"})
            logins[site] = {"logged_in": False, "detail": "Chrome not running"}
    else:
        checks.append({"name": browser_check, "status": "OK", "detail": f"Connected at {cdp_url}"})
        if check_browser_logins:
            with ChromeCDPSession(cdp_url=cdp_url) as session:
                for site in ("linkedin", "naukri", "wellfound", "indeed", "internshala", "gmail"):
                    is_optional = site in ("indeed", "internshala")
                    try:
                        page = session.get_or_open_tab(PLATFORM_DOMAINS[site], fallback_url=STARTUP_TABS[site], navigate_if_new=True)
                        ok, detail = check_site_login(page, site)
                        logins[site] = {"logged_in": ok, "detail": detail}
                        fail_status = "WARN" if is_optional else "MISSING"
                        checks.append({"name": f"Login ({site})", "status": "OK" if ok else fail_status, "detail": detail})
                        if not ok:
                            fixes.append(f"Sign in to {site.title()} in Chrome (`python main.py login {site}`) then run `python main.py profiles --platform {site} --yes`.")
                    except Exception as exc:
                        logins[site] = {"logged_in": False, "detail": str(exc)}
                        checks.append({"name": f"Login ({site})", "status": "WARN" if is_optional else "MISSING", "detail": str(exc)})
                        fixes.append(f"Check {site.title()} tab in Chrome: {exc}")

    # Deduplicate fixes preserving order
    seen_fix: set[str] = set()
    unique_fixes = []
    for f in fixes:
        if f not in seen_fix:
            seen_fix.add(f)
            unique_fixes.append(f)

    return {
        "healthy": all(c["status"] in ("OK", "WARN") for c in checks if not c["name"].startswith("Gemini") and not c["name"].startswith("Resume")) and all(c["status"] != "MISSING" for c in checks),
        "checks": checks,
        "missing_answers": missing_answers,
        "logins": logins,
        "fixes": unique_fixes,
    }


def print_doctor_report(report: dict[str, Any]) -> None:
    """Pretty-print the doctor diagnostic report."""
    print("\n=== JobPilot Doctor ===")
    for item in report["checks"]:
        print(f"  [{item['status']:<7}] {item['name']:<24} | {item['detail']}")
    if report["fixes"]:
        print("\nWhat to fix:")
        for idx, fix in enumerate(report["fixes"], 1):
            print(f"  {idx}. {fix}")
    else:
        print("\nAll checks passed! Ready to run `python main.py autopilot`.")
