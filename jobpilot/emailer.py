"""Recruiter email delivery (Gmail API OAuth, SMTP App Password, Chrome Gmail tab fallback) and 7-day follow-up drafts."""

from __future__ import annotations

import base64
import mimetypes
import os
import smtplib
import time
from email.message import EmailMessage
from pathlib import Path
from typing import Any

from jobpilot.browser import ChromeCDPSession, PLATFORM_DOMAINS, STARTUP_TABS
from jobpilot.config import DEFAULT_PROJECT_ROOT, get_cdp_url, get_exclude_terms, load_env, resolve_path
from jobpilot.gemini_client import ExcludedTermError, GeminiClient
from jobpilot.logger import get_logger
from jobpilot.safety import check_page_safety
from jobpilot.roles import configured_roles
from jobpilot.tailor import draft_followup_email
from jobpilot.tracker import JobTracker

logger = get_logger("emailer")

GMAIL_SEND_SCOPES = ["https://www.googleapis.com/auth/gmail.send"]


def _build_mime_message(
    sender: str,
    to_email: str,
    subject: str,
    body: str,
    resume_path: Path,
) -> EmailMessage:
    msg = EmailMessage()
    if sender:
        msg["From"] = sender
    msg["To"] = to_email
    msg["Subject"] = subject
    msg.set_content(body)

    ctype, _ = mimetypes.guess_type(str(resume_path))
    maintype, subtype = (ctype or "application/pdf").split("/", 1)
    msg.add_attachment(
        resume_path.read_bytes(),
        maintype=maintype,
        subtype=subtype,
        filename=resume_path.name,
    )
    return msg


def authenticate_gmail_oauth(
    credentials_path: str | Path = "data/gmail_credentials.json",
    token_path: str | Path = "data/gmail_token.json",
    project_root: Path | None = None,
) -> Path:
    """Run local OAuth flow for Gmail API and persist token JSON locally."""
    from google_auth_oauthlib.flow import InstalledAppFlow

    root = project_root or DEFAULT_PROJECT_ROOT
    creds_file = resolve_path(credentials_path, root)
    tok_file = resolve_path(token_path, root)
    if not creds_file.exists():
        raise FileNotFoundError(
            f"Gmail OAuth client secrets not found at {creds_file}. "
            "Download OAuth Desktop client JSON from Google Cloud Console or use GMAIL_APP_PASSWORD in .env."
        )
    flow = InstalledAppFlow.from_client_secrets_file(str(creds_file), GMAIL_SEND_SCOPES)
    creds = flow.run_local_server(port=0)
    tok_file.parent.mkdir(parents=True, exist_ok=True)
    tok_file.write_text(creds.to_json(), encoding="utf-8")
    logger.info("Saved Gmail OAuth token to %s", tok_file)
    return tok_file


def has_gmail_oauth_token(config: dict[str, Any] | None = None) -> bool:
    root = Path((config or {}).get("_project_root", DEFAULT_PROJECT_ROOT))
    load_env(root)
    email_cfg = (config or {}).get("email") or {}
    tok_path = os.getenv("GMAIL_TOKEN_PATH") or email_cfg.get("gmail_token_path", "data/gmail_token.json")
    return resolve_path(tok_path, root).exists()


def has_gmail_smtp_config(project_root: Path | None = None) -> bool:
    load_env(project_root)
    addr = (os.getenv("GMAIL_ADDRESS") or "").strip()
    pwd = (os.getenv("GMAIL_APP_PASSWORD") or "").strip()
    return bool(addr and pwd and "your_" not in addr and "your_" not in pwd)


def send_via_gmail_api(
    to_email: str,
    subject: str,
    body: str,
    resume_path: Path,
    token_path: Path,
) -> tuple[bool, str]:
    """Send an email with resume attached using the local Gmail API OAuth token."""
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials
    from googleapiclient.discovery import build

    creds = Credentials.from_authorized_user_file(str(token_path), GMAIL_SEND_SCOPES)
    if creds.expired and creds.refresh_token:
        creds.refresh(Request())
        token_path.write_text(creds.to_json(), encoding="utf-8")

    msg = _build_mime_message("", to_email, subject, body, resume_path)
    raw = base64.urlsafe_b64encode(msg.as_bytes()).decode("utf-8")
    service = build("gmail", "v1", credentials=creds, cache_discovery=False)
    service.users().messages().send(userId="me", body={"raw": raw}).execute()
    return True, "gmail_api"


def send_via_smtp(
    to_email: str,
    subject: str,
    body: str,
    resume_path: Path,
    gmail_address: str,
    app_password: str,
) -> tuple[bool, str]:
    """Send an email with resume attached using Gmail SMTP SSL."""
    msg = _build_mime_message(gmail_address, to_email, subject, body, resume_path)
    with smtplib.SMTP_SSL("smtp.gmail.com", 465, timeout=30) as smtp:
        smtp.login(gmail_address, app_password)
        smtp.send_message(msg)
    return True, "gmail_smtp"


def send_via_chrome_gmail_tab(
    to_email: str,
    subject: str,
    body: str,
    resume_path: Path,
    config: dict[str, Any],
    live: bool = False,
) -> tuple[bool, str]:
    """Fallback: compose and send via the user's logged-in Gmail tab in Chrome CDP."""
    if not live:
        logger.info("[DRY-RUN] Would send email via Chrome Gmail tab to %s", to_email)
        return False, "chrome_gmail_dry_run"
    cdp_url = get_cdp_url(config)
    with ChromeCDPSession(cdp_url=cdp_url) as session:
        page = session.get_or_open_tab(
            PLATFORM_DOMAINS["gmail"],
            fallback_url=STARTUP_TABS["gmail"],
            navigate_if_new=True,
        )
        check_page_safety(page, "gmail")
        if "accounts.google.com" in (page.url or "").lower():
            raise RuntimeError("Gmail tab is not signed in. Sign in to Gmail in Chrome first.")

        compose_btn = page.locator('div[role="button"]:has-text("Compose"), button:has-text("Compose")').first
        if compose_btn.count() == 0:
            raise RuntimeError("Gmail Compose button not found")
        compose_btn.click()
        time.sleep(1.2)

        to_input = page.locator('input[aria-label*="To"], input[peoplekit-id]').first
        to_input.fill(to_email)
        to_input.press("Enter")

        subj_input = page.locator('input[name="subjectbox"]').first
        subj_input.fill(subject)

        body_box = page.locator('div[aria-label="Message Body"][role="textbox"]').first
        body_box.fill(body)

        file_inp = page.locator('input[name="Filedata"][type="file"], input[type="file"]').last
        if file_inp.count() > 0:
            file_inp.set_input_files(str(resume_path))
            time.sleep(2.0)

        if not live:
            return False, "chrome_gmail_dry_run"

        send_btn = page.locator('div[role="button"][aria-label^="Send"], div[role="button"][data-tooltip^="Send"]').first
        send_btn.click()
        # Give Gmail time to finish sending (and uploading the resume) before the session ends:
        # with the opencode browser the tab is closed, and the staged resume removed, on exit.
        sent_note = page.locator('span:has-text("Message sent"), div[role="alert"]:has-text("Message sent")').first
        confirmed = False
        deadline = time.time() + 15.0
        while time.time() < deadline and not confirmed:
            try:
                confirmed = bool(sent_note.count() > 0 and sent_note.is_visible(timeout=500))
            except Exception:
                confirmed = False
            if not confirmed:
                time.sleep(1.0)
        if not confirmed:
            logger.warning("Gmail did not show 'Message sent' within 15 s for %s; check the Sent folder.", to_email)
        return True, "chrome_gmail"


def send_recruiter_email(
    to_email: str,
    subject: str,
    body: str,
    resume_path: str | Path,
    live: bool = False,
    config: dict[str, Any] | None = None,
) -> tuple[bool, str]:
    """Send a tailored recruiter email with resume attached when live=True.

    Priority when live=True:
      1. Gmail API OAuth (if local token exists)
      2. Gmail SMTP App Password (if GMAIL_ADDRESS & GMAIL_APP_PASSWORD set)
      3. Logged-in Gmail tab in Chrome via CDP
    """
    recipient = (to_email or "").strip()
    if not recipient:
        return False, "no_recruiter_email"

    resume = Path(resume_path)
    if not resume.exists():
        raise FileNotFoundError(f"Resume PDF not found for attachment: {resume}")

    if not live:
        logger.info("[DRY-RUN] Would send recruiter email to %s | subject=%r", recipient, subject)
        return False, "dry_run_skipped_email"

    root = Path((config or {}).get("_project_root", DEFAULT_PROJECT_ROOT))
    load_env(root)
    email_cfg = (config or {}).get("email") or {}
    tok_path = resolve_path(
        os.getenv("GMAIL_TOKEN_PATH") or email_cfg.get("gmail_token_path", "data/gmail_token.json"),
        root,
    )

    if tok_path.exists():
        sent, method = send_via_gmail_api(recipient, subject, body, resume, tok_path)
        logger.info("Sent recruiter email via Gmail API to %s", recipient)
        return sent, method

    gmail_address = (os.getenv("GMAIL_ADDRESS") or "").strip()
    app_password = (os.getenv("GMAIL_APP_PASSWORD") or "").strip()
    if gmail_address and app_password and "your_" not in gmail_address and "your_" not in app_password:
        sent, method = send_via_smtp(recipient, subject, body, resume, gmail_address, app_password)
        logger.info("Sent recruiter email via Gmail SMTP to %s", recipient)
        return sent, method

    if config is not None:
        sent, method = send_via_chrome_gmail_tab(recipient, subject, body, resume, config, live=True)
        logger.info("Sent recruiter email via Chrome Gmail tab to %s", recipient)
        return sent, method

    raise RuntimeError(
        "No Gmail delivery method configured. Run `python main.py gmail-auth`, set GMAIL_ADDRESS/GMAIL_APP_PASSWORD in .env, or open Gmail in `python main.py chrome`."
    )


def dispatch_recruiter_email(
    tracker: JobTracker,
    job: dict[str, Any],
    subject: str,
    body: str,
    resume_path: str | Path,
    config: dict[str, Any],
    live: bool = False,
) -> tuple[bool, str]:
    """Enforce 15/day cap, self-email guard, and 30-day per-recruiter cooldown, then send or dry-run record."""
    to_email = (job.get("recruiter_email") or "").strip()
    if not to_email:
        return False, "no_recruiter_email"

    root = Path((config or {}).get("_project_root", DEFAULT_PROJECT_ROOT))
    load_env(root)
    cand_email = ((config.get("candidate") or {}).get("email") or "").strip().lower()
    own_gmail = (os.getenv("GMAIL_ADDRESS") or "").strip().lower()
    if to_email.lower() in {e for e in (cand_email, own_gmail) if e}:
        logger.info("Skipping recruiter email to %s: matches candidate own address", to_email)
        return False, "skipped_self_email"

    email_cfg = config.get("email") or {}
    daily_cap = int(email_cfg.get("daily_cap", 15))
    cooldown_days = int(email_cfg.get("recruiter_cooldown_days", 30))

    if tracker.was_recruiter_emailed_recently(to_email, days=cooldown_days):
        logger.info("Skipping recruiter email to %s: already contacted within %d days", to_email, cooldown_days)
        return False, "recruiter_cooldown_30d"

    if tracker.count_today_emails_sent() >= daily_cap:
        logger.info("Skipping recruiter email to %s: daily email cap (%d) reached", to_email, daily_cap)
        return False, "email_daily_cap_reached"

    if not live:
        tracker.record_recruiter_email(
            recruiter_email=to_email,
            job_id=job["id"],
            company=job.get("company", ""),
            subject=subject,
            body=body,
            method="dry_run",
            status="dry_run_ok",
        )
        logger.info("[DRY-RUN] Queued/logged recruiter email to %s for job #%d", to_email, job["id"])
        return False, "dry_run_ok"

    sent, method = send_recruiter_email(
        to_email=to_email,
        subject=subject,
        body=body,
        resume_path=resume_path,
        live=True,
        config=config,
    )
    if sent:
        tracker.record_recruiter_email(
            recruiter_email=to_email,
            job_id=job["id"],
            company=job.get("company", ""),
            subject=subject,
            body=body,
            method=method,
            status="sent",
        )
    return sent, method


def process_due_followups(
    tracker: JobTracker,
    profile: dict[str, Any],
    gemini: GeminiClient,
    config: dict[str, Any],
) -> int:
    """Create 7-day follow-up drafts (queued for user approval, never auto-sent)."""
    days = int((config.get("email") or {}).get("followup_after_days", 7))
    exclude_terms = get_exclude_terms(config)
    due = tracker.list_emails_due_for_followup(days=days)
    created = 0
    for rec in due:
        try:
            draft = draft_followup_email(
                rec, profile, gemini=gemini, exclude_terms=exclude_terms, roles=configured_roles(config)
            )
        except ExcludedTermError as exc:
            logger.error("Discarded follow-up draft for email #%d (%s): %s", rec["id"], rec["recruiter_email"], exc)
            continue
        tracker.save_followup_draft(rec["id"], draft.subject, draft.body)
        created += 1
        logger.info("Queued 7-day follow-up draft for %s (email #%d) awaiting user approval", rec["recruiter_email"], rec["id"])
    return created
