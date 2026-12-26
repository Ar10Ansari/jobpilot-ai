"""Configuration, environment, and answers.yaml management for JobPilot v2."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

DEFAULT_PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"


def load_env(project_root: Path | None = None) -> None:
    """Load environment variables from .env if present."""
    root = project_root or DEFAULT_PROJECT_ROOT
    env_path = root / ".env"
    if env_path.exists():
        load_dotenv(dotenv_path=env_path, override=False)
    else:
        load_dotenv(override=False)


def get_gemini_model() -> str:
    """Return the configured Gemini model name from GEMINI_MODEL in .env."""
    model = os.getenv("GEMINI_MODEL", "").strip()
    return model or DEFAULT_GEMINI_MODEL


def get_gemini_api_key() -> str:
    """Return the Gemini API key from environment variables."""
    return (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()


def get_cdp_url(config: dict[str, Any] | None = None) -> str:
    """Return how to reach the browser: "browse://local" for the opencode browser, else the Chrome CDP URL.

    `browser.driver: browse` in config.yaml (or JOBPILOT_BROWSER_DRIVER=browse) selects the opencode
    browser, which drives the user's own Chrome through its extension and needs no debug port.
    """
    browser_cfg = (config or {}).get("browser") or {}
    driver = (os.getenv("JOBPILOT_BROWSER_DRIVER") or str(browser_cfg.get("driver") or "cdp")).strip().lower()
    if driver in ("browse", "opencode", "opencode-browser"):
        return "browse://local"
    env_url = (os.getenv("CHROME_CDP_URL") or "").strip()
    if env_url:
        return env_url
    browser_cfg = (config or {}).get("browser") or {}
    return str(browser_cfg.get("cdp_url", "http://localhost:9222")).strip()


DEFAULT_EXCLUDE_TERMS: list[str] = []  # set exclude_terms in config.yaml


def get_exclude_terms(config: dict[str, Any] | None = None) -> list[str]:
    """Return configured exclude_terms from config.yaml (or safe defaults)."""
    if config and "exclude_terms" in config:
        terms = config.get("exclude_terms") or []
    elif config and isinstance(config.get("safety"), dict) and "exclude_terms" in config["safety"]:
        terms = config["safety"].get("exclude_terms") or []
    else:
        # Try loading default config.yaml if available; fall back to DEFAULT_EXCLUDE_TERMS.
        default_cfg = DEFAULT_PROJECT_ROOT / "config.yaml"
        if default_cfg.exists():
            try:
                loaded = yaml.safe_load(default_cfg.read_text(encoding="utf-8")) or {}
                terms = loaded.get("exclude_terms", DEFAULT_EXCLUDE_TERMS)
            except Exception:
                terms = DEFAULT_EXCLUDE_TERMS
        else:
            terms = DEFAULT_EXCLUDE_TERMS
    return [str(t).strip() for t in terms if str(t).strip()]


def resolve_path(path_value: str | Path, project_root: Path | None = None) -> Path:
    """Resolve a relative path against project_root."""
    root = project_root or DEFAULT_PROJECT_ROOT
    path = Path(path_value)
    if path.is_absolute():
        return path
    return (root / path).resolve()


def load_config(config_path: str | Path | None = None, project_root: Path | None = None) -> dict[str, Any]:
    """Load config.yaml and attach resolved project root."""
    root = project_root or DEFAULT_PROJECT_ROOT
    load_env(root)
    cfg_file = resolve_path(config_path or "config.yaml", root)
    with open(cfg_file, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    data["_project_root"] = str(root)
    return data


def load_answers(answers_path: str | Path | None = None, project_root: Path | None = None) -> dict[str, Any]:
    """Load data/answers.yaml."""
    root = project_root or DEFAULT_PROJECT_ROOT
    ans_file = resolve_path(answers_path or "data/answers.yaml", root)
    if not ans_file.exists():
        return {}
    with open(ans_file, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def save_answers(answers: dict[str, Any], answers_path: str | Path | None = None, project_root: Path | None = None) -> Path:
    """Persist answers dictionary back to data/answers.yaml."""
    root = project_root or DEFAULT_PROJECT_ROOT
    ans_file = resolve_path(answers_path or "data/answers.yaml", root)
    ans_file.parent.mkdir(parents=True, exist_ok=True)
    with open(ans_file, "w", encoding="utf-8") as f:
        yaml.safe_dump(answers, f, sort_keys=False, allow_unicode=True, default_flow_style=False)
    return ans_file


def is_fill_me(value: Any) -> bool:
    """Return True if a configured answer is unset or marked FILL_ME."""
    if value is None:
        return True
    text = str(value).strip()
    return text == "" or text.upper() == "FILL_ME"


def list_fill_me_keys(answers: dict[str, Any]) -> list[str]:
    """Return dotted keys in answers.yaml that are still set to FILL_ME."""
    missing: list[str] = []
    for section, items in (answers or {}).items():
        if isinstance(items, dict):
            for key, val in items.items():
                if is_fill_me(val):
                    missing.append(f"{section}.{key}")
        elif is_fill_me(items):
            missing.append(str(section))
    return missing
