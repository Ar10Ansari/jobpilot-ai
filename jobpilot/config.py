"""Configuration, environment, and answers.yaml management for JobPilot v2."""

from __future__ import annotations

import json
import os
import re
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


def first_filled(*values: Any) -> Any:
    """The first value that is set and not FILL_ME (None when there is none)."""
    return next((v for v in values if not is_fill_me(v)), None)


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


# Values the shipped examples have carried. They are fictional and must never reach a real form.
_EXAMPLE_NAME = "asha verma"
_EXAMPLE_PHONES = {"919000000000", "9000000000"}
_EXAMPLE_MARKERS = ("asha-verma-example", "asha.example.com")
# Fictional entries of profile.example.json: (section, field, value); no field for a plain string list.
_EXAMPLE_ENTRIES = (
    ("experience", "company", "sample labs"),
    ("education", "institution", "example institute of technology"),
    ("projects", "name", "tasknest"),
    ("certifications", None, "example generative ai certificate"),
)
_EXAMPLE_EMAIL_RE = re.compile(r"@example\.(com|org|net)$", re.I)


def _is_example_value(kind: str, value: str) -> bool:
    text = " ".join(value.split()).lower()
    if kind == "name":
        return text == _EXAMPLE_NAME
    if kind == "email":
        return bool(_EXAMPLE_EMAIL_RE.search(text))
    if kind == "phone":
        return re.sub(r"\D", "", text) in _EXAMPLE_PHONES
    return any(marker in text for marker in _EXAMPLE_MARKERS)


def identity_problems(config: dict[str, Any]) -> list[str]:
    """Identity values in answers.yaml / profile.json that are shipped examples or still FILL_ME."""
    root = Path(config.get("_project_root", DEFAULT_PROJECT_ROOT))
    cand_cfg = config.get("candidate") or {}
    problems: list[str] = []

    answers = load_answers(cand_cfg.get("answers_path"), root)
    personal = answers.get("personal") or {}
    full_name_words = str(personal.get("full_name") or "").lower().split()
    for key, value in personal.items():
        text = "" if value is None else str(value).strip()
        kind = {"full_name": "name", "email": "email", "phone": "phone"}.get(key)
        # Name, email and phone must be filled; other fields may stay FILL_ME (left for you).
        if (kind and is_fill_me(value)) or (key in ("first_name", "last_name") and text.upper() == "FILL_ME"):
            problems.append(f"answers.yaml personal.{key} is not filled in")
        elif (
            _is_example_value(kind or "url", text)
            or (key == "first_name" and text.lower() == "asha" and "asha" not in full_name_words)
            or (key == "last_name" and text.lower() == "verma" and "verma" not in full_name_words)
        ):
            problems.append(f"answers.yaml personal.{key} is the shipped example value")

    profile: dict[str, Any] = {}
    profile_path = resolve_path(cand_cfg.get("profile_path") or "data/profile.json", root)
    if profile_path.exists():
        try:
            profile = json.loads(profile_path.read_text(encoding="utf-8"))
        except ValueError:
            return problems + [f"{profile_path.name} is not valid JSON"]
        fields = [(key, key, profile.get(key)) for key in ("name", "email", "phone")]
        fields += [("links", "url", link) for link in profile.get("links") or []]
        for key, kind, value in fields:
            text = str(value or "").strip()
            if text.upper() == "FILL_ME" or _is_example_value(kind, text):
                problems.append(f"profile.json {key} is the shipped example value or FILL_ME")
        for section, field, example in _EXAMPLE_ENTRIES:
            for entry in profile.get(section) or []:
                value = entry.get(field) if field and isinstance(entry, dict) else entry
                if " ".join(str(value or "").split()).lower() == example:
                    label = f"{section} {field}" if field else section
                    problems.append(f"profile.json {label} is from the shipped example")

    # A missing key is as unusable as an empty one (a present but empty one is reported above).
    for answers_key, key in (("full_name", "name"), ("email", "email"), ("phone", "phone")):
        if answers_key not in personal and is_fill_me(profile.get(key)):
            problems.append(f"no {key} is set in answers.yaml or profile.json")
    return list(dict.fromkeys(problems))


def live_blockers(config: dict[str, Any]) -> list[str]:
    """Why a --live run must not start ([] when it may)."""
    root = Path(config.get("_project_root", DEFAULT_PROJECT_ROOT))
    path = resolve_path((config.get("candidate") or {}).get("answers_path") or "data/answers.yaml", root)
    missing = [] if path.exists() else [f"{path.name} is missing"]
    return missing + identity_problems(config)
