"""What `search.roles` asks for: whether the relevance gate and the generated wording are about AI."""

from __future__ import annotations

import re
from typing import Any

AI_TITLE_HINT_RE = re.compile(
    r"(?<![a-z0-9])("
    r"ai|a\.i\.|artificial\s+intelligence|genai|generative\s+ai|"
    r"llms?|large\s+language\s+models?|rag|langchain|langgraph|"
    r"prompt\s+engineer\w*|agentic|ai\s+agents?|nlp|natural\s+language\s+processing|mlops"
    r")(?![a-z0-9])",
    re.I,
)

# A configured role may also belong to the AI family without using any of the words above.
AI_FAMILY_ROLE_RE = re.compile(
    r"(?<![a-z0-9])(machine\s+learning|ml|deep\s+learning|computer\s+vision|data\s+scientist)(?![a-z0-9])", re.I
)

# Words in a configured role that a posting's title need not repeat.
_LEVEL_WORDS = {"junior", "jr", "fresher", "entry", "level"}
_SAME_WORD = {"developer": "engineer", "programmer": "engineer"}


def configured_roles(config: dict[str, Any] | None) -> list[str]:
    roles = ((config or {}).get("search") or {}).get("roles") or []
    return [str(r).strip() for r in roles if str(r).strip()]


def roles_without_ai_words(roles: list[str] | None) -> list[str]:
    """The configured roles whose names have none of the AI title words."""
    return [r for r in (roles or []) if str(r).strip() and not AI_TITLE_HINT_RE.search(str(r))]


def non_ai_roles(roles: list[str] | None) -> list[str]:
    """The configured roles that are not AI roles. Empty for an AI list (and when nothing is set)."""
    return [r for r in roles_without_ai_words(roles) if not AI_FAMILY_ROLE_RE.search(str(r))]


def _words(text: str) -> set[str]:
    low = re.sub(r"\b(front|back|full)[\s-]+(end|stack)\b", r"\1\2", (text or "").lower())
    words = (w.rstrip(".") for w in re.findall(r"[a-z0-9.+#]+", low))
    words = (w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w for w in words)
    return {_SAME_WORD.get(w, w) for w in words if w}


def title_matches_role(title: str, roles: list[str]) -> bool:
    """True when the title has every word of one of the roles ("Backend Developer" ~ "Back-end Engineer II")."""
    have = _words(title)
    return any(want and want <= have for want in (_words(r) - _LEVEL_WORDS for r in roles))
