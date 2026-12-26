"""Candidate facts derived from profile.json, so that no personal value is written into the source."""

from __future__ import annotations

import re
from typing import Any

_MONTHS = ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec")


def _first(profile: dict[str, Any] | None, key: str) -> dict[str, Any]:
    items = (profile or {}).get(key) or []
    return items[0] if items and isinstance(items[0], dict) else {}


def project_short_name(profile: dict[str, Any] | None) -> str:
    """First project's name up to ':' ("" when there is none)."""
    return str(_first(profile, "projects").get("name") or "").split(":")[0].strip()


def project_live_link(profile: dict[str, Any] | None) -> str:
    """The profile link to the first project's live site ("" when there is none)."""
    slug = re.sub(r"[^a-z0-9]", "", project_short_name(profile).lower())
    if not slug:
        return ""
    for link in (str(x).strip() for x in ((profile or {}).get("links") or [])):
        if "github" not in link.lower() and slug in re.sub(r"[^a-z0-9]", "", link.lower()):
            return link
    return ""


def degree_label(degree: str) -> str:
    """"Bachelor of Science (B.S.) in Physics" -> "B.S. in Physics"; other text is returned as is."""
    text = str(degree or "").strip()
    m = re.search(r"\(([^)]+)\)\s*(in\s+.+)$", text)
    return f"{m.group(1)} {m.group(2)}" if m else text


def degree_field(degree: str) -> str:
    """The subject of a degree: what follows " in " or a leading abbreviation ("" when unknown)."""
    m = re.search(r"(?:\bin\s+|^\s*[A-Za-z]\.[A-Za-z]+\.?\s+)([^,(]+)$", str(degree or "").strip())
    return m.group(1).strip() if m else ""


def graduation_year(profile: dict[str, Any] | None) -> str:
    years = re.findall(r"\b(?:19|20)\d{2}\b", str(_first(profile, "education").get("year") or ""))
    return years[-1] if years else ""


def education_span(entry: dict[str, Any]) -> tuple[str, str, str]:
    """(start year, end year, end month as "MM") from text such as "Jan 2019 - May 2023"; "" when absent."""
    text = str(entry.get("year") or entry.get("dates") or "")
    years = re.findall(r"\b(?:19|20)\d{2}\b", text)
    if not years:
        return "", "", ""
    months = [m.lower() for m in re.findall(r"\b(" + "|".join(_MONTHS) + r")[a-z]*", text, re.I)]
    month = f"{_MONTHS.index(months[-1]) + 1:02d}" if months else ""
    return (years[0] if len(years) > 1 else ""), years[-1], month


def school_key(institution: str) -> str:
    """Last two words of a school name, lower case: sites often show only the short form."""
    return " ".join(str(institution or "").lower().split()[-2:])


def certification_label(profile: dict[str, Any] | None) -> str:
    """"Course, Provider, 2024." -> "Provider Course" (dates are dropped)."""
    certs = (profile or {}).get("certifications") or []
    parts = [p.strip() for p in str(certs[0] if certs else "").strip().rstrip(".").split(",") if p.strip()]
    if not parts:
        return ""
    if len(parts) > 1 and not re.search(r"\d{4}", parts[1]):
        return f"{parts[1]} {parts[0]}"
    return parts[0]


def claimed(profile: dict[str, Any] | None, wanted: list[str]) -> list[str]:
    """The entries of `wanted` that the profile's own skills actually name."""
    skills = " | ".join(str(s).lower() for s in ((profile or {}).get("skills") or []))
    return [w for w in wanted if re.search(rf"(?<![a-z0-9]){re.escape(w.lower())}(?![a-z0-9])", skills)]


def join_words(words: list[str], last: str = "and") -> str:
    """"a", "a and b", "a, b, and c"."""
    if len(words) < 3:
        return f" {last} ".join(words)
    return f"{', '.join(words[:-1])}, {last} {words[-1]}"
