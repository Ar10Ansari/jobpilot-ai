"""Small facts read from profile.json, so no engine file carries anyone's own details."""

from __future__ import annotations

import re
from typing import Any


def with_scheme(link: str) -> str:
    link = str(link or "").strip()
    return link if not link or re.match(r"^https?://", link, re.I) else f"https://{link}"


def candidate_name(profile: dict[str, Any]) -> str:
    return str(profile.get("name") or "").strip() or "Candidate"


def project_key(project: dict[str, Any]) -> str:
    """The project's short name: what comes before ":" in "Nestaro: Recipe Box ..."."""
    name = str(project.get("name") or project.get("title") or "")
    return re.split(r":|\s[-\u2013\u2014]\s|\||\(", name, maxsplit=1)[0].strip()


def project_link(project: dict[str, Any], profile: dict[str, Any] | None) -> str:
    """The project's live link: its own, else the profile link named after it (never a GitHub link)."""
    own = project.get("link") or project.get("url")
    if own:
        return with_scheme(str(own))
    key = re.sub(r"[^a-z0-9]", "", project_key(project).lower())
    for link in (profile or {}).get("links") or []:
        low = str(link).lower()
        if key and key in re.sub(r"[^a-z0-9]", "", low) and "github.com" not in low and "linkedin.com" not in low:
            return with_scheme(str(link))
    return ""


def _links(profile: dict[str, Any]) -> list[str]:
    return [str(x).strip() for x in (profile.get("links") or []) if str(x).strip()]


def portfolio_link(profile: dict[str, Any]) -> str:
    """The portfolio address in the profile, or "" when there is none. A project's own site is not a portfolio."""
    own = str(profile.get("portfolio_url") or "").strip()
    links = _links(profile)
    projects = [p for p in (profile.get("projects") or []) if isinstance(p, dict)]
    project_sites = {project_link(p, profile) for p in projects}
    return own or next(
        (x for x in links if "portfolio" in x.lower() and "github.com" not in x.lower()),
        next((x for x in links if "vercel.app" in x.lower() and with_scheme(x) not in project_sites), ""),
    )


def _names_creative_project(project: dict[str, Any], profile: dict[str, Any]) -> bool:
    keys = ((profile.get("creative") or {}).get("highlights") or {}).keys()
    return any(str(project.get("name") or "").startswith(key) for key in keys)


def video_project(profile: dict[str, Any]) -> dict[str, Any]:
    """The project that shows video work: the one `creative.highlights` names, else the first about video, else {}."""
    projects = [p for p in (profile.get("projects") or []) if isinstance(p, dict)]
    named = next((p for p in projects if _names_creative_project(p, profile)), None)
    if named is not None:
        return named
    video = re.compile(r"\b(?:videos?|animations?|films?|reels?)\b", re.I)
    return next((p for p in projects if video.search(f"{p.get('name') or ''} {p.get('description') or ''}")), {})


def showreel_link(profile: dict[str, Any], project: dict[str, Any] | None = None) -> tuple[str, str]:
    """(label, link) of a showreel or Instagram page: the project's own when a project is given, else the profile's.

    A link kept under `creative` is for creative jobs only: profile_for_job brings it in for those.
    """
    if project is not None:
        places = [project]
    else:
        places = [profile, video_project(profile)]
    for place in places:
        if place.get("showreel"):
            return "Showreel", with_scheme(str(place["showreel"]))
    for place in places:
        for link in [str(place.get("instagram") or ""), *_links(place)]:
            if re.search(r"(?:^|[/.])instagram\.com/", link, re.I):
                return "Instagram", with_scheme(link)
    return "", ""


# Names that mean the same thing. The first name of each group is the one _IMPLIED_BY uses.
_SAME_NAMES = (
    ("rag", "retrieval-augmented generation", "retrieval augmented generation"),
    ("mcp", "model context protocol"),
    ("llm", "llms", "llm api", "llm apis", "large language model", "large language models"),
    ("gemini", "gemini api", "google gemini", "google gemini api"),
    ("generative ai", "genai", "gen ai", "gen-ai"),
    ("generative image models", "image generation models", "image generation"),
    ("rest api", "rest apis", "restful", "rest endpoint", "rest endpoints"),
    ("postgresql", "postgres"),
    ("node.js", "nodejs", "node js"),
    ("react", "react.js", "reactjs"),
    ("nestjs", "nest.js"),
    ("prisma", "prisma orm"),
    ("tailwind", "tailwind css"),
    ("jwt", "jwts", "json web token", "json web tokens"),
    ("aws s3", "amazon s3", "s3"),
)
# Using the one on the right is using the one on the left (never the other way round: a project
# that calls some LLM does not show that it was Gemini).
_IMPLIED_BY = {
    "llm": ("gemini", "openai api", "claude api"),
    "generative ai": ("llm", "gemini"),
    "sql": ("postgresql", "sqlite", "mysql"),
    "node.js": ("nestjs",),
}
# "Render" the hosting service is also an everyday word in video jobs ("render and export").
_HOSTING = r"(?:vercel|railway|heroku|netlify|aws|supabase|cloudflare|host(?:ed|ing)?|deploy\w*|auto-deploy)"
_NEEDS_CONTEXT = {
    "render": re.compile(
        rf"\brender\.com\b|\b{_HOSTING}\b[^.\n]{{0,60}}\brender\b|\brender\b[^.\n]{{0,60}}\b{_HOSTING}\b"
    ),
}


def _has_word(text: str, term: str) -> bool:
    return bool(re.search(rf"(?<![a-z0-9]){re.escape(term)}(?![a-z0-9])", text))


def has_term(text: str, term: str) -> bool:
    """True when `term` stands in lower-case `text` as a word of its own ("sql" is not in "postgresql")."""
    context = _NEEDS_CONTEXT.get(term)
    return bool(context.search(text)) if context else _has_word(text, term)


def _same_names(term: str) -> tuple[str, ...]:
    return next((group for group in _SAME_NAMES if term in group), (term,))


def skill_terms(skill: str) -> list[str]:
    """The names a skill goes by, in lower case: "Retrieval-Augmented Generation (RAG)" is that phrase and "rag"."""
    clean = skill.strip()
    terms = [clean.split("(")[0].strip().lower()]
    for inner in re.findall(r"\(([^)]+)\)", clean):
        terms += [part.strip().lower() for part in re.split(r",|/|\bor\b|\band\b", inner)]
    head = clean.split(" ")[0]
    # Not "AI" or "REST": on their own they are not the skill ("the rest of the team").
    if " " in clean and len(head) >= 2 and head.isupper() and head not in ("AI", "REST"):
        terms.append(head.lower())
    return list(dict.fromkeys(name for t in terms if t for name in (t, *_same_names(t))))


def facts_show(facts: str, term: str) -> bool:
    """True when lower-case `facts` name `term`, another name of it, or something that is a kind of it."""
    names = list(_same_names(term))
    for kind in _IMPLIED_BY.get(names[0], ()):
        names += _same_names(kind)
    names += [n[:-1] for n in names if n.endswith("s")]
    return any(_has_word(facts, n) for n in names)


_MEDIA_SKILL_RE = re.compile(
    r"\b(?:blender|comfyui|videos?|3d|animation|motion|image|images|imagery|davinci|capcut|premiere|after effects|"
    r"photoshop|illustrator|figma|canva|runway|kling|veo|sora|midjourney|stable diffusion|flux|ffmpeg|webgl|remotion|"
    r"unreal|unity|houdini|cinema 4d|maya)\b",
    re.I,
)


def is_media_skill(skill: str) -> bool:
    """True for a video, 3D or image-making skill."""
    return bool(_MEDIA_SKILL_RE.search(skill or ""))


def short_institution(education: dict[str, Any]) -> str:
    """How sites often shorten a school: its last two words ("Example State University" -> "state university")."""
    return " ".join(str(education.get("institution") or "").lower().replace(".", "").split()[-2:])


def education_years(education: dict[str, Any]) -> tuple[str, str]:
    """(start, end) from a text such as "Oct 2018 - Oct 2021"; one year alone is the end."""
    years = re.findall(r"\b(?:19|20)\d{2}\b", str(education.get("year") or ""))
    if not years:
        return "", ""
    return (years[0] if len(years) > 1 else ""), years[-1]


def education_span(entry: dict[str, Any]) -> tuple[str, str, str]:
    """education_years plus the end month as "MM" ("" when the text names none)."""
    text = str(entry.get("year") or entry.get("dates") or "")
    start, end = education_years({"year": text})
    names = "jan feb mar apr may jun jul aug sep oct nov dec".split()
    months = [m.lower() for m in re.findall(r"\b(" + "|".join(names) + r")[a-z]*", text, re.I)]
    return start, end, f"{names.index(months[-1]) + 1:02d}" if months and end else ""


def degree_field(degree: str) -> str:
    """The subject of a degree: what follows " in " or a leading abbreviation ("" when unknown)."""
    m = re.search(r"(?:\bin\s+|^\s*[A-Za-z]\.[A-Za-z]+\.?\s+)([^,(]+)$", str(degree or "").strip())
    return m.group(1).strip() if m else ""


def claimed(profile: dict[str, Any] | None, wanted: list[str]) -> list[str]:
    """The entries of `wanted` that the profile's own skills actually name."""
    skills = " | ".join(str(s).lower() for s in ((profile or {}).get("skills") or []))
    return [w for w in wanted if re.search(rf"(?<![a-z0-9]){re.escape(w.lower())}(?![a-z0-9])", skills)]
