#!/usr/bin/env python3
"""Find claims in a CV or letter that the confirmed profile does not contain.

    python tools/check_facts.py cv/main_x.pdf [letter.txt ...] [--allow "Company Name"] [--profile data/profile.json]

Plain code: no AI, no network. It reports numbers, job titles and web links missing from the profile as
problems, and unknown names or tools as notes to look at. A pass is not proof: it cannot see a true number
attached to the wrong claim. Exit 0: no problems. 1: problems found. 2: a file could not be read.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools" / "vendor"))

from assay import links, numbers, terms, titles  # noqa: E402
from assay import text as reading  # noqa: E402

CANDIDATE_FILE = ROOT / "data" / "candidate_facts.md"  # optional: more facts you confirm
_ADDRESS = re.compile(r"(?:https?://)?(?:[\w-]+\.)+[a-z]{2,24}(?:/[^\s|,;()<>\"']*)?", re.I)


def flatten(value: Any) -> list[str]:
    """Every fact in the profile as its own line; keys starting with _ are bookkeeping, not facts."""
    if isinstance(value, dict):
        return [line for key, item in value.items() if not str(key).startswith("_") for line in flatten(item)]
    if isinstance(value, list):
        return [line for item in value for line in flatten(item)]
    return [str(value)] if value not in (None, "") else []


def read_document(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader

        return "\n".join(page.extract_text() or "" for page in PdfReader(str(path)).pages)
    return path.read_text(encoding="utf-8")


def _addresses(text: str) -> list[str]:
    """Web addresses in one form: no scheme, no www, no closing dot or slash. Emails are contact details, not links."""
    found = _ADDRESS.findall(links.EMAIL.sub(" ", text))
    return [re.sub(r"^(?:https?://)?(?:www\.)?", "", item, flags=re.I).rstrip("./") for item in found]


def unknown_links(document: str, facts: str) -> list[str]:
    """Addresses that are neither in the facts nor the parent page of one that is. Code names such as Node.js are not
    addresses."""
    known = [item.lower() for item in _addresses(facts)]
    return [
        item
        for item in dict.fromkeys(_addresses(document))
        if ("/" in item or links.link(item, set()))
        and not any(mine == item.lower() or mine.startswith(item.lower() + "/") for mine in known)
    ]


def check(
    document: str, profile: dict[str, Any], allow: list[str] | None = None, more_facts: str = ""
) -> dict[str, list[str]]:
    """{"problems": [...], "notes": [...]} for one text. `allow` holds names from the job, such as the company."""
    facts = "\n".join([*flatten(profile), more_facts])
    known = reading.matchable(facts)
    body = reading.matchable(document)
    for phrase in allow or []:
        body = reading.set_aside(body, phrase)
    contact = {str(profile.get(key) or "") for key in ("email", "phone")} - {""}
    body = "\n".join(line for line in body.splitlines() if not any(item in line for item in contact))

    problems = numbers.number_errors("", body, known, "not in the profile")
    # "Professional" alone comes from the heading "Professional Experience", not from a job title.
    named = {item.text for item in titles.title_findings(body, known) if item.text.lower() != "professional"}
    problems += [f"job title or credential not in the profile: {item}" for item in sorted(named)]
    problems += [f"link not in the profile: {item}" for item in unknown_links(document, facts)]
    notes = terms.novel_terms(body, terms.vocabulary(known))
    return {
        "problems": [item.strip(" :") for item in dict.fromkeys(problems)],
        "notes": [str(item) for item in dict.fromkeys(notes)],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--profile", type=Path, default=ROOT / "data" / "profile.json")
    parser.add_argument("--facts", type=Path, action="append", default=[CANDIDATE_FILE], help="another confirmed file")
    parser.add_argument("--allow", action="append", default=[], help="a name from the job, such as the company")
    args = parser.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    failed = False
    try:
        profile = json.loads(args.profile.read_text(encoding="utf-8"))
        more = "\n".join(path.read_text(encoding="utf-8") for path in args.facts if path.is_file())
        for path in args.files:
            result = check(read_document(path), profile, args.allow, more)
            failed = failed or bool(result["problems"])
            print(f"{path}: {len(result['problems'])} problem(s)")
            for item in result["problems"]:
                print(f"  - {item}")
            if result["notes"]:
                print(f"  look at (names not in the profile): {', '.join(result['notes'])}")
    except (OSError, ValueError) as error:
        print(f"check_facts: {error}", file=sys.stderr)
        return 2
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
