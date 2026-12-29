"""Give the daily yes in a test, the way you do: build the list, then approve jobs on it.

The gate itself is never patched. A test that wants a live submission asks for it here.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from jobpilot import approvals


def db_of(cfg: dict[str, Any]) -> Path:
    return Path(cfg["_project_root"]) / cfg["storage"]["db_path"]


def say_yes(cfg: dict[str, Any], *job_ids: int) -> list[int]:
    """Approve these jobs for today, or every job on the list; returns the approved ids."""
    listed = [item["job_id"] for item in approvals.propose(db_of(cfg), cfg)]
    wanted = list(job_ids) or listed
    result = approvals.approve(db_of(cfg), wanted)
    assert result["approved"] == wanted, result
    return wanted


def run_approved(cfg: dict[str, Any], run: Callable[[], Any]) -> Any:
    """Two live runs with your yes in between: the first only prepares, the second sends."""
    run()
    say_yes(cfg)
    return run()
