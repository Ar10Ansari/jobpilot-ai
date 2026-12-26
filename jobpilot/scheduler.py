"""Windows Task Scheduler helper for daily JobPilot autopilot runs inside active hours."""

from __future__ import annotations

import subprocess
import sys
from datetime import datetime, time as dt_time
from pathlib import Path
from typing import Any

from jobpilot.config import DEFAULT_PROJECT_ROOT


def _parse_hhmm(value: str) -> dt_time:
    parts = value.strip().split(":")
    return dt_time(hour=int(parts[0]), minute=int(parts[1]))


def validate_time_in_active_hours(run_time: str, config: dict[str, Any]) -> str:
    """Ensure scheduled HH:MM falls inside config.yaml safety.active_hours."""
    t = _parse_hhmm(run_time)
    ah = ((config or {}).get("safety") or {}).get("active_hours") or {}
    start_s = ah.get("start")
    end_s = ah.get("end")
    if start_s and end_s:
        start_t = _parse_hhmm(start_s)
        end_t = _parse_hhmm(end_s)
        in_window = (start_t <= t <= end_t) if start_t <= end_t else (t >= start_t or t <= end_t)
        if not in_window:
            raise ValueError(
                f"Scheduled time {run_time} is outside configured active_hours ({start_s}-{end_s})."
            )
    return f"{t.hour:02d}:{t.minute:02d}"


def runner_batch_path(config: dict[str, Any]) -> Path:
    return Path(config.get("_project_root", DEFAULT_PROJECT_ROOT)) / "data" / "run_autopilot.bat"


def write_runner_batch(config: dict[str, Any], live: bool = False) -> Path:
    """Create data/run_autopilot.bat that activates venv and runs autopilot."""
    root = Path(config.get("_project_root", DEFAULT_PROJECT_ROOT))
    bat_path = runner_batch_path(config)
    bat_path.parent.mkdir(parents=True, exist_ok=True)
    py_exe = sys.executable
    live_flag = " --live" if live else ""
    content = (
        "@echo off\r\n"
        f'cd /d "{root}"\r\n'
        f'"{py_exe}" "{root / "main.py"}" autopilot{live_flag}\r\n'
    )
    bat_path.write_text(content, encoding="utf-8")
    return bat_path


def build_schtasks_command(
    config: dict[str, Any],
    run_time: str = "10:00",
    live: bool = False,
    task_name: str = "JobPilotAutopilot",
) -> list[str]:
    """Validate schedule time and build the schtasks /Create command. Writes nothing."""
    hhmm = validate_time_in_active_hours(run_time, config)
    bat_path = runner_batch_path(config)
    return [
        "schtasks",
        "/Create",
        "/TN",
        task_name,
        "/TR",
        f'"{bat_path}"',
        "/SC",
        "DAILY",
        "/ST",
        hhmm,
        "/F",
    ]


def setup_windows_schedule(
    config: dict[str, Any],
    run_time: str = "10:00",
    live: bool = False,
    task_name: str = "JobPilotAutopilot",
    print_only: bool = False,
) -> dict[str, Any]:
    """Register (or preview) a daily Windows Task Scheduler job inside active hours."""
    cmd = build_schtasks_command(config, run_time=run_time, live=live, task_name=task_name)
    cmd_str = " ".join(cmd)
    if print_only:
        return {"created": False, "command": cmd_str}

    # Only a real registration writes the runner: a preview must not change an existing task.
    write_runner_batch(config, live=live)
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    return {
        "created": proc.returncode == 0,
        "returncode": proc.returncode,
        "command": cmd_str,
        "stdout": proc.stdout.strip(),
        "stderr": proc.stderr.strip(),
    }


def remove_windows_schedule(task_name: str = "JobPilotAutopilot", print_only: bool = False) -> dict[str, Any]:
    """Remove (or preview removing) the JobPilot scheduled task from Windows Task Scheduler."""
    cmd = ["schtasks", "/Delete", "/TN", task_name, "/F"]
    if print_only:
        return {"removed": False, "command": " ".join(cmd)}
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    return {
        "removed": proc.returncode == 0,
        "returncode": proc.returncode,
        "stdout": proc.stdout.strip(),
        "stderr": proc.stderr.strip(),
    }
