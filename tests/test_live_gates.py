"""CLI safety gates: live needs a prior dry run, and a schedule preview changes nothing."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest
import yaml

import main as cli
from jobpilot import scheduler
from jobpilot.tracker import JobTracker


def _workspace(tmp_path: Path) -> Path:
    (tmp_path / "data").mkdir()
    personal = {"full_name": "Ravi Kumar", "email": "ravi@ravikumar.dev", "phone": "+91-98765-43210"}
    (tmp_path / "data" / "answers.yaml").write_text(yaml.safe_dump({"personal": personal}), encoding="utf-8")
    (tmp_path / "data" / "resume.pdf").write_bytes(b"%PDF")
    cfg = tmp_path / "config.yaml"
    cfg.write_text(yaml.safe_dump({"storage": {"db_path": "data/jobpilot.db", "log_path": "data/run.log"}}), encoding="utf-8")
    return cfg


class _PastGate(Exception):
    pass


def _run_live(cfg: Path) -> int:
    # GeminiClient is the first thing built after the gate, so reaching it means the run was allowed.
    with patch("jobpilot.engine.GeminiClient", side_effect=_PastGate):
        return cli.main(["--config", str(cfg), "run", "--live", "--ignore-active-hours"])


def test_run_live_is_refused_until_a_dry_run_has_completed(tmp_path: Path, capsys) -> None:
    cfg = _workspace(tmp_path)
    assert _run_live(cfg) == 1
    assert "Refusing --live: First run must always be a dry run" in capsys.readouterr().err

    JobTracker(tmp_path / "data" / "jobpilot.db").record_run("dry_run", {})
    with pytest.raises(_PastGate):
        _run_live(cfg)


def _snapshot(root: Path) -> dict[str, bytes]:
    return {str(p.relative_to(root)): p.read_bytes() if p.is_file() else b"" for p in root.rglob("*")}


@pytest.mark.parametrize("flags", [["--live"], [], ["--remove"]])
def test_schedule_print_only_changes_nothing(tmp_path: Path, capsys, flags) -> None:
    cfg = _workspace(tmp_path)
    (tmp_path / "data" / "run_autopilot.bat").write_text("existing dry-run task", encoding="utf-8")
    before = _snapshot(tmp_path)
    with patch.object(scheduler.subprocess, "run", side_effect=AssertionError("schtasks was called")):
        assert cli.main(["--config", str(cfg), "schedule-task", "--print-only", *flags]) == 0
    assert _snapshot(tmp_path) == before
    assert "schtasks" in capsys.readouterr().out


def test_schedule_registration_writes_the_runner(tmp_path: Path) -> None:
    config = {"_project_root": str(tmp_path)}
    with patch.object(scheduler.subprocess, "run") as run:
        run.return_value.returncode = 0
        run.return_value.stdout = run.return_value.stderr = ""
        scheduler.setup_windows_schedule(config, live=True)
    assert "autopilot --live" in (tmp_path / "data" / "run_autopilot.bat").read_text(encoding="utf-8")
