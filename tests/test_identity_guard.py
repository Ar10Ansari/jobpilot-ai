"""Shipped example or unfilled identity values are never used as the user's own."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from unittest.mock import patch

import pytest
import yaml

import main as cli
from jobpilot.config import DEFAULT_PROJECT_ROOT, identity_problems, live_blockers, load_answers
from jobpilot.doctor import run_doctor
from jobpilot.forms import FormAnswerer, ManualRequiredError

EXAMPLES = DEFAULT_PROJECT_ROOT / "examples"
MINE = {"full_name": "Ravi Kumar", "email": "ravi@ravikumar.dev", "phone": "+91-98765-43210"}


def _workspace(tmp_path: Path, personal: dict | None = None, profile: dict | None = None) -> Path:
    (tmp_path / "data").mkdir(exist_ok=True)
    if personal is not None:
        (tmp_path / "data" / "answers.yaml").write_text(yaml.safe_dump({"personal": personal}), encoding="utf-8")
    if profile is not None:
        (tmp_path / "data" / "profile.json").write_text(json.dumps(profile), encoding="utf-8")
    cfg = tmp_path / "config.yaml"
    cfg.write_text(yaml.safe_dump({"storage": {"log_path": "data/run.log"}, "browser": {"cdp_url": "http://127.0.0.1:19222"}}), encoding="utf-8")
    return cfg


def test_unedited_answers_example_answers_no_personal_pay_or_legal_question() -> None:
    answerer = FormAnswerer(answers=load_answers(EXAMPLES / "answers.example.yaml"), profile={}, exclude_terms=[])
    for question in (
        "First name", "Email address", "Mobile number", "What is your expected CTC?", "What is your current CTC?",
        "What is your notice period?", "Do you require visa sponsorship?", "Are you willing to relocate?",
    ):
        with pytest.raises(ManualRequiredError):
            answerer.answer_question(question)


@pytest.mark.parametrize("command", [
    ["run", "--live"], ["autopilot", "--live"], ["daemon", "--live"], ["apply-manual", "--live"],
    ["apply-url", "https://www.naukri.com/job/1", "--live"], ["schedule-task", "--live"],
])
def test_every_live_command_refuses_the_unedited_examples(tmp_path: Path, capsys, command) -> None:
    cfg = _workspace(tmp_path)
    shutil.copy(EXAMPLES / "answers.example.yaml", tmp_path / "data" / "answers.yaml")
    shutil.copy(EXAMPLES / "profile.example.json", tmp_path / "data" / "profile.json")
    runners = ("run_pipeline", "run_autopilot", "run_daemon", "run_manual_queue", "run_single_job", "setup_windows_schedule")
    with patch.multiple(cli, **{name: _must_not_run for name in runners}):
        assert cli.main(["--config", str(cfg), *command]) == 1
    err = capsys.readouterr().err
    assert "Refusing --live" in err
    assert "personal.full_name" in err and "profile.json email" in err


def _must_not_run(*args, **kwargs):
    raise AssertionError("a live run started")


def test_live_runs_only_with_own_identity(tmp_path: Path) -> None:
    cfg = _workspace(tmp_path, personal={**MINE, "github_url": "FILL_ME", "last_name": ""})
    with patch.object(cli, "run_pipeline", return_value={}) as run:
        assert cli.main(["--config", str(cfg), "run", "--live"]) == 0
    assert run.call_args.kwargs["live"] is True


def test_missing_answers_refuses_live_but_not_a_dry_run(tmp_path: Path, capsys) -> None:
    cfg = _workspace(tmp_path)
    with patch.object(cli, "run_pipeline", return_value={}) as run:
        assert cli.main(["--config", str(cfg), "run", "--live"]) == 1
        run.assert_not_called()
        assert cli.main(["--config", str(cfg), "run"]) == 0
    assert "answers.yaml is missing" in capsys.readouterr().err


@pytest.mark.parametrize("personal, profile, expected", [
    ({**MINE, "email": "asha@example.com"}, None, "personal.email"),
    ({**MINE, "phone": "+91 90000 00000"}, None, "personal.phone"),
    ({**MINE, "first_name": "Asha"}, None, "personal.first_name"),
    ({**MINE, "linkedin_url": "https://linkedin.com/in/asha-verma-example"}, None, "personal.linkedin_url"),
    (MINE, {"name": "Asha Verma"}, "profile.json name"),
    (MINE, {"links": ["asha.example.com"]}, "profile.json links"),
])
def test_one_leftover_example_value_is_detected(tmp_path: Path, personal, profile, expected) -> None:
    _workspace(tmp_path, personal=personal, profile=profile)
    problems = identity_problems({"_project_root": str(tmp_path)})
    assert len(problems) == 1 and expected in problems[0]


def test_own_name_containing_an_example_word_is_accepted(tmp_path: Path) -> None:
    _workspace(tmp_path, personal={**MINE, "full_name": "Asha Rani Verma", "first_name": "Asha", "last_name": "Verma"})
    assert identity_problems({"_project_root": str(tmp_path)}) == []


def test_doctor_reports_missing_answers_and_example_identity(tmp_path: Path) -> None:
    _workspace(tmp_path, profile=json.loads((EXAMPLES / "profile.example.json").read_text(encoding="utf-8")))
    config = {"_project_root": str(tmp_path), "browser": {"cdp_url": "http://127.0.0.1:19222"}}
    report = run_doctor(config, check_browser_logins=False)
    status = {c["name"]: c["status"] for c in report["checks"]}
    assert status["data/answers.yaml"] == "MISSING"
    assert status["Identity values"] == "MISSING"
    assert report["healthy"] is False


@pytest.mark.parametrize("answers", ["", "availability: {notice_period: 30 days}\n"])
def test_answers_without_identity_refuse_live(tmp_path: Path, answers: str) -> None:
    _workspace(tmp_path)
    (tmp_path / "data" / "answers.yaml").write_text(answers, encoding="utf-8")
    problems = " ".join(live_blockers({"_project_root": str(tmp_path)}))
    assert all(f"no {key} is set" in problems for key in ("name", "email", "phone"))


def test_identity_may_come_from_the_profile_alone(tmp_path: Path) -> None:
    own = {"name": MINE["full_name"], "email": MINE["email"], "phone": MINE["phone"]}
    _workspace(tmp_path, personal={}, profile=own)
    assert live_blockers({"_project_root": str(tmp_path)}) == []


def test_example_employer_school_and_project_are_detected(tmp_path: Path) -> None:
    profile = json.loads((EXAMPLES / "profile.example.json").read_text(encoding="utf-8"))
    profile.update(name=MINE["full_name"], email=MINE["email"], phone=MINE["phone"], links=[])
    _workspace(tmp_path, personal=MINE, profile=profile)
    problems = " ".join(identity_problems({"_project_root": str(tmp_path)}))
    for label in ("experience company", "education institution", "projects name", "certifications"):
        assert label in problems


@pytest.mark.parametrize("command", [["profiles", "--yes"], ["profiles"], ["naukri-refresh"]])
def test_profile_editing_commands_refuse_the_example(tmp_path: Path, capsys, command) -> None:
    cfg = _workspace(tmp_path, profile=json.loads((EXAMPLES / "profile.example.json").read_text(encoding="utf-8")))
    with patch.multiple(cli, optimize_and_fill_profiles=_must_not_run, maybe_run_weekly_naukri_refresh=_must_not_run):
        assert cli.main(["--config", str(cfg), *command]) == 1
    assert f"Refusing {command[0]}" in capsys.readouterr().err


@pytest.mark.parametrize("flag", ["--audit-only", "--generate-only"])
def test_profile_commands_that_edit_nothing_are_not_gated(tmp_path: Path, flag: str) -> None:
    cfg = _workspace(tmp_path)
    with patch.object(cli, "optimize_and_fill_profiles", return_value={}) as run:
        assert cli.main(["--config", str(cfg), "profiles", flag]) == 0
    run.assert_called_once()


def test_setup_without_a_resume_says_what_to_do(tmp_path: Path, capsys) -> None:
    cfg = _workspace(tmp_path)
    assert cli.main(["--config", str(cfg), "setup"]) == 1
    assert "Put your resume there" in capsys.readouterr().err


def test_fill_me_answers_do_not_hide_profile_facts() -> None:
    answers = {"personal": {"phone": "FILL_ME"}, "education": {"graduation_year": "FILL_ME"}}
    profile = {"phone": "+91-98765-43210", "education": [{"degree": "B.Sc. Physics", "year": "2023"}]}
    answerer = FormAnswerer(answers=answers, profile=profile, exclude_terms=[])
    assert answerer._get_answer_value("personal", "phone_local") == "9876543210"
    assert answerer._get_answer_value("personal", "country_code") == "+91"
    assert answerer._get_answer_value("education", "graduated") == "Yes"
