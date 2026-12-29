"""enabled: false in config.yaml also keeps a profile from being read or filled."""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock

import pytest

from jobpilot import profile_optimizer as po

SITES = ("linkedin", "naukri", "wellfound", "indeed", "internshala")


@pytest.fixture
def seen(monkeypatch, tmp_path) -> dict[str, Any]:
    """Fake the browser, the adapters and the copy writer; record which sites were touched."""
    touched: dict[str, Any] = {"read": set(), "filled": set()}
    for cls, site in (("LinkedInAdapter", "linkedin"), ("NaukriAdapter", "naukri"), ("WellfoundAdapter", "wellfound"),
                      ("IndeedAdapter", "indeed"), ("InternshalaAdapter", "internshala")):
        adapter = MagicMock()
        adapter.read_profile.side_effect = lambda page, s=site: touched["read"].add(s) or {}
        adapter.fill_profile.side_effect = lambda *a, s=site, **k: (touched["filled"].add(s) or True, "ok")
        monkeypatch.setattr(po, cls, lambda a=adapter: a)
    session = MagicMock()
    monkeypatch.setattr(po, "ChromeCDPSession", session)
    touched["session"] = session
    monkeypatch.setattr(po, "load_profile", lambda path: {})
    monkeypatch.setattr(po, "load_answers", lambda *a: {})
    monkeypatch.setattr(po, "audit_and_generate_profile_copy", lambda **k: MagicMock())
    monkeypatch.setattr(po, "print_before_after_diff", lambda *a: None)
    monkeypatch.setattr(po, "print_profile_sections", lambda *a: None)
    return touched


def _config(tmp_path, off: tuple[str, ...]) -> dict[str, Any]:
    return {"_project_root": str(tmp_path), "platforms": {s: {"enabled": s not in off} for s in SITES}}


def test_named_platform_that_is_switched_off_is_not_read_or_filled(seen, tmp_path):
    res = po.optimize_and_fill_profiles(_config(tmp_path, ("indeed",)), auto_confirm=True, platforms=["indeed"])
    assert seen["read"] == set() and seen["filled"] == set()
    assert "enabled: false" in res["platforms"]["indeed"]["message"]


def test_default_run_leaves_switched_off_sites_alone(seen, tmp_path):
    off = ("linkedin", "naukri", "wellfound")
    po.optimize_and_fill_profiles(_config(tmp_path, off), auto_confirm=True)
    assert seen["read"] == {"indeed", "internshala"}
    assert seen["filled"] == {"indeed", "internshala"}


def test_periodic_sync_does_nothing_when_every_site_is_off(seen, tmp_path):
    res = po.maybe_run_periodic_profile_sync(_config(tmp_path, SITES), force=True)
    assert res["ran"] is False
    assert seen["read"] == set() and seen["filled"] == set()
    assert not seen["session"].called


def test_naukri_refresh_respects_the_switch(seen, tmp_path):
    res = po.maybe_run_weekly_naukri_refresh(_config(tmp_path, ("naukri",)), force=True)
    assert res["ran"] is False and "switched off" in res["reason"]
    assert not seen["session"].called
