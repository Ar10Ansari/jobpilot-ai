"""Unit tests for GeminiClient resilience, model rotation, and error classification."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from jobpilot.gemini_client import DEFAULT_FALLBACK_MODELS, GeminiAPIError, GeminiClient


def test_default_fallback_models_include_healthy_25_flash() -> None:
    assert "gemini-3.5-flash-lite" in DEFAULT_FALLBACK_MODELS
    assert "gemini-2.5-flash" in DEFAULT_FALLBACK_MODELS


def test_gemini_client_rotates_to_fallback_model_on_503_and_504(monkeypatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "fake-key-for-unit-test")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

    with patch("jobpilot.gemini_client.genai.Client") as mock_client_cls, patch("jobpilot.gemini_client.time.sleep"):
        mock_inst = MagicMock()
        mock_client_cls.return_value = mock_inst
        mock_inst.models.generate_content.side_effect = [
            RuntimeError("503 UNAVAILABLE: overloaded"),
            RuntimeError("504 DEADLINE_EXCEEDED: timeout"),
            SimpleNamespace(parsed=None, text="Recovered via fallback model"),
        ]

        client = GeminiClient()
        out = client.generate_text("Say OK")
        assert out == "Recovered via fallback model"
        called_models = [call.kwargs["model"] for call in mock_inst.models.generate_content.call_args_list]
        assert called_models[0] == "gemini-3.5-flash-lite"
        assert called_models[-1] == "gemini-2.5-flash"
        assert client.model == "gemini-2.5-flash"


def test_gemini_client_fails_fast_on_400_client_error(monkeypatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "fake-key-for-unit-test")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

    with patch("jobpilot.gemini_client.genai.Client") as mock_client_cls:
        mock_inst = MagicMock()
        mock_client_cls.return_value = mock_inst
        mock_inst.models.generate_content.side_effect = RuntimeError("400 INVALID_ARGUMENT bad schema")

        client = GeminiClient()
        with pytest.raises(GeminiAPIError):
            client.generate_text("bad request")

        assert mock_inst.models.generate_content.call_count == 1
