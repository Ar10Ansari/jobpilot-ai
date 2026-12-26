"""Thin wrapper around the official google-genai SDK (v1beta) with exclude_terms enforcement."""

from __future__ import annotations

import json
import re
import time
from typing import Any, TypeVar

from google import genai
from google.genai import types
from pydantic import BaseModel

from jobpilot.config import get_exclude_terms, get_gemini_api_key, get_gemini_model, load_env
from jobpilot.logger import get_logger

T = TypeVar("T", bound=BaseModel)
logger = get_logger("gemini")

GEMINI_API_VERSION = "v1beta"
DEFAULT_FALLBACK_MODELS: list[str] = [
    "gemini-3.5-flash-lite",
    "gemini-2.5-flash",
    "gemini-flash-lite-latest",
    "gemini-3.1-flash-lite",
    "gemini-3-flash-preview",
]


class GeminiAPIError(RuntimeError):
    """Raised with clear diagnostics when a Gemini API call fails."""


class ExcludedTermError(ValueError):
    """Raised when generated text still contains an excluded term after retry and must be discarded."""

    def __init__(self, terms: list[str], context: str = "") -> None:
        self.terms = terms
        self.context = context
        super().__init__(f"Discarded generated output containing excluded term(s) {terms}: {context}")


def _flatten_strings(obj: Any) -> list[str]:
    if obj is None:
        return []
    if isinstance(obj, str):
        return [obj]
    if isinstance(obj, BaseModel):
        return _flatten_strings(obj.model_dump())
    if isinstance(obj, dict):
        out: list[str] = []
        for v in obj.values():
            out.extend(_flatten_strings(v))
        return out
    if isinstance(obj, (list, tuple, set)):
        out = []
        for item in obj:
            out.extend(_flatten_strings(item))
        return out
    return [str(obj)]


def find_excluded_terms(content: Any, exclude_terms: list[str]) -> list[str]:
    """Return any excluded terms found (case-insensitive) in a string, dict, or Pydantic model."""
    if not exclude_terms:
        return []
    combined = "\n".join(_flatten_strings(content))
    found: list[str] = []
    for term in exclude_terms:
        t = term.strip()
        if not t:
            continue
        pattern = rf"(?<![a-z0-9]){re.escape(t)}(?![a-z0-9])"
        if re.search(pattern, combined, flags=re.I) or t.lower() in combined.lower():
            found.append(t)
    return found


class GeminiClient:
    """Client for Gemini text and structured JSON generation."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        exclude_terms: list[str] | None = None,
    ) -> None:
        load_env()
        self.api_key = (api_key or get_gemini_api_key()).strip()
        self.model = (model or get_gemini_model()).strip()
        self.exclude_terms = exclude_terms if exclude_terms is not None else get_exclude_terms()
        self._client: genai.Client | None = None

    def _get_client(self) -> genai.Client:
        if not self.api_key:
            raise RuntimeError(
                "GEMINI_API_KEY is not set. Add GEMINI_API_KEY to your .env file before running Gemini tasks."
            )
        if self._client is None:
            self._client = genai.Client(
                api_key=self.api_key,
                http_options=types.HttpOptions(api_version=GEMINI_API_VERSION, timeout=25000),
            )
        return self._client

    def _format_api_error(self, exc: Exception) -> GeminiAPIError:
        detail = str(exc)
        hint = "Verify GEMINI_API_KEY and GEMINI_MODEL in .env, or check API quota/network."
        lower = detail.lower()
        if "api_key" in lower or "permission" in lower or "401" in lower or "403" in lower:
            hint = "Check that GEMINI_API_KEY in .env is valid and active."
        elif "404" in lower or "not found" in lower:
            hint = f"Model {self.model!r} may be unavailable; update GEMINI_MODEL in .env."
        elif "429" in lower or "quota" in lower or "resource_exhausted" in lower:
            hint = "Gemini API rate limit or quota exceeded; retry shortly or switch GEMINI_MODEL."
        return GeminiAPIError(
            f"Gemini API call failed (model={self.model}, api_version={GEMINI_API_VERSION}): {detail}. {hint}"
        )

    def _is_rotatable_error(self, exc: Exception) -> bool:
        msg = str(exc).lower()
        return any(
            tok in msg
            for tok in (
                "429",
                "resource_exhausted",
                "quota",
                "404",
                "not_found",
                "503",
                "unavailable",
                "504",
                "deadline_exceeded",
                "timed out",
                "timeout",
                "500",
                "502",
            )
        )

    def _call_with_retry_and_fallback(
        self,
        contents: str,
        config: types.GenerateContentConfig,
        call_kind: str,
    ) -> Any:
        client = self._get_client()
        candidates = [self.model] + [m for m in DEFAULT_FALLBACK_MODELS if m != self.model]
        primary_exc: Exception | None = None
        for model_name in candidates:
            last_exc: Exception | None = None
            for attempt in range(2):
                try:
                    resp = client.models.generate_content(
                        model=model_name,
                        contents=contents,
                        config=config,
                    )
                    if model_name != self.model:
                        logger.warning("Switched active Gemini model %s -> %s", self.model, model_name)
                        self.model = model_name
                    return resp
                except Exception as exc:
                    last_exc = exc
                    if primary_exc is None:
                        primary_exc = exc
                    msg = str(exc).lower()
                    if not self._is_rotatable_error(exc):
                        logger.error("Gemini %s call failed: %s", call_kind, exc)
                        raise self._format_api_error(exc) from exc
                    # Immediate rotation for timeouts, dead/404 models, or exhausted quota; retry once for transient 429/503.
                    immediate_rotate = any(
                        tok in msg for tok in ("quota", "404", "not_found", "504", "deadline_exceeded", "timed out", "timeout")
                    )
                    if immediate_rotate or attempt >= 1:
                        logger.warning(
                            "Gemini %s hit availability/timeout error on %s; trying fallback model...",
                            call_kind,
                            model_name,
                        )
                        break
                    logger.warning("Transient Gemini error on %s (%s); retrying once before fallback...", model_name, exc)
                    time.sleep(1.5)
                    continue
            if last_exc is not None and not self._is_rotatable_error(last_exc):
                raise self._format_api_error(last_exc) from last_exc
        assert primary_exc is not None
        logger.error("Gemini %s exhausted all fallback models: %s", call_kind, primary_exc)
        raise self._format_api_error(primary_exc) from primary_exc

    def _call_json_once(
        self,
        prompt: str,
        schema: type[T],
        system_instruction: str | None,
        temperature: float,
    ) -> T:
        config = types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=schema,
            system_instruction=system_instruction,
            temperature=temperature,
        )
        logger.debug("Calling Gemini JSON model=%s api=%s schema=%s", self.model, GEMINI_API_VERSION, schema.__name__)
        response = self._call_with_retry_and_fallback(prompt, config, f"JSON({schema.__name__})")

        if getattr(response, "parsed", None) is not None:
            parsed = response.parsed
            if isinstance(parsed, schema):
                return parsed
            return schema.model_validate(parsed)

        raw_text = (response.text or "").strip()
        if not raw_text:
            raise ValueError(f"Empty JSON response from Gemini model {self.model}")
        if raw_text.startswith("```"):
            raw_text = raw_text.strip("`")
            if raw_text.lower().startswith("json"):
                raw_text = raw_text[4:].strip()
        data = json.loads(raw_text)
        return schema.model_validate(data)

    def generate_json(
        self,
        prompt: str,
        schema: type[T],
        system_instruction: str | None = None,
        temperature: float = 0.1,
        exclude_terms: list[str] | None = None,
    ) -> T:
        """Generate structured JSON validated against a Pydantic model, enforcing exclude_terms."""
        terms = self.exclude_terms if exclude_terms is None else exclude_terms
        sys_inst = system_instruction or ""
        if terms:
            sys_inst = (
                f"{sys_inst}\nNEVER mention or reference any of these excluded terms: {', '.join(terms)}."
            ).strip()

        result = self._call_json_once(prompt, schema, sys_inst or None, temperature)
        hits = find_excluded_terms(result, terms)
        if not hits:
            return result

        logger.warning(
            "Excluded term(s) %s appeared in %s output; regenerating once without them.",
            hits,
            schema.__name__,
        )
        retry_prompt = (
            f"{prompt}\n\n"
            f"IMPORTANT CORRECTION: Your previous output mentioned excluded term(s) ({', '.join(hits)}). "
            "Regenerate completely WITHOUT mentioning or implying any of those terms."
        )
        retry_result = self._call_json_once(retry_prompt, schema, sys_inst or None, temperature)
        retry_hits = find_excluded_terms(retry_result, terms)
        if retry_hits:
            logger.error(
                "Excluded term(s) %s still appeared after retry in %s output; discarding output.",
                retry_hits,
                schema.__name__,
            )
            raise ExcludedTermError(retry_hits, context=schema.__name__)
        return retry_result

    def _call_text_once(
        self,
        prompt: str,
        system_instruction: str | None,
        temperature: float,
    ) -> str:
        config = types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=temperature,
        )
        logger.debug("Calling Gemini text model=%s api=%s", self.model, GEMINI_API_VERSION)
        response = self._call_with_retry_and_fallback(prompt, config, "text")
        return (response.text or "").strip()

    def generate_text(
        self,
        prompt: str,
        system_instruction: str | None = None,
        temperature: float = 0.2,
        exclude_terms: list[str] | None = None,
    ) -> str:
        """Generate plain text while enforcing exclude_terms (retry once, else discard)."""
        terms = self.exclude_terms if exclude_terms is None else exclude_terms
        sys_inst = system_instruction or ""
        if terms:
            sys_inst = (
                f"{sys_inst}\nNEVER mention or reference any of these excluded terms: {', '.join(terms)}."
            ).strip()

        text = self._call_text_once(prompt, sys_inst or None, temperature)
        hits = find_excluded_terms(text, terms)
        if not hits:
            return text

        logger.warning("Excluded term(s) %s appeared in generated text; regenerating once.", hits)
        retry_prompt = (
            f"{prompt}\n\n"
            f"IMPORTANT CORRECTION: Do NOT mention any of these excluded terms: {', '.join(hits)}."
        )
        retry_text = self._call_text_once(retry_prompt, sys_inst or None, temperature)
        retry_hits = find_excluded_terms(retry_text, terms)
        if retry_hits:
            logger.error("Excluded term(s) %s still appeared after retry; discarding text.", retry_hits)
            raise ExcludedTermError(retry_hits, context="generate_text")
        return retry_text


def call_json_checked(
    client: Any,
    prompt: str,
    schema: type[T],
    system_instruction: str | None = None,
    temperature: float = 0.1,
    exclude_terms: list[str] | None = None,
) -> T:
    """Call client.generate_json and enforce exclude_terms even for mocked/custom clients."""
    terms = get_exclude_terms() if exclude_terms is None else exclude_terms
    res = client.generate_json(
        prompt=prompt,
        schema=schema,
        system_instruction=system_instruction,
        temperature=temperature,
    )
    hits = find_excluded_terms(res, terms)
    if not hits:
        return res

    logger.warning("Excluded term(s) %s appeared in %s output; regenerating once.", hits, schema.__name__)
    retry_prompt = (
        f"{prompt}\n\n"
        f"IMPORTANT CORRECTION: Do NOT mention any of these excluded terms: {', '.join(hits)}."
    )
    retry_res = client.generate_json(
        prompt=retry_prompt,
        schema=schema,
        system_instruction=system_instruction,
        temperature=temperature,
    )
    retry_hits = find_excluded_terms(retry_res, terms)
    if retry_hits:
        logger.error("Excluded term(s) %s still appeared after retry; discarding output.", retry_hits)
        raise ExcludedTermError(retry_hits, context=schema.__name__)
    return retry_res
