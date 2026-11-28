"""
src/ai_desk/client.py
Gemini API client wrapper using google-genai and Pydantic structured outputs.
Includes support for ThinkingConfig, Google Search Grounding citations, and token usage tracking.
"""
from __future__ import annotations

import logging
import os
from typing import TypeVar, Type

from pydantic import BaseModel
from google import genai
from google.genai import types

from src.ai_desk.schemas import Citation

log = logging.getLogger("ai_desk.client")

T = TypeVar("T", bound=BaseModel)


class AiDeskError(Exception):
    """Base exception for AI Desk operations."""
    pass


class AiDeskConfigError(AiDeskError):
    """Raised when API key or configuration is missing."""
    pass


class AiDeskCallError(AiDeskError):
    """Raised when the Gemini API call fails."""
    pass


class GeminiDeskClient:
    """Wrapper around google-genai Client for structured trade desk operations."""

    def __init__(self, api_key: str | None = None):
        self.api_key = api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        self._client: genai.Client | None = None

    @property
    def client(self) -> genai.Client:
        if self._client is None:
            if not self.api_key:
                raise AiDeskConfigError(
                    "No Gemini API key found. Set GEMINI_API_KEY or GOOGLE_API_KEY environment variable."
                )
            self._client = genai.Client(api_key=self.api_key)
        return self._client

    def generate_structured(
        self,
        model: str,
        contents: list | str,
        response_schema: Type[T],
        system_instruction: str | None = None,
        thinking_level: str | types.ThinkingLevel | None = None,
        thinking_budget: int | None = None,
        enable_search: bool = False,
    ) -> tuple[T, str | None, list[Citation], int, int]:
        """
        Executes a structured Gemini API call.

        Returns:
            (parsed_schema_instance, thinking_text, citations, prompt_tokens, candidate_tokens)
        """
        cfg_kwargs: dict = {
            "response_mime_type": "application/json",
            "response_schema": response_schema,
        }

        if system_instruction:
            cfg_kwargs["system_instruction"] = system_instruction

        # Configure thinking parameters if specified
        thinking_cfg = None
        if thinking_level is not None or thinking_budget is not None:
            t_kwargs: dict = {"include_thoughts": True}
            if thinking_level is not None:
                if isinstance(thinking_level, str):
                    level_map = {
                        "minimal": types.ThinkingLevel.MINIMAL,
                        "low": types.ThinkingLevel.LOW,
                        "medium": types.ThinkingLevel.MEDIUM,
                        "high": types.ThinkingLevel.HIGH,
                    }
                    t_kwargs["thinking_level"] = level_map.get(
                        thinking_level.lower(), types.ThinkingLevel.THINKING_LEVEL_UNSPECIFIED
                    )
                else:
                    t_kwargs["thinking_level"] = thinking_level
            if thinking_budget is not None:
                t_kwargs["thinking_budget"] = thinking_budget
            thinking_cfg = types.ThinkingConfig(**t_kwargs)
            cfg_kwargs["thinking_config"] = thinking_cfg

        # Configure Google Search Grounding if requested
        if enable_search:
            cfg_kwargs["tools"] = [types.Tool(google_search=types.GoogleSearch())]

        config = types.GenerateContentConfig(**cfg_kwargs)

        try:
            response = self.client.models.generate_content(
                model=model,
                contents=contents,
                config=config,
            )
        except Exception as e:
            log.error("Gemini API call failed for model %s: %s", model, e)
            raise AiDeskCallError(f"Gemini API invocation failed: {e}") from e

        # Extract structured response
        raw_text = getattr(response, "text", "") or ""
        try:
            parsed = response_schema.model_validate_json(raw_text)
        except Exception as e:
            log.error("Failed to parse response JSON against schema %s: %s (Raw: %s)",
                      response_schema.__name__, e, raw_text[:200])
            raise AiDeskCallError(f"Structured output schema validation error: {e}") from e

        # Extract internal thinking text if returned
        thinking_text = None
        try:
            if hasattr(response, "candidates") and response.candidates:
                cand = response.candidates[0]
                if hasattr(cand, "content") and cand.content and hasattr(cand.content, "parts"):
                    thought_parts = [
                        p.text for p in cand.content.parts
                        if getattr(p, "thought", False) and getattr(p, "text", None)
                    ]
                    if thought_parts:
                        thinking_text = "\n\n".join(thought_parts)
        except Exception as e:
            log.debug("Thinking extraction skipped: %s", e)

        # Extract citations from grounding metadata if present
        citations: list[Citation] = []
        try:
            if hasattr(response, "candidates") and response.candidates:
                cand = response.candidates[0]
                meta = getattr(cand, "grounding_metadata", None)
                if meta:
                    chunks = getattr(meta, "grounding_chunks", []) or []
                    supports = getattr(meta, "grounding_supports", []) or []

                    # Map chunk index to web citation
                    chunk_map: dict[int, tuple[str, str]] = {}
                    for idx, chunk in enumerate(chunks):
                        web = getattr(chunk, "web", None)
                        if web:
                            title = getattr(web, "title", "") or "Web Source"
                            uri = getattr(web, "uri", "") or ""
                            chunk_map[idx] = (title, uri)

                    # Extract supports snippets linked to chunks
                    seen_urls = set()
                    for sup in supports:
                        seg = getattr(sup, "segment", None)
                        snippet = getattr(seg, "text", "") if seg else ""
                        indices = getattr(sup, "grounding_chunk_indices", []) or []
                        for ci in indices:
                            if ci in chunk_map:
                                title, uri = chunk_map[ci]
                                if uri and uri not in seen_urls:
                                    seen_urls.add(uri)
                                    citations.append(Citation(title=title, url=uri, snippet=snippet.strip()))

                    # If supports were empty but chunks exist, add chunks directly
                    if not citations:
                        for title, uri in chunk_map.values():
                            if uri and uri not in seen_urls:
                                seen_urls.add(uri)
                                citations.append(Citation(title=title, url=uri, snippet=""))
        except Exception as e:
            log.debug("Citation extraction skipped: %s", e)

        # Token usage
        prompt_tokens = 0
        candidate_tokens = 0
        usage = getattr(response, "usage_metadata", None)
        if usage:
            prompt_tokens = getattr(usage, "prompt_token_count", 0) or 0
            candidate_tokens = getattr(usage, "candidates_token_count", 0) or 0

        return parsed, thinking_text, citations, prompt_tokens, candidate_tokens
