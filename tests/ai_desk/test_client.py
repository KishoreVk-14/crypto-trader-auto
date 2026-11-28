"""
tests/ai_desk/test_client.py
Unit tests for GeminiDeskClient, including structured output parsing,
ThinkingConfig, Google Search grounding citation extraction, and error handling.
"""
from __future__ import annotations

import json
import unittest
from unittest.mock import MagicMock, patch

from src.ai_desk.client import GeminiDeskClient, AiDeskConfigError, AiDeskCallError
from src.ai_desk.schemas import ManfredPitch, EntryPlan


class TestGeminiDeskClient(unittest.TestCase):
    def test_missing_api_key_raises_config_error(self):
        with patch.dict("os.environ", {}, clear=True):
            client = GeminiDeskClient(api_key=None)
            with self.assertRaises(AiDeskConfigError):
                _ = client.client

    def test_generate_structured_success_with_thinking_and_citations(self):
        client = GeminiDeskClient(api_key="fake-test-key")

        # Mock response structure
        mock_response = MagicMock()
        mock_pitch = {
            "thesis": "Strong momentum breakout above 20-day high.",
            "technical_observations": ["Volume surging", "EMA50 crossing EMA200"],
            "entry_plan": {
                "entry": 100.0,
                "stop": 95.0,
                "target": 112.5,
                "risk_reward": 2.5,
                "horizon_bars": 24,
            },
            "confidence": 0.9,
            "pitch_verdict": "PITCH",
        }
        mock_response.text = json.dumps(mock_pitch)

        # Mock thought parts
        mock_thought_part = MagicMock()
        mock_thought_part.thought = True
        mock_thought_part.text = "Evaluating EMA alignment and volume profile..."
        mock_content_part = MagicMock()
        mock_content_part.thought = False
        mock_content_part.text = mock_response.text

        # Mock grounding metadata
        mock_chunk0 = MagicMock()
        mock_chunk0.web.title = "CryptoNews Global"
        mock_chunk0.web.uri = "https://cryptonews.example.com/eth-breakout"

        mock_support0 = MagicMock()
        mock_support0.segment.text = "Ethereum is breaking out above key resistance."
        mock_support0.grounding_chunk_indices = [0]

        mock_candidate = MagicMock()
        mock_candidate.content.parts = [mock_thought_part, mock_content_part]
        mock_candidate.grounding_metadata.grounding_chunks = [mock_chunk0]
        mock_candidate.grounding_metadata.grounding_supports = [mock_support0]

        mock_response.candidates = [mock_candidate]

        # Mock usage metadata
        mock_usage = MagicMock()
        mock_usage.prompt_token_count = 350
        mock_usage.candidates_token_count = 120
        mock_response.usage_metadata = mock_usage

        # Mock the underlying client.models.generate_content
        mock_genai_client = MagicMock()
        mock_genai_client.models.generate_content.return_value = mock_response
        client._client = mock_genai_client

        parsed, thinking, citations, t_in, t_out = client.generate_structured(
            model="gemini-3.5-flash-lite",
            contents="Evaluate signal",
            response_schema=ManfredPitch,
            system_instruction="Be rigorous",
            thinking_level="minimal",
            enable_search=True,
        )

        # Assertions
        self.assertIsInstance(parsed, ManfredPitch)
        self.assertEqual(parsed.confidence, 0.9)
        self.assertEqual(parsed.pitch_verdict, "PITCH")
        self.assertIn("Evaluating EMA", thinking)
        self.assertEqual(len(citations), 1)
        self.assertEqual(citations[0].title, "CryptoNews Global")
        self.assertEqual(citations[0].url, "https://cryptonews.example.com/eth-breakout")
        self.assertEqual(citations[0].snippet, "Ethereum is breaking out above key resistance.")
        self.assertEqual(t_in, 350)
        self.assertEqual(t_out, 120)

    def test_citation_fallback_when_supports_missing(self):
        client = GeminiDeskClient(api_key="fake-test-key")
        mock_response = MagicMock()
        mock_pitch = {
            "thesis": "Test thesis",
            "technical_observations": ["Obs"],
            "entry_plan": {"entry": 10.0, "stop": 9.0, "target": 12.0, "risk_reward": 2.0, "horizon_bars": 10},
            "confidence": 0.8,
            "pitch_verdict": "PITCH",
        }
        mock_response.text = json.dumps(mock_pitch)

        mock_chunk = MagicMock()
        mock_chunk.web.title = "Direct Web Source"
        mock_chunk.web.uri = "https://example.com/source"

        mock_candidate = MagicMock()
        mock_candidate.content.parts = []
        mock_candidate.grounding_metadata.grounding_chunks = [mock_chunk]
        mock_candidate.grounding_metadata.grounding_supports = []  # No supports

        mock_response.candidates = [mock_candidate]
        mock_response.usage_metadata = None

        mock_genai_client = MagicMock()
        mock_genai_client.models.generate_content.return_value = mock_response
        client._client = mock_genai_client

        _, _, citations, _, _ = client.generate_structured(
            model="gemini-4-hydrogen",
            contents="Check",
            response_schema=ManfredPitch,
        )
        self.assertEqual(len(citations), 1)
        self.assertEqual(citations[0].title, "Direct Web Source")
        self.assertEqual(citations[0].url, "https://example.com/source")
        self.assertEqual(citations[0].snippet, "")

    def test_api_call_error_wrapped(self):
        client = GeminiDeskClient(api_key="fake-test-key")
        mock_genai_client = MagicMock()
        mock_genai_client.models.generate_content.side_effect = Exception("Deadline Exceeded / 504")
        client._client = mock_genai_client

        with self.assertRaises(AiDeskCallError) as ctx:
            client.generate_structured(
                model="gemini-3.5-flash-lite",
                contents="Fail call",
                response_schema=ManfredPitch,
            )
        self.assertIn("Deadline Exceeded", str(ctx.exception))

    def test_schema_parse_failure_raises_call_error(self):
        client = GeminiDeskClient(api_key="fake-test-key")
        mock_response = MagicMock()
        mock_response.text = '{"malformed": "json missing required fields"}'
        mock_response.candidates = []
        mock_response.usage_metadata = None

        mock_genai_client = MagicMock()
        mock_genai_client.models.generate_content.return_value = mock_response
        client._client = mock_genai_client

        with self.assertRaises(AiDeskCallError) as ctx:
            client.generate_structured(
                model="gemini-3.5-flash-lite",
                contents="Parse test",
                response_schema=ManfredPitch,
            )
        self.assertIn("Structured output schema validation error", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
