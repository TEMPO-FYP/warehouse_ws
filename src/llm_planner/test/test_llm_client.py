"""Unit tests for multi-provider client selection and OpenRouter HTTP handling."""

import io
import json
import unittest
from unittest.mock import patch
import urllib.error

import llm_planner.config as planner_config
import llm_planner.llm_client as llm_client


class _FakeHTTPResponse:
    """Minimal context-managed response stub for urllib.request.urlopen."""

    def __init__(self, body_dict: dict) -> None:
        self._raw = json.dumps(body_dict).encode("utf-8")

    def read(self) -> bytes:
        return self._raw

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False


class TestLLMClientOpenRouter(unittest.TestCase):
    """Tests for OpenRouter provider configuration, dispatch, and fallbacks."""

    def test_get_default_model_selects_configured_provider_model(self):
        """Verify get_default_model maps gemini, groq, and openrouter cleanly."""
        self.assertEqual(
            planner_config.get_default_model("gemini"), planner_config.GEMINI_MODEL
        )
        self.assertEqual(
            planner_config.get_default_model("groq"), planner_config.GROQ_MODEL
        )
        self.assertEqual(
            planner_config.get_default_model("openrouter"),
            planner_config.OPENROUTER_MODEL,
        )

    def test_vertex_provider_uses_project_and_adc(self):
        """Vertex needs a project ID (no API key) and builds a Vertex AI client."""
        self.assertEqual(
            planner_config.get_default_model("vertex"), planner_config.VERTEX_MODEL
        )
        if llm_client.genai is None:
            self.skipTest("google-genai not installed")
        with patch.object(llm_client, "VERTEX_PROJECT", None):
            with self.assertRaises(ValueError):
                llm_client.get_client("vertex")
        with patch.object(llm_client, "VERTEX_PROJECT", "demo-project"):
            client = llm_client.get_client("vertex")
        self.assertTrue(getattr(client, "vertexai", False))

    def test_get_client_openrouter_requires_key_and_rejects_unknown(self):
        """Verify missing API key and unknown provider raise clear ValueErrors."""
        with patch.object(llm_client, "OPENROUTER_API_KEY", None):
            with self.assertRaises(ValueError):
                llm_client.get_client("openrouter")

        with self.assertRaises(ValueError) as ctx:
            llm_client.get_client("unknown_provider")
        self.assertIn("openrouter", str(ctx.exception))

        with patch.object(llm_client, "OPENROUTER_API_KEY", "test-or-key"):
            client = llm_client.get_client("openrouter")
            self.assertIsInstance(client, llm_client.OpenRouterClient)

    def test_call_llm_chat_openrouter_sends_chat_completion_and_strips_think(self):
        """Verify OpenRouter payload structure and <think> stripping before JSON."""
        captured = {}

        def fake_urlopen(req, timeout=0):
            captured["url"] = req.full_url
            captured["headers"] = {k.lower(): v for k, v in req.header_items()}
            captured["body"] = json.loads(req.data.decode("utf-8"))
            captured["timeout"] = timeout
            return _FakeHTTPResponse({
                "choices": [
                    {"message": {"content": "<think>plan</think>\n{\"ok\": true}"}}
                ]
            })

        client = llm_client.OpenRouterClient(
            api_key="or-secret",
            base_url="https://openrouter.ai/api/v1/",
            timeout_sec=42.0,
        )
        messages = [
            {"role": "system", "content": "Output JSON."},
            {"role": "user", "content": "Hello"},
        ]

        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            out = llm_client.call_llm_chat(
                client, messages, model="openrouter/free"
            )

        self.assertEqual(out, '{"ok": true}')
        self.assertEqual(
            captured["url"], "https://openrouter.ai/api/v1/chat/completions"
        )
        self.assertEqual(captured["headers"]["authorization"], "Bearer or-secret")
        self.assertEqual(captured["body"]["model"], "openrouter/free")
        self.assertEqual(captured["body"]["temperature"], 0)
        self.assertEqual(
            captured["body"]["response_format"], {"type": "json_object"}
        )

    def test_openrouter_retries_without_response_format_when_400_unsupported(self):
        """Verify HTTP 400 rejecting response_format retries without that field."""
        calls = []

        def fake_urlopen(req, timeout=0):
            payload = json.loads(req.data.decode("utf-8"))
            calls.append(payload)
            if len(calls) == 1:
                raise urllib.error.HTTPError(
                    req.full_url,
                    400,
                    "Bad Request",
                    {},
                    io.BytesIO(b'{"error":"response_format json_object unsupported"}'),
                )
            return _FakeHTTPResponse({
                "choices": [{"message": {"content": '{"status": "ok"}'}}]
            })

        client = llm_client.OpenRouterClient(api_key="or-secret")
        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            out = client.chat_completions(
                "openrouter/free", [{"role": "user", "content": "hi"}]
            )

        self.assertEqual(out, '{"status": "ok"}')
        self.assertEqual(len(calls), 2)
        self.assertIn("response_format", calls[0])
        self.assertNotIn("response_format", calls[1])


if __name__ == "__main__":
    unittest.main()
