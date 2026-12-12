"""
llm_client.py

Unified LLM API client wrapper supporting Google Gemini (API key or Vertex AI),
Groq, and OpenRouter.
Provides deterministic structured JSON generation.
"""

import json
import re
import time
from typing import Any, List, Optional
import urllib.error
import urllib.request

from llm_planner.config import (
    GEMINI_API_KEY,
    GEMINI_MODEL,
    GROQ_API_KEY,
    GROQ_MODEL,
    LLM_PROVIDER,
    OPENROUTER_API_KEY,
    OPENROUTER_BASE_URL,
    OPENROUTER_MODEL,
    VERTEX_LOCATION,
    VERTEX_MODEL,
    VERTEX_PROJECT,
)

try:
    from google import genai
    from google.genai import types
except ImportError:
    genai = None
    types = None

try:
    from groq import Groq
except ImportError:
    Groq = None


class OpenRouterClient:
    """Lightweight OpenAI-compatible HTTP client for OpenRouter chat completions."""

    _TRANSIENT_CODES = frozenset({429, 502, 503, 504})

    def __init__(
        self,
        api_key: Optional[str],
        base_url: str = OPENROUTER_BASE_URL,
        timeout_sec: float = 90.0,
    ) -> None:
        """Initialize client with API key and OpenRouter base URL."""
        if not api_key:
            raise ValueError(
                "OPENROUTER_API_KEY is not set. Add it to src/llm_planner/.env."
            )
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.timeout_sec = float(timeout_sec)

    @staticmethod
    def _extract_content(data: dict) -> str:
        """Extract assistant text from OpenAI-compatible chat completion JSON."""
        choices = data.get("choices") or []
        if not choices:
            raise RuntimeError(f"OpenRouter returned no choices: {data}")
        message = choices[0].get("message") or {}
        content = message.get("content")
        if isinstance(content, list):
            parts = [
                p.get("text", "") for p in content if isinstance(p, dict)
            ]
            text = "".join(parts)
        else:
            text = content or ""
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
        if not text:
            raise RuntimeError(f"OpenRouter returned empty content: {data}")
        return text

    def _post_chat(self, payload: dict) -> dict:
        url = f"{self.base_url}/chat/completions"
        body = json.dumps(payload).encode("utf-8")
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/tempo-warehouse",
            "X-Title": "TEMPO Warehouse Planner",
        }
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def chat_completions(self, model: str, messages: List[dict]) -> str:
        """Send chat completion request to OpenRouter and return text response."""
        payload: dict = {
            "model": model,
            "messages": messages,
            "temperature": 0,
            "response_format": {"type": "json_object"},
        }
        last_err: Optional[Exception] = None
        for attempt in range(3):
            try:
                return self._extract_content(self._post_chat(payload))
            except urllib.error.HTTPError as exc:
                err_body = ""
                try:
                    err_body = exc.read().decode("utf-8", errors="replace")
                except Exception:
                    pass
                # Some free upstream models reject response_format=json_object.
                if (
                    exc.code == 400
                    and "response_format" in payload
                    and (
                        "response_format" in err_body.lower()
                        or "json_object" in err_body.lower()
                    )
                ):
                    payload = {
                        k: v for k, v in payload.items() if k != "response_format"
                    }
                    continue
                last_err = RuntimeError(
                    f"OpenRouter HTTP {exc.code}: {err_body or exc.reason}"
                )
                if exc.code in self._TRANSIENT_CODES and attempt < 2:
                    time.sleep(1.5 * (attempt + 1))
                    continue
                raise last_err from exc
            except urllib.error.URLError as exc:
                last_err = RuntimeError(f"OpenRouter request failed: {exc.reason}")
                if attempt < 2:
                    time.sleep(1.5 * (attempt + 1))
                    continue
                raise last_err from exc
        raise last_err or RuntimeError("OpenRouter request failed.")


# Client initialization

def get_client(provider: Optional[str] = None) -> Any:
    """
    Returns an initialized LLM client for the chosen provider (defaults to LLM_PROVIDER).
    """
    selected_provider = (provider or LLM_PROVIDER).strip().lower()

    if selected_provider == "gemini":
        if genai is None:
            raise ImportError(
                "google-genai package is not installed. Run 'pip install google-genai'."
            )
        return genai.Client(api_key=GEMINI_API_KEY)
    elif selected_provider == "vertex":
        if genai is None:
            raise ImportError(
                "google-genai package is not installed. Run 'pip install google-genai'."
            )
        if not VERTEX_PROJECT:
            raise ValueError(
                "VERTEX_PROJECT is not set. Add your Google Cloud project ID to src/llm_planner/.env."
            )
        # Authenticates with Application Default Credentials (no API key).
        return genai.Client(vertexai=True, project=VERTEX_PROJECT, location=VERTEX_LOCATION)
    elif selected_provider == "groq":
        if Groq is None:
            raise ImportError("groq package is not installed. Run 'pip install groq'.")
        return Groq(api_key=GROQ_API_KEY)
    elif selected_provider == "openrouter":
        return OpenRouterClient(
            api_key=OPENROUTER_API_KEY,
            base_url=OPENROUTER_BASE_URL,
        )
    else:
        raise ValueError(
            f"Unsupported LLM_PROVIDER '{selected_provider}'. "
            "Must be 'gemini', 'vertex', 'groq', or 'openrouter'."
        )


# LLM call

def call_llm_chat(
    client: Any, messages: List[dict], model: Optional[str] = None
) -> str:
    """
    Sends a list of chat messages to the LLM and returns the response text.
    Deterministic (temperature=0) with JSON object output format.
    Supports google.genai.Client, OpenRouterClient, and Groq clients.
    """
    if isinstance(client, OpenRouterClient):
        selected_model = model or OPENROUTER_MODEL
        return client.chat_completions(selected_model, messages)

    # Check if Google GenAI client
    if genai is not None and isinstance(client, genai.Client):
        default = VERTEX_MODEL if getattr(client, "vertexai", False) else GEMINI_MODEL
        selected_model = model or default
        # Extract system prompt if present in messages
        system_instruction = None
        user_model_messages = []
        for m in messages:
            if m.get("role") == "system":
                system_instruction = m.get("content", "")
            else:
                user_model_messages.append(m)

        contents = [
            types.Content(
                role=("model" if m["role"] == "assistant" else "user"),
                parts=[types.Part.from_text(text=m["content"])],
            )
            for m in user_model_messages
        ]

        config = types.GenerateContentConfig(
            system_instruction=system_instruction,
            response_mime_type="application/json",
            temperature=0.0,
        )

        response = client.models.generate_content(
            model=selected_model,
            contents=contents,
            config=config,
        )
        return response.text

    # Groq client fallback
    selected_model = model or GROQ_MODEL
    completion = client.chat.completions.create(
        model=selected_model,
        messages=messages,
        temperature=0,
        response_format={"type": "json_object"},
    )
    return completion.choices[0].message.content


def call_llm(client: Any, system_prompt: str, user_prompt: str) -> str:
    """
    Sends a system + user prompt to the configured LLM and returns
    the raw response text.
    """
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user",   "content": user_prompt},
    ]
    return call_llm_chat(client, messages)
