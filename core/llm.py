"""LLM client with Gemini free tier primary, Groq fallback, caching, and JSON validation."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Any

import requests
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

GEMINI_URL = (
    "https://generativelanguage.googleapis.com/v1beta/models/"
    "{model}:generateContent"
)
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"

DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"
DEFAULT_GROQ_MODEL = "llama-3.3-70b-versatile"
DEFAULT_CACHE_DIR = Path("state/cache/llm")


class LLMError(RuntimeError):
    """Raised when all LLM providers fail or return invalid output."""


def extract_json(text: str) -> Any:
    """Parse JSON from raw LLM text, stripping optional markdown code fences."""
    cleaned = text.strip()
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", cleaned)
    if fence_match:
        cleaned = fence_match.group(1).strip()
    return json.loads(cleaned)


def _cache_key(prompt: str, json_mode: bool) -> str:
    payload = f"{int(json_mode)}:{prompt}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _ask_gemini(
    prompt: str,
    *,
    json_mode: bool,
    api_key: str,
    model: str = DEFAULT_GEMINI_MODEL,
) -> str:
    url = GEMINI_URL.format(model=model)
    body: dict[str, Any] = {
        "contents": [{"parts": [{"text": prompt}]}],
    }
    if json_mode:
        body["generationConfig"] = {"responseMimeType": "application/json"}

    resp = requests.post(
        url,
        params={"key": api_key},
        json=body,
        timeout=45,
    )
    resp.raise_for_status()
    data = resp.json()
    candidates = data.get("candidates", [])
    if not candidates:
        raise LLMError(f"Gemini returned no candidates: {data}")
    parts = candidates[0].get("content", {}).get("parts", [])
    text = "".join(part.get("text", "") for part in parts).strip()
    if not text:
        raise LLMError("Gemini returned empty text.")
    return text


def _ask_groq(
    prompt: str,
    *,
    json_mode: bool,
    api_key: str,
    model: str = DEFAULT_GROQ_MODEL,
) -> str:
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    body: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
    }
    if json_mode:
        body["response_format"] = {"type": "json_object"}

    resp = requests.post(GROQ_URL, headers=headers, json=body, timeout=45)
    resp.raise_for_status()
    data = resp.json()
    choices = data.get("choices", [])
    if not choices:
        raise LLMError(f"Groq returned no choices: {data}")
    text = choices[0].get("message", {}).get("content", "").strip()
    if not text:
        raise LLMError("Groq returned empty text.")
    return text


def ask(
    prompt: str,
    json_mode: bool = False,
    *,
    use_cache: bool = True,
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    max_retries: int = 3,
    backoff_base: float = 2.0,
) -> str | dict[str, Any] | list[Any]:
    """Query Gemini (primary) with Groq fallback, retries, and optional JSON validation."""
    cache_path = Path(cache_dir) / f"{_cache_key(prompt, json_mode)}.json"
    if use_cache and cache_path.exists():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            return cached["response"]
        except (json.JSONDecodeError, KeyError, OSError):
            pass

    gemini_key = os.getenv("GEMINI_API_KEY", "")
    groq_key = os.getenv("GROQ_API_KEY", "")
    providers: list[tuple[str, Any]] = []
    if gemini_key:
        providers.append(("gemini", lambda p: _ask_gemini(p, json_mode=json_mode, api_key=gemini_key)))
    if groq_key:
        providers.append(("groq", lambda p: _ask_groq(p, json_mode=json_mode, api_key=groq_key)))

    if not providers:
        raise LLMError("No LLM API keys configured (GEMINI_API_KEY or GROQ_API_KEY).")

    effective_prompt = (
        f"{prompt}\n\nReturn ONLY valid JSON with no extra commentary."
        if json_mode
        else prompt
    )

    errors: list[str] = []
    for idx, (name, caller) in enumerate(providers):
        for attempt in range(max_retries):
            try:
                raw = caller(effective_prompt)
                result: Any = extract_json(raw) if json_mode else raw
                if use_cache:
                    cache_path.parent.mkdir(parents=True, exist_ok=True)
                    cache_path.write_text(
                        json.dumps({"response": result}, ensure_ascii=False),
                        encoding="utf-8",
                    )
                return result
            except (requests.RequestException, json.JSONDecodeError, LLMError) as exc:
                errors.append(f"{name}[{attempt + 1}]: {exc}")
                if attempt < max_retries - 1:
                    time.sleep(backoff_base ** attempt)
        if idx < len(providers) - 1:
            logger.warning("LLM provider %s failed; falling back to next free provider.", name)

    raise LLMError("All LLM providers failed: " + " | ".join(errors))
