"""Minimal OpenRouter LLM client with response parsing, timeouts and exponential backoff.

Usage:
    export OPENROUTER_API_KEY=sk-or-...
    python llm.py "Say hello"

    from llm import chat
    result = chat("Say hello", model="openai/gpt-4o-mini")
    print(result.content, result.usage)
"""

from __future__ import annotations

import json
import os
import random
import sys
import time
from dataclasses import dataclass, field
from typing import Any

import requests

# Use the OS certificate store (helps behind corporate TLS-inspecting proxies).
try:
    import truststore

    truststore.inject_into_ssl()
except ImportError:
    pass

def _load_dotenv(path: str = ".env") -> None:
    """Tiny .env loader (KEY=VALUE lines); real environment variables win."""
    for base in (os.getcwd(), os.path.dirname(os.path.abspath(__file__))):
        f = os.path.join(base, path)
        if os.path.isfile(f):
            for line in open(f, encoding="utf-8"):
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, v = line.split("=", 1)
                    os.environ.setdefault(k.strip(), v.strip().strip("\"'"))
            return


_load_dotenv()

PROMPT_LOG = os.environ.get(
    "LLM_PROMPT_LOG", os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs", "prompts.jsonl")
)


def _log_prompt(model: str, messages: list, params: dict) -> None:
    """Append every prompt sent to the LLM as one JSON line (never logs the API key)."""
    try:
        os.makedirs(os.path.dirname(PROMPT_LOG), exist_ok=True)
        entry = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "model": model,
            "params": {k: v for k, v in params.items() if k != "tools"},
            "messages": messages,
        }
        with open(PROMPT_LOG, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except OSError as e:  # logging must never break a request
        print(f"[llm] could not write prompt log: {e}", file=sys.stderr)


API_URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_MODEL = "openai/gpt-4o-mini"
DEFAULT_TIMEOUT = 30.0  # seconds, per attempt
DEFAULT_MAX_RETRIES = 5
BASE_DELAY = 1.0  # seconds
MAX_DELAY = 30.0  # seconds

# Statuses worth retrying: rate limit, request timeout, and transient server errors.
RETRYABLE_STATUS = {408, 409, 425, 429, 500, 502, 503, 504}


class LLMError(Exception):
    """Base error for this module."""


class LLMTimeoutError(LLMError):
    """All attempts timed out."""


class LLMAPIError(LLMError):
    """Non-retryable API error, or retries exhausted."""

    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


class LLMParseError(LLMError):
    """Response was received but could not be parsed."""


@dataclass
class LLMResponse:
    content: str
    model: str
    finish_reason: str | None = None
    usage: dict[str, int] = field(default_factory=dict)
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    message: dict[str, Any] = field(default_factory=dict)  # raw assistant message
    raw: dict[str, Any] = field(default_factory=dict)


def _parse_response(data: dict[str, Any]) -> LLMResponse:
    # OpenRouter can return HTTP 200 with an {"error": {...}} body.
    if "error" in data:
        err = data["error"]
        msg = err.get("message", err) if isinstance(err, dict) else err
        code = err.get("code") if isinstance(err, dict) else None
        raise LLMAPIError(f"API error: {msg}", status=code if isinstance(code, int) else None)

    try:
        choice = data["choices"][0]
        message = choice["message"]
        content = message.get("content")
    except (KeyError, IndexError, TypeError) as e:
        raise LLMParseError(f"Unexpected response shape: {e!r}; body={str(data)[:500]}") from e

    return LLMResponse(
        content=content or "",
        model=data.get("model", ""),
        finish_reason=choice.get("finish_reason"),
        usage=data.get("usage") or {},
        tool_calls=message.get("tool_calls") or [],
        message=message,
        raw=data,
    )


def _backoff_delay(attempt: int, retry_after: float | None = None, base: float = BASE_DELAY) -> float:
    """Exponential backoff with full jitter; honors Retry-After when given."""
    if retry_after is not None:
        return min(retry_after, MAX_DELAY)
    return random.uniform(0, min(MAX_DELAY, base * 2**attempt))


def chat(
    prompt: str | list[dict[str, str]],
    *,
    model: str = DEFAULT_MODEL,
    system: str | None = None,
    api_key: str | None = None,
    timeout: float = DEFAULT_TIMEOUT,
    max_retries: int = DEFAULT_MAX_RETRIES,
    base_delay: float = BASE_DELAY,
    url: str = API_URL,
    **params: Any,
) -> LLMResponse:
    """Send a chat completion request.

    `prompt` is a user string or a full messages list. Extra kwargs
    (temperature, max_tokens, ...) are passed through to the API.
    """
    api_key = api_key or os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise LLMError("No API key: set OPENROUTER_API_KEY or pass api_key=")

    if isinstance(prompt, str):
        messages = [{"role": "user", "content": prompt}]
    else:
        messages = list(prompt)
    if system:
        messages.insert(0, {"role": "system", "content": system})

    payload = {"model": model, "messages": messages, **params}
    _log_prompt(model, messages, params)
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}

    last_exc: Exception | None = None
    for attempt in range(max_retries + 1):
        retry_after: float | None = None
        try:
            resp = requests.post(url, json=payload, headers=headers, timeout=timeout)
        except requests.exceptions.SSLError as e:
            # Certificate problems won't fix themselves; don't retry.
            raise LLMError(
                f"TLS verification failed: {e}. Behind a corporate proxy? "
                "`pip install truststore` or set REQUESTS_CA_BUNDLE to your CA bundle."
            ) from e
        except (requests.Timeout, requests.ConnectionError) as e:
            last_exc = e
            print(f"[llm] attempt {attempt + 1} failed: {type(e).__name__}", file=sys.stderr)
        else:
            if resp.status_code in RETRYABLE_STATUS:
                ra = resp.headers.get("Retry-After")
                retry_after = float(ra) if ra and ra.replace(".", "", 1).isdigit() else None
                last_exc = LLMAPIError(f"HTTP {resp.status_code}: {resp.text[:300]}", resp.status_code)
                print(f"[llm] attempt {attempt + 1} got HTTP {resp.status_code}", file=sys.stderr)
            elif resp.status_code >= 400:
                raise LLMAPIError(f"HTTP {resp.status_code}: {resp.text[:500]}", resp.status_code)
            else:
                try:
                    data = resp.json()
                except ValueError as e:
                    raise LLMParseError(f"Non-JSON response: {resp.text[:300]}") from e
                try:
                    return _parse_response(data)
                except LLMAPIError as e:
                    if e.status not in RETRYABLE_STATUS:
                        raise
                    last_exc = e

        if attempt < max_retries:
            delay = _backoff_delay(attempt, retry_after, base_delay)
            print(f"[llm]   -> waiting {delay:.2f}s before retry {attempt + 2}/{max_retries + 1}", file=sys.stderr)
            time.sleep(delay)

    if isinstance(last_exc, (requests.Timeout,)):
        raise LLMTimeoutError(f"Timed out after {max_retries + 1} attempts (timeout={timeout}s)") from last_exc
    if isinstance(last_exc, LLMAPIError):
        raise last_exc
    raise LLMError(f"Failed after {max_retries + 1} attempts: {last_exc!r}") from last_exc


if __name__ == "__main__":
    text = " ".join(sys.argv[1:]) or "Say hello in one sentence."
    r = chat(text)
    print(r.content)
    print(f"\n[model={r.model} finish={r.finish_reason} usage={r.usage}]", file=sys.stderr)
