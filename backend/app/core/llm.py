# backend/app/core/llm.py
"""
The one place that talks to an AI provider.
Set AI_PROVIDER in .env to "gemini" (has a free tier) or "anthropic".
"""
from functools import lru_cache
from typing import Dict, List, Optional

from app.core.config import settings


class AIError(Exception):
    """An AI request failed. The message is safe to show to the user."""
    status_code = 502


class AINotConfiguredError(AIError):
    status_code = 500


class AIRateLimitError(AIError):
    status_code = 429


class AIRefusedError(AIError):
    """The provider declined to answer or returned no text."""


def is_configured() -> bool:
    if settings.AI_PROVIDER == "gemini":
        return bool(settings.GEMINI_API_KEY)
    return bool(settings.ANTHROPIC_API_KEY)


async def generate(
    messages: List[Dict[str, str]], system: Optional[str] = None, max_tokens: int = 8192
) -> str:
    """
    Sends a conversation ({"role": "user" | "assistant", "content": str}) and
    returns the reply text. Raises AIError if there is no usable reply.
    """
    if not is_configured():
        raise AINotConfiguredError(
            f"No AI key configured. Add {settings.AI_PROVIDER.upper()}_API_KEY to backend/.env"
        )
    if settings.AI_PROVIDER == "gemini":
        text = await _generate_gemini(messages, system, max_tokens)
    else:
        text = await _generate_anthropic(messages, system, max_tokens)
    if not text:
        raise AIRefusedError("The AI could not answer that. Try rephrasing your question.")
    return text


def _raise_for_status(status: Optional[int], error: Exception):
    print(f"⚠️ AI request failed: {error}")
    if status == 429:
        raise AIRateLimitError(
            "The AI usage limit has been reached. Wait a minute and try again; "
            "if it keeps happening, the daily limit is used up."
        ) from error
    raise AIError("The AI request failed. See the backend log for details.") from error


@lru_cache(maxsize=1)
def _gemini_client():
    from google import genai
    from google.genai import types
    return genai.Client(
        api_key=settings.GEMINI_API_KEY,
        http_options=types.HttpOptions(
            timeout=120_000,  # milliseconds
            # The free tier is sometimes briefly overloaded
            retry_options=types.HttpRetryOptions(attempts=3, http_status_codes=[500, 503]),
        ),
    )


async def _generate_gemini(messages, system, max_tokens) -> str:
    import httpx
    from google.genai import errors, types
    try:
        response = await _gemini_client().aio.models.generate_content(
            model=settings.GEMINI_MODEL,
            contents=[
                types.Content(
                    role="model" if message["role"] == "assistant" else "user",
                    parts=[types.Part(text=message["content"])],
                )
                for message in messages
            ],
            config=types.GenerateContentConfig(
                system_instruction=system, max_output_tokens=max_tokens
            ),
        )
    except errors.APIError as e:
        _raise_for_status(e.code, e)
    except httpx.HTTPError as e:
        _raise_for_status(None, e)
    return (response.text or "").strip()


@lru_cache(maxsize=1)
def _anthropic_client():
    import anthropic
    return anthropic.AsyncAnthropic(api_key=settings.ANTHROPIC_API_KEY)


async def _generate_anthropic(messages, system, max_tokens) -> str:
    import anthropic
    try:
        response = await _anthropic_client().messages.create(
            model=settings.CLAUDE_MODEL,
            max_tokens=max_tokens,
            messages=messages,
            **({"system": system} if system else {}),
        )
    except anthropic.APIStatusError as e:
        _raise_for_status(e.status_code, e)
    except anthropic.APIError as e:
        _raise_for_status(None, e)
    if response.stop_reason == "refusal":
        return ""
    # A response can begin with thinking blocks, so select the text ones
    return "".join(block.text for block in response.content if block.type == "text").strip()
