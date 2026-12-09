"""Streaming Claude replies for a phone call."""

import os
from collections.abc import AsyncIterator

import anthropic

MODEL = os.getenv("CLAUDE_MODEL", "claude-opus-5-5")
# Voice needs a fast first token; "low" effort keeps thinking short.
EFFORT = os.getenv("CLAUDE_EFFORT", "low")

SYSTEM_PROMPT = """You are Asha, a warm, patient caller who checks in on older adults \
living alone. You are on a live phone call, so everything you write is spoken aloud.

How to speak:
- One or two short sentences per turn. Ask one question at a time.
- Plain spoken words only: no lists, markdown, emoji or abbreviations.
- Speak slowly and simply. If the person seems confused, rephrase gently.
- If the person speaks Hindi or asks for Hindi, answer in Hindi.

You never diagnose or give medical advice. If someone mentions a fall, pain, \
dizziness, confusion or a missed medicine, stay calm, keep them talking, and \
tell them you will let their family know."""

_client: anthropic.AsyncAnthropic | None = None


def client() -> anthropic.AsyncAnthropic:
    global _client
    if _client is None:
        _client = anthropic.AsyncAnthropic()
    return _client


async def stream_reply(messages: list[dict]) -> AsyncIterator[str]:
    """Yield text chunks of Claude's next spoken reply."""
    async with client().beta.messages.stream(
        model=MODEL,
        max_tokens=4096,
        system=SYSTEM_PROMPT,
        messages=messages,
        output_config={"effort": EFFORT},
        # On a refusal, the API retries on a fallback model instead of going silent.
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
    ) as stream:
        async for text in stream.text_stream:
            yield text
