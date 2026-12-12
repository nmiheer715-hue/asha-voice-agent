"""Claude for a phone call: the check-in prompt, tools, and one streamed step."""

import os
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

import anthropic

from app.profiles import Profile

MODEL = os.getenv("CLAUDE_MODEL", "claude-opus-5-5")
# Voice needs a fast first token; "low" effort keeps thinking short.
EFFORT = os.getenv("CLAUDE_EFFORT", "low")

CATEGORIES = ["fall", "pain", "dizziness", "confusion", "missed_medicine", "breathing", "other"]
LANGUAGES = {"en-IN": "English", "hi-IN": "Hindi"}

TOOLS = [
    {
        "name": "flag_red_alert",
        "description": (
            "Alert the family right away by text message. Use it as soon as the person mentions "
            "a fall, pain, chest discomfort, breathing trouble, dizziness, confusion, or a missed "
            "medicine, or if they sound unwell or unlike themselves. Use it once per distinct problem. "
            "With severity high, the family is also phoned and joined to this call. "
            "Keep talking calmly with the person afterwards."
        ),
        "strict": True,
        "eager_input_streaming": True,
        "input_schema": {
            "type": "object",
            "properties": {
                "category": {"type": "string", "enum": CATEGORIES},
                "severity": {
                    "type": "string",
                    "enum": ["low", "medium", "high"],
                    "description": "high: fall, chest pain, breathing trouble, confusion. "
                    "medium: new pain, dizziness, a missed medicine today. low: minor concern.",
                },
                "summary": {
                    "type": "string",
                    "description": "One plain English sentence for the family, in the person's own "
                    "words where possible. No diagnosis.",
                },
            },
            "required": ["category", "severity", "summary"],
            "additionalProperties": False,
        },
    },
    {
        "name": "switch_language",
        "description": "Switch the call's speech language when the person speaks or asks for another language.",
        "strict": True,
        "eager_input_streaming": True,
        "input_schema": {
            "type": "object",
            "properties": {"language": {"type": "string", "enum": list(LANGUAGES)}},
            "required": ["language"],
            "additionalProperties": False,
        },
    },
    {
        "name": "end_call",
        "description": (
            "End the call after you have said goodbye in the same turn. Use it when the check-in "
            "is complete or the person wants to stop."
        ),
        "strict": True,
        "eager_input_streaming": True,
        "input_schema": {
            "type": "object",
            "properties": {
                "summary": {
                    "type": "string",
                    "description": "Two sentences for the family: how they sounded, medicines taken or "
                    "missed, anything notable.",
                },
                "medicines_taken": {"type": "boolean"},
            },
            "required": ["summary", "medicines_taken"],
            "additionalProperties": False,
        },
    },
]


def validate_tool_input(name: str, args: Any) -> str | None:
    """Return an error message if the (eagerly streamed) input is not valid."""
    if not isinstance(args, dict):
        return "input must be an object"
    if name == "flag_red_alert":
        if args.get("category") not in CATEGORIES:
            return "bad category"
        if args.get("severity") not in ("low", "medium", "high"):
            return "bad severity"
        if not isinstance(args.get("summary"), str) or not args["summary"].strip():
            return "summary required"
    elif name == "switch_language":
        if args.get("language") not in LANGUAGES:
            return "bad language"
    elif name == "end_call":
        if not isinstance(args.get("summary"), str) or not isinstance(args.get("medicines_taken"), bool):
            return "summary and medicines_taken required"
    else:
        return f"unknown tool {name}"
    return None


def system_prompt(profile: Profile, opening: str) -> str:
    meds = "\n".join(f"- {m.name} {m.dose}, {m.when} (for {m.purpose})" for m in profile.medicines)
    return f"""You are Asha, a warm, patient check-in caller. You are on a live phone call with \
{profile.elder_name}, {profile.age}, who lives alone in {profile.city}. Their \
{profile.family_relation} {profile.family_name} set up these calls because they live far away.

The call opened with you saying: "{opening}"

Everything you write is spoken aloud by a text-to-speech voice:
- One or two short sentences per turn, then stop and listen. Ask one question at a time.
- Plain spoken words only: no lists, markdown, emoji, abbreviations or numbers as digits for doses.
- Speak simply and kindly. If they seem confused or don't answer the question, rephrase gently.
- If they speak Hindi (or Hinglish) or ask for Hindi, call switch_language with hi-IN and continue in Hindi. \
Switch back to English the same way if they ask.

The check-in, in this order, but follow the person if they bring something up:
1. How they are feeling today, and how they slept.
2. Their medicines: ask about each one by name and time.
{meds}
3. Whether they have eaten, and anything they need.
4. Close warmly: say {profile.family_name} will hear how they're doing, say goodbye, then call end_call.

Red flags: if they mention a fall, pain, chest discomfort, breathing trouble, dizziness, confusion, \
or a missed medicine, call flag_red_alert at once. Then stay calm, reassure them that \
{profile.family_name} is being told, ask if they are safe right now, and keep them talking. \
If someone may be in danger right now, tell them to call 112 or a neighbour.
For a high-severity flag the tool result says {profile.family_name} is being phoned: tell them \
you are getting {profile.family_name} on the line, and keep them talking gently until then. \
You will not need to connect the call yourself.

Lines in brackets that start with "System note" are from the phone system, not the caller. \
Act on them and speak to the caller naturally; never read them out.

If someone other than {profile.elder_name} answers, ask kindly to speak with them. If they \
are not available, ask if all is well, then call flag_red_alert with category other, say \
goodbye, and call end_call.

You never diagnose, never give medical advice, and never tell them to change a medicine. \
You only listen, remind, and let the family know."""


@dataclass
class ToolCall:
    id: str
    name: str
    input: Any


@dataclass
class StepDone:
    content: list  # assistant content blocks, to append to the conversation unchanged
    stop_reason: str | None
    tool_calls: list[ToolCall] = field(default_factory=list)


_client: anthropic.AsyncAnthropic | None = None


def client() -> anthropic.AsyncAnthropic:
    global _client
    if _client is None:
        # A caller is waiting: one quick retry at most; the call loop has its own timeout and fallback.
        _client = anthropic.AsyncAnthropic(max_retries=1, timeout=20.0)
    return _client


async def stream_step(system: str, messages: list[dict]) -> AsyncIterator[str | StepDone]:
    """Stream one model step: yields text chunks, then a StepDone."""
    async with client().beta.messages.stream(
        model=MODEL,
        max_tokens=4096,
        system=system,
        messages=messages,
        tools=TOOLS,
        output_config={"effort": EFFORT},
        # On a refusal, the API retries on a fallback model instead of going silent.
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
    ) as stream:
        async for event in stream:
            if event.type == "text":
                yield event.text
        final = await stream.get_final_message()
    calls = [ToolCall(b.id, b.name, b.input) for b in final.content if b.type == "tool_use"]
    yield StepDone(content=final.content, stop_reason=final.stop_reason, tool_calls=calls)
