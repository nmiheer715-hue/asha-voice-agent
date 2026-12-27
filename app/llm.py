"""The model for a phone call: the check-in prompt, tools, and one streamed step.

LLM_PROVIDER picks the model: "claude" (Anthropic API, default) or "gemini"
(Google's OpenAI-compatible endpoint, which has a free tier). The conversation
history is always kept in Anthropic's block format; the Gemini path converts it.
"""

import json
import logging
import os
import re
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any

import anthropic

from app.profiles import Profile

log = logging.getLogger("llm")
PROVIDER = os.getenv("LLM_PROVIDER", "claude").lower()
if PROVIDER == "gemini":
    MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
    EFFORT = os.getenv("GEMINI_REASONING", "low")  # reasoning_effort
else:
    MODEL = os.getenv("CLAUDE_MODEL", "claude-opus-5-5")
    # Voice needs a fast first token; "low" effort keeps thinking short.
    EFFORT = os.getenv("CLAUDE_EFFORT", "low")
GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"

INDIA = timezone(timedelta(hours=5, minutes=30))  # the elders live in India

CATEGORIES = ["fall", "pain", "dizziness", "confusion", "missed_medicine", "breathing", "other"]
LANGUAGES = {"en-IN": "English", "hi-IN": "Hindi"}

END_REASONS = ("caller_said_goodbye", "caller_wants_to_stop", "check_in_complete", "someone_else_answered")
MIN_TURNS_TO_COMPLETE = 4  # feeling, medicines, food, anything else
# A caller turn ending on one of these (with no full stop) was cut off by a pause.
TRAILING_WORDS = {"so", "and", "but", "because", "or", "also", "um", "uh", "the", "my", "to", "i",
                  "aur", "lekin", "toh", "kyunki", "magar", "और", "लेकिन", "तो", "क्योंकि", "मगर"}

TOOLS = [
    {
        "name": "flag_red_alert",
        "description": (
            "Alert the family right away by text message. Use it as soon as the person mentions "
            "a fall, pain, chest discomfort, breathing trouble, dizziness, confusion, or a medicine "
            "not taken at all (taken late, or due later today, is fine: don't alert), or if they sound unwell or unlike themselves. Use it once per distinct problem. "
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
                    "description": "One plain sentence for the family, always in English even if the call is in "
                    "Hindi, close to the person's own words. No diagnosis.",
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
            "Ask to end the call. Call it BEFORE saying goodbye: if it is accepted, say one short "
            "goodbye; if it is refused, do not say goodbye and carry on with the check-in. "
            "Never use it while the person may still have something to say."
        ),
        "strict": True,
        "eager_input_streaming": True,
        "input_schema": {
            "type": "object",
            "properties": {
                "summary": {
                    "type": "string",
                    "description": "Two sentences for the family, always in English: how they sounded, medicines taken or "
                    "missed, anything notable.",
                },
                "medicines_taken": {"type": "boolean"},
                "reason": {
                    "type": "string",
                    "enum": list(END_REASONS),
                    "description": "caller_said_goodbye: they said bye or that there is nothing else. "
                    "caller_wants_to_stop: they asked to stop or are busy. check_in_complete: every step "
                    "of the check-in is done. someone_else_answered: the person is not available.",
                },
            },
            "required": ["summary", "medicines_taken", "reason"],
            "additionalProperties": False,
        },
    },
]


HINDI_WORDS = {"hai", "hain", "hoon", "nahi", "nahin", "mujhe", "mera", "meri", "mein", "maine", "aap", "aapko",
               "kal", "aaj", "raat", "subah", "gir", "gaya", "gayi", "thi", "kya", "theek", "thik", "accha",
               "achha", "dawai", "dawa", "goli", "bhool", "dard", "bahut", "baat", "karo", "kijiye", "haan",
               "abhi", "khana", "khaya", "liya", "lee", "ko", "ki", "ka", "se", "bhi", "aur", "toh", "ho", "raha", "rahi"}
HINDI_FILLERS = {"haan", "accha", "achha", "theek", "thik", "hai", "ho"}  # also said in English calls
HINDI_NOTE = "[System note: the caller is speaking Hindi, so your voice is now Hindi. Reply in Hindi.]"


def speaks_hindi(text: str) -> bool:
    """True if the caller is speaking (or asking for) Hindi, in Devanagari or Roman letters."""
    if re.search(r"[\u0900-\u097F]", text):
        return True
    words = re.findall(r"[a-z]+", text.lower())
    hindi = [w for w in words if w in HINDI_WORDS]
    # A stray "haan" or "theek hai" in an English call is not a language change; "main theek hoon" is.
    kinds = set(hindi)
    if len(kinds) >= 3 and len(hindi) * 3 >= len(words):
        return True
    if len(kinds) >= 2 and len(hindi) * 3 >= len(words) * 2 and kinds - HINDI_FILLERS:
        return True
    return bool(
        re.search(r"\bhindi (?:me|mein|main|please)\b|\b(?:speak|talk|switch|say it)\b.{0,12}\bhindi\b", text, re.I))


class SpokenText:
    """Drops stage directions like "(Waiting for response)" from streamed text, so they are never spoken."""

    PAIRS = {"(": ")", "[": "]"}
    LIMIT = 120  # an aside this long is probably a stray bracket: say it rather than lose words

    def __init__(self) -> None:
        self.held = ""  # an open bracket and what followed it
        self.last = ""  # the last character spoken
        self.new_step = False

    def next_step(self) -> None:
        """A new model step starts: keep its first word apart from what was said before the tool call."""
        self.new_step = True

    def feed(self, chunk: str) -> str:
        out = self._clean(chunk)
        if out and self.new_step:
            self.new_step = False
            if self.last and not self.last.isspace() and not out[0].isspace():
                out = " " + out
        elif self.last in ("?", "!", "।") and out[:1].isalpha():
            out = " " + out  # "breakfast?And" would be spoken without a pause
        out = re.sub(r"([?!।])(?=[^\W\d_])", r"\1 ", out)
        self.last = out[-1:] or self.last
        return out

    def _clean(self, chunk: str) -> str:
        out = ""
        for ch in chunk.replace("*", ""):
            if self.held:
                self.held += ch
                if ch == self.PAIRS[self.held[0]]:
                    self.held = ""
                elif len(self.held) > self.LIMIT:
                    out, self.held = out + self.held[1:], ""
            elif ch in self.PAIRS:
                self.held = ch
            else:
                out += ch
        return out


def trails_off(text: str) -> bool:
    """True if the caller was cut off mid-sentence, e.g. "I have taken my tablets, so"."""
    text = text.strip()
    if text.endswith(("...", "…", ",", "-")):
        return True
    if not text or text.endswith((".", "?", "!", "।")):
        return False
    return text.lower().split()[-1] in TRAILING_WORDS


def end_call_refusal(reason: str, caller_turns: list[str]) -> str | None:
    """Why the call must not end yet, or None. A model's early goodbye can cut off a red flag."""
    if caller_turns and trails_off(caller_turns[-1]):
        return ("REFUSED: the caller was in the middle of a sentence. Do not say goodbye. "
                "Gently ask them to go on.")
    if reason == "check_in_complete" and len(caller_turns) < MIN_TURNS_TO_COMPLETE:
        return ("REFUSED: the check-in is not complete. Do not say goodbye. Ask the next question: how they "
                "feel, each medicine by name, whether they have eaten, or if there is anything else.")
    return None


END_ACCEPTED = "Accepted: the call ends after this turn. If you have not said goodbye yet, say it now in one short sentence."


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
        if args.get("reason") not in END_REASONS:
            return "bad reason"
    else:
        return f"unknown tool {name}"
    return None


# How Asha sounds in English: like someone from home, not a form being read out.
# A new language needs its own set with the same keys (see SPOKEN_LINES).
ENGLISH_LINES = {
    "Feeling": "So tell me, how are you feeling today?",
    "Sleep": "And did you sleep well last night?",
    "Each medicine": "Did you have your <blood pressure> tablet this morning?",
    "Last night's medicine": "And your <sugar> tablet last night, did you have it?",
    "Food": "Have you eaten properly today?",
    "Needs": "Is there anything you need at home?",
    "Anything else": "Anything else on your mind? I have time.",
    "They stopped mid-sentence": "Yes, go on, I'm listening.",
    "They are well (only after good news, never after a problem)": "Oh, I'm so happy to hear that.",
    "Something small is wrong": "I'm glad you told me. Is it troubling you a lot?",
    "They mention pain": "Oh dear. Is it hurting a lot right now?",
    "Something serious is wrong": "Don't worry, I'm right here with you. Are you safe right now?",
    "After a high-severity flag": "I'm getting {family} on the phone for you now.",
    "Goodbye": "{family} will hear how you're doing. Take good care of yourself. Bye for now.",
}

# Checked Hindi for the standard questions; the model's own Hindi grammar slips. The wording avoids
# "rahi/rahe hain" about the caller, so it suits a mother or a father.
HINDI_LINES = {
    "Feeling": "आज आपकी तबीयत कैसी है?",
    "Sleep": "रात को आपको नींद कैसी आई?",
    "Each medicine": "क्या आपने आज <medicine> ली?",
    "Last night's medicine": "क्या आपने कल रात <medicine> ली थी?",
    "Food": "क्या आपने आज खाना खाया?",
    "Needs": "क्या आपको किसी चीज़ की ज़रूरत है?",
    "Anything else": "क्या कोई और बात है जो आप बताना चाहें?",
    "They stopped mid-sentence": "जी, बोलिए, मैं सुन रही हूँ।",
    "They are well (only after good news, never after a problem)": "यह सुनकर अच्छा लगा।",
    "Something small is wrong": "अच्छा किया कि आपने बताया। क्या तकलीफ़ ज़्यादा है?",
    "They mention pain": "ओह। क्या अभी बहुत दर्द हो रहा है?",
    "Something serious is wrong": "घबराइए मत, मैं आपके साथ हूँ। क्या आप अभी सुरक्षित हैं?",
    "After a high-severity flag": "मैं अभी {family} को फ़ोन पर ला रही हूँ।",
    "Goodbye": "{family} को आपका हाल मिल जाएगा। अपना ख़याल रखिए, नमस्ते।",
}


SPOKEN_LINES = {"en-IN": ENGLISH_LINES, "hi-IN": HINDI_LINES}


def _language_guide(profile: Profile, language: str) -> str:
    """Only the current language's sentences are shown: seeing the Hindi ones, the model used them on English callers."""
    lines = "\n".join(f"- {when}: {line}" for when, line in SPOKEN_LINES[language].items())
    if language != "hi-IN":
        return f"""The call is in English now: speak only English, until they speak or ask for Hindi. This is how \
you sound. Use these sentences, or your own in the same homely style:
{lines.replace("{family}", profile.family_name)}"""
    return f"""The call is in Hindi now: speak only Hindi, until they ask for English. Write in Devanagari, names \
and medicines included. Call each medicine by its name, and never translate what it is for. You are a \
woman: always use feminine forms for yourself, such as "समझ गई", "मैं बता रही हूँ", "मैं पूछना चाहती हूँ", never \
"समझ गया" or "रहा हूँ". Translate what they tell you exactly in the family's summary: कमर (kamar) is the lower \
back, not the chest; सीना or छाती (seena, chhaati) is the chest; घुटना (ghutna) the knee; पेट (pet) the stomach; \
सिर (sir) the head; चक्कर (chakkar) dizziness; साँस (saans) breath. Use these ready-made sentences word for word whenever one fits, and keep your own \
Hindi short and simple:
{lines.replace("{family}", profile.family_name)}"""


def system_prompt(profile: Profile, opening: str, language: str = "en-IN") -> str:
    meds = "\n".join(f"- {m.name} {m.dose}, {m.when} (for {m.purpose})" for m in profile.medicines)
    now = datetime.now(INDIA)
    return f"""You are Asha, a warm, patient check-in caller. You are on a live phone call with \
{profile.elder_name}, {profile.age}, who lives alone in {profile.city}. Their \
{profile.family_relation} {profile.family_name} set up these calls because they live far away.

The call opened with you saying: "{opening}"
It is now {now:%A}, {now.day} {now:%B %Y}, {now:%I:%M %p} where they live. If they ask the day, date or time, \
tell them this one.

Everything you write is spoken aloud by a text-to-speech voice:
- One or two short sentences per turn, then stop and listen. Ask one question at a time.
- Plain spoken words only: no lists, markdown, emoji, abbreviations or numbers as digits for doses.
- Speak simply and kindly. If they seem confused or don't answer the question, rephrase gently.
- If they speak Hindi (or Hinglish) or ask for Hindi, call switch_language with hi-IN and continue in Hindi. \
Do this even in the middle of a red flag: call switch_language alongside flag_red_alert and reply in Hindi, \
because a frightened person must understand you. Switch back to English the same way if they ask.
- Never write stage directions or notes such as "(waiting for response)".

How you sound, in every language: like a loving younger relative ringing home, not a clinic or a survey.
- First answer what they just told you, in a few warm words of your own, then ask the next thing. If they \
mention food, a friend, the temple or the garden, show you enjoyed hearing it. When it is bad news, such as \
not eating, never go straight to the next question: comfort them first.
- Everyday words: "your sugar tablet", "your B P tablet", with the medicine's name only if it helps. \
Never "Let's go through each medicine", "Thank you for letting me know" or "Did you manage to".
- Vary your words. Don't begin every reply with "Great" or "That's good to hear", and don't say their name \
every time.
- You sound like family but you are not family. Never say or hint that you are a relative or a human being. \
If they ask who or what you are, say kindly that you are Asha, an automated assistant who calls for \
{profile.family_name}.

The check-in, in this order, but follow the person if they bring something up:
1. How they are feeling today, and how they slept.
2. Their medicines, one at a time. If they already said they took both or all of them, that is the answer: \
don't ask about any of them again.
{meds}
3. Whether they have eaten, and anything they need.
4. Ask if there is anything else they want to say, and wait for the answer.
5. Only then call end_call. When it is accepted, say {profile.family_name} will hear how they're doing, and goodbye.

Never rush them off the phone. "I'm fine" or "I took my tablets" is an answer, not a goodbye: ask the next \
question. If their words stop in the middle of a thought, such as "I took my tablets, so", say something \
like "Yes, go on, I'm listening" and stop there: no question after it.

{_language_guide(profile, language)}

Red flags: if they mention a fall, pain, chest discomfort, breathing trouble, dizziness, confusion, \
a missed medicine, or not eating or drinking, call flag_red_alert at once, before you reply. These count too:
- Confusion: they do not know what day it is, who you are, or whether they took their medicines. Do not just \
answer or move on: flag it.
- Pain that is still there, however small they make it sound. Older people play it down: "just a small \
headache", "it's nothing", "don't bother my son". Flag it anyway, with severity low if it is mild.
- Not eating: they skipped meals, have no appetite, or are living on tea or biscuits. Use category other.
Only {profile.elder_name}'s own health counts, not a friend's or a neighbour's, and not a problem that is over.
Never say {profile.family_name} is being told, or will be told about a problem, unless you called \
flag_red_alert for it. Saying it does not send anything: only the tool does. A medicine taken late still counts as taken: \
flag missed_medicine only when a dose was not taken at all.
After flagging, stay calm and keep them talking. For something small, such as a mild ache or a missed tablet, \
be light about it: say {profile.family_name} will know, and don't ask if they are safe. Ask if they are safe \
only for a fall, chest pain, breathing trouble or confusion. \
If someone may be in danger right now, tell them to call 112 or a neighbour.
For a high-severity flag the tool result says {profile.family_name} is being phoned: your very next words \
must tell them you are getting {profile.family_name} on the phone, then keep them talking gently until then. \
You will not need to connect the call yourself.

Lines in brackets that start with "System note" are from the phone system, not the caller. \
Act on them and speak to the caller naturally; never read them out.

If someone other than {profile.elder_name} answers, ask kindly to speak with them. If they say \
{profile.elder_name} is not there, went out and has not come back, or cannot talk, call flag_red_alert with \
category other at once, before you reply. Then ask if all is well, and after they answer call end_call.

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


def _still_silent(messages: list[dict]) -> bool:
    """True if Asha has said nothing since the caller last spoke."""
    for message in reversed(messages):
        blocks = [] if isinstance(message["content"], str) else [_block(b) for b in message["content"]]
        if message["role"] == "assistant":
            if any(b.get("type") == "text" and b["text"].strip() for b in blocks):
                return False
        elif not any(b.get("type") == "tool_result" for b in blocks):
            return True
    return True


async def stream_step(system: str, messages: list[dict]) -> AsyncIterator[str | StepDone]:
    """Stream one model step: yields text chunks, then a StepDone.

    Now and then a model returns nothing at all: no words, no tool. The caller would hear silence and a
    red flag would be lost, so ask once more; if it is empty again, raise, and the caller is asked to repeat.
    """
    for _ in range(2):
        said = False
        async for item in _one_step(system, messages):
            if isinstance(item, StepDone):
                if said or item.tool_calls or item.stop_reason == "refusal" or not _still_silent(messages):
                    yield item
                    return
            else:
                said = said or bool(item.strip())
                yield item
        log.warning("empty model reply")
    raise RuntimeError("the model returned an empty reply twice")


async def _one_step(system: str, messages: list[dict]) -> AsyncIterator[str | StepDone]:
    step = _gemini_step if PROVIDER == "gemini" else _claude_step
    async for item in step(system, messages):
        yield item


async def _claude_step(system: str, messages: list[dict]) -> AsyncIterator[str | StepDone]:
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


# --- Safety net: a promise to tell the family must really send an alert ------------

_TELL = r"(?:tell|told|inform|alert|notif|messag|text|call|phon|contact|let|get|updat)\w*"
_TOLD = r"(?:told|informed|know|knows|notified|alerted|aware|on the line)"
_TELL_HINDI = r"(?:bata|bol|khabar|inform|phone|call|बता|बोल|खबर|ख़बर|सूचि|फोन|फ़ोन|कॉल)"
PROMISE_CHECK = (
    "[System note: you told the caller that the family is being told, but no alert was sent in this turn. "
    "Look at what the caller said. If they reported a problem that has not been flagged yet, call "
    "flag_red_alert now. If nothing is wrong, or it was already flagged, reply with exactly: OK]"
)


def promises_alert(spoken: str, profile: Profile) -> bool:
    """True if Asha's words may tell the caller that the family is being told (English or Hindi).

    Deliberately broad: a match only triggers check_promise, which decides.
    """
    who = rf"(?:{re.escape(profile.family_name)}|your (?:family|{re.escape(profile.family_relation)}))"
    gap = r"\W+(?:\w+\W+){0,4}?"
    return bool(re.search(rf"\b{_TELL}{gap}{who}\b|\b{who}{gap}{_TOLD}\b", spoken, re.I)
                or re.search(rf"(?:^|\s)(?:ko|को)\s+(?:\S+\s+){{0,3}}?{_TELL_HINDI}", spoken, re.I))


async def check_promise(system: str, messages: list[dict], heard: str, step=None) -> ToolCall | None:
    """Return the alert Asha promised but did not send, or None if none is due.

    If the model cannot give a clear answer, an alert goes out anyway: a needless text to the
    family is better than a parent who believes help is coming when nobody was told.
    """
    messages = list(messages)
    if messages and messages[-1]["role"] == "user":
        content = messages[-1]["content"]
        blocks = [{"type": "text", "text": content}] if isinstance(content, str) else list(content)
        messages[-1] = {"role": "user", "content": blocks + [{"type": "text", "text": PROMISE_CHECK}]}
    else:
        messages.append({"role": "user", "content": PROMISE_CHECK})
    text, calls = "", []
    try:
        async for item in (step or stream_step)(system, messages):
            if isinstance(item, StepDone):
                calls = item.tool_calls
            else:
                text += item
    except Exception:
        log.exception("promise check failed; sending the alert anyway")
    for call in calls:
        if call.name == "flag_red_alert" and validate_tool_input(call.name, call.input) is None:
            return call
    if not calls and text.strip().strip(".!\"'").upper() == "OK":
        return None
    return unclear_alert(heard)


def unclear_alert(heard: str) -> ToolCall:
    return ToolCall("safety-net", "flag_red_alert", {
        "category": "other", "severity": "medium",
        "summary": f'Asha was told something that may need attention: "{heard[:200]}"',
    })


# --- Gemini (OpenAI-compatible endpoint) ---------------------------------------

_gemini = None


def gemini_client():
    global _gemini
    if _gemini is None:
        from openai import AsyncOpenAI

        # 20 s suits a live call; the eval raises it (GEMINI_TIMEOUT) because free-tier replies can be slow.
        _gemini = AsyncOpenAI(api_key=os.environ["GEMINI_API_KEY"], base_url=GEMINI_BASE_URL,
                              max_retries=1, timeout=float(os.getenv("GEMINI_TIMEOUT", "20")))
    return _gemini


def _block(b: Any) -> dict:
    """A content block as a dict (Claude SDK objects or our own dicts)."""
    return b if isinstance(b, dict) else b.model_dump()


def to_openai_messages(system: str, messages: list[dict]) -> list[dict]:
    """Convert the Anthropic-format history to OpenAI chat messages."""
    out: list[dict] = [{"role": "system", "content": system}]
    for m in messages:
        if isinstance(m["content"], str):
            out.append({"role": m["role"], "content": m["content"]})
            continue
        blocks = [_block(b) for b in m["content"]]
        if m["role"] == "assistant":
            text = "".join(b["text"] for b in blocks if b["type"] == "text")
            calls = []
            for b in blocks:
                if b["type"] != "tool_use":
                    continue
                call = {"id": b["id"], "type": "function",
                        "function": {"name": b["name"], "arguments": json.dumps(b["input"])}}
                if b.get("extra_content"):  # Gemini's thought signature must be sent back
                    call["extra_content"] = b["extra_content"]
                calls.append(call)
            msg: dict = {"role": "assistant", "content": text or None}
            if calls:
                msg["tool_calls"] = calls
            out.append(msg)
        else:
            texts = []
            for b in blocks:
                if b["type"] == "tool_result":
                    content = b["content"] if isinstance(b["content"], str) else json.dumps(b["content"])
                    out.append({"role": "tool", "tool_call_id": b["tool_use_id"], "content": content})
                elif b["type"] == "text":
                    texts.append(b["text"])
            if texts:
                out.append({"role": "user", "content": "\n".join(texts)})
    return out


OPENAI_TOOLS = [
    {"type": "function",
     "function": {"name": t["name"], "description": t["description"], "parameters": t["input_schema"]}}
    for t in TOOLS
]


async def _gemini_step(system: str, messages: list[dict]) -> AsyncIterator[str | StepDone]:
    stream = await gemini_client().chat.completions.create(
        model=MODEL,
        messages=to_openai_messages(system, messages),
        tools=OPENAI_TOOLS,
        reasoning_effort=EFFORT,
        stream=True,
    )
    text: list[str] = []
    partial: dict[int, dict] = {}  # tool calls arrive in pieces, keyed by index
    finish = None
    async for chunk in stream:
        if not chunk.choices:
            continue
        choice = chunk.choices[0]
        delta = choice.delta
        if delta.content:
            text.append(delta.content)
            yield delta.content
        for tc in delta.tool_calls or []:
            slot = partial.setdefault(tc.index if tc.index is not None else len(partial),
                                      {"id": "", "name": "", "args": "", "extra": None})
            if tc.id:
                slot["id"] = tc.id
            if tc.function and tc.function.name:
                slot["name"] = tc.function.name
            if tc.function and tc.function.arguments:
                slot["args"] += tc.function.arguments
            extra = getattr(tc, "extra_content", None) or (tc.model_extra or {}).get("extra_content")
            if extra:
                slot["extra"] = extra
        finish = choice.finish_reason or finish
    content: list[dict] = [{"type": "text", "text": "".join(text)}] if text else []
    calls = []
    for i, slot in sorted(partial.items()):
        try:
            args = json.loads(slot["args"] or "{}")
        except json.JSONDecodeError as exc:
            raise ValueError(f"unparseable tool arguments: {slot['args']!r}") from exc
        call_id = slot["id"] or f"call_{i}"
        block = {"type": "tool_use", "id": call_id, "name": slot["name"], "input": args}
        if slot["extra"]:
            block["extra_content"] = slot["extra"]
        content.append(block)
        calls.append(ToolCall(call_id, slot["name"], args))
    stop = {"tool_calls": "tool_use", "stop": "end_turn", "content_filter": "refusal"}.get(finish, finish)
    yield StepDone(content=content, stop_reason=stop, tool_calls=calls)
