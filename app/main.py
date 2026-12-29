"""Twilio Conversation Relay server for Asha, the elder check-in agent.

Twilio calls POST /voice when a call connects; we answer with TwiML that opens
a Conversation Relay WebSocket to /ws. Twilio does speech-to-text and
text-to-speech; this server only exchanges text with Twilio and Claude, and
runs Claude's tools (family alert, language switch, end call).

Escalation: a high-severity red flag phones the family. When they pick up,
Asha tells the elder, ends the relay session, and Twilio's <Connect action>
moves the elder into a Conference that the family joins after a one-line brief.

No-answer: an outbound check-in that is not answered (or reaches voicemail) is
logged, retried, and after the last try the family gets a text.

Robustness: a filler line if Claude is slow, a retry line if a turn fails, and
"are you there?" nudges when the caller goes quiet; continued silence escalates.
"""

import asyncio
import hashlib
import hmac
import json
import logging
import os
import secrets
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from urllib.parse import quote
from xml.sax.saxutils import quoteattr

from dotenv import load_dotenv
from fastapi import FastAPI, Header, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import Response

load_dotenv()

_OUR_SETTINGS = ("TWILIO_", "GROQ_", "GEMINI_", "XAI_", "ANTHROPIC_", "CLAUDE_", "LLM_", "ADMIN_", "JUDGE_",
                 "PUBLIC_", "PROFILES_")


def _tidy_settings(env) -> None:
    """Drop stray spaces and line breaks: one pasted after the auth token made us refuse every Twilio request."""
    for name in list(env):
        if name.startswith(_OUR_SETTINGS) and env[name] != env[name].strip():
            env[name] = env[name].strip()


_tidy_settings(os.environ)

from app import alerts, judge, llm, profiles, telephony  # noqa: E402  (needs env loaded first)
from app.telephony import conference, say, twiml  # noqa: E402

log = logging.getLogger("relay")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")

PUBLIC_URL = (os.getenv("PUBLIC_URL") or os.getenv("RENDER_EXTERNAL_URL", "")).rstrip("/")  # e.g. https://abc.ngrok-free.app
LANGUAGE = os.getenv("CALL_LANGUAGE", "en-IN")
WELCOME = os.getenv(
    "WELCOME_GREETING",
    "Namaste! This is Asha, an automated check-in assistant calling for your family. "
    "How are you feeling today?",
)
WELCOME_INBOUND = os.getenv(
    "WELCOME_GREETING_INBOUND",
    "Namaste! This is Asha, your family's automated check-in assistant. "
    "How are you feeling today?",
)
FALLBACK_LINE = "Sorry, I'm having trouble hearing you right now. I'll call you back soon."
MAX_STEPS = 4  # model steps (text + tool calls) per caller turn
FILLER_SECONDS = float(os.getenv("FILLER_SECONDS", "2.5"))  # no first token by then: say a filler
LLM_TIMEOUT = float(os.getenv("LLM_TIMEOUT", "15"))  # per model step
MAX_FAILURES = 2  # failed turns in a row before Asha apologises and hangs up
SILENCE_SECONDS = float(os.getenv("SILENCE_SECONDS", "10"))  # after Asha stops speaking

# Asha is a woman, so her voice must be too: Twilio's default Indian voices are both men. These two are
# recordings of the same person (Anika, ElevenLabs), so Asha still sounds like herself after a language switch.
VOICES = {
    "en-IN": os.getenv("VOICE_EN", "oeUEGfIMWmFC6Tf7NvBR"),  # "Gentle Medical Support"
    "hi-IN": os.getenv("VOICE_HI", "RXe6OFmxoC0nlSWpuCDy"),  # "Soothing Customer Care Agent"
}
# "multi" hears Hindi and English alike. Listening for English only turned a Hindi caller's words into English ones.
HEARING = os.getenv("TRANSCRIPTION_LANGUAGE", "multi")
HINTS = os.getenv("STT_HINTS", "1") != "0"  # set to 0 if a provider ever rejects them
STT = 'transcriptionProvider="Deepgram" speechModel="nova-3-general"'

LINES = {
    "en-IN": {
        "filler": "One moment.",
        "retry": "Sorry, I missed that. Could you tell me once more?",
        "fallback": FALLBACK_LINE,
        "nudge1": "{elder}, are you there?",
        "nudge2": "{elder}, are you all right? Take your time, I'm still here.",
        "silent": "I'm letting {family} know. Don't worry, I'm staying right here with you.",
        "handoff": "{family} is on the line now. I'm connecting you.",
    },
    # Devanagari, so the Hindi voice pronounces it properly.
    "hi-IN": {
        "filler": "एक पल।",
        "retry": "माफ़ कीजिए, मैं समझ नहीं पाई। कृपया फिर से बताइए।",
        "fallback": "माफ़ कीजिए, अभी लाइन में दिक्कत है। मैं आपको थोड़ी देर में फिर फ़ोन करूँगी।",
        "nudge1": "{elder}, क्या आपको मेरी आवाज़ आ रही है?",
        "nudge2": "{elder}, क्या आप ठीक हैं? अगर थोड़ा समय चाहिए, तो बता दीजिए।",
        "silent": "मैं {family} को बता रही हूँ, और मैं लाइन पर आपके साथ हूँ।",
        "handoff": "{family} अब लाइन पर हैं। मैं आपको उनसे जोड़ रही हूँ।",
    },
}
CHECKIN_ATTEMPTS = int(os.getenv("CHECKIN_ATTEMPTS", "2"))
RETRY_SECONDS = float(os.getenv("RETRY_MINUTES", "10")) * 60
UNANSWERED = {"busy", "no-answer", "failed"}



@asynccontextmanager
async def lifespan(_app: FastAPI):
    for retry_id, phone, attempt, due in alerts.pending_retries():  # saved before a restart
        _spawn(_retry_later(retry_id, phone, attempt, due))
    _spawn(llm.warm_up("You are a phone assistant."))  # loads the model's library before the first call
    yield


app = FastAPI(lifespan=lifespan)
app.include_router(judge.router)

SESSIONS: dict[str, "CallSession"] = {}  # live relay sessions by call SID
_background: set[asyncio.Task] = set()


def _spawn(coro) -> asyncio.Task:
    """Run coro in the background, keeping a reference so it is not garbage-collected."""
    task = asyncio.create_task(coro)
    _background.add(task)
    task.add_done_callback(_background.discard)
    return task


def _xml(body: str) -> Response:
    return Response(content=twiml(body), media_type="application/xml")


@app.get("/health")
async def health() -> dict:
    return {"ok": True}


def _relay_token(call_sid: str) -> str:
    """A per-call pass for /ws, which Twilio repeats in its setup message.

    The socket is public and can text or phone people, so only calls whose signed
    /voice webhook we answered may use it. Empty when no auth token is set (tests).
    """
    key = os.getenv("TWILIO_AUTH_TOKEN", "")
    return hmac.new(key.encode(), f"relay:{call_sid}".encode(), hashlib.sha256).hexdigest() if key else ""


def _relay_allowed(setup: dict) -> bool:
    expected = _relay_token(str(setup.get("callSid", "")))
    given = str((setup.get("customParameters") or {}).get("token", ""))
    return not expected or hmac.compare_digest(given.encode(), expected.encode())


def _hints(profile: "profiles.Profile") -> str:
    """Names the speech recogniser should expect: it heard "Who is Ramesh?" as "Who is the miss?"."""
    if not HINTS:
        return ""
    names = [profile.family_name, profile.elder_name, "Asha", *(m.name for m in profile.medicines)]
    return ",".join(dict.fromkeys(n.replace(",", " ") for n in names if n))


def _relay_twiml(greeting: str, call_sid: str, profile: "profiles.Profile" = profiles.DEMO) -> str:
    hints = _hints(profile)
    ws_url = PUBLIC_URL.replace("https://", "wss://", 1) + "/ws"
    voices = {**VOICES, "multi": VOICES[LANGUAGE]} if HEARING == "multi" else VOICES
    languages = "".join(f'<Language code={quoteattr(code)} ttsProvider="ElevenLabs" voice={quoteattr(voice)} {STT} />'
                        for code, voice in voices.items())
    return (
        f"<Connect action={quoteattr(PUBLIC_URL + '/relay-done')}>"
        f"<ConversationRelay url={quoteattr(ws_url)} ttsLanguage={quoteattr(LANGUAGE)} "
        f"transcriptionLanguage={quoteattr(HEARING)} ttsProvider=\"ElevenLabs\" voice={quoteattr(VOICES[LANGUAGE])} "
        f"{STT} " + (f"hints={quoteattr(hints)} " if hints else "") +
        f"welcomeGreeting={quoteattr(greeting)} interruptible=\"any\">"
        f"{languages}<Parameter name=\"greeting\" value={quoteattr(greeting)} />"
        f"<Parameter name=\"token\" value={quoteattr(_relay_token(call_sid))} />"
        "</ConversationRelay></Connect>"
    )


async def _check_twilio_signature(request: Request) -> dict:
    """Reject requests not signed by Twilio (skipped if no auth token is set). Returns the form."""
    form = {k: str(v) for k, v in (await request.form()).items()}
    token = os.getenv("TWILIO_AUTH_TOKEN")
    if not token:
        return form
    from twilio.request_validator import RequestValidator

    url = PUBLIC_URL + request.url.path
    if request.url.query:
        url += "?" + request.url.query
    signature = request.headers.get("X-Twilio-Signature", "")
    if not RequestValidator(token).validate(url, form, signature):
        raise HTTPException(status_code=403, detail="bad Twilio signature")
    return form


@app.post("/voice")
async def voice(request: Request) -> Response:
    """Webhook for inbound helpline calls and for outbound check-ins we place."""
    form = await _check_twilio_signature(request)
    inbound = form.get("Direction", "inbound") == "inbound"
    call_sid = form.get("CallSid", "")
    profile = judge.TRIALS.get(call_sid) or profiles.find(form.get("From", ""), form.get("To", ""))
    return _xml(_relay_twiml(WELCOME_INBOUND if inbound else WELCOME, call_sid, profile))


@app.post("/relay-done")
async def relay_done(request: Request) -> Response:
    """<Connect action>: Twilio asks what to do once the relay session has ended."""
    form = await _check_twilio_signature(request)
    try:
        handoff = json.loads(form.get("HandoffData") or "{}")
    except ValueError:
        handoff = {}
    if handoff.get("reason") == "family-conference":
        return _xml(conference(_room(form.get("CallSid", ""))))
    if form.get("SessionStatus") == "failed":
        log.warning("relay failed for %s: %s", form.get("CallSid"), form.get("ErrorMessage"))
        return _xml(say(FALLBACK_LINE) + "<Hangup/>")
    return _xml("<Hangup/>")


# --- Outbound check-ins and the no-answer path --------------------------------

def _require_admin(token: str) -> None:
    admin = os.getenv("ADMIN_TOKEN", "")
    if not admin or not secrets.compare_digest(token, admin):
        raise HTTPException(status_code=401, detail="bad admin token")


async def start_checkin(to: str, attempt: int = 1, retry: bool = True) -> str:
    query = f"?to={quote(to)}" + ("" if retry else "&retry=false") + f"&attempt={attempt}"
    return await asyncio.to_thread(
        telephony.place_call,
        to,
        PUBLIC_URL + "/voice",
        timeout=30,
        status_callback=PUBLIC_URL + "/checkin/status" + query,
        # Async AMD: the elder hears Asha at once; voicemail is detected in parallel.
        machine_detection="DetectMessageEnd",
        async_amd="true",
        async_amd_status_callback=PUBLIC_URL + "/checkin/amd" + query,
    )


@app.post("/call")
async def call(to: str, retry: bool = True, x_admin_token: str = Header(default="")) -> dict:
    """Place an outbound check-in call (retry=false: one try only). Protected by ADMIN_TOKEN."""
    _require_admin(x_admin_token)
    return {"callSid": await start_checkin(to, retry=retry)}


_missed_sids: set[str] = set()


async def checkin_missed(to: str, call_sid: str, attempt: int, why: str, retry: bool = True) -> None:
    if call_sid in _missed_sids:
        return
    _missed_sids.add(call_sid)
    profile = profiles.find(to)
    alerts.record_event(call_sid, profile.log_key, "no_answer", f"Check-in attempt {attempt}: {why}.")
    log.info("check-in %s to %s missed (%s), attempt %d", call_sid, to, why, attempt)
    if retry and attempt < CHECKIN_ATTEMPTS:
        due = datetime.now(timezone.utc) + timedelta(seconds=RETRY_SECONDS)
        retry_id = alerts.add_retry(to, attempt + 1, due)
        _spawn(_retry_later(retry_id, to, attempt + 1, due))
    else:
        await alerts.not_reached(profile, attempt)


async def _retry_later(retry_id: int, to: str, attempt: int, due: datetime) -> None:
    await asyncio.sleep(max(0.0, (due - datetime.now(timezone.utc)).total_seconds()))
    alerts.remove_retry(retry_id)
    try:
        await start_checkin(to, attempt)
    except Exception:
        log.exception("retry call to %s failed", to)


@app.post("/checkin/status")
async def checkin_status(request: Request, to: str, attempt: int = 1, retry: bool = True) -> Response:
    form = await _check_twilio_signature(request)
    status = form.get("CallStatus", "")
    if status in UNANSWERED:
        await checkin_missed(to, form.get("CallSid", ""), attempt, status.replace("-", " "), retry)
    return Response(status_code=204)


@app.post("/checkin/amd")
async def checkin_amd(request: Request, to: str, attempt: int = 1, retry: bool = True) -> Response:
    form = await _check_twilio_signature(request)
    answered_by = form.get("AnsweredBy", "")
    if answered_by.startswith("machine") or answered_by == "fax":
        call_sid = form.get("CallSid", "")
        profile = profiles.find(to)
        message = (f"Namaste {profile.elder_name}, this is Asha, calling for {profile.family_name}. "
                   "I'll call again soon. Take care.")
        await asyncio.to_thread(telephony.update_call, call_sid, twiml(say(message) + "<Hangup/>"))
        await checkin_missed(to, call_sid, attempt, "voicemail", retry)
    return Response(status_code=204)


# --- Escalation: get the family on the line ----------------------------------

def _room(elder_call_sid: str) -> str:
    return f"asha-{elder_call_sid}"


@dataclass
class Escalation:
    profile: profiles.Profile
    summary: str
    state: str = "dialing"  # dialing | connected | unanswered | voicemail


ESCALATIONS: dict[str, Escalation] = {}  # by the elder's call SID


def _escalation(request: Request) -> tuple[str, Escalation | None]:
    elder = request.query_params.get("elder", "")
    return elder, ESCALATIONS.get(elder)


@app.post("/family/answer")
async def family_answer(request: Request) -> Response:
    """The family's phone was answered: brief them and join them to the elder."""
    form = await _check_twilio_signature(request)
    elder, esc = _escalation(request)
    if esc is None:
        return _xml(say("This is Asha. The call this was about has ended. Goodbye.") + "<Hangup/>")
    p = esc.profile
    answered_by = form.get("AnsweredBy", "human")
    if answered_by.startswith("machine") or answered_by == "fax":
        esc.state = "voicemail"
        _notify(elder, f"{p.family_name} did not pick up, so a voicemail and a text were left. Tell the "
                       "caller gently, and if they may be hurt, suggest calling 112 or a neighbour now.")
        return _xml(say(f"Hello {p.family_name}, this is Asha. {p.elder_name} needs you: {esc.summary} "
                        "Please call them now.") + "<Hangup/>")
    session = SESSIONS.get(elder)
    if session is None:
        return _xml(say(f"Hello {p.family_name}, this is Asha. {p.elder_name} said: {esc.summary} "
                        "Their call has just ended. Please call them now.") + "<Hangup/>")
    esc.state = "connected"
    _spawn(session.hand_off_to_family())
    return _xml(say(f"Hello {p.family_name}, this is Asha, on a call with {p.elder_name}. "
                    f"{esc.summary} Connecting you now.") + conference(_room(elder)))


@app.post("/family/status")
async def family_status(request: Request) -> Response:
    form = await _check_twilio_signature(request)
    elder, esc = _escalation(request)
    if esc and esc.state == "dialing" and form.get("CallStatus") in UNANSWERED | {"canceled"}:
        esc.state = "unanswered"
        _notify(elder, f"{esc.profile.family_name} did not answer the phone; the text message was still "
                       "sent. Tell the caller gently, and if they may be hurt, suggest calling 112 or a "
                       "neighbour now.")
    return Response(status_code=204)


def _notify(call_sid: str, note: str) -> None:
    session = SESSIONS.get(call_sid)
    if session:
        _spawn(session.system_note(note))


# --- The live call ------------------------------------------------------------

def _speech_seconds(text: str) -> float:
    """Rough time for TTS to finish speaking text (about 2.5 words per second)."""
    return 1.5 + len(text.split()) / 2.5


class CallSession:
    """State for one call: the conversation and the reply currently being spoken."""

    def __init__(self, ws: WebSocket):
        self.ws = ws
        self.call_sid = ""
        self.profile = profiles.DEMO
        self.language = LANGUAGE
        self.greeting = WELCOME
        self.system = llm.system_prompt(self.profile, self.greeting, self.language)
        # Twilio speaks the greeting itself; the first message to Claude is the caller's.
        self.messages: list[dict] = []
        self.reply_task: asyncio.Task | None = None
        self.end_task: asyncio.Task | None = None
        self.interrupt_note = ""
        self.reply_playing = False  # the last thing sent to the caller is the last reply in the history
        self.end_requested = False
        self.end_reason = ""
        self.caller_turns: list[str] = []  # what the caller said, without system notes
        self.flagged_turn = 0  # the caller turn in which the last alert was sent
        self.summary: tuple[str, bool, str] | None = None  # sent once, when the call really ends
        self.held: list[dict] = []  # alerts waiting for the text after the call
        self.texted = False  # a non-urgent alert already went out during this call
        self.handing_off = False  # once set, the call is moving to the family conference
        self.silence_task: asyncio.Task | None = None
        self.english_turns = 0  # English sentences in a row on a Hindi call
        self.nudges = 0  # "are you there?" lines since the caller last spoke
        self.failures = 0  # failed turns in a row
        self.pending_notes: list[str] = []  # things Claude should know with the next turn

    def setup(self, msg: dict) -> None:
        self.call_sid = msg.get("callSid", "")
        # Inbound: the elder is "from". Outbound (we dialled): the elder is "to".
        self.profile = judge.TRIALS.get(self.call_sid) or profiles.find(msg.get("from", ""), msg.get("to", ""))
        self.greeting = (msg.get("customParameters") or {}).get("greeting", WELCOME)
        self.system = llm.system_prompt(self.profile, self.greeting, self.language)
        SESSIONS[self.call_sid] = self
        log.info("call %s with %s", self.call_sid, self.profile.elder_name)

    async def send(self, payload: dict) -> None:
        await self.ws.send_text(json.dumps(payload))

    async def send_text(self, token: str, last: bool) -> None:
        await self.send({"type": "text", "token": token, "last": last})

    def line(self, name: str) -> str:
        p = self.profile
        return LINES.get(self.language, LINES["en-IN"])[name].format(elder=p.elder_name, family=p.family_name)

    def add_user_turn(self, text: str) -> None:
        notes = self.pending_notes + ([self.interrupt_note] if self.interrupt_note else [])
        if notes:
            text = "\n".join(notes + [text])
            self.pending_notes, self.interrupt_note = [], ""
        last = self.messages[-1] if self.messages else None
        if last and last["role"] == "user":
            # An interrupted reply, or a step that ended on tool results: extend that user turn.
            if isinstance(last["content"], str):
                last["content"] += "\n" + text
            else:
                last["content"].append({"type": "text", "text": text})
        else:
            self.messages.append({"role": "user", "content": text})

    async def call_family(self, summary: str) -> str:
        p = self.profile
        if self.call_sid in ESCALATIONS:
            return f"{p.family_name} is already being called."
        if not p.family_phone:
            return f"There is no phone number for {p.family_name}, so only the text was sent."
        if not p.family_call:
            return (f"This is a demo with only one phone, so {p.family_name} was texted, not phoned. "
                    f"Tell the caller {p.family_name} has been told.")
        ESCALATIONS[self.call_sid] = Escalation(p, summary)
        query = f"?elder={quote(self.call_sid)}"
        try:
            await asyncio.to_thread(
                telephony.place_call,
                p.family_phone,
                PUBLIC_URL + "/family/answer" + query,
                timeout=25,
                status_callback=PUBLIC_URL + "/family/status" + query,
                machine_detection="DetectMessageEnd",
                **({"time_limit": judge.CALL_SECONDS} if p.log_key.startswith("trial-") else {}),
            )
        except Exception:
            log.exception("family call failed")
            ESCALATIONS[self.call_sid].state = "unanswered"
            return f"Calling {p.family_name} failed; the text message was still sent."
        alerts.record_event(self.call_sid, p.log_key, "escalation", f"Phoned {p.family_name}: {summary}")
        return f"Phoning {p.family_name} now to join this call."

    async def run_tool(self, call: llm.ToolCall) -> tuple[str, bool]:
        """Run one tool call. Returns (result text, is_error)."""
        error = llm.validate_tool_input(call.name, call.input)
        if error:
            return json.dumps({"INVALID_INPUT": error}), True
        args = call.input
        if call.name == "flag_red_alert":
            args = llm.firm_severity(args)
            refusal = llm.flag_refusal(args, self.caller_turns)
            if refusal:
                return refusal, True
            self.flagged_turn = len(self.caller_turns)
            alert = {**args, "quote": llm.checked_quote(args.get("quote"), self.caller_turns)}
            body = alerts.log_red_flag(self.profile, self.call_sid, args["category"], args["severity"],
                                       args["summary"], alert["quote"])
            held = llm.can_wait(args, self.texted)
            if held:
                self.held.append(alert)
            else:
                self.texted = self.texted or args["severity"] != "high"
                _spawn(self.send_alert(alert, body))  # in the background: the caller is waiting for a reply
            status = llm.alert_status(args, self.profile, held)
            if args["severity"] == "high":
                status += " " + await self.call_family(args["summary"])
            return status, False
        if call.name == "switch_language":
            await self.set_language(args["language"])
            return f"Speech language is now {llm.LANGUAGES[self.language]}.", False
        if call.name == "end_call":
            refusal = llm.end_call_refusal(args["reason"], self.caller_turns)
            if refusal:
                return refusal, True
            quote = llm.checked_quote(args.get("quote"), self.caller_turns)
            self.summary = (args["summary"], args["medicines_taken"], quote)
            self.end_requested, self.end_reason = True, args["reason"]
            return llm.END_ACCEPTED, False
        return "unknown tool", True

    async def send_alert(self, alert: dict, body: str) -> None:
        if await alerts.send_alert(self.profile, body):
            return
        log.error("alert text failed twice; it goes in the text after the call")
        self.held.append(alert)
        if SESSIONS.get(self.call_sid) is not self:  # the call is over already
            self.flush_held()

    def flush_held(self) -> None:
        held, self.held = self.held, []
        if held:
            _spawn(alerts.text_held(self.profile, held))

    async def run_tools_and_commit(self, done: "llm.StepDone") -> None:
        results = []
        for call in done.tool_calls:
            text, is_error = await self.run_tool(call)
            log.info("tool %s(%s) -> %s", call.name, call.input, text)
            results.append({"type": "tool_result", "tool_use_id": call.id, "content": text, "is_error": is_error})
        # Commit the step only once its tools ran, so the history never has a dangling tool_use.
        self.messages.append({"role": "assistant", "content": done.content})
        self.messages.append({"role": "user", "content": results})

    async def reply(self) -> None:
        started = time.perf_counter()
        spoken: list[str] = []
        clean = llm.SpokenText()
        self.end_requested = False

        async def filler() -> None:
            await asyncio.sleep(FILLER_SECONDS)
            if not spoken:
                log.info("slow first token: filler")
                await self.send_text(self.line("filler") + " ", last=False)

        filler_task = asyncio.create_task(filler())
        try:
            for _ in range(MAX_STEPS):
                done = None
                clean.next_step()
                async with asyncio.timeout(LLM_TIMEOUT):
                    for attempt in range(2):
                        try:
                            async for item in llm.stream_step(self.system, self.messages):
                                if isinstance(item, llm.StepDone):
                                    done = item
                                    continue
                                item = clean.feed(item)
                                if not item:
                                    continue
                                if not spoken:
                                    filler_task.cancel()
                                    log.info("first token after %.0f ms", (time.perf_counter() - started) * 1000)
                                spoken.append(item)
                                await self.send_text(item, last=False)
                            break
                        except ValueError:
                            # Tool input JSON the SDK could not parse; re-issue the step once.
                            if attempt:
                                raise
                if done is None or done.stop_reason == "refusal":
                    raise RuntimeError(f"no usable reply (stop_reason={done and done.stop_reason})")
                if not done.tool_calls:
                    self.messages.append({"role": "assistant", "content": done.content})
                    self.reply_playing = True
                    break
                # Shielded: a barge-in must not leave an alert sent but missing from the history.
                await asyncio.shield(self.run_tools_and_commit(done))
                if self.end_requested:
                    line = llm.goodbye(self.language, self.end_reason, self.profile, "".join(spoken))
                    if line:
                        filler_task.cancel()
                        line = " " + line if spoken else line
                        spoken.append(line)
                        await self.send_text(line, last=False)
                        self.messages.append({"role": "assistant", "content": line.strip()})
                        self.reply_playing = True
                    break
            filler_task.cancel()
            log.info("asha: %s", "".join(spoken))
            self.failures = 0
            self.keep_promise("".join(spoken))
            await self.send_text("", last=True)
            if self.end_requested:
                self.end_task = asyncio.create_task(
                    self.end_after("".join(spoken), {"reason": "check-in complete"}))
            elif not self.handing_off:
                self.arm_silence("".join(spoken))
        except asyncio.CancelledError:
            filler_task.cancel()
            log.info("asha (interrupted): %s", "".join(spoken))
            self.keep_promise("".join(spoken))
            raise
        except Exception:
            filler_task.cancel()
            self.keep_promise("".join(spoken))
            log.exception("LLM reply failed")
            await self.turn_failed()

    def keep_promise(self, spoken: str) -> None:
        """If Asha said the family is being told but no alert went out this turn, check and send it."""
        if self.flagged_turn == len(self.caller_turns) or not llm.promises_alert(spoken, self.profile):
            return
        if self.caller_turns and llm.just_asking(self.caller_turns[-1]):
            return  # "I'm calling for Ramesh" in the answer is an introduction, not a promise
        messages = list(self.messages)
        if not messages or messages[-1]["role"] != "assistant":  # interrupted: not in the history yet
            messages.append({"role": "assistant", "content": spoken})
        # In the background: speaking over Asha, or hanging up, must not cancel an alert.
        _spawn(self._keep_promise(messages, len(self.caller_turns)))

    async def _keep_promise(self, messages: list[dict], turn: int) -> None:
        heard = self.caller_turns[-1] if self.caller_turns else ""
        try:
            async with asyncio.timeout(LLM_TIMEOUT):
                call = await llm.check_promise(self.system, messages, heard)
        except TimeoutError:
            call = llm.unclear_alert(heard)
        if call is None or self.flagged_turn >= turn:
            return
        log.warning("alert was promised but not sent; sending it now")
        status, _ = await self.run_tool(call)
        self.pending_notes.append(f"[System note: the family alert has now been sent. {status}]")

    async def turn_failed(self) -> None:
        """Claude failed or timed out: ask again, or after repeated failures apologise and hang up."""
        self.failures += 1
        if self.failures < MAX_FAILURES:
            line = self.line("retry")
            await self.send_text(line, last=True)
            self.arm_silence(line)
            return
        line = self.line("fallback")
        await self.send_text(line, last=True)
        alerts.record_event(self.call_sid, self.profile.log_key, "error", "Call ended: assistant unavailable.")
        _spawn(alerts.technical_problem(self.profile))
        self.end_task = asyncio.create_task(self.end_after(line, {"reason": "technical problem"}))

    def arm_silence(self, spoken: str) -> None:
        """Start the "are you there?" timer once Asha has finished speaking."""
        if self.silence_task and not self.silence_task.done():
            self.silence_task.cancel()
        self.silence_task = asyncio.create_task(self._silence(spoken))

    async def _silence(self, spoken: str) -> None:
        await asyncio.sleep(_speech_seconds(spoken) + SILENCE_SECONDS)
        if self.handing_off or self.end_requested:
            return
        self.nudges += 1
        if self.nudges <= 2:
            line = self.line(f"nudge{self.nudges}")
            self.reply_playing = False  # they heard the reply; only this line can be interrupted now
            self.pending_notes.append(f'[System note: the caller was silent, so you said: "{line}"]')
            await self.send_text(line, last=True)
            self.arm_silence(line)
            return
        # Still silent after two nudges: that is itself a red flag.
        summary = f"{self.profile.elder_name} stopped responding during the check-in call."
        status = await asyncio.shield(self._silent_escalation(summary))
        line = self.line("silent")
        self.reply_playing = False
        self.pending_notes.append(f"[System note: the caller stopped responding. {status} You said: \"{line}\"]")
        await self.send_text(line, last=True)

    async def _silent_escalation(self, summary: str) -> str:
        status = await alerts.red_flag(self.profile, self.call_sid, "other", "high", summary)
        return status + " " + await self.call_family(summary)

    async def system_note(self, note: str) -> None:
        """Tell Claude something the phone system learned (e.g. the family didn't answer)."""
        if self.handing_off:
            return
        if self.reply_task and not self.reply_task.done():
            try:
                await asyncio.shield(self.reply_task)  # let the current sentence finish
            except (asyncio.CancelledError, Exception):
                pass
        self.add_user_turn(f"[System note: {note}]")
        await self.start_reply()

    async def hand_off_to_family(self) -> None:
        """The family picked up: say so, then end the relay so Twilio moves the elder to the conference."""
        self.handing_off = True
        await self.cancel_tasks()
        line = self.line("handoff")
        await self.send_text(line, last=True)
        self.end_task = asyncio.create_task(self.end_after(line, {"reason": "family-conference"}))

    async def end_after(self, spoken: str, handoff: dict) -> None:
        await asyncio.sleep(_speech_seconds(spoken))
        self.deliver_summary()
        await self.send({"type": "end", "handoffData": json.dumps(handoff)})
        log.info("ended relay for %s: %s", self.call_sid, handoff["reason"])

    async def start_reply(self) -> None:
        await self.cancel_tasks()
        self.reply_task = asyncio.create_task(self.reply())

    async def cancel_tasks(self) -> None:
        tasks = [self.reply_task, self.silence_task]
        if not self.handing_off:
            tasks.append(self.end_task)
        for task in tasks:
            if task and not task.done():
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
        self.reply_task = self.silence_task = None
        if not self.handing_off:
            self.end_task = None

    async def follow_language(self, said: str) -> None:
        """Answer in the language the caller speaks; the model can forget to switch."""
        if self.language != "hi-IN" and llm.speaks_hindi(said):
            await self.set_language("hi-IN")
            self.pending_notes.append(llm.HINDI_NOTE)
        elif self.language == "hi-IN":
            # Two full English sentences in a row: one alone may be a Hindi speaker mixing languages.
            self.english_turns = self.english_turns + 1 if llm.speaks_english(said) else 0
            if self.english_turns == 2 or llm.asks_for_english(said):
                await self.set_language("en-IN")
                self.pending_notes.append(llm.ENGLISH_NOTE)

    async def set_language(self, code: str) -> None:
        self.language = code
        self.english_turns = 0
        self.system = llm.system_prompt(self.profile, self.greeting, code)
        # Hindi speech recognition also understands mixed-in English. "multi" turned some Hindi answers into
        # Spanish-looking nonsense, so it is only used until the caller speaks Hindi.
        hearing = HEARING if HEARING == "multi" and code == "en-IN" else code
        await self.send({"type": "language", "ttsLanguage": code, "transcriptionLanguage": hearing})

    def deliver_summary(self) -> None:
        """Log and text the summary once. Not at end_call: the caller may still speak up and carry on."""
        if self.summary is None:
            return
        (text, taken, quote), self.summary = self.summary, None
        alerts.record_summary(self.profile, self.call_sid, text, taken)
        _spawn(alerts.text_summary(self.profile, text, quote, self.held))
        self.held = []

    def close(self) -> None:
        self.deliver_summary()  # they hung up during the goodbye
        self.flush_held()  # they hung up before the end: no summary, but the alerts still go out
        if SESSIONS.get(self.call_sid) is self:
            del SESSIONS[self.call_sid]


@app.websocket("/ws")
async def relay(ws: WebSocket) -> None:
    await ws.accept()
    session = CallSession(ws)
    try:
        # Nothing runs until the first message proves this is a call we answered.
        first = json.loads(await asyncio.wait_for(ws.receive_text(), timeout=10))
        if first.get("type") != "setup" or not _relay_allowed(first):
            log.warning("refused a relay connection without a valid call token")
            await ws.close(code=1008)
            return
        session.setup(first)
        _spawn(llm.warm_up(session.system))  # the greeting is playing now
        while True:
            msg = json.loads(await ws.receive_text())
            kind = msg.get("type")
            if kind == "prompt":
                if not msg.get("last", True) or session.handing_off:
                    continue  # partial transcript, or the call is moving to the family
                log.info("caller (%s): %s", msg.get("lang"), msg.get("voicePrompt"))
                session.nudges = 0
                session.caller_turns.append(msg.get("voicePrompt", ""))
                await session.follow_language(msg.get("voicePrompt", ""))
                session.add_user_turn(msg.get("voicePrompt", ""))
                await session.start_reply()
            elif kind == "interrupt":
                await session.cancel_tasks()
                heard = msg.get("utteranceUntilInterrupt", "")
                session.interrupt_note = llm.cut_short(session.messages if session.reply_playing else [], heard)
                session.reply_playing = False
                log.info("interrupted after: %s", heard)
            elif kind == "dtmf":
                log.info("dtmf %s", msg.get("digit"))
            elif kind == "error":
                log.warning("relay error: %s", msg.get("description"))
    except WebSocketDisconnect:
        log.info("call ended")
    except asyncio.TimeoutError:
        log.warning("relay connection sent no setup message")
        await ws.close(code=1008)
    finally:
        await session.cancel_tasks()
        if session.end_task and not session.end_task.done():
            session.end_task.cancel()
        session.close()
