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
"""

import asyncio
import json
import logging
import os
import secrets
import time
from dataclasses import dataclass
from urllib.parse import quote
from xml.sax.saxutils import quoteattr

from dotenv import load_dotenv
from fastapi import FastAPI, Header, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import Response

load_dotenv()

from app import alerts, llm, profiles, telephony  # noqa: E402  (needs env loaded first)
from app.telephony import conference, say, twiml  # noqa: E402

log = logging.getLogger("relay")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")

PUBLIC_URL = os.getenv("PUBLIC_URL", "").rstrip("/")  # e.g. https://abc.ngrok-free.app
LANGUAGE = os.getenv("CALL_LANGUAGE", "en-IN")
WELCOME = os.getenv(
    "WELCOME_GREETING",
    "Namaste! This is Asha, an automated check-in assistant calling for your family. "
    "This call may be recorded to help them. How are you feeling today?",
)
WELCOME_INBOUND = os.getenv(
    "WELCOME_GREETING_INBOUND",
    "Namaste! This is Asha, your family's automated check-in assistant. "
    "This call may be recorded to help them. How are you feeling today?",
)
FALLBACK_LINE = "Sorry, I'm having trouble hearing you right now. I'll call you back soon."
MAX_STEPS = 4  # model steps (text + tool calls) per caller turn
CHECKIN_ATTEMPTS = int(os.getenv("CHECKIN_ATTEMPTS", "2"))
RETRY_SECONDS = float(os.getenv("RETRY_MINUTES", "10")) * 60
UNANSWERED = {"busy", "no-answer", "failed"}

app = FastAPI()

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


def _relay_twiml(greeting: str) -> str:
    ws_url = PUBLIC_URL.replace("https://", "wss://", 1) + "/ws"
    languages = "".join(f"<Language code={quoteattr(code)} />" for code in llm.LANGUAGES)
    return (
        f"<Connect action={quoteattr(PUBLIC_URL + '/relay-done')}>"
        f"<ConversationRelay url={quoteattr(ws_url)} language={quoteattr(LANGUAGE)} "
        f"welcomeGreeting={quoteattr(greeting)} interruptible=\"any\">"
        f"{languages}<Parameter name=\"greeting\" value={quoteattr(greeting)} />"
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
    return _xml(_relay_twiml(WELCOME_INBOUND if inbound else WELCOME))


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


async def start_checkin(to: str, attempt: int = 1) -> str:
    query = f"?to={quote(to)}&attempt={attempt}"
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
async def call(to: str, x_admin_token: str = Header(default="")) -> dict:
    """Place an outbound check-in call. Protected by ADMIN_TOKEN."""
    _require_admin(x_admin_token)
    return {"callSid": await start_checkin(to)}


_missed_sids: set[str] = set()


async def checkin_missed(to: str, call_sid: str, attempt: int, why: str) -> None:
    if call_sid in _missed_sids:
        return
    _missed_sids.add(call_sid)
    profile = profiles.find(to)
    alerts.record_event(call_sid, profile.elder_name, "no_answer", f"Check-in attempt {attempt}: {why}.")
    log.info("check-in %s to %s missed (%s), attempt %d", call_sid, to, why, attempt)
    if attempt < CHECKIN_ATTEMPTS:
        _spawn(_retry_later(to, attempt + 1))
    else:
        await alerts.not_reached(profile, attempt)


async def _retry_later(to: str, attempt: int) -> None:
    await asyncio.sleep(RETRY_SECONDS)
    await start_checkin(to, attempt)


@app.post("/checkin/status")
async def checkin_status(request: Request, to: str, attempt: int = 1) -> Response:
    form = await _check_twilio_signature(request)
    status = form.get("CallStatus", "")
    if status in UNANSWERED:
        await checkin_missed(to, form.get("CallSid", ""), attempt, status.replace("-", " "))
    return Response(status_code=204)


@app.post("/checkin/amd")
async def checkin_amd(request: Request, to: str, attempt: int = 1) -> Response:
    form = await _check_twilio_signature(request)
    answered_by = form.get("AnsweredBy", "")
    if answered_by.startswith("machine") or answered_by == "fax":
        call_sid = form.get("CallSid", "")
        profile = profiles.find(to)
        message = (f"Namaste {profile.elder_name}, this is Asha, calling for {profile.family_name}. "
                   "I'll call again soon. Take care.")
        await asyncio.to_thread(telephony.update_call, call_sid, twiml(say(message) + "<Hangup/>"))
        await checkin_missed(to, call_sid, attempt, "voicemail")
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
        self.system = llm.system_prompt(self.profile, WELCOME)
        # Twilio speaks the greeting itself; the first message to Claude is the caller's.
        self.messages: list[dict] = []
        self.reply_task: asyncio.Task | None = None
        self.end_task: asyncio.Task | None = None
        self.interrupt_note = ""
        self.end_requested = False
        self.handing_off = False  # once set, the call is moving to the family conference

    def setup(self, msg: dict) -> None:
        self.call_sid = msg.get("callSid", "")
        # Inbound: the elder is "from". Outbound (we dialled): the elder is "to".
        self.profile = profiles.find(msg.get("from", ""), msg.get("to", ""))
        greeting = (msg.get("customParameters") or {}).get("greeting", WELCOME)
        self.system = llm.system_prompt(self.profile, greeting)
        SESSIONS[self.call_sid] = self
        log.info("call %s with %s", self.call_sid, self.profile.elder_name)

    async def send(self, payload: dict) -> None:
        await self.ws.send_text(json.dumps(payload))

    async def send_text(self, token: str, last: bool) -> None:
        await self.send({"type": "text", "token": token, "last": last})

    def add_user_turn(self, text: str) -> None:
        if self.interrupt_note:
            text = f"{self.interrupt_note}\n{text}"
            self.interrupt_note = ""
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
            )
        except Exception:
            log.exception("family call failed")
            ESCALATIONS[self.call_sid].state = "unanswered"
            return f"Calling {p.family_name} failed; the text message was still sent."
        alerts.record_event(self.call_sid, p.elder_name, "escalation", f"Phoned {p.family_name}: {summary}")
        return f"Phoning {p.family_name} now to join this call."

    async def run_tool(self, call: llm.ToolCall) -> tuple[str, bool]:
        """Run one tool call. Returns (result text, is_error)."""
        error = llm.validate_tool_input(call.name, call.input)
        if error:
            return json.dumps({"INVALID_INPUT": error}), True
        args = call.input
        if call.name == "flag_red_alert":
            status = await alerts.red_flag(
                self.profile, self.call_sid, args["category"], args["severity"], args["summary"]
            )
            if args["severity"] == "high":
                status += " " + await self.call_family(args["summary"])
            return status, False
        if call.name == "switch_language":
            self.language = args["language"]
            await self.send({"type": "language", "ttsLanguage": self.language,
                             "transcriptionLanguage": self.language})
            return f"Speech language is now {llm.LANGUAGES[self.language]}.", False
        if call.name == "end_call":
            alerts.record_summary(self.profile, self.call_sid, args["summary"], args["medicines_taken"])
            _spawn(alerts.text_summary(self.profile, args["summary"]))
            self.end_requested = True
            return "The call will end after your goodbye is spoken.", False
        return "unknown tool", True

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
        first = True
        spoken: list[str] = []
        self.end_requested = False
        try:
            for _ in range(MAX_STEPS):
                done = None
                for attempt in range(2):
                    try:
                        async for item in llm.stream_step(self.system, self.messages):
                            if isinstance(item, llm.StepDone):
                                done = item
                                continue
                            if first:
                                log.info("first token after %.0f ms", (time.perf_counter() - started) * 1000)
                                first = False
                            spoken.append(item)
                            await self.send_text(item, last=False)
                        break
                    except ValueError:
                        # Tool input JSON the SDK could not parse; re-issue the step once.
                        if attempt:
                            raise
                if done is None or done.stop_reason == "refusal":
                    await self.send_text(FALLBACK_LINE, last=True)
                    return
                if not done.tool_calls:
                    self.messages.append({"role": "assistant", "content": done.content})
                    break
                # Shielded: a barge-in must not leave an alert sent but missing from the history.
                await asyncio.shield(self.run_tools_and_commit(done))
            await self.send_text("", last=True)
            if self.end_requested:
                self.end_task = asyncio.create_task(
                    self.end_after("".join(spoken), {"reason": "check-in complete"}))
        except asyncio.CancelledError:
            raise
        except Exception:
            log.exception("LLM reply failed")
            await self.send_text(FALLBACK_LINE, last=True)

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
        name = self.profile.family_name
        line = (f"{name} ab line par hain. Main aapko unse jod rahi hoon." if self.language == "hi-IN"
                else f"{name} is on the line now. I'm connecting you.")
        await self.send_text(line, last=True)
        self.end_task = asyncio.create_task(self.end_after(line, {"reason": "family-conference"}))

    async def end_after(self, spoken: str, handoff: dict) -> None:
        await asyncio.sleep(_speech_seconds(spoken))
        await self.send({"type": "end", "handoffData": json.dumps(handoff)})
        log.info("ended relay for %s: %s", self.call_sid, handoff["reason"])

    async def start_reply(self) -> None:
        await self.cancel_tasks()
        self.reply_task = asyncio.create_task(self.reply())

    async def cancel_tasks(self) -> None:
        tasks = [self.reply_task] if self.handing_off else [self.reply_task, self.end_task]
        for task in tasks:
            if task and not task.done():
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
        self.reply_task = None
        if not self.handing_off:
            self.end_task = None

    def close(self) -> None:
        if SESSIONS.get(self.call_sid) is self:
            del SESSIONS[self.call_sid]


@app.websocket("/ws")
async def relay(ws: WebSocket) -> None:
    await ws.accept()
    session = CallSession(ws)
    try:
        while True:
            msg = json.loads(await ws.receive_text())
            kind = msg.get("type")
            if kind == "setup":
                session.setup(msg)
            elif kind == "prompt":
                if not msg.get("last", True) or session.handing_off:
                    continue  # partial transcript, or the call is moving to the family
                log.info("caller: %s", msg.get("voicePrompt"))
                session.add_user_turn(msg.get("voicePrompt", ""))
                await session.start_reply()
            elif kind == "interrupt":
                await session.cancel_tasks()
                heard = msg.get("utteranceUntilInterrupt", "")
                session.interrupt_note = f'(You were interrupted. The caller only heard: "{heard}")'
                log.info("interrupted after: %s", heard)
            elif kind == "dtmf":
                log.info("dtmf %s", msg.get("digit"))
            elif kind == "error":
                log.warning("relay error: %s", msg.get("description"))
    except WebSocketDisconnect:
        log.info("call ended")
    finally:
        await session.cancel_tasks()
        if session.end_task and not session.end_task.done():
            session.end_task.cancel()
        session.close()
