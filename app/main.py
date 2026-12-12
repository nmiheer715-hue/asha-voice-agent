"""Twilio Conversation Relay server for Asha, the elder check-in agent.

Twilio calls POST /voice when a call connects; we answer with TwiML that opens
a Conversation Relay WebSocket to /ws. Twilio does speech-to-text and
text-to-speech; this server only exchanges text with Twilio and Claude, and
runs Claude's tools (family alert, language switch, end call).
"""

import asyncio
import json
import logging
import os
import secrets
import time
from xml.sax.saxutils import quoteattr

from dotenv import load_dotenv
from fastapi import FastAPI, Header, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import Response

load_dotenv()

from app import alerts, llm, profiles  # noqa: E402  (needs env loaded first)

log = logging.getLogger("relay")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")

PUBLIC_URL = os.getenv("PUBLIC_URL", "").rstrip("/")  # e.g. https://abc.ngrok-free.app
LANGUAGE = os.getenv("CALL_LANGUAGE", "en-IN")
WELCOME = os.getenv(
    "WELCOME_GREETING",
    "Namaste! This is Asha, an automated check-in assistant calling for your family. "
    "This call may be recorded to help them. How are you feeling today?",
)
FALLBACK_LINE = "Sorry, I'm having trouble hearing you right now. I'll call you back soon."
MAX_STEPS = 4  # model steps (text + tool calls) per caller turn

app = FastAPI()


@app.get("/health")
async def health() -> dict:
    return {"ok": True}


def _twiml() -> str:
    ws_url = PUBLIC_URL.replace("https://", "wss://", 1) + "/ws"
    languages = "".join(f"<Language code={quoteattr(code)} />" for code in llm.LANGUAGES)
    return (
        '<?xml version="1.0" encoding="UTF-8"?><Response><Connect>'
        f"<ConversationRelay url={quoteattr(ws_url)} language={quoteattr(LANGUAGE)} "
        f"welcomeGreeting={quoteattr(WELCOME)} interruptible=\"any\">"
        f"{languages}</ConversationRelay>"
        "</Connect></Response>"
    )


async def _check_twilio_signature(request: Request) -> None:
    """Reject requests not signed by Twilio (skipped if no auth token is set)."""
    token = os.getenv("TWILIO_AUTH_TOKEN")
    if not token:
        return
    from twilio.request_validator import RequestValidator

    form = dict(await request.form())
    url = PUBLIC_URL + request.url.path
    if request.url.query:
        url += "?" + request.url.query
    signature = request.headers.get("X-Twilio-Signature", "")
    if not RequestValidator(token).validate(url, form, signature):
        raise HTTPException(status_code=403, detail="bad Twilio signature")


@app.post("/voice")
async def voice(request: Request) -> Response:
    """Webhook for inbound calls and for outbound calls we place via /call."""
    await _check_twilio_signature(request)
    return Response(content=_twiml(), media_type="application/xml")


@app.post("/call")
async def call(to: str, x_admin_token: str = Header(default="")) -> dict:
    """Place an outbound check-in call. Protected by ADMIN_TOKEN."""
    admin = os.getenv("ADMIN_TOKEN", "")
    if not admin or not secrets.compare_digest(x_admin_token, admin):
        raise HTTPException(status_code=401, detail="bad admin token")
    from twilio.rest import Client

    twilio = Client(os.environ["TWILIO_ACCOUNT_SID"], os.environ["TWILIO_AUTH_TOKEN"])
    created = twilio.calls.create(to=to, from_=os.environ["TWILIO_NUMBER"], url=PUBLIC_URL + "/voice")
    return {"callSid": created.sid}


def _speech_seconds(text: str) -> float:
    """Rough time for TTS to finish speaking text (about 2.5 words per second)."""
    return 1.5 + len(text.split()) / 2.5


class CallSession:
    """State for one call: the conversation and the reply currently being spoken."""

    def __init__(self, ws: WebSocket):
        self.ws = ws
        self.call_sid = ""
        self.profile = profiles.DEMO
        self.system = llm.system_prompt(self.profile, WELCOME)
        # Twilio speaks WELCOME itself; the first message to Claude is the caller's.
        self.messages: list[dict] = []
        self.reply_task: asyncio.Task | None = None
        self.end_task: asyncio.Task | None = None
        self.interrupt_note = ""
        self.end_requested = False

    def setup(self, msg: dict) -> None:
        self.call_sid = msg.get("callSid", "")
        # Inbound: the elder is "from". Outbound (we dialled): the elder is "to".
        self.profile = profiles.find(msg.get("from", ""), msg.get("to", ""))
        self.system = llm.system_prompt(self.profile, WELCOME)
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
            return status, False
        if call.name == "switch_language":
            code = args["language"]
            await self.send({"type": "language", "ttsLanguage": code, "transcriptionLanguage": code})
            return f"Speech language is now {llm.LANGUAGES[code]}.", False
        if call.name == "end_call":
            alerts.record_event(self.call_sid, self.profile.elder_name, "call_summary", args["summary"])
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
                self.end_task = asyncio.create_task(self.end_call_after("".join(spoken)))
        except asyncio.CancelledError:
            raise
        except Exception:
            log.exception("LLM reply failed")
            await self.send_text(FALLBACK_LINE, last=True)

    async def end_call_after(self, goodbye: str) -> None:
        await asyncio.sleep(_speech_seconds(goodbye))
        await self.send({"type": "end", "handoffData": json.dumps({"reason": "check-in complete"})})
        log.info("ended call %s", self.call_sid)

    async def start_reply(self) -> None:
        await self.cancel_tasks()
        self.reply_task = asyncio.create_task(self.reply())

    async def cancel_tasks(self) -> None:
        for task in (self.reply_task, self.end_task):
            if task and not task.done():
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
        self.reply_task = self.end_task = None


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
                if not msg.get("last", True):
                    continue  # partial transcript; wait for the final one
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
