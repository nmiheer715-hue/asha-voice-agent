"""Twilio Conversation Relay "hello" call server.

Twilio calls POST /voice when a call connects; we answer with TwiML that opens
a Conversation Relay WebSocket to /ws. Twilio does speech-to-text and
text-to-speech; this server only exchanges text with Twilio and Claude.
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

from app import llm  # noqa: E402  (needs env loaded first)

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

app = FastAPI()


@app.get("/health")
async def health() -> dict:
    return {"ok": True}


def _twiml() -> str:
    ws_url = PUBLIC_URL.replace("https://", "wss://", 1) + "/ws"
    return (
        '<?xml version="1.0" encoding="UTF-8"?><Response><Connect>'
        f"<ConversationRelay url={quoteattr(ws_url)} language={quoteattr(LANGUAGE)} "
        f"welcomeGreeting={quoteattr(WELCOME)} interruptible=\"any\" />"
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


class CallSession:
    """State for one call: the conversation and the reply currently being spoken."""

    def __init__(self, ws: WebSocket):
        self.ws = ws
        # Twilio speaks WELCOME itself; the first message to Claude must be the caller's.
        self.messages: list[dict] = []
        self.reply_task: asyncio.Task | None = None
        self.interrupt_note = ""

    async def send_text(self, token: str, last: bool) -> None:
        await self.ws.send_text(json.dumps({"type": "text", "token": token, "last": last}))

    def add_user_turn(self, text: str) -> None:
        if not self.messages:
            text = f'(You opened the call by saying: "{WELCOME}")\n{text}'
        if self.interrupt_note:
            text = f"{self.interrupt_note}\n{text}"
            self.interrupt_note = ""
        # An interrupted reply leaves no assistant turn; merge into the pending user turn.
        if self.messages and self.messages[-1]["role"] == "user":
            self.messages[-1]["content"] += "\n" + text
        else:
            self.messages.append({"role": "user", "content": text})

    async def reply(self) -> None:
        started = time.perf_counter()
        first = True
        spoken: list[str] = []
        try:
            async for chunk in llm.stream_reply(self.messages):
                if first:
                    log.info("first token after %.0f ms", (time.perf_counter() - started) * 1000)
                    first = False
                spoken.append(chunk)
                await self.send_text(chunk, last=False)
            await self.send_text("", last=True)
            self.messages.append({"role": "assistant", "content": "".join(spoken) or "..."})
        except asyncio.CancelledError:
            raise
        except Exception:
            log.exception("LLM reply failed")
            await self.send_text(FALLBACK_LINE, last=True)

    async def start_reply(self) -> None:
        await self.cancel_reply()
        self.reply_task = asyncio.create_task(self.reply())

    async def cancel_reply(self) -> None:
        if self.reply_task and not self.reply_task.done():
            self.reply_task.cancel()
            try:
                await self.reply_task
            except asyncio.CancelledError:
                pass
        self.reply_task = None


@app.websocket("/ws")
async def relay(ws: WebSocket) -> None:
    await ws.accept()
    session = CallSession(ws)
    try:
        while True:
            msg = json.loads(await ws.receive_text())
            kind = msg.get("type")
            if kind == "setup":
                log.info("call %s from %s to %s", msg.get("callSid"), msg.get("from"), msg.get("to"))
            elif kind == "prompt":
                if not msg.get("last", True):
                    continue  # partial transcript; wait for the final one
                log.info("caller: %s", msg.get("voicePrompt"))
                session.add_user_turn(msg.get("voicePrompt", ""))
                await session.start_reply()
            elif kind == "interrupt":
                await session.cancel_reply()
                heard = msg.get("utteranceUntilInterrupt", "")
                session.interrupt_note = (
                    f"(You were interrupted. The caller only heard: \"{heard}\")"
                )
                log.info("interrupted after: %s", heard)
            elif kind == "dtmf":
                log.info("dtmf %s", msg.get("digit"))
            elif kind == "error":
                log.warning("relay error: %s", msg.get("description"))
    except WebSocketDisconnect:
        log.info("call ended")
    finally:
        await session.cancel_reply()
