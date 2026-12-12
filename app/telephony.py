"""Thin wrappers over the Twilio REST API (calls and SMS) and TwiML snippets.

Every function is synchronous (the Twilio SDK is); call them with
asyncio.to_thread. When Twilio is not configured they log a dry run instead,
so the app and the tests run without an account.
"""

import logging
import os
from xml.sax.saxutils import escape, quoteattr

log = logging.getLogger("telephony")

# Voice for <Say> lines outside the AI conversation (family brief, voicemail).
SAY_VOICE = os.getenv("SAY_VOICE", "Polly.Aditi")


def configured() -> bool:
    return all(os.getenv(k) for k in ("TWILIO_ACCOUNT_SID", "TWILIO_AUTH_TOKEN", "TWILIO_NUMBER"))


def _client():
    from twilio.rest import Client

    return Client(os.environ["TWILIO_ACCOUNT_SID"], os.environ["TWILIO_AUTH_TOKEN"])


def send_sms(to: str, body: str) -> str:
    if not (to and configured()):
        log.info("SMS dry run (Twilio or number not set) to=%r: %s", to, body)
        return "dry-run"
    return _client().messages.create(to=to, from_=os.environ["TWILIO_NUMBER"], body=body).sid


def place_call(to: str, url: str, **options) -> str:
    """Start an outbound call whose TwiML comes from url. Returns the call SID."""
    if not (to and configured()):
        log.info("call dry run (Twilio or number not set) to=%r url=%s", to, url)
        return "dry-run"
    return _client().calls.create(to=to, from_=os.environ["TWILIO_NUMBER"], url=url, **options).sid


def update_call(call_sid: str, twiml: str) -> None:
    """Replace what a live call is doing with new TwiML."""
    if not configured() or call_sid in ("", "dry-run"):
        log.info("update dry run %s: %s", call_sid, twiml)
        return
    _client().calls(call_sid).update(twiml=twiml)


# --- TwiML -------------------------------------------------------------------

def twiml(body: str) -> str:
    return f'<?xml version="1.0" encoding="UTF-8"?><Response>{body}</Response>'


def say(text: str, language: str = "en-IN") -> str:
    return f"<Say voice={quoteattr(SAY_VOICE)} language={quoteattr(language)}>{escape(text)}</Say>"


def conference(name: str) -> str:
    """Join a two-person conference that ends when either side hangs up."""
    return (
        '<Dial><Conference beep="false" startConferenceOnEnter="true" '
        f'endConferenceOnExit="true" waitUrl="">{escape(name)}</Conference></Dial>'
    )
