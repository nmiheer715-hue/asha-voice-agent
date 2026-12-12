"""Family alerts (Twilio SMS) and the call event log (SQLite)."""

import asyncio
import logging
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from app.profiles import Profile

log = logging.getLogger("alerts")

DB_PATH = Path(os.getenv("DB_PATH", Path(__file__).resolve().parent.parent / "data" / "asha.db"))
IST = ZoneInfo("Asia/Kolkata")


def _db() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        """CREATE TABLE IF NOT EXISTS events (
            id INTEGER PRIMARY KEY,
            ts TEXT NOT NULL,
            call_sid TEXT,
            elder TEXT NOT NULL,
            kind TEXT NOT NULL,        -- red_flag | call_summary
            category TEXT,             -- fall | pain | dizziness | confusion | missed_medicine | other
            severity TEXT,             -- low | medium | high
            summary TEXT NOT NULL
        )"""
    )
    return conn


def record_event(call_sid: str, elder: str, kind: str, summary: str,
                 category: str | None = None, severity: str | None = None) -> None:
    with _db() as conn:
        conn.execute(
            "INSERT INTO events (ts, call_sid, elder, kind, category, severity, summary) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (datetime.now(timezone.utc).isoformat(), call_sid, elder, kind, category, severity, summary),
        )


def _send_sms(to: str, body: str) -> str:
    sid, token, number = (os.getenv(k) for k in ("TWILIO_ACCOUNT_SID", "TWILIO_AUTH_TOKEN", "TWILIO_NUMBER"))
    if not (to and sid and token and number):
        log.info("SMS dry run (Twilio or family number not set) to=%r: %s", to, body)
        return "dry-run"
    from twilio.rest import Client

    return Client(sid, token).messages.create(to=to, from_=number, body=body).sid


async def red_flag(profile: Profile, call_sid: str, category: str, severity: str, summary: str) -> str:
    """Log a red flag and text the family. Returns a short status for the model."""
    record_event(call_sid, profile.elder_name, "red_flag", summary, category, severity)
    when = datetime.now(IST).strftime("%I:%M %p IST").lstrip("0")
    body = (
        f"Asha alert ({severity.upper()}): {profile.elder_name} - {summary} "
        f"[{category.replace('_', ' ')}, {when}]. Asha does not diagnose; please check on them."
    )
    try:
        result = await asyncio.to_thread(_send_sms, profile.family_phone, body)
    except Exception:
        log.exception("SMS failed")
        return "Alert logged, but the text message to the family failed."
    log.info("red flag sent (%s): %s", result, body)
    return f"Alert sent to {profile.family_name}."
