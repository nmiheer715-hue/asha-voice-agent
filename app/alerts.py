"""Family text messages and the call event log (SQLite), with the weekly trend."""

import asyncio
import logging
import os
import sqlite3
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from app import telephony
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
            kind TEXT NOT NULL,        -- red_flag | call_summary | no_answer | escalation
            category TEXT,             -- red_flag: fall, pain, ...; call_summary: medicines_taken | medicines_missed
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


def _week(elder: str, days: int = 7) -> list[tuple[str, str | None]]:
    """(kind, category) of the elder's events in the last `days` days."""
    since = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()
    with _db() as conn:
        return conn.execute(
            "SELECT kind, category FROM events WHERE elder = ? AND ts >= ? ORDER BY ts", (elder, since)
        ).fetchall()


def _times(n: int) -> str:
    return {1: "once", 2: "twice"}.get(n, f"{n} times")


def trend(elder: str) -> str:
    """One sentence on the last 7 days, e.g. for the family's after-call text."""
    events = _week(elder)
    checkins = sum(1 for kind, _ in events if kind == "call_summary")
    missed_doses = sum(1 for kind, cat in events if kind == "call_summary" and cat == "medicines_missed")
    unanswered = sum(1 for kind, _ in events if kind == "no_answer")
    flags = Counter(cat for kind, cat in events if kind == "red_flag" and cat != "missed_medicine")

    parts = [f"{checkins} check-in{'s' if checkins != 1 else ''}"]
    if missed_doses:
        parts.append(f"medicines missed {_times(missed_doses)}")
    for cat, n in flags.most_common():
        parts.append(f"{cat.replace('_', ' ')} mentioned {_times(n)}")
    if unanswered:
        parts.append(f"{unanswered} unanswered call{'s' if unanswered != 1 else ''}")
    if len(parts) == 1:
        parts.append("no concerns")
    return "Last 7 days: " + ", ".join(parts) + "."


def _ordinal(n: int) -> str:
    suffix = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def _now() -> str:
    return datetime.now(IST).strftime("%I:%M %p IST").lstrip("0")


async def _text_family(profile: Profile, body: str) -> bool:
    try:
        result = await asyncio.to_thread(telephony.send_sms, profile.family_phone, body)
    except Exception:
        log.exception("SMS failed")
        return False
    log.info("SMS (%s): %s", result, body)
    return True


async def red_flag(profile: Profile, call_sid: str, category: str, severity: str, summary: str) -> str:
    """Log a red flag and text the family. Returns a short status for the model."""
    record_event(call_sid, profile.elder_name, "red_flag", summary, category, severity)
    repeats = sum(1 for kind, cat in _week(profile.elder_name) if kind == "red_flag" and cat == category)
    again = f" {_ordinal(repeats)} time this week." if repeats > 1 else ""
    body = (
        f"Asha alert ({severity.upper()}): {profile.elder_name} - {summary} "
        f"[{category.replace('_', ' ')}, {_now()}].{again} Asha does not diagnose; please check on them."
    )
    if await _text_family(profile, body):
        return f"Text message sent to {profile.family_name}."
    return "Alert logged, but the text message to the family failed."


def record_summary(profile: Profile, call_sid: str, summary: str, medicines_taken: bool) -> None:
    category = "medicines_taken" if medicines_taken else "medicines_missed"
    record_event(call_sid, profile.elder_name, "call_summary", summary, category)


async def text_summary(profile: Profile, summary: str) -> None:
    """Text the end-of-call summary to the family, with the weekly trend."""
    await _text_family(
        profile, f"Asha check-in with {profile.elder_name} ({_now()}): {summary} {trend(profile.elder_name)}"
    )


async def not_reached(profile: Profile, attempts: int) -> None:
    """Every check-in attempt went unanswered: tell the family."""
    await _text_family(
        profile,
        f"Asha could not reach {profile.elder_name} after {attempts} tries (last at {_now()}). "
        f"Please check on them. {trend(profile.elder_name)}",
    )
