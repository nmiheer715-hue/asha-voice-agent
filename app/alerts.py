"""Family text messages and the call event log (SQLite), with the weekly trend."""

import asyncio
import logging
import os
import re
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
                 category: str | None = None, severity: str | None = None,
                 ts: datetime | None = None) -> None:
    with _db() as conn:
        conn.execute(
            "INSERT INTO events (ts, call_sid, elder, kind, category, severity, summary) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            ((ts or datetime.now(timezone.utc)).isoformat(), call_sid, elder, kind, category, severity, summary),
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


def _label(category: str) -> str:
    return "another concern" if category == "other" else category.replace("_", " ")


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
        parts.append(f"{_label(cat)} mentioned {_times(n)}")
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


PLAIN = str.maketrans({"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"', "\u2010": "-", "\u2011": "-",
                       "\u2013": "-", "\u2014": "-", "\u2026": "...", "\u00a0": " ", "\u202f": " "})
RESEND_SECONDS = 2.0
OPT_OUT = " Reply STOP to opt out."


async def _text_family(profile: Profile, body: str) -> bool:
    # One curly quote or special hyphen would make the whole text cost as much as a Hindi one.
    body = body.translate(PLAIN) + OPT_OUT  # carriers expect opt-out wording on toll-free texts
    try:
        result = await asyncio.to_thread(telephony.send_sms, profile.family_phone, body)
    except Exception:
        log.exception("SMS failed")
        return False
    log.info("SMS (%s): %s", result, body)
    return True


def log_red_flag(profile: Profile, call_sid: str, category: str, severity: str, summary: str, quote: str = "") -> str:
    """Log a red flag and return the text for the family, with the elder's own words."""
    record_event(call_sid, profile.log_key, "red_flag", summary, category, severity)
    repeats = sum(1 for kind, cat in _week(profile.log_key) if kind == "red_flag" and cat == category)
    again = f" {_ordinal(repeats)} time this week." if repeats > 1 else ""
    who = "" if profile.elder_name.split()[0].lower() in summary.lower() else f"{profile.elder_name} - "
    return (
        f"Asha alert ({severity.upper()}): {who}{summary}{_said(profile, quote) or ' '}"
        f"[{_label(category)}, {_now()}].{again} Asha does not diagnose; please check on them."
    )


async def send_alert(profile: Profile, body: str) -> bool:
    """Text an alert, trying once more if it fails."""
    if await _text_family(profile, body):
        return True
    await asyncio.sleep(RESEND_SECONDS)
    return await _text_family(profile, body)


async def red_flag(profile: Profile, call_sid: str, category: str, severity: str, summary: str,
                   quote: str = "") -> str:
    """Log a red flag and text the family now. Returns a short status for the model."""
    if await send_alert(profile, log_red_flag(profile, call_sid, category, severity, summary, quote)):
        return f"Text message sent to {profile.family_name}."
    return "Alert logged, but the text message to the family failed."


def _said(profile: Profile, quote: str) -> str:
    """The elder's own words on a line of their own, in the language they spoke. Never stored, only texted."""
    if not quote:
        return ""
    # "She is not here" was said by someone else, such as a neighbour who picked up.
    other = re.search(rf"\b(?:she|he|{re.escape(profile.elder_name.split()[0])})\b|(?:^|\s)(?:वो|वह|वे)\s", quote, re.I)
    return f'\n{"Heard on the call" if other else profile.elder_name + " said"}: "{quote}"\n'


def record_summary(profile: Profile, call_sid: str, summary: str, medicines_taken: bool) -> None:
    category = "medicines_taken" if medicines_taken else "medicines_missed"
    record_event(call_sid, profile.log_key, "call_summary", summary, category)


def _concerns(held: list[dict], sentences: bool = False) -> str:
    """The alerts that waited for this text, so none is lost if the model's summary leaves one out."""
    parts = [h["summary"].strip().rstrip(".") if sentences or h["category"] == "other" else _label(h["category"])
             for h in held]
    return "Please check on them: " + "; ".join(dict.fromkeys(parts)) + "." if parts else ""


async def text_held(profile: Profile, held: list[dict]) -> None:
    """The call ended without a summary: send the alerts that were waiting for it."""
    quote = next((h["quote"] for h in held if h.get("quote")), "")
    await send_alert(profile, f"Asha's call with {profile.elder_name} ({_now()}). {_concerns(held, sentences=True)}"
                              f"{_said(profile, quote) or ' '}{trend(profile.log_key)}")


async def text_summary(profile: Profile, summary: str, quote: str = "", held: list[dict] | None = None) -> None:
    """Text the end-of-call summary to the family, with the weekly trend."""
    # On Hindi calls the model sometimes adds the medicine names in Hindi letters, in brackets.
    summary = re.sub(r"\s*\([^()]*[\u0900-\u097F][^()]*\)", "", summary)
    held = held or []
    quote = next((h["quote"] for h in held if h.get("quote")), quote)
    if held:
        summary += " " + _concerns(held)
    await send_alert(
        profile, f"Asha check-in with {profile.elder_name} ({_now()}): {summary}{_said(profile, quote) or ' '}"
        f"{trend(profile.log_key)}"
    )


async def not_reached(profile: Profile, attempts: int) -> None:
    """Every check-in attempt went unanswered: tell the family."""
    await _text_family(
        profile,
        f"Asha could not reach {profile.elder_name} "
        + (f"after {attempts} tries (last at {_now()}). " if attempts > 1 else f"(called at {_now()}). ") +
        f"Please check on them. {trend(profile.log_key)}",
    )


async def technical_problem(profile: Profile) -> None:
    await _text_family(
        profile,
        f"Asha's check-in with {profile.elder_name} was cut short by a technical problem ({_now()}). "
        "Asha will try again; you may want to call them.",
    )


# --- Saved check-in retries (survive a server restart) ----------------------

def _retries_db() -> sqlite3.Connection:
    conn = _db()
    conn.execute("CREATE TABLE IF NOT EXISTS retries (id INTEGER PRIMARY KEY, phone TEXT NOT NULL, "
                 "attempt INTEGER NOT NULL, due TEXT NOT NULL)")
    return conn


def add_retry(phone: str, attempt: int, due: datetime) -> int:
    with _retries_db() as conn:
        return conn.execute("INSERT INTO retries (phone, attempt, due) VALUES (?, ?, ?)",
                            (phone, attempt, due.isoformat())).lastrowid


def pending_retries() -> list[tuple[int, str, int, datetime]]:
    with _retries_db() as conn:
        rows = conn.execute("SELECT id, phone, attempt, due FROM retries ORDER BY due").fetchall()
    return [(i, phone, attempt, datetime.fromisoformat(due)) for i, phone, attempt, due in rows]


def remove_retry(retry_id: int) -> None:
    with _retries_db() as conn:
        conn.execute("DELETE FROM retries WHERE id = ?", (retry_id,))
