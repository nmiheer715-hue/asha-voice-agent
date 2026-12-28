"""Judge mode: a public page where a judge gets a demo call on their own phone.

The judge plays Kamala ji; Asha calls them. An optional second phone plays the
son, Ramesh, and rings when Asha escalates. Because the page is public, every
call is gated: an access code, a country allow-list, premium-number blocks, a
consent box, per-phone / per-IP / daily limits, and a hard call time limit.
"""

import asyncio
import dataclasses
import hashlib
import html
import logging
import os
import re
import secrets
from datetime import datetime, timedelta, timezone

from fastapi import APIRouter, Form, Request
from fastapi.responses import HTMLResponse

from app import alerts, profiles, telephony

log = logging.getLogger("judge")
router = APIRouter()

PUBLIC_URL = (os.getenv("PUBLIC_URL") or os.getenv("RENDER_EXTERNAL_URL", "")).rstrip("/")
JUDGE_CODE = os.getenv("JUDGE_CODE", "")  # shared with judges in the submission; empty = page closed
ALLOWED_PREFIXES = tuple(p.strip() for p in os.getenv("JUDGE_ALLOWED_PREFIXES", "+1").split(",") if p.strip())
BLOCKED_PREFIXES = ("+1900", "+1976")  # US premium-rate numbers
DAILY_CAP = int(os.getenv("JUDGE_DAILY_CAP", "40"))  # demo calls per day, all judges together
PHONE_DAILY = 3  # calls per phone number per day
PHONE_GAP = timedelta(minutes=2)  # between calls to the same number
IP_HOURLY = 6
CALL_SECONDS = int(os.getenv("JUDGE_CALL_SECONDS", "300"))  # hard cap per demo call
DOCS_URL = "https://nmiheer715-hue.github.io/asha-voice-agent"  # public site: terms and privacy pages

TRIALS: dict[str, profiles.Profile] = {}  # demo call SID -> persona


def _db():
    conn = alerts._db()
    conn.execute(
        "CREATE TABLE IF NOT EXISTS trials (id INTEGER PRIMARY KEY, ts TEXT NOT NULL, ip TEXT, "
        "phone TEXT NOT NULL, family_phone TEXT, call_sid TEXT)"
    )
    return conn


def normalise(raw: str) -> str:
    """'(415) 555-0100' -> '+14155550100'. Ten bare digits are taken as a US number."""
    phone = re.sub(r"[\s\-().]", "", raw or "")
    if phone.startswith("00"):
        phone = "+" + phone[2:]
    if re.fullmatch(r"\d{10}", phone):
        phone = "+1" + phone
    return phone


def phone_problem(phone: str) -> str | None:
    if not re.fullmatch(r"\+[1-9]\d{7,14}", phone):
        return "Please enter a full phone number, like +1 415 555 0100."
    if phone.startswith(BLOCKED_PREFIXES):
        return "That number type cannot be called."
    if not phone.startswith(ALLOWED_PREFIXES):
        return "Sorry, the demo can only call numbers starting with " + " or ".join(ALLOWED_PREFIXES) + "."
    if phone == os.getenv("TWILIO_NUMBER"):
        return "That's Asha's own number."
    return None


def rate_problem(ip: str, phone: str, family_phone: str) -> str | None:
    now = datetime.now(timezone.utc)
    day, hour = (now - timedelta(days=1)).isoformat(), (now - timedelta(hours=1)).isoformat()
    with _db() as conn:
        def count(where: str, *args) -> int:
            return conn.execute(f"SELECT COUNT(*) FROM trials WHERE {where}", args).fetchone()[0]

        if count("ts >= ?", day) >= DAILY_CAP:
            return "The demo has reached today's call limit. Please try again tomorrow."
        if count("ts >= ? AND ip = ?", hour, ip) >= IP_HOURLY:
            return "Too many demo calls from here. Please try again in an hour."
        for number in filter(None, (phone, family_phone)):
            if count("ts >= ? AND (phone = ? OR family_phone = ?)", day, number, number) >= PHONE_DAILY:
                return "That number has had today's demo calls already."
            gap = (now - PHONE_GAP).isoformat()
            if count("ts >= ? AND (phone = ? OR family_phone = ?)", gap, number, number):
                return "Please wait two minutes between demo calls."
    return None


def persona(phone: str, family_phone: str, health: str = "", questions: str = "") -> profiles.Profile:
    """Kamala ji, played by the judge. Ramesh's texts go to the second phone, else to the judge."""
    return dataclasses.replace(
        profiles.DEMO,
        elder_phone=phone,
        family_phone=family_phone or phone,
        family_call=bool(family_phone),
        health=profiles.tidy(health, profiles.MAX_HEALTH),
        questions=profiles.tidy_questions(questions),
        key="trial-" + hashlib.sha256(phone.encode()).hexdigest()[:12],
    )


def seed_history(profile: profiles.Profile) -> None:
    """A sample week, so the judge's after-call text shows what the weekly trend looks like."""
    if alerts.trend(profile.log_key) != "Last 7 days: 0 check-ins, no concerns.":
        return
    now = datetime.now(timezone.utc)
    sample = [
        (4, "call_summary", "medicines_taken", None, "Sample history: sounded well."),
        (3, "call_summary", "medicines_missed", None, "Sample history: forgot the night tablet."),
        (2, "red_flag", "dizziness", "medium", "Sample history: felt dizzy after lunch."),
        (2, "call_summary", "medicines_taken", None, "Sample history: a little tired."),
    ]
    for days, kind, category, severity, summary in sample:
        alerts.record_event("sample", profile.log_key, kind, summary, category, severity,
                            ts=now - timedelta(days=days))


def _client_ip(request: Request) -> str:
    forwarded = request.headers.get("X-Forwarded-For", "")
    return forwarded.split(",")[0].strip() or (request.client.host if request.client else "")


async def start_trial(phone: str, family_phone: str, ip: str, health: str = "", questions: str = "") -> str:
    profile = persona(phone, family_phone, health, questions)
    seed_history(profile)
    call_sid = await asyncio.to_thread(
        telephony.place_call, phone, PUBLIC_URL + "/voice", time_limit=CALL_SECONDS
    )
    TRIALS[call_sid] = profile
    with _db() as conn:
        conn.execute(
            "INSERT INTO trials (ts, ip, phone, family_phone, call_sid) VALUES (?, ?, ?, ?, ?)",
            (datetime.now(timezone.utc).isoformat(), ip, phone, family_phone, call_sid),
        )
    log.info("demo call %s to %s (family %s)", call_sid, phone, family_phone or "-")
    return call_sid


# --- Page ---------------------------------------------------------------------

_STYLE = """
body{font:17px/1.5 system-ui,-apple-system,Segoe UI,sans-serif;margin:0;background:#f6f4ef;color:#1f2328}
main{max-width:640px;margin:0 auto;padding:40px 20px}
h1{font-size:28px;margin:0 0 4px} .sub{color:#57606a;margin:0 0 28px}
.card{background:#fff;border:1px solid #e3ded3;border-radius:12px;padding:20px 22px;margin-bottom:20px}
.card h2{font-size:17px;margin:0 0 8px} ul{margin:8px 0 0;padding-left:20px} li{margin:4px 0}
label{display:block;font-weight:600;margin:16px 0 6px} .hint{font-weight:400;color:#57606a;font-size:15px}
input[type=tel],input[type=text],textarea{width:100%;box-sizing:border-box;font:inherit;padding:10px 12px;
border:1px solid #c9c2b4;border-radius:8px}
.consent{display:flex;gap:10px;align-items:flex-start;font-weight:400;margin-top:18px}
button{margin-top:22px;font:inherit;font-weight:600;background:#b4532a;color:#fff;border:0;border-radius:8px;
padding:12px 22px;cursor:pointer}
.msg{padding:12px 16px;border-radius:8px;margin-bottom:20px} .err{background:#fde8e4;color:#8a2a12}
.ok{background:#e5f3e8;color:#1d5b2c} .hp{position:absolute;left:-5000px}
"""


def _page(message: str = "", ok: bool = False, phone: str = "", family_phone: str = "",
          health: str = "", questions: str = "") -> str:
    note = ""
    if message:
        note = f'<p class="msg {"ok" if ok else "err"}" role="status">{html.escape(message)}</p>'
    code_field = (
        '<label for="code">Access code <span class="hint">(from the submission page)</span></label>'
        '<input id="code" name="code" type="text" autocomplete="off" required>'
    )
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Try Asha</title>
<style>{_STYLE}</style></head><body><main>
<h1>Try Asha on your own phone</h1>
<p class="sub">Asha checks in on parents who live alone, and gets the family on the line when something is wrong.</p>
{note}
<div class="card"><h2>Your role: Kamala ji, 74, living alone in Mysuru</h2>
Your son Ramesh lives abroad. Asha will call you for your daily check-in. Things to try:
<ul><li>Say you slipped in the bathroom, or that your chest hurts.</li>
<li>Say you forgot your night tablet.</li>
<li>Ask to speak Hindi: <i>"Hindi mein baat karo."</i></li>
<li>Interrupt Asha mid-sentence, or go quiet for a while.</li></ul></div>
<form class="card" method="post" action="/try">
<label for="phone">Your phone number</label>
<input id="phone" name="phone" type="tel" placeholder="+1 415 555 0100" value="{html.escape(phone)}" required>
<label for="family_phone">Second phone, to play Ramesh <span class="hint">(optional: it rings when Asha
escalates; without it, Ramesh's alert is texted to your phone)</span></label>
<input id="family_phone" name="family_phone" type="tel" value="{html.escape(family_phone)}">
<label for="health">What health problems does Kamala ji have? <span class="hint">(optional: make something up,
such as a bad knee)</span></label>
<textarea id="health" name="health" rows="2" maxlength="{profiles.MAX_HEALTH}">{html.escape(health)}</textarea>
<label for="questions">What would you like Asha to ask her? <span class="hint">(optional: one question per line,
up to {profiles.MAX_QUESTIONS})</span></label>
<textarea id="questions" name="questions" rows="3" maxlength="{profiles.MAX_QUESTIONS * (profiles.MAX_QUESTION + 2)}"
placeholder="Did you do your knee exercises?">{html.escape(questions)}</textarea>
{code_field}
<input class="hp" name="website" tabindex="-1" autocomplete="off" aria-hidden="true">
<label class="consent"><input type="checkbox" name="consent" value="yes" required><span>
I agree to receive one demo call (up to {CALL_SECONDS // 60} minutes) and a few text messages
(usually 1-3: an alert and a call summary) from Asha at these numbers. Msg &amp; data rates may apply. Reply STOP to opt out,
HELP for help. Consent is not a condition of any purchase. Calls are not recorded; the numbers are kept only
to enforce demo limits. <a href="{DOCS_URL}/terms.html">Terms</a> | <a href="{DOCS_URL}/privacy.html">Privacy</a></span></label>
<button type="submit">Call me</button></form>
<p class="sub">Asha escalates; it never diagnoses or gives medical advice.</p>
</main></body></html>"""


@router.get("/try", response_class=HTMLResponse)
async def try_page() -> HTMLResponse:
    if not JUDGE_CODE:
        return HTMLResponse(_page("The demo is not open right now."), status_code=503)
    return HTMLResponse(_page())


@router.post("/try", response_class=HTMLResponse)
async def try_call(
    request: Request,
    phone: str = Form(""),
    family_phone: str = Form(""),
    code: str = Form(""),
    consent: str = Form(""),
    website: str = Form(""),
    health: str = Form(""),
    questions: str = Form(""),
) -> HTMLResponse:
    def fail(message: str, status: int = 400) -> HTMLResponse:
        return HTMLResponse(_page(message, phone=phone, family_phone=family_phone, health=health,
                                  questions=questions), status_code=status)

    if not JUDGE_CODE:
        return fail("The demo is not open right now.", 503)
    if website:  # honeypot: only bots fill the hidden field
        return fail("Something went wrong. Please try again.")
    if not secrets.compare_digest(code.strip(), JUDGE_CODE):
        return fail("That access code is not right.", 403)
    if consent != "yes":
        return fail("Please tick the consent box.")
    phone, family_phone = normalise(phone), normalise(family_phone)
    problem = phone_problem(phone) or (family_phone and phone_problem(family_phone))
    if not problem and family_phone == phone:
        problem = "The second phone must be a different number."
    if problem:
        return fail(problem)
    problem = rate_problem(_client_ip(request), phone, family_phone)
    if problem:
        return fail(problem, 429)
    try:
        await start_trial(phone, family_phone, _client_ip(request), health, questions)
    except Exception:
        log.exception("demo call failed")
        return fail("Sorry, the call could not be placed. Please try again in a minute.", 502)
    return HTMLResponse(_page("Calling you now. Pick up and talk to Asha as Kamala ji.", ok=True))
