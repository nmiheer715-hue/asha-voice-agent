"""Simulates Twilio's Conversation Relay WebSocket; Claude is replaced by scripted steps."""

import asyncio
import dataclasses
import json
import sqlite3
import time
from urllib.parse import quote

import pytest
from fastapi.testclient import TestClient

from app import alerts, llm, main, profiles, telephony

FAMILY = "+15550001111"
ELDER = "+919800000000"


def text_block(t):
    return {"type": "text", "text": t}


def script(*steps):
    """Fake llm.stream_step that plays one scripted step per call.

    Each step is (list_of_text_chunks, list_of_ToolCall). Records the messages it saw.
    """
    calls = []

    async def fake(system, messages):
        calls.append([dict(m) for m in messages])
        chunks, tools = steps[min(len(calls) - 1, len(steps) - 1)]
        for c in chunks:
            await asyncio.sleep(0.01)
            yield c
        content = [text_block("".join(chunks))] + [
            {"type": "tool_use", "id": t.id, "name": t.name, "input": t.input} for t in tools
        ]
        yield llm.StepDone(content=content, stop_reason="tool_use" if tools else "end_turn", tool_calls=tools)

    fake.calls = calls
    return fake


@pytest.fixture(autouse=True)
def sent(monkeypatch, tmp_path):
    """Isolates each test and records what would have gone to Twilio's REST API."""
    monkeypatch.setattr(alerts, "DB_PATH", tmp_path / "asha.db")
    for k in ("TWILIO_ACCOUNT_SID", "TWILIO_AUTH_TOKEN", "TWILIO_NUMBER"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(main, "_speech_seconds", lambda text: 0.05)
    monkeypatch.setattr(main, "PUBLIC_URL", "https://x.test")
    log = {"sms": [], "calls": [], "updates": []}
    monkeypatch.setattr(telephony, "send_sms", lambda to, body: log["sms"].append((to, body)) or "SM1")
    monkeypatch.setattr(telephony, "place_call",
                        lambda to, url, **kw: log["calls"].append((to, url, kw)) or f"CAout{len(log['calls'])}")
    monkeypatch.setattr(telephony, "update_call", lambda sid, tw: log["updates"].append((sid, tw)))
    for registry in (main.SESSIONS, main.ESCALATIONS, main._missed_sids):
        registry.clear()
    return log


@pytest.fixture
def with_family(monkeypatch):
    profile = dataclasses.replace(profiles.DEMO, family_phone=FAMILY, elder_phone=ELDER)
    monkeypatch.setattr(profiles, "find", lambda *phones: profile)
    return profile


def wait_for(check, timeout=2.0):
    end = time.monotonic() + timeout
    while not check():
        assert time.monotonic() < end, "timed out"
        time.sleep(0.02)


def read_until_last(ws):
    msgs = []
    while True:
        msg = json.loads(ws.receive_text())
        msgs.append(msg)
        if msg["type"] == "text" and msg["last"]:
            return msgs


def test_voice_twiml():
    client = TestClient(main.app)
    r = client.post("/voice", data={"Direction": "inbound"})
    assert r.status_code == 200
    assert 'url="wss://x.test/ws"' in r.text
    assert '<Connect action="https://x.test/relay-done">' in r.text
    assert '<Language code="hi-IN" />' in r.text
    assert "your family's automated check-in assistant" in r.text  # inbound greeting
    outbound = client.post("/voice", data={"Direction": "outbound-api"}).text
    assert "calling for your family" in outbound


def test_prompt_streams_reply(monkeypatch):
    monkeypatch.setattr(llm, "stream_step", script((["I'm ", "glad ", "to ", "hear ", "that."], [])))
    with TestClient(main.app).websocket_connect("/ws") as ws:
        ws.send_text(json.dumps({"type": "setup", "callSid": "CA1", "from": "+1", "to": "+2"}))
        ws.send_text(json.dumps({"type": "prompt", "voicePrompt": "I feel fine", "last": True}))
        tokens = [m["token"] for m in read_until_last(ws)]
    assert "".join(tokens) == "I'm glad to hear that."


def test_red_flag_alerts_family_and_keeps_talking(monkeypatch):
    fake = script(
        ([], [llm.ToolCall("t1", "flag_red_alert",
                           {"category": "fall", "severity": "high", "summary": "She slipped in the bathroom."})]),
        (["I'm ", "telling ", "Ramesh ", "now. ", "Are you safe?"], []),
    )
    monkeypatch.setattr(llm, "stream_step", fake)
    with TestClient(main.app).websocket_connect("/ws") as ws:
        ws.send_text(json.dumps({"type": "setup", "callSid": "CA2", "from": "+1", "to": "+2"}))
        ws.send_text(json.dumps({"type": "prompt", "voicePrompt": "I slipped in the bathroom", "last": True}))
        tokens = "".join(m["token"] for m in read_until_last(ws))
    assert tokens == "I'm telling Ramesh now. Are you safe?"
    # Second step saw the tool result, with the assistant tool_use committed before it.
    history = fake.calls[1]
    assert history[-2]["role"] == "assistant"
    assert history[-1]["content"][0]["type"] == "tool_result"
    assert history[-1]["content"][0]["is_error"] is False
    rows = sqlite3.connect(alerts.DB_PATH).execute("SELECT kind, category, severity FROM events").fetchall()
    assert rows == [("red_flag", "fall", "high")]


def test_invalid_tool_input_is_reported_not_run(monkeypatch):
    fake = script(
        ([], [llm.ToolCall("t1", "flag_red_alert", {"category": "fall"})]),
        (["Sorry."], []),
    )
    monkeypatch.setattr(llm, "stream_step", fake)
    with TestClient(main.app).websocket_connect("/ws") as ws:
        ws.send_text(json.dumps({"type": "prompt", "voicePrompt": "hm", "last": True}))
        read_until_last(ws)
    assert fake.calls[1][-1]["content"][0]["is_error"] is True
    assert not alerts.DB_PATH.exists()  # nothing was logged, so the DB was never created


def test_switch_language_sends_language_message(monkeypatch):
    fake = script(
        ([], [llm.ToolCall("t1", "switch_language", {"language": "hi-IN"})]),
        (["Theek ", "hai."], []),
    )
    monkeypatch.setattr(llm, "stream_step", fake)
    with TestClient(main.app).websocket_connect("/ws") as ws:
        ws.send_text(json.dumps({"type": "prompt", "voicePrompt": "Hindi mein baat karo", "last": True}))
        msgs = read_until_last(ws)
    assert msgs[0] == {"type": "language", "ttsLanguage": "hi-IN", "transcriptionLanguage": "hi-IN"}


def test_end_call_sends_end_after_goodbye(monkeypatch, sent):
    fake = script(
        (["Goodbye, ", "take care."],
         [llm.ToolCall("t1", "end_call", {"summary": "Sounded well. Took both medicines.", "medicines_taken": True})]),
        ([], []),
    )
    monkeypatch.setattr(llm, "stream_step", fake)
    with TestClient(main.app).websocket_connect("/ws") as ws:
        ws.send_text(json.dumps({"type": "prompt", "voicePrompt": "That's all, bye", "last": True}))
        read_until_last(ws)
        end = json.loads(ws.receive_text())
    assert end["type"] == "end"
    rows = sqlite3.connect(alerts.DB_PATH).execute("SELECT kind, category FROM events").fetchall()
    assert rows == [("call_summary", "medicines_taken")]
    assert json.loads(end["handoffData"])["reason"] == "check-in complete"
    wait_for(lambda: sent["sms"])
    assert "Last 7 days: 1 check-in, no concerns." in sent["sms"][0][1]


def test_interrupt_cancels_reply(monkeypatch):
    seen = []

    async def fake(system, messages):
        seen.append([dict(m) for m in messages])
        n = 100 if len(seen) == 1 else 2
        for _ in range(n):
            await asyncio.sleep(0.05)
            yield "blah "
        yield llm.StepDone(content=[text_block("blah")], stop_reason="end_turn")

    monkeypatch.setattr(llm, "stream_step", fake)
    with TestClient(main.app).websocket_connect("/ws") as ws:
        ws.send_text(json.dumps({"type": "prompt", "voicePrompt": "Hello", "last": True}))
        assert json.loads(ws.receive_text())["token"] == "blah "
        ws.send_text(json.dumps({"type": "interrupt", "utteranceUntilInterrupt": "blah"}))
        ws.send_text(json.dumps({"type": "prompt", "voicePrompt": "Wait, I fell", "last": True}))
        while not (m := json.loads(ws.receive_text()))["last"]:
            pass
    second = seen[1]
    assert len(second) == 1 and second[0]["role"] == "user"
    assert "Hello" in second[0]["content"] and "I fell" in second[0]["content"]
    assert "interrupted" in second[0]["content"]


def test_system_prompt_lists_medicines():
    prompt = llm.system_prompt(main.profiles.DEMO, "Hi")
    assert "Amlodipine" in prompt and "flag_red_alert" in prompt and "Ramesh" in prompt


# --- Week 3: family on the line, no-answer path, weekly trend ----------------

FALL = llm.ToolCall("t1", "flag_red_alert",
                    {"category": "fall", "severity": "high", "summary": "She slipped in the bathroom."})


def start_fall_call(client, ws):
    ws.send_text(json.dumps({"type": "setup", "callSid": "CA9", "from": "+1", "to": ELDER}))
    ws.send_text(json.dumps({"type": "prompt", "voicePrompt": "I fell in the bathroom", "last": True}))
    return "".join(m["token"] for m in read_until_last(ws))


def test_high_red_flag_phones_family_and_joins_conference(monkeypatch, sent, with_family):
    fake = script(([], [FALL]), (["Getting ", "Ramesh ", "on the line."], []))
    monkeypatch.setattr(llm, "stream_step", fake)
    with TestClient(main.app) as client, client.websocket_connect("/ws") as ws:
        assert start_fall_call(client, ws) == "Getting Ramesh on the line."
        assert "Phoning Ramesh now" in fake.calls[1][-1]["content"][0]["content"]
        to, url, kw = sent["calls"][0]
        assert to == FAMILY and url == "https://x.test/family/answer?elder=CA9"
        assert kw["status_callback"] == "https://x.test/family/status?elder=CA9"
        assert sent["sms"][0][0] == FAMILY  # the text alert went out too

        r = client.post("/family/answer?elder=CA9", data={"AnsweredBy": "human"})
        assert "She slipped in the bathroom." in r.text and ">asha-CA9</Conference>" in r.text
        line = read_until_last(ws)[-1]["token"]
        assert line == "Ramesh is on the line now. I'm connecting you."
        end = json.loads(ws.receive_text())
        assert json.loads(end["handoffData"]) == {"reason": "family-conference"}

        r = client.post("/relay-done", data={"CallSid": "CA9", "SessionStatus": "ended",
                                             "HandoffData": end["handoffData"]})
        assert ">asha-CA9</Conference>" in r.text
    kinds = [k for (k,) in sqlite3.connect(alerts.DB_PATH).execute("SELECT kind FROM events")]
    assert kinds == ["red_flag", "escalation"]


def test_family_not_answering_is_told_to_caller(monkeypatch, sent, with_family):
    fake = script(([], [FALL]), (["Getting ", "Ramesh."], []), (["Ramesh ", "didn't ", "pick up."], []))
    monkeypatch.setattr(llm, "stream_step", fake)
    with TestClient(main.app) as client, client.websocket_connect("/ws") as ws:
        start_fall_call(client, ws)
        client.post("/family/status?elder=CA9", data={"CallStatus": "no-answer"})
        tokens = "".join(m["token"] for m in read_until_last(ws))
        client.post("/family/status?elder=CA9", data={"CallStatus": "no-answer"})  # repeat: ignored
    assert tokens == "Ramesh didn't pick up."
    note = fake.calls[2][-1]["content"]
    assert note.startswith("[System note: Ramesh did not answer")
    assert len(fake.calls) == 3


def test_family_voicemail_gets_message_not_conference(monkeypatch, sent, with_family):
    fake = script(([], [FALL]), (["Getting ", "Ramesh."], []), (["I left ", "him a message."], []))
    monkeypatch.setattr(llm, "stream_step", fake)
    with TestClient(main.app) as client, client.websocket_connect("/ws") as ws:
        start_fall_call(client, ws)
        r = client.post("/family/answer?elder=CA9", data={"AnsweredBy": "machine_end_beep"})
        assert "Please call them now." in r.text and "<Conference" not in r.text
        assert "".join(m["token"] for m in read_until_last(ws)) == "I left him a message."
    assert "voicemail" in fake.calls[2][-1]["content"]


def test_medium_red_flag_only_texts(monkeypatch, sent, with_family):
    dizzy = llm.ToolCall("t1", "flag_red_alert",
                         {"category": "dizziness", "severity": "medium", "summary": "Felt dizzy this morning."})
    monkeypatch.setattr(llm, "stream_step", script(([], [dizzy]), (["Okay."], [])))
    with TestClient(main.app) as client, client.websocket_connect("/ws") as ws:
        start_fall_call(client, ws)
    assert sent["calls"] == [] and len(sent["sms"]) == 1


def test_relay_done_without_handoff_hangs_up():
    client = TestClient(main.app)
    done = client.post("/relay-done", data={"CallSid": "CA1", "SessionStatus": "completed"}).text
    assert "<Hangup/>" in done and "<Conference" not in done
    failed = client.post("/relay-done", data={"CallSid": "CA1", "SessionStatus": "failed"}).text
    assert main.FALLBACK_LINE in failed


def test_unanswered_checkin_retries_then_texts_family(monkeypatch, sent, with_family):
    monkeypatch.setattr(main, "RETRY_SECONDS", 0)
    with TestClient(main.app) as client:
        client.post(f"/checkin/status?to={quote(ELDER)}&attempt=1", data={"CallSid": "CAa", "CallStatus": "no-answer"})
        client.post(f"/checkin/status?to={quote(ELDER)}&attempt=1", data={"CallSid": "CAa", "CallStatus": "no-answer"})
        wait_for(lambda: sent["calls"])
        to, url, kw = sent["calls"][0]
        assert to == ELDER and url == "https://x.test/voice"
        assert kw["status_callback"].endswith("attempt=2") and kw["async_amd"] == "true"
        assert sent["sms"] == []
        client.post(f"/checkin/status?to={quote(ELDER)}&attempt=2", data={"CallSid": "CAb", "CallStatus": "busy"})
    assert len(sent["calls"]) == 1  # no third try
    assert sent["sms"][0][0] == FAMILY and "could not reach Kamala ji after 2 tries" in sent["sms"][0][1]
    assert "2 unanswered calls" in sent["sms"][0][1]


def test_checkin_voicemail_leaves_message_and_counts_as_missed(monkeypatch, sent, with_family):
    monkeypatch.setattr(main, "RETRY_SECONDS", 3600)
    with TestClient(main.app) as client:
        client.post(f"/checkin/amd?to={quote(ELDER)}&attempt=1", data={"CallSid": "CAh", "AnsweredBy": "human"})
        assert sent["updates"] == []
        client.post(f"/checkin/amd?to={quote(ELDER)}&attempt=1", data={"CallSid": "CAm", "AnsweredBy": "machine_end_beep"})
    sid, twiml = sent["updates"][0]
    assert sid == "CAm" and "I'll call again soon" in twiml and "<Hangup/>" in twiml
    rows = sqlite3.connect(alerts.DB_PATH).execute("SELECT kind, call_sid FROM events").fetchall()
    assert rows == [("no_answer", "CAm")]


def test_weekly_trend_and_repeat_flag(sent, with_family):
    p = with_family
    alerts.record_summary(p, "CA1", "Fine.", True)
    alerts.record_summary(p, "CA2", "Skipped the night tablet.", False)
    alerts.record_event("CA3", p.elder_name, "no_answer", "attempt 1")
    asyncio.run(alerts.red_flag(p, "CA2", "dizziness", "medium", "Dizzy after lunch."))
    asyncio.run(alerts.red_flag(p, "CA4", "dizziness", "medium", "Dizzy again."))
    assert "2nd time this week." in sent["sms"][1][1]
    assert alerts.trend(p.elder_name) == (
        "Last 7 days: 2 check-ins, medicines missed once, dizziness mentioned twice, 1 unanswered call."
    )
