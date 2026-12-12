"""Simulates Twilio's Conversation Relay WebSocket; Claude is replaced by scripted steps."""

import asyncio
import json
import sqlite3

import pytest
from fastapi.testclient import TestClient

from app import alerts, llm, main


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
def isolated(monkeypatch, tmp_path):
    monkeypatch.setattr(alerts, "DB_PATH", tmp_path / "asha.db")
    for k in ("TWILIO_ACCOUNT_SID", "TWILIO_AUTH_TOKEN", "TWILIO_NUMBER"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(main, "_speech_seconds", lambda text: 0.05)


def read_until_last(ws):
    msgs = []
    while True:
        msg = json.loads(ws.receive_text())
        msgs.append(msg)
        if msg["type"] == "text" and msg["last"]:
            return msgs


def test_voice_twiml(monkeypatch):
    monkeypatch.setattr(main, "PUBLIC_URL", "https://example.ngrok-free.app")
    r = TestClient(main.app).post("/voice")
    assert r.status_code == 200
    assert 'url="wss://example.ngrok-free.app/ws"' in r.text
    assert '<Language code="hi-IN" />' in r.text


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


def test_end_call_sends_end_after_goodbye(monkeypatch):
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
    rows = sqlite3.connect(alerts.DB_PATH).execute("SELECT kind FROM events").fetchall()
    assert rows == [("call_summary",)]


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
