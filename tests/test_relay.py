"""Simulates Twilio's Conversation Relay WebSocket; Claude is replaced by a fake."""

import asyncio
import json

from fastapi.testclient import TestClient

from app import main


async def fake_reply(messages):
    for word in ["I'm ", "glad ", "to ", "hear ", "that."]:
        await asyncio.sleep(0.01)
        yield word


async def slow_reply(messages):
    for _ in range(100):
        await asyncio.sleep(0.05)
        yield "blah "


def test_voice_twiml(monkeypatch):
    monkeypatch.setattr(main, "PUBLIC_URL", "https://example.ngrok-free.app")
    monkeypatch.delenv("TWILIO_AUTH_TOKEN", raising=False)
    r = TestClient(main.app).post("/voice")
    assert r.status_code == 200
    assert 'url="wss://example.ngrok-free.app/ws"' in r.text
    assert "<ConversationRelay" in r.text


def test_prompt_streams_reply(monkeypatch):
    monkeypatch.setattr(main.llm, "stream_reply", fake_reply)
    with TestClient(main.app).websocket_connect("/ws") as ws:
        ws.send_text(json.dumps({"type": "setup", "callSid": "CA1", "from": "+1", "to": "+2"}))
        ws.send_text(json.dumps({"type": "prompt", "voicePrompt": "I feel fine", "last": True}))
        tokens = []
        while True:
            msg = json.loads(ws.receive_text())
            assert msg["type"] == "text"
            tokens.append(msg["token"])
            if msg["last"]:
                break
    assert "".join(tokens) == "I'm glad to hear that."


def test_interrupt_cancels_reply(monkeypatch):
    seen = []

    async def recording_reply(messages):
        seen.append([dict(m) for m in messages])
        async for t in (slow_reply(messages) if len(seen) == 1 else fake_reply(messages)):
            yield t

    monkeypatch.setattr(main.llm, "stream_reply", recording_reply)
    with TestClient(main.app).websocket_connect("/ws") as ws:
        ws.send_text(json.dumps({"type": "prompt", "voicePrompt": "Hello", "last": True}))
        assert json.loads(ws.receive_text())["token"] == "blah "
        ws.send_text(json.dumps({"type": "interrupt", "utteranceUntilInterrupt": "blah"}))
        ws.send_text(json.dumps({"type": "prompt", "voicePrompt": "Wait, I fell", "last": True}))
        while True:
            msg = json.loads(ws.receive_text())
            if msg["last"] and msg["token"] == "" and "blah" not in msg["token"]:
                break
    second = seen[1]
    assert len(second) == 1 and second[0]["role"] == "user"
    assert "Hello" in second[0]["content"] and "I fell" in second[0]["content"]
    assert "interrupted" in second[0]["content"]
