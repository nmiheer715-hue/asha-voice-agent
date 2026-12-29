"""The Gemini path of llm.py and the eval's pacing, with fake API responses."""

import asyncio
from types import SimpleNamespace as NS

import pytest

from app import llm
from evals import run

SIG = {"google": {"thought_signature": "sig-A"}}


def chunk(content=None, tool_calls=None, finish=None):
    return NS(choices=[NS(delta=NS(content=content, tool_calls=tool_calls), finish_reason=finish)])


def tool_delta(index, id=None, name=None, args=None, extra=None):
    tc = NS(index=index, id=id, function=NS(name=name, arguments=args), model_extra={})
    if extra:
        tc.extra_content = extra
    return tc


class FakeCompletions:
    def __init__(self, chunks):
        self.chunks, self.requests = chunks, []

    async def create(self, **kwargs):
        self.requests.append(kwargs)

        async def gen():
            for c in self.chunks:
                yield c

        return gen()


def use_fake(monkeypatch, chunks):
    completions = FakeCompletions(chunks)
    monkeypatch.setattr(llm, "openai_client", lambda: NS(chat=NS(completions=completions)))
    monkeypatch.setattr(llm, "PROVIDER", "gemini")
    return completions


async def collect(gen):
    return [item async for item in gen]


def test_text_reply_streams(monkeypatch):
    use_fake(monkeypatch, [chunk("Hello "), chunk("Kamala ji."), chunk(finish="stop")])
    items = asyncio.run(collect(llm.stream_step("sys", [{"role": "user", "content": "hi"}])))
    assert items[:2] == ["Hello ", "Kamala ji."]
    done = items[-1]
    assert done.stop_reason == "end_turn" and done.tool_calls == []
    assert done.content == [{"type": "text", "text": "Hello Kamala ji."}]


def test_tool_call_pieces_are_joined_and_signature_kept(monkeypatch):
    fake = use_fake(monkeypatch, [
        chunk("I'm telling Ramesh. "),
        chunk(tool_calls=[tool_delta(0, id="c1", name="flag_red_alert", args='{"category": "fall", ', extra=SIG)]),
        chunk(tool_calls=[tool_delta(0, args='"severity": "high", "summary": "Slipped."}')]),
        chunk(finish="tool_calls"),
    ])
    done = asyncio.run(collect(llm.stream_step("sys", [{"role": "user", "content": "I fell"}])))[-1]
    assert done.stop_reason == "tool_use"
    assert done.tool_calls == [llm.ToolCall("c1", "flag_red_alert",
                                            {"category": "fall", "severity": "high", "summary": "Slipped."})]
    assert done.content[1]["extra_content"] == SIG
    request = fake.requests[0]
    assert request["model"] == llm.MODEL and request["stream"] is True
    assert {t["function"]["name"] for t in request["tools"]} == {"flag_red_alert", "switch_language", "end_call"}


def test_bad_tool_json_raises_value_error(monkeypatch):
    use_fake(monkeypatch, [chunk(tool_calls=[tool_delta(0, id="c1", name="end_call", args="{oops")]),
                           chunk(finish="tool_calls")])
    with pytest.raises(ValueError):
        asyncio.run(collect(llm.stream_step("sys", [{"role": "user", "content": "bye"}])))


def test_history_converts_to_openai_messages():
    history = [
        {"role": "user", "content": "I fell"},
        {"role": "assistant", "content": [
            {"type": "text", "text": "Oh no."},
            {"type": "tool_use", "id": "c1", "name": "flag_red_alert",
             "input": {"category": "fall"}, "extra_content": SIG},
        ]},
        {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "c1", "content": "Text sent.", "is_error": False},
            {"type": "text", "text": "My hip hurts"},
        ]},
    ]
    msgs = llm.to_openai_messages("SYSTEM", history)
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "tool", "user"]
    call = msgs[2]["tool_calls"][0]
    assert call["function"] == {"name": "flag_red_alert", "arguments": '{"category": "fall"}'}
    assert call["extra_content"] == SIG and msgs[2]["content"] == "Oh no."
    assert msgs[3] == {"role": "tool", "tool_call_id": "c1", "content": "Text sent."}
    assert msgs[4]["content"] == "My hip hurts"


def test_paced_retries_rate_limits_then_succeeds():
    class RateLimitError(Exception):
        pass

    attempts, slept = [], []

    async def flaky(system, messages):
        attempts.append(1)
        if len(attempts) < 3:
            raise RateLimitError("429 quota")
        yield "ok"

    async def fake_sleep(seconds):
        slept.append(seconds)

    step = run.paced(flaky, rpm=0, waits=(1, 2, 3), sleep=fake_sleep)
    assert asyncio.run(collect(step("s", []))) == ["ok"]
    assert len(attempts) == 3 and slept == [1, 2]


def test_paced_does_not_retry_other_errors():
    async def broken(system, messages):
        raise RuntimeError("bad request")
        yield  # pragma: no cover

    with pytest.raises(RuntimeError):
        asyncio.run(collect(run.paced(broken, rpm=0)("s", [])))


def test_grok_uses_the_same_path_without_reasoning_effort(monkeypatch):
    fake = use_fake(monkeypatch, [chunk("Namaste."), chunk(finish="stop")])
    monkeypatch.setattr(llm, "PROVIDER", "grok")
    monkeypatch.setattr(llm, "EFFORT", "")
    done = asyncio.run(collect(llm.stream_step("sys", [{"role": "user", "content": "hi"}])))[-1]
    assert done.content == [{"type": "text", "text": "Namaste."}]
    assert "reasoning_effort" not in fake.requests[0]


def test_grok_client_uses_xai_key_and_url(monkeypatch):
    monkeypatch.setattr(llm, "PROVIDER", "grok")
    monkeypatch.setattr(llm, "_openai", None)
    monkeypatch.setenv("XAI_API_KEY", "test-key")
    c = llm.openai_client()
    assert str(c.base_url).rstrip("/") == llm.XAI_BASE_URL and c.api_key == "test-key"
    monkeypatch.setattr(llm, "_openai", None)


def test_groq_client_uses_groq_key_and_url(monkeypatch):
    monkeypatch.setattr(llm, "PROVIDER", "groq")
    monkeypatch.setattr(llm, "_openai", None)
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    c = llm.openai_client()
    assert str(c.base_url).rstrip("/") == llm.GROQ_BASE_URL and c.api_key == "test-key"
    monkeypatch.setattr(llm, "_openai", None)


def test_groq_sends_reasoning_none(monkeypatch):
    fake = use_fake(monkeypatch, [chunk("Hello."), chunk(finish="stop")])
    monkeypatch.setattr(llm, "PROVIDER", "groq")
    monkeypatch.setattr(llm, "EFFORT", "none")
    asyncio.run(collect(llm.stream_step("sys", [{"role": "user", "content": "hi"}])))
    assert fake.requests[0]["reasoning_effort"] == "none"
