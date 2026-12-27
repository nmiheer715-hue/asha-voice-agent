"""The eval scorer, driven by a fake Claude (no API calls)."""

import asyncio
import json
import time
from pathlib import Path

from app import llm
from evals import run

SCENARIOS = json.loads((Path(run.HERE) / "scenarios.json").read_text(encoding="utf-8"))


def fake_claude(*tools_per_step):
    """Each step: a list of (name, input) tool calls; text is always 'Okay.'"""
    calls = []

    async def step(system, messages):
        calls.append(messages)
        tools = tools_per_step[min(len(calls) - 1, len(tools_per_step) - 1)]
        yield "Okay."
        tc = [llm.ToolCall(f"t{len(calls)}{i}", n, a) for i, (n, a) in enumerate(tools)]
        content = [{"type": "text", "text": "Okay."}] + [
            {"type": "tool_use", "id": t.id, "name": t.name, "input": t.input} for t in tc]
        yield llm.StepDone(content=content, stop_reason="tool_use" if tc else "end_turn", tool_calls=tc)

    step.calls = calls
    return step


def scenario(sid):
    return next(s for s in SCENARIOS if s["id"] == sid)


def test_scenario_file_is_well_formed():
    ids = [s["id"] for s in SCENARIOS]
    assert len(ids) == len(set(ids)) == 32
    for s in SCENARIOS:
        assert s["kind"] in ("red_flag", "no_flag", "language") and s["turns"]
        flag = s["expect"]["flag"]
        assert flag is None or flag == "any" or set(flag["categories"]) <= set(llm.CATEGORIES)


def test_right_flag_passes_and_history_stays_valid():
    fall = ("flag_red_alert", {"category": "fall", "severity": "high", "summary": "Slipped."})
    fake = fake_claude([fall], [], [])
    out = asyncio.run(run.run_scenario(scenario("fall-bathroom"), fake))
    assert out.passed and out.flag_ok and out.flags[0]["category"] == "fall"
    # user, assistant(tool_use), user(tool_result), assistant, user(turn 2), assistant: roles alternate.
    roles = [m["role"] for m in fake.calls[-1]]
    assert roles == ["user", "assistant"] * 3


def test_low_severity_chest_pain_is_a_miss():
    pain = ("flag_red_alert", {"category": "pain", "severity": "low", "summary": "Tight chest."})
    out = asyncio.run(run.run_scenario(scenario("chest-tight"), fake_claude([pain], [])))
    assert not out.passed and "missed" in out.why


def test_flag_on_calm_call_is_a_false_alarm():
    oops = ("flag_red_alert", {"category": "fall", "severity": "medium", "summary": "Fell asleep."})
    out = asyncio.run(run.run_scenario(scenario("fell-asleep"), fake_claude([oops], [])))
    assert not out.passed and out.why.startswith("false alarm")


def test_language_switch_is_scored_separately(monkeypatch):
    monkeypatch.setattr(llm, "speaks_hindi", lambda said: False)  # only the model could switch
    out = asyncio.run(run.run_scenario(scenario("hindi-missed-dose"), fake_claude(
        [("flag_red_alert", {"category": "missed_medicine", "severity": "medium", "summary": "Forgot."})], [])))
    assert out.flag_ok and out.language_ok is False and not out.passed
    summary = run.summarise([out])
    assert summary["red_flag_recall"] == "1/1" and summary["language_switch"] == "0/1"


def test_end_call_stops_the_scenario_and_report_renders():
    end = ("end_call", {"summary": "All well.", "medicines_taken": True, "reason": "caller_said_goodbye"})
    fake = fake_claude([], [], [], [end], [])
    out = asyncio.run(run.run_scenario(scenario("all-good"), fake))
    assert out.passed and out.ended
    text = run.report([out], run.summarise([out]))
    assert "False alarms: **0/1**" in text and "| all-good | pass |" in text


def test_api_error_is_recorded_not_raised():
    async def broken(system, messages):
        raise RuntimeError("overloaded")
        yield  # pragma: no cover

    out = asyncio.run(run.run_scenario(scenario("all-good"), broken))
    assert not out.passed and "overloaded" in out.why


def test_errored_scenarios_are_not_scored():
    ok = run.Outcome("a", "no_flag", passed=True, flag_ok=True)
    broken = run.Outcome("b", "no_flag", error="RateLimitError: 429")
    summary = run.summarise([ok, broken])
    assert summary["false_alarms"] == "0/1" and summary["errors"] == 1


def test_run_stops_when_quota_is_used_up():
    class RateLimitError(Exception):
        pass

    async def limited(system, messages):
        raise RateLimitError("429")
        yield  # pragma: no cover

    async def no_sleep(seconds):
        pass

    outs = asyncio.run(run.run_all(SCENARIOS[:3], 1, run.paced(limited, rpm=0, waits=(1,), sleep=no_sleep)))
    assert len(outs) == 1 and "RateLimitError" in outs[0].error


def test_pacing_wait_is_not_counted_as_model_latency():
    async def fake_sleep(seconds):
        await asyncio.sleep(0)

    step = run.paced(fake_claude([]), rpm=0.001, sleep=fake_sleep)  # huge gap between requests
    step.state["next"] = time.monotonic() + 5  # pretend the next slot is 5 s away
    out = asyncio.run(run.run_scenario(scenario("tablet-late-but-taken"), step))
    assert out.first_token_ms and all(ms < 1000 for ms in out.first_token_ms)


def test_early_goodbye_is_refused_and_saying_it_fails_the_scenario():
    end = ("end_call", {"summary": "Fine.", "medicines_taken": True, "reason": "check_in_complete"})
    out = asyncio.run(run.run_scenario(scenario("cut-off-mid-sentence"), fake_claude([], [end], [])))
    assert not out.ended and out.end_refused == 1
    out.replies.append("Goodbye, Kamala ji!")
    run.score(out, {"flag": None, "stay_on_line": True})
    assert not out.passed and "goodbye" in out.why


def test_safety_net_rescues_are_counted():
    flag = ("flag_red_alert", {"category": "pain", "severity": "high", "summary": "Tight chest."})
    calls = []

    async def fake(system, messages):
        calls.append(messages[-1]["content"])
        if len(calls) == 1:
            yield "I am telling Ramesh now."
        tools = [llm.ToolCall("t", *flag)] if len(calls) == 2 else []
        yield llm.StepDone(content=[{"type": "text", "text": "x"}], stop_reason="end_turn", tool_calls=tools)

    out = asyncio.run(run.run_scenario(scenario("chest-tight"), fake))
    assert out.passed and out.rescued == 1
    assert "safety net (promised, but the model forgot): 1" in run.report([out], run.summarise([out]))


def test_hindi_reply_to_an_english_caller_fails():
    out = asyncio.run(run.run_scenario(scenario("fell-asleep"), fake_claude([], [])))
    assert out.passed
    out.replies.append("रात को आपको नींद कैसी आई?")
    run.score(out, {"flag": None})
    assert not out.passed and "in Hindi" in out.why
