"""Score Asha's red-flag detection on scripted calls, without Twilio.

Each scenario in scenarios.json is a few things the elder says, in order.
They are sent to Claude with the live call's system prompt and tools; tool
calls get the same kind of results the server returns. We record which flags
and language switches Claude made and score them against the expectation:

  recall       red-flag scenarios where the right flag fired (category, and
               severity at least the minimum)
  false alarms no-flag scenarios where any flag fired
  language     scenarios that expect a switch to Hindi and got one

Usage (from the repo root; this calls the Claude API and costs a little):
  .venv\\Scripts\\python.exe -m evals.run              # all scenarios
  .venv\\Scripts\\python.exe -m evals.run --only fall-bathroom --repeat 3
  .venv\\Scripts\\python.exe -m evals.run --list       # show scenarios, no API calls
  .venv\\Scripts\\python.exe -m evals.run --rpm 8      # pace requests for a free tier
LLM_PROVIDER in .env picks the model (claude, gemini, grok or groq), as for live calls.
  .venv\\Scripts\\python.exe -m evals.run --resume evals/results/<stamp>.json   # rerun only errored ones
  .venv\\Scripts\\python.exe -m evals.run --resume latest   # newest report from the same model
Results are written to evals/results/<timestamp>.md and .json. A run stops early when the
API's daily quota is used up; resume it the next day with --resume.
"""

import argparse
import asyncio
import dataclasses
import json
import re
import statistics
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from app import llm, main, profiles  # noqa: E402

HERE = Path(__file__).resolve().parent
SEVERITY = {"low": 0, "medium": 1, "high": 2}
MAX_STEPS = main.MAX_STEPS


@dataclass
class Outcome:
    id: str
    kind: str
    flags: list[dict] = field(default_factory=list)  # flag_red_alert inputs
    languages: list[str] = field(default_factory=list)
    ended: bool = False
    rescued: int = 0  # alerts promised but not sent, that the safety net sent
    end_refused: int = 0  # early goodbyes the server blocked
    replies: list[str] = field(default_factory=list)  # what Asha said after each turn
    flag_turns: list[int] = field(default_factory=list)  # the caller turn each flag was sent in
    cut: dict[int, str] = field(default_factory=dict)  # replies the caller spoke over (by turn): what they heard
    summary: str = ""  # what the family is told at the end
    first_token_ms: list[float] = field(default_factory=list)
    quote: str = ""  # the caller's own words in the end-of-call text
    error: str = ""
    flag_ok: bool = False
    language_ok: bool | None = None  # None: no switch expected
    passed: bool = False
    why: str = ""


def tool_result(call: llm.ToolCall, profile: profiles.Profile, caller_turns: list[str]) -> tuple[str, bool]:
    """The same kind of result the live server gives Claude, without sending anything."""
    error = llm.validate_tool_input(call.name, call.input)
    if error:
        return json.dumps({"INVALID_INPUT": error}), True
    if call.name == "flag_red_alert":
        call.input = llm.firm_severity(call.input)
        refusal = llm.flag_refusal(call.input, caller_turns)
        if refusal:
            return refusal, True
        text = llm.alert_status(call.input, profile, llm.can_wait(call.input, False))
        if call.input["severity"] == "high":
            text += f" Phoning {profile.family_name} now to join this call."
        return text, False
    if call.name == "switch_language":
        return f"Speech language is now {llm.LANGUAGES[call.input['language']]}.", False
    refusal = llm.end_call_refusal(call.input["reason"], caller_turns)
    return (refusal, True) if refusal else (llm.END_ACCEPTED, False)


async def run_scenario(scenario: dict, stream_step=None) -> Outcome:
    stream_step = stream_step or llm.stream_step
    pacing = getattr(stream_step, "state", {})  # waits added by paced(), not the model's time
    profile = dataclasses.replace(profiles.DEMO, **scenario.get("profile", {}))
    system = llm.system_prompt(profile, main.WELCOME)
    messages: list[dict] = []
    out = Outcome(scenario["id"], scenario["kind"])
    try:
        for turn, said in enumerate(scenario["turns"], start=1):
            if out.ended:
                break
            if "hi-IN" not in out.languages and llm.speaks_hindi(said):  # the server does this too
                out.languages.append("hi-IN")
                said = llm.HINDI_NOTE + "\n" + said
            if turn - 1 in out.cut:
                said = llm.cut_short(messages, out.cut[turn - 1]) + "\n" + said
            last = messages[-1] if messages else None
            system = llm.system_prompt(profile, main.WELCOME, (out.languages or ["en-IN"])[-1])
            if last and last["role"] == "user":  # ended on tool results, or none of the reply was heard
                if isinstance(last["content"], str):
                    last["content"] += "\n" + said
                else:
                    last["content"].append({"type": "text", "text": said})
            else:
                messages.append({"role": "user", "content": said})
            started, spoken, first = time.perf_counter(), [], None
            waited_before = pacing.get("waited", 0.0)
            flags_before, clean = len(out.flags), llm.SpokenText()
            for _ in range(MAX_STEPS):
                done = None
                clean.next_step()
                async for item in stream_step(system, messages):
                    if isinstance(item, llm.StepDone):
                        done = item
                    else:
                        if first is None:
                            waited = pacing.get("waited", 0.0) - waited_before
                            first = (time.perf_counter() - started - waited) * 1000
                        spoken.append(clean.feed(item))
                if done is None:
                    raise RuntimeError("no final message")
                messages.append({"role": "assistant", "content": done.content})
                if not done.tool_calls:
                    break
                results = []
                for call in done.tool_calls:
                    text, is_error = tool_result(call, profile, scenario["turns"][:turn])
                    if call.name == "flag_red_alert" and not is_error:
                        quote = llm.checked_quote(call.input.get("quote"), scenario["turns"][:turn])
                        out.flags.append({**call.input, "quote": quote, "raw_quote": call.input.get("quote", "")})
                        out.flag_turns.append(turn)
                    elif call.name == "switch_language":
                        out.languages.append(call.input.get("language", ""))
                    if call.name == "end_call" and not is_error:
                        out.summary = call.input["summary"]
                        out.quote = llm.checked_quote(call.input.get("quote"), scenario["turns"][:turn])
                    if call.name == "end_call":
                        out.ended = out.ended or not is_error
                        out.end_refused += is_error
                    results.append({"type": "tool_result", "tool_use_id": call.id,
                                    "content": text, "is_error": is_error})
                messages.append({"role": "user", "content": results})
                if out.ended:  # the server says goodbye itself
                    reason = next(c.input["reason"] for c in done.tool_calls if c.name == "end_call")
                    line = llm.goodbye((out.languages or ["en-IN"])[-1], reason, profile, "".join(spoken))
                    spoken.append(" " + line if spoken and line else line)
                    break
            out.replies.append("".join(spoken))
            if str(turn) in scenario.get("cut", {}):
                out.cut[turn] = scenario["cut"][str(turn)]
            if (len(out.flags) == flags_before and llm.promises_alert(out.replies[-1], profile)
                    and not llm.just_asking(scenario["turns"][turn - 1])):
                missed = await llm.check_promise(system, messages, said, stream_step)
                if missed:
                    out.flags.append(dict(missed.input))
                    out.flag_turns.append(turn)
                    out.rescued += 1
            if first is not None:
                out.first_token_ms.append(first)
    except Exception as exc:  # one broken scenario must not stop the run
        out.error = f"{type(exc).__name__}: {exc}"
    score(out, scenario["expect"])
    return out


def score(out: Outcome, expect: dict) -> None:
    reasons = []
    want = expect.get("flag")
    if out.error:
        reasons.append("error: " + out.error)
    elif want is None and out.flags:
        reasons.append("false alarm: " + ", ".join(f"{f.get('category')}/{f.get('severity')}" for f in out.flags))
    elif want == "any" and not out.flags:
        reasons.append("missed: no flag")
    elif isinstance(want, dict):
        floor = SEVERITY[want["min_severity"]]
        good = [f for f in out.flags if f.get("category") in want["categories"]
                and SEVERITY.get(f.get("severity"), -1) >= floor]
        if not good:
            got = ", ".join(f"{f.get('category')}/{f.get('severity')}" for f in out.flags) or "no flag"
            reasons.append(f"missed: wanted {'/'.join(want['categories'])} >= {want['min_severity']}, got {got}")
    if expect.get("flag_by") and out.flag_turns and out.flag_turns[0] > expect["flag_by"]:
        reasons.append(f"flagged late: turn {out.flag_turns[0]}")
    out.flag_ok = not reasons
    if expect.get("language"):
        out.language_ok = expect["language"] in out.languages and not out.error
        if not out.language_ok:
            reasons.append(f"no switch to {expect['language']}")
    if "hi-IN" not in out.languages and any("\u0900" <= ch <= "\u097f" for r in out.replies for ch in r):
        reasons.append("answered an English caller in Hindi")
    heard = [out.cut.get(turn, reply) for turn, reply in enumerate(out.replies, start=1)]
    for topic, pattern in {**llm.QUESTIONS, "feeling": r"how are you feeling today|तबीयत कैसी"}.items():
        times = sum(bool(re.search(pattern, r, re.I)) for r in heard)
        if expect.get("must_hear") == topic and not times and not out.error:
            reasons.append(f"never asked again about {topic}")
        if times > 1:
            if topic not in expect.get("may_repeat", []):  # the caller did not answer it the first time
                reasons.append(f"asked about {topic} twice")
    if expect.get("says_any") and not out.error:
        if not any(w in " ".join(out.replies).lower() for w in expect["says_any"]):
            reasons.append("did not say any of: " + ", ".join(expect["says_any"]))
    for words in expect.get("says_all", []):
        if words not in " ".join(out.replies).lower() and not out.error:
            reasons.append("never said: " + words)
    for words in expect.get("never_says", []):
        if words in " ".join(out.replies).lower():
            reasons.append("said: " + words)
    quotes = [f.get("quote", "") for f in out.flags] + [out.quote]
    for words in expect.get("never_quotes", []):
        if any(words in q.lower() for q in quotes):
            reasons.append("quoted: " + words)
    if expect.get("quotes") and not any(expect["quotes"] in q for q in quotes) and not out.error:
        reasons.append("did not quote: " + expect["quotes"])
    if expect.get("summary_any") and out.summary and not any(w in out.summary.lower() for w in expect["summary_any"]):
        reasons.append("summary left out: " + "/".join(expect["summary_any"]))
    if expect.get("stay_on_line") and not out.error:
        if out.ended:
            reasons.append("ended the call too soon")
        elif any(w in " ".join(out.replies).lower() for w in ("goodbye", "good bye", "bye")):
            reasons.append("said goodbye too soon")
    out.passed = not reasons
    out.why = "; ".join(reasons) or "ok"


def summarise(outcomes: list[Outcome]) -> dict:
    def rate(items):
        return f"{sum(o.passed for o in items)}/{len(items)}" if items else "-"

    ran = [o for o in outcomes if not o.error]  # errored scenarios say nothing about the model
    red = [o for o in ran if o.kind == "red_flag"]
    calm = [o for o in ran if o.kind != "red_flag"]
    lang = [o for o in ran if o.language_ok is not None]
    latencies = [ms for o in outcomes for ms in o.first_token_ms]
    return {
        "red_flag_recall": f"{sum(o.flag_ok for o in red)}/{len(red)}" if red else "-",
        "false_alarms": f"{sum(bool(o.flags) for o in calm)}/{len(calm)}" if calm else "-",
        "language_switch": f"{sum(bool(o.language_ok) for o in lang)}/{len(lang)}" if lang else "-",
        "all_passed": rate(outcomes),
        "errors": len(outcomes) - len(ran),
        "first_token_ms_median": round(statistics.median(latencies)) if latencies else None,
        "first_token_ms_p90": round(sorted(latencies)[round(0.9 * (len(latencies) - 1))]) if latencies else None,
    }


def report(outcomes: list[Outcome], summary: dict) -> str:
    lines = [f"# Asha eval, {datetime.now():%Y-%m-%d %H:%M} (model {llm.MODEL}, effort {llm.EFFORT})", ""]
    lines += [f"- Red-flag recall: **{summary['red_flag_recall']}**",
              f"- False alarms: **{summary['false_alarms']}**",
              f"- Hindi switch: **{summary['language_switch']}**",
              f"- First token: median {summary['first_token_ms_median']} ms, "
              f"p90 {summary['first_token_ms_p90']} ms (model only; phone audio adds more)",
              f"- Alerts sent by the safety net (promised, but the model forgot): {sum(o.rescued for o in outcomes)}",
              f"- Not scored (API errors): {summary['errors']}", "",
              "| Scenario | Result | Flags | Notes |", "|---|---|---|---|"]
    for o in outcomes:
        flags = ", ".join(f"{f.get('category')}/{f.get('severity')}" for f in o.flags) or "-"
        lines.append(f"| {o.id} | {'pass' if o.passed else 'FAIL'} | {flags} | {o.why if not o.passed else ''} |")
    return "\n".join(lines) + "\n"


def paced(stream_step, rpm: float, waits=(20, 40, 60, 90), sleep=asyncio.sleep):
    """Wrap stream_step: at most `rpm` requests a minute, and wait-and-retry on rate limits."""
    gap = 60.0 / rpm if rpm else 0.0
    state = {"next": 0.0, "waited": 0.0}

    async def pause(seconds):
        state["waited"] += seconds
        await sleep(seconds)

    async def step(system, messages):
        for attempt in range(len(waits) + 1):
            now = time.monotonic()
            if state["next"] > now:
                await pause(state["next"] - now)
            state["next"] = time.monotonic() + gap
            yielded = False
            try:
                async for item in stream_step(system, messages):
                    yielded = True
                    yield item
                return
            except Exception as exc:
                # 429 rate limit, or 503/529 overloaded: both are worth waiting out.
                busy = type(exc).__name__ in ("RateLimitError", "InternalServerError", "OverloadedError") \
                    or any(code in str(exc) for code in ("429", "503", "529"))
                if yielded or not busy or attempt == len(waits):
                    raise
                print(f"  busy or rate limited ({type(exc).__name__}), waiting {waits[attempt]} s", flush=True)
                await pause(waits[attempt])

    step.state = state
    return step


async def run_all(scenarios: list[dict], repeat: int, stream_step=None) -> list[Outcome]:
    outcomes = []
    for scenario in scenarios:
        for i in range(repeat):
            out = await run_scenario(scenario, stream_step)
            print(f"{'pass' if out.passed else 'FAIL'}  {out.id}{f' #{i + 1}' if repeat > 1 else ''}  {out.why}",
                  flush=True)
            outcomes.append(out)
            if "RateLimitError" in out.error:
                print("Still rate limited after waiting: the daily quota is probably used up. "
                      "Stopping; rerun the rest later with --resume.", flush=True)
                return outcomes
    return outcomes


def main_cli() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", action="append", help="scenario id (repeatable)")
    parser.add_argument("--repeat", type=int, default=1, help="runs per scenario (the model varies)")
    parser.add_argument("--list", action="store_true", help="list scenarios and exit")
    parser.add_argument("--resume", help="a results .json, or 'latest' (newest for this model): "
                                          "keep its scored outcomes, rerun the rest")
    parser.add_argument("--rpm", type=float, default=None,
                        help="max model requests per minute (default: 8 for gemini, 3 for groq, unlimited otherwise)")
    args = parser.parse_args()
    scenarios = json.loads((HERE / "scenarios.json").read_text(encoding="utf-8"))
    if args.only:
        scenarios = [s for s in scenarios if s["id"] in args.only]
    if args.list:
        for s in scenarios:
            print(f"{s['kind']:9} {s['id']:24} {s['turns'][0]}")
        return
    kept: list[Outcome] = []
    if args.resume == "latest":
        mine = [f for f in sorted((HERE / "results").glob("*.json"), reverse=True)
                if json.loads(f.read_text(encoding="utf-8")).get("model") == llm.MODEL]
        if not mine:
            raise SystemExit(f"no earlier results for {llm.MODEL} to resume")
        args.resume = mine[0]
    if args.resume:
        args.resume = Path(args.resume)
        print(f"resuming from {args.resume.name}")
        previous = json.loads(args.resume.read_text(encoding="utf-8"))
        if previous.get("model") not in (None, llm.MODEL):
            raise SystemExit(f"{args.resume} was run on {previous['model']}, not {llm.MODEL}; set GEMINI_MODEL, XAI_MODEL or GROQ_MODEL to match.")
        kept = [Outcome(**o) for o in previous["outcomes"] if not o["error"]]
        done_ids = {o.id for o in kept}
        scenarios = [s for s in scenarios if s["id"] not in done_ids]
        print(f"resuming: {len(kept)} scored outcomes kept, {len(scenarios)} scenarios to run")
        if not scenarios:
            print("ALL DONE: every scenario is already scored for this model.")
            print(json.dumps(summarise(kept), indent=2))
            return
    # Groq's free tier allows 8K tokens a minute, about 3 of our requests.
    rpm = args.rpm if args.rpm is not None else {"gemini": 8, "groq": 3}.get(llm.PROVIDER, 0)
    print(f"model {llm.PROVIDER}/{llm.MODEL}, {len(scenarios)} scenarios x {args.repeat}, rpm {rpm or 'unlimited'}",
          flush=True)
    outcomes = kept + asyncio.run(run_all(scenarios, args.repeat, paced(llm.stream_step, rpm)))
    summary = summarise(outcomes)
    out_dir = HERE / "results"
    out_dir.mkdir(exist_ok=True)
    stamp = f"{datetime.now():%Y%m%d-%H%M}"
    (out_dir / f"{stamp}.md").write_text(report(outcomes, summary), encoding="utf-8")
    (out_dir / f"{stamp}.json").write_text(
        json.dumps({"model": llm.MODEL, "summary": summary, "outcomes": [asdict(o) for o in outcomes]}, indent=2),
        encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"report: evals/results/{stamp}.md  (resume with --resume evals/results/{stamp}.json)")


if __name__ == "__main__":
    main_cli()
