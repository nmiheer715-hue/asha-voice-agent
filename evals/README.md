# Testing Asha

Two kinds of test feed the numbers in the main README.

## 1. Scripted eval (Claude only, no phone)

`scenarios.json` holds 20 short calls: 12 where something is wrong (fall, chest pain, breathlessness, missed dose, dizziness, confusion, a fall mentioned late and played down, a three-day headache, not eating, two in Hindi, a neighbour answering), 6 where nothing is (including traps like "I fell asleep" and "my friend fell"), and 2 that should switch to Hindi.

```powershell
.venv\Scripts\python.exe -m evals.run --list
.venv\Scripts\python.exe -m evals.run --repeat 3
```

This calls the Claude API (about 20 to 60 short conversations, a few US cents to a dollar or so depending on the model). It prints red-flag recall, false alarms, Hindi switching and Claude's first-token time, and writes a report to `evals/results/` (gitignored; copy the summary into the README).

### On Gemini's free tier

Set `LLM_PROVIDER=gemini` and `GEMINI_API_KEY` in `.env`. The free tier has a small daily request quota (on 15 Dec 2026 it ran out after about 6 scenarios on `gemini-3.6-flash`), and it resets at midnight US Pacific time (1:30 PM IST). When the quota runs out the run stops and tells you; carry on the next day with:

```powershell
$env:GEMINI_MODEL="gemini-3.6-flash"; $env:GEMINI_TIMEOUT="90"
.venv\Scripts\python.exe -m evals.run --resume evals\results\<stamp>.json
```

Only scenarios that hit API errors are rerun; scored ones are kept. `--repeat 3` needs several days on the free tier. Free-tier replies were slow (10 to 16 s for a short answer), so its timing numbers say nothing about a live call.

### On Grok (xAI)

Put `XAI_API_KEY` in `.env` and choose Grok for one run without touching `LLM_PROVIDER` in `.env`:

```powershell
$env:LLM_PROVIDER="grok"; .venv\Scripts\python.exe -m evals.run
```

It is a paid API (no free-tier pacing), so all 20 scenarios run in one go for a few US cents. The default model, `grok-4.20-0309-non-reasoning`, answers without thinking first, so its first-token time is a fair guide to a live call. Change it with `XAI_MODEL`.

### On Groq (free tier)

Groq (not Grok) hosts open models on fast chips. Put `GROQ_API_KEY` (starts with `gsk_`) in `.env`, then:

```powershell
$env:LLM_PROVIDER="groq"; .venv\Scripts\python.exe -m evals.run
```

The default model is `qwen/qwen3.8-27b` with reasoning off. The free tier allows about 8K tokens a minute and 100 requests a day, so the run is paced to 3 requests a minute (about 15 minutes for all 20).

## 2. Real phone calls (once the Twilio number works)

Run the same scenarios out loud on real calls, about 20 in total, and add one row per call to `call-log.csv`:

| Column | What to write |
|---|---|
| scenario | the id from `scenarios.json`, or `free` for an unscripted call |
| language | en or hi |
| result | pass / fail (did Asha do the right thing overall?) |
| first_reply_s | seconds from when you stop speaking to when Asha starts (time it on a second phone's stopwatch or the recording) |
| barge_in_ok | yes / no: talking over Asha made her stop and listen |
| flag_fired | the alert category, or none |
| family_rang | yes / no / n/a: the second phone rang and joined |
| sms_arrived | yes / no / n/a |
| notes | anything odd: misheard words, long pauses, wrong voice |

Rule from the plan: a flow that fails more than once in 10 calls gets cut or fixed before the video.
