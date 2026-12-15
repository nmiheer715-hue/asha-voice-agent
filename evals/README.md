# Testing Asha

Two kinds of test feed the numbers in the main README.

## 1. Scripted eval (Claude only, no phone)

`scenarios.json` holds 20 short calls: 12 where something is wrong (fall, chest pain, breathlessness, missed dose, dizziness, confusion, a fall mentioned late and played down, a three-day headache, not eating, two in Hindi, a neighbour answering), 6 where nothing is (including traps like "I fell asleep" and "my friend fell"), and 2 that should switch to Hindi.

```powershell
.venv\Scripts\python.exe -m evals.run --list
.venv\Scripts\python.exe -m evals.run --repeat 3
```

This calls the Claude API (about 20 to 60 short conversations, a few US cents to a dollar or so depending on the model). It prints red-flag recall, false alarms, Hindi switching and Claude's first-token time, and writes a report to `evals/results/` (gitignored; copy the summary into the README).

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
