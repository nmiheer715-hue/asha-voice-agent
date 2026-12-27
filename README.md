# Asha: an elder check-in agent that escalates

A real-time voice agent on a real phone call, built on Twilio Conversation Relay and Claude. It checks in on an older parent living alone and, when something sounds wrong, gets the family on the line.

Status: week 4. The check-in flow, red-flag alerts, the Hindi/English switch, the live family call, the weekly trend, the no-answer path, the judge demo page and live-call recovery are built and tested against a simulated Twilio; not yet tried on a real call. See `CLAUDE.md` for the plan.

## What Asha does on a call

1. Greets the person (with a consent line), asks how they feel and slept.
2. Asks about each medicine by name and time, then food and needs.
3. **Red flag** (fall, pain, dizziness, confusion, breathing trouble, missed medicine): Claude calls the `flag_red_alert` tool, which logs it and texts the family ("2nd time this week" when it repeats). Urgent flags and the first sign of feeling unwell are texted at once; missed tablets and smaller worries go together in one text after the call. Asha stays calm and keeps the person talking.
4. **Family on the line**: for a high-severity flag (fall, chest pain, breathing trouble, confusion), Asha also phones the son or daughter. When they pick up, they hear a one-sentence brief, Asha tells the elder "Ramesh is on the line now", and both are joined in a live call. If the family doesn't answer, or voicemail picks up (a message is left), Asha tells the elder gently and suggests 112 or a neighbour.
5. **Language**: if the person speaks or asks for Hindi, Claude calls `switch_language` and Twilio switches speech recognition and voice mid-call.
6. Says goodbye, then `end_call` hangs up and texts the family a summary with the weekly trend, e.g. "Last 7 days: 5 check-ins, medicines missed twice, dizziness mentioned twice."

**No answer is a red flag too.** If an outbound check-in rings out, is busy, or reaches voicemail (Asha leaves a short message), it is logged and retried after `RETRY_MINUTES`. After `CHECKIN_ATTEMPTS` tries the family gets a text: "Asha could not reach Kamala ji after 2 tries."

The same number works as a **helpline**: when the elder calls in, Asha greets them and runs the same check-in.

**When things go wrong on the call:**
- Claude slow to start? After 2.5 s Asha says "One moment." so there's no dead air.
- A turn fails or takes over 15 s? Asha says "Sorry, I didn't catch that. Could you say it again?" Two failures in a row: she apologises, hangs up, and the family is texted.
- Caller goes quiet? After 10 s: "Kamala ji, are you there?", then a second nudge. Still silent: that is treated as a high red flag, so the family is texted and phoned, and Asha stays on the line.

## Try it (judge mode)

`/try` is a public page where a judge enters their own number and gets a call as **Kamala ji, 74** (with a sample week of history, so the after-call text shows a trend). An optional second phone plays her son Ramesh and rings when Asha escalates; without it, Ramesh's alert is texted to the judge.

The judge can also type Kamala ji's health problems and up to three questions for Asha to ask, as a family would. Asha asks them in her own words, in the language of the call, and puts the answers in the text. They are cleaned, shortened and treated as topics, never as instructions.

Because the page can make calls, it is locked down: an access code (`JUDGE_CODE`, shared in the submission; empty keeps the page closed), only numbers starting with `JUDGE_ALLOWED_PREFIXES` (default `+1`), US premium numbers blocked, a consent box, a hidden bot trap, at most 3 calls per number per day and 2 minutes apart, 6 per IP per hour, `JUDGE_DAILY_CAP` in total, and every demo call capped at `JUDGE_CALL_SECONDS`. Also set Twilio's Voice geographic permissions to the same countries.

Asha escalates; it never diagnoses or gives medical advice.

## How it works

```
Phone ──► Twilio number ──POST /voice──► this server (TwiML)
                │
                └─ Conversation Relay (speech-to-text / text-to-speech)
                        ⇅ WebSocket /ws (text only)
                   this server ⇄ Claude (streamed tokens)
```

- `POST /voice`: Twilio webhook. Answers with TwiML that connects the call to Conversation Relay.
- `WS /ws`: receives the caller's transcribed speech (`prompt`), streams Claude's reply back token by token (`text`), and stops speaking when the caller interrupts (`interrupt`).
- `POST /relay-done`: the `<Connect action>` URL. When Asha hands off to the family, it moves the elder into a Twilio Conference; otherwise it hangs up (or apologises if the relay failed).
- `POST /family/answer`, `/family/status`: the family's call. Answered by a person: brief + join the Conference. Voicemail or no answer: tell Asha, who tells the elder.
- `POST /call?to=+91...`: places an outbound check-in call (with answering-machine detection). Needs the `X-Admin-Token` header.
- `POST /checkin/status`, `/checkin/amd`: the check-in's no-answer and voicemail path (retry, then text the family). Pending retries are saved in SQLite and resume after a restart.
- `GET/POST /try`: the judge demo page.

```
Elder ⇄ Conversation Relay ⇄ Asha (Claude)
   │  red flag, high ──► SMS to family + Twilio calls family
   │  family answers ──► brief ("Kamala ji said she slipped in the bathroom")
   └──────── both join Conference "asha-<call SID>" ◄──┘
```

## Run it locally

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env   # then fill it in
pytest
uvicorn app.main:app --port 8000
```

To use your own elder and family numbers, copy `profiles.example.json` to `data/profiles.json` and edit it (the `data/` folder is gitignored). Without it, Asha uses a demo profile and SMS alerts are only logged.

In a second terminal, expose the server and put the https URL in `.env` as `PUBLIC_URL`:

```powershell
ngrok http 8000
```

In the Twilio console, set your number's "A call comes in" webhook to `https://<your-ngrok-url>/voice` (HTTP POST), then call the number.

## How well it works

Results go here once they are measured: red-flag recall and false alarms from the scripted eval, and pass rate, reply time and barge-in from about 20 real phone calls. See [evals/README.md](evals/README.md) for how they are measured, and [docs/architecture.md](docs/architecture.md) for diagrams of the system and of a red flag end to end.

## Hosting

Judging needs an always-on server (not ngrok). `Dockerfile` runs one uvicorn worker (live calls are held in memory); `render.yaml` is a Render blueprint with a 1 GB disk at `/data` for the SQLite log and `profiles.json`. An always-on instance and a disk are paid on Render; any host that runs a Docker container with a persistent volume and a public https URL works. After deploying, set `PUBLIC_URL` and point the Twilio number's voice webhook at `https://<host>/voice`.

## Data handling

Asha keeps a small SQLite log per elder: red flags, call summaries, missed calls. Calls are not recorded by this app, and transcripts are not stored. Judge-mode numbers are kept only to enforce the demo limits. Text messages go only to the family number in the elder's profile.

## License

MIT, see [LICENSE](LICENSE).
