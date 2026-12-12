# Asha: an elder check-in agent that escalates

A real-time voice agent on a real phone call, built on Twilio Conversation Relay and Claude. It checks in on an older parent living alone and, when something sounds wrong, gets the family on the line.

Status: week 3. The check-in flow, red-flag alerts, the Hindi/English switch, the live family call, the weekly trend and the no-answer path are built and tested against a simulated Twilio; not yet tried on a real call. See `CLAUDE.md` for the plan.

## What Asha does on a call

1. Greets the person (with a consent line), asks how they feel and slept.
2. Asks about each medicine by name and time, then food and needs.
3. **Red flag** (fall, pain, dizziness, confusion, breathing trouble, missed medicine): Claude calls the `flag_red_alert` tool, which texts the family and logs it ("2nd time this week" when it repeats). Asha stays calm and keeps the person talking.
4. **Family on the line**: for a high-severity flag (fall, chest pain, breathing trouble, confusion), Asha also phones the son or daughter. When they pick up, they hear a one-sentence brief, Asha tells the elder "Ramesh is on the line now", and both are joined in a live call. If the family doesn't answer, or voicemail picks up (a message is left), Asha tells the elder gently and suggests 112 or a neighbour.
5. **Language**: if the person speaks or asks for Hindi, Claude calls `switch_language` and Twilio switches speech recognition and voice mid-call.
6. Says goodbye, then `end_call` hangs up and texts the family a summary with the weekly trend, e.g. "Last 7 days: 5 check-ins, medicines missed twice, dizziness mentioned twice."

**No answer is a red flag too.** If an outbound check-in rings out, is busy, or reaches voicemail (Asha leaves a short message), it is logged and retried after `RETRY_MINUTES`. After `CHECKIN_ATTEMPTS` tries the family gets a text: "Asha could not reach Kamala ji after 2 tries."

The same number works as a **helpline**: when the elder calls in, Asha greets them and runs the same check-in.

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
- `POST /checkin/status`, `/checkin/amd`: the check-in's no-answer and voicemail path (retry, then text the family).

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

## License

MIT, see [LICENSE](LICENSE).
