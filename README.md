# Asha: an elder check-in agent that escalates

A real-time voice agent on a real phone call, built on Twilio Conversation Relay and Claude. It checks in on an older parent living alone and, when something sounds wrong, gets the family on the line.

Status: week 2. The check-in flow, red-flag SMS alerts and the Hindi/English switch are built and tested against a simulated Twilio; not yet tried on a real call. See `CLAUDE.md` for the plan.

## What Asha does on a call

1. Greets the person (with a consent line), asks how they feel and slept.
2. Asks about each medicine by name and time, then food and needs.
3. **Red flag** (fall, pain, dizziness, confusion, breathing trouble, missed medicine): Claude calls the `flag_red_alert` tool, which texts the family and logs it. Asha stays calm and keeps the person talking.
4. **Language**: if the person speaks or asks for Hindi, Claude calls `switch_language` and Twilio switches speech recognition and voice mid-call.
5. Says goodbye, then `end_call` logs a summary for the family and hangs up.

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
- `POST /call?to=+91...`: places an outbound check-in call. Needs the `X-Admin-Token` header.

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
