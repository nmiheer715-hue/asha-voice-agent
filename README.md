# Asha: an elder check-in agent that escalates

A real-time voice agent on a real phone call, built on Twilio Conversation Relay and Claude. It checks in on an older parent living alone and, when something sounds wrong, gets the family on the line.

Status: week 1, the "hello" call. See `CLAUDE.md` for the plan.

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

In a second terminal, expose the server and put the https URL in `.env` as `PUBLIC_URL`:

```powershell
ngrok http 8000
```

In the Twilio console, set your number's "A call comes in" webhook to `https://<your-ngrok-url>/voice` (HTTP POST), then call the number.

## License

MIT, see [LICENSE](LICENSE).
