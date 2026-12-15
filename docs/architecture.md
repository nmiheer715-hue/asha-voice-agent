# Architecture

Asha is one Python service (FastAPI) between Twilio and Claude. Twilio handles the phone network, speech-to-text and text-to-speech; the service only ever exchanges text.

```mermaid
flowchart LR
    elder["Elder's phone<br/>(any phone, even a landline)"]
    family["Son / daughter's phone"]
    judge["Judge's browser<br/>/try page"]
    subgraph twilio["Twilio"]
        num["US phone number"]
        cr["Conversation Relay<br/>Deepgram STT · ElevenLabs TTS<br/>en-IN / hi-IN"]
        conf["Conference<br/>asha-&lt;call SID&gt;"]
        sms["Programmable SMS"]
    end
    subgraph app["Asha service (FastAPI)"]
        ws["/ws relay session<br/>turn-taking, barge-in,<br/>silence nudges, fallbacks"]
        hooks["Webhooks<br/>/voice /relay-done<br/>/family/* /checkin/*"]
        db[("SQLite<br/>events · retries · demo limits")]
    end
    claude["Claude (Anthropic API)<br/>streamed replies + tools:<br/>flag_red_alert · switch_language · end_call"]

    elder <-->|voice| num
    num --> cr
    cr <-->|"text over WebSocket"| ws
    ws <-->|"streaming"| claude
    hooks <--> twilio
    ws --> db
    hooks --> db
    sms -->|alert, summary + weekly trend| family
    conf <-->|voice| family
    conf <-->|voice| elder
    judge -->|"places a demo call"| hooks
```

## A red flag, step by step

```mermaid
sequenceDiagram
    participant E as Elder
    participant T as Twilio
    participant A as Asha service
    participant C as Claude
    participant F as Family
    E->>T: "I slipped in the bathroom"
    T->>A: prompt (transcript)
    A->>C: conversation so far
    C-->>A: flag_red_alert(fall, high, "She slipped in the bathroom.")
    A->>T: SMS to family
    A->>T: call family (with answering-machine detection)
    A->>C: tool result: text sent, phoning Ramesh
    C-->>A: "I'm getting Ramesh on the line. Are you safe right now?"
    A->>T: text tokens (spoken as they stream)
    T->>F: phone rings
    F->>T: answers (human)
    T->>A: /family/answer
    A-->>T: Say one-line brief, then join Conference
    A->>T: "Ramesh is on the line now" + end relay (handoff: family-conference)
    T->>A: /relay-done
    A-->>T: join Conference
    E-->>F: talking live
```

If the family doesn't answer or voicemail picks up, Asha is told and tells the elder gently, suggesting 112 or a neighbour. If the elder doesn't answer a check-in, the call is logged and retried; after the last try the family is texted.

## Design choices

- **Conversation Relay, not raw media streams**: Twilio does speech recognition, voice and interruption detection, so the service handles text only and stays small.
- **Claude decides what is a red flag; code decides what happens**: the model calls `flag_red_alert` with a category and severity; the server sends the SMS, places the family call and joins the conference deterministically.
- **Every failure has a spoken path**: slow model (filler line), failed turn (ask again), repeated failure (apologise, hang up, text family), silence (nudge twice, then escalate).
- **Escalates, never diagnoses**: the prompt forbids medical advice; alerts quote what the person said.
