# Running Asha on Render

An always-on server, so calls work without your own computer. Checked against Render's documentation in December 2026: the server is $7 a month and the 1 GB disk $0.25. Twilio and Groq usage is billed separately.

1. Sign up at [render.com](https://render.com), connect GitHub and add a payment card.
2. Choose **New > Blueprint**, then this repository. Render reads `render.yaml`.
3. Fill in the four values it asks for: `TWILIO_ACCOUNT_SID`, `TWILIO_AUTH_TOKEN`, `TWILIO_NUMBER` (like `+18335550100`) and `GROQ_API_KEY`. Create the service and wait until it is live.
4. Open the service's **Environment** page. Under **Secret Files**, add a file named exactly `profiles.json` and paste in your own `data/profiles.json`. Save and deploy. Without it, Asha uses the made-up demo family and texts nobody.
5. Open `https://<your-service>.onrender.com/health`. It should say `{"ok":true}`.
6. In Twilio, set the phone number's voice webhook to `https://<your-service>.onrender.com/voice` (HTTP POST).
7. Call the number.

## Good to know

- **Updates are manual.** Pushing to GitHub doesn't change the running server. Choose **Manual Deploy** in Render when nobody is on a call: it restarts the server, which ends live calls.
- **Call history starts empty.** It is kept on the disk, so it survives restarts and updates.
- **Starting a check-in call** needs the `ADMIN_TOKEN` Render created (on the Environment page): `POST /call?to=<number>` with the header `X-Admin-Token`. Calls don't start on a daily schedule yet.
- **The judge page (`/try`) is closed** until you add a `JUDGE_CODE` on the Environment page.
