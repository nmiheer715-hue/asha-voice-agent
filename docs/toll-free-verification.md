# Toll-free verification: draft answers

Number: +1 833 709 8344. Twilio console: Phone numbers > the number > Toll-free registration.
Personal fields (name, address, email, phone) are filled in by Miheer, not here.

## Business information
- Legal business name: your full legal name (sole proprietor, no registered company).
- Company type: **Sole proprietor**.
- Business website URL: must be live and mention Asha. Use the public GitHub repo page
  (README) or the hosted app once deployed: **https://github.com/nmiheer715-hue/asha-voice-agent**

## Use case
- Use case category: **Account notifications** (closest fit; alternatives: "Customer care").
- Estimated monthly volume: **10** (lowest tier).

**Use case description**

Asha is a voice assistant that phones an elderly person living alone for a daily wellbeing check-in
(medicines, how they feel). When the elder mentions a red flag such as a fall, chest pain or a missed
dose, Asha sends one SMS alert to a family member who signed up as the elder's contact, and after each
call it sends a short call summary. Messages go only to family contacts who enrolled the elder, and to
hackathon judges who request a demo call on our web page and tick a consent box. No marketing, no
promotions, no links to buy anything. Asha escalates and never gives medical advice.

## Sample messages (as the app sends them)
1. `Asha alert (HIGH): Kamala ji - says she fell in the bathroom this morning and her hip hurts [fall, 10:42 AM IST]. Asha does not diagnose; please check on them. Reply STOP to opt out.`
2. `Asha check-in with Kamala ji (10:45 AM IST): took morning tablets, feeling tired. Last 7 days: 5 check-ins, medicines missed once. Reply STOP to opt out.`
3. `Asha could not reach Kamala ji after 3 tries (last at 6:30 PM IST). Please check on them. Reply STOP to opt out.`

## Opt-in
- Opt-in type: **Web form**.
- Opt-in description: Family members enrol by entering their phone number for their parent's
  check-ins and agreeing to receive alerts; demo users enter their number on the Asha demo page
  and must tick a consent checkbox before any call or text. The checkbox reads:

  > I agree to receive one demo call (up to 5 minutes) and a few text messages (usually 1-3: an
  > alert and a call summary) from Asha at these numbers. Msg & data rates may apply. Reply STOP to
  > opt out, HELP for help. Consent is not a condition of any purchase.

- Opt-in proof URL: screenshot of the `/try` page with the consent box, hosted at a public URL
  in the public repo: **https://github.com/nmiheer715-hue/asha-voice-agent/blob/main/docs/img/opt-in-consent.png**
- Opt-in keywords: none (web form only). Help keyword: HELP. Opt-out: STOP (Twilio handles
  STOP/HELP replies automatically on toll-free numbers).
- Opt-in confirmation / HELP reply: `Asha: elder check-in alerts for your family. Msg & data rates may apply. Reply STOP to opt out.`
