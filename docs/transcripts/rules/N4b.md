# N4b: Broken JSON (after one retry) falls back to rules and the conversation continues

Backend `fake_invalid_json` · today 2026-12-16 · passed

**User:** Airline lost my bag on 10 Dec. TRV-2026-0077

**ClaimCheck** _(intent `provide_info` → `checklist_ready`, step `TRACKING_DOCS`)_:

(I'm in reduced mode right now, so short, direct answers work best.) I found your Travel policy TRV-2026-0077 (Globe Trotter Comprehensive). Sorry to hear that. 10 Dec 2026 is within your trip (1 Dec 2026 to 15 Dec 2026).
Here's your checklist (Travel · Baggage loss or delay · TRV-2026-0077):
- Property Irregularity Report (PIR) from the airline (TRV-6.2)
- Boarding pass (TRV-6.2)
- Flight e-ticket (TRV-6.2)
- Passport copy (front & back, with entry and exit stamps) (TRV-6.1)

Only if it applies: receipts for items over ₹10,000.

Submit documents by 9 Jan 2027 (TRV-4.1).

Which of these do you already have?
