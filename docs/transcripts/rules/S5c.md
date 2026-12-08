# S5c: UC5 variant, amount written as "1.45 lakh"

Backend `rules` · today 2026-12-06 · passed

**User:** Can I get cashless at City Care Clinic? Policy HLT-2026-0042.

**ClaimCheck** _(intent `provide_info` → `propose_switch`, step `CONFIRMING`)_:

I found your Health policy HLT-2026-0042 (Family Shield 5L). City Care Clinic isn't in our network, so cashless treatment isn't possible there. You can make a reimbursement hospitalisation claim instead. Shall I switch to that?

**User:** ok switch. discharged 2 dec, bill 1.45 lakh

**ClaimCheck** _(intent `confirm` → `checklist_ready`, step `TRACKING_DOCS`)_:

OK, I've switched this to a reimbursement hospitalisation claim. Your family floater health cover covers reimbursement hospitalisation.
Here's your checklist (Health · Reimbursement hospitalisation · HLT-2026-0042):
- Completed claim form (HLT-5.2)
- Discharge summary (HLT-5.2)
- Final itemised hospital bill (HLT-5.2)
- Payment receipts (HLT-5.2)
- Investigation and lab reports (HLT-5.2)
- Doctor's prescriptions (HLT-5.2)
- Photo ID of the insured (Aadhaar, PAN or passport) (HLT-5.2)
- KYC documents (PAN card and address proof) (HLT-5.3)
- Cancelled cheque (for bank transfer) (HLT-5.3)

Because the claim is over ₹1,00,000, you'll also need: KYC documents and cancelled cheque.

Submit documents by 1 Jan 2027 (HLT-4.2).

Which of these do you already have?
