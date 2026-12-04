# Synthetic data

Everything in this folder is invented for a university assignment. The insurer
("Group 23 Assurance (fictional)"), people, vehicles, hospitals and policy wording are not real.
The rules are simplified and inspired by common Indian insurance practice; they are not real
policy wording and must not be relied on for any real claim.

| File | What it holds | Read by |
|---|---|---|
| `rules.yaml` | Covers, slots, document catalogue and one block per claim type (10 types): required cover, `ask_for` slots, eligibility checks, conditional documents, deadlines and the clause behind each rule | rules engine, NLU enums, response templates |
| `policies.json` | 15 policy records, each built to trigger one behaviour | policy service |
| `network_hospitals.json` | 10 hospitals (8 network, 2 non-network) with aliases | rules engine, NLU |
| `policy_wording/{health,motor,travel}.md` | 40 numbered clauses (`### HLT-4.1 Title`) | retriever, citations |

`tests/unit/test_data_integrity.py` checks that these files agree with each other (every
document, slot, cover and clause that a rule names exists).

## Policies and what they exercise

| Policy | Line / cover | Profile | Exercises |
|---|---|---|---|
| HLT-2026-0042 | Health, family floater | Active Apr 2026 - Mar 2027 | UC1 cashless, UC5 reimbursement |
| HLT-2025-0107 | Health, individual | Expired 14 Oct 2026 | Claim after expiry is refused (HLT-3.3) |
| HLT-2026-0215 | Health, individual | Started 20 Nov 2026 | 30-day waiting period (HLT-3.1) |
| HLT-2026-0388 | Health, individual | Active | Day-care and variant scenarios |
| HLT-2026-0731 | Health, family floater | Active | Variant scenarios |
| MOT-2026-0311 | Motor, comprehensive car | Active | UC2 accident then theft |
| MOT-2026-0158 | Motor, third-party only bike | Active | UC3 theft not covered (MOT-2.1) |
| MOT-2026-0477 | Motor, standalone own damage | Active | Third-party claim not covered (MOT-2.3) |
| MOT-2026-0702 | Motor, comprehensive scooter | Active | Variant scenarios |
| MOT-2025-0920 | Motor, comprehensive | Expired 30 Sep 2026 | Claim after expiry is refused (MOT-1.2) |
| MOT-2026-0555 | Motor, comprehensive | Cancelled 1 Aug 2026 | Cancelled policy |
| TRV-2026-0077 | Travel, comprehensive | Thailand, 1-15 Dec 2026 | UC4 baggage, incident must be within the trip; passport loss |
| TRV-2026-0123 | Travel, medical only | Schengen, 20 Nov - 20 Dec 2026 | Baggage not covered (TRV-2.4); medical claim |
| TRV-2026-0150 | Travel, comprehensive | Singapore, Jan 2027 | Trip cancellation before departure |
| TRV-2026-0031 | Travel, comprehensive | UAE, Oct 2026 (over) | Incident outside trip dates (TRV-1.1) |

## Dates

Eligibility depends on "today" (for example, an incident date cannot be in the future). Tests
and scenarios fix today with `CLAIMCHECK_TODAY` or a per-scenario `today:` value so results
never change with the calendar. The use cases assume today is 6 Dec 2026, except UC4, which
happens after the bag was lost on 10 Dec (today 16 Dec 2026).

## Key rules at a glance

| Claim type | Asks for | Conditional documents | Deadline |
|---|---|---|---|
| health.cashless | hospital, admission date | none; non-network hospital → offer reimbursement | pre-auth 2 days before admission |
| health.reimbursement | hospital, discharge date, amount | KYC + cancelled cheque if > ₹1,00,000 | 30 days from discharge |
| health.day_care | procedure date, amount | KYC + cancelled cheque if > ₹1,00,000 | 30 days from procedure |
| motor.own_damage | incident date, third party involved?, drivable? | FIR if third party; towing receipt if not drivable | 30 days; notice within 48 h |
| motor.theft | incident date, FIR filed? | "file FIR first" action if not filed; non-traceable certificate at final stage | FIR within 48 h; 30 days |
| motor.third_party | incident date, anyone injured? | FIR if injury | 30 days; notice within 48 h |
| travel.baggage | incident date, lost or delayed | emergency purchase receipts if delayed; item receipts optional | 30 days |
| travel.medical | incident date, admitted? | discharge summary if admitted | 30 days |
| travel.trip_cancellation | cancellation date, reason | certificate / proof / visa letter by reason; "other" not covered | 30 days |
| travel.passport_loss | incident date, reported to police? | local police report if reported; "report to the police first" action if not | police report within 24 h; 30 days |
