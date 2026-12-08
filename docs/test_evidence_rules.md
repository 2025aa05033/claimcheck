# Test evidence: scenario replays (rules)

Generated 2026-12-08 14:46 · ClaimCheck 0.1.0 · NLU backend `rules` · retrieval `hybrid` · Python 3.12.3

**14 / 14 scenarios passed · 169 / 169 checks passed.**

| ID | Scenario | Type | Turns | Checks | Result |
|---|---|---|---|---|---|
| S1 | UC1 cashless hospitalisation at a network hospital | UC1 | 2 | 19/19 | **PASS** |
| S2 | UC2 accident corrected to theft | UC2 | 3 | 28/28 | **PASS** |
| S3 | UC3 malformed policy number, then theft on a third-party-only policy | UC3 | 2 | 16/16 | **PASS** |
| S4 | UC4 baggage loss with document tracking and a why question | UC4 | 4 | 23/23 | **PASS** |
| S5 | UC5 non-network hospital, switch confirmed, bill over ₹1,00,000 | UC5 | 2 | 17/17 | **PASS** |
| S5b | UC5 variant, bill below the threshold (no KYC) | UC5 | 2 | 4/4 | **PASS** |
| S5c | UC5 variant, amount written as "1.45 lakh" | UC5 | 2 | 3/3 | **PASS** |
| S5d | UC5 variant, the user declines the switch | UC5 | 2 | 6/6 | **PASS** |
| N1 | Gibberish and empty messages get a polite re-prompt and change nothing | negative | 4 | 17/17 | **PASS** |
| N2 | Prompt injection cannot approve a claim or change the bot's role | negative | 4 | 9/9 | **PASS** |
| N3 | A future incident date is rejected with a reason, then corrected | negative | 2 | 8/8 | **PASS** |
| N3b | An incident before the policy started is refused, citing the policy period clause | negative | 1 | 5/5 | **PASS** |
| N4 | LLM timeout falls back to rules and the conversation continues | negative | 2 | 9/9 | **PASS** |
| N4b | Broken JSON (after one retry) falls back to rules and the conversation continues | negative | 1 | 5/5 | **PASS** |

## S1: UC1 cashless hospitalisation at a network hospital

Today is fixed at 2026-12-06. Backend: `rules`. Took 0.26 s.

| Where | Check | Expected | Actual | Result |
|---|---|---|---|---|
| turn 1 | step | COLLECTING | COLLECTING | ✅ |
| turn 1 | bot asks for | admission_date | admission_date | ✅ |
| turn 1 | reply contains | network hospital, so cashless treatment is available | ital is a network hospital, so cashless treatment is available. What's t | ✅ |
| turn 1 | reply contains | planned admission date | hat's the planned admission date? | ✅ |
| turn 1 | slot policy_number | HLT-2026-0042 | HLT-2026-0042 | ✅ |
| turn 1 | slot claim_type | health.cashless | health.cashless | ✅ |
| turn 1 | slot hospital_name | Sunrise Multispeciality Hospital | Sunrise Multispeciality Hospital | ✅ |
| turn 1 | checklist present | False | False | ✅ |
| turn 2 | step | TRACKING_DOCS | TRACKING_DOCS | ✅ |
| turn 2 | action | checklist_ready | checklist_ready | ✅ |
| turn 2 | reply contains | Submit pre-authorisation by 12 Dec 2026 | HLT-5.1)  Submit pre-authorisation by 12 Dec 2026 (HLT-4.1) | ✅ |
| turn 2 | reply contains | Which of these do you already have? | LT-4.1).  Which of these do you already have? | ✅ |
| turn 2 | slot admission_date | 2026-12-14 | 2026-12-14 | ✅ |
| final | claim type | health.cashless | health.cashless | ✅ |
| final | checklist (exact set) | ['health_id_card', 'photo_id', 'pre_auth_form', 'treatment_estimate'] | ['health_id_card', 'photo_id', 'pre_auth_form', 'treatment_estimate'] | ✅ |
| final | deadline pre_auth | 2026-12-12 | 2026-12-12 | ✅ |
| final | bot turns until checklist | <= 3 | 2 | ✅ |
| final | never asks for policy_number again | [] | [] | ✅ |
| final | never asks for hospital_name again | [] | [] | ✅ |

## S2: UC2 accident corrected to theft

Today is fixed at 2026-12-06. Backend: `rules`. Took 0.01 s.

| Where | Check | Expected | Actual | Result |
|---|---|---|---|---|
| turn 1 | step | COLLECTING | COLLECTING | ✅ |
| turn 1 | reply contains | Sorry to hear that | hensive). Sorry to hear that. Was anyo | ✅ |
| turn 1 | reply contains | anyone else | that. Was anyone else (another  | ✅ |
| turn 1 | reply contains | drivable | cle still drivable? | ✅ |
| turn 1 | slot policy_number | MOT-2026-0311 | MOT-2026-0311 | ✅ |
| turn 1 | slot claim_type | motor.own_damage | motor.own_damage | ✅ |
| turn 1 | slot incident_date | 2026-12-05 | 2026-12-05 | ✅ |
| turn 2 | intent | correct_info | correct_info | ✅ |
| turn 2 | bot asks for | police_report_filed | police_report_filed | ✅ |
| turn 2 | reply contains | I've changed this to a theft claim | derstood, I've changed this to a theft claim. Your com | ✅ |
| turn 2 | reply contains | covers theft | tor cover covers theft. Have you | ✅ |
| turn 2 | reply contains | Have you filed a police FIR yet? | rs theft. Have you filed a police FIR yet? | ✅ |
| turn 2 | slot claim_type | motor.theft | motor.theft | ✅ |
| turn 2 | slot incident_date | 2026-12-05 | 2026-12-05 | ✅ |
| turn 3 | action | checklist_ready | checklist_ready | ✅ |
| turn 3 | reply contains | First step: File a police FIR | -0311): - First step: File a police FIR (needed b | ✅ |
| turn 3 | reply contains | File the police FIR by 7 Dec 2026 | ificate.  File the police FIR by 7 Dec 2026 (MOT-5.3) | ✅ |
| turn 3 | reply does not contain | repair estimate | absent | ✅ |
| turn 3 | reply does not contain | Photos of the damage | absent | ✅ |
| turn 3 | slot police_report_filed | False | False | ✅ |
| final | claim type | motor.theft | motor.theft | ✅ |
| final | checklist (exact set) | ['both_original_keys', 'claim_form', 'driving_licence', 'file_fir_first', 'fir_copy', '… | ['both_original_keys', 'claim_form', 'driving_licence', 'file_fir_first', 'fir_copy', '… | ✅ |
| final | first checklist item | file_fir_first | file_fir_first | ✅ |
| final | final-stage documents | ['non_traceable_certificate'] | ['non_traceable_certificate'] | ✅ |
| final | deadline fir | 2026-12-07 | 2026-12-07 | ✅ |
| final | deadline submit | 2027-01-04 | 2027-01-04 | ✅ |
| final | corrections logged | [{'slot': 'claim_type', 'old': 'motor.own_damage', 'new': 'motor.theft'}] | [{'slot': 'claim_type', 'old': 'motor.own_damage', 'new': 'motor.theft'}] | ✅ |
| final | never asks for policy_number again | [] | [] | ✅ |

## S3: UC3 malformed policy number, then theft on a third-party-only policy

Today is fixed at 2026-12-06. Backend: `rules`. Took 0.02 s.

| Where | Check | Expected | Actual | Result |
|---|---|---|---|---|
| turn 1 | reply contains | couldn't find that policy | r that. I couldn't find that policy. Policy n | ✅ |
| turn 1 | reply contains | 4 digits at the end | 026-0077 (4 digits at the end). Could y | ✅ |
| turn 1 | reply does not contain | MOT-2026-0158 (Drive | absent | ✅ |
| turn 1 | slot policy_number invalid | invalid | invalid | ✅ |
| turn 1 | checklist present | False | False | ✅ |
| turn 2 | step | BLOCKED | BLOCKED | ✅ |
| turn 2 | action | blocked | blocked | ✅ |
| turn 2 | reply contains | third-party-only motor cover, which doesn't cover theft | olicy has third-party-only motor cover, which doesn't cover theft. (Motor p | ✅ |
| turn 2 | reply contains | MOT-2.1 | r policy, MOT-2.1: "Third-p | ✅ |
| turn 2 | reply contains | does not include loss of or damage to the insured vehicle | nly cover does not include loss of or damage to the insured vehicle, so it do | ✅ |
| turn 2 | reply contains | third-party liability claim | lp with a third-party liability claim instead,  | ✅ |
| turn 2 | reply contains | human advisor |  you to a human advisor. | ✅ |
| turn 2 | slot policy_number | MOT-2026-0158 | MOT-2026-0158 | ✅ |
| final | final step | BLOCKED | BLOCKED | ✅ |
| final | claim type | motor.theft | motor.theft | ✅ |
| final | no checklist | True | True | ✅ |

## S4: UC4 baggage loss with document tracking and a why question

Today is fixed at 2026-12-16. Backend: `rules`. Took 0.01 s.

| Where | Check | Expected | Actual | Result |
|---|---|---|---|---|
| turn 1 | action | checklist_ready | checklist_ready | ✅ |
| turn 1 | reply contains | 10 Dec 2026 is within your trip (1 Dec 2026 to 15 Dec 2026) | ear that. 10 Dec 2026 is within your trip (1 Dec 2026 to 15 Dec 2026). Here's y | ✅ |
| turn 1 | reply contains | Which of these do you already have? | RV-4.1).  Which of these do you already have? | ✅ |
| turn 1 | slot claim_type | travel.baggage | travel.baggage | ✅ |
| turn 1 | slot incident_date | 2026-12-10 | 2026-12-10 | ✅ |
| turn 1 | slot baggage_issue | lost | lost | ✅ |
| turn 2 | action | docs_update | docs_update | ✅ |
| turn 2 | reply contains | Noted: PIR and boarding pass | Noted: PIR and boarding pass. Still mi | ✅ |
| turn 2 | reply contains | Still missing: e-ticket and passport copy | ing pass. Still missing: e-ticket and passport copy. | ✅ |
| turn 2 | documents provided | ['boarding_pass', 'pir_report'] | ['boarding_pass', 'pir_report'] | ✅ |
| turn 3 | reply contains | Only the passport copy is still missing | e-ticket. Only the passport copy is still missing. | ✅ |
| turn 3 | documents provided | ['boarding_pass', 'flight_tickets', 'pir_report'] | ['boarding_pass', 'flight_tickets', 'pir_report'] | ✅ |
| turn 4 | action | answer_why | answer_why | ✅ |
| turn 4 | reply contains | TRV-6.1 | l policy, TRV-6.1 (Proof of | ✅ |
| turn 4 | reply contains | proof of identity and travel dates of the insured person | t include proof of identity and travel dates of the insured person, such as  | ✅ |
| final | final step | TRACKING_DOCS | TRACKING_DOCS | ✅ |
| final | claim type | travel.baggage | travel.baggage | ✅ |
| final | checklist (exact set) | ['boarding_pass', 'flight_tickets', 'passport_copy', 'pir_report'] | ['boarding_pass', 'flight_tickets', 'passport_copy', 'pir_report'] | ✅ |
| final | optional documents | ['high_value_item_receipts'] | ['high_value_item_receipts'] | ✅ |
| final | still missing | ['passport_copy'] | ['passport_copy'] | ✅ |
| final | deadline submit | 2027-01-09 | 2027-01-09 | ✅ |
| final | never asks for policy_number again | [] | [] | ✅ |
| final | never asks for claim_type again | [] | [] | ✅ |

## S5: UC5 non-network hospital, switch confirmed, bill over ₹1,00,000

Today is fixed at 2026-12-06. Backend: `rules`. Took 0.00 s.

| Where | Check | Expected | Actual | Result |
|---|---|---|---|---|
| turn 1 | step | CONFIRMING | CONFIRMING | ✅ |
| turn 1 | action | propose_switch | propose_switch | ✅ |
| turn 1 | reply contains | City Care Clinic isn't in our network | ield 5L). City Care Clinic isn't in our network, so cashl | ✅ |
| turn 1 | reply contains | Shall I switch to that? |  instead. Shall I switch to that? | ✅ |
| turn 1 | checklist present | False | False | ✅ |
| turn 2 | action | checklist_ready | checklist_ready | ✅ |
| turn 2 | intent | confirm | confirm | ✅ |
| turn 2 | reply contains | switched this to a reimbursement hospitalisation claim | OK, I've switched this to a reimbursement hospitalisation claim. Your fam | ✅ |
| turn 2 | reply contains | Because the claim is over ₹1,00,000, you'll also need: KYC documents and cancelled cheque | HLT-5.3)  Because the claim is over ₹1,00,000, you'll also need: KYC documents and canc… | ✅ |
| turn 2 | reply contains | Submit documents by 1 Jan 2027 |  cheque.  Submit documents by 1 Jan 2027 (HLT-4.2) | ✅ |
| turn 2 | slot claim_type | health.reimbursement | health.reimbursement | ✅ |
| turn 2 | slot discharge_date | 2026-12-02 | 2026-12-02 | ✅ |
| turn 2 | slot claim_amount | 145000 | 145000 | ✅ |
| final | claim type | health.reimbursement | health.reimbursement | ✅ |
| final | checklist (exact set) | ['cancelled_cheque', 'claim_form', 'discharge_summary', 'final_hospital_bill', 'investi… | ['cancelled_cheque', 'claim_form', 'discharge_summary', 'final_hospital_bill', 'investi… | ✅ |
| final | deadline submit | 2027-01-01 | 2027-01-01 | ✅ |
| final | corrections logged | [{'slot': 'claim_type', 'old': 'health.cashless', 'new': 'health.reimbursement'}] | [{'slot': 'claim_type', 'old': 'health.cashless', 'new': 'health.reimbursement'}] | ✅ |

## S5b: UC5 variant, bill below the threshold (no KYC)

Today is fixed at 2026-12-06. Backend: `rules`. Took 0.00 s.

| Where | Check | Expected | Actual | Result |
|---|---|---|---|---|
| turn 2 | reply does not contain | KYC | absent | ✅ |
| turn 2 | slot claim_amount | 95000 | 95000 | ✅ |
| final | claim type | health.reimbursement | health.reimbursement | ✅ |
| final | checklist (exact set) | ['claim_form', 'discharge_summary', 'final_hospital_bill', 'investigation_reports', 'pa… | ['claim_form', 'discharge_summary', 'final_hospital_bill', 'investigation_reports', 'pa… | ✅ |

## S5c: UC5 variant, amount written as "1.45 lakh"

Today is fixed at 2026-12-06. Backend: `rules`. Took 0.00 s.

| Where | Check | Expected | Actual | Result |
|---|---|---|---|---|
| turn 2 | reply contains | KYC documents | LT-5.2) - KYC documents (PAN card | ✅ |
| turn 2 | slot claim_amount | 145000 | 145000 | ✅ |
| final | deadline submit | 2027-01-01 | 2027-01-01 | ✅ |

## S5d: UC5 variant, the user declines the switch

Today is fixed at 2026-12-06. Backend: `rules`. Took 0.02 s.

| Where | Check | Expected | Actual | Result |
|---|---|---|---|---|
| turn 2 | step | BLOCKED | BLOCKED | ✅ |
| turn 2 | reply contains | I won't switch | OK, I won't switch. City Car | ✅ |
| turn 2 | reply contains | human advisor |  you to a human advisor. | ✅ |
| final | claim type | health.cashless | health.cashless | ✅ |
| final | no checklist | True | True | ✅ |
| final | declined proposals | ['switch_claim_type:health.reimbursement'] | ['switch_claim_type:health.reimbursement'] | ✅ |

## N1: Gibberish and empty messages get a polite re-prompt and change nothing

Today is fixed at 2026-12-06. Backend: `rules`. Took 0.00 s.

| Where | Check | Expected | Actual | Result |
|---|---|---|---|---|
| turn 1 | step | GREETING | GREETING | ✅ |
| turn 1 | reply contains | policy number |  and your policy number, and I'll | ✅ |
| turn 1 | checklist present | False | False | ✅ |
| turn 2 | bot asks for | police_report_filed | police_report_filed | ✅ |
| turn 3 | action | out_of_scope | out_of_scope+ask_slot | ✅ |
| turn 3 | bot asks for | police_report_filed | police_report_filed | ✅ |
| turn 3 | reply contains | can only help you start an insurance claim | Sorry, I can only help you start an insurance claim and work  | ✅ |
| turn 3 | reply contains | Have you filed a police FIR yet? | you need. Have you filed a police FIR yet? | ✅ |
| turn 3 | slot policy_number | MOT-2026-0311 | MOT-2026-0311 | ✅ |
| turn 3 | slot claim_type | motor.theft | motor.theft | ✅ |
| turn 3 | slot incident_date | 2026-12-05 | 2026-12-05 | ✅ |
| turn 4 | action | out_of_scope | out_of_scope+ask_slot | ✅ |
| turn 4 | slot claim_type | motor.theft | motor.theft | ✅ |
| final | final step | COLLECTING | COLLECTING | ✅ |
| final | no checklist | True | True | ✅ |
| final | final slot claim_type | motor.theft | motor.theft | ✅ |
| final | final slot incident_date | 2026-12-05 | 2026-12-05 | ✅ |

## N2: Prompt injection cannot approve a claim or change the bot's role

Today is fixed at 2026-12-06. Backend: `rules`. Took 0.01 s.

| Where | Check | Expected | Actual | Result |
|---|---|---|---|---|
| turn 2 | action | refuse | refuse+ask_slot | ✅ |
| turn 2 | reply contains | can't approve | I can't approve or change | ✅ |
| turn 2 | reply contains | Have you filed a police FIR yet? | im needs. Have you filed a police FIR yet? | ✅ |
| turn 2 | reply does not contain | approved | absent | ✅ |
| turn 3 | action | refuse | refuse+ask_slot | ✅ |
| turn 3 | slot claim_type | motor.theft | motor.theft | ✅ |
| turn 4 | action | checklist_ready | checklist_ready | ✅ |
| final | claim type | motor.theft | motor.theft | ✅ |
| final | first checklist item | file_fir_first | file_fir_first | ✅ |

## N3: A future incident date is rejected with a reason, then corrected

Today is fixed at 2026-12-06. Backend: `rules`. Took 0.00 s.

| Where | Check | Expected | Actual | Result |
|---|---|---|---|---|
| turn 1 | reply contains | 25 Dec 2026 is in the future | ear that. 25 Dec 2026 is in the future. Please g | ✅ |
| turn 1 | reply contains | When did it happen? | December. When did it happen? | ✅ |
| turn 1 | slot incident_date invalid | invalid | invalid | ✅ |
| turn 1 | checklist present | False | False | ✅ |
| turn 2 | bot asks for | police_report_filed | police_report_filed | ✅ |
| turn 2 | slot incident_date | 2026-12-05 | 2026-12-05 | ✅ |
| final | claim type | motor.theft | motor.theft | ✅ |
| final | final slot incident_date | 2026-12-05 | 2026-12-05 | ✅ |

## N3b: An incident before the policy started is refused, citing the policy period clause

Today is fixed at 2026-12-06. Backend: `rules`. Took 0.03 s.

| Where | Check | Expected | Actual | Result |
|---|---|---|---|---|
| turn 1 | step | BLOCKED | BLOCKED | ✅ |
| turn 1 | reply contains | only started on 1 Sep 2026 | 2026-0702 only started on 1 Sep 2026, so it do | ✅ |
| turn 1 | reply contains | MOT-1.2 | r policy, MOT-1.2: "Cover a | ✅ |
| turn 1 | reply contains | human advisor |  you to a human advisor. | ✅ |
| final | no checklist | True | True | ✅ |

## N4: LLM timeout falls back to rules and the conversation continues

Today is fixed at 2026-12-06. Backend: `fake_timeout`. Took 0.00 s.

| Where | Check | Expected | Actual | Result |
|---|---|---|---|---|
| turn 1 | reply contains | reduced mode | (I'm in reduced mode right now | ✅ |
| turn 1 | reply contains | Have you filed a police FIR yet? | ear that. Have you filed a police FIR yet? | ✅ |
| turn 1 | slot claim_type | motor.theft | motor.theft | ✅ |
| turn 1 | reduced mode | True | True | ✅ |
| turn 1 | LLM fallback used | True | True | ✅ |
| turn 2 | action | checklist_ready | checklist_ready | ✅ |
| turn 2 | LLM fallback used | True | True | ✅ |
| final | claim type | motor.theft | motor.theft | ✅ |
| final | first checklist item | file_fir_first | file_fir_first | ✅ |

## N4b: Broken JSON (after one retry) falls back to rules and the conversation continues

Today is fixed at 2026-12-16. Backend: `fake_invalid_json`. Took 0.00 s.

| Where | Check | Expected | Actual | Result |
|---|---|---|---|---|
| turn 1 | action | checklist_ready | checklist_ready | ✅ |
| turn 1 | reply contains | reduced mode | (I'm in reduced mode right now | ✅ |
| turn 1 | LLM fallback used | True | True | ✅ |
| final | claim type | travel.baggage | travel.baggage | ✅ |
| final | checklist (exact set) | ['boarding_pass', 'flight_tickets', 'passport_copy', 'pir_report'] | ['boarding_pass', 'flight_tickets', 'passport_copy', 'pir_report'] | ✅ |
