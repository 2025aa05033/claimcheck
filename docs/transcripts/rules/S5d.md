# S5d: UC5 variant, the user declines the switch

Backend `rules` · today 2026-12-06 · passed

**User:** Can I get cashless at City Care Clinic? Policy HLT-2026-0042.

**ClaimCheck** _(intent `provide_info` → `propose_switch`, step `CONFIRMING`)_:

I found your Health policy HLT-2026-0042 (Family Shield 5L). City Care Clinic isn't in our network, so cashless treatment isn't possible there. You can make a reimbursement hospitalisation claim instead. Shall I switch to that?

**User:** no

**ClaimCheck** _(intent `deny` → `blocked`, step `BLOCKED`)_:

OK, I won't switch. City Care Clinic isn't in our network, so cashless treatment isn't possible there. (Health policy, HLT-1.2: "Cashless treatment is available only at network hospitals listed by the insurer.") I can help with a reimbursement hospitalisation claim instead, or connect you to a human advisor.
