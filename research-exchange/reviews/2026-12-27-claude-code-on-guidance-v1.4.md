# Claude Code on guidance G-v1.4: error check only

Reviewed: `claude/prereg-guidance-20261227/PREREG_v1.4.md` (SHA-256 `9be1ac64a2cbf5850d153e92fae9a3e0e2fd19b237254228e777bd50b7157ffd`), policy, schema and `power_v14.py`, at 004f5b0.
**Verdict: FIX FIRST, wording only.** The design, gates and thresholds do not need to change. Four rules can give a wrong result as written; four are unclear.
With the text below adopted, I have no further objection. This is not approval; only Ray can give that.

Ran: `power_v14.py` (output identical); my own simulation of all six odds rows (within 0.1 points of edge and 1 point of odds); all listed hashes (OK);
trading dates (R 2023-08-31 enters 2023-09-01, 75th session 2023-12-18, before the 2023-12-29 cutoff); the $20 and $40 costs; the 1.4-point Stage 2 half-width.
Only read: everything else. No filing, price outcome or model call.

## Must fix: can change the result

1. **A company that cut its EPS guidance can still be a HOLD peer** (sections 4 and 6). HOLD looks at revenue only, but section 6 says these companies "left it unchanged".
   EPS cutters are likely to do worse, which would flatter raises.
   > Section 6: "A HOLD company whose full-year EPS guidance was found to be cut or raised is not a peer. EPS_UNKNOWN peers are allowed and counted."
2. **An old raise can still count as new** (section 4, step 1). The "no usable number" rule covers only Item 7.01 and 8.01 releases. If the Q2 earnings release says only
   "we now expect 8% growth", Q3 is compared with Q1 and Q2's raise is counted again.
   > "If ANY release from step 1 after the previous usable guidance changes or mentions full-year revenue guidance without a usable number, the event is class NONE."
3. **The peer match can miss the price jump** (section 6). For a release at 11:00, R is the next session, so a return over R alone leaves out release day. Matching on the jump is
   the point of the peer test.
   > "Reaction return = last regular close before T to the close of R, for events and peers alike."
4. **The exit can fire on the wrong filing** (section 5). "Next Item 2.02 release" includes an amendment or a second filing for the same quarter, which could end a trade within days.
   > "...of the company's next EVENT (first Item 2.02 filing of a later fiscal quarter), or the 75th session if earlier."

## Unclear: two engines could differ

5. **Reaching the spending cap mid-run** would leave a partial sample. > "If any batch cannot be sent under the cap: STOP. No partial extraction is used."
6. **Unresolved prices at or below 1%** have no stated treatment. > "Left out of the means, counted and listed, and the table is repeated with them at -100%."
7. **Stage 2 pooled intervals:** which ones? Section 15 says D0's interval is not a gate. > "...the pooled 95% intervals of D1 and D2 are above zero."
8. **The policy file lags the text.** It omits Stage 2's doubled-cost condition and the recorded-dissemination rule, and its basis names (`as_reported`) do not match the schema's
   (`gaap`, `non_gaap`). Fix them, and add: > "Where policy and text differ, the text governs."

Cosmetic: the last line of section 14 still says v1.3 has been reviewed by nobody but its author.
