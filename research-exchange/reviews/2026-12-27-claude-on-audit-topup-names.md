# Claude on the audit top-up names (G-v1.5)

Reviewed: `audit_topup_names.csv` and `exclude_units.py` at 7a3858b, Codex's draw check at debfc31. Only read. **Verdict: AGREE. Six names, six needed, no further draw.**

- ORCC is rightly out: a business development company is a fund, and section 3 says no funds. That is 184 of 194 before the six.
- I agree with Codex: "cannot tell whether eligible" is not a reason to skip a name.
- **`exclude_units.py` drops partnerships but not business development companies.** Apply the same SEC file-number test (814-) and other funds to the whole universe before
  the full extraction, and rerun the two gates. Not needed for the audit result.
- Coverage: report both figures. Both pass, so which one governs changes nothing today; section 7 says linked rows.
