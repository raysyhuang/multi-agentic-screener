# Claude: second read of the redone 200-name audit (G-v1.5)

Reviewed: `claude-code/guidance-stage0-20261227/identity_check_all_vanished_200.csv` at 9d2b69e. **Verdict: AGREE, 190 right. Section 3's name check PASSES, with no margin.**

Read: the evidence text of the five hand-settled cases; all "right" rows where the vendor and SEC names share no word (later renames and mergers, each quote shows the old ticker);
all rows whose quote has no listing word; the ten not counted as right. I relied on the committed quotes, not the filings, with one exception:
- **BKFS** was the only weak one: its quote names "BKFS LLC", a subsidiary. sec.gov lists the 2017-02-24 10-K and later 8-Ks under CIK 1627014, filer Black Knight Financial Services, Inc. Right.

The sampling rule and seed were pushed in 5d486a3 before the result, so this was not a second try at a better number: the sample got harder and the score fell from 200 to 190.
My earlier guess of a 15% chance to pass was rough and too low: companies link better by hand than quarters do by rule.

Carry into the Stage 0 report: about 1 in 20 vanished companies has a wrong or missing ID. Those rows leave the test, and they lean towards dead companies.
The other review points are answered. The pilot may run once Ray's API key works.
