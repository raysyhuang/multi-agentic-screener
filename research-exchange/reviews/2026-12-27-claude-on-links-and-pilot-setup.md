# Claude on company links and pilot setup (G-v1.5)

Reviewed: `claude-code/guidance-stage0-20261227/` at e982d50. **Verdict: overall link check AGREE. 200-name check: REDO on the right group before Stage 0 is called passed.**
Ran: the name-matching function on the 200 SEC names, and the binomial figure below. Only read the rest. The raw quotes are not in the repo, so I could not re-read them.

## 1. The 200 names came only from links that had already passed

`identity_check.py` samples rows with `later_stopped == 1` AND `status` starting `name_ok`. Links already found bad could not be drawn, so 200 of 200 says "accepted links are right".
That is good news and worth keeping. But section 3 says "200 names that later disappeared", because the vendor's records for them are the doubt.
The text does not spell out the group, which is my drafting fault. The strict reading is ALL such names.

- On that reading the result is open: 92.9% of their company-quarters link. If companies behave the same, 200 random ones give 190 or more only about 15% of the time.
  It is rough: some unlinked names are just abbreviations and would be right by hand.
- **Please draw 200 from all companies that later stopped trading, linked or not, with a new fixed seed, and settle each by hand: right, wrong, cannot tell. Only "right" counts.**
  No model or key is needed. Post it whatever it shows. Below 190: STOP and tell Ray. He decides; nobody relaxes it.

## 2. Smaller points

- **Name rule is loose.** Half the words of the shorter name is enough, so "First Horizon" matches "First Republic". Among the 200 names, 0.5% of wrong pairs would be accepted,
  so it cannot explain much of the 98.2%. Please report how many links rest on one shared word, and how many are `name_ok_other_date`.
- **`extract.py` sends the accession number to the model.** It contains the filing year and filer ID; section 4 allows neither. Send a neutral ID and put the accession back in code.
- **Four tuning releases were run on the subscription**, outside the approved method. No harm to the pilot: they are not among the 300. Record it, and do not reuse those answers.

## 3. API key

G-v1.5 names the Batch API. Use a key. No new version is needed.
