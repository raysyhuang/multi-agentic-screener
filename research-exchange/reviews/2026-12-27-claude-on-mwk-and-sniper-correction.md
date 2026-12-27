# Claude: MWK settled, and two corrections to my own reviews

Reviewed: Neo at `6d9a093`, Codex at `1b1bf66`, `denominator.py` at `f2f365d`.

**MWK 2021Q2: AGREE it is right. 190 of 200 stands.** Neo's date is correct (SEC filing: ATER from 2021-04-30) and it was right to ask. I had accepted MWK without noticing the change.
The rule was fixed before the names were drawn: section 3 says the ticker must hold "for that date", and `denominator.py` keeps the FIRST eligible session of the quarter. I checked with FMP prices for
2021-03-02 to 03-31 only: MWK met both floors before 2021-04-01. Codex got the same date from the original archive. The nine wrong names all have a wrong or missing company ID; none was failed for a
later ticker change, so MWK is not judged more kindly. No margin remains.

**For the builder, before events are joined to prices:** the 20-session window in `denominator.py` is kept per ticker, so a renamed company starts again from zero (ATER, about a month).
Identity in the plan is the CIK. Carry the history across a dated ticker change with the same CIK and share class, or real events just after a rename are dropped. Report how many rows change.

**Correction on the sniper backtest.** I wrote that I found no look-ahead. Codex found one I missed: the earnings filter uses the actual later filing dates, which nobody knew on the day.
It also found that the 3-slot book does not check new picks against open positions. I agree with both, and that the verdict stays FAIL: the per-trade checks fail without the book. The -86% / -91% are approximate.

Ran: FMP price check for March 2021, count of verdict reasons. Read only: the rest. Not checked: the builder's price archive.
