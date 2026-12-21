# SYNTHETIC precision study for MAS-Panic (Claude, 2026-12-21)

Research only. Capital 0. Not investment advice.
No backtest was run. No open, high or low price was loaded and no forward return was computed or read.
Every "return" below is simulated noise. Nothing here is evidence for or against the rule.

## What was asked

Round-2 review of draft v1.1 (ChatGPT, relayed by Ray in chat on 2026-12-21; the review text is not in the repo):
run the precision simulation before approval on synthetic outcomes, resolve the event-weighted versus episode-weighted inference discrepancy, evaluate small-cluster interval coverage, and leave the trading rules and the unseen next-open outcomes alone.

Round-3 review of draft v1.2 (ChatGPT, relayed by Ray on 2026-12-21): the interval was found by bisection, which assumes the accepted values form one unbroken stretch and that the search starts from a rejected value. Check both. See "Interval safeguards" below.

## Short answer

1. **v1.1's interval method should be replaced.** Its primary interval, the whole-episode percentile bootstrap, covered the truth 87.7 to 93.0% of the time instead of 95%. The t check on episode means kept the false-PASS rate down by vetoing it, but that check tests a different quantity (the average episode, not the average trade), and in the base scenario the pair cost 4 to 15 points of power.
2. **The restricted wild cluster bootstrap by episode held its error rate by itself.** Coverage 94.2 to 95.9% with historical episode sizes, 93.9% at worst over all 108 cells, 94.1% at worst when one episode held 60% of the entries. It tests the event-weighted mean directly: one method, one question.
3. **The floors are slow.** From fourteen 1 January start dates (2007 to 2020), reaching 300 matched entries, 50 signal dates and 10 qualifying episodes took 3.3 to 9.2 years, median 6.8. Six of the fourteen got there within six years, which is what the 2032-12-31 end date in v1.1 allows.
4. **At the formal read the test sees large edges only.** With 10 episodes and 450 entries, a true edge of +1% per trade PASSes in 30.5% of cohorts (20.8% under a harsher assumption) and +2% in 79.1% (60.0%). The reported 95% interval is about +/-1.4% (+/-1.8%).
5. **A second look pays only if the test runs to 20 episodes,** which took 10.0 to 14.3 years in the ten start years where the record is long enough.
6. **Claim 2 (return over QQQ) could not be calibrated** without opening outcomes. Under an assumed noise level it PASSes about half as often as claim 1 at edges of 1 to 2%.
7. **The interval needs a scan before the bisection (round 3).** At the expected shape the accepted values broke into separate stretches in 41 of 18,000 synthetic cohorts and the verdict changed in 3. With badly unbalanced episodes it happened in more than half. The final draft scans first, reports the hull and reads the verdict from it.

## Inputs

`structure.py` reads the Nasdaq-100 panel's closes, membership and junction flags and Cboe VIX closes, applies the signal, admission, episode and control-availability rules of draft v1.1 (unchanged in v1.2), and writes `structure.json`: one row per signal with its date, episode, 20-session block, ledger flags, number of available controls and ex-ante 10-session volatility. No ticker, price, return or signal strength is written. Window 2007-01-03 to 2026-11-12.
Approximations: sessions on which a spin-off or special distribution goes ex are stood in for by the panel's junction flags, and halts are not modelled.

- 4,998 sessions, 884 stressed, 35 episodes. 34 produced at least one matched H entry (33 of them completed inside the window). Of the 14 episodes lasting three stressed sessions or fewer, 13 still qualified.
- Ledger S: 3,073 signals on 417 dates. Ledger H: 1,304 entries. Matched H: 1,297 entries on 268 dates, 4.84 per date; 96% had five controls. Unmatched: 7.
- Matched H entries per qualifying episode: minimum 1, quartiles 10 / 26.5 / 50, maximum 181, mean 38. Seven episodes had fewer than 10. The largest held 14% of all entries, the top three 34%.
- Ex-ante 10-session volatility of matched H entries: median 6.6%, quartiles 5.0% and 8.7%.

Two published numbers scale the noise, both already on this branch: the exploratory washout estimate's interval (+0.41 to +1.66%, a standard error of 0.319%) and its by-year table (`../results/verify_results.json`).

## Model

Pair difference of entry i in episode g on signal date t: `d = mu + a_g + b_t + e_i`.

- `a_g ~ N(0, rhoE*V)`, `b_t ~ N(0, rhoD*V)`, `e_i = sqrt(1 - rhoE - rhoD) * kappa * s_i * t4/sqrt(2)`, with `s_i` the entry's ex-ante 10-session volatility and `V = kappa^2 * mean(s^2)`.
- `kappa` is solved so the model reproduces the published standard error on the exploratory sample's own structure (3,034 signals, 415 dates, 73 episode-blocks, 20-session blocks).
- Three splits of the common variance:

| Scenario | Share of variance common to an episode | to a signal date | Per-entry SD | Episode-effect SD | Date-effect SD | Implied SE of the exploratory estimate |
|---|---|---|---|---|---|---|
| low | 1% | 2% | 8.9% | 0.89% | 1.25% | 0.35% |
| moderate | 3% | 5% | 5.7% | 0.99% | 1.28% | 0.36% |
| high | 8% | 10% | 3.7% | 1.05% | 1.17% | 0.37% |

- Low is the base case. Its per-entry SD (8.9%) is the only one above the entries' own ex-ante volatility (median 6.6%), and a pair difference also carries the controls' noise. Moderate and high imply entries quieter than their own volatility and are kept as sensitivity.
- Stress scenario: episode-effect SD raised from 0.89% to 1.5%. The published by-year table implies about 1.20% (years standing in for episodes; random-effects moment estimate, Q = 54.6 on 14 degrees of freedom).
- "QQQ-relative (assumed)", for claim 2: episode-effect SD 2.0%, date-effect SD 1.6%, per-entry SD about 9.5%. No published number anchors it. Indicative only.
- Cohorts: G episodes drawn with replacement from the 34 historical qualifying episodes. N entries are allocated in proportion to the donors' sizes (historical), equally (balanced), or 60% to one episode (concentrated). Each entry takes a signal date and a volatility from its donor episode. In historical-pattern cohorts of 10 episodes the largest episode held 31 to 32% of entries on average.
- Grid: G = 10, 15, 20, 30; N = 300, 500, 1000; three patterns; three dependence levels: 108 cells, 4,000 cohorts each, true edge 0, 0.5, 1, 1.5 and 2%. Supplement: 6,000 cohorts per cell.
- Monte Carlo error at 4,000 cohorts: about +/-0.7 points on a coverage figure, +/-1.5 on a power figure near 50%.

## Methods compared

1. Cluster-robust t (CR1), G-1 degrees of freedom.
2. Cluster jackknife (CV3), G-1 degrees of freedom.
3. Whole-episode percentile bootstrap, 999 draws, event-weighted statistic. This was v1.1's primary interval.
4. Restricted wild cluster bootstrap: null imposed, Rademacher weights by episode, CR1-studentised, every sign pattern enumerated when G <= 12 and 1,999 random patterns above that.
5. t interval on episode means, G-1 degrees of freedom. This estimates the episode-weighted mean, a different quantity.
6. v1.1's rule: PASS only if methods 3 and 5 both PASS.

PASS means the interval lies above zero, or for method 4 that p < 0.05 with a positive estimate. Coverage is the share of cohorts in which the true value is not rejected.

## Results

### Coverage and false PASS at a true edge of zero (nominal 95% and 2.5%)

| Method | Coverage, historical episode sizes (36 cells) | Lowest coverage, any pattern (108 cells) | False PASS, historical | Highest false PASS, any pattern |
|---|---|---|---|---|
| Cluster-robust t (CR1) | 88.2 to 93.8% | 51.9% | 3.2 to 5.6% | 24.1% |
| Cluster jackknife (CV3) | 91.5 to 94.8% | 87.5% | 2.6 to 4.4% | 6.6% |
| Whole-episode percentile bootstrap (v1.1 primary) | 87.7 to 93.0% | 87.7% | 3.2 to 6.5% | 6.5% |
| Restricted wild cluster bootstrap | 94.2 to 95.9% | 93.9% | 1.8 to 2.8% | 3.1% |
| t on episode means (different estimand) | 94.7 to 96.2% | 94.1% | 1.8 to 2.8% | 3.1% |
| v1.1 rule: percentile bootstrap AND the t check | n/a | n/a | 0.8 to 1.8% | 3.1% |

CR1 fails badly with one dominant episode (51.9%). The percentile bootstrap runs short in every pattern and never exceeds 94.0%. The jackknife is sound with equal episode sizes (94.1 to 95.6%) and short with unequal ones. The wild bootstrap and the episode-mean t stay within Monte Carlo error of 95% in every pattern.

### v1.1's rule against the wild bootstrap: P(PASS) at a true edge of +1%, historical sizes

| Episodes | Entries | Base: v1.1 rule | Base: wild bootstrap | High dependence: v1.1 rule | High dependence: wild bootstrap |
|---|---|---|---|---|---|
| 10 | 300 | 22.2% | 26.7% | 39.6% | 39.7% |
| 10 | 500 | 25.6% | 30.3% | 42.0% | 40.6% |
| 10 | 1000 | 35.1% | 39.1% | 44.4% | 42.0% |
| 15 | 300 | 23.8% | 31.8% | 50.8% | 50.9% |
| 15 | 500 | 31.2% | 41.2% | 55.1% | 52.7% |
| 15 | 1000 | 42.6% | 48.9% | 60.8% | 55.8% |
| 20 | 300 | 25.6% | 36.6% | 59.1% | 58.8% |
| 20 | 500 | 34.9% | 44.7% | 65.0% | 62.8% |
| 20 | 1000 | 46.7% | 56.6% | 71.3% | 65.4% |
| 30 | 300 | 28.2% | 42.0% | 72.0% | 73.7% |
| 30 | 500 | 39.3% | 53.9% | 78.8% | 77.1% |
| 30 | 1000 | 53.8% | 66.9% | 83.5% | 79.8% |

In the base scenario the wild bootstrap passes 4 to 15 points more often. Under high dependence the v1.1 rule passes up to 6 points more often. Neither scenario changes the reason to switch: the v1.1 rule tests two different quantities and its primary interval under-covers.

### One formal read with the wild bootstrap, historical sizes

Columns from +0.5% onward are P(PASS) at that true edge.

| Episodes | Entries | Scenario | False PASS | Coverage | Jackknife half-width | +0.5% | +1.0% | +1.5% | +2.0% | +3.0% |
|---|---|---|---|---|---|---|---|---|---|---|
| 10 | 300 | base (low dependence) | 2.1% | 95.2% | 1.48% | 9.2% | 26.0% | 48.3% | 70.6% | 93.4% |
| 10 | 300 | stress (episode SD 1.5%) | 2.4% | 95.7% | 1.88% | 7.5% | 18.8% | 35.5% | 54.7% | 84.8% |
| 10 | 300 | QQQ-relative (assumed) | 2.6% | 94.9% | 2.33% | 6.4% | 14.0% | 24.8% | 40.3% | 70.7% |
| 10 | 450 | base (low dependence) | 2.2% | 95.4% | 1.34% | 10.5% | 30.5% | 57.4% | 79.1% | 97.1% |
| 10 | 450 | stress (episode SD 1.5%) | 2.9% | 94.8% | 1.78% | 8.5% | 20.8% | 39.8% | 60.0% | 88.6% |
| 10 | 450 | QQQ-relative (assumed) | 2.4% | 95.2% | 2.24% | 6.9% | 15.4% | 28.1% | 42.8% | 73.8% |
| 15 | 650 | base (low dependence) | 2.6% | 95.0% | 1.07% | 15.2% | 44.5% | 74.7% | 92.5% | 99.8% |
| 15 | 650 | stress (episode SD 1.5%) | 2.6% | 94.8% | 1.40% | 9.9% | 28.6% | 54.8% | 76.6% | 96.4% |
| 15 | 650 | QQQ-relative (assumed) | 2.3% | 95.0% | 1.78% | 8.2% | 20.3% | 38.4% | 58.9% | 87.6% |
| 20 | 900 | base (low dependence) | 2.2% | 95.3% | 0.91% | 18.3% | 54.8% | 85.6% | 97.0% | 99.9% |
| 20 | 900 | stress (episode SD 1.5%) | 2.2% | 95.2% | 1.20% | 13.1% | 37.3% | 66.8% | 86.5% | 98.8% |
| 20 | 900 | QQQ-relative (assumed) | 2.2% | 95.5% | 1.53% | 9.0% | 25.1% | 47.6% | 69.4% | 93.1% |
| 30 | 1300 | base (low dependence) | 2.7% | 94.8% | 0.74% | 25.2% | 72.3% | 95.7% | 99.7% | 100.0% |
| 30 | 1300 | stress (episode SD 1.5%) | 2.7% | 94.7% | 0.97% | 17.0% | 50.0% | 81.2% | 95.0% | 99.8% |
| 30 | 1300 | QQQ-relative (assumed) | 2.7% | 94.8% | 1.24% | 12.4% | 34.5% | 63.5% | 85.1% | 98.6% |

Historical cohorts held 394 to 547 entries when the floors were met, so the 10-episode rows at 300 and 450 entries bracket the expected first read.

### Half-width of the interval the pre-registration reports

The reported interval is the set of values the wild bootstrap test does not reject (test inversion).

| Episodes | Entries | Scenario | Inverted interval, mean half-width | median | Jackknife, mean | Coverage of the inverted interval |
|---|---|---|---|---|---|---|
| 10 | 300 | base (low dependence) | 1.58% | 1.52% | 1.47% | 95.2% |
| 10 | 300 | stress (episode SD 1.5%) | 1.92% | 1.86% | 1.85% | 95.2% |
| 10 | 300 | QQQ-relative (assumed) | 2.39% | 2.30% | 2.31% | 95.0% |
| 10 | 450 | base (low dependence) | 1.42% | 1.37% | 1.34% | 95.0% |
| 10 | 450 | stress (episode SD 1.5%) | 1.81% | 1.75% | 1.77% | 95.1% |
| 10 | 450 | QQQ-relative (assumed) | 2.26% | 2.17% | 2.23% | 94.4% |
| 20 | 900 | base (low dependence) | 0.95% | 0.92% | 0.91% | 95.7% |
| 20 | 900 | stress (episode SD 1.5%) | 1.25% | 1.20% | 1.19% | 94.8% |
| 20 | 900 | QQQ-relative (assumed) | 1.60% | 1.54% | 1.53% | 94.9% |

### Symmetry

The wild bootstrap leans on episode-level sums being symmetric around the mean. With skewed synthetic noise (centred exponential for the common effects, centred gamma(4) for entry noise):

| Episodes | Entries | Noise | Wild bootstrap false PASS / false FAIL | Jackknife | t on episode means |
|---|---|---|---|---|---|
| 10 | 450 | right-skewed | 1.6% / 3.7% | 2.5% / 5.6% | 1.7% / 3.9% |
| 10 | 450 | left-skewed | 3.8% / 1.5% | 5.7% / 2.4% | 3.0% / 1.4% |
| 20 | 900 | right-skewed | 1.5% / 4.0% | 2.1% / 5.3% | 1.5% / 3.4% |
| 20 | 900 | left-skewed | 3.9% / 1.3% | 5.1% / 1.7% | 3.5% / 1.4% |

The total two-sided error stays near 5%, split unevenly: about 1.5% on one side and 3.7 to 4.0% on the other. Skew toward large gains makes a false PASS less likely and a false FAIL more likely; skew toward large losses does the reverse.
Stated plainly: with left-skewed noise the false-PASS rate was 3.8 to 3.9%, above the nominal 2.5%. This limit is carried into the final draft.

### Interval safeguards (added after the round-3 review)

`wcr_scan.c` evaluates the wild-bootstrap p-value at 801 values around the estimate (the mean plus k x 0.1 CR1 standard errors, k = -400 to 400) for each synthetic cohort, then refines the two outer ends by bisection. `inversion_check.py` builds the cohorts: 3,000 per cell, base and stress scenarios, true edge 0 and +1%, normal and left-skewed noise.

| Episodes | Entries | Shape | Cohorts | No rejection 40 standard errors out | Accepted values not one unbroken run | Verdict changed by reading it from the interval |
|---|---|---|---|---|---|---|
| 10 | 450 | historical sizes | 18,000 | 0 (0.00%) | 41 (0.23%) | 3 (0.02%) |
| 10 | 450 | one episode holds 60% | 18,000 | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| 10 | 450 | one episode holds 80%, three hold one entry each | 18,000 | 0 (0.00%) | 10510 (58.39%) | 339 (1.88%) |
| 6 | 150 | historical sizes | 18,000 | 126 (0.70%) | 2298 (12.77%) | 129 (0.72%) |
| 6 | 150 | one episode holds 60% | 18,000 | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| 6 | 150 | one episode holds 80%, three hold one entry each | 18,000 | 11316 (62.87%) | 15170 (84.28%) | 511 (2.84%) |

- At the expected shape (10 episodes, historical sizes) the scan always ended in rejection, the accepted values broke into separate stretches in 0.23% of cohorts, and reading the verdict from the interval instead of from p(0) changed it in 3 of 18,000.
- Every one of the 982 changed verdicts, in all shapes, moved toward INCONCLUSIVE. The interval rule never passed or failed a cohort that p(0) did not.
- With one episode holding 80% of the entries and three episodes holding one entry each, the accepted values were not one stretch in 58% of cohorts. Sign patterns that flip only the tiny episodes barely move the statistic, so they keep counting as "at least as extreme".
- With six episodes, below the floor of ten, the accepted values can run past 40 standard errors, so a fixed search range is not safe either.
- The power and coverage tables above read the verdict from p(0). At the expected shape the two readings differ by less than 0.1 point.

Rule taken into the final draft: scan first; require rejection at both ends and widen the range if it is missing; report the hull of the accepted values; flag any break; read PASS and FAIL from the hull.

### One read against two looks

Look 1 at 10 episodes, look 2 at 20, both on the wild bootstrap p-value. The splits are Bonferroni splits of 5%, so the total error stays at or below 5% whatever the dependence between looks. Cells show P(PASS) at look 1 / by look 2.

| Scenario | Plan | True edge 0: PASS | +1.0%: at 10 episodes / by 20 | +1.5% | +2.0% |
|---|---|---|---|---|---|
| base (low dependence) | One read at 10 episodes, 5% | 2.5% | 29.5% / n/a | 54.7% / n/a | 75.9% / n/a |
| base (low dependence) | One read at 20 episodes, 5% | 2.4% | n/a / 54.0% | n/a / 85.1% | n/a / 97.4% |
| base (low dependence) | Two looks, 4.0% then 1.0% | 2.4% | 25.8% / 37.8% | 50.5% / 71.1% | 72.1% / 90.8% |
| base (low dependence) | Two looks, 2.5% then 2.5% | 2.3% | 18.5% / 46.0% | 40.8% / 79.3% | 62.5% / 95.5% |
| base (low dependence) | Two looks, 1.0% then 4.0% | 2.2% | 10.8% / 52.0% | 25.7% / 83.9% | 46.3% / 97.0% |
| stress (episode SD 1.5%) | One read at 10 episodes, 5% | 2.5% | 20.0% / n/a | 38.8% / n/a | 58.5% / n/a |
| stress (episode SD 1.5%) | One read at 20 episodes, 5% | 2.7% | n/a / 36.4% | n/a / 64.8% | n/a / 86.0% |
| stress (episode SD 1.5%) | Two looks, 4.0% then 1.0% | 2.3% | 17.1% / 25.0% | 34.9% / 50.0% | 54.4% / 74.4% |
| stress (episode SD 1.5%) | Two looks, 2.5% then 2.5% | 2.4% | 12.2% / 30.6% | 26.6% / 58.2% | 45.5% / 81.8% |
| stress (episode SD 1.5%) | Two looks, 1.0% then 4.0% | 2.6% | 6.7% / 35.0% | 16.3% / 63.1% | 30.8% / 85.5% |
| QQQ-relative (assumed) | One read at 10 episodes, 5% | 2.4% | 14.5% / n/a | 27.3% / n/a | 43.0% / n/a |
| QQQ-relative (assumed) | One read at 20 episodes, 5% | 2.8% | n/a / 25.6% | n/a / 47.8% | n/a / 69.1% |
| QQQ-relative (assumed) | Two looks, 4.0% then 1.0% | 2.2% | 12.0% / 16.7% | 24.0% / 34.2% | 39.0% / 55.3% |
| QQQ-relative (assumed) | Two looks, 2.5% then 2.5% | 2.3% | 8.7% / 20.9% | 17.8% / 41.6% | 30.5% / 63.0% |
| QQQ-relative (assumed) | Two looks, 1.0% then 4.0% | 2.7% | 4.4% / 24.1% | 10.2% / 46.2% | 19.3% / 67.9% |

Against one read at 10 episodes, a 4% / 1% split loses 3 to 4 points at the first look and finishes 5 to 16 points higher after the second (base and stress rows). A 1% / 4% split nearly matches one read at 20 episodes and leaves little chance of an early answer.

### Time to reach the floors

Counted from episode structure only. Start years share episodes, so the fourteen rows are not independent.

| Start | 300 / 50 / 10: years | entries | dates | 600 / 100 / 20: years | entries | dates |
|---|---|---|---|---|---|---|
| 2007 | 5.5 | 466 | 128 | 14.3 | 1013 | 188 |
| 2008 | 7.8 | 544 | 121 | 13.8 | 968 | 177 |
| 2009 | 9.2 | 487 | 64 | 13.6 | 881 | 142 |
| 2010 | 8.2 | 487 | 64 | 12.6 | 881 | 142 |
| 2011 | 8.1 | 438 | 50 | 12.3 | 832 | 143 |
| 2012 | 8.9 | 528 | 58 | 13.1 | 732 | 125 |
| 2013 | 8.3 | 547 | 60 | 12.4 | 781 | 130 |
| 2014 | 7.3 | 547 | 60 | 11.4 | 781 | 130 |
| 2015 | 6.4 | 511 | 59 | 10.9 | 746 | 129 |
| 2016 | 5.8 | 424 | 56 | 10.0 | 660 | 126 |
| 2017 | 5.3 | 401 | 64 | not reached by 2026-11-12 | 603 | 123 |
| 2018 | 4.3 | 401 | 64 | not reached by 2026-11-12 | 603 | 123 |
| 2019 | 4.3 | 394 | 93 | not reached by 2026-11-12 | 503 | 112 |
| 2020 | 3.3 | 394 | 93 | not reached by 2026-11-12 | 503 | 112 |

300 / 50 / 10 was reached within 6 years in 6 of 14 start years, within 8 in 9, within 9 in 13, within 10 in all 14. In all fourteen the floors were met at the tenth qualifying episode, so the episode count is the binding floor.

## Resolution of the estimand question

- Primary estimand: the event-weighted mean, the average result per trade taken.
- The episode-weighted mean is the average episode. It gives a 1-entry episode the weight of a 181-entry one and can differ from the event-weighted mean in size and sign. It is reported beside the primary estimate and not tested.
- Clustering on episodes handles the dependence; weighting by episodes is not needed for that.

## What this does not show

- Whether the rule has an edge. Outcomes are synthetic.
- Real returns will not follow normal episode and date effects with t4 entry noise. Fatter tails or skew at the episode level would widen the intervals and tilt the two error sides as in the symmetry table.
- Episodes are assumed independent. Episodes inside one bear market are not, which makes every interval here too narrow by an unknown amount.
- The noise scale comes from one estimate (0.319%) made on close-entry signals with repeats. The executable ledger enters at the next open with one position per ticker.
- Claim 2's precision is an assumption. One pre-declared number from the already analysed close-basis ledger would calibrate it; it was not computed because the brief was synthetic outcomes only.
- Not simulated: missing fills, unmatched entries, unresolved outcomes, cost stress rows.

## Files

- `structure.py`, `structure.json`, `structure_feasibility.json`, `structure_stdout.txt`: historical structure, no returns.
- `precision_sim.py`, `precision_results.json`, `precision_stdout.txt`: main grid. Seed 20261221. About 2 minutes.
- `precision_sim2.py`, `precision_results2.json`, `precision2_stdout.txt`: stress and assumed scenarios, skew, looks, inverted-interval width. Seed 20261222. About 3 minutes.
- `make_tables.py`: prints every table above from the result files.
- `wcr_reference.py`: the test and the scan-first interval of the final draft (v1.3 section 7), written from its text at entry level. Same p-value as the simulation code on 300 random cohorts; same interval ends and flags as `wcr_scan.c` on 24 cohorts. Random numbers only.
- `wcr_scan.c`, `inversion_check.py`, `inversion_check.json`, `inversion_check_stdout.txt`: the interval-safeguard scan. Seed 20261223. About 1 minute.

Rerun from the folder that holds this file:

```
python3 precision_sim.py structure.json precision_results.json
python3 precision_sim2.py structure.json precision_results.json ../results/verify_results.json precision_results2.json
gcc -O3 -march=native -o wcr_scan wcr_scan.c -lm
python3 inversion_check.py structure.json precision_results.json ./wcr_scan inversion_check.json
python3 make_tables.py precision_results.json precision_results2.json structure.json structure_feasibility.json inversion_check.json
python3 wcr_reference.py
```

`structure.py` needs the panel built by `../code/build_ndx.py` and a Cboe VIX file: `python3 structure.py u1_panel.npz vix-daily.csv structure.json`.
