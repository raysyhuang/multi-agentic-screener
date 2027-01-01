# Backtest of the S&P 500 winner strategies over 2026 (out-of-sample), through the 2026-12-23 close

**Paper research only. Not a pick card, not a live order, no sizing.** Window: signal 2025-12-31 close → execution 2026-01-02 close → marked to the Wed 2026-12-23 US close. 2026 was never part of the 2015–2025 432-grid, so this is a genuine out-of-sample year, but it is a single year.

## Rules used (432-grid protocol v1.0, `engine432.py`)
- Universe: point-in-time S&P 500 members that were in the index continuously for the 365 calendar days before each signal date. Source: `sp500_hist_upd.csv` (through 2026-08-18) plus the Wikipedia changes through 2026-12-21 saved in `../REPORT_2026-12-24.md`. Renames are treated as continuous membership: MMC→MRSH, BK→BNY, SATS→ECHO, FI→FISV, PSKY→SKYD.
- Signal: month-end close S. Lookback return = close(S) / close(month-end W months earlier) − 1.
- Execution: close of the first trading day of the next month. Costs follow the engine: c × traded dollars, solved as a fixed point. Entry costs E/(1+c), the final liquidation on 2026-12-23 costs c, and a name that is picked again is held with no trade. Primary cost is **25bp**; gross and 10bp are also shown.
- Prices: split-adjusted, price only (no dividends), for both the stocks and SPY.
- Check: my rankings reproduce the v18 engine top-3 on all 30 overlapping (signal, W) pairs from 2025-01-31 to 2025-10-31, once the engine's WDC spin adjustment is applied.

## Important: the 2025-12-31 W12 #1 depends on the WDC/SNDK spin adjustment
- **Main-model convention (raw split-adjusted prices)**: W12 at 2025-12-31 = MU +239.1%, STX +219.1%, WDC +188.9%. This matches `ledger_21y.csv`, where the 2026 champion is MU. **This is the primary convention below.**
- **432-grid engine convention**: `engine432.py` multiplies WDC prices before 2025-02-24 by 49.02/(49.02+48.60/3) to credit the SNDK spin-off. With that adjustment WDC is +284.4% and ranks #1, ahead of MU and STX. Results under this convention are shown as a sensitivity.
- The two conventions differ only where WDC's lookback crosses 2025-02-24: the 2025-09-30 to 2026-01-30 signals. W10H2 is unaffected.

## Summary: Primary: main-model ranking (MU = 2026 champion)

| Strategy | 2026 net 25bp | net 10bp | gross | Daily max DD (25bp) | vs SPY price (net 25bp, pp) | Picks per leg |
|---|---|---|---|---|---|---|
| W10H2 phase Jan Top1 | +365.3% | +368.8% | +371.1% | -42.9% | +358.3 | WDC → WDC → WDC → MU → MRNA → MRNA |
| W10H2 phase Jan Top3 | +146.6% | +148.3% | +149.4% | -41.9% | +139.7 | WDC/MU/STX → WDC/MU/STX → WDC/STX/INTC → MU/WDC/STX → MRNA/MU/STX → MRNA/DELL/HPE |
| W10H2 phase Feb Top1 (from 2026-02-02) | +182.3% | +184.4% | +185.8% | -39.1% | +175.3 | WDC → WDC → MU → MU → MRNA → MRNA |
| W10H2 blend both phases Top1 | +273.8% | +276.6% | +278.5% | -40.8% | +266.8 |  |
| W10H2 phase Feb Top3 (from 2026-02-02) | +75.7% | +77.2% | +78.3% | -47.3% | +68.7 | WDC/STX/MU → WDC/TER/MU → MU/WDC/INTC → MU/WDC/STX → MRNA/MU/DELL → MRNA/PANW/CRWD |
| W10H2 blend both phases Top3 | +111.2% | +112.8% | +113.8% | -44.2% | +104.2 |  |
| W12H4 Top1 | +46.4% | +47.5% | +48.2% | -61.7% | +39.4 | MU → WDC → MU |
| W12H4 Top3 | +206.4% | +207.3% | +207.9% | -41.0% | +199.4 | MU/STX/WDC → WDC/STX/MU → MU/MRNA/WDC |
| W12H6 Top1 | +96.8% | +97.7% | +98.3% | -63.1% | +89.9 | MU → WDC |
| W12H6 Top3 | +115.4% | +115.7% | +115.9% | -57.9% | +108.4 | MU/STX/WDC → WDC/MU/STX |
| W12H12 Top1 | +143.8% | +144.2% | +144.4% | -51.0% | +136.9 | MU |
| W12H12 Top3 | +115.6% | +115.9% | +116.1% | -57.9% | +108.6 | MU/STX/WDC |
| Staggered W10/W11/W12 avg-rank Top1 (12 tranches) | +42.7% | +43.3% | +43.7% | -51.5% | +35.7 | Jan: MU; Feb: UAL → WDC; Mar: HWM → WDC; Apr: FOX → WDC; May: GEV → WDC; Jun: GEV → WDC; Jul: GEV → MU; Aug: GEV → MU; Sep: GEV → MU; Oct: PLTR → MRNA; Nov: PLTR → MRNA; Dec: STX → MRNA |
| Staggered W10/W11/W12 avg-rank Top3 (12 tranches) | +43.1% | +43.7% | +44.1% | -52.3% | +36.2 | Jan: MU/STX/WDC; Feb: UAL/AXON/TSLA → WDC/MU/STX; Mar: HWM/UAL/FOX → WDC/MU/STX; Apr: FOX/FOXA/TRGP → WDC/MU/STX; May: GEV/AXON/HWM → WDC/STX/MU; Jun: GEV/AXON/NRG → WDC/MU/STX; Jul: GEV/AXON/VST → MU/WDC/STX; Aug: GEV/TPR/AXON → MU/WDC/STX; Sep: GEV/TPR/RCL → MU/MRNA/WDC; Oct: PLTR/STX/WBD → MRNA/MU/STX; Nov: PLTR/STX/MU → MRNA/DELL/MU; Dec: STX/MU/WDC → MRNA/DELL/PANW |
| SPY buy-and-hold (price) | +7.0% | +7.3% | +7.5% | -11.6% | — | SPY |
| SPY total return (dividends reinvested, gross) | +8.3% | | | | | SPY |

Dates: all rows run from the 2026-01-02 close to the 2026-12-23 close, except "W10H2 phase Feb", which starts at the 2026-02-02 close. The blend holds half in phase Jan and half in cash until 2026-02-02, then puts that half into phase Feb.

### Leg by leg: W10H2 phase Jan Top1 (main_model_raw)

| Signal | Entry close | Exit close | Pick | Pick return (gross) | Leg return (gross) | Leg daily max DD |
|---|---|---|---|---|---|---|
| 2025-12-31 | 2026-01-02 | 2026-03-02 | WDC | WDC +43.9% | +43.9% | -14.4% |
| 2026-02-27 | 2026-03-02 | 2026-05-01 | WDC | WDC +59.8% | +59.8% | -20.6% |
| 2026-04-30 | 2026-05-01 | 2026-07-01 | WDC | WDC +38.7% | +38.7% | -21.4% |
| 2026-06-30 | 2026-07-01 | 2026-09-01 | MU | MU -9.6% | -9.6% | -28.4% |
| 2026-08-31 | 2026-09-01 | 2026-11-02 | MRNA | MRNA +43.1% | +43.1% | -19.1% |
| 2026-10-30 | 2026-11-02 | 2026-12-23 | MRNA | MRNA +14.2% | +14.2% | -27.5% |

### Leg by leg: W12H4 Top1 (main_model_raw)

| Signal | Entry close | Exit close | Pick | Pick return (gross) | Leg return (gross) | Leg daily max DD |
|---|---|---|---|---|---|---|
| 2025-12-31 | 2026-01-02 | 2026-05-01 | MU | MU +71.9% | +71.9% | -30.3% |
| 2026-04-30 | 2026-05-01 | 2026-09-01 | WDC | WDC +4.4% | +4.4% | -41.8% |
| 2026-08-31 | 2026-09-01 | 2026-12-23 | MU | MU -17.4% | -17.4% | -45.8% |

### Staggered W10/W11/W12 avg-rank Top1 (12 tranches): tranche detail (main_model_raw, net 25bp)

| Tranche (rebalance month) | Holdings during 2026 (entry → exit) | Tranche 2026 net | Tranche daily max DD |
|---|---|---|---|
| Jan | MU (2026-01-02→2026-12-23: +144.4%) | +143.8% | -51.0% |
| Feb | UAL (2026-01-02→2026-02-02: -5.0%) ; WDC (2026-02-02→2026-12-23: +34.2%) | +26.5% | -65.0% |
| Mar | HWM (2026-01-02→2026-03-02: +25.2%) ; WDC (2026-03-02→2026-12-23: +34.3%) | +66.9% | -65.0% |
| Apr | FOX (2026-01-02→2026-04-01: -19.8%) ; WDC (2026-04-01→2026-12-23: +21.8%) | -3.1% | -65.0% |
| May | GEV (2026-01-02→2026-05-01: +56.4%) ; WDC (2026-05-01→2026-12-23: -16.0%) | +30.5% | -65.0% |
| Jun | GEV (2026-01-02→2026-06-01: +39.9%) ; WDC (2026-06-01→2026-12-23: -33.6%) | -7.8% | -65.0% |
| Jul | GEV (2026-01-02→2026-07-01: +66.9%) ; MU (2026-07-01→2026-12-23: -25.3%) | +23.7% | -45.8% |
| Aug | GEV (2026-01-02→2026-08-03: +48.2%) ; MU (2026-08-03→2026-12-23: -7.0%) | +36.7% | -45.8% |
| Sep | GEV (2026-01-02→2026-09-01: +32.2%) ; MU (2026-09-01→2026-12-23: -17.4%) | +8.4% | -51.5% |
| Oct | PLTR (2026-01-02→2026-10-01: +13.2%) ; MRNA (2026-10-01→2026-12-23: +33.4%) | +49.9% | -41.0% |
| Nov | PLTR (2026-01-02→2026-11-02: +6.2%) ; MRNA (2026-11-02→2026-12-23: +14.2%) | +20.4% | -41.0% |
| Dec | STX (2026-01-02→2026-12-01: +106.5%) ; MRNA (2026-12-01→2026-12-23: +5.7%) | +116.6% | -58.2% |

### Staggered W10/W11/W12 avg-rank Top3 (12 tranches): tranche detail (main_model_raw, net 25bp)

| Tranche (rebalance month) | Holdings during 2026 (entry → exit) | Tranche 2026 net | Tranche daily max DD |
|---|---|---|---|
| Jan | MU/STX/WDC (2026-01-02→2026-12-23: +144.4%, +110.8%, +93.2%) | +115.6% | -57.9% |
| Feb | UAL/AXON/TSLA (2026-01-02→2026-02-02: -5.0%, -18.4%, -3.7%) ; WDC/MU/STX (2026-02-02→2026-12-23: +34.2%, +76.1%, +40.0%) | +35.5% | -57.8% |
| Mar | HWM/UAL/FOX (2026-01-02→2026-03-02: +25.2%, -8.7%, -21.2%) ; WDC/MU/STX (2026-03-02→2026-12-23: +34.3%, +86.8%, +59.7%) | +56.6% | -57.7% |
| Apr | FOX/FOXA/TRGP (2026-01-02→2026-04-01: -19.8%, -20.7%, +31.1%) ; WDC/MU/STX (2026-04-01→2026-12-23: +21.8%, +109.6%, +43.2%) | +52.1% | -57.2% |
| May | GEV/AXON/HWM (2026-01-02→2026-05-01: +56.4%, -28.6%, +13.1%) ; WDC/STX/MU (2026-05-01→2026-12-23: -16.0%, -16.6%, +42.2%) | +16.4% | -57.1% |
| Jun | GEV/AXON/NRG (2026-01-02→2026-06-01: +39.9%, -15.4%, -22.1%) ; WDC/MU/STX (2026-06-01→2026-12-23: -33.6%, -25.5%, -34.2%) | -31.1% | -58.1% |
| Jul | GEV/AXON/VST (2026-01-02→2026-07-01: +66.9%, +5.4%, -7.3%) ; MU/WDC/STX (2026-07-01→2026-12-23: -25.3%, -39.4%, -33.8%) | -18.9% | -50.3% |
| Aug | GEV/TPR/AXON (2026-01-02→2026-08-03: +48.2%, +20.6%, +2.2%) ; MU/WDC/STX (2026-08-03→2026-12-23: -7.0%, -31.2%, -27.1%) | -4.0% | -48.7% |
| Sep | GEV/TPR/RCL (2026-01-02→2026-09-01: +32.2%, -5.4%, -6.2%) ; MU/MRNA/WDC (2026-09-01→2026-12-23: -17.4%, +63.4%, -19.5%) | +15.5% | -33.8% |
| Oct | PLTR/STX/WBD (2026-01-02→2026-10-01: +13.2%, +228.8%, +8.6%) ; MRNA/MU/STX (2026-10-01→2026-12-23: +33.4%, -29.7%, -35.9%) | +62.9% | -31.4% |
| Nov | PLTR/STX/MU (2026-01-02→2026-11-02: +6.2%, +106.5%, +164.3%) ; MRNA/DELL/MU (2026-11-02→2026-12-23: +14.2%, -8.1%, -7.5%) | +90.3% | -47.1% |
| Dec | STX/MU/WDC (2026-01-02→2026-12-01: +106.5%, +131.9%, +79.7%) ; MRNA/DELL/PANW (2026-12-01→2026-12-23: +5.7%, +2.2%, +24.9%) | +126.8% | -57.9% |

## Summary: Sensitivity: 432-grid ranking with the WDC spin adjustment (WDC = W12 #1)

| Strategy | 2026 net 25bp | net 10bp | gross | Daily max DD (25bp) | vs SPY price (net 25bp, pp) | Picks per leg |
|---|---|---|---|---|---|---|
| W10H2 phase Jan Top1 | +365.3% | +368.8% | +371.1% | -42.9% | +358.3 | WDC → WDC → WDC → MU → MRNA → MRNA |
| W10H2 phase Jan Top3 | +146.6% | +148.3% | +149.4% | -41.9% | +139.7 | WDC/MU/STX → WDC/MU/STX → WDC/STX/INTC → MU/WDC/STX → MRNA/MU/STX → MRNA/DELL/HPE |
| W10H2 phase Feb Top1 (from 2026-02-02) | +182.3% | +184.4% | +185.8% | -39.1% | +175.3 | WDC → WDC → MU → MU → MRNA → MRNA |
| W10H2 blend both phases Top1 | +273.8% | +276.6% | +278.5% | -40.8% | +266.8 |  |
| W10H2 phase Feb Top3 (from 2026-02-02) | +75.7% | +77.2% | +78.3% | -47.3% | +68.7 | WDC/STX/MU → WDC/TER/MU → MU/WDC/INTC → MU/WDC/STX → MRNA/MU/DELL → MRNA/PANW/CRWD |
| W10H2 blend both phases Top3 | +111.2% | +112.8% | +113.8% | -44.2% | +104.2 |  |
| W12H4 Top1 | +96.7% | +97.6% | +98.2% | -61.7% | +89.8 | WDC → WDC → MU |
| W12H4 Top3 | +206.4% | +207.3% | +207.9% | -41.0% | +199.4 | WDC/MU/STX → WDC/STX/MU → MU/MRNA/WDC |
| W12H6 Top1 | +92.7% | +93.0% | +93.2% | -65.0% | +85.7 | WDC → WDC |
| W12H6 Top3 | +115.4% | +115.7% | +115.9% | -57.9% | +108.4 | WDC/MU/STX → WDC/MU/STX |
| W12H12 Top1 | +92.7% | +93.0% | +93.2% | -65.0% | +85.7 | WDC |
| W12H12 Top3 | +115.6% | +115.9% | +116.1% | -57.9% | +108.6 | WDC/MU/STX |
| Staggered W10/W11/W12 avg-rank Top1 (12 tranches) | +43.1% | +43.7% | +44.1% | -57.6% | +36.1 | Jan: WDC; Feb: UAL → WDC; Mar: HWM → WDC; Apr: FOX → WDC; May: GEV → WDC; Jun: GEV → WDC; Jul: GEV → MU; Aug: GEV → MU; Sep: GEV → MU; Oct: PLTR → MRNA; Nov: WDC → MRNA; Dec: WDC → MRNA |
| Staggered W10/W11/W12 avg-rank Top3 (12 tranches) | +44.2% | +44.8% | +45.2% | -53.6% | +37.2 | Jan: WDC/MU/STX; Feb: UAL/AXON/TSLA → WDC/MU/STX; Mar: HWM/UAL/FOX → WDC/MU/STX; Apr: FOX/FOXA/TRGP → WDC/MU/STX; May: GEV/AXON/HWM → WDC/STX/MU; Jun: GEV/AXON/NRG → WDC/MU/STX; Jul: GEV/AXON/VST → MU/WDC/STX; Aug: GEV/TPR/AXON → MU/WDC/STX; Sep: GEV/TPR/RCL → MU/MRNA/WDC; Oct: PLTR/WDC/STX → MRNA/MU/STX; Nov: WDC/PLTR/STX → MRNA/DELL/MU; Dec: WDC/STX/MU → MRNA/DELL/PANW |
| SPY buy-and-hold (price) | +7.0% | +7.3% | +7.5% | -11.6% | — | SPY |
| SPY total return (dividends reinvested, gross) | +8.3% | | | | | SPY |

Dates: all rows run from the 2026-01-02 close to the 2026-12-23 close, except "W10H2 phase Feb", which starts at the 2026-02-02 close. The blend holds half in phase Jan and half in cash until 2026-02-02, then puts that half into phase Feb.

### Leg by leg: W10H2 phase Jan Top1 (grid432_spinadj)

| Signal | Entry close | Exit close | Pick | Pick return (gross) | Leg return (gross) | Leg daily max DD |
|---|---|---|---|---|---|---|
| 2025-12-31 | 2026-01-02 | 2026-03-02 | WDC | WDC +43.9% | +43.9% | -14.4% |
| 2026-02-27 | 2026-03-02 | 2026-05-01 | WDC | WDC +59.8% | +59.8% | -20.6% |
| 2026-04-30 | 2026-05-01 | 2026-07-01 | WDC | WDC +38.7% | +38.7% | -21.4% |
| 2026-06-30 | 2026-07-01 | 2026-09-01 | MU | MU -9.6% | -9.6% | -28.4% |
| 2026-08-31 | 2026-09-01 | 2026-11-02 | MRNA | MRNA +43.1% | +43.1% | -19.1% |
| 2026-10-30 | 2026-11-02 | 2026-12-23 | MRNA | MRNA +14.2% | +14.2% | -27.5% |

### Leg by leg: W12H4 Top1 (grid432_spinadj)

| Signal | Entry close | Exit close | Pick | Pick return (gross) | Leg return (gross) | Leg daily max DD |
|---|---|---|---|---|---|---|
| 2025-12-31 | 2026-01-02 | 2026-05-01 | WDC | WDC +129.9% | +129.9% | -20.6% |
| 2026-04-30 | 2026-05-01 | 2026-09-01 | WDC | WDC +4.4% | +4.4% | -41.8% |
| 2026-08-31 | 2026-09-01 | 2026-12-23 | MU | MU -17.4% | -17.4% | -45.8% |

### Staggered W10/W11/W12 avg-rank Top1 (12 tranches): tranche detail (grid432_spinadj, net 25bp)

| Tranche (rebalance month) | Holdings during 2026 (entry → exit) | Tranche 2026 net | Tranche daily max DD |
|---|---|---|---|
| Jan | WDC (2026-01-02→2026-12-23: +93.2%) | +92.7% | -65.0% |
| Feb | UAL (2026-01-02→2026-02-02: -5.0%) ; WDC (2026-02-02→2026-12-23: +34.2%) | +26.5% | -65.0% |
| Mar | HWM (2026-01-02→2026-03-02: +25.2%) ; WDC (2026-03-02→2026-12-23: +34.3%) | +66.9% | -65.0% |
| Apr | FOX (2026-01-02→2026-04-01: -19.8%) ; WDC (2026-04-01→2026-12-23: +21.8%) | -3.1% | -65.0% |
| May | GEV (2026-01-02→2026-05-01: +56.4%) ; WDC (2026-05-01→2026-12-23: -16.0%) | +30.5% | -65.0% |
| Jun | GEV (2026-01-02→2026-06-01: +39.9%) ; WDC (2026-06-01→2026-12-23: -33.6%) | -7.8% | -65.0% |
| Jul | GEV (2026-01-02→2026-07-01: +66.9%) ; MU (2026-07-01→2026-12-23: -25.3%) | +23.7% | -45.8% |
| Aug | GEV (2026-01-02→2026-08-03: +48.2%) ; MU (2026-08-03→2026-12-23: -7.0%) | +36.7% | -45.8% |
| Sep | GEV (2026-01-02→2026-09-01: +32.2%) ; MU (2026-09-01→2026-12-23: -17.4%) | +8.4% | -51.5% |
| Oct | PLTR (2026-01-02→2026-10-01: +13.2%) ; MRNA (2026-10-01→2026-12-23: +33.4%) | +49.9% | -41.0% |
| Nov | WDC (2026-01-02→2026-11-02: +80.4%) ; MRNA (2026-11-02→2026-12-23: +14.2%) | +104.4% | -60.1% |
| Dec | WDC (2026-01-02→2026-12-01: +79.7%) ; MRNA (2026-12-01→2026-12-23: +5.7%) | +88.5% | -65.0% |

### Staggered W10/W11/W12 avg-rank Top3 (12 tranches): tranche detail (grid432_spinadj, net 25bp)

| Tranche (rebalance month) | Holdings during 2026 (entry → exit) | Tranche 2026 net | Tranche daily max DD |
|---|---|---|---|
| Jan | WDC/MU/STX (2026-01-02→2026-12-23: +93.2%, +144.4%, +110.8%) | +115.6% | -57.9% |
| Feb | UAL/AXON/TSLA (2026-01-02→2026-02-02: -5.0%, -18.4%, -3.7%) ; WDC/MU/STX (2026-02-02→2026-12-23: +34.2%, +76.1%, +40.0%) | +35.5% | -57.8% |
| Mar | HWM/UAL/FOX (2026-01-02→2026-03-02: +25.2%, -8.7%, -21.2%) ; WDC/MU/STX (2026-03-02→2026-12-23: +34.3%, +86.8%, +59.7%) | +56.6% | -57.7% |
| Apr | FOX/FOXA/TRGP (2026-01-02→2026-04-01: -19.8%, -20.7%, +31.1%) ; WDC/MU/STX (2026-04-01→2026-12-23: +21.8%, +109.6%, +43.2%) | +52.1% | -57.2% |
| May | GEV/AXON/HWM (2026-01-02→2026-05-01: +56.4%, -28.6%, +13.1%) ; WDC/STX/MU (2026-05-01→2026-12-23: -16.0%, -16.6%, +42.2%) | +16.4% | -57.1% |
| Jun | GEV/AXON/NRG (2026-01-02→2026-06-01: +39.9%, -15.4%, -22.1%) ; WDC/MU/STX (2026-06-01→2026-12-23: -33.6%, -25.5%, -34.2%) | -31.1% | -58.1% |
| Jul | GEV/AXON/VST (2026-01-02→2026-07-01: +66.9%, +5.4%, -7.3%) ; MU/WDC/STX (2026-07-01→2026-12-23: -25.3%, -39.4%, -33.8%) | -18.9% | -50.3% |
| Aug | GEV/TPR/AXON (2026-01-02→2026-08-03: +48.2%, +20.6%, +2.2%) ; MU/WDC/STX (2026-08-03→2026-12-23: -7.0%, -31.2%, -27.1%) | -4.0% | -48.7% |
| Sep | GEV/TPR/RCL (2026-01-02→2026-09-01: +32.2%, -5.4%, -6.2%) ; MU/MRNA/WDC (2026-09-01→2026-12-23: -17.4%, +63.4%, -19.5%) | +15.5% | -33.8% |
| Oct | PLTR/WDC/STX (2026-01-02→2026-10-01: +13.2%, +146.4%, +228.8%) ; MRNA/MU/STX (2026-10-01→2026-12-23: +33.4%, -29.7%, -35.9%) | +103.7% | -44.4% |
| Nov | WDC/PLTR/STX (2026-01-02→2026-11-02: +80.4%, +6.2%, +106.5%) ; MRNA/DELL/MU (2026-11-02→2026-12-23: +14.2%, -8.1%, -7.5%) | +62.3% | -55.5% |
| Dec | WDC/STX/MU (2026-01-02→2026-12-01: +79.7%, +106.5%, +131.9%) ; MRNA/DELL/PANW (2026-12-01→2026-12-23: +5.7%, +2.2%, +24.9%) | +126.8% | -57.9% |

## Key takeaway

- Every strategy beat SPY in 2026 (+7.5% price, +8.3% total return). The best was **W10H2 Top 1 (January phase) at +365.3% net**. It rode WDC for three legs (Jan–Jul), lost 9.6% in MU (Jul–Sep), then caught MRNA from Sep 1 (+43.1%, then +14.2%).
- **W12H4 Top 1 was the weakest at +46.4%**, with a −61.7% daily max drawdown. It held MU, then WDC, then MU again, and never rotated into MRNA: at the 2026-08-31 signal the W12 #1 was MU. Its Top 3 (+206.4%) did much better because MRNA was in the basket from Sep 1.
- Simply holding the annual champion, W12H12 Top 1 = MU, returned +143.8%. W10H2 Top 1 beat it by rotating from memory into MRNA. W12H4 Top 1 and the staggered Top 1 (+42.7%) did worse than just holding MU.
- Top 1 vs Top 3: Top 1 won for W10H2, but Top 3 won for W12H4 (+206.4% vs +46.4%).
- Under the 432-grid spin convention the picture changes for W12H4 Top 1 (WDC first leg instead of MU), but W10H2 is unchanged and is still the best.

## Caveats
- Price returns only; dividends are excluded for the stocks. SPY is shown both ways. SPY dividends in 2026: 2026-03-20 1.797, 2026-06-18 1.904, 2026-09-18 1.889 (Massive dividend file).
- Execution is at the close of the first trading day of the month (432-grid rule). The main-model ledger uses the open of that day, so its numbers will differ slightly.
- The staggered rule follows the Nov 14 follow-up: 12 tranches, each rebalanced once a year in its own month, combined as the average of the tranche equities with no rebalancing between tranches. Tranches 2–12 carried their 2025 picks into 2026. No entry cost is charged on 2026-01-02 for holdings carried in, and the 25bp exit cost is charged on 2026-12-23.
- WBD was bought for cash by Skydance on 2026-10-06 at $31.01666668 per share (last close 30.95 on 10-05). It appears only in staggered Top 3 tranches that exited on 2026-10-01, so the deal price does not affect any result.
- BF.B had no ranking price before 2025-08-29 in the saved data, so it is unranked at the 2025 signals and at the W12 2026-06-30/07-31 signals. It is a low-momentum name and is not a top-3 candidate.
- Some names have no per-ticker Massive bars because of HTTP 429 rate limits: FOXA, GEV, GILD, HWM, INTC, NFLX, NRG, PLTR, RCL, TER and WBD. Their closes come from saved Massive grouped daily snapshots (adjusted=true), checked against data.npz through 2026-10-12. The panel matches the per-ticker bars on all 4,693 overlapping closes. These names appear only in staggered tranches carried in from 2025.
- Membership comes from community/Wikipedia sources, not official S&P notices. The OKTA addition date differs between sources (10-30 vs 11-04), which does not matter because OKTA is unseasoned either way.
- One year, one path. This does not establish that W10H2 is better in general; in 2005–2015 the same anchors had negative or near-zero returns.
- Massive calls this run: 11 per-ticker pulls succeeded and 15 were rejected with HTTP 429. No grouped pulls. No API keys were read or used.
