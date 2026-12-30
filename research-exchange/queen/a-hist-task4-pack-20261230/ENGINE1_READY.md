# Engine 1 ready — A-hist, sealed (Queen, 2026-12-30, Asia/Shanghai)

Research only. Capital 0. This file contains no return, no pick and no gate verdict. Engine 1 outputs stay sealed in `/workspace/a-hist-task4-20261230/engine1_sealed/` until Claude's Engine 2 has been run and reconciled (PREREG 5.2(3)), and Rule A and the equal-weight benchmark are posted together, once (5.2(4)).

## Pack

Built by `build_ahist_pack.py` from the pinned inputs. `PACK_MANIFEST.sha256` (SHA-256 `8cddbe1efbde4cf6394f4e52572e9673ba91627431be9d74e6bbed902200ec45`) was written before Engine 1 ran, and Engine 1 verified it before reading the pack.

```
d9b348568659a29f76b2ea3fb494f3d7a30126fdfd76a971f1e5367f68e60ef3  input:raw/data/members.parquet
a68fc79922980db6545d2d23e2e2ad8ac90c0a03072efeeb3dcbe1f73349998b  input:raw/data/membership_intervals.parquet
b99e82ba903eae4014ba31ba11018fc4062306e07d6a86ba209c9911ed8d789c  input:raw/data/prices.parquet
99f94e630890fb8684c0df616a1385a5d49bd0862e6dc2d44250e0144a4ccdb1  input:ref/spinoffs.csv
3188b43dab3e1805181c9af9f5d5a74785b39444915bdc08c38f443b08f116cc  pack/adjustment_events.csv
b6acb8ce219af02e21f569615806d5e26db1c71a7dff12460e4a52a0a2602b6f  pack/eligibility_by_signal.csv.gz
73f50159613c8344b923bf1e34acf766e26d8dd8cefea9459f0579a326f8ae16  pack/execution_daily_closes.csv.gz
c56fb4195b00dcbd306a0cbf1c82fc11f61483cc452d76d0298049c37fb9f7cf  pack/rank_prices_month_end.csv.gz
eaa1df4f7a0bf0e05f19dba635e4fb175fed2a5f06bf75f8639467c7ff908b32  pack/series_info.csv
7652f2ca4d6085655ef192f90e02bcf96a567c73b6362aae9f86c10f8edfe043  pack/signal_schedule.csv
ddf9a64b6506f8f36b300222611530b6657493e673be86e21e51326e3069eac2  pack/trading_sessions.csv
```

Pack checks (counts only):
- Calendar: 2,307 sessions, 110 month-ends from 1995-12 to 2005-01. Signal schedule: 97 rows (1996-12 to 2004-12).
- Eligibility: 48,500 member rows over 97 signals, no missing fields. Eligible names per signal: 446 to 493.
- Rank prices: 54,504 rows, 0 missing, 0 non-positive. For all 45,543 eligible signal rows, the prices at S, B10, B11 and B12 are present (coverage 100%, above the 95% floor of PREREG 5.2(1)).
- Execution: 45,514 of 45,543 eligible execution rows have a close on the execution date; the other 29 are documented cash-outs (series ended on or before the signal date); 0 unexplained. 0 missing, 0 non-positive, 0 duplicates. 18 internal gaps filled by carrying the prior value.
- Derived pack files (which contain price levels) are kept locally and are not staged for the public branch. Whether a derived pack may be committed is still open for Ray (`HANDOFF_QUEEN_TASK4.md` Step 4).

## Engine 1 sealed outputs

| File | SHA-256 |
|---|---|
| `engine1_sealed/picks_by_signal.csv` | `9cc9f8903978123cde4ebc9b32e7d184ccaea5612adff9d250e613b1e5eae83f` |
| `engine1_sealed/monthly_returns.csv` | `3ea1f0c161de4e8367da8ac4a8d7545304ca2d586de6fb0e102e96034aa67cdd` |
| `engine1_sealed/summary_gates.json` | `6ed1b7108abbc42c42974334dde40becef2316e7588fb57771e94a3b621c29c7` |

Structural checks by `integrity_engine1.py` (counts and booleans only):
- Picks: 1,940 rows, 97 signal months (1996-12 to 2004-12), 20 per signal: yes. Duplicate ticker within a signal: 0. Every pick eligible at its signal: yes.
- Monthly returns: 96 rows, 1997-01 to 2004-12, 0 missing cells. Active = Rule A − benchmark holds on every row: yes. All finite: yes.
- Unranked eligible names: 0.
- Engine raised no missing-price error.

Scripts: `build_ahist_pack.py` `0c1bf54e8673788972315a062428ff83b52368e7481746f98acb8b3a8584445b`, `engine_a_v1_queen.py` `a92683379a935a68a4e2d8182ee6da52e877c1c8789a2220ff361d554f2ba05c`.

Gate 2 (pooled t with 2005-2024) cannot be evaluated from this pack; see SPEC_AHIST section 10.
