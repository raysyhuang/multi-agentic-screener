#!/usr/bin/env python3
"""A-hist blind vetting of Johnbrick123/sp500-data and Handoff Task 2 coverage probe.

Research only. Membership differences and price PRESENCE only.
This script never computes a return, a price change, or a ranking, and never
prints a price level. It reads only the 'close' column to test is-not-null.

Inputs (relative to --root, default this file's parent):
  raw/data/{members,membership_intervals,prices}.parquet   rolling 'data' release
  raw/snapshot-2026-12/{...}.parquet                       immutable monthly snapshot
  src/membership_intervals.csv                            shared pack, branch research/momentum-exchange @ 51c41d7
Outputs: out/*.csv
"""
import argparse, re, sys
from pathlib import Path
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--root", default=str(Path(__file__).resolve().parent))
args = ap.parse_args()
ROOT = Path(args.root)
OUT = ROOT / "out"
OUT.mkdir(exist_ok=True)

SUF = re.compile(r"-\d{6}$")

def norm(t: str) -> str:
    """Dot -> hyphen, upper-case. Keeps the -YYYYMM delisting suffix."""
    return str(t).strip().upper().replace(".", "-")

def base(t: str) -> str:
    """norm() and drop a trailing -YYYYMM delisting suffix."""
    return SUF.sub("", norm(t))

# ---------------------------------------------------------------- load
jb_m = pd.read_parquet(ROOT / "raw/data/members.parquet")
jb_iv = pd.read_parquet(ROOT / "raw/data/membership_intervals.parquet")
sn_m = pd.read_parquet(ROOT / "raw/snapshot-2026-12/members.parquet")
sn_iv = pd.read_parquet(ROOT / "raw/snapshot-2026-12/membership_intervals.parquet")
px = pd.read_parquet(ROOT / "raw/data/prices.parquet", columns=["date", "ticker", "close", "source"])
sh = pd.read_csv(ROOT / "src/membership_intervals.csv", dtype=str)
sh["start_date"] = pd.to_datetime(sh["start_date"])
sh["end_date_exclusive"] = pd.to_datetime(sh["end_date_exclusive"])

# trading calendar = SPY dates in prices.parquet (cross-checked against all dates)
cal = pd.DatetimeIndex(sorted(px.loc[px.ticker == "SPY", "date"].unique()))
all_dates = pd.DatetimeIndex(sorted(px.date.unique()))

def month_end_trading_day(period):
    lo = period.start_time.normalize(); hi = period.end_time.normalize()
    d = cal[(cal >= lo) & (cal <= hi)]
    return d.max()

def jb_members_on(iv, d):
    sel = iv[(iv.start <= d) & (iv.end.isna() | (iv.end > d))]
    return set(sel.ticker)

def sh_rows_on(d):
    return sh[(sh.start_date <= d) & (sh.end_date_exclusive.isna() | (sh.end_date_exclusive > d))]

def signal_ticker(row, d):
    """ticker_at_signal_by_month_end: plain ticker, or 'OLD from DATE; NEW from DATE; ...'."""
    v = row.ticker_at_signal_by_month_end
    if ";" not in v and " from " not in v:
        return v
    cur = row.engine_ticker
    for part in v.split(";"):
        t, _, ds = part.strip().partition(" from ")
        if pd.Timestamp(ds) <= d:
            cur = t.strip()
    return cur

# sanity: members.parquet snapshots equal intervals on every snapshot date
snap_dates = sorted(jb_m.date.unique())
g = jb_m.groupby("date").ticker.apply(set)
mism = sum(jb_members_on(jb_iv, d) != g[d] for d in snap_dates)
print(f"members.parquet snapshot dates {len(snap_dates)}; dates where snapshot != intervals[start,end): {mism}")

# ---------------------------------------------------------------- schema summary
schema_rows = []
for name, df in [("data/members.parquet", jb_m), ("data/membership_intervals.parquet", jb_iv),
                 ("data/prices.parquet", px), ("snapshot-2026-12/members.parquet", sn_m),
                 ("snapshot-2026-12/membership_intervals.parquet", sn_iv)]:
    r = {"file": name, "rows": len(df)}
    for c in df.columns:
        r[f"nulls_{c}"] = int(df[c].isna().sum())
    if "date" in df:
        r["date_min"] = df.date.min().date(); r["date_max"] = df.date.max().date()
    if "start" in df:
        r["start_min"] = df.start.min().date(); r["start_max"] = df.start.max().date()
    r["distinct_tickers"] = df.ticker.nunique()
    schema_rows.append(r)
pd.DataFrame(schema_rows).to_csv(OUT / "schema_summary.csv", index=False)

# ---------------------------------------------------------------- Step 2: membership diff
# overlap: shared file starts 1996-01-02; last completed month-end before today (2026-12-30) is 2026-11-30
periods = pd.period_range("1996-01", "2026-11", freq="M")
rn = pd.read_csv(ROOT / "raw/data/renames.csv")
ren_map = {base(o): base(nw) for o, nw in zip(rn.old, rn.new)}

def canon(t):
    """Follow Johnbrick renames.csv old -> new (chains included)."""
    seen = set()
    while t in ren_map and t not in seen:
        seen.add(t); t = ren_map[t]
    return t

# Same-company symbol differences NOT in renames.csv, identified from the residual lists.
# (shared symbol, johnbrick symbol, shared month range where it applies, note)
EXTRA_ALIASES = [
    ("IR", "TT", "1996-01", "2020-02", "Ingersoll-Rand plc 2010-2020, renamed Trane Technologies (TT) 2020-03; shared keeps IR"),
    ("FI", "FISV", "1996-01", "2026-11", "Fiserv: FI 2023-06..2025-11, back to FISV after; JB uses FISV throughout"),
    ("CMCSA", "CMCSK", "1996-01", "2002-10", "Comcast: S&P 500 line was the Class A special CMCSK until 2002-11; shared labels it CMCSA"),
    ("KORS", "CPRI", "1996-01", "2026-11", "Michael Kors -> Capri; shared lists KORS and CPRI as separate rows, v18 dedupe handles ranking"),
]

def extra_alias(sym_shared, month):
    for a, b, lo, hi, _ in EXTRA_ALIASES:
        if sym_shared == a and lo <= month <= hi:
            return b
    return None

diff_rows, me_rows, alias_rows = [], [], []
for per in periods:
    d = month_end_trading_day(per)
    mstr = str(per)
    J = jb_members_on(jb_iv, d)
    rows = sh_rows_on(d)
    S_engine = set(rows.engine_ticker)
    S_sig = set(signal_ticker(r, d) for r in rows.itertuples())
    Jn = {norm(t) for t in J}; Sn = {norm(t) for t in S_engine}
    Jb = {base(t) for t in J}; Sb = {base(t) for t in S_engine}
    Ssb = {base(t) for t in S_sig}
    # rename level: JB renames.csv, then extra aliases
    Jc = {canon(t) for t in Jb}
    Sc = {canon(t) for t in Sb}
    Sx = set()
    for t in Sc:
        a = extra_alias(t, mstr)
        Sx.add(canon(a) if a else t)
    only_jb_b = Jb - Sb; only_sh_b = Sb - Jb
    only_jb_c = Jc - Sc; only_sh_c = Sc - Jc
    only_jb_x = Jc - Sx; only_sh_x = Sx - Jc
    me_rows.append({
        "month": mstr, "month_end_trading_day": d.date(),
        "jb_members": len(J), "shared_members": len(S_engine),
        "raw_only_jb": len(J - S_engine), "raw_only_shared": len(S_engine - J),
        "norm_only_jb": len(Jn - Sn), "norm_only_shared": len(Sn - Jn),
        "base_only_jb": len(only_jb_b), "base_only_shared": len(only_sh_b),
        "base_sig_only_jb": len(Jb - Ssb), "base_sig_only_shared": len(Ssb - Jb),
        "rename_only_jb": len(only_jb_c), "rename_only_shared": len(only_sh_c),
        "alias_only_jb": len(only_jb_x), "alias_only_shared": len(only_sh_x),
    })
    label_of = {}
    for x in J:
        label_of.setdefault(base(x), []).append(x)
    for t in sorted(only_jb_b):
        c = canon(t)
        if c not in only_jb_c:
            cat = "rename_only(johnbrick renames.csv)"
        elif c not in only_jb_x:
            cat = "alias_only(same company, symbol not in renames.csv)"
        else:
            cat = "residual"
        diff_rows.append({"month": mstr, "month_end_trading_day": d.date(), "side": "only_in_johnbrick",
                          "base_ticker": t, "johnbrick_label": "|".join(sorted(label_of[t])), "shared_engine_ticker": "",
                          "category": cat, "in_shared_as_signal_ticker": t in Ssb})
    for t in sorted(only_sh_b):
        c = canon(t); a = extra_alias(c, mstr)
        if c not in only_sh_c:
            cat = "rename_only(johnbrick renames.csv)"
        elif (canon(a) if a else c) not in only_sh_x:
            cat = "alias_only(same company, symbol not in renames.csv)"
        else:
            cat = "residual"
        raw = sorted(x for x in S_engine if base(x) == t)
        diff_rows.append({"month": mstr, "month_end_trading_day": d.date(), "side": "only_in_shared",
                          "base_ticker": t, "johnbrick_label": "", "shared_engine_ticker": "|".join(raw),
                          "category": cat, "in_shared_as_signal_ticker": t in Ssb})
    for t in sorted(Jb & Sb):
        jr = sorted(x for x in J if base(x) == t); sr = sorted(x for x in S_engine if base(x) == t)
        if set(jr) != set(sr):
            kind = "dot_vs_hyphen" if {norm(x) for x in jr} == {norm(x) for x in sr} else "delisting_suffix"
            diff_rows.append({"month": mstr, "month_end_trading_day": d.date(), "side": "formatting_only",
                              "base_ticker": t, "johnbrick_label": "|".join(jr), "shared_engine_ticker": "|".join(sr),
                              "category": "formatting_only:" + kind, "in_shared_as_signal_ticker": t in Ssb})

me = pd.DataFrame(me_rows)
me.to_csv(OUT / "membership_diff_by_month.csv", index=False)
names = pd.DataFrame(diff_rows)
names.to_csv(OUT / "membership_diff_names.csv", index=False)

me["year"] = me.month.str[:4]
agg = {"month_ends": ("month", "count"), "first_month": ("month", "min"), "last_month": ("month", "max"),
       "jb_members_min": ("jb_members", "min"), "shared_members_min": ("shared_members", "min"), "shared_members_max": ("shared_members", "max")}
for c in ["raw_only_jb", "raw_only_shared", "norm_only_jb", "norm_only_shared", "base_only_jb", "base_only_shared",
          "base_sig_only_jb", "base_sig_only_shared", "rename_only_jb", "rename_only_shared", "alias_only_jb", "alias_only_shared"]:
    agg[c + "_member_months"] = (c, "sum")
yr = me.groupby("year").agg(**agg).reset_index()
names["year"] = names.month.str[:4]
for side in ["only_in_johnbrick", "only_in_shared"]:
    for cat, lab in [("residual", "residual"), ("rename_only(johnbrick renames.csv)", "rename"), ("alias_only(same company, symbol not in renames.csv)", "alias")]:
        sub = names[(names.side == side) & (names.category == cat)]
        u = sub.groupby("year").base_ticker.apply(lambda s: " ".join(sorted(set(s)))).rename(f"{lab}_{side}_tickers")
        yr = yr.merge(u.reset_index(), on="year", how="left")
fo = names[names.side == "formatting_only"]
yr = yr.merge(fo.groupby("year").base_ticker.apply(lambda s: len(set(s))).rename("unique_formatting_only").reset_index(), on="year", how="left")
yr = yr.fillna({c: "" for c in yr.columns if c.endswith("_tickers")}).fillna(0)
yr["unique_formatting_only"] = yr["unique_formatting_only"].astype(int)
num = [c for c in yr.columns if c.endswith("_member_months") or c == "month_ends"]
tot = {c: (yr[c].sum() if c in num else "") for c in yr.columns}
tot["year"] = "ALL"; tot["first_month"] = me.month.min(); tot["last_month"] = me.month.max()
yr = pd.concat([yr, pd.DataFrame([tot])], ignore_index=True)
yr.to_csv(OUT / "membership_diff_by_year.csv", index=False)

pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 400)
print("\n=== STEP 2 membership diff by year ===")
cols = ["year", "month_ends", "shared_members_min", "shared_members_max", "raw_only_jb_member_months", "raw_only_shared_member_months",
        "norm_only_jb_member_months", "norm_only_shared_member_months", "base_only_jb_member_months", "base_only_shared_member_months",
        "rename_only_jb_member_months", "rename_only_shared_member_months", "alias_only_jb_member_months", "alias_only_shared_member_months"]
print(yr[cols].to_string(index=False))
print("\nformatting-only rows by kind:", fo.category.value_counts().to_dict())
print(fo.groupby(["category", "johnbrick_label", "shared_engine_ticker"]).month.agg(months="count", first="min", last="max").reset_index().to_string(index=False))
print("\ncategory counts (member-month rows):")
print(names[names.side != "formatting_only"].groupby(["side", "category"]).size().to_string())
res = names[names.category == "residual"]
print("\nresidual names by year:")
for y, g in res.groupby("year"):
    a = sorted(set(g[g.side == "only_in_johnbrick"].base_ticker)); b = sorted(set(g[g.side == "only_in_shared"].base_ticker))
    print(y, "JB-only:", " ".join(a) if len(a) < 40 else f"{len(a)} tickers", "| shared-only:", " ".join(b))
print("\nresidual detail 2010+:")
rr = res[res.month >= "2010-01"]
if len(rr):
    print(rr.groupby(["side", "base_ticker", "johnbrick_label", "shared_engine_ticker"]).month.agg(months="count", first="min", last="max").reset_index().to_string(index=False))
al = names[names.category.str.startswith("alias_only")]
print("\nalias-only detail:")
print(al.groupby(["side", "base_ticker"]).month.agg(months="count", first="min", last="max").reset_index().to_string(index=False))

# snapshot-2026-12 vs rolling data: membership at each month-end in overlap (does release choice matter?)
snap_last = sn_m.date.max()
chg = 0
for per in periods:
    d = month_end_trading_day(per)
    if d <= snap_last and jb_members_on(sn_iv, d) != jb_members_on(jb_iv, d):
        chg += 1
print(f"\nmonth-ends where snapshot-2026-12 membership differs from rolling 'data' membership: {chg}")

# ---------------------------------------------------------------- Step 3: Task 2 coverage
t2_periods = pd.period_range("1995-12", "2005-01", freq="M")
px_nonnull = px[px.close.notna()]
have = set(zip(px_nonnull.ticker, px_nonnull.date))
px_tickers = set(px.ticker.unique())
px_by_base = {}
for t in px_tickers:
    px_by_base.setdefault(base(t), set()).add(t)
src_of = px_nonnull.set_index(["ticker", "date"]).source

# 1995-12 presence
d9512 = month_end_trading_day(pd.Period("1995-12", freq="M"))
snaps_9512 = [pd.Timestamp(x) for x in snap_dates if pd.Timestamp(x) <= d9512]
print(f"\n1995-12 month-end trading day {d9512.date()}; last members.parquet snapshot on/before it: {snaps_9512[-1].date()}; "
      f"snapshot exactly on month-end: {d9512 in set(pd.Timestamp(x) for x in snap_dates)}")

rows = []
for per in t2_periods:
    d = month_end_trading_day(per)
    idx = cal.get_loc(d)
    last3 = list(cal[max(0, idx - 2): idx + 1])
    last5 = list(cal[max(0, idx - 4): idx + 1])
    prior = [pd.Timestamp(x) for x in snap_dates if pd.Timestamp(x) <= d]
    J = jb_members_on(jb_iv, d)
    for t in sorted(J):
        exact = (t, d) in have
        in3 = any((t, x) in have for x in last3)
        in5 = any((t, x) in have for x in last5)
        alt = ""
        if not exact:
            cands = sorted(px_by_base.get(base(t), set()) - {t})
            hits = []
            for c in cands:
                if (c, d) in have:
                    hits.append(c)
            alt = "|".join(hits) if hits else ("candidates_no_close:" + "|".join(cands) if cands else "")
        rows.append({"month": str(per), "month_end_trading_day": d.date(), "ticker": t,
                     "membership_snapshot_used": prior[-1].date(),
                     "close_on_month_end": exact, "close_in_last3_trading_days": in3,
                     "close_in_last5_trading_days": in5,
                     "source_on_month_end": src_of.get((t, d), "") if exact else "",
                     "delisting_suffix": bool(SUF.search(t)),
                     "alt_symbol_with_close_on_month_end": alt})
t2 = pd.DataFrame(rows)
t2.to_csv(OUT / "task2_member_months.csv", index=False)

def cov(df):
    n = len(df); c = int(df.close_on_month_end.sum())
    return n, c, n - c, round(100.0 * c / n, 3) if n else None

out = []
for y in range(1995, 2006):
    sub = t2[t2.month.str[:4] == str(y)]
    n, c, u, p = cov(sub)
    out.append({"year": str(y), "month_ends": sub.month.nunique(), "member_months": n, "covered_exact": c,
                "uncovered_exact": u, "coverage_exact_pct": p,
                "covered_last3": int(sub.close_in_last3_trading_days.sum()),
                "covered_last5": int(sub.close_in_last5_trading_days.sum()),
                "uncovered_exact_recovered_by_alt_symbol": int(((~sub.close_on_month_end) & (sub.alt_symbol_with_close_on_month_end != "") & (~sub.alt_symbol_with_close_on_month_end.str.startswith("candidates_no_close"))).sum())})
for label, lo in [("1995-12..2005-01", "1995-12"), ("1996-01..2005-01", "1996-01")]:
    sub = t2[t2.month >= lo]
    n, c, u, p = cov(sub)
    out.append({"year": label, "month_ends": sub.month.nunique(), "member_months": n, "covered_exact": c,
                "uncovered_exact": u, "coverage_exact_pct": p,
                "covered_last3": int(sub.close_in_last3_trading_days.sum()),
                "covered_last5": int(sub.close_in_last5_trading_days.sum()),
                "uncovered_exact_recovered_by_alt_symbol": int(((~sub.close_on_month_end) & (sub.alt_symbol_with_close_on_month_end != "") & (~sub.alt_symbol_with_close_on_month_end.str.startswith("candidates_no_close"))).sum())})
cy = pd.DataFrame(out)
cy.to_csv(OUT / "task2_coverage_by_year.csv", index=False)
print("\n=== STEP 3 Task 2 coverage ===")
print(cy.to_string(index=False))

unc = t2[~t2.close_on_month_end]
if len(unc):
    us = unc.groupby("ticker").agg(months_missing=("month", lambda s: " ".join(s)), n_missing=("month", "count"),
                                   any_close_in_last3=("close_in_last3_trading_days", "any"),
                                   any_close_in_last5=("close_in_last5_trading_days", "any"),
                                   alt_symbol=("alt_symbol_with_close_on_month_end", lambda s: "|".join(sorted(set(x for x in s if x))))).reset_index()
else:
    us = pd.DataFrame(columns=["ticker", "months_missing", "n_missing", "any_close_in_last3", "any_close_in_last5", "alt_symbol"])
us.to_csv(OUT / "task2_uncovered_names.csv", index=False)
print("\nuncovered member-months:", len(unc), "unique tickers:", len(us))
if len(us):
    print(us.to_string(index=False))
# near misses: exact missing but close within last 3/5
nm = t2[(~t2.close_on_month_end) & (t2.close_in_last5_trading_days)]
print("uncovered on exact month-end but close within last 5 trading days:", len(nm))
# source mix of covered rows (presence provenance only)
print("\nsource of covered month-end rows:")
print(t2[t2.close_on_month_end].source_on_month_end.value_counts().to_string())
print("\nmember count per month-end (min/max):", t2.groupby("month").size().min(), t2.groupby("month").size().max())
print("month-ends:", t2.month.nunique())
