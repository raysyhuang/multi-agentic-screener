"""Stress-episode structure from a volatility index ALONE. No stock price, no membership, no return of any kind.
Episode rule of MAS-Panic section 6: an episode starts at the first close at or above the threshold and ends once
20 consecutive rows close below it. The file's rows are taken as the calendar, so remove rows for days the stock market
was closed before running (Cboe has published VIX on US market holidays since 2022).

  python3 vol_episodes.py FILE.csv START END [--thr 25 | --share 0.1769] [--date DATE --close CLOSE]

--thr    fixed threshold.
--share  threshold set at the level exceeded on that share of rows in START..END. 0.1769 is the share of Nasdaq sessions
         with VIX >= 25 in 2007-01-03..2026-11-12 (884 of 4,998). Uses index levels only."""
import sys, json, argparse, numpy as np, pandas as pd
ap = argparse.ArgumentParser(); ap.add_argument('file'); ap.add_argument('start', type=int); ap.add_argument('end', type=int)
ap.add_argument('--thr', type=float); ap.add_argument('--share', type=float); ap.add_argument('--date', default='DATE'); ap.add_argument('--close', default='CLOSE'); ap.add_argument('--gap', type=int, default=20)
a = ap.parse_args()
v = pd.read_csv(a.file); v['d'] = v[a.date].astype(str).str.replace('-', '').str[:8].astype(int); v = v[['d', a.close]].dropna().sort_values('d'); v = v[(v.d >= a.start) & (v.d <= a.end)]
thr = a.thr if a.thr is not None else float(np.quantile(v[a.close].values, 1 - a.share)) if a.share else 25.0
eps = []; cur = None; calm = 0
for d, c in zip(v.d.values, v[a.close].values):
    if c >= thr:
        if cur is None: cur = dict(start=int(d), stressed=0); eps.append(cur)
        cur['stressed'] += 1; cur['last'] = int(d); calm = 0
    elif cur is not None:
        calm += 1
        if calm >= a.gap: cur['closed'] = int(d); cur = None
L = np.array([e['stressed'] for e in eps]) if eps else np.array([0]); st = int((v[a.close] >= thr).sum())
print('%d..%d | threshold %.2f | rows %d | stressed %d (%.1f%%) | episodes %d | of 3 stressed rows or fewer: %d | median %g, longest %d | three longest hold %.0f%% of stressed rows' % (
    a.start, a.end, thr, len(v), st, 100 * st / max(1, len(v)), len(eps), int((L <= 3).sum()) if eps else 0, float(np.median(L)), int(L.max()), 100 * np.sort(L)[-3:].sum() / max(1, L.sum())))
print('episodes (start-last stressed row, stressed rows): ' + ', '.join('%d-%d (%d)' % (e['start'], e['last'], e['stressed']) for e in eps))
print('episode starts by year: ' + json.dumps({int(k): int(x) for k, x in pd.Series([e['start'] // 10000 for e in eps]).value_counts().sort_index().items()}))
