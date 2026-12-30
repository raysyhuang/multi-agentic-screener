import sys, json, math
import numpy as np, pandas as pd
q = pd.read_csv(sys.argv[1]); c = pd.read_csv(sys.argv[2])
assert list(q.holding_month) == list(c.holding_month) and len(q) == 96
out = {}
for col in ('rule_a_net', 'ew_eligible_net', 'active'):
    out['max_abs_monthly_diff_' + col] = float((q[col] - c[col]).abs().max())
def ann(r): return float(np.prod(1 + r.values) ** (12 / len(r)) - 1)
def mdd(r):
    v = np.concatenate([[1.0], np.cumprod(1 + r.values)]); pk = np.maximum.accumulate(v); return float((v / pk - 1).min())
for name, df in (('engine1', q), ('engine2', c)):
    out[name] = dict(rule_a_ann=ann(df.rule_a_net), ew_ann=ann(df.ew_eligible_net), rule_a_mdd=mdd(df.rule_a_net), ew_mdd=mdd(df.ew_eligible_net),
                     mean_active_monthly=float(df.active.mean()), active_ann_pp=float(df.active.mean() * 1200),
                     active_t=float(df.active.mean() / (df.active.std(ddof=1) / math.sqrt(96))),
                     months_active_positive=int((df.active > 0).sum()))
out['ann_diff_rule_a_pp'] = abs(out['engine1']['rule_a_ann'] - out['engine2']['rule_a_ann']) * 100
out['ann_diff_ew_pp'] = abs(out['engine1']['ew_ann'] - out['engine2']['ew_ann']) * 100
# gate 1 bootstrap (on engine 2 series; spec section 10)
def boot(act):
    n, block = 96, 12; rng = np.random.default_rng(20261205); means = np.empty(10000)
    for i in range(10000):
        starts = rng.integers(0, n - block + 1, size=8)
        idx = np.concatenate([np.arange(s, s + block) for s in starts])[:n]; means[i] = act[idx].mean()
    return [float(x) for x in np.percentile(means, [2.5, 97.5])]
out['boot_e1'] = boot(q.active.values); out['boot_e2'] = boot(c.active.values)
# gate 2, fixed formula
blocks = [(120, -0.02132659176648201, -0.6929520513858249), (120, 0.047161591276817155, 1.5598863623826877)]
def stats(n, per_year, t):
    m = per_year / 12; s = m * math.sqrt(n) / t; return n, n * m, (n - 1) * s * s + n * m * m
def pooled(parts):
    N = sum(p[0] for p in parts); S = sum(p[1] for p in parts); SS = sum(p[2] for p in parts)
    M = S / N; V = (SS - N * M * M) / (N - 1); return M / math.sqrt(V / N), M * 1200, N
seen = [stats(*b) for b in blocks]
out['check_seen_pooled_t'] = pooled(seen)[0]
for name, df in (('engine1', q), ('engine2', c)):
    a = df.active.values
    out['gate2_' + name] = pooled(seen + [(96, float(a.sum()), float((a * a).sum()))])
# by calendar year, engine 2
c['year'] = c.holding_month.str[:4]
out['yearly_e2'] = {y: [float(np.prod(1 + g.rule_a_net) - 1), float(np.prod(1 + g.ew_eligible_net) - 1)] for y, g in c.groupby('year')}
print(json.dumps(out, indent=1))
