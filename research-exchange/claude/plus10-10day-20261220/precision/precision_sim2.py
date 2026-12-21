"""Supplement to precision_sim.py. SYNTHETIC outcomes only.
(1) a stress scenario with larger episode effects, anchored to the year-to-year spread of the published exploratory table
(2) skewed noise, to test the symmetry assumption behind the wild cluster bootstrap
(3) one formal read against a two-look plan (10 then 20 episodes) with the 5% error split 1% / 4%, and other splits of the same 5%
(4) width of the interval obtained by inverting the wild cluster bootstrap test, against the jackknife width
Parts (3b) and (4) were appended after parts (1)-(3) so the random stream, and therefore every earlier number, is unchanged."""
import sys, json, math, numpy as np, pandas as pd
from scipy import stats
STRUCT, MAIN, VERIFY, OUT = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
REPS, SEED = 6000, 20261222; rng = np.random.default_rng(SEED)
ST = json.load(open(STRUCT)); R = pd.DataFrame(ST['signals']); main = json.load(open(MAIN)); low = main['calibration']['low']
Sx = R[R.date <= 20261028]; ms2 = float((Sx.s10 ** 2).mean()); kappa = low['kappa']; V = kappa ** 2 * ms2
# (0) episode-effect SD implied by the published by-year differences (random-effects moment estimate; years stand in for episodes)
by = pd.DataFrame(json.load(open(VERIFY))['w1s_by_year']); by = by[by.n >= 20]
var_k = low['sd_date_effect'] ** 2 / by.dates + (1 - low['rhoE'] - low['rhoD']) * V / by.n; w = 1 / var_k
ybar = (w * by.r10_diff).sum() / w.sum(); Q = (w * (by.r10_diff - ybar) ** 2).sum()
tau2 = max(0.0, (Q - (len(by) - 1)) / (w.sum() - (w ** 2).sum() / w.sum())); tau = math.sqrt(tau2)
print('published by-year table: %d years with n>=20, Q = %.1f on %d df, implied episode-effect SD = %.2f%% (calibrated scenarios use %.2f%%)' % (len(by), Q, len(by) - 1, 100 * tau, 100 * low['sd_episode_effect']))
STRESS_TAU = max(0.015, tau)
SC = {'base (low dependence)': dict(tauE=low['sd_episode_effect'], tauD=low['sd_date_effect'], idio=math.sqrt((1 - low['rhoE'] - low['rhoD']) * V)),
      'stress (episode SD %.1f%%)' % (100 * STRESS_TAU): dict(tauE=STRESS_TAU, tauD=low['sd_date_effect'], idio=math.sqrt((1 - low['rhoE'] - low['rhoD']) * V)),
      # claim 2 (H minus QQQ) has no anchor in published numbers. ASSUMED: excess beta ~0.25 on a stressed 10-session index sigma ~6.4% adds ~1.6% per date,
      # mostly shared inside an episode because windows overlap. Indicative only.
      'QQQ-relative (assumed)': dict(tauE=0.020, tauD=0.016, idio=0.095)}
Hm = R[R.H & R.matched]; EPS = [(pd.factorize(df.date)[0].astype(np.int32), df.s10.values) for _, df in Hm.groupby('episode')]; DMAX = 64
rms = math.sqrt(ms2)
def build(G, N):
    slot = np.empty((REPS, N), np.int32); dg = np.empty((REPS, N), np.int32); s = np.empty((REPS, N))
    for r in range(REPS):
        pick = rng.integers(0, len(EPS), G); sizes = np.array([len(EPS[j][0]) for j in pick]); cnt = 1 + rng.multinomial(N - G, sizes / sizes.sum()); pos = 0
        for j in range(G):
            dc, sv = EPS[pick[j]]; k = cnt[j]; ii = rng.integers(0, len(sv), k)
            slot[r, pos:pos + k] = j; s[r, pos:pos + k] = sv[ii]; dg[r, pos:pos + k] = j * DMAX + np.minimum(dc[ii], DMAX - 1); pos += k
    return slot, dg, s
def sums(slot, d, G):
    S = np.zeros((REPS, G)); n = np.zeros((REPS, G)); rr = np.repeat(np.arange(REPS), slot.shape[1])
    np.add.at(S, (rr, slot.ravel()), d.ravel()); np.add.at(n, (rr, slot.ravel()), 1.0); return S, n
def W_of(G): 
    if G <= 12:
        k = np.arange(2 ** G)[:, None]; return (((k >> np.arange(G)) & 1) * 2 - 1).astype(float)
    return rng.choice([-1.0, 1.0], size=(1999, G))
def wcr(S, n, W):
    G = S.shape[1]; Nv = n.sum(1); th = S.sum(1) / Nv; u = S - th[:, None] * n; c = G / (G - 1)
    t = th * Nv / np.sqrt(c * (u ** 2).sum(1))
    num = S @ W.T / Nv[:, None]; ss = (S ** 2).sum(1)[:, None] - 2 * num * ((S * n) @ W.T) + num ** 2 * (n ** 2).sum(1)[:, None]
    tb = num * Nv[:, None] / np.sqrt(c * np.maximum(ss, 1e-300)); return (np.abs(tb) >= np.abs(t)[:, None] - 1e-12).mean(1), th
def cv3(S, n):
    G = S.shape[1]; Nv = n.sum(1); th = S.sum(1) / Nv; loo = (S.sum(1)[:, None] - S) / (Nv[:, None] - n)
    return th, np.sqrt((G - 1) / G * ((loo - th[:, None]) ** 2).sum(1)) * stats.t.ppf(0.975, G - 1)
def noise(slot, dg, s, G, sc, skew=0):
    if skew == 0:
        a = rng.normal(size=(REPS, G)); b = rng.normal(size=(REPS, G * DMAX)); e = rng.standard_t(4, size=slot.shape) / math.sqrt(2)
    else:      # skewed: centred exponential (skewness 2) for the common effects, centred gamma(4) (skewness 1) for the entry noise
        a = skew * (rng.exponential(size=(REPS, G)) - 1); b = skew * (rng.exponential(size=(REPS, G * DMAX)) - 1); e = skew * (rng.gamma(4.0, size=slot.shape) - 4) / 2
    return np.take_along_axis(a * sc['tauE'], slot, 1) + np.take_along_axis(b * sc['tauD'], dg, 1) + e * sc['idio'] * s / rms
out = {'episode_sd_from_published_table': tau, 'rows': [], 'skew': [], 'two_look': [], 'splits': [], 'inversion': []}
SPLITS = ((0.04, 0.01), (0.025, 0.025), (0.01, 0.04))
print('\n=== (1) one formal read: base against stress, historical episode sizes, wild cluster bootstrap (and jackknife for width) ===')
print(' G     N  scenario                       false PASS  coverage  half-width   P(PASS) at +0.5%  +1.0%  +1.5%  +2.0%  +3.0%')
for G, N in ((10, 300), (10, 450), (15, 650), (20, 900), (30, 1300)):
    slot, dg, s = build(G, N); W = W_of(G)
    for name, sc in SC.items():
        d = noise(slot, dg, s, G, sc); S0, n = sums(slot, d, G); p0, th0 = wcr(S0, n, W); _, hw = cv3(S0, n)
        row = dict(G=G, N=N, scenario=name, false_pass=float(((p0 < .05) & (th0 > 0)).mean()), coverage=float((p0 >= .05).mean()), hw_cv3=float(hw.mean()), true_se=float(th0.std()))
        for mu in (0.005, 0.01, 0.015, 0.02, 0.03):
            p, th = wcr(S0 + mu * n, n, W); row['pass_%g' % mu] = float(((p < .05) & (th > 0)).mean())
        out['rows'].append(row)
        print('%2d %5d  %-30s   %5.1f%%    %5.1f%%    %5.2f%%         %5.1f%%        %5.1f%% %5.1f%% %5.1f%% %5.1f%%' % (G, N, name, 100 * row['false_pass'], 100 * row['coverage'], 100 * row['hw_cv3'],
              100 * row['pass_0.005'], 100 * row['pass_0.01'], 100 * row['pass_0.015'], 100 * row['pass_0.02'], 100 * row['pass_0.03']))
print('\n=== (2) skewed noise at mu = 0: does the symmetry assumption matter? (nominal 2.5% each side, 95% coverage) ===')
for G, N in ((10, 450), (20, 900)):
    slot, dg, s = build(G, N); W = W_of(G)
    for sk, lab in ((1, 'right-skewed'), (-1, 'left-skewed')):
        d = noise(slot, dg, s, G, SC['base (low dependence)'], skew=sk); S0, n = sums(slot, d, G); p0, th0 = wcr(S0, n, W); th, hw = cv3(S0, n)
        m = S0 / n; em = m.mean(1); eh = stats.t.ppf(.975, G - 1) * m.std(1, ddof=1) / math.sqrt(G)
        r = dict(G=G, N=N, noise=lab, wcr_pass=float(((p0 < .05) & (th0 > 0)).mean()), wcr_fail=float(((p0 < .05) & (th0 < 0)).mean()), cv3_pass=float((th - hw > 0).mean()), cv3_fail=float((th + hw < 0).mean()),
                 ep_pass=float((em - eh > 0).mean()), ep_fail=float((em + eh < 0).mean())); out['skew'].append(r)
        print('G=%2d N=%4d %-12s | wild bootstrap: false PASS %.1f%% false FAIL %.1f%% | jackknife: %.1f%% / %.1f%% | episode-weighted t: %.1f%% / %.1f%%' % (G, N, lab, 100 * r['wcr_pass'], 100 * r['wcr_fail'], 100 * r['cv3_pass'], 100 * r['cv3_fail'], 100 * r['ep_pass'], 100 * r['ep_fail']))
print('\n=== (3) one read against two looks (look 1 at 10 episodes with p < 0.01, look 2 at 20 episodes with p < 0.04) ===')
G, N = 20, 900; slot, dg, s = build(G, N); W10 = W_of(10); W20 = W_of(20)
for name, sc in SC.items():
    d = noise(slot, dg, s, G, sc); S0, n = sums(slot, d, G)
    for mu in (0.0, 0.01, 0.015, 0.02):
        S = S0 + mu * n; p1, t1 = wcr(S[:, :10], n[:, :10], W10); p2, t2 = wcr(S, n, W20)
        one10 = (p1 < .05) & (t1 > 0); one20 = (p2 < .05) & (t2 > 0); e1 = (p1 < .01) & (t1 > 0); f1 = (p1 < .01) & (t1 < 0); two = e1 | (~e1 & ~f1 & (p2 < .04) & (t2 > 0))
        r = dict(scenario=name, mu=mu, one_read_10=float(one10.mean()), one_read_20=float(one20.mean()), two_look_early=float(e1.mean()), two_look_total=float(two.mean())); out['two_look'].append(r)
        print('%-30s true edge %+.1f%% | one read at 10 episodes %5.1f%% | one read at 20 episodes %5.1f%% | two looks: early PASS %5.1f%%, PASS by look 2 %5.1f%%' % (name, 100 * mu, 100 * r['one_read_10'], 100 * r['one_read_20'], 100 * r['two_look_early'], 100 * r['two_look_total']))
        for a1, a2 in SPLITS:
            E1 = (p1 < a1) & (t1 > 0); F1 = (p1 < a1) & (t1 < 0); go = ~E1 & ~F1
            out['splits'].append(dict(scenario=name, mu=mu, a1=a1, a2=a2, early_pass=float(E1.mean()), total_pass=float((E1 | (go & (p2 < a2) & (t2 > 0))).mean()), total_fail=float((F1 | (go & (p2 < a2) & (t2 < 0))).mean())))
print('\n=== (3b) other ways to split the same 5%% over two looks (look 1 at 10 episodes, look 2 at 20). Bonferroni splits: total error <= 5%% whatever the dependence ===')
print('scenario                        split (look1/look2)   true edge:   0%% [PASS | FAIL]      +1.0%% [early | total]   +1.5%% [early | total]   +2.0%% [early | total]')
SP = pd.DataFrame(out['splits'])
for name in SC:
    for a1, a2 in SPLITS:
        g = SP[(SP.scenario == name) & (SP.a1 == a1) & (SP.a2 == a2)].set_index('mu')
        print('%-30s  %4.1f%% / %4.1f%%                  %4.1f%% | %4.1f%%          %5.1f%% | %5.1f%%          %5.1f%% | %5.1f%%          %5.1f%% | %5.1f%%' % (name, 100 * a1, 100 * a2, 100 * g.total_pass[0.0], 100 * g.total_fail[0.0],
              100 * g.early_pass[0.01], 100 * g.total_pass[0.01], 100 * g.early_pass[0.015], 100 * g.total_pass[0.015], 100 * g.early_pass[0.02], 100 * g.total_pass[0.02]))
def wcr_at(S, n, W, th0):
    """p-value of the restricted wild cluster bootstrap test of H0: mean = th0, with a separate th0 per replication."""
    G = S.shape[1]; Nv = n.sum(1); th = S.sum(1) / Nv; u = S - th[:, None] * n; c = G / (G - 1)
    t = (th - th0) * Nv / np.sqrt(c * (u ** 2).sum(1)); ur = S - th0[:, None] * n
    num = ur @ W.T / Nv[:, None]; ss = (ur ** 2).sum(1)[:, None] - 2 * num * ((ur * n) @ W.T) + num ** 2 * (n ** 2).sum(1)[:, None]
    tb = num * Nv[:, None] / np.sqrt(c * np.maximum(ss, 1e-300)); return (np.abs(tb) >= np.abs(t)[:, None] - 1e-12).mean(1)
def invert(S, n, W):
    """95% interval = the set of th0 not rejected at 5%, found by bisection on each side of the estimate."""
    G = S.shape[1]; Nv = n.sum(1); th = S.sum(1) / Nv; u = S - th[:, None] * n; se = np.sqrt(G / (G - 1) * (u ** 2).sum(1)) / Nv; ends = []
    for sgn in (-1.0, 1.0):
        near = th.copy(); far = th + sgn * 40 * se                       # p(near) = 1, p(far) < 0.05
        for _ in range(34):
            mid = (near + far) / 2; keep = wcr_at(S, n, W, mid) >= 0.05; near = np.where(keep, mid, near); far = np.where(keep, far, mid)
        ends.append(near)
    return th, ends[0], ends[1]
print('\n=== (4) width of the test-inversion interval (the interval the pre-registration reports) against the jackknife width ===')
for G, N in ((10, 300), (10, 450), (20, 900)):
    slot, dg, s = build(G, N); W = W_of(G)
    for name, sc in SC.items():
        d = noise(slot, dg, s, G, sc); S0, n = sums(slot, d, G); th, lo, hi = invert(S0, n, W); _, hw = cv3(S0, n)
        r = dict(G=G, N=N, scenario=name, hw_inversion_mean=float(((hi - lo) / 2).mean()), hw_inversion_median=float(np.median((hi - lo) / 2)), hw_cv3_mean=float(hw.mean()), coverage=float(((lo <= 0) & (hi >= 0)).mean()),
                 asym=float(np.mean((hi - th) / np.maximum(th - lo, 1e-12)))); out['inversion'].append(r)
        print('G=%2d N=%4d %-30s inversion half-width: mean %.2f%%, median %.2f%% | jackknife half-width: mean %.2f%% | coverage of the inverted interval %.1f%%' % (G, N, name, 100 * r['hw_inversion_mean'], 100 * r['hw_inversion_median'], 100 * r['hw_cv3_mean'], 100 * r['coverage']))
json.dump(out, open(OUT, 'w'), indent=1)
