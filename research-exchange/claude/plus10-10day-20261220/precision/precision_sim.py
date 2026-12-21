"""Precision simulation for MAS-Panic. SYNTHETIC outcomes only. Inputs: structure.json (counts and ex-ante sigmas, no returns)
and one published number, the exploratory block-bootstrap standard error (0.319%), used to scale the noise.
Model for the pair difference of entry i (episode g, signal date t):  d = mu + a_g + b_t + e_i
  a_g ~ N(0, rhoE*V)   b_t ~ N(0, rhoD*V)   e_i = sqrt(1-rhoE-rhoD) * kappa * s_i * (t4 / sqrt2)     V = kappa^2 * mean(s^2)
s_i is the entry's ex-ante 10-session sigma. kappa is solved so the model reproduces the published SE under 20-session blocks."""
import sys, json, math, time, numpy as np, pandas as pd
from scipy import stats
STRUCT, OUT = sys.argv[1], sys.argv[2]
REPS, B, SEED = 4000, 999, 20261221
rng = np.random.default_rng(SEED)
ST = json.load(open(STRUCT)); R = pd.DataFrame(ST['signals'])
PUBLISHED_SE = (0.0166 - 0.0041) / (2 * 1.96)           # exploratory W1s R10 difference, 95% interval +0.41..+1.66
DEP = {'low': (0.01, 0.02), 'moderate': (0.03, 0.05), 'high': (0.08, 0.10)}
MUS = [0.0, 0.005, 0.01, 0.015, 0.02]; MU_FINE = np.arange(0, 0.0401, 0.0025)

# ---- calibration on the S ledger (the exploratory sample), structure only
Sx = R[R.date <= 20261028]; Ns = len(Sx); ms2 = float((Sx.s10 ** 2).mean())
n_gb = Sx.groupby(['episode', 'block']).size().values; n_g = Sx.groupby('episode').size().values; m_t = Sx.groupby('date').size().values
cal = {}
for name, (rE, rD) in DEP.items():
    kappa = PUBLISHED_SE * Ns / math.sqrt(ms2 * (rE * (n_gb ** 2).sum() + rD * (m_t ** 2).sum() + (1 - rE - rD) * Ns))
    V = kappa ** 2 * ms2
    true_se = math.sqrt(V * (rE * (n_g ** 2).sum() + rD * (m_t ** 2).sum() + (1 - rE - rD) * Ns)) / Ns
    cal[name] = dict(rhoE=rE, rhoD=rD, kappa=kappa, sd_entry=math.sqrt(V), sd_episode_effect=math.sqrt(rE * V), sd_date_effect=math.sqrt(rD * V), implied_true_se_exploratory=true_se,
                     implied_t_exploratory=0.0093 / true_se)
    print('calibration %-8s rhoE %.2f rhoD %.2f | kappa %.2f | per-entry SD %.1f%% | episode-effect SD %.2f%% | date-effect SD %.2f%% | implied true SE of the exploratory estimate %.2f%% (t = %.1f)' % (
        name, rE, rD, kappa, 100 * math.sqrt(V), 100 * math.sqrt(rE * V), 100 * math.sqrt(rD * V), 100 * true_se, 0.0093 / true_se))

# ---- historical matched-H episode structures
Hm = R[R.H & R.matched]
EPS = []
for g, df in Hm.groupby('episode'):
    dcode = pd.factorize(df.date)[0]
    EPS.append((dcode.astype(np.int32), df.s10.values.astype(float)))
mbar = len(Hm) / Hm.date.nunique(); DMAX = 64
print('historical qualifying episodes %d, matched H entries %d, entries per signal date %.2f' % (len(EPS), len(Hm), mbar))

def build(G, N, pattern):
    slot = np.empty((REPS, N), np.int32); dgid = np.empty((REPS, N), np.int32); s = np.empty((REPS, N))
    for r in range(REPS):
        pick = rng.integers(0, len(EPS), G)
        if pattern == 'historical':
            sizes = np.array([len(EPS[j][0]) for j in pick]); extra = rng.multinomial(N - G, sizes / sizes.sum()); cnt = 1 + extra
        elif pattern == 'balanced':
            cnt = np.full(G, N // G); cnt[: N - cnt.sum()] += 1
        else:                                   # concentrated: one episode holds 60% of the entries
            big = int(round(0.6 * N)); rest = N - big; cnt = np.full(G, rest // (G - 1)); cnt[0] = big; cnt[1: 1 + (N - cnt.sum())] += 1
        pos = 0
        for j in range(G):
            dc, sv = EPS[pick[j]]; k = cnt[j]; ii = rng.integers(0, len(sv), k)
            slot[r, pos:pos + k] = j; s[r, pos:pos + k] = sv[ii]
            if pattern == 'historical': dd = dc[ii]
            else: dd = np.arange(k) % max(1, int(math.ceil(k / mbar)))
            dgid[r, pos:pos + k] = j * DMAX + np.minimum(dd, DMAX - 1); pos += k
    n = np.zeros((REPS, G)); np.add.at(n, (np.repeat(np.arange(REPS), N), slot.ravel()), 1.0)
    return slot, dgid, s, n

def weights(G):
    if G <= 12:
        k = np.arange(2 ** G)[:, None]; return (((k >> np.arange(G)) & 1) * 2 - 1).astype(float)      # full Rademacher enumeration
    return rng.choice([-1.0, 1.0], size=(1999, G))

def wcr_p(S, n, theta0, W, Ntot):
    """Restricted wild cluster bootstrap p-value for H0: mean = theta0, CR1-studentised, vectorised over replications."""
    G = S.shape[1]; th = S.sum(1) / Ntot; u = S - th[:, None] * n
    t = (th - theta0) / np.sqrt(G / (G - 1) * (u ** 2).sum(1)) * Ntot
    ur = S - theta0 * n
    num = ur @ W.T / Ntot
    ss = (ur ** 2).sum(1)[:, None] - 2 * num * ((ur * n) @ W.T) + num ** 2 * (n ** 2).sum(1)[:, None]
    tb = num * Ntot / np.sqrt(G / (G - 1) * np.maximum(ss, 1e-300))
    return (np.abs(tb) >= np.abs(t)[:, None] - 1e-12).mean(1), th

res = []; t0 = time.time()
for G in (10, 15, 20, 30):
    tc = stats.t.ppf(0.975, G - 1); C = rng.multinomial(G, np.ones(G) / G, size=B).astype(float); W = weights(G)
    for N in (300, 500, 1000):
        for pattern in ('historical', 'balanced', 'concentrated'):
            slot, dgid, s, n = build(G, N, pattern)
            share_max = float((n.max(1) / N).mean())
            for dep, (rE, rD) in DEP.items():
                k = cal[dep]['kappa']; V = k * k * ms2
                a = rng.normal(size=(REPS, G)) * math.sqrt(rE * V); b = rng.normal(size=(REPS, G * DMAX)) * math.sqrt(rD * V)
                e = rng.standard_t(4, size=(REPS, N)) / math.sqrt(2.0) * math.sqrt(1 - rE - rD) * k * s
                d = np.take_along_axis(a, slot, 1) + np.take_along_axis(b, dgid, 1) + e
                S0 = np.zeros((REPS, G)); np.add.at(S0, (np.repeat(np.arange(REPS), N), slot.ravel()), d.ravel())
                th0 = S0.sum(1) / N
                u = S0 - th0[:, None] * n; se1 = np.sqrt(G / (G - 1) * (u ** 2).sum(1)) / N
                loo = (S0.sum(1)[:, None] - S0) / (N - n); se3 = np.sqrt((G - 1) / G * ((loo - th0[:, None]) ** 2).sum(1))
                bs = (S0 @ C.T) / (n @ C.T); plo, phi = np.percentile(bs, [2.5, 97.5], axis=1)
                m = S0 / n; em = m.mean(1); ese = m.std(1, ddof=1) / math.sqrt(G)
                row = dict(G=G, N=N, pattern=pattern, dep=dep, share_max=share_max, true_se=float(th0.std(ddof=1)),
                           hw_cr1=float((tc * se1).mean()), hw_cv3=float((tc * se3).mean()), hw_pct=float(((phi - plo) / 2).mean()), hw_ep=float((tc * ese).mean()))
                for mu in MUS:
                    S = S0 + mu * n; th = th0 + mu
                    p, _ = wcr_p(S, n, 0.0, W, N)
                    P = {'cr1': th - tc * se1 > 0, 'cv3': th - tc * se3 > 0, 'pct': plo + mu > 0, 'wcr': (p < 0.05) & (th > 0), 'ep_t': em + mu - tc * ese > 0}
                    P['v11'] = P['pct'] & P['ep_t']; P['cv3_wcr'] = P['cv3'] & P['wcr']
                    for kk, vv in P.items(): row['pass_%s_%g' % (kk, mu)] = float(vv.mean())
                    if mu == 0:
                        Fz = {'cr1': th + tc * se1 < 0, 'cv3': th + tc * se3 < 0, 'pct': phi < 0, 'wcr': (p < 0.05) & (th < 0), 'ep_t': em + tc * ese < 0}
                        for kk, vv in Fz.items(): row['cover_%s' % kk] = float(1 - P[kk].mean() - vv.mean())
                pw = np.array([(th0 + mm - tc * se3 > 0).mean() for mm in MU_FINE])
                row['mde80_cv3'] = float(np.interp(0.8, pw, MU_FINE)) if pw.max() >= 0.8 else None
                row['mde50_cv3'] = float(np.interp(0.5, pw, MU_FINE)) if pw.max() >= 0.5 else None
                res.append(row)
    print('G=%d done, %.0fs' % (G, time.time() - t0))
json.dump(dict(reps=REPS, boot=B, seed=SEED, published_se=PUBLISHED_SE, calibration=cal, rows=res), open(OUT, 'w'), indent=1)
D = pd.DataFrame(res); pd.set_option('display.width', 250)
f = lambda x: (100 * x).round(1)
print('\n=== COVERAGE of the nominal 95%% interval at mu = 0 (historical episode sizes) ===')
t = D[D.pattern == 'historical'][['G', 'N', 'dep', 'cover_cr1', 'cover_cv3', 'cover_pct', 'cover_wcr', 'cover_ep_t']].copy(); t.iloc[:, 3:] = f(t.iloc[:, 3:]); print(t.to_string(index=False))
print('\n=== worst-case coverage by method and pattern (min over G, N, dependence) ===')
print(f(D.groupby('pattern')[['cover_cr1', 'cover_cv3', 'cover_pct', 'cover_wcr', 'cover_ep_t']].min()).to_string())
print('\n=== FALSE PASS rate at mu = 0 (nominal 2.5%%), worst case by pattern ===')
print(f(D.groupby('pattern')[['pass_cr1_0', 'pass_cv3_0', 'pass_pct_0', 'pass_wcr_0', 'pass_ep_t_0', 'pass_v11_0', 'pass_cv3_wcr_0']].max()).to_string())
print('\n=== POWER: P(PASS) with historical episode sizes ===')
cols = ['G', 'N', 'dep', 'true_se', 'hw_cv3', 'pass_cv3_0.005', 'pass_cv3_0.01', 'pass_cv3_0.015', 'pass_cv3_0.02', 'pass_wcr_0.01', 'pass_wcr_0.02', 'pass_v11_0.01', 'pass_v11_0.02', 'mde50_cv3', 'mde80_cv3']
t = D[D.pattern == 'historical'][cols].copy(); t.iloc[:, 3:] = f(t.iloc[:, 3:].astype(float)); print(t.to_string(index=False))
print('\n=== POWER at G=10, N=300 and N=500 by pattern (CV3) ===')
t = D[(D.G == 10) & (D.N <= 500)][['N', 'pattern', 'dep', 'share_max', 'cover_cv3', 'hw_cv3', 'pass_cv3_0.01', 'pass_cv3_0.02', 'mde80_cv3']].copy(); t.iloc[:, 3:] = f(t.iloc[:, 3:].astype(float)); print(t.to_string(index=False))
