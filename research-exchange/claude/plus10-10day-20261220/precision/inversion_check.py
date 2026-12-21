"""Do the interval safeguards asked for in the round-3 review matter? SYNTHETIC outcomes only.
For each synthetic cohort the wild-bootstrap p-value p(c) is scanned on 801 values c around the estimate (wcr_scan.c):
 (a) bracketing: is p below 5% at both ends of the scan (40 CR1 standard errors out)?
 (b) connectedness: is {c : p(c) >= 5%} one unbroken run on the grid?
 (c) does the verdict read from the interval (hull of that set) ever differ from the verdict read from p(0)?
Usage: python3 inversion_check.py structure.json precision_results.json ./wcr_scan out.json"""
import sys, json, math, struct, subprocess, os, tempfile, numpy as np, pandas as pd
STRUCT, MAIN, EXE, OUT = sys.argv[1:5]
REPS, SEED, K, STEP = 3000, 20261223, 400, 0.1; rng = np.random.default_rng(SEED)
ST = json.load(open(STRUCT)); R = pd.DataFrame(ST['signals']); low = json.load(open(MAIN))['calibration']['low']
Sx = R[R.date <= 20261028]; ms2 = float((Sx.s10 ** 2).mean()); rms = math.sqrt(ms2); V = low['kappa'] ** 2 * ms2
Hm = R[R.H & R.matched]; EPS = [(pd.factorize(df.date)[0].astype(np.int32), df.s10.values) for _, df in Hm.groupby('episode')]; DMAX = 64
SC = {'base': dict(tauE=low['sd_episode_effect'], tauD=low['sd_date_effect'], idio=math.sqrt((1 - low['rhoE'] - low['rhoD']) * V)),
      'stress': dict(tauE=0.015, tauD=low['sd_date_effect'], idio=math.sqrt((1 - low['rhoE'] - low['rhoD']) * V))}
def build(G, N, pattern):
    slot = np.empty((REPS, N), np.int32); dg = np.empty((REPS, N), np.int32); s = np.empty((REPS, N))
    for r in range(REPS):
        pick = rng.integers(0, len(EPS), G)
        if pattern == 'historical':
            sizes = np.array([len(EPS[j][0]) for j in pick]); cnt = 1 + rng.multinomial(N - G, sizes / sizes.sum())
        elif pattern == 'concentrated':                    # one episode holds 60% of the entries
            big = int(round(0.6 * N)); cnt = np.full(G, (N - big) // (G - 1)); cnt[0] = big; cnt[1:1 + (N - cnt.sum())] += 1
        else:                                              # extreme: one episode holds 80%, three episodes hold a single entry each
            cnt = np.ones(G, int); cnt[0] = int(round(0.8 * N)); rest = N - cnt.sum(); cnt[4:] += rest // (G - 4); cnt[4:4 + (N - cnt.sum())] += 1
        pos = 0
        for j in range(G):
            dc, sv = EPS[pick[j]]; k = cnt[j]; ii = rng.integers(0, len(sv), k)
            slot[r, pos:pos + k] = j; s[r, pos:pos + k] = sv[ii]; dg[r, pos:pos + k] = j * DMAX + np.minimum(dc[ii], DMAX - 1); pos += k
    return slot, dg, s
def noise(slot, dg, s, G, sc, skew):
    if skew == 0: a = rng.normal(size=(REPS, G)); b = rng.normal(size=(REPS, G * DMAX)); e = rng.standard_t(4, size=slot.shape) / math.sqrt(2)
    else: a = skew * (rng.exponential(size=(REPS, G)) - 1); b = skew * (rng.exponential(size=(REPS, G * DMAX)) - 1); e = skew * (rng.gamma(4.0, size=slot.shape) - 4) / 2
    return np.take_along_axis(a * sc['tauE'], slot, 1) + np.take_along_axis(b * sc['tauD'], dg, 1) + e * sc['idio'] * s / rms
def sums(slot, d, G):
    S = np.zeros((REPS, G)); n = np.zeros((REPS, G)); rr = np.repeat(np.arange(REPS), slot.shape[1])
    np.add.at(S, (rr, slot.ravel()), d.ravel()); np.add.at(n, (rr, slot.ravel()), 1.0); return S, n
tmp = tempfile.mkdtemp(); jobs = []
for G, N in ((10, 450), (6, 150)):
    for pattern in ('historical', 'concentrated', 'extreme'):
        slot, dg, s = build(G, N, pattern)
        for scen, mu in (('base', 0.0), ('base', 0.01), ('stress', 0.01)):
            for skew, nm in ((0, 'normal'), (-1, 'left-skewed')):
                d = noise(slot, dg, s, G, SC[scen], skew) + mu; S, n = sums(slot, d, G)
                path = os.path.join(tmp, '%d_%s_%s_%g_%s.bin' % (G, pattern, scen, mu, nm))
                with open(path, 'wb') as f: f.write(struct.pack('<iiid', REPS, G, K, STEP)); f.write(S.astype('<f8').tobytes()); f.write(n.astype('<f8').tobytes())
                jobs.append((dict(G=G, N=N, pattern=pattern, scenario=scen, mu=mu, noise=nm), path))
rows = []; running = []
def collect(meta, proc):
    out = proc.communicate()[0].decode(); a = np.array([[float(x) for x in line.split()] for line in out.strip().split('\n')]); assert a.shape == (REPS, 7), a.shape
    m, se, p0, notbr, runs, lo, hi = a.T; pass_p0 = (p0 < 0.05) & (m > 0); fail_p0 = (p0 < 0.05) & (m < 0); pass_int = lo > 0; fail_int = hi < 0
    meta.update(not_bracketed=int(notbr.sum()), disconnected=int((runs > 1).sum()), pass_p0=float(pass_p0.mean()), pass_interval=float(pass_int.mean()), fail_p0=float(fail_p0.mean()), fail_interval=float(fail_int.mean()),
                verdict_differs=int(((pass_p0 != pass_int) | (fail_p0 != fail_int)).sum()), max_half_width_in_se=float(np.nanmax(np.where(np.isfinite(hi - lo), np.maximum(hi - m, m - lo) / se, np.nan)))); rows.append(meta)
for meta, path in jobs:                                  # two at a time (two cores)
    running.append((meta, subprocess.Popen([EXE, path], stdout=subprocess.PIPE)))
    if len(running) == 2:
        for mm, pp in running: collect(mm, pp)
        running = []
for mm, pp in running: collect(mm, pp)
D = pd.DataFrame(rows)
print('%2s %4s %-13s %-7s %-12s %6s | not bracketed | disconnected | verdict differs | PASS by p(0) | PASS by interval | widest half-width (CR1 SE)' % ('G', 'N', 'pattern', 'scen', 'noise', 'edge'))
for _, r in D.iterrows():
    print('%2d %4d %-13s %-7s %-12s %+5.1f%% | %8d      | %8d     | %8d        |   %6.2f%%    |     %6.2f%%      | %6.1f' % (r.G, r.N, r.pattern, r.scenario, r.noise, 100 * r.mu, r.not_bracketed, r.disconnected, r.verdict_differs, 100 * r.pass_p0, 100 * r.pass_interval, r.max_half_width_in_se))
print('\ncohorts scanned: %d | not bracketed at 40 standard errors: %d | disconnected acceptance set: %d | verdict by interval differs from verdict by p(0): %d | widest half-width seen: %.1f CR1 standard errors' % (
    REPS * len(D), D.not_bracketed.sum(), D.disconnected.sum(), D.verdict_differs.sum(), D.max_half_width_in_se.max()))
json.dump(dict(reps=REPS, seed=SEED, grid='mean + k*0.1 CR1 standard errors, k = -400..400', rows=rows), open(OUT, 'w'), indent=1)
