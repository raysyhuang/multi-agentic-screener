"""Reference implementation of the test and interval in section 7 of the MAS-Panic final draft (v1.3), written from the text
at entry level (no cluster-sum shortcut), with the interval safeguards added after the round-3 review:
a grid scan that checks bracketing and connectedness before any bisection.
Run:  python3 wcr_reference.py        Random numbers only. No market data."""
import itertools, math, numpy as np

def _setup(d, g):
    d = np.asarray(d, float); labs, gi = np.unique(g, return_inverse=True); return d, gi, len(labs), len(d)

def wcr_pvalue(d, g, c=0.0, n_random=999_999, seed=20261221):
    """Restricted wild cluster bootstrap p-value for H0: mean(d) = c. d: entry values. g: episode label per entry."""
    d, gi, G, N = _setup(d, g)
    def tstat(y):                                    # CR1-studentised distance of the sample mean from c
        m = y.mean(); cs = np.bincount(gi, weights=y - m, minlength=G)
        return (m - c) / math.sqrt(G / (G - 1) * (cs ** 2).sum() / N ** 2)
    t = tstat(d)
    if G <= 20: signs = itertools.product((-1.0, 1.0), repeat=G)
    else: rng = np.random.default_rng(seed); signs = (rng.choice((-1.0, 1.0), size=G) for _ in range(n_random))
    hits = tot = 0
    for w in signs:
        y = c + np.asarray(w)[gi] * (d - c)          # null imposed: flip each episode's deviations from c
        hits += abs(tstat(y)) >= abs(t) - 1e-12; tot += 1
    return hits / tot

def interval(d, g, alpha=0.05, step=0.1, reach=40, max_reach=640, tol=1e-7):
    """Scan p(c) at c = m + k*step*se. Require rejection at both ends, widening the reach by doubling if needed.
    Returns the hull of the accepted values, the accepted runs, and flags."""
    d, gi, G, N = _setup(d, g); m = d.mean(); se = math.sqrt(G / (G - 1) * (np.bincount(gi, weights=d - m, minlength=G) ** 2).sum()) / N
    acc = {0: True}                                  # p(m) = 1 by construction
    def ok(k):
        if k not in acc: acc[k] = wcr_pvalue(d, g, m + k * step * se) >= alpha
        return acc[k]
    while True:
        K = int(round(reach / step))
        for k in range(-K, K + 1): ok(k)
        open_lo, open_hi = acc[-K], acc[K]
        if not (open_lo or open_hi) or reach >= max_reach: break
        reach *= 2
    ks = sorted(acc); a = [acc[k] for k in ks]; first = ks[a.index(True)]; last = ks[len(a) - 1 - a[::-1].index(True)]
    runs = []; start = None
    for k, v in zip(ks, a):
        if v and start is None: start = k
        if not v and start is not None: runs.append((start, prev)); start = None
        prev = k
    if start is not None: runs.append((start, prev))
    def edge(k_in, k_out):                           # bisection between an accepted grid point and its rejected neighbour
        near, far = m + k_in * step * se, m + k_out * step * se
        while abs(far - near) > tol * se:
            mid = (near + far) / 2
            if wcr_pvalue(d, g, mid) >= alpha: near = mid
            else: far = mid
        return near
    lo = -math.inf if open_lo else edge(first, first - 1); hi = math.inf if open_hi else edge(last, last + 1)
    return dict(mean=m, se=se, lo=lo, hi=hi, reach=reach, bracketed=not (open_lo or open_hi), connected=len(runs) == 1,
                runs=[(m + a0 * step * se, m + b0 * step * se) for a0, b0 in runs])

def verdict(iv):
    """PASS if the whole reported interval is above zero, FAIL if it is below zero, otherwise INCONCLUSIVE."""
    return 'PASS' if iv['lo'] > 0 else 'FAIL' if iv['hi'] < 0 else 'INCONCLUSIVE'

if __name__ == '__main__':
    rng = np.random.default_rng(7)
    def fast(S, n, c):                                # the cluster-sum form used in the simulations
        G = len(S); N = n.sum(); k = np.arange(2 ** G)[:, None]; W = (((k >> np.arange(G)) & 1) * 2 - 1).astype(float)
        th = S.sum() / N; u = S - th * n; t = (th - c) * N / math.sqrt(G / (G - 1) * (u ** 2).sum()); ur = S - c * n
        num = W @ ur / N; ss = (ur ** 2).sum() - 2 * num * (W @ (ur * n)) + num ** 2 * (n ** 2).sum()
        tb = num * N / np.sqrt(G / (G - 1) * np.maximum(ss, 1e-300)); return float((np.abs(tb) >= abs(t) - 1e-12).mean())
    worst = 0.0; agree = 0; trials = 300
    for k in range(trials):
        G = int(rng.integers(6, 11)); sizes = rng.integers(1, 40, G); g = np.repeat(np.arange(G), sizes)
        d = rng.normal(0.004, 0.03, G)[g] + rng.standard_t(4, len(g)) * 0.06; c = float(rng.choice([0.0, 0.01, -0.02]))
        p_ref = wcr_pvalue(d, g, c); p_fast = fast(np.bincount(g, weights=d), np.bincount(g).astype(float), c)
        worst = max(worst, abs(p_ref - p_fast)); agree += (p_ref < 0.05) == (p_fast < 0.05)
    print('1. p-value, reference against simulation code, %d random cohorts: largest difference %.2e, same 5%% decision in %d' % (trials, worst, agree))
    G = 10; sizes = np.array([1, 3, 8, 12, 20, 26, 40, 55, 90, 181]); g = np.repeat(np.arange(G), sizes); d = rng.normal(0.012, 0.009, G)[g] + rng.standard_t(4, len(g)) * 0.06
    iv = interval(d, g); p0 = wcr_pvalue(d, g, 0.0)
    print('2. ordinary cohort, 10 episodes, %d entries: mean %+.3f%%, p(0) = %.4f, interval %+.3f%% to %+.3f%%, bracketed %s, connected %s, verdict %s' % (len(d), 100 * iv['mean'], p0, 100 * iv['lo'], 100 * iv['hi'], iv['bracketed'], iv['connected'], verdict(iv)))
    assert iv['bracketed'] and iv['connected'] and (verdict(iv) == 'PASS') == (p0 < 0.05 and iv['mean'] > 0)
    # a deliberately ill-shaped cohort: one episode with 80% of the entries and three episodes with a single entry
    found = None
    for trial in range(400):
        sizes = np.array([360, 1, 1, 1, 15, 15, 15, 14, 14, 14]); g = np.repeat(np.arange(10), sizes); d = rng.normal(0.0, 0.009, 10)[g] + rng.standard_t(4, len(g)) * 0.06
        iv = interval(d, g)
        if not iv['connected']: found = (trial, iv, wcr_pvalue(d, g, 0.0)); break
    if found:
        trial, iv, p0 = found
        print('3. ill-shaped cohort (80%% of entries in one episode, three single-entry episodes), try %d: accepted values come in %d separate runs: %s' % (trial + 1, len(iv['runs']), ', '.join('%+.2f%% to %+.2f%%' % (100 * a, 100 * b) for a, b in iv['runs'])))
        print('   reported interval = hull %+.3f%% to %+.3f%%, flagged as disconnected; p(0) = %.4f; verdict from the interval: %s' % (100 * iv['lo'], 100 * iv['hi'], p0, verdict(iv)))
    else: print('3. no disconnected case met in 400 ill-shaped cohorts')
    # six episodes with two of them tiny: the accepted set can run past 40 standard errors, so the reach has to widen
    wide = None
    for trial in range(200):
        sizes = np.array([120, 1, 1, 1, 14, 13]); g = np.repeat(np.arange(6), sizes); d = rng.normal(0.0, 0.009, 6)[g] + rng.standard_t(4, len(g)) * 0.06
        iv = interval(d, g)
        if iv['reach'] > 40: wide = (trial, iv); break
    if wide: print('4. six episodes (below the floor of ten), try %d: no rejection at 40 standard errors; reach widened to %d; bracketed %s; interval %s to %s' % (wide[0] + 1, wide[1]['reach'], wide[1]['bracketed'], '%+.2f%%' % (100 * wide[1]['lo']) if math.isfinite(wide[1]['lo']) else 'unbounded', '%+.2f%%' % (100 * wide[1]['hi']) if math.isfinite(wide[1]['hi']) else 'unbounded'))
    else: print('4. no widening needed in 200 six-episode cohorts')
