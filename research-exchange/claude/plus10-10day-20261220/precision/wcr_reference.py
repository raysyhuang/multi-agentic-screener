"""Reference implementation of the test in section 7 of DRAFT_PREREG_MAS_PANIC_v1.2.md, written from the text at entry level
(no cluster-sum shortcut), and a check that it agrees with the vectorised function used in the simulations.
Run:  python3 wcr_reference.py        Uses random numbers only. No market data."""
import itertools, math, numpy as np

def wcr_pvalue(d, g, c=0.0, n_random=999_999, seed=20261221):
    """Restricted wild cluster bootstrap p-value for H0: mean(d) = c. d: entry values. g: episode label per entry."""
    d = np.asarray(d, float); labs, gi = np.unique(g, return_inverse=True); G, N = len(labs), len(d)
    def tstat(y):                                    # CR1-studentised distance of the sample mean from c
        m = y.mean(); e = y - m; cs = np.bincount(gi, weights=e, minlength=G)
        return (m - c) / math.sqrt(G / (G - 1) * (cs ** 2).sum() / N ** 2)
    t = tstat(d)
    if G <= 20: signs = itertools.product((-1.0, 1.0), repeat=G)
    else: rng = np.random.default_rng(seed); signs = (rng.choice((-1.0, 1.0), size=G) for _ in range(n_random))
    hits = tot = 0
    for w in signs:
        y = c + np.asarray(w)[gi] * (d - c)          # null imposed: flip each episode's deviations from c
        hits += abs(tstat(y)) >= abs(t) - 1e-12; tot += 1
    return hits / tot, d.mean(), t

def verdict(d, g, alpha=0.05):
    p, m, _ = wcr_pvalue(d, g, 0.0)
    return ('PASS' if m > 0 else 'FAIL') if p < alpha else 'INCONCLUSIVE', p, m

def interval(d, g, alpha=0.05, tol=1e-5):
    """Values c not rejected at alpha, by bisection on each side of the mean. Outer bracket: 40 CR1 standard errors."""
    d = np.asarray(d, float); labs, gi = np.unique(g, return_inverse=True); G, N = len(labs), len(d); m = d.mean()
    se = math.sqrt(G / (G - 1) * (np.bincount(gi, weights=d - m, minlength=G) ** 2).sum()) / N; ends = []
    for s in (-1, 1):
        near, far = m, m + s * 40 * se
        while abs(far - near) > tol:
            mid = (near + far) / 2
            if wcr_pvalue(d, g, mid)[0] >= alpha: near = mid
            else: far = mid
        ends.append(near)
    return ends[0], ends[1]

if __name__ == '__main__':
    rng = np.random.default_rng(7)
    def fast(S, n, c):                                # the cluster-sum form used in precision_sim*.py
        G = len(S); N = n.sum(); k = np.arange(2 ** G)[:, None]; W = (((k >> np.arange(G)) & 1) * 2 - 1).astype(float)
        th = S.sum() / N; u = S - th * n; t = (th - c) * N / math.sqrt(G / (G - 1) * (u ** 2).sum()); ur = S - c * n
        num = W @ ur / N; ss = (ur ** 2).sum() - 2 * num * (W @ (ur * n)) + num ** 2 * (n ** 2).sum()
        tb = num * N / np.sqrt(G / (G - 1) * np.maximum(ss, 1e-300)); return float((np.abs(tb) >= abs(t) - 1e-12).mean())
    worst = 0.0; agree = 0; trials = 300
    for k in range(trials):
        G = int(rng.integers(6, 11)); sizes = rng.integers(1, 40, G); g = np.repeat(np.arange(G), sizes)
        d = rng.normal(0.004, 0.03, G)[g] + rng.standard_t(4, len(g)) * 0.06; c = float(rng.choice([0.0, 0.01, -0.02]))
        p_ref = wcr_pvalue(d, g, c)[0]; S = np.bincount(g, weights=d); n = np.bincount(g).astype(float); p_fast = fast(S, n, c)
        worst = max(worst, abs(p_ref - p_fast)); agree += (p_ref < 0.05) == (p_fast < 0.05)
    print('reference against simulation code, %d random cohorts: largest difference in p = %.2e, same 5%% decision in %d' % (trials, worst, agree))
    G = 10; sizes = np.array([1, 3, 8, 12, 20, 26, 40, 55, 90, 181]); g = np.repeat(np.arange(G), sizes); d = rng.normal(0.012, 0.009, G)[g] + rng.standard_t(4, len(g)) * 0.06
    v, p, m = verdict(d, g); lo, hi = interval(d, g)
    print('worked example, 10 episodes, %d entries: mean %+.3f%%, p(0) = %.4f, verdict %s, interval %+.3f%% to %+.3f%%' % (len(d), 100 * m, p, v, 100 * lo, 100 * hi))
    grid = np.linspace(lo - 0.01, hi + 0.01, 81); inside = np.array([wcr_pvalue(d, g, c)[0] >= 0.05 for c in grid])
    print('grid check: every grid value with p >= 0.05 lies in the interval: %s | every grid value inside the interval has p >= 0.05: %s | verdict and interval agree about zero: %s' % (
        bool(((grid[inside] >= lo - 1e-9) & (grid[inside] <= hi + 1e-9)).all()), bool(inside[(grid >= lo) & (grid <= hi)].all()), (p < 0.05) == (not (lo <= 0 <= hi))))
    p1 = wcr_pvalue(d, g, 0.0)[0]; p2 = wcr_pvalue(d[::-1].copy(), g[::-1].copy(), 0.0)[0]
    print('order of rows does not matter: %s' % (abs(p1 - p2) < 1e-12))
