/* Scan of the wild-cluster-bootstrap p-value over a grid of null values, for many synthetic cohorts.
   Input file: int32 R, int32 G, int32 K, double step, then R*G doubles S (episode sums), R*G doubles n (episode counts).
   Grid: c_k = m + k*step*se, k = -K..K, with m the mean and se the CR1 standard error.
   All 2^G sign vectors are enumerated with a Gray code; w and -w give the same |t*|, so half are visited.
   Output per cohort (text): m se p0 notbracketed runs lo hi   where lo, hi are the hull of {c : p(c) >= 0.05} refined by bisection.
   Build: gcc -O3 -march=native -o wcr_scan wcr_scan.c -lm */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <stdint.h>
static int G; static double Ntot, kfac, M2;
static double pval(const double *S, const double *n, double m, double sumu2, double c) {
    double ur[32], urn[32], Q = 0, A = 0, B = 0;
    for (int g = 0; g < G; g++) { ur[g] = S[g] - c * n[g]; urn[g] = ur[g] * n[g]; Q += ur[g] * ur[g]; A += ur[g]; B += urn[g]; }
    double t = fabs((m - c) * Ntot / sqrt(kfac * sumu2)) - 1e-12; if (t < 0) t = 0; double t2k = t * t * kfac;
    int8_t w[32]; for (int g = 0; g < G; g++) w[g] = 1;
    uint64_t half = 1ULL << (G - 1), hits = 0;
    for (uint64_t i = 0; i < half; i++) {
        if (i) { int b = __builtin_ctzll(i); double s2 = 2.0 * w[b]; A -= s2 * ur[b]; B -= s2 * urn[b]; w[b] = -w[b]; }   /* flip one sign; sign G-1 never flips */
        double num = A / Ntot, ss = Q - 2.0 * num * B + num * num * M2; if (ss < 1e-300) ss = 1e-300;
        double lhs = num * Ntot; if (lhs * lhs >= t2k * ss) hits++;
    }
    return (double)hits / (double)half;
}
int main(int argc, char **argv) {
    FILE *f = fopen(argv[1], "rb"); int32_t R, K; int32_t g32; double step;
    if (!f || fread(&R, 4, 1, f) != 1 || fread(&g32, 4, 1, f) != 1 || fread(&K, 4, 1, f) != 1 || fread(&step, 8, 1, f) != 1) return 1;
    G = g32; kfac = (double)G / (G - 1);
    double *S = malloc(sizeof(double) * R * G), *n = malloc(sizeof(double) * R * G); char *acc = malloc(2 * K + 1);
    if (fread(S, 8, (size_t)R * G, f) != (size_t)R * G || fread(n, 8, (size_t)R * G, f) != (size_t)R * G) return 2;
    for (int r = 0; r < R; r++) {
        const double *s = S + (size_t)r * G, *c = n + (size_t)r * G; double sumS = 0; Ntot = 0; M2 = 0;
        for (int g = 0; g < G; g++) { sumS += s[g]; Ntot += c[g]; M2 += c[g] * c[g]; }
        double m = sumS / Ntot, sumu2 = 0; for (int g = 0; g < G; g++) { double u = s[g] - m * c[g]; sumu2 += u * u; }
        double se = sqrt(kfac * sumu2) / Ntot, p0 = pval(s, c, m, sumu2, 0.0);
        int first = 0, last = 0, have = 0, runs = 0, prev = 0;      /* k = 0 is always accepted: p(m) = 1 */
        for (int k = -K; k <= K; k++) { int a = pval(s, c, m, sumu2, m + k * step * se) >= 0.05; acc[k + K] = a; if (a) { if (!have) { first = k; have = 1; } last = k; if (!prev) runs++; } prev = a; }
        int notbr = acc[0] || acc[2 * K]; double lo = -INFINITY, hi = INFINITY;
        if (first > -K) { double far = m + (first - 1) * step * se, near = m + first * step * se; for (int it = 0; it < 40; it++) { double mid = 0.5 * (far + near); if (pval(s, c, m, sumu2, mid) >= 0.05) near = mid; else far = mid; } lo = near; }
        if (last < K)   { double far = m + (last + 1) * step * se, near = m + last * step * se;  for (int it = 0; it < 40; it++) { double mid = 0.5 * (far + near); if (pval(s, c, m, sumu2, mid) >= 0.05) near = mid; else far = mid; } hi = near; }
        printf("%.12g %.12g %.10g %d %d %.12g %.12g\n", m, se, p0, notbr, runs, lo, hi);
    }
    return 0;
}
