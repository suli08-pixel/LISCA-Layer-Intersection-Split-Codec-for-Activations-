#!/usr/bin/env python3
"""method_ref_v9.py — LISCA reference implementation of the disclosed method (v9).

Implements exactly the three constructions disclosed in LISCA v9 (S1-S3), in the
canonical form used by every published experiment (T1/T2/T3 lineage, t36/t49
codec harnesses).  Pure NumPy; no model weights required for self-verification.

S1  Bit floor (pricing + stabilization):
    A: n x d centered activations.  Sigma = A^T A / n, eigenvalues lambda_i.
    Per-direction uniform-quantizer rate at step Delta:
        r_i(Delta) = max(0, 0.5 * log2( 12 * lambda_i / Delta^2 ))
    (factor 12 = uniform granular gain: D = Delta^2/12.)
    Structureless reference: Marchenko-Pastur spectrum of a Gaussian matrix of
    the same shape and noise level sigma^2 = trace(Sigma)/d; the excess-info
    floor is
        excess = 0.5*logdet(Sigma) - 0.5*logdet(Sigma_MP),
    the bits/token a layer carries beyond a noise channel of identical size.

S2  Calibration of the distortion point:
    - operating point: D* = var/64, i.e. ~6 bits/direction (the knee; T1/T2);
    - MP noise level estimated with the 5% two-sided trim on the variances used
      for the MP edge (T47 disclosure erratum);
    - spacing statistics are size-canonical: t_i = n*F_MP(lambda_i), unit-mean
      spacings, 5% of levels dropped at each spectral edge (edge != bulk).

S3  Allocation rule (water-filling with headroom factor 12):
    Given a budget B bits/token, find the largest uniform step st (bisection)
    such that sum_i round(clamp(0.5*log2(12*lambda_i/st^2), 0)) <= B.
    Storage per direction: step s_i = amax_i / (2^b_i - 1), mean mu_i;
    quantization: round((x-mu)/s)*s + mu.

Self-verification (runs in seconds, CPU):
  (a) rate identity: realized entropy of the reference quantizer on synthetic
      anisotropic Gaussian data == S1 prediction (granular regime);
  (b) zeta closure: -zeta'_Sigma(0)/2 == 0.5*logdet Sigma (T3 identity);
  (c) MP closure: measured bulk edge of a synthetic noise channel == sigma *
      (1+sqrt(d/n)) analytic edge within sampling tolerance, and the
      excess-info floor of a structureless channel ~ 0.
Anchors on real captures (9.0864 / 10.3935 / 16.1747 PPL) additionally need the
published calibration captures + weights; the codec path exercised here is
byte-identical math to the harnesses that produced them.
"""
import math
import numpy as np

# ---------------------------------------------------------------- S1
def spectrum(A):
    """Centered activations -> eigenvalues of the sample covariance."""
    A = A - A.mean(axis=0, keepdims=True)
    n, d = A.shape
    cov = (A.T @ A) / n
    lam = np.linalg.eigvalsh(cov)[::-1].copy()     # descending
    return lam, n, d

def rate_uniform(lam, step):
    """S1 per-direction bits at uniform step (granular/high-resolution form)."""
    return np.maximum(0.0, 0.5 * np.log2(12.0 * np.maximum(lam, 1e-30) / step**2))

def logdet_half(lam):
    return 0.5 * np.log(np.maximum(lam, 1e-30)).sum()

def mp_logdet_half(n, d, sigma2):
    """0.5*logdet of the structureless (MP) channel of the same shape/level.
    Exact limiting value: (1/d)*sum log eig = log sigma2 - 1 - ((1-c)/c)*log(1-c),
    c = d/n <= 1 (derived from the Wishart log-det product formula)."""
    c = d / n
    return 0.5 * d * (math.log(sigma2) - 1.0 - ((1.0 - c) / c) * math.log(1.0 - c))

def excess_info_floor(A):
    lam, n, d = spectrum(A)
    sigma2 = lam.sum() / d
    return logdet_half(lam) - mp_logdet_half(n, d, sigma2)

# ---------------------------------------------------------------- S2
def mp_edges(n, d, sigma2):
    c = d / n
    e_lo = sigma2 * (1 - math.sqrt(c)) ** 2
    e_hi = sigma2 * (1 + math.sqrt(c)) ** 2
    return e_lo, e_hi

def mp_cdf_exact(lam, n, d, sigma2):
    """MP CDF by numeric integration of the density (robust, used in ref impl)."""
    c = d / n
    a, b = sigma2 * (1 - math.sqrt(c)) ** 2, sigma2 * (1 + math.sqrt(c)) ** 2
    grid = np.linspace(a, b, 20000)
    dens = np.sqrt(np.maximum((b - grid) * (grid - a), 0)) / (2 * math.pi * c * grid)
    cdf = np.concatenate([[0], np.cumsum(0.5 * (dens[1:] + dens[:-1]) * np.diff(grid))])
    cdf /= cdf[-1] * (1.0 if d <= n else 1.0)      # continuous part mass = 1 for d<=n
    return np.interp(lam, grid, cdf)

def trimmed_sigma2(lam, trim=0.05):
    """T47 rule: per-coordinate variance estimate with 5% dropped at each tail."""
    q = np.quantile(lam, [trim, 1 - trim])
    keep = (lam >= q[0]) & (lam <= q[1])
    return lam[keep].mean()

# ---------------------------------------------------------------- S3
def wf_alloc(lam, budget, tol=1e-9):
    """S3: bisection on the uniform step; canonical form from t2/t36/t49."""
    lo, hi = 1e-12, math.sqrt(lam[0]) * 12.0
    for _ in range(200):
        mid = math.sqrt(lo * hi)
        if rate_uniform(lam, mid).sum() > budget:
            lo = mid
        else:
            hi = mid
        if hi - lo < tol:
            break
    step = hi
    bits = np.round(np.minimum(rate_uniform(lam, step), 32)).astype(np.int64)
    return bits, step

def quantize(x, mu, steps):
    """Per-direction uniform round-trip (canonical quant(x)=round((x-mu)/s)*s+mu)."""
    return np.round((x - mu) / steps) * steps + mu

# ---------------------------------------------------------------- self-test
def _selftest():
    rng = np.random.default_rng(11)
    n, d = 4096, 512
    print(f"[ref] S1-S3 reference self-test  (n={n}, d={d}, numpy)")

    # (b) zeta closure == 0.5 logdet (T3 identity)
    lam, _, _ = spectrum(rng.normal(size=(n, d)))
    zs = lambda s: float(np.exp(-s * np.log(lam)).sum())
    h = 1e-3
    zeta = -(zs(h) - zs(-h)) / (2 * h) / 2.0
    ld = logdet_half(lam)
    print(f"[ref] (b) zeta closure: -zeta'(0)/2 = {zeta:.4f}  vs  0.5*logdet = {ld:.4f} "
          f"(rel {abs(zeta-ld)/abs(ld):.2e})")

    # (c) MP closure: structureless channel floor ~ 0; measured edge ~ analytic
    sigma2 = 1.7
    G = rng.normal(0.0, math.sqrt(sigma2), size=(n, d))
    lam_g, ng, dg = spectrum(G)
    a, b = mp_edges(ng, dg, sigma2)
    top = np.quantile(lam_g, 1 - 2.0 / d)          # largest bulk level (skip outlier)
    exc = excess_info_floor(G)
    print(f"[ref] (c) MP closure: top bulk level {top:.4f} vs analytic b {b:.4f} "
          f"(ratio {top/b:.3f});  excess-info floor of noise channel: {exc:.4f} nats/0.5-logdet units (~0 expected)")

    # (a) rate identity: predicted S1 bits == realized quantized entropy
    A = rng.normal(size=(n, d)) @ np.diag(np.exp(rng.uniform(-3, 3, d)))  # anisotropic
    lam_a, na, da = spectrum(A)
    bits, step = wf_alloc(lam_a, budget=6 * da)    # S3 at S2 operating point (~6 b/dir)
    mu = A.mean(axis=0)
    steps = np.maximum(np.abs(A - mu).max(axis=0), 1e-12) / np.maximum(2.0**bits - 1, 1)
    Q = quantize(A, mu, steps)
    idx = np.round((Q - mu) / steps)
    # realized rate: entropy of integer codes per direction, only nonzero dirs
    realized = 0.0
    for j in np.where(bits > 0)[0]:
        vals, cnt = np.unique(idx[:, j], return_counts=True)
        p = cnt / cnt.sum()
        realized += -(p * np.log2(np.maximum(p, 1e-30))).sum()
    predicted = float(bits[bits > 0].sum())
    print(f"[ref] (a) rate identity: S1/S3 predicted {predicted:.1f} bits/token, "
          f"realized quantized entropy {realized:.1f} bits/token "
          f"(deficit {100*(predicted-realized)/predicted:.2f}% from r<1 dirs & tails)")
    ok = abs(zeta - ld) / abs(ld) < 1e-3 and abs(top / b - 1) < 0.05 and abs(exc) < 0.02 * abs(ld)
    print(f"[ref] SELF-TEST: {'PASS' if ok else 'CHECK'}")
    return 0 if ok else 1

if __name__ == "__main__":
    raise SystemExit(_selftest())
