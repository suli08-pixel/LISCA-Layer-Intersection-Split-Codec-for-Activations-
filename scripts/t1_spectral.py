"""t1_spectral.py — T1 LISCA: RMT-преддиагностика границы сплита (MP / spacing / спектральная дзета).

Qwen2.5-1.5B fp32 CPU, wikitext-2 train. Слои K: активации A (N×d), центрированные.
Метрики на слой:
  signal_rank = #λ Cov выше края MP-булька; energy_share сигнальных; entropy-rank;
  r-statistic власных чисел остатка (после удаления сигнальных компонентов):
    ~0.386 = Пуассон (остаток независим -> наивный квант оптимален),
    >=0.53 = Вигнер–Дайсон (коррелированный остаток -> предиктору есть за что цепляться);
  гауссова планка: 0.5*log2 det(Cov/D) суммарно при D=варiance (R(D) при D=σ² = 0 бит/напр,
  сравниваем с наивным q8=8 бит/напр; считаем R(D) при D=вар/64, т.е. эквивалент ~6 бит на направление).
"""
import glob, math, os, time
import pyarrow.parquet as pq
import torch
import os
TRIM = float(os.environ["LISCA_TRIM"])  # withheld trimming-canon constant (paper App. B)

torch.set_grad_enabled(False)
torch.set_num_threads(max(1, os.cpu_count() - 2))

MODEL = os.environ.get("MODEL", "/mnt/storage/abc-test/q15")
WT = os.environ.get("WT", "/mnt/storage/abc-test/wt2")
KS = [int(x) for x in os.environ.get("T1_K", "2,7,14,21,26").split(",")]
N = int(os.environ.get("T1_N", "1024"))
CH = 64

def log(*a): print("[t1]", time.strftime("%H:%M:%S"), *a, flush=True)

def wt2(split):
    if WT.endswith(".txt"):
        return open(WT, encoding="utf-8", errors="ignore").read()
    pats = [os.path.join(WT, "**", "wikitext-2-v1", f"{split}-00000-of-00001.parquet"),
            os.path.join(WT, f"{split}-00000-of-00001.parquet")]
    hits = [h for p in pats for h in glob.glob(p, recursive=True)]
    return "\n".join(pq.read_table(hits[0]).column("text").to_pylist())

def r_statistic(eig):
    """Scale-invariant nearest-neighbour ratio on ordered eigenvalues (bulk)."""
    if eig.numel() < 80: return float("nan")
    e = eig.sort().values
    g = (e[1:] / e[:-1].clamp(min=1e-12)).clamp(1.0, 1e6)
    r = (g - 1.0) / (g + 1.0)
    return r.mean().item()

# ---- GOF: level-spacing distribution vs Wigner-Dyson surmises (запрос рецензента 08.12) ----
def _erf(x):
    import math
    return math.erf(x)

def _cdf_poisson(s):  # p(s) = e^-s
    return 1.0 - math.exp(-s)

def _cdf_goe(s):      # p(s) = (pi/2) s e^{-pi s^2/4}
    return 1.0 - math.exp(-math.pi * s * s / 4.0)

def _cdf_gue(s):      # p(s) = (32/pi^2) s^2 e^{-4 s^2/pi}
    return _erf(2.0 * s / math.sqrt(math.pi)) - (4.0 * s / math.pi) * math.exp(-4.0 * s * s / math.pi)

def _ks_p(D, n):
    """Stephens-corrected Kolmogorov asymptotic p-value (one-sample, continuous CDF)."""
    lam = (math.sqrt(n) + EDGE_A + EDGE_B / math.sqrt(n)) * D
    p = 0.0
    for k in range(1, 60):
        term = 2.0 * ((-1.0) ** (k - 1)) * math.exp(-2.0 * (k * lam) ** 2)
        p += term
        if abs(term) < 1e-10: break
    return min(max(p, 0.0), 1.0)

def gof_surmise(eig):
    """KS goodness-of-fit of neighbour ratios g_i=l_{i+1}/l_i against Poisson / GOE /
    GUE Wigner surmises (surmise for unit-mean spacings; s_i=(g_i-1)/<g-1>_local is the
    ratio-based local unfolding). High p = hypothesis not rejected."""
    if eig.numel() < 80:
        return dict(n=0, D_goe=float("nan"), p_goe=float("nan"),
                    D_gue=float("nan"), p_gue=float("nan"),
                    D_poi=float("nan"), p_poi=float("nan"))
    e = eig.sort().values.tolist()
    d = []
    for i in range(1, len(e)):
        g = e[i] / max(e[i - 1], 1e-12)
        d.append(min(max(g - 1.0, 0.0), 1e6))
    # local unfolding: sliding-window mean (w=25 each side)
    w, m = 25, len(d)
    pre = [0.0] * (m + 1)
    for i, x in enumerate(d):
        pre[i + 1] = pre[i] + x
    s = []
    for i in range(m):
        lo, hi = max(0, i - w), min(m, i + w + 1)
        loc = (pre[hi] - pre[lo]) / (hi - lo)
        s.append(min(d[i] / max(loc, 1e-12), 50.0))
    gm = sum(s) / m
    s = [x / max(gm, 1e-12) for x in sorted(s)]
    n = m
    out = {"n": n}
    for tag, cdf in (("goe", _cdf_goe), ("gue", _cdf_gue), ("poi", _cdf_poisson)):
        D = 0.0
        for i, x in enumerate(s, start=1):
            F = cdf(x)
            D = max(D, abs(i / n - F), abs(F - (i - 1) / n))
        out[f"D_{tag}"] = round(D, 4)
        out[f"p_{tag}"] = round(_ks_p(D, n), 4)
    return out

def gof_mp_unfold(lam, n, d, sigma2):
    """GOF vs WD surmises after ANALYTIC Marchenko-Pastur unfolding (request, 08.12):
    levels t_i = n*F_MP(lambda_i) (continuous part, edges a..b), spacings s_i=t_{i+1}-t_i
    (unit mean), KS vs Poisson/GOE/GUE. 5% dropped at each edge (edge statistics != WD).
    White-noise validated: Wishart bulk must give p_goe high."""
    nan = {"n": 0, "D_goe": float("nan"), "p_goe": float("nan"),
           "D_gue": float("nan"), "p_gue": float("nan"),
           "D_poi": float("nan"), "p_poi": float("nan")}
    gam = d / n
    a = sigma2 * (math.sqrt(gam) - 1) ** 2 if gam > 1 else sigma2 * (1 - math.sqrt(gam)) ** 2
    b = sigma2 * (1 + math.sqrt(gam)) ** 2
    if not (0 < a < b):
        return nan
    NG = 20000
    xs, cum = [], [0.0]
    for i in range(NG + 1):
        x = a + (b - a) * i / NG
        rho = math.sqrt(max((b - x) * (x - a), 0.0)) / (2.0 * math.pi * gam * sigma2 * x)
        if i:
            cum.append(cum[-1] + 0.5 * (rho + math.sqrt(max((b - xs[-1]) * (xs[-1] - a), 0.0))) / (2.0 * math.pi * gam * sigma2 * xs[-1]) * (b - a) / NG)
        xs.append(x)
    total = cum[-1]
    if total <= 0:
        return nan
    import bisect
    def F(x):
        if x <= a: return 0.0
        if x >= b: return 1.0
        j = bisect.bisect_right(xs, x) - 1
        j = min(max(j, 0), NG - 1)
        f0, f1 = cum[j] / total, cum[j + 1] / total
        return f0 + (f1 - f0) * (x - xs[j]) / (xs[j + 1] - xs[j])
    lv = sorted(float(x) for x in lam.tolist() if a * (1 + 1e-9) < x < b * (1 - 1e-9))
    t = [n * F(x) for x in lv]
    sp = sorted(max(t[i + 1] - t[i], 1e-6) for i in range(len(t) - 1))
    cut = max(1, int(len(sp) * TRIM))
    sp = sp[: len(sp) - cut] if False else sorted(sp)[cut: len(sp) - cut]  # drop thinnest/thickest 5%
    m = len(sp)
    if m < 80:
        return nan
    gm = sum(sp) / m
    sp = [x / gm for x in sp]
    out = {"n": m}
    for tag, cdf in (("goe", _cdf_goe), ("gue", _cdf_gue), ("poi", _cdf_poisson)):
        D = 0.0
        for i, x in enumerate(sp, start=1):
            Fv = cdf(x)
            D = max(D, abs(i / m - Fv), abs(Fv - (i - 1) / m))
        out[f"D_{tag}"] = round(D, 4)
        out[f"p_{tag}"] = round(_ks_p(D, m), 4)
    return out

def analyze(K, A):
    dev = os.environ.get("T1_DEV", "cpu")
    A = A.to(dev)
    A = A - A.mean(dim=0, keepdim=True)
    n, d = A.shape
    cov = (A.T @ A) / n
    lam = torch.linalg.eigvalsh(cov).flip(0).clamp(min=1e-12)  # desc
    mp_edge = float(lam.max() * 0) or 0.0
    # MP bulk edge from aspect ratio: σ²(1+√γ)², γ=d/n; σ² = mean of eigenvalues after removing top few
    gamma = d / n
    total = float(lam.sum())
    # robust σ²: median * ln2-ish; use trimmed mean of the tail (exclude top 5%)
    tail = lam[int(lam.numel()*TRIM):]
    sigma2 = float(tail.mean())
    mp_hi = sigma2 * (1 + math.sqrt(gamma)) ** 2
    signal = int((lam > mp_hi).sum())
    energy_sig = float(lam[:signal].sum() / total)
    p = lam / lam.sum()
    erank = math.exp(float(-(p * p.clamp(min=1e-30).log()).sum()))
    # residual: remove top-`signal` PCs then resample covariance spectrum
    kmin = max(1, min(signal, d - 10))
    evals, evecs = torch.linalg.eigh(cov)
    V = evecs[:, -kmin:] if kmin < d else evecs  # top-kmin eigenvectors (d x kmin)
    R = A - (A @ V) @ V.T
    covR = (R.T @ R) / n
    lamR = torch.linalg.eigvalsh(covR).flip(0).clamp(min=1e-12)
    # bulk only: drop top 5% of residual spectrum too; exclude exact zeros (rank deficit,
    # gamma>1 -> d-n zero eigenvalues; clamped zeros collapse r-statistic — fix 08.12)
    evalsR = torch.linalg.eigvalsh(covR).flip(0)
    lamP = evalsR[evalsR > float(evalsR.max()) * 1e-9]
    bulk = lamP[int(lamP.numel()*TRIM):]
    rmed = r_statistic(bulk)
    gof = gof_mp_unfold(lamP, n, d, (float(lam.sum()) - float(lam[:signal].sum())) / d)
    gof["r_window"] = r_statistic(bulk) if False else round(rmed, 4)
    # gaussian rate at distortion D=sigma2/64 (~6 bit/axis naive target)
    D = sigma2 / 64.0
    rate_bits = float(0.5 * torch.log2((lam / D).clamp(min=1.0)).sum())
    return dict(K=K, d=d, n=n, gamma=round(gamma, 3), mp_hi=mp_hi, signal=signal,
                energy_sig=round(energy_sig, 4), erank=round(erank, 1),
                r_resid=round(rmed, 4), rate_bits_per_tok=round(rate_bits, 1),
                **{k: v for k, v in gof.items() if k != "n"})

def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(MODEL)
    mdl = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float32)
    mdl.eval()
    text = wt2("train")
    toks = tok(text[:400000], return_tensors="pt")["input_ids"][0]
    assert toks.numel() >= N + 8

    store = {k: [] for k in KS}
    def hook(k):
        def f(mod, inp):
            if len(store[k]) * CH < N:
                store[k].append(inp[0][0].detach().clone())
        return f
    handles = [mdl.model.layers[k].register_forward_pre_hook(hook(k)) for k in KS]
    with torch.no_grad():
        for i in range(0, N, CH):
            mdl(toks[i:i+CH].unsqueeze(0))
    for h in handles: h.remove()
    log(f"dumped {N} tokens in {time.time()-t0:.0f}s")

    log("K  d    n    gamma mp_hi      signal energy_sig erank  r_resid rate_bits/tok")
    for k in KS:
        A = torch.cat(store[k], dim=0)[:N].float()
        r = analyze(k, A)
        log(f"{r['K']:2d} {r['d']} {r['n']} {r['gamma']} {r['mp_hi']:.3e} {r['signal']:3d} {r['energy_sig']:9.4f} {r['erank']:6.1f} {r['r_resid']:7.4f} {r['rate_bits_per_tok']:9.1f}")
    log("POISSON=0.386  WD(2)=0.528  r>0.50 => correlated residual (predictor-friendly)")
    log(f"total {time.time()-t0:.0f}s")

if __name__ == "__main__":
    main()
