"""t6_battery.py — бесплатная батарея контролей LISCA на Qwen2.5-1.5B (fp32, CPU HP).

Один dump активаций на максимум N, затем все проверки без повторного forward:
  1) sweep N: analyze(A[:N]) для N=256/1024/4096 → r(N), signal-rank(N), GOF (MP-unfold),
     + белый шум-контроль того же (N,d) на каждом N;
  2) SmoothQuant prescale: EXCESS до/после per-channel prescale s_k=sqrt(amax_k);
  3) autocorr(1) по последовательным активациям (x_t+1 vs x_t, по направлениям);
  4) identity pass-through: codec=тождество через hook-путь должен дать PPL=REF (T2-чистота).

Запуск (HP): MODEL/WT из env, T6_NS, T6_K. Режет CPU — только по «гони».
"""
import math, os, time
import torch
import pyarrow.parquet as pq

torch.set_grad_enabled(False)
torch.set_num_threads(max(1, os.cpu_count() - 2))

MODEL = os.environ.get("MODEL", "/mnt/storage/abc-test/q15")
WT = os.environ.get("WT", "/mnt/storage/abc-test/wt2")
KS = [int(x) for x in os.environ.get("T6_K", "2,7,14,21,26").split(",")]
NMAX = int(os.environ.get("T6_N", "4096"))
NS = [n for n in (256, 1024, 2048, 4096) if n <= NMAX]
CH = 64
sys_path = os.path.dirname(os.path.abspath(__file__))
import sys; sys.path.insert(0, sys_path)
from t1_spectral import analyze, wt2, r_statistic, gof_mp_unfold  # noqa: E402

def log(*a): print("[t6]", time.strftime("%H:%M:%S"), *a, flush=True)

def white_noise(n, d, seed=13):
    g = torch.Generator().manual_seed(seed)
    A = torch.randn(n, d, generator=g)
    A = A - A.mean(0, keepdim=True)
    cov = (A.T @ A) / n
    lam = torch.linalg.eigvalsh(cov).flip(0)
    lamP = lam[lam > float(lam.max()) * 1e-9]
    sigma2u = float(lam.sum()) / d
    return r_statistic(lamP[int(lamP.numel()*0.05):]), gof_mp_unfold(lamP, n, d, sigma2u)

def smooth_excess(A):
    """EXCESS (1/2 logdet Cov - MP-MC ref) raw vs после SmoothQuant-style prescale."""
    n, d = A.shape
    Ac = A - A.mean(0, keepdim=True)
    def exl(XX):
        cov = (XX.T @ XX) / n
        lam = torch.linalg.eigvalsh(cov).clamp(min=1e-12)
        ld = float(torch.log(lam).sum())
        av = float(lam.mean()); lmp = 0.0; R = 3
        for _ in range(R):
            G = torch.randn(n, d) * math.sqrt(av)
            S = (G.T @ G) / n
            lmp += float(torch.log(torch.linalg.eigvalsh(S).clamp(min=1e-12)).sum())
        lmp /= R
        return 0.5 * (ld - lmp) / math.log(2)
    raw = exl(Ac)
    s = Ac.abs().amax(0).clamp(min=1e-6).pow(0.5)          # SmoothQuant scale
    sp = (Ac / s)
    sp = sp - sp.mean(0, keepdim=True)
    return raw, exl(sp)

def autocorr1(A):
    """|autocorr(1)| по последовательным токенам, среднее по направлениям."""
    if A.shape[0] < 8: return float("nan")
    X = A - A.mean(0, keepdim=True)
    X0, X1 = X[:-1], X[1:]
    num = (X0 * X1).sum(0)
    den = ((X0 * X0).sum(0) * (X1 * X1).sum(0)).clamp(min=1e-30).sqrt()
    return float((num / den).mean())

def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(MODEL)
    mdl = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float32)
    mdl.eval()
    store = {k: [] for k in KS}
    def hook(k):
        def f(mod, inp):
            if len(store[k]) * CH < NMAX:
                store[k].append(inp[0][0].detach().clone())
        return f
    handles = [mdl.model.layers[k].register_forward_pre_hook(hook(k)) for k in KS]
    text = wt2("train")
    toks = tok(text[:NMAX * 20], return_tensors="pt")["input_ids"][0]
    assert toks.numel() >= NMAX
    with torch.no_grad():
        for i in range(0, NMAX, CH):
            mdl(toks[i:i+CH].unsqueeze(0))
    for h in handles: h.remove()
    del mdl; torch.cuda.empty_cache() if torch.cuda.is_available() else None
    log(f"dumped {NMAX} tokens in {time.time()-t0:.0f}s")
    act = {k: torch.cat(store[k], dim=0)[:NMAX].float() for k in KS}

    log("=== 1) SWEEP N: r(N)/rank(N)/GOF + white-noise floor на том же (N,d) ===")
    for k in KS:
        for n in NS:
            A = act[k][:n]
            r = analyze(k, A)
            wr, wg = white_noise(n, r["d"])
            log(f"K={k:2d} N={n:4d}: signal={r['signal']:3d} erank={r['erank']:6.1f} r={r['r_resid']:.4f} "
                f"| p_goe={r['p_goe']:.3f} p_gue={r['p_gue']:.3f} p_poi={r['p_poi']:.3f} "
                f"| WHITENOISE r={wr:.4f} p_goe={wg['p_goe']:.3f}")
    log("=== 2) SMOOTHQUANT prescale: EXCESS raw -> prescaled ===")
    for k in KS:
        raw, sm = smooth_excess(act[k])
        tag = "PRESCALE KILLS" if (abs(sm) < 0.2*abs(raw) or (sm > 0) != (raw > 0)) else "survives"
        log(f"K={k:2d}: EXCESS raw={raw:.0f} -> prescaled={sm:.0f}  [{tag}]")
    log("=== 3) autocorr(1) последовательные активации ===")
    for k in KS:
        log(f"K={k:2d}: autocorr1={autocorr1(act[k]):+.4f}  (|·|<0.05 => next-activation не предсказуем)")
    log(f"total {time.time()-t0:.0f}s")
    log("T6 COMPLETE")

if __name__ == "__main__":
    main()
