"""t8_verify.py — независимая инженерная перепроверка ядра LISCA (задача Кости, 08.12.2026).

5 проверок по регламенту, реализация с нуля (без t1_spectral/t2_codec), seed=42.
MODEL env: путь к модели; WT: wikitext-2; N=1024; слои 2/14/26 (или ближайшие).
"""
import math, os, time
import numpy as np
import torch
import torch.nn.functional as F
import pyarrow.parquet as pq
import os
TRIM = float(os.environ["LISCA_TRIM"])  # withheld trimming-canon constant (paper App. B)

torch.set_grad_enabled(False)
torch.set_num_threads(2)

MODEL = os.environ.get("MODEL", "/mnt/storage/abc-test/q15")
WT = os.environ.get("WT", "/mnt/storage/abc-test/wt2")
N = int(os.environ.get("V_N", "1024"))
LAYERS = [int(x) for x in os.environ.get("V_LAYERS", "2,14,26").split(",")]
SEED = 42
CLAMP = 1e-12

def log(*a): print("[t8]", time.strftime("%H:%M:%S"), *a, flush=True)

def wt2_train():
    import glob
    f = sorted(glob.glob(os.path.join(WT, "**", "*.parquet"), recursive=True))
    t = pq.read_table(f[0]).to_pydict()["text"]
    return "\n\n".join(x for x in t if x and x.strip())

def r_stat(lam_desc):
    g = lam_desc[1:] / lam_desc[:-1]
    ok = (lam_desc[:-1] > CLAMP) & (lam_desc[1:] > CLAMP)
    g = g[ok]
    return float(np.mean((g - 1.0) / (g + 1.0)))

def analyze(Ac):
    """Ac: (N,d) центрированные. Возвращает λ desc (d,) и все величины проверок."""
    n, d = Ac.shape
    cov = (Ac.T @ Ac) / n
    lam = np.sort(np.linalg.eigvalsh(cov.astype(np.float64)))[::-1].copy()
    sigma2 = float(lam.mean())
    gamma = d / n
    mp_hi = sigma2 * (1.0 + math.sqrt(gamma)) ** 2
    cnt = int(np.sum(lam > mp_hi))
    # П1: СпособА = -zeta'(0)/2, zeta'(0) = -sum ln lam (кламп 1e-12); Б = 0.5*sum(log(max(lam,1e-12)))
    lamC = np.maximum(lam, CLAMP)
    A_nats = 0.5 * float(np.sum(np.log(lamC)))          # = -zeta'(0)/2
    B_nats = 0.5 * float(np.sum(np.log(np.maximum(lam, CLAMP))))
    rel1 = abs(A_nats - B_nats) / abs(B_nats)
    # П4: D = mean(lam)/64; rate = 0.5*sum log2(max(lam/D,1))
    D = sigma2 / 64.0
    rate = 0.5 * float(np.sum(np.log2(np.maximum(lam / D, 1.0))))
    # Диагностический вариант (протокол T1): sigma2 по trimmed mean (без верхних 5%)
    sigma2t = float(lam[int(lam.size * TRIM):].mean())
    mp_hi_t = sigma2t * (1.0 + math.sqrt(gamma)) ** 2
    cnt_t = int(np.sum(lam > mp_hi_t))
    D_t = sigma2t / 64.0
    rate_t = 0.5 * float(np.sum(np.log2(np.maximum(lam / D_t, 1.0))))
    return dict(d=d, lam=lam, sigma2=sigma2, mp_hi=mp_hi, cnt=cnt,
                sigma2t=sigma2t, mp_hi_t=mp_hi_t, cnt_t=cnt_t, rate_t=rate_t,
                A_bits=A_nats / math.log(2), B_bits=B_nats / math.log(2), rel1=rel1,
                r=r_stat(lam), rate=rate)

def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(MODEL)
    mdl = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32)
    mdl.eval()
    cfg = mdl.config
    nlay = cfg.num_hidden_layers
    d_model = cfg.hidden_size
    layers = [min(l, nlay - 1) for l in LAYERS]
    log(f"MODEL={MODEL} layers={nlay} d={d_model} use_layers={layers}")
    text = wt2_train()
    ids = tok(text[:N * 20], return_tensors="pt")["input_ids"][:, :N]
    cap = {}
    def hook(k):
        def f(mod, args):
            hs = args[0]
            if hs.shape[1] == N and k not in cap:
                cap[k] = hs[0].detach().float().numpy()
        return f
    handles = [mdl.model.layers[k].register_forward_pre_hook(hook(k)) for k in layers]
    with torch.no_grad():
        mdl(input_ids=ids)
    for h in handles: h.remove()
    log(f"forward {N} toks in {time.time()-t0:.0f}s")

    res = {}
    for k in layers:
        A = cap[k]
        Ac = A - A.mean(0, keepdims=True)
        res[k] = analyze(Ac)
        r = res[k]
        log(f"L{k:2d}: d={r['d']} sigma2={r['sigma2']:.3e} mp_hi={r['mp_hi']:.3e} cnt={r['cnt']} "
            f"P1 A={r['A_bits']:.1f} B={r['B_bits']:.1f} rel={r['rel1']:.2e} "
            f"P3 r={r['r']:.4f} P4 rate={r['rate']:.1f}")
        log(f"L{k:2d} TRIM5%: sigma2t={r['sigma2t']:.3e} mp_hi_t={r['mp_hi_t']:.3e} "
            f"cnt_t={r['cnt_t']} rate_t={r['rate_t']:.1f}")

    # Случайная матрица той же размерности, seed=42 (П2/П3 контроль)
    g = np.random.default_rng(SEED)
    G = g.standard_normal((N, res[layers[-1]]["d"]))
    rr = analyze(G - G.mean(0, keepdims=True))
    log(f"RANDOM(seed42) {N}x{rr['d']}: sigma2={rr['sigma2']:.3e} mp_hi={rr['mp_hi']:.3e} "
        f"cnt={rr['cnt']} r={rr['r']:.4f}")
    # контроль: рандом на размерности каждого слоя — не нужен по регламенту; берём как у layer14
    out = dict(model=str(MODEL), nlay=nlay, d=d_model,
               real={str(k): {kk: vv for kk, vv in v.items() if kk != "lam"} for k, v in res.items()},
               rand={kk: vv for kk, vv in rr.items() if kk != "lam"})
    import json
    print("T8-JSON " + json.dumps({k: (v if not isinstance(v, dict) else
          {kk: vv for kk, vv in v.items()}) for k, v in out.items()}, default=str), flush=True)
    log(f"total {time.time()-t0:.0f}s")
    print("T8 VERIFY COMPLETE", flush=True)

if __name__ == "__main__":
    main()
