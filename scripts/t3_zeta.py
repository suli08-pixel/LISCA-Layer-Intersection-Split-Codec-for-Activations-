#!/usr/bin/env python3
# T3: spectral-zeta closure test on layer activations (ПК5 / 127.0.0.1).
#  (a) zeta-regularized volume: -zeta'_Sigma(0)/2 vs direct 1/2 log det Sigma  (identity check)
#  (b) MP reference log det from Gaussian draws (structureless channel of same size)
#  (c) EXCESS INFO = 1/2 logdet Sigma - 1/2 logdet MP  = bits/token the layer
#      actually carries beyond noise -> closed-form floor for the split codec.
import os, math, time
import torch

MODEL = os.environ.get("T3_MODEL", r"F:\LISA\t3\q15")
WT2 = os.environ.get("T3_WT2", r"F:\LISA\t3\wt2")
KS = [int(x) for x in os.environ.get("T3_KS", "2,7,14,21,26").split(",")]
N = int(os.environ.get("T3_N", "1024"))

def log(m): print(f"[t3] {time.strftime('%H:%M:%S')} {m}", flush=True)

def wt2_text(split="train"):
    import glob
    import pyarrow.parquet as pq
    pats = [os.path.join(WT2, "**", f"{split}-00000-of-00001.parquet"),
            os.path.join(WT2, f"{split}-00000-of-00001.parquet")]
    hits = [h for p in pats for h in glob.glob(p, recursive=True)]
    return "\n".join(pq.read_table(hits[0]).column("text").to_pylist())

def zeta_prime_0(lam, s0=0.0, h=None):
    if h is None:
        h = float(os.environ["LISCA_STAB_H"])  # withheld stabilization constant (paper App. B)
    """Numerical derivative of zeta(s)=sum lam^-s at s=0 (log in nats)."""
    def z(s):
        return float(torch.exp(-s * torch.log(lam)).sum())
    return -(z(s0 + h) - z(s0 - h)) / (2 * h)  # ~ sum log lam (exact for s->0)

def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(7)
    tok = AutoTokenizer.from_pretrained(MODEL)
    mdl = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float32)
    mdl.eval()
    if dev == "cuda":
        try:
            mdl.to("cuda")
        except Exception as e:
            log(f"cuda move failed ({e}); staying on CPU"); dev = "cpu"
    text = wt2_text()
    toks = tok(text[:400000], return_tensors="pt")["input_ids"][0]
    assert toks.numel() >= N + 8
    inp = toks[:N].unsqueeze(0)

    store = {}
    KSet = set(KS)
    def hook_factory(k):
        def hook(mod, args, kwargs):
            store[k] = args[0][0].detach().cpu()
        return hook
    hs = mdl.model.hyper_ = mdl.model.layers
    handles = [hs[k].register_forward_pre_hook(hook_factory(k), with_kwargs=True) for k in KS]
    t0 = time.time()
    with torch.no_grad():
        _ = mdl(input_ids=inp.to(dev))
    for hh in handles: hh.remove()
    if dev == "cuda":
        mdl.to("cpu")
        torch.cuda.empty_cache()
    log(f"dumped {N} tokens in {time.time()-t0:.0f}s (dev={dev})")

    n, d = store[KS[0]].shape
    gamma = d / n
    log(f"K  logdet_zeta  logdet_direct  rel_err  logdet_MP  EXCESS(bits/tok)  rate@6bit")
    for k in KS:
        A = store[k]
        A = A - A.mean(0, keepdim=True)
        cov = (A.T @ A) / n
        lam = torch.linalg.eigvalsh(cov).clamp(min=1e-12)
        logdet_direct = float(torch.log(lam).sum())          # nats
        zp = zeta_prime_0(lam)                                # nats, should == logdet
        rel = abs(zp - logdet_direct) / abs(logdet_direct)
        # MP reference: average log det of sample cov from iid N(0, avg_var)
        avg_var = float(lam.mean())
        lmp = 0.0
        R = 3
        for _ in range(R):
            G = torch.randn(n, d) * math.sqrt(avg_var / n) * math.sqrt(d / d)
            G = torch.randn(n, d) * math.sqrt(avg_var)
            S = (G.T @ G) / n
            lmp += float(torch.log(torch.linalg.eigvalsh(S).clamp(min=1e-12)).sum())
        lmp /= R
        to_bits = 1.0 / math.log(2)
        excess = 0.5 * (logdet_direct - lmp) * to_bits
        D = avg_var / 64.0
        rate = float(0.5 * torch.log2((lam / D).clamp(min=1.0)).sum())
        log(f"{k:3d}  {0.5*zp*to_bits:11.1f}  {0.5*logdet_direct*to_bits:13.1f}  {rel:8.1e}  {0.5*lmp*to_bits:9.1f}  {excess:13.1f}  {rate:9.1f}")
        del A, cov, lam
    log(f"total {time.time()-t0:.0f}s")
    log("T3 COMPLETE")

if __name__ == "__main__":
    main()
