#!/usr/bin/env python3
# T2 v2: projection+water-filling vs naive uniform quantization of layer-K
# activations, measured by real PPL. Monkey-patch layer-K input via pre-hook
# that REPLACES hidden_states during the true forward — no manual tail reassembly.
import os, math, time
import torch
import torch.nn.functional as F

MODEL = os.environ.get("T2_MODEL", "/mnt/storage/abc-test/q15")
WT2 = os.environ.get("T2_WT2", "/mnt/storage/abc-test/wt2")
K = int(os.environ.get("T2_K", "14"))
N_EVAL = int(os.environ.get("T2_NEVAL", "1024"))
N_CAL = int(os.environ.get("T2_NCAL", "512"))

def log(m): print(f"[t2] {time.strftime('%H:%M:%S')} {m}", flush=True)

def wt2_text(split="train"):
    import glob
    import pyarrow.parquet as pq
    pats = [os.path.join(WT2, "**", f"{split}-00000-of-00001.parquet"),
            os.path.join(WT2, f"{split}-00000-of-00001.parquet")]
    hits = [h for p in pats for h in glob.glob(p, recursive=True)]
    return "\n".join(pq.read_table(hits[0]).column("text").to_pylist())

def quant_col(x, s, b):
    q = torch.clamp(torch.round(x / s), -(2 ** (b - 1)), 2 ** (b - 1) - 1)
    return q * s

def naive_codec(A, calib, bits):
    s = calib["amax_naive"] / (2 ** (bits - 1) - 1)
    return quant_col(A, s, bits), bits * A.shape[1]

def wf_codec(A, calib, budget):
    lam, amax = calib["lam"], calib["amax_wf"]
    lo, hi = 1e-12, float(lam[0]) * 12.0
    for _ in range(60):
        mid = math.sqrt(lo * hi)
        r = float(torch.clamp(0.5 * torch.log2(12.0 * lam / (mid * mid)), min=0).sum())
        if r > budget: lo = mid
        else: hi = mid
    step = math.sqrt(lo * hi)
    bits = torch.clamp(0.5 * torch.log2(12.0 * lam / (step * step)), min=0).round().long()
    act = (bits > 0).nonzero().flatten()
    C = A @ calib["V"][:, act]
    out = torch.zeros_like(C)
    rate = 0
    for j, b in enumerate(bits[act].tolist()):
        s = float(amax[act[j]]) / max(1, 2 ** (b - 1) - 1)
        out[:, j] = quant_col(C[:, j], s, b)
        rate += b
    return out @ calib["V"][:, act].T, rate

def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)
    mdl = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32)
    mdl.eval()
    text = wt2_text()
    toks = tok(text[:500000], return_tensors="pt")["input_ids"][0]
    assert toks.numel() >= N_CAL + N_EVAL + 8
    cal_toks = toks[:N_CAL].unsqueeze(0)
    ev_toks = toks[N_CAL:N_CAL + N_EVAL].unsqueeze(0)

    layerK = mdl.model.layers[K]
    cap = {}
    repl = {"f": None}  # optional fn: hs(N,d) -> quantized hs(N,d)

    def hook(mod, args, kwargs):
        hs = args[0]
        if "A" not in cap and hs.shape[1] == N_CAL:
            cap["A"] = hs[0].detach()
        if hs.shape[1] == N_EVAL:
            cap["E"] = hs[0].detach()
            if repl["f"] is not None:
                new = (repl["f"](hs[0].detach()).unsqueeze(0)).to(hs.dtype)
                return (new,) + tuple(args[1:]), kwargs
        return None
    h = layerK.register_forward_pre_hook(hook, with_kwargs=True)

    @torch.no_grad()
    def forward_logits(t):
        out = mdl(input_ids=t)
        return out.logits

    @torch.no_grad()
    def ppl(logits):
        lg = logits[:, :-1, :].contiguous(); tg = ev_toks[:, 1:].contiguous()
        return math.exp(float(F.cross_entropy(lg.view(-1, lg.shape[-1]), tg.view(-1), reduction="mean")))

    log(f"dumping calib({N_CAL})+eval({N_EVAL}) layer K={K}")
    t0 = time.time()
    logits_ev = forward_logits(ev_toks)
    with torch.no_grad():
        _ = mdl(cal_toks)
    A_cal, A_ev = cap["A"], cap["E"]
    ppl_exact = ppl(logits_ev)
    log(f"PPL exact = {ppl_exact:.3f}")

    mu = A_cal.mean(0, keepdim=True)
    Ac = A_cal - mu
    Ae = A_ev - mu
    cov = (Ac.T @ Ac) / Ac.shape[0]
    lam, evec = torch.linalg.eigh(cov)
    idx = torch.argsort(lam, descending=True)
    lam, V = lam[idx].clamp(min=1e-12), evec[:, idx]
    calib = dict(lam=lam, V=V, amax_wf=(Ac @ V).abs().amax(0), amax_naive=Ac.abs().amax(0))

    rows = []
    def test(name, Re, bits):
        Rfull = (Re + mu)
        repl["f"] = lambda x, R=Rfull: R
        pplq = ppl(forward_logits(ev_toks))
        repl["f"] = None
        mse = float(((Re - Ae) ** 2).mean())
        rows.append((name, bits, mse, pplq))
        log(f"{name:22s} bits/tok={bits:7.0f} mse={mse:.3e} PPL={pplq:.3f} dPPL={pplq - ppl_exact:+.3f}")

    # sanity: codec=identity through hook must reproduce exact PPL
    test("identity_check", Ae + mu, 0)
    for b in (8, 7, 6):
        Rq, rate = naive_codec(Ae, calib, b)
        test(f"naive_uniform_{b}bit", Rq, rate)
    for B in (4608, 3072, 2304, 1536):
        Rq, rate = wf_codec(Ae, calib, B)
        test(f"wf_proj_budget{B}", Rq, rate)
    log(f"total {time.time() - t0:.0f}s")
    log("=== SUMMARY (PPL exact %.3f) ===" % ppl_exact)
    for name, bits, mse, pplq in rows:
        log(f"{name:22s} {bits:7.0f} bits/tok  mse={mse:.3e}  PPL={pplq:.3f}  dPPL={pplq - ppl_exact:+.3f}")

if __name__ == "__main__":
    main()
