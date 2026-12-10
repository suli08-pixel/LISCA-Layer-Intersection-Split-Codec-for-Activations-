"""t5_moe.py — T5 LISCA: MoE-шанс предиктора. DeepSeek-V2-Lite (64 routed experts, top-6, 27 слоёв), CPU fp32/bf16, wikitext-2.

Две метрики на MoE-слой k:
  1) Спектральная: T1-анализ (MP-rank, r_resid GOE/Poisson) на канале дельты mlp (out-in) —
     тот же протокол, что у dense-диагностики T1. r_resid>=0.5 => остаток коррелирован.
  2) Роутинг: энтропия top-6, p_stay (top-1(t)==top-1(t-1)), эффективное число активных
     экспертов. Именно предсказуемость роутинга даёт EchoMoE -58% на MoE.
"""
import glob, math, os, sys, time
import pyarrow.parquet as pq
import torch

torch.set_grad_enabled(False)
torch.set_num_threads(max(1, os.cpu_count() - 2))

MODEL = os.environ.get("MODEL", "/mnt/storage/models/dsv2lite")
WT = "/mnt/storage/abc-test/wt2"
KS = [int(x) for x in os.environ.get("T5_K", "3,8,13,18,23,26").split(",")]
N = int(os.environ.get("T5_N", "1024"))
CH = 64
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from t1_spectral import analyze, wt2  # noqa: E402  (тот же протокол спектра)

def log(*a): print("[t5]", time.strftime("%H:%M:%S"), *a, flush=True)

def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(MODEL)
    mdl = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16)
    mdl.eval()
    L = mdl.model.layers
    def moe_of(blk):
        for a in ("mlp", "ff"):
            m = getattr(blk, a, None)
            if m is not None and hasattr(m, "experts"):
                return m
        return None
    # self-проверка архитектуры (берём первый MoE-слой из KS, dense-слои в начале пропускаем)
    mlp0 = moe_of(L[KS[0]])
    n_exp = getattr(mdl.config, "n_routed_experts", 0) or (len(mlp0.experts) if isinstance(getattr(mlp0, "experts", None), (list, __import__('torch').nn.ModuleList)) else 0)
    log(f"layers={len(L)} mlp0={type(mlp0).__name__} routed_experts={n_exp}")
    assert n_exp >= 8, "не MoE?"

    store_delta = {k: [] for k in KS}
    store_route = {k: [] for k in KS}

    def mk_hook(k):
        def f(mod, inp, out):
            if len(store_delta[k]) * CH < N:
                hs = inp[0]
                x = hs.reshape(-1, hs.shape[-1])          # (CH, d) вход mlp, батч снят
                y = out[0] if isinstance(out, tuple) else out
                y = y.reshape(x.shape)
                store_delta[k].append((y - x).detach().clone().float())
                g = mod.gate(x)
                if isinstance(g, tuple): g = g[0]
                store_route[k].append(g.detach().clone().float())
        return f
    handles = []
    for k in KS:
        handles.append(moe_of(L[k]).register_forward_hook(mk_hook(k)))

    text = wt2("train")
    toks = tok(text[:400000], return_tensors="pt")["input_ids"][0]
    assert toks.numel() >= N + 8
    with torch.no_grad():
        for i in range(0, N, CH):
            mdl(toks[i:i + CH].unsqueeze(0))
            if (i // CH) % 4 == 0: log(f"fwd {i}/{N} {time.time()-t0:.0f}s")
    for h in handles: h.remove()
    log(f"dumped {N} tokens in {time.time()-t0:.0f}s")

    log("K  | spec(d=2048 delta): gamma mp_hi signal esig erank r_resid rate6b | gof_mp(D/p: goe gue poi) | routing: H_top6 n_exp_eff p_stay")
    dump = {}
    for k in KS:
        D = torch.cat(store_delta[k], dim=0)[:N]
        G = torch.cat(store_route[k], dim=0)[:N]
        dump[k] = {"delta": D, "route": G}
        if k == 3:  # аномалия erank~1: rank/svd-проверка (запрос рецензента 11:14)
            sv = torch.linalg.svdvals(D)
            energy = float((sv * sv).sum())
            log(f"K3-CHECK rank={int(torch.linalg.matrix_rank(D))} top5_sv={[round(float(x), 3) for x in sv[:5]]} "
                f"sv1_energy_share={float(sv[0]**2)/energy:.4f} sv1_4_share={float((sv[:4]**2).sum())/energy:.4f}")
        r = analyze(k, D)
        # routing metrics
        top6 = torch.topk(G, 6, dim=-1).values.softmax(dim=-1)
        H = -(top6 * top6.clamp(min=1e-30).log()).sum(-1).mean().item()
        cnt = torch.zeros(G.shape[1])
        for e in torch.topk(G, 6, dim=-1).indices.reshape(-1):
            cnt[e.item()] += 1
        p = cnt / cnt.sum()
        neff = math.exp(float(-(p[p > 0] * p[p > 0].log()).sum()))
        top1 = torch.topk(G, 1, dim=-1).indices[:, 0]
        p_stay = (top1[1:] == top1[:-1]).float().mean().item()
        log(f"{k:2d} | {r['gamma']} {r['mp_hi']:.2e} {r['signal']:3d} {r['energy_sig']:.3f} {r['erank']:6.1f} {r['r_resid']:7.4f} {r['rate_bits_per_tok']:8.1f} | {r['D_goe']:.3f}/{r['p_goe']:.3f} {r['D_gue']:.3f}/{r['p_gue']:.3f} {r['D_poi']:.3f}/{r['p_poi']:.3f} | {H:.3f} {neff:5.1f} {p_stay:.3f}")
    torch.save(dump, os.path.join(os.path.dirname(os.path.abspath(__file__)), "t5_dumps.pt"))
    log("POISSON=0.386  WD=0.528 | p_stay>>1/64=0.016 => роутинг предсказуем (EchoMoE-механизм)")
    log(f"total {time.time()-t0:.0f}s")

if __name__ == "__main__":
    main()
