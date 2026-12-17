#!/usr/bin/env python3
"""T28 Step-0 (GO Кости 16.12 23:13): спектральная диагностика Llama-3.2-1B K/V-сайтов.

Вопрос: почему Water-Filling плато на Llama, но работает на Qwen/MLA?
Гипотеза: Llama квазиизотропна (сигнальных направлений над MP-краем 2–5% против
13.5% у MLA и 14–15% у Qwen GQA) -> аллокатору нечего сжимать.

Протокол (канон t1/t9/t10, центр. cov, eigvalsh, trim-5% σ², MP-край σ²(1+√γ)²):
  site = выход k_proj / v_proj каждого слоя, (N, n_kv*head_dim), центрированный по токен;
  signal = #λ > MP-края; share = signal/d; energy = Σ λ_sig / Σ λ;
  floor (спектр. планка) = WF-rate D=σ²/64 (~6 бит/напр, как t1);
  rate-плато: при фикс. бюджете B (бит/токен) — уровень воды μ_wf и Σ min(λ,μ) (WF)
  против равномерного кванта Σ λ·2^(-B/d) (кап λ); ratio<1 = аллокатор выигрывает.
Контроль воспроизведения: qwen2.5-1.5b слои {2,8,14} (ожидается 14–15%, T9).

Выход: stdout-таблица + t28_results.json (HP) + PNG-спектры K/V по 3 слоям.
"""
import json, math, os, time
import torch
torch.set_grad_enabled(False)
torch.set_num_threads(4)

LLAMA = "/mnt/storage/ЛИСА/models/llama32-1b"
QWEN = "/mnt/storage/ЛИСА/research/abc-test/q15"
WT = "/mnt/storage/ЛИСА/research/abc-test/wt2"
N = int(os.environ.get("T28_N", "1024"))
BUDGETS = [512, 1024, 2048, 4096]
OUT = "/mnt/storage/ЛИСА/lisca/t28_results.json"
log_lock = print

def log(*a): print("[t28]", time.strftime("%H:%M:%S"), *a, flush=True)

def wt2_text():
    import glob
    import pyarrow.parquet as pq
    parts = sorted(glob.glob(os.path.join(WT, "**", "*.parquet"), recursive=True))
    chunks = []
    for p in parts:
        t = pq.read_table(p, columns=["text"])["text"].to_pylist()
        chunks.append("\n\n".join(x for x in t if x))
        if sum(len(c) for c in chunks) > 600000: break
    return "\n\n".join(chunks)

def spectrum_stats(lam, n, d):
    lam = lam.double()
    gamma = d / n
    tail = lam[int(lam.numel() * 0.05):]
    sigma2 = float(tail.mean())
    edge = sigma2 * (1 + math.sqrt(gamma)) ** 2
    sig = int((lam > edge).sum())
    total = float(lam.sum())
    energy = float(lam[:sig].sum() / total) if sig else 0.0
    # floor: WF rate at D = sigma2/64 (~6 bit/dir naive-эквивалент, как t1)
    floor_bits = float(0.5 * torch.log2((lam / (sigma2 / 64.0)).clamp(min=1.0)).sum())
    # WF vs naive по бюджетам
    l = lam.tolist()
    wf, nv = {}, {}
    for B in BUDGETS:
        lo, hi = min(l), max(l)
        for _ in range(80):
            mu = math.sqrt(lo * hi)
            rate = sum(0.5 * math.log2(x / mu) for x in l if x > mu)
            if rate > B: lo = mu
            else: hi = mu
        mu = math.sqrt(lo * hi)
        mse_wf = sum(min(x, mu) for x in l)
        r = B / d
        mse_nv = sum(x * (2 ** -r) if x * (2 ** -r) < x else x for x in l)
        # naive: D_i = λ_i·2^{-B/d}; направления с λ_i·2^{-B/d} < 0 не бывают; cap — D≤λ
        wf[B] = dict(water_level=mu, mse=mse_wf, ratio=mse_wf / mse_nv)
    return dict(d=d, n=n, sigma2=sigma2, mp_edge=edge, signal=sig,
                share_pct=round(100.0 * sig / d, 2), energy_pct=round(100.0 * energy, 2),
                floor_bits=round(floor_bits, 1),
                wf={str(B): {k: (round(v, 4) if isinstance(v, float) else v) for k, v in vv.items()}
                    for B, vv in wf.items()},
                lam_top=[round(float(x), 4) for x in lam[:8]], lam_tail=round(float(lam[-1]), 6))

def capture(model_path, ks, N):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(model_path)
    mdl = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.float32)
    mdl.eval()
    text = wt2_text()
    toks = tok(text[:500000], return_tensors="pt")["input_ids"][0][:N].unsqueeze(0)
    cap = {}
    def mk(tag, layer):
        m = getattr(mdl.model.layers[layer].self_attn, f"{tag}_proj")
        of = m.forward
        def fwd(x, *a, **kw):
            out = of(x, *a, **kw)
            cap.setdefault((tag, layer), []).append(out.detach().reshape(-1, out.shape[-1]).clone())
            return out
        m.forward = fwd
        return m, of
    patched = [mk(t, k) for t in ("k", "v") for k in ks]
    with torch.no_grad():
        mdl(input_ids=toks)
    for m, of in patched: m.forward = of
    log(f"{os.path.basename(model_path)}: captured in {time.time()-t0:.0f}s")
    return {(t, k): torch.cat(v, 0)[:N].float() for (t, k), v in cap.items()}, mdl.config.num_hidden_layers

def main():
    res = {"ts": time.strftime("%F %T"), "N": N, "budgets": BUDGETS, "models": {}}
    sites_ll = [(t, k) for k in range(16) for t in ("k", "v")]
    capL, nL = capture(LLAMA, list(range(16)), N)
    capQ, nQ = capture(QWEN, [2, 8, 14], N)
    log("model  L  site d    signal share% energy% floor_b wf/naive mse-ratio @512/1024/2048/4096")
    for tag, cap, mdl in (("llama32-1b", capL, "llama"), ("qwen25-1.5b", capQ, "qwen")):
        rows = []
        for (t, k), A in sorted(cap.items(), key=lambda x: (x[0][1], x[0][0])):
            A = A - A.mean(0, keepdim=True)
            n, d = A.shape
            lam = torch.linalg.eigvalsh((A.T @ A) / n).flip(0).clamp(min=1e-12)
            st = spectrum_stats(lam, n, d)
            key = f"{mdl}|L{k:02d}|{t.upper()}"
            res["models"].setdefault(mdl, {})[f"L{k:02d}-{t}"] = st
            rt = "/".join(f"{st['wf'][str(B)]['ratio']:.3f}" for B in BUDGETS)
            log(f"{mdl} {k:2d} {t} {d:4d} {st['signal']:5d} {st['share_pct']:6.2f} {st['energy_pct']:7.2f} {st['floor_bits']:7.1f} {rt}")
            rows.append(st)
        sh = [r["share_pct"] for r in rows]
        rr = [r["wf"]["2048"]["ratio"] for r in rows]
        log(f"== {mdl}: share min/med/max = {min(sh):.2f}/{sorted(sh)[len(sh)//2]:.2f}/{max(sh):.2f}  wf_ratio@2048 med = {sorted(rr)[len(rr)//2]:.3f}")
    json.dump(res, open(OUT, "w"), ensure_ascii=False, indent=1)
    log("saved " + OUT)

if __name__ == "__main__":
    main()
