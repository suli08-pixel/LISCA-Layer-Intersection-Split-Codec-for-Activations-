"""t9_kv_codec.py — T9 LISCA: KV-кэш как канал связи (задача Кости, 08.12.2026, 19:02).

Источник: K/V проекции Qwen2.5-1.5B (fp32 CPU). Тест честный, как T2/T4:
  0) identity через hook k_proj/v_proj — обязан дать dPPL<=0.05 (урок T2: сначала проверка проверки);
  1) спектр K и V: сигнальный ранг (trim sigma2), пол -zeta'(0)/2, rate при D=sigma2t/64;
  2) PPL-суд при равных битах: naive int8/7/6/4 vs water-filling тот же бюджет — K14, V14, K2;
  3) autocorr(1) по токенам + AR(1)-остаток: падает ли пол остатка (PredKV приговор/реаб).
Предрегистрация (до цифр, 19:05): identity PASS; naive<=WF при равных бюджетах (T4-урок);
autocorr1(K)>0.15, autocorr1(V)<0.1; пол AR(1)-остатка K ниже исходного >=20% (PredKV жив для K);
dPPL(K,naive8) <= +0.5%.
Env: MODEL, WT. Запуск: python3 t9_kv_codec.py
"""
import math, os, sys, time
import torch
import torch.nn.functional as F
import os
TRIM = float(os.environ["LISCA_TRIM"])  # withheld trimming-canon constant (paper App. B)

torch.set_grad_enabled(False)
torch.set_num_threads(2)

MODEL = os.environ.get("MODEL", "/mnt/storage/abc-test/q15")
WT = os.environ.get("WT", "/mnt/storage/abc-test/wt2")
KL = int(os.environ.get("T9_K", "14"))
N_CAL, N_EVAL = 512, 1024
CLAMP = 1e-12
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def log(*a): print("[t9]", time.strftime("%H:%M:%S"), *a, flush=True)

def wt2_text():
    import glob, pyarrow.parquet as pq
    hits = [h for p in (os.path.join(WT, "**", "wikitext-2-v1", "train-00000-of-00001.parquet"),
                        os.path.join(WT, "train-00000-of-00001.parquet"))
            for h in glob.glob(p, recursive=True)]
    return "\n".join(pq.read_table(hits[0]).column("text").to_pylist())

def spectral(Ac, tag):
    """Ac (N,d) центрированные: trim-sigma2 MP-край, пол, rate. Как зафиксировано в T8."""
    n, d = Ac.shape
    lam = torch.linalg.eigvalsh((Ac.T @ Ac) / n).flip(0).double().clamp(min=CLAMP)
    sig_t = float(lam[int(lam.numel() * TRIM):].mean())
    gam = d / n
    edge = sig_t * (1 + math.sqrt(gam)) ** 2
    cnt = int((lam > edge).sum())
    floor_bits = 0.5 * float(torch.log2(lam).sum())
    D = sig_t / 64.0
    rate = 0.5 * float(torch.log2(lam.clamp(min=D) / D).sum())
    log(f"SPECTRAL {tag}: d={d} N={n} trim_edge={edge:.3e} signal={cnt} "
        f"floor=-z0/2={floor_bits:.1f}бит rate(D=64бит/напр)={rate:.1f}бит/ток")
    return dict(cnt=cnt, floor=floor_bits, rate=rate, d=d)

def autocorr1(A):
    X = A - A.mean(0, keepdim=True)
    num = (X[:-1] * X[1:]).sum(0)
    den = ((X[:-1] * X[:-1]).sum(0) * (X[1:] * X[1:]).sum(0)).clamp(min=1e-30).sqrt()
    return float((num / den).mean())

def ar1_residual(Acal, Aeval):
    """AR(1) по токенам: per-channel phi c-slope-free (centered). Возвращает остаток на eval."""
    X = Acal - Acal.mean(0, keepdim=True)
    X0, X1 = X[:-1], X[1:]
    phi = (X0 * X1).sum(0) / (X0 * X0).sum(0).clamp(min=1e-30)
    Xe = Aeval - Aeval.mean(0, keepdim=True)
    R = Xe[1:] - phi.unsqueeze(0) * Xe[:-1]
    return R, phi

def calib_for(Ac):
    cov = (Ac.T @ Ac) / Ac.shape[0]
    lam, evec = torch.linalg.eigh(cov)
    idx = torch.argsort(lam, descending=True)
    lam, V = lam[idx].clamp(min=1e-12), evec[:, idx]
    return dict(lam=lam, V=V, amax_wf=(Ac @ V).abs().amax(0), amax_naive=Ac.abs().amax(0))

def quant_col(x, s, b):
    q = torch.round(x / s).clamp(-(2 ** (b - 1)), 2 ** (b - 1) - 1)
    return q * s

def naive_q(Ae, cal, bits):
    return quant_col(Ae, cal["amax_naive"] / (2 ** (bits - 1) - 1).clamp(min=1e-12) if False else (cal["amax_naive"].clamp(min=1e-8) / (2 ** (bits - 1) - 1)), bits), bits * Ae.shape[1]

def wf_q(Ae, cal, budget):
    P = Ae @ cal["V"]
    lam = cal["lam"]
    lo, hi = float(lam.min()), float(lam.max()) * 4
    for _ in range(60):
        step = math.sqrt(lo * hi)
        bits = (0.5 * torch.log2(12.0 * lam / (step * step))).clamp(min=0).round()
        if float(bits.sum()) > budget: lo = step
        else: hi = step
    step = math.sqrt(lo * hi)
    bits = (0.5 * torch.log2(12.0 * lam / (step * step))).clamp(min=0).round().long()
    amax = cal["amax_wf"].clamp(min=1e-8)
    out = torch.zeros_like(P)
    for b in bits.unique().tolist():
        if b == 0: continue
        m = (bits == b).nonzero().flatten()
        lvl = max((2 ** (b - 1)) - 1, 1)
        sc = amax[m] / lvl
        out[:, m] = torch.round(P[:, m] / sc) * sc
    return out @ cal["V"].T, int(bits.sum())

def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(MODEL)
    mdl = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32)
    mdl.eval()
    text = wt2_text()
    toks = tok(text[:500000], return_tensors="pt")["input_ids"][0]
    cal_toks = toks[:N_CAL].unsqueeze(0)
    ev_toks = toks[N_CAL:N_CAL + N_EVAL].unsqueeze(0)

    # цели: k_proj/v_proj слоя KL + k_proj слоя 2
    targets = {("k", KL): mdl.model.layers[KL].self_attn.k_proj,
               ("v", KL): mdl.model.layers[KL].self_attn.v_proj,
               ("k", 2): mdl.model.layers[2].self_attn.k_proj}
    orig_fwd = {t: m.forward for t, m in targets.items()}
    cap = {}
    repl = {}  # (kind,L) -> replacement fn hs(L,d)->(L,d), None=identity-прозрачно

    def make_wrap(key, m):
        of = orig_fwd[key]
        def fwd(x, *a, **kw):
            out = of(x, *a, **kw)
            shp = out.shape
            flat = out.reshape(-1, shp[-1])
            if key not in cap:
                cap[key] = flat.detach().clone()
            f = repl.get(key)
            if f is not None and flat.shape[0] in (N_CAL, N_EVAL):
                new = f(flat.detach()).unsqueeze(0).to(out.dtype)
                return new.reshape(shp[0], shp[1], shp[-1]) if len(shp) == 3 else new.reshape(shp)
            return out
        return fwd

    for key, m in targets.items():
        m.forward = make_wrap(key, m)

    def ppl_of(t):
        with torch.no_grad():
            lg = mdl(input_ids=t).logits
        lg = lg[:, :-1, :].contiguous(); tg = t[:, 1:].contiguous()
        return math.exp(float(F.cross_entropy(lg.reshape(-1, lg.shape[-1]), tg.reshape(-1), reduction="mean")))

    log(f"loading done {time.time()-t0:.0f}s; dumping calib/eval...")
    pex = ppl_of(ev_toks)   # eval окно: cap['k',KL] и т.д. с_eval
    with torch.no_grad():
        mdl(input_ids=cal_toks)  # калибровочные дампы (cap уже мог взять eval первым — фиксируем calib отдельно)
    # cap содержит ПЕРВЫЙ проход (eval из ppl_of). Для calib-статистик прогонём calib в отдельный cap:
    cap2 = dict(cap)  # eval-дампы
    # перезахват калибровки: очистим cap и прогоним calib
    cap.clear()
    with torch.no_grad():
        mdl(input_ids=cal_toks)
    log(f"PPL exact = {pex:.3f}; dumps ok")

    def flat_of(src, key):
        t = src[key]  # (N, d)
        return t.float()

    rows = []
    def judge(tag, key, Rq, bits_tok):
        repl[key] = lambda x, R=Rq: R
        p = ppl_of(ev_toks)
        repl[key] = None
        rows.append((tag, bits_tok, p))
        log(f"JUDGE {tag:28s} bits/tok={bits_tok:6.0f} PPL={p:.3f} dPPL={p - pex:+.3f}")

    # --- 0) IDENTITY через новый hook-путь ---
    Ae = flat_of(cap2, ("k", KL))
    mu = flat_of(cap, ("k", KL)).mean(0, keepdim=True)
    judge("identity_k14(centered)", ("k", KL), (Ae - mu) + mu, 0)

    # --- 1) спектры ---
    sp = {}
    for key in targets:
        Ac = flat_of(cap, key)          # calib центрированное
        Ae_k = flat_of(cap2, key)       # eval
        Ac = Ac - Ac.mean(0, keepdim=True)
        tag = f"{key[0]}{key[1]}"
        sp[tag] = spectral(Ac, tag)
        log(f"AUTOCORR {tag}: ac1={autocorr1(flat_of(cap, key)):+.4f}")

    # --- 2) PPL-суды на eval-дампах (как T2: codec сидит на eval-данных, calib-калибровка) ---
    for key, tag in ((("k", KL), "k14"), (("v", KL), "v14"), (("k", 2), "k2")):
        Acal = flat_of(cap, key); Acal = Acal - Acal.mean(0, keepdim=True)
        Ae = flat_of(cap2, key); mu = Acal.mean(0, keepdim=True)
        Ae0 = Ae - mu
        cal = calib_for(Acal)
        d = Ae.shape[1]
        for b in (8, 6):
            Rq, rate = naive_q(Ae0, cal, b)
            judge(f"naive_{b}bit_{tag}", key, Rq + mu, rate)
        for bud in (8 * d, 4 * d):
            Rq, rate = wf_q(Ae0, cal, bud)
            judge(f"wf_budget{bud}_{tag}", key, Rq + mu, rate)

    # --- 3) AR(1): пол остатка K14 ---
    Acal = flat_of(cap, ("k", KL)); Ae = flat_of(cap2, ("k", KL))
    Acal_c = Acal - Acal.mean(0, keepdim=True)
    R, phi = ar1_residual(Acal, Ae)
    sp_raw = spectral(Acal_c, "k14_raw")
    sp_res = spectral(R - R.mean(0, keepdim=True), "k14_AR1resid")
    drop = (sp_raw["floor"] - sp_res["floor"]) / abs(sp_raw["floor"]) * 100
    log(f"AR1: phi_mean={float(phi.mean()):.3f} floor_raw={sp_raw['floor']:.0f} -> resid={sp_res['floor']:.0f} "
        f"drop={drop:+.1f}%  [{'PREDKV REVIVED for K' if drop > 20 else 'PREDKV STAYS DEAD for K'}]")

    log("=== T9 SUMMARY ===")
    best = {}
    for tag, bits, p in sorted(rows, key=lambda r: (r[1], r[0])):
        log(f"  {tag:28s} {bits:6.0f} бит/ток  PPL={p:.3f}")
    log(f"total {time.time()-t0:.0f}s")
    print("T9 COMPLETE", flush=True)

if __name__ == "__main__":
    main()
