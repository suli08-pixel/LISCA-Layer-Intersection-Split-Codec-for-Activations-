#!/usr/bin/env python3
"""T29 (предрег reports/T29-PREREG-2026-12-17.md, GO Кости 17.12 01:45):
(a) спектры K post-RoPE / K pre-RoPE / V Llama-3.2-1B, все 16 слоёв, trim-MP канон t1;
(b) PPL-суд равных байтов t13-кодекa на сайтах K(post-RoPE)/V: wf против naive,
    по сайтам (K, V, KV) при бюджетах 2048 и 4096 бит/токен/слой/сайт.

Канал кодека: реальные кеш-тензоры в потоке attention — патч модульного
apply_rotary_pos_emb (K только, q не трогается) + forward-hook на v_proj.
Eval: 12x512 wikitext-2 train, калибровка 1024 первых токенов (общий поток, t13-канон).
"""
import json, math, os, time
import torch
import torch.nn.functional as F

torch.set_grad_enabled(False)
torch.set_num_threads(4)

MODEL = "/mnt/storage/ЛИСА/models/llama32-1b"
WT = "/mnt/storage/ЛИСА/research/abc-test/wt2"
OUT = "/mnt/storage/ЛИСА/lisca/t29_results.json"
N_CAL, WIN, NWIN = 1024, 512, 12

def log(*a): print("[t29]", time.strftime("%H:%M:%S"), *a, flush=True)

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

from transformers import AutoModelForCausalLM, AutoTokenizer
import transformers.models.llama.modeling_llama as ML

t0 = time.time()
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32)
model.eval()
NL = model.config.num_hidden_layers
DKV = model.config.num_key_value_heads * 64
log(f"loaded {NL} layers, d_kv={DKV}, {time.time()-t0:.0f}s")

_orig_rope = ML.apply_rotary_pos_emb
S = {"layer": -1, "cap": False, "capK": {}, "capV": {}, "capKpre": {},
     "codecK": [None] * NL, "codecV": [None] * NL}

def _rope(q, k, cos, sin, *a, **kw):
    S["layer"] += 1
    i = S["layer"]
    qr, kr = _orig_rope(q, k, cos, sin, *a, **kw)
    B, H, T, D = kr.shape
    if S["cap"]:
        S["capK"][i] = kr.transpose(1, 2).reshape(B * T, H * D).detach().clone()
    c = S["codecK"][i]
    if c is not None:
        flat = c(kr.transpose(1, 2).reshape(B * T, H * D))
        kr = flat.reshape(B, T, H, D).transpose(1, 2)
    return qr, kr

ML.apply_rotary_pos_emb = _rope

def vhook(i):
    def h(mod, inp, out):
        B, T, Dh = out.shape
        if S["cap"]:
            S["capV"][i] = out.detach().reshape(-1, Dh).clone()
        c = S["codecV"][i]
        if c is not None:
            return c(out.reshape(-1, Dh)).reshape(B, T, Dh)
        return out
    return h

def kprehook(i):
    def h(mod, inp, out):
        if S["cap"]:
            S["capKpre"][i] = out.detach().reshape(-1, out.shape[-1]).clone()
        return out
    return h

hooks = []
for i in range(NL):
    hooks.append(model.model.layers[i].self_attn.v_proj.register_forward_hook(vhook(i)))
    hooks.append(model.model.layers[i].self_attn.k_proj.register_forward_hook(kprehook(i)))

def fwd(ids):
    S["layer"] = -1
    return model(ids).logits[0]

def ppl_eval(wins):
    nll, cnt = 0.0, 0
    for w in wins:
        lg = fwd(w.unsqueeze(0))
        nll += float(F.cross_entropy(lg[:-1].float(), w[1:], reduction="sum"))
        cnt += w.numel() - 1
    return math.exp(nll / cnt), cnt

# ------- данные -------
text = wt2_text()
tt = tok(text[:500000], return_tensors="pt").input_ids[0]
cal_ids = tt[:N_CAL]
allw = tt[N_CAL:N_CAL + WIN * NWIN + 1]
wins = [allw[k * WIN:(k + 1) * WIN] for k in range(NWIN)]
log(f"tokens={tt.numel()} eval={len(wins)}x{WIN}")

# ------- (calib) дамп сайтовых латентов -------
S["cap"] = True
fwd(cal_ids.unsqueeze(0))
S["cap"] = False
log(f"calib dumped {time.time()-t0:.0f}s")

# ------- T29-a: спектры -------
def spec(A):
    A = A.float() - A.float().mean(0, keepdim=True)
    n, d = A.shape
    lam = torch.linalg.eigvalsh((A.T @ A) / n).flip(0).clamp(min=1e-12)
    sigma2 = float(lam[int(n and lam.numel() * 0.05):].mean())
    edge = sigma2 * (1 + math.sqrt(d / n)) ** 2
    sig = int((lam > edge).sum())
    return dict(d=d, signal=sig, share_pct=round(100.0 * sig / d, 2))

t29a = {}
sh = {"Kpre": [], "Kpost": [], "V": []}
for i in range(NL):
    r = {"Kpre": spec(S["capKpre"][i]), "Kpost": spec(S["capK"][i]), "V": spec(S["capV"][i])}
    for t_ in sh: sh[t_].append(r[t_]["share_pct"])
    t29a[f"L{i:02d}"] = r
    log(f"a L{i:02d} Kpre={r['Kpre']['share_pct']:5.2f}% Kpost={r['Kpost']['share_pct']:5.2f}% V={r['V']['share_pct']:5.2f}%")
med = lambda v: sorted(v)[len(v) // 2]
log(f"a MEDIAN share: Kpre={med(sh['Kpre'])}% Kpost={med(sh['Kpost'])}% V={med(sh['V'])}%")

# ------- калибровка кодеков -------
cals = {}
for i in range(NL):
    c = {}
    for t_, src in (("K", S["capK"]), ("V", S["capV"])):
        A = src[i].float()
        mu = A.mean(0, keepdim=True)
        Ac = A - mu
        cov = (Ac.T @ Ac) / A.shape[0]
        lam, V = torch.linalg.eigh(cov.double())
        o = torch.argsort(lam, descending=True)
        lam, V = lam[o].clamp(min=1e-12), V[:, o].float()
        P = Ac @ V
        c[t_] = dict(mu=mu, lam=lam, V=V, amax_wf=P.abs().amax(0), amax_naive=Ac.abs().amax(0))
    cals[i] = c

def make_naive(cal, bits):
    s = (cal["amax_naive"].clamp(min=1e-8) / (2 ** (bits - 1) - 1)).float()
    mu = cal["mu"]
    return lambda x, s=s, mu=mu: torch.round((x - mu) / s) * s + mu

def make_wf(cal, budget):
    lam, V, mu = cal["lam"], cal["V"], cal["mu"]
    lo, hi = float(lam.min()), float(lam.max()) * 4
    for _ in range(60):
        st = math.sqrt(lo * hi)
        b = (0.5 * torch.log2(12.0 * lam / (st * st))).clamp(min=0).round()
        if float(b.sum()) > budget: lo = st
        else: hi = st
    st = math.sqrt(lo * hi)
    bits = (0.5 * torch.log2(12.0 * lam / (st * st))).clamp(min=0).round().long()
    amax = cal["amax_wf"].clamp(min=1e-8).float()
    sc = torch.zeros_like(amax)
    for b in bits.unique().tolist():
        if b == 0: continue
        m = bits == b
        sc[m] = amax[m] / max((2 ** (int(b) - 1)) - 1, 1)
    scz = sc.clamp(min=1e-30)
    return (lambda x, V=V, mu=mu, sc=sc, scz=scz:
            ((torch.round(((x - mu) @ V) / scz) * sc) @ V.T + mu), int(bits.sum()))

# ------- суд -------
rows = {}
p0, cnt = ppl_eval(wins)
rows["spine"] = (0, p0)
log(f"SPINE PPL={p0:.4f} support={cnt} {time.time()-t0:.0f}s")

S["codecK"] = [lambda x, mu=cals[i]["K"]["mu"]: (x - mu) + mu for i in range(NL)]
S["codecV"] = [lambda x, mu=cals[i]["V"]["mu"]: (x - mu) + mu for i in range(NL)]
p, _ = ppl_eval(wins)
rows["identity"] = (0, p)
log(f"IDENTITY PPL={p:.4f} dPPL={100*(p/p0-1):+.4f}% (шлюз |d|<=0.05)")
S["codecK"] = [None] * NL
S["codecV"] = [None] * NL

MODES = []
for B, nb in ((2048, 4), (4096, 8)):
    for sites in (("K",), ("V",), ("K", "V")):
        tag = f"B{B}_{''.join(sites)}"
        MODES.append((tag, B, nb, sites))

for tag, B, nb, sites in MODES:
    ck, cv, used = [None] * NL, [None] * NL, 0
    for i in range(NL):
        if "K" in sites:
            ck[i], used = make_wf(cals[i]["K"], B)
        if "V" in sites:
            cv[i], used = make_wf(cals[i]["V"], B)
    S["codecK"], S["codecV"] = ck, cv
    p, _ = ppl_eval(wins)
    S["codecK"] = [None] * NL
    S["codecV"] = [None] * NL
    rows[f"wf_{tag}"] = (used, p)
    log(f"JUDGE wf_{tag:12s} bits={used:5d} PPL={p:.4f} dPPL={100*(p/p0-1):+.3f}% {time.time()-t0:.0f}s")
    for i in range(NL):
        if "K" in sites: ck[i] = make_naive(cals[i]["K"], nb)
        if "V" in sites: cv[i] = make_naive(cals[i]["V"], nb)
    S["codecK"], S["codecV"] = ck, cv
    p, _ = ppl_eval(wins)
    S["codecK"] = [None] * NL
    S["codecV"] = [None] * NL
    rows[f"nv_{tag}"] = (used, p)
    log(f"JUDGE nv_{tag:12s} bits={used:5d} PPL={p:.4f} dPPL={100*(p/p0-1):+.3f}% {time.time()-t0:.0f}s")

res = {"model": "llama32-1b-t29", "win": WIN, "windows": NWIN, "cal_tokens": N_CAL,
       "layers": NL, "ppl_spine": round(p0, 4), "support_tokens": cnt,
       "t29a_median_share": {t_: med(v) for t_, v in sh.items()}, "t29a": t29a,
       "modes": {k: {"bits": v[0], "ppl": round(v[1], 4),
                     "dPPL_pct": round(100 * (v[1] / p0 - 1), 3)} for k, v in rows.items()},
       "runtime_sec": round(time.time() - t0, 1)}
json.dump(res, open(OUT, "w"), ensure_ascii=False, indent=1)
for a in hooks: a.remove()
log("T29 COMPLETE", json.dumps(res["modes"]))
