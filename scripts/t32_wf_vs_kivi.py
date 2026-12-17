#!/usr/bin/env python3
"""T32 (предрег reports/T32-PREREG-2026-12-17.md, GO Кости 17.12 09:10):
PPL-суд равных байтов: Water-Filling (512-dim eigen alloc, константа 12.0)
против KIVI-класса:
  kivi_K  — per-channel асимметричный minmax по 512 каналам (статы с калибровки 1024),
  kivi_V  — per-token асимметричный minmax (динамические статы, ноль калибровки),
  kivi_KV — K пер-канал + V пер-токен (канон KIVI: асимметрия K-кеш/В-кеш).
Бюджеты: 4 бит/эл (B=2048) и 6 бит/эл (B=3072) на слой/сайт. Llama-3.2-1B,
spine-суд t29/t13-канон: 12x512 wikitext-2 train, калибровка 1024 первых токенов.
wf@2048 из T29 не пересчитываем (тот же spine/калибровка/протокол) — цифры берём
из t29_results.json и сверяем spine/identity шлюзами в этом же прогоне.
Учёт байтов: статы KIVI (per-channel 512*32 бит/слой/сторона ÷ 6144 токенов = 2.67 бит/токен;
per-token 32 бит) не входят в KV-бюджет (конвенция KIVI); fold-scale WF тоже не входит
(T15/T16). Разница ≤3 бит/токен ≈ 0.15% бюджета — фиксируется в отчёте.
"""
import json, math, os, time
import torch
import torch.nn.functional as F

torch.set_grad_enabled(False)
torch.set_num_threads(4)

MODEL = "/mnt/storage/ЛИСА/models/llama32-1b"
WT = "/mnt/storage/ЛИСА/research/abc-test/wt2"
OUT = "/mnt/storage/ЛИСА/lisca/t32_results.json"
N_CAL, WIN, NWIN = 1024, 512, 12

def log(*a): print("[t32]", time.strftime("%H:%M:%S"), *a, flush=True)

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
S = {"layer": -1, "cap": False, "capK": {}, "capV": {},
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

hooks = []
for i in range(NL):
    hooks.append(model.model.layers[i].self_attn.v_proj.register_forward_hook(vhook(i)))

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

S["cap"] = True
fwd(cal_ids.unsqueeze(0))
S["cap"] = False
log(f"calib dumped {time.time()-t0:.0f}s")

# ------- калибровка: cov/eig для WF, minmax для kivi_K -------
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
        c[t_] = dict(mu=mu, lam=lam, V=V, amax_wf=P.abs().amax(0),
                     mn=A.min(0, keepdim=True).values, mx=A.max(0, keepdim=True).values)
    cals[i] = c

def make_naive(cal, bits):  # контроль: равностепнный per-channel absmax в оригинальном базисе
    s = (cal["mx"].clamp(min=1e-8) / (2 ** (bits - 1) - 1)).float()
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

def make_kivi_ch(cal, bits):  # per-channel асимметричный minmax (статы с калибровки)
    mn, mx = cal["mn"], cal["mx"]
    sc = ((mx - mn) / (2 ** bits - 1)).clamp(min=1e-30).float()
    return lambda x, mn=mn, sc=sc: torch.round((x - mn) / sc) * sc + mn

def kivi_tok(x, bits):  # per-token асимметричный minmax, динамические статы
    mn = x.min(1, keepdim=True).values
    sc = ((x.max(1, keepdim=True).values - mn) / (2 ** bits - 1)).clamp(min=1e-30)
    return torch.round((x - mn) / sc) * sc + mn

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
assert abs(100 * (p / p0 - 1)) <= 0.05, "IDENTITY GATE FAILED"
S["codecK"] = [None] * NL
S["codecV"] = [None] * NL

MODES = []
for B, nb in ((2048, 4), (3072, 6)):
    for sites in (("K",), ("V",), ("K", "V")):
        MODES.append((f"B{B}_{''.join(sites)}", B, nb, sites))

def run(tag, ck, cv, used):
    S["codecK"], S["codecV"] = ck, cv
    p, _ = ppl_eval(wins)
    S["codecK"] = [None] * NL
    S["codecV"] = [None] * NL
    rows[tag] = (used, p)
    log(f"JUDGE {tag:16s} bits={used:5d} PPL={p:.4f} dPPL={100*(p/p0-1):+.3f}% {time.time()-t0:.0f}s")

for tag, B, nb, sites in MODES:
    # WF
    ck, cv, used = [None] * NL, [None] * NL, 0
    for i in range(NL):
        if "K" in sites: ck[i], used = make_wf(cals[i]["K"], B)
        if "V" in sites: cv[i], used = make_wf(cals[i]["V"], B)
    run(f"wf_{tag}", ck, cv, used)
    # KIVI-класс
    ck, cv = [None] * NL, [None] * NL
    for i in range(NL):
        if "K" in sites: ck[i] = make_kivi_ch(cals[i]["K"], nb)
        if "V" in sites: cv[i] = (lambda x, b=nb: kivi_tok(x, b))
    run(f"kivi_{tag}", ck, cv, nb * 512)
    # контроль naive absmax (для kivi_K это почти то же, но симметричный)
    ck, cv = [None] * NL, [None] * NL
    for i in range(NL):
        if "K" in sites: ck[i] = make_naive(cals[i]["K"], nb)
        if "V" in sites: cv[i] = make_naive(cals[i]["V"], nb)
    run(f"nv_{tag}", ck, cv, nb * 512)

res = {"model": "llama32-1b-t32", "win": WIN, "windows": NWIN, "cal_tokens": N_CAL,
       "layers": NL, "ppl_spine": round(p0, 4), "support_tokens": cnt,
       "modes": {k: {"bits": v[0], "ppl": round(v[1], 4),
                     "dPPL_pct": round(100 * (v[1] / p0 - 1), 3)} for k, v in rows.items()},
       "runtime_sec": round(time.time() - t0, 1)}
json.dump(res, open(OUT, "w"), ensure_ascii=False, indent=1)
for a in hooks: a.remove()
log("T32 COMPLETE", json.dumps(res["modes"]))
