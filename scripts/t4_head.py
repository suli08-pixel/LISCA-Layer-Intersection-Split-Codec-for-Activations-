"""t4_head.py — T4 LISCA SENDER/HEAD: DeepSeek-V2-Lite layers[:K] на Хоноре (CPU, bf16).

Граница K=14: h (N,2048) считается ОДИН раз на окно — head не зависит от режима.
Режимы wire: 0 raw bf16 | 1 naive-q8 per-row | 2 WF-2300 (проекция на собственные
векторы калибровочной ковариации + water-filling шаги = t2_codec). Хвост
t4_tail.py на Гибриде (:8790) пересобирает h, крутит слои K.., CE по окну.
KV-кэшей нет нигде: шаг генерации = полный рекомьют (проще и честнее по латентности).
Урок v8: head norm=Identity — нормует хвост.

Env: T4_MODEL=D:\dsv2lite, T4_WT=..., T4_K=14, T4_WIN=512, T4_NW=4, T4_B=2300,
T4_HOST/T4_PORT, T4_LAT=64.
"""
import math, os, socket, struct, time
import torch

torch.set_grad_enabled(False)
torch.set_num_threads(max(1, (os.cpu_count() or 8) - 1))

MAGIC = b"RSRC"
MODEL = os.environ.get("T4_MODEL", r"D:\dsv2lite")
WT = os.environ.get("T4_WT", r"C:\Users\Public\wt_train.txt")
K = int(os.environ.get("T4_K", "14"))
WIN = int(os.environ.get("T4_WIN", "512"))
NW = int(os.environ.get("T4_NW", "4"))
BUDGET = int(os.environ.get("T4_B", "2300"))
HOST = os.environ.get("T4_HOST", "127.0.0.1")
PORT = int(os.environ.get("T4_PORT", "8790"))
LAT = int(os.environ.get("T4_LAT", "64"))
DT = torch.bfloat16

def log(*a): print("[head]", time.strftime("%H:%M:%S"), *a, flush=True)

def load_head():
    from transformers import AutoConfig, DeepseekV2ForCausalLM
    cfg = AutoConfig.from_pretrained(MODEL)
    kw = dict(config=cfg, attn_implementation="eager", low_cpu_mem_usage=True)
    with torch.no_grad():
        try:
            mdl = DeepseekV2ForCausalLM.from_pretrained(MODEL, dtype=DT, **kw)
        except TypeError:
            mdl = DeepseekV2ForCausalLM.from_pretrained(MODEL, torch_dtype=DT, **kw)
    mdl.model.layers = mdl.model.layers[:K]
    mdl.config.num_hidden_layers = K
    mdl.model.norm = torch.nn.Identity()
    mdl.eval()
    return mdl

def head_fwd(mdl, ids):
    # BaseModel сам строит causal-маску и rotary; norm=Identity -> на выходе сырой h границы
    return mdl.model(input_ids=ids, use_cache=False).last_hidden_state

def wf_calibration(Hcal, budget):
    A = Hcal.float(); A = A - A.mean(0, keepdim=True)
    cov = (A.T @ A) / A.shape[0]
    evals, evecs = torch.linalg.eigh(cov)
    lam = evals.flip(0).clamp(min=1e-12).double()
    lo, hi = float(lam.min()), float(lam.max()) * 4
    for _ in range(60):
        step = math.sqrt(lo * hi)
        bits = (0.5 * torch.log2(12.0 * lam / (step * step))).clamp(min=0).round()
        if float(bits.sum()) > budget: lo = step
        else: hi = step
    step = math.sqrt(lo * hi)
    bits = (0.5 * torch.log2(12.0 * lam / (step * step))).clamp(min=0).round().long()
    return evecs.flip(1).contiguous(), bits, step

def quant_naive(h):
    s = h.abs().amax(1, keepdim=True).clamp(min=1e-8) / 127.0
    q = torch.round(h.float() / s).clamp(-127, 127)
    return (q * s).to(DT)

def quant_wf(h, V, bits, step):
    P = h.float() @ V.float()
    amax = P.abs().amax(0).clamp(min=1e-8)
    out = torch.zeros_like(P)
    for b in bits.unique().tolist():
        if b == 0: continue
        m = (bits == b).nonzero().flatten()
        lvl = (2 ** (b - 1)) - 1
        sc = amax[m] / lvl
        out[:, m] = torch.round(P[:, m] / sc) * sc
    return (out @ V.T.float()).to(DT)

def send(sock, kind, mode, payload, ids=None):
    ids = ids if ids is not None else torch.zeros(1, dtype=torch.int64)
    slen, d = (payload.shape[0], payload.shape[-1]) if payload is not None else (0, 0)
    dlen = payload.numel() * 4 if payload is not None else 0
    hdr = struct.pack("<4sBIII", MAGIC, kind, mode, 0, 0) + struct.pack("<IIIII", 0, slen, d, ids.numel(), dlen)
    sock.sendall(hdr)
    sock.sendall(ids.numpy().tobytes())
    if payload is not None:
        sock.sendall(payload.float().numpy().tobytes())

def recv_exact(sock, n):
    b = b""
    while len(b) < n:
        c = sock.recv(n - len(b))
        if not c: raise RuntimeError("peer closed")
        b += c
    return b

def main():
    t0 = time.time()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)
    text = open(WT, encoding="utf-8", errors="ignore").read()
    toks = tok(text[:400000], return_tensors="pt")["input_ids"][0]
    mdl = load_head()
    log(f"head loaded K={K} in {time.time()-t0:.0f}s win={WIN} nw={NW} budget={BUDGET} lat={LAT}")
    S = socket.create_connection((HOST, PORT), timeout=120)
    log("tail connected")

    with torch.no_grad():
        hs = head_fwd(mdl, toks[:WIN].unsqueeze(0))
    V, bits, step = wf_calibration(hs[0], BUDGET)
    log(f"WF calib: sum_bits={int(bits.sum())} nonzero_dirs={int((bits>0).sum())}")

    for w in range(NW):
        ids = toks[w*WIN:(w+1)*WIN]
        with torch.no_grad():
            hv = head_fwd(mdl, ids.unsqueeze(0))[0].to(DT)
        modes = {0: hv, 1: quant_naive(hv), 2: quant_wf(hv, V, bits, step)}
        for m, hq in modes.items():
            t1 = time.time()
            send(S, 1, m, hq, ids=ids)
            loss, ntok = struct.unpack("<dd", recv_exact(S, 16))
            log(f"PPL w{w} mode{m}: ppl={math.exp(loss/ntok):.4f} ({time.time()-t1:.1f}s)")

    if LAT > 0:
        for m in (0, 1, 2):
            seq = toks[:64].clone()
            with torch.no_grad():
                hh = head_fwd(mdl, seq.unsqueeze(0))
            t1 = time.time()
            for i in range(LAT):
                hq = {0: hh[0], 1: quant_naive(hh[0]), 2: quant_wf(hh[0], V, bits, step)}[m]
                send(S, 2, m, hq)
                nxt = struct.unpack("<i", recv_exact(S, 4))[0]
                seq = torch.cat([seq, torch.tensor([nxt])])
                with torch.no_grad():
                    hh = head_fwd(mdl, seq.unsqueeze(0))
            dt = time.time() - t1
            log(f"LAT mode{m}: {LAT/max(dt,1e-6):.2f} tok/s ({dt:.0f}s)")
    log("T4-HEAD COMPLETE")
    S.close()

if __name__ == "__main__":
    main()
