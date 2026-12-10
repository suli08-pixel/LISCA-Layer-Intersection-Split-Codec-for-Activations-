"""t7_head.py — T7 LISCA: сплит с ПОСТАДИОННЫМ KV-КЭШЕМ (голова, CPU).

Отличие от T4: вместо полного рекомьюта префикса на каждый токен голова держит
свой KV (слои 0..K-1) и шлёт ХВОСТУ по одному токену границы. Протокол wire
тот же (MAGIC RSRC), новые kind'ы:
  kind 3 prompt(mode): h(PROMPT,2048) + ids(PROMPT) -> tail греет свой KV, ответ <i next;
  kind 4 step(mode):   h(1,2048) + ids=[pos]        -> tail шаг с KV, ответ <i next;
  kind 5 reset:                                    -> PONG (сброс KV, смена режима).
Референс честности: сначала прогон kind=2 (рекомьют, как T4) mode0 — токены ref;
потом KV-проход mode0 — обязан совпасть бит-в-бит. Результат в t7_results.json.
Env: T4_MODEL, T4_WT, T4_K, T4_B, T4_HOST/T4_PORT, T4_LAT, T7_PROMPT=64.
"""
import json, math, os, socket, struct, time
import torch

torch.set_grad_enabled(False)
torch.set_num_threads(max(1, (os.cpu_count() or 8) - 1))

MAGIC = b"RSRC"
MODEL = os.environ.get("T4_MODEL", r"F:\LISCA\dsv2lite")
WT = os.environ.get("T4_WT", r"C:\Users\Public\wt_train.txt")
K = int(os.environ.get("T4_K", "14"))
WIN = int(os.environ.get("T4_WIN", "512"))
BUDGET = int(os.environ.get("T4_B", "2300"))
HOST = os.environ.get("T4_HOST", "127.0.0.1")
PORT = int(os.environ.get("T4_PORT", "8790"))
LAT = int(os.environ.get("T4_LAT", "64"))
PROMPT = int(os.environ.get("T7_PROMPT", "64"))
DT = torch.bfloat16

def log(*a): print("[t7head]", time.strftime("%H:%M:%S"), *a, flush=True)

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
    return mdl.model(input_ids=ids.unsqueeze(0), use_cache=False).last_hidden_state

def head_prefill(mdl, ids):
    out = mdl.model(input_ids=ids.unsqueeze(0), use_cache=True)
    return out.last_hidden_state, out.past_key_values

def head_step(mdl, tok, past, pos):
    out = mdl.model(input_ids=torch.tensor([[int(tok)]]), past_key_values=past,
                    attention_mask=torch.ones(1, pos + 1, dtype=torch.long),
                    position_ids=torch.tensor([[pos]]), use_cache=True)
    return out.last_hidden_state, out.past_key_values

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
        lvl = max((2 ** (b - 1)) - 1, 1)  # b=1: единый симметричный уровень (0 давал inf и nan)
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
    log(f"head loaded K={K} in {time.time()-t0:.0f}s prompt={PROMPT} lat={LAT}")
    S = socket.create_connection((HOST, PORT), timeout=120)
    log("tail connected")

    with torch.no_grad():
        hs = head_fwd(mdl, toks[:WIN])
    V, bits, step = wf_calibration(hs[0], BUDGET)
    log(f"WF calib: sum_bits={int(bits.sum())} nonzero_dirs={int((bits>0).sum())}")

    res = {"prompt_tokens": int(PROMPT), "lat": int(LAT), "K": K}

    def dump():
        with open(os.path.join(os.environ.get("T7_OUT", r"C:\Users\Public"), "t7_results.json"), "w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False, indent=1)

    # --- референс: старый протокол (полный рекомьют), mode0 ---
    with torch.no_grad():
        hh = head_fwd(mdl, toks[:PROMPT])
    seq = toks[:PROMPT].tolist()
    ref = []
    t1 = time.time()
    for i in range(LAT):
        send(S, 2, 0, hh[0])
        nxt = struct.unpack("<i", recv_exact(S, 4))[0]
        ref.append(int(nxt)); seq.append(int(nxt))
        with torch.no_grad():
            hh = head_fwd(mdl, torch.tensor(seq))
    dt = time.time() - t1
    res["ref_recompute_toks"] = ref
    res["ref_tok_s"] = LAT / dt
    log(f"REF(recompute) mode0: {LAT/max(dt,1e-6):.2f} tok/s ({dt:.0f}s)")
    dump()

    # --- KV-проход по режимам ---
    for m in (0, 1, 2):
        send(S, 5, m, None)
        if recv_exact(S, 4) != b"PONG":
            log("reset failed"); break
        sq = toks[:PROMPT].clone()
        with torch.no_grad():
            hh, past = head_prefill(mdl, sq)
        quant = {0: lambda x: x.to(DT), 1: quant_naive, 2: lambda x: quant_wf(x, V, bits, step)}[m]
        send(S, 3, m, quant(hh[0]), ids=sq)
        nxt = struct.unpack("<i", recv_exact(S, 4))[0]
        gen = [int(nxt)]
        pos = PROMPT
        t1 = time.time()
        while len(gen) < LAT:
            with torch.no_grad():
                hh1, past = head_step(mdl, gen[-1], past, pos)
            send(S, 4, m, quant(hh1[0]), ids=torch.tensor([pos], dtype=torch.int64))
            nxt = struct.unpack("<i", recv_exact(S, 4))[0]
            gen.append(int(nxt)); pos += 1
        dt = time.time() - t1
        exact = (gen == ref) if m == 0 else None
        res[f"kv_m{m}_toks"] = gen
        res[f"kv_m{m}_tok_s"] = LAT / dt
        if m == 0:
            res["kv0_equals_ref"] = bool(exact)
        log(f"LAT-KV mode{m}: {LAT/max(dt,1e-6):.2f} tok/s ({dt:.0f}s) exact_vs_ref={exact}")
        dump()

    log("T7-HEAD COMPLETE")
    S.close()

if __name__ == "__main__":
    main()
