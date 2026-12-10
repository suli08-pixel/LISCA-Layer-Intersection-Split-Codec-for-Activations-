"""t7_head2.py — T7-B: лестница длин + PPL-суд KV-протокола (go Кости 08.12 21:54).

Фаза A (PPL-суд): окно 512, teacher forcing. REF — kind9 (полный рекомьют окна,
один прогон). KV — kind8 warm(64) + kind6 шаги по истинным токенам, режимы
m0(bf16)/m1(int8)/m2(WF2048). Вердикт: dPPL m1/m2 против REF (пороги LIVE<=2%...).
Окна w0=[0:512], w1=[512:1024] (w1: только m0/m1).
Фаза B (лестница): L=1024/8192/32768: KV-m0 decode (32 шага) vs REF (head prefill +
один kind2 шаг). Референт полного рекомьюта на каждой длине = t(head_re)+t(tail_ref).
Результаты: t7b_results.json (инкрементально). Хвост: t7_tail.py с kind 6/8/9.
"""
import json, math, os, socket, struct, time
import torch

torch.set_grad_enabled(False)
torch.set_num_threads(max(1, (os.cpu_count() or 8) - 1))

MAGIC = b"RSRC"
MODEL = os.environ.get("T4_MODEL", r"F:\LISCA\dsv2lite")
WT = os.environ.get("T4_WT", r"C:\Users\Public\wt_train.txt")
K = int(os.environ.get("T4_K", "14"))
WIN = 512
BUDGET = 2048
HOST = os.environ.get("T4_HOST", "127.0.0.1")
PORT = int(os.environ.get("T4_PORT", "8790"))
OUT = os.environ.get("T7_OUT", r"C:\Users\Public")
LADDER = [int(x) for x in os.environ.get("T7_LADDER", "1024,8192,32768").split(",")]
LATL = int(os.environ.get("T7_LATL", "32"))
DT = torch.bfloat16

def log(*a): print("[t7b]", time.strftime("%H:%M:%S"), *a, flush=True)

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
        lvl = max((2 ** (b - 1)) - 1, 1)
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

QUANT = {}

def main():
    t0 = time.time()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)
    text = open(WT, encoding="utf-8", errors="ignore").read()
    toks = tok(text[:1200000], return_tensors="pt")["input_ids"][0]
    assert toks.numel() >= max(LADDER) + 64, f"not enough tokens: {toks.numel()}"
    mdl = load_head()
    log(f"head loaded K={K} in {time.time()-t0:.0f}s, tokens={toks.numel()}")
    S = socket.create_connection((HOST, PORT), timeout=300)
    log("tail connected")

    with torch.no_grad():
        hs = head_fwd(mdl, toks[:WIN])
    V, bits, step = wf_calibration(hs[0], BUDGET)
    QUANT.update({0: lambda x: x.to(DT), 1: quant_naive,
                  2: lambda x: quant_wf(x, V, bits, step)})
    log(f"WF calib: sum_bits={int(bits.sum())}")

    res = {"K": K, "win": WIN, "budget": BUDGET}

    def dump():
        with open(os.path.join(OUT, "t7b_results.json"), "w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False, indent=1)
    dump()

    def reset(m):
        send(S, 5, m, None)
        if recv_exact(S, 4) != b"PONG": raise RuntimeError("reset fail")

    # ============ ФАЗА A: PPL-суд KV-протокола ============
    tA = time.time()
    SKIP_PPL = bool(os.environ.get("T7_SKIP_PPL"))
    for wi, off in enumerate(() if SKIP_PPL else (0, WIN)):
        with torch.no_grad():
            hb = head_fwd(mdl, toks[off:off + WIN])
        send(S, 9, 0, hb[0], ids=toks[off:off + WIN])
        lps = struct.unpack(f"<{WIN-1}f", recv_exact(S, (WIN - 1) * 4))
        ref_loss = -sum(lps) / (WIN - 1)
        res[f"w{wi}_ref_ppl"] = math.exp(ref_loss)
        log(f"w{wi} REF(kind9): PPL={math.exp(ref_loss):.4f}")
        modes = (0, 1, 2) if wi == 0 else (0, 1)
        for m in modes:
            reset(m)
            sq = toks[off:off + 64]
            with torch.no_grad():
                hh, past = head_prefill(mdl, sq)
            send(S, 8, m, QUANT[m](hh[0]), ids=toks[off + 64:off + 65])
            lp = struct.unpack("<f", recv_exact(S, 4))[0]
            tot, pos = lp, 64
            t1 = time.time()
            while pos < WIN - 1:
                with torch.no_grad():
                    hh1, past = head_step(mdl, toks[off + pos], past, pos)
                send(S, 6, m, QUANT[m](hh1[0]), ids=torch.tensor([pos, int(toks[off + pos + 1])], dtype=torch.int64))
                tot += struct.unpack("<f", recv_exact(S, 4))[0]
                pos += 1
            ppl = math.exp(-tot / (WIN - 1))
            ref = res[f"w{wi}_ref_ppl"]
            res[f"w{wi}_m{m}_ppl"] = ppl
            res[f"w{wi}_m{m}_dppl_pct"] = round((ppl / ref - 1) * 100, 3)
            log(f"w{wi} KV-m{m}: PPL={ppl:.4f} dPPL={(ppl/ref-1)*100:+.3f}% ({time.time()-t1:.0f}s)")
            dump()
    res["ppl_phase_s"] = round(time.time() - tA)
    log(f"PPL PHASE {'SKIPPED' if SKIP_PPL else 'DONE'} in {time.time()-tA:.0f}s")
    dump()

    # ============ ФАЗА B: лестница 1k/8k/32k ============
    for L in LADDER:
      try:
        tL = time.time()
        sq = toks[:L]
        with torch.no_grad():
            t1 = time.time()
            hh, past = head_prefill(mdl, sq)
            t_head_pre = time.time() - t1
        log(f"L={L} head prefill {t_head_pre:.1f}s")
        reset(0)
        send(S, 3, 0, QUANT[0](hh[0]), ids=sq)
        nxt = struct.unpack("<i", recv_exact(S, 4))[0]
        gen, pos = [int(nxt)], L
        t1 = time.time()
        while len(gen) < LATL:
            with torch.no_grad():
                hh1, past = head_step(mdl, gen[-1], past, pos)
            send(S, 4, 0, QUANT[0](hh1[0]), ids=torch.tensor([pos], dtype=torch.int64))
            gen.append(int(struct.unpack("<i", recv_exact(S, 4))[0]))
            pos += 1
        kv_dt = time.time() - t1
        # REF: голова рекомьютит весь префикс (t_head_pre/шаг) + хвост kind2 рекомьют
        with torch.no_grad():
            hh2 = head_fwd(mdl, sq)
            t_head_re = time.time() - (t1 + kv_dt)
        t1 = time.time()
        send(S, 2, 0, hh2[0])
        recv_exact(S, 4)
        t_tail_re = time.time() - t1
        ref_rate = 1.0 / (t_head_re + t_tail_re)
        kv_rate = LATL / kv_dt
        res[f"L{L}"] = {"head_prefill_s": round(t_head_pre, 1),
                        "kv_m0_tok_s": round(kv_rate, 2),
                        "head_re_s": round(t_head_re, 1), "tail_re_s": round(t_tail_re, 1),
                        "ref_tok_s": round(ref_rate, 4),
                        "speedup_x": round(kv_rate / ref_rate, 1)}
        log(f"L={L}: KV-m0 {kv_rate:.2f} tok/s | REF {ref_rate:.3f} tok/s (head {t_head_re:.1f}s + tail {t_tail_re:.1f}s) | x{kv_rate/max(ref_rate,1e-9):.1f} | фаза {time.time()-tL:.0f}s")
        dump()
      except Exception as e:
        import traceback
        for ln in traceback.format_exc().splitlines(): log("TB:", ln)
        res[f"L{L}_fail"] = repr(e)
        log(f"L={L} FAILED: {e!r}; reconnect & continue")
        dump()
        try: S.close()
        except Exception: pass
        try: S = socket.create_connection((HOST, PORT), timeout=300); log("reconnected")
        except Exception as e2: res["reconnect_fail"] = repr(e2); log(f"reconnect failed: {e2!r}"); dump()

    res["total_s"] = round(time.time() - t0)
    log("T7B COMPLETE")
    dump()
    S.close()

if __name__ == "__main__":
    main()
