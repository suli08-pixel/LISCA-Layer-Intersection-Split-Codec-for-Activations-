"""t4_tail.py — T4 LISCA RECEIVER/TAIL: DeepSeek-V2-Lite layers[K:]+norm+lm_head.

Работает на Гибриде (.254, Windows), слушает :8790. Слои CPU (bf16, 64 ГБ RAM),
слои >= T4_TAIL_GPU_START и lm_head — на CUDA, если влезает (MoE-слой ~1.9 ГБ bf16).
Wire (MAGIC RSRC, заголовок <4sBIII + <IIIII):
  kind 1 chunk(mode): h(slen,2048) bf16 + ids(slen) -> tail-стек, model.norm, lm_head,
        CE по следующему токену, ответ <dd (loss_sum, ntok);
  kind 2 step(mode):  h(n,2048) bf16 -> тот же стек, argmax последней позиции, ответ <i.
Режимы 0/1/2 уже декодированы на head (wire = дегерметизированный канал).
Env: T4_MODEL=F:\LISCA\dsv2lite, T4_K=14, T4_PORT=8790, T4_TAIL_GPU_START=24.
"""
import json, os, socket, struct, time
import torch

torch.set_grad_enabled(False)

MAGIC = b"RSRC"
MODEL = os.environ.get("T4_MODEL", r"F:\LISCA\dsv2lite")
K = int(os.environ.get("T4_K", "14"))
PORT = int(os.environ.get("T4_PORT", "8790"))
GPU_FROM = int(os.environ.get("T4_TAIL_GPU_START", "24"))
DT = torch.bfloat16

def log(*a): print("[tail]", time.strftime("%H:%M:%S"), *a, flush=True)

def load_tail():
    from transformers import AutoConfig, DeepseekV2ForCausalLM
    cfg = AutoConfig.from_pretrained(MODEL)
    ntot = cfg.num_hidden_layers
    kw = dict(config=cfg, attn_implementation="eager", low_cpu_mem_usage=True)
    with torch.no_grad():
        try:
            mdl = DeepseekV2ForCausalLM.from_pretrained(MODEL, dtype=DT, **kw)
        except TypeError:
            mdl = DeepseekV2ForCausalLM.from_pretrained(MODEL, torch_dtype=DT, **kw)
    mdl.model.layers = mdl.model.layers[K:]
    mdl.config.num_hidden_layers = ntot - K
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cuda":
        mdl.model.norm.to(dev)
        mdl.lm_head.to(dev)
        for i, layer in enumerate(mdl.model.layers):
            if (K + i) >= GPU_FROM:
                layer.to(dev)
                layer.register_forward_pre_hook(_dev_hook, with_kwargs=True)
    mdl.eval()
    log(f"tail loaded: layers {K}..{ntot-1}, gpu_layers>={GPU_FROM if dev == 'cuda' else 'none'}, dev={dev}")
    return mdl, dev, ntot - K

def _dev_hook(mod, args, kwargs):
    if args and torch.is_tensor(args[0]) and args[0].device.type != "cuda":
        args = (args[0].cuda(),) + args[1:]
    kw = dict(kwargs)
    for k in ("attention_mask", "position_ids"):
        if torch.is_tensor(kw.get(k)):
            kw[k] = kw[k].cuda()
    v = kw.get("position_embeddings")
    if torch.is_tensor(v):
        kw["position_embeddings"] = v.cuda()
    elif isinstance(v, tuple):
        kw["position_embeddings"] = tuple(t.cuda() if torch.is_tensor(t) else t for t in v)
    return args, kw

def run_stack(mdl, h, dev, nlay):
    # BaseModel применяет norm сам; границ приходит как inputs_embeds
    return mdl.model(inputs_embeds=h.to("cpu"), use_cache=False).last_hidden_state

def main():
    mdl, dev, nlay = load_tail()
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("0.0.0.0", PORT)); srv.listen(1)
    log(f"listening :{PORT}")
    def recv_exact(sock, n):
        b = b""
        while len(b) < n:
            c = sock.recv(n - len(b))
            if not c: raise RuntimeError("peer closed")
            b += c
        return b

    while True:  # port probes without header: drop and re-listen
        S, addr = srv.accept()
        log(f"connection from {addr}")
        S.settimeout(None)  # head computes first window ~3min; probes just close (peer closed -> probe)
        try:
            first = recv_exact(S, 37)
        except (socket.timeout, OSError, RuntimeError) as e:
            log(f"probe from {addr} closed ({type(e).__name__}); back to listen")
            S.close()
            continue
        S.settimeout(900)
        break

    t0 = time.time()
    hdr = first
    try:
        while True:
            if hdr[:4] != MAGIC:
                log("bad magic"); break
            kind, mode, _, _ = struct.unpack("<BIII", hdr[4:17])
            _, slen, d, ids_len, dlen = struct.unpack("<IIIII", hdr[17:37])
            ids_b = recv_exact(S, ids_len * 8)
            h_b = recv_exact(S, dlen) if dlen else b""
            ids = torch.tensor(list(struct.unpack(f"<{ids_len}q", ids_b)), dtype=torch.long) if ids_len else None
            h = torch.frombuffer(bytearray(h_b), dtype=torch.float32).reshape(slen, d).unsqueeze(0).to(DT) if dlen else None
            t1 = time.time()
            with torch.no_grad():
                if kind == 1:
                    hn = run_stack(mdl, h, dev, nlay)
                    logits = mdl.lm_head(hn.to(dev)).float().cpu()
                    loss = torch.nn.functional.cross_entropy(
                        logits[0, :-1].reshape(-1, logits.shape[-1]).float(),
                        ids[1:], reduction="sum")
                    S.sendall(struct.pack("<dd", float(loss), ids.numel() - 1))
                    log(f"chunk mode{mode} slen={slen}: loss={float(loss):.2f} ({time.time()-t1:.1f}s)")
                elif kind == 2:
                    hn = run_stack(mdl, h, dev, nlay)
                    logits = mdl.lm_head(hn[0, -1].to(dev)).float()
                    S.sendall(struct.pack("<i", int(logits.argmax())))
                elif kind == 0:
                    S.sendall(b"PONG")
                else:
                    log(f"unknown kind {kind}"); break
            hdr = recv_exact(S, 37)
    except Exception as e:
        log(f"session ended: {type(e).__name__}: {e}")
    log(f"session done {time.time()-t0:.0f}s")
    S.close(); srv.close()

if __name__ == "__main__":
    main()
