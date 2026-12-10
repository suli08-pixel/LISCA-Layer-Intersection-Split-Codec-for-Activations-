r"""t7_tail.py — T7 LISCA: хвост с СОБСТВЕННЫМ KV-КЭШЕМ (Омега, GPU).

Наследует протокол t4_tail (kind 0/1/2) и добавляет:
  kind 3 prompt(mode): h(PROMPT,2048) -> греет past_key_values, ответ <i next;
  kind 4 step(mode):   h(1,2048), ids=[pos] -> шаг с past+маской+position_ids, ответ <i;
  kind 5 reset:        сброс кэша, PONG.
Смена режима = reset: кэш строится заново, чтобы режимы wire не смешивались.
Env: T4_MODEL=D:\ЛИСА\work\dsv2lite, T4_K=14, T4_PORT=8790, T4_TAIL_GPU_START=0.
"""
import os, socket, struct, time
import torch

torch.set_grad_enabled(False)

MAGIC = b"RSRC"
MODEL = os.environ.get("T4_MODEL", r"D:\ЛИСА\work\dsv2lite")
K = int(os.environ.get("T4_K", "14"))
PORT = int(os.environ.get("T4_PORT", "8790"))
GPU_FROM = int(os.environ.get("T4_TAIL_GPU_START", "0"))
DT = torch.bfloat16

def log(*a): print("[t7tail]", time.strftime("%H:%M:%S"), *a, flush=True)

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
    for i, layer in enumerate(mdl.model.layers):
        for sub in layer.modules():
            if getattr(sub, "layer_idx", None) is not None:
                try:
                    sub.layer_idx = i
                except Exception:
                    pass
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

def cache_len(kv):
    if kv is None:
        return 0
    if hasattr(kv, "get_seq_length"):
        return int(kv.get_seq_length())
    try:
        return len(kv[0][0])
    except Exception:
        return 0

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

    while True:
      S, addr = srv.accept()
      log(f"connection from {addr}")
      try:
          hdr = recv_exact(S, 37)
      except (OSError, RuntimeError):
          log(f"probe from {addr}; back to listen")
          S.close()
          continue
      S.settimeout(1800)

      t0 = time.time()
      kv = None
      nsteps = 0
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
                if kind == 0:
                    S.sendall(b"PONG")
                elif kind == 1:
                    kv = None
                    hn = mdl.model(inputs_embeds=h.to("cpu"), use_cache=False).last_hidden_state
                    logits = mdl.lm_head(hn.to(dev)).float().cpu()
                    loss = torch.nn.functional.cross_entropy(
                        logits[0, :-1].reshape(-1, logits.shape[-1]).float(),
                        ids[1:], reduction="sum")
                    S.sendall(struct.pack("<dd", float(loss), ids.numel() - 1))
                elif kind == 2:
                    hn = mdl.model(inputs_embeds=h.to("cpu"), use_cache=False).last_hidden_state
                    logits = mdl.lm_head(hn[0, -1].to(dev)).float()
                    S.sendall(struct.pack("<i", int(logits.argmax())))
                elif kind == 3:
                    out = mdl.model(inputs_embeds=h.to("cpu"), use_cache=True)
                    kv = out.past_key_values
                    logits = mdl.lm_head(out.last_hidden_state[0, -1].to(dev)).float()
                    nxt = int(logits.argmax())
                    S.sendall(struct.pack("<i", nxt))
                    log(f"prompt warmed: len={slen} kv={cache_len(kv)} ({time.time()-t1:.1f}s)")
                elif kind == 4:
                    pos = int(ids[0])
                    mask = torch.ones(1, cache_len(kv) + 1, dtype=torch.long)
                    out = mdl.model(inputs_embeds=h.to("cpu"), past_key_values=kv,
                                    attention_mask=mask,
                                    position_ids=torch.tensor([[pos]]), use_cache=True)
                    kv = out.past_key_values
                    logits = mdl.lm_head(out.last_hidden_state[0, -1].to(dev)).float()
                    nxt = int(logits.argmax())
                    nsteps += 1
                    if nsteps % 16 == 0:
                        log(f"kv steps={nsteps} pos={pos} last={time.time()-t1:.2f}s")
                    S.sendall(struct.pack("<i", nxt))
                elif kind == 5:
                    kv = None
                    S.sendall(b"PONG")
                    log(f"reset (mode {mode})")
                elif kind == 8:  # ppl-prompt: warm KV как kind 3, ответ float32 logp(ids[0])
                    out = mdl.model(inputs_embeds=h.to("cpu"), use_cache=True)
                    kv = out.past_key_values
                    logits = mdl.lm_head(out.last_hidden_state[0, -1].to(dev)).float()
                    lp = float(torch.log_softmax(logits, -1)[int(ids[0])])
                    S.sendall(struct.pack("<f", lp))
                    log(f"ppl prompt warmed: len={slen} kv={cache_len(kv)} ({time.time()-t1:.1f}s)")
                elif kind == 6:  # ppl-step: ids=[pos,target], ответ float32 logp(target)
                    pos = int(ids[0])
                    mask = torch.ones(1, cache_len(kv) + 1, dtype=torch.long)
                    out = mdl.model(inputs_embeds=h.to("cpu"), past_key_values=kv,
                                    attention_mask=mask,
                                    position_ids=torch.tensor([[pos]]), use_cache=True)
                    kv = out.past_key_values
                    logits = mdl.lm_head(out.last_hidden_state[0, -1].to(dev)).float()
                    lp = float(torch.log_softmax(logits, -1)[int(ids[1])])
                    nsteps += 1
                    if nsteps % 64 == 0:
                        log(f"ppl steps={nsteps} pos={pos} last={time.time()-t1:.2f}s")
                    S.sendall(struct.pack("<f", lp))
                elif kind == 9:  # ppl-ref: окно целиком рекомьютом, ответ float32[n-1] logp true next
                    hn = mdl.model(inputs_embeds=h.to("cpu"), use_cache=False).last_hidden_state
                    lg = mdl.lm_head(hn[0, :-1].to(dev)).float()
                    lps = torch.log_softmax(lg, -1)[torch.arange(lg.shape[0]), ids[1:].to(lg.device)]
                    S.sendall(lps.cpu().numpy().astype("<f4").tobytes())
                    log(f"ppl-ref window: n={slen} ({time.time()-t1:.1f}s)")
                else:
                    log(f"unknown kind {kind}"); break
            hdr = recv_exact(S, 37)
      except Exception:
          import traceback
          for ln in traceback.format_exc().splitlines():
              log("TB:", ln)
          log(f"T7-TAIL session done {time.time()-t0:.0f}s steps={nsteps}; back to listen")
      S.close()

if __name__ == "__main__":
    main()
