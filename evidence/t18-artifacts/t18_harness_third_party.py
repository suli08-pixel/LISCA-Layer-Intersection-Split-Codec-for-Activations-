#!/usr/bin/env python3
"""
Independent check of the LISCA-style claim "PCA basis + reverse water-filling bit allocation
beats naive uniform quantization of the KV cache at equal bytes".

(Third-party script received 11.12.2026 21:23 via K.S.; saved verbatim except two paste
artifacts fixed: missing newline before `def ppl`, mangled `__name__`; plus optional
--train-file/--test-file local-corpus mode replacing `datasets` download. Codec math and
accounting untouched.)

What it does
  * hooks the outputs of k_proj / v_proj (GQA models, e.g. Qwen2.5-1.5B) or the MLA latent
    (kv_a_layernorm output, DeepSeek-V2-Lite, --mla) in every layer;
  * calibrates PCA bases on WikiText-2 *train* tokens, evaluates PPL on *disjoint* WikiText-2
    *test* windows (the paper never states this separation);
  * compares, at equal EFFECTIVE bits per element (payload + scales/zero-points):
      naive_tok     per-token min-max uniform quantization (the "naive" baseline)
      kivi          KIVI-like: K per-channel over 32-token groups, V/latent per-token in 32-channel groups
      pca_uniform   PCA rotation + equal bits for every direction   (isolates the rotation effect)
      pca_wf        PCA rotation + greedy reverse water-filling      (the LISCA-style codec)
  * prints dPPL (%) versus the unquantized run, plus an identity-hook sanity check.

Usage
  pip install torch transformers datasets numpy
  python kv_codec_bench.py --model Qwen/Qwen2.5-1.5B --bits 2,3,4,6 --targets kv
  python kv_codec_bench.py --model deepseek-ai/DeepSeek-V2-Lite --mla --bits 2,3,4   # needs ~35 GB RAM, UNTESTED
  python kv_codec_bench.py --selftest        # numpy-only check of the codec math on synthetic data

Simplifications (be aware): no fp16 residual window as in real KIVI; fp16 scale/zero costs counted
but values not rounded to fp16; PCA basis (d*d fp16 per layer/tensor) is treated as a static model
constant and NOT charged per token.
"""
import argparse, heapq, json, math, sys, time
import numpy as np

# Step sizes (in units of sigma) of the MSE-optimal uniform quantizer for a Gaussian (Max, 1960).
STEP = {1: 1.596, 2: 0.9957, 3: 0.5860, 4: 0.3352, 5: 0.1881, 6: 0.1041, 7: 0.0569, 8: 0.0308}


def step_of(b):
    return STEP[b] if b in STEP else STEP[8] / 2 ** (b - 8)


# ---------------------------------------------------------------- codecs (numpy, x: [T, d])
def quant_minmax(x, bits, axis):
    lo = x.min(axis=axis, keepdims=True)
    hi = x.max(axis=axis, keepdims=True)
    lv = (1 << bits) - 1
    sc = np.maximum(hi - lo, 1e-8) / lv
    return np.clip(np.round((x - lo) / sc), 0, lv) * sc + lo


def naive_tok(x, bits):
    return quant_minmax(x, bits, axis=1), bits + 32.0 / x.shape[1]


def kivi_like(x, bits, kind, G=32):
    T, d = x.shape
    if kind == "k":  # per-channel statistics over groups of G tokens
        out = np.empty_like(x)
        for s in range(0, T, G):
            out[s:s + G] = quant_minmax(x[s:s + G], bits, axis=0)
        return out, bits + 32.0 / G
    xr = x.reshape(T, d // G, G)  # per-token, groups of G channels
    return quant_minmax(xr, bits, axis=2).reshape(T, d), bits + 32.0 / G


def fit_pca(X):
    mean = X.mean(0)
    lam, U = np.linalg.eigh(np.cov((X - mean).T))
    lam, U = np.maximum(lam[::-1], 1e-12), U[:, ::-1]
    return mean, lam, np.ascontiguousarray(U)


def alloc_wf(lam, total_bits, bmax=10):
    """Greedy integer reverse water-filling for D_i = lam_i * 4^-b_i."""
    b = np.zeros(len(lam), dtype=int)
    h = [(-l, i) for i, l in enumerate(lam)]
    heapq.heapify(h)
    for _ in range(int(total_bits)):
        _, i = heapq.heappop(h)
        b[i] += 1
        if b[i] < bmax:
            heapq.heappush(h, (-lam[i] * 4.0 ** (-b[i]), i))
    return b


def pca_quant(x, mean, U, lam, b):
    z = (x - mean) @ U
    sig = np.sqrt(lam)
    step = np.array([step_of(int(k)) if k > 0 else 0.0 for k in b]) * sig
    lv = 2.0 ** b
    clip = step * lv / 2.0
    idx = np.clip(np.floor((z + clip) / np.where(step > 0, step, 1.0)), 0, lv - 1)
    zq = np.where(b > 0, -clip + (idx + 0.5) * step, 0.0)
    return zq @ U.T + mean


class PCACodec:
    def __init__(self, calib, bits_per_dim, wf):
        self.mean, self.lam, self.U = fit_pca(calib)
        d = calib.shape[1]
        self.b = alloc_wf(self.lam, bits_per_dim * d) if wf else np.full(d, bits_per_dim, dtype=int)

    def __call__(self, x):
        return pca_quant(x, self.mean, self.U, self.lam, self.b), float(self.b.mean())


def make_codec(name, bits, kind, calib):
    if name == "naive_tok":
        return lambda x: naive_tok(x, bits)
    if name == "kivi":
        return lambda x: kivi_like(x, bits, kind)
    if name in ("pca_uniform", "pca_wf"):
        return PCACodec(calib, bits, wf=(name == "pca_wf"))
    raise ValueError(name)


# ---------------------------------------------------------------- selftest (no torch, no model)
def selftest():
    rng = np.random.default_rng(0)
    d, N = 256, 20000
    lam = np.concatenate([100 * 0.93 ** np.arange(40), np.ones(d - 40)])  # anisotropic: ~40 strong directions
    Q, _ = np.linalg.qr(rng.normal(size=(d, d)))
    mk = lambda n: (rng.normal(size=(n, d)) * np.sqrt(lam)) @ Q.T + 3.0
    cal, te = mk(N), mk(2048)
    print("SYNTHETIC anisotropic Gaussian (NOT a language model) - checks the codec math only")
    print(f"{'bits':>4} {'codec':>12} {'eff_bits':>8} {'rel_MSE':>10}")
    for bits in (2, 3, 4):
        for name in ("naive_tok", "kivi", "pca_uniform", "pca_wf"):
            y, eff = make_codec(name, bits, "k", cal)(te)
            print(f"{bits:>4} {name:>12} {eff:>8.3f} {np.mean((y - te) ** 2) / np.mean((te - te.mean(0)) ** 2):>10.5f}")
    c = PCACodec(cal, 3, wf=True)
    print("WF bits histogram (3 bits/dim avg):", np.bincount(c.b))


# ---------------------------------------------------------------- model benchmark
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B")
    ap.add_argument("--mla", action="store_true", help="hook kv_a_layernorm latent (DeepSeek-V2-Lite)")
    ap.add_argument("--targets", default="kv", help="k, v or kv (GQA only)")
    ap.add_argument("--layers", default="all", help="'all' or comma list, e.g. 2,14")
    ap.add_argument("--bits", default="2,3,4,6")
    ap.add_argument("--codecs", default="naive_tok,kivi,pca_uniform,pca_wf")
    ap.add_argument("--calib-tokens", type=int, default=4096)
    ap.add_argument("--windows", type=int, default=12)
    ap.add_argument("--win-len", type=int, default=512)
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--train-file", default=None, help="local wikitext-2 train raw txt (skips datasets)")
    ap.add_argument("--test-file", default=None, help="local wikitext-2 test raw txt (skips datasets)")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if a.train_file and a.test_file:
        tr_text = open(a.train_file, encoding="utf-8").read()
        te_text = open(a.test_file, encoding="utf-8").read()
    else:
        from datasets import load_dataset
        tr_text = "\n\n".join(load_dataset("wikitext", "wikitext-2-raw-v1", split="train")["text"][:6000])
        te_text = "\n\n".join(load_dataset("wikitext", "wikitext-2-raw-v1", split="test")["text"])

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=a.mla)
    model = AutoModelForCausalLM.from_pretrained(
        a.model, torch_dtype=getattr(torch, a.dtype), trust_remote_code=a.mla).to(dev).eval()

    tr = tok(tr_text, return_tensors="pt").input_ids[0][:a.calib_tokens]
    te = tok(te_text, return_tensors="pt").input_ids[0]
    L = a.win_len
    wins = [te[i * L:(i + 1) * L] for i in range(a.windows)]
    cal_wins = [tr[i * L:(i + 1) * L] for i in range(len(tr) // L)]

    layers = model.model.layers
    ids = range(len(layers)) if a.layers == "all" else [int(s) for s in a.layers.split(",")]
    sites = []  # (layer, tag, kind, module)
    for i in ids:
        at = layers[i].self_attn
        if a.mla:
            sites.append((i, "c", "v", at.kv_a_layernorm))
        else:
            if "k" in a.targets: sites.append((i, "k", "k", at.k_proj))
            if "v" in a.targets: sites.append((i, "v", "v", at.v_proj))

    # -- calibration capture on the unquantized model
    store = {(i, t): [] for i, t, _, _ in sites}
    hs = [m.register_forward_hook(lambda mod, inp, out, key=(i, t):
                                  store[key].append(out[0].float().cpu().numpy()))
          for i, t, _, m in sites]
    with torch.no_grad():
        for w in cal_wins:
            model(w[None].to(dev))
    for h in hs: h.remove()
    calib = {k: np.concatenate(v, 0) for k, v in store.items()}

    def ppl(codec_for=None):
        hs = []
        if codec_for is not None:
            for i, t, kind, m in sites:
                f = codec_for(i, t, kind)
                def hook(mod, inp, out, f=f):
                    y, _ = f(out[0].float().cpu().numpy())
                    return torch.from_numpy(y).to(out.dtype).to(out.device)[None]
                hs.append(m.register_forward_hook(hook))
        nll = n = 0
        with torch.no_grad():
            for w in wins:
                x = w[None].to(dev)
                loss = model(x, labels=x).loss.item()
                nll += loss * (L - 1); n += L - 1
        for h in hs: h.remove()
        return math.exp(nll / n)

    base = ppl()
    ident = ppl(lambda i, t, k: (lambda x: (x, 16.0)))
    print(f"baseline PPL {base:.4f} | identity-hook PPL {ident:.4f} (must match)")
    res = []
    print(f"{'codec':>12} {'bits':>4} {'eff_bits':>8} {'PPL':>9} {'dPPL%':>8}")
    for b in [int(x) for x in a.bits.split(",")]:
        for name in a.codecs.split(","):
            cache = {}
            def cf(i, t, kind, name=name, b=b):
                cache[(i, t)] = make_codec(name, b, kind, calib[(i, t)])
                return cache[(i, t)]
            t0 = time.time()
            p = ppl(cf)
            eff = cache[next(iter(cache))](calib[next(iter(cache))][:64])[1]
            res.append(dict(codec=name, bits=b, eff_bits=eff, ppl=p, dppl_pct=100 * (p / base - 1)))
            print(f"{name:>12} {b:>4} {eff:>8.3f} {p:>9.4f} {100 * (p / base - 1):>+8.3f}   ({time.time() - t0:.0f}s)")
    json.dump(dict(model=a.model, baseline=base, results=res), open("kv_codec_results.json", "w"), indent=1)


if __name__ == "__main__":
    main()
