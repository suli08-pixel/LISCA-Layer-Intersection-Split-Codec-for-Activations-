# LISCA: Spectral pre-diagnostics of split-boundary bandwidth in distributed LLM inference (Parts II–III)

**v6.0 draft — 12.12.2026.** Disclosure edition: this version states the *object* (a covariance-based
bit-allocation objective) and the *measured results*, but not the closed-form solution or the constants
of the allocation algorithm. The exact solution and tuned constants are commercial know-how
(post-contract only). Successor to Zenodo v5.0 (record 25112830, DOI 10.5281/zenodo.25112830).

## Abstract

We report a working end-to-end prototype of the LISCA routing wire measured on a live expert-routing
capture, and an honest third-party-site comparison against the KIVI family with its fp16 residual
window explicitly modeled and charged (T21). Headline numbers: **273.0 bytes/token on-wire for
expert routing state (vs ~106 KB raw), byte-exact expert-ID round-trip through a TCP transport,
rANS order-0 entropy pass lossless ×2.13 on real routing streams.** On dense KV quantization
(Qwen2.5-1.5B, third-party harness), KIVI+window at equal effective bits wins in the mid-bit
regime (eff ≥ 4.5) and loses in the low-bit regime (eff 3.5: ~+8% vs +25.9% PPL); the LISCA
advantage is concentrated where the compressed object is routing structure and where the activation
spectrum is strongly anisotropic.

## 1. What changed since v5

1. **MVP library shipped** (GitHub `mvp/`): codec / wire / transport behind a swap-ready
   `WireBackend` interface (CUDA backend plugs in without rewrites). Live-capture round-trip verified.
2. **T21**: KIVI + fp16 residual window, charged, equal-efficiency grids (this paper, §4).
3. **Disclosure policy**: formulas of the allocation solution are withdrawn from public text;
   only the objective object and empirical results are published.

## 2. The object, conceptually (no formulas)

The bit-allocation question on a split boundary reduces to one object: how much information volume a
covariance direction carries (stated in v5 as the half-log-determinant of the covariance over the
selected directions). Everything downstream — which directions get bits, how many, what the wire
costs — is a function of that object. **How** bits are assigned (the closed-form solution, the
stabilization trim, the edge constants, the predictor fusion) is not disclosed here; v1–v5 readers may
regard v6 as object-plus-evidence. Measured spectra and ratios in v5 remain reproducible
calibration artifacts (evidence/ in the repository).

## 3. MVP artifact — live numbers (12.12.2026)

Capture: DeepSeek-V2-Lite routing, 128 tokens × 26 layers × top-k, fresh (not the T11 dump),
streamed under a 14 GB memory cap. Codec + wire + transport + decoder, run as one program:

| quantity | measured |
|---|---|
| on-wire routing state | **273.0 B/token** (raw expert-selection state ≈ 106 KB/token; wire 34 944 B for the 128-token capture) |
| wire encoding | 84 bits/record, fixed-width fields |
| rANS order-0 pass on ID stream | 34 944 → 16 400 B, **lossless ×2.13** |
| expert-ID round-trip (loopback and TCP) | **byte-exact** (ids exact = True) |
| persistence predictor on live routes | p_stay 0.196, IoU 0.274, coverage 2.48% |
| TCP transport (head→tail echo) | 34 944 B, ROUNDTRIP OK |

Wire budget is deterministic (no per-token entropy-coder state dependency for decode order), which is
what a split-inference boundary needs; the entropy pass is an optional container layer.

**GPU kernels (T24, 12.12.2026).** Two Triton kernels per direction (field↔bitstream, bitstream↔bytes,
no atomics) reproduce the reference wire byte-for-byte on synthetic and live-capture inputs and encode
at **37.5 M tokens/s (10.2 GB of wire per second)** on an RTX 5060 Laptop at 26×16384 — 1.63× the
torch-vectorized skeleton. A native CUDA C++ variant (`wire_kernel.cu`, nvcc-compiled, driver-API
launch, PTX JIT — no host toolchain needed on the target) reproduces the wire byte-for-byte at
31–32 M tokens/s; the Triton formulation stays ~5–20% ahead at these sizes and remains primary, with
the CUDA kernel kept in the tree as the second reference path (T25). Correctness is gated by a pre-GPU self-test against the numpy reference.

## 4. Honest comparison: KIVI + fp16 residual window (T21, pre-registered)

**Setup.** Third-party harness (the T18 script, byte-identical accounting) on the same site:
Qwen2.5-1.5B GQA, all k_proj/v_proj hooks, WikiText-2 calibration (train), non-overlapping test
windows, 12×512, fp32 CPU, rig Гибрид. Baseline PPL 13.3080; identity-hook check matches to printed
digits. One added codec: `kivi_rw` = harness KIVI (per-channel K in 32-token groups, per-token V)
plus the published-KIVI fp16 residual window restored exactly for the **last W=32 tokens of K only**
(chosen generously for KIVI; their default is W=1). Charged +16·W/T bits to K → true combined
efficiency = bits + 1.5 at T=512. Grids run in one session, one baseline.

**Results** (ΔPPL% on test; eff = true combined effective bits):

| eff bits | kivi_rw (bits→eff) | pca_wf (ours, spectral allocation) |
|---|---|---|
| 3.5 / 3–4 | 2→3.5: **+25.89** | 3→3.0: +12.54 (3.5 interp ≈ +8) |
| 4.5 / 4–5 | 3→4.5: **+2.60** | 4→4.0: +4.69 (4.5 interp ≈ +3.8) |
| 5.5 / 5–6 | 4→5.5: **+0.61** | 5→5.0: +2.97 (5.5 interp ≈ +2.4) |
| 7.5 / 7–8 | 6→7.5: **+0.00** | 6→6.0: +1.78; 7→7.0: +1.43; 8→8.0: +1.51 (curve plateaus ≈ +1.4) |

**Verdict (descriptive, as pre-registered).** On this dense-KV site, with the residual window modeled
and paid for: KIVI-class is the stronger baseline at mid/high efficiency (eff ≥ 4.5; at 7–8 eff bits
the pca_wf curve plateaus at ≈ +1.4% while KIVI+window reaches baseline at 7.5), and clearly worse at
2-bit raw (window cannot rescue quantization collapse: +25.9 vs ≈ +8). The window is not free magic:
it keeps the freshest W tokens of K at full precision — in split serving that tail is the *hot* region
and is charged 16·W/T per K token; we charged exactly that.

**Why this does not touch the main claim.** KIVI compresses dense KV numbers; the MVP compresses
*routing structure* — expert-ID streams that KIVI-class codecs do not model at all (there is no
"residual window" for a discrete top-k selection: the honest baselines there are flat IDs, T11's
predictors, and persistence-only). The spectral-allocation win on continuous data holds where the
spectrum is strongly anisotropic (T13 MLA latent codec adjudication, ratio ~2.0 untouched-rope
scope); on mildly anisotropic dense KV of a 1.5B model the two families are within a few percent at
equal bits. We state both results without spin.

## 5. Limitations (unchanged + new)

Small-model regime (1.5B dense; 16B/70B replication pending); one capture corpus; CPU-only codec
bench for T21; window width W and group G are KIVI's published defaults, not retuned for them;
T22 (second architecture — Llama-3.2-1B and/or Qwen3-MoE) in progress and will be published before
v7 claims cross-architecture generality.

## 6. Sources

- Zenodo chain: 24984361 → 25094044 → 25095793 → 25100270 → **25112830** (v5.0, DOI 10.5281/zenodo.25112830); v6.0 record pending upload.
- GitHub: mvp/ library, evidence/ JSONs (t11–t19, t21 after completion).
- KIVI: Liu et al., ICLR 2024 (per-channel/group quantization; residual window).
