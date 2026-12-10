# LISCA — Layer-Intersection Split-Codec for Activations

**A predictive, analytic alternative to trial-and-error compression for layer-split LLM inference.**

**Author:** Konstantin Silyaev (independent researcher, Moscow). Concept, hardware, implementation, analysis.
**Status:** private until author review · self-funded · priority fixed by the Zenodo record [24984361](https://zenodo.org/records/24984361) (v1, 08.12.2026; academic edition v3 following).
**License:** all rights reserved pending patent/licensing decision (two proprietary constructions are declared by their properties and withheld by design).

---

## What this project is about, in one paragraph

Splitting one transformer across two ordinary machines (layers 0–K on one, the rest on the other) forces a 5 120-dimensional activation vector across the network **for every generated token**. The usual answer is empirical: try a bit width, measure perplexity, repeat. LISCA replaces that search with a measurement-backed prediction: from a single calibration forward pass of the target model, compute the minimum number of bits the boundary can carry with negligible loss, decide *before transmitting* which compressors can possibly work there, and verify the verdict with an equal-byte perplexity bench. Everything in this repository was produced on homelab hardware (four consumer machines, 1.5 B–32 B models) under thresholds fixed **before** any experiment ran.

## The short version of the results

| Finding | Evidence |
|---|---|
| Layer split over a plain network is **quality-free** (fp16/int8 boundary) | measured 4×: 1.5 B, 15.7 B MoE, 27 B hybrid, 32 B dense — ΔPPL +0.000 % / −0.84 % / −1.55 % / −0.17 % |
| Naive 8-bit per-row quantization of the boundary is the **incumbent winner** (often *better* than fp32 reference) | six independent settings, one verdict |
| Every learned value-predictor loses at **equal bytes** | three families, four models: +0.31 … +18.8 % ΔPPL; hypothesis falsified 3× |
| **Why** they lose is now mechanistic, not empirical | after 167/1536 signal directions are removed, the residual shows correlated-matrix spacing statistics (r = 0.528) — whitened, unpredictable noise |
| An **analytic bit floor** computable from one forward pass | agrees with an independent random-matrix instrument and with the measured rate–distortion knee within ≈10 % |
| Adaptive bit allocation is **source-conditioned** — and this was predicted, not observed post hoc | DEAD on dense activations (+15 %), the first equal-byte win on the KV-cache channel (−0.000 % vs +0.35 % naive) exactly where anisotropic spectra demand it (floor 438–611 bit/token vs 2048 spent) |
| Autoregressive split latency is dominated by **cache architecture, not the link** | tail-side KV cache: ×9.1 at prompt 64, **×69.8 at prompt 1024** (measured); a 4.5× RTT change moves throughput ≤9 % |
| Lossless coding of the 8-bit stream is a real, unclaimed engineering reserve | measured entropy 4.30 bit/dimension vs 8 transmitted → ~×1.8 traffic removed, built by design, in progress |
| Split beats monolith economically on consumer GPUs | 32 B: monolith 0.27 tok/s vs split-RPC 23.5 tok/s (×8.4); Qwen-27B-class hybrid split LIVE on Wi-Fi-coupled laptops |

## Project chronology (from the first spec to today)

- **17.11.2026** — master spec written: find an *algorithmic* way around the network bottleneck in distributed inference on slow links; hard novelty gates; verdict thresholds LIVE ≤ 2 % / CONTESTED ≤ 10 % / DEAD > 10 % fixed before any measurement (they have never moved).
- **17–19.11** — three mechanism generations explored: predictive KV-caching (frozen: untestable under teacher forcing), low-rank boundary projection (economically dead), receiver-side residual prediction (mechanism alive: RMSE ×275 better than naive; PPL-dead). GPU sweeps establish the honest quantization floor at 8 bits on two corpora.
- **19.11** — bench #7: first real two-machine split with PPL adjudication. Split itself proven quality-free (−1.14 %); naive int8 LIVE; reconstructed predictor DEAD (+18.8 %).
- **20–23.11** — Qwen2-32B split (44/20 layer cut), twelve-hour bug hunt, 13 protocol defects root-caused and fixed. Flagship verdicts: fp16 +0.000 %, naive int8 −0.839 % LIVE, predictor +13.36 % → warmup rescue to +0.314 % but never byte-competitive. Nearest published analog (RAC, arXiv 2608.04991) independently reinvented and falsified with an equal-byte PPL bench it does not contain.
- **23.11** — entropy survey: 4.30 bit/dimension in the "8-bit" stream → the one remaining lossless reserve; low-rank residual measured at 6.1–6.4 bit/dim ≈ white noise, closing that branch forever.
- **24.11** — monolith-vs-cluster economics: split-RPC ×8.4 on the same silicon; the whole research program justified in one table.
- **23–25.11** — 56 GB hybrid linear-attention 27 B model split across Windows machines over Wi-Fi: nine infrastructure incidents, all root-caused; int8 LIVE (−1.55 %), q6 dead (+11.2 %), q4 collapse (+744.8 %) — the nonlinearity of the quantization threshold documented live.
- **25.11–08.12** — pivot from "compress activations" to a **covariance-based meta-model**: spectral diagnostics, regularized spectral bit floor, eigen-direction allocation. Part II experiment series T1–T9 (all pre-registered, commit-ordered): RMT diagnostics, zeta-regularized floor, water-filling codec vs naive, end-to-end MoE split transfer, routing-stream statistics, verification battery, KV-cache-as-channel, KV-over-protocol adjudication.
- **08.12.2026** — Zenodo record [24984361](https://zenodo.org/records/24984361) v1 fixes priority; academic full-disclosure edition follows as v-series.
- **Today (10.12.2026)** — context-length ladder 8 192 running now (1 024 rung measured at ×69.8 cache advantage); rANS lossless coder build started; MoE routing-predictor simulations (M0/M1) complete and being written up; KV allocation transfer check to 15.7 B pending.

## Methodology — why the numbers can be trusted

- Verdict thresholds pre-registered 17.11.2026, per-test criteria committed **before** results were observed (git commit order preserved; see `paper/prereg-registry-2026-12-08.md`).
- Equal-byte rule: comparisons only at identical bits/token with full wire accounting (scales, coefficients, packing — nothing amortized away).
- Identity controls on every measurement hook (hook-on vs hook-off PPL must agree to 0.000 %).
- A crash or NaN is never a verdict — defects get fixed and verdicts re-opened (this rule caught two false DEADs on 08.12.2026).
- Cross-rig reproducibility: the flagship 32 B numbers were re-obtained **bit-for-bit** on a different tail machine; GPU-vs-CPU divergence 0.007 %.
- A discovered reference-support artifact (~20 PPL points) was caught by the methodology itself and re-adjudicated — reported, not buried.

## Repository map

```
paper/part1-v3-2026-12-09.md        — Part I, academic edition (full protocol + results)
paper/part2-v1.1-draft-2026-12-08.md — Part II draft: spectral/RMT diagnostics, KV-channel results
paper/prereg-registry-2026-12-08.md — pre-registration registry with timestamps
ru/FULL-REPORT-2026-11-25.md        — full internal campaign report (RU), 17–25.11, every verdict, every incident
scripts/                            — experiment scripts T1–T9 (runnable; secrets withheld)
evidence/                           — machine-readable run results (JSON)
assets/                             — figures
```

## Disclosure boundary

Two constructions — the spectral floor's exact identity/constants and the allocation rule's calibration — are proprietary know-how declared by their defining, falsifiable properties (Part I, §4.3–4.4, Appendix B). Everything else — classical mathematics, protocols, all reported numbers — is public here. Requests for the full-method version: open an issue or write to the author.

## Support this research

This program is 100% self-funded (hardware, compute, publication). If the results saved you time or money, a donation keeps the next experiment running:

- **USDT / ETH (EVM — MetaMask; USDT best via BNB Smart Chain):** `0x26EbC751e8dac51dd47dB7cd45b261799A3E638A`
- **Bitcoin (native SegWit, BTC network):** `bc1q2g0etjcenpkp5nxla2lp6x3d9ez4l6dgagqgf5`
- **TON (USDT/TON, Telegram Wallet):** `GCI4THVOMX242U3P5XU5CYYKMEVX2F43UOGXVF7XPMMWHUPHV5TCISOD`
- **USDT/TON (Telegram Wallet):** `<address pending>`

GitHub Sponsors button: enabled by the author. For commercial use, licensing, or partnership (full-method disclosure under NDA), open an issue or contact the author on Telegram: [@KONSTANTIN00058](https://t.me/KONSTANTIN00058).

**Author contact:** Telegram [@KONSTANTIN00058](https://t.me/KONSTANTIN00058).

*(Support / donation address will be added here by the author.)*

---

## Кратко по-русски

Домашний кластер из четырёх обычных машин, модели 1.5B–32B, 24 дня экспериментов. Доказано: разрез модели по слоям через сеть не портит качество (fp16/int8), наивный 8-битный квант границы — победитель по байтам, любой обучаемый предиктор проигрывает при равном бюджете (опровергнуто трижды), а теперь и объяснимо почему (спектральная статистика остатка). Построен предиктивный контур: один калибровочный прогон → аналитический нижний уровень битов канала → вердикт, какой кодек может работать, — с подтверждением против независимого инструмента из теории случайных матриц (~10%). KV-кэш как канал связи: адаптивное распределение бит впервые обыграло наивный квант при равных байтах — там, где теория и предсказывала. Главный вывод для практики: задержка сплита — это архитектура кэша (×9…×70), а не сеть (≤9%). Приоритет зафиксирован депозитом на Zenodo.
