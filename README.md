# LISCA — Layer-Intersection Split-Codec for Activations

**A predictive, analytic alternative to trial-and-error compression for layer-split LLM inference.**

**Author:** Konstantin Silyaev (independent researcher, Moscow). Concept, hardware, implementation, analysis.
**Status:** public showcase · self-funded · priority fixed by Zenodo records [24984361](https://zenodo.org/records/24984361) (v1, 08.12.2026; academic edition v3), [25094044](https://zenodo.org/records/25094044) (Part I–III disclosure edition with measured MoE routing-wire numbers, 11.12.2026) and [25100270](https://zenodo.org/records/25100270) (DOI 10.5281/zenodo.25100270, v4 night block: T13 PPL adjudication, T14 CUDA bench, T15 8k cross-rig replication, T16/T17 rANS measurements, 12.12.2026).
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
| Lossless coding of the 8-bit stream: real, stream-dependent, **secondary** | measured: rANS over int8 gives **×1.72 on the dense boundary wire** (4.65 bits/code, Qwen2.5-1.5B, t17 — int8+rANS combined ≈×3.4) but only **×1.11 on the MLA cache latent** (7.19 bits/code, round-trip verified, zlib-9 identical, t16): entropy coding tracks each stream's own redundancy; the order-of-magnitude gains come from spectral allocation (`evidence/t16_rans-int8-dsv2lite.json`, `evidence/t17_rans-dense-wire-qwen25-1.5b.json`) |
| Split beats monolith economically on consumer GPUs | 32 B: monolith 0.27 tok/s vs split-RPC 23.5 tok/s (×8.4); Qwen-27B-class hybrid split LIVE on Wi-Fi-coupled laptops |
| **Part III — an explicit expert-ID wire makes MoE split inference nearly wire-free** | 273 bytes/token for the whole 26-layer MoE stack of DeepSeek-V2-Lite: **×15.0** vs one fp16 boundary activation, **×390.1** vs the full fp16 MoE activation stack (measured, `evidence/t11_moe-wire-dsv2lite.json`; ratios corrected 12.12.2026 — earlier editions carried a 26× labeling error); route prediction cannot replace explicit IDs (exact 6-of-6 coverage 1.9 %) — and at this wire cost explicit is cheap |
| **MLA does not whiten the cache — allocation still applies** | DeepSeek-V2-Lite's 512-dim MLA latent (what MLA actually caches): **69/512 directions (13.5 %) above the Marchenko–Pastur noise edge**, rate at the pre-registered distortion point **1309 vs 8192 stored fp16 bits = ×6.3 spectral headroom**; the structured-direction fraction is the same as for GQA K/V (14–15 %) — anisotropy is a property of the signal reaching the cache, not of the attention architecture (measured, `evidence/t12_mla-latent-spectra-dsv2lite.json`) |
| **…and the allocation codec wins on MLA with a PPL verdict, not just a spectrum** | same model, all 27 cached latents coded simultaneously (identity hook −0.0000%, pre-registered): **half of the int8 budget (×4 vs stored fp16) costs +0.502% ΔPPL — LIVE; naive uniform quantization at identical bytes loses 2.6× more: +1.304%** (naive int8 itself +0.066%) — measured, `evidence/t13_mla-codec-ppl-dsv2lite.json` |
| **The codec is GPU-cheap** | encode path (basis projection + quantization + int8 packing) measured **×16–24 faster on an RTX 3060 than the 12-thread CPU prototype: 0.4 ms per 1k tokens per layer** (11 ms for all 27 layers — noise vs attention); GPU/CPU codes agree on 99.9987% of coordinates (`evidence/t14_cuda-codec-bench.json`) |

> **The MoE routing-wire implementation (Part III) is proprietary and available for licensing / consulting. Contact the author.**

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
- **10.12.2026** — context-length ladder 8 192 measured (×101.8 cache advantage at 8 192 tokens, 1 024 rung ×69.8); rANS lossless coder build started; MoE routing-predictor simulations (M0/M1) complete.
- **11.12.2026 (Part III)** — end-to-end MoE routing-wire measurement on DeepSeek-V2-Lite (26 MoE layers, 64 experts, top-6): explicit expert-ID protocol costs 84 bit/layer/token = **273 bytes/token** for the whole stack — **×15.0** vs a single fp16 boundary activation and **×390.1** vs the full fp16 MoE activation stack (corrected 12.12.2026); the negative predictor result (6-of-6 route coverage 1.9 %) is disclosed: the protocol must send IDs explicitly, which is affordable at this byte cost. Ratios are model-geometry-dependent and measured on dsv2lite only. Prior-art date fixed by Zenodo [25094044](https://zenodo.org/records/25094044).
- **11.12.2026, later (T12)** — the same model's MLA cache measured *at the latent*: 69/512 directions above the Marchenko–Pastur edge (13.5 %, strongest in the earliest layers), rate 1309 bits/token/layer vs 8192 stored fp16 bits (**×6.3 headroom** at the pre-registered distortion canon); latent autocorrelation(1) = 0.31, in the same band as GQA K — signal without delta-compressibility, allocation territory again. The GQA-vs-MLA constancy of the structured fraction (~14 %) turns the source-conditioned allocation rule from a model-specific observation into an architecture-transferable claim. (Spectral-headroom measurement; the end-to-end PPL adjudication of an allocation codec on MLA is planned.)
- **11.12.2026, night (T13/T14/T16)** — the planned adjudication ran the same night and **passed**: all 27 MLA latents of dsv2lite coded simultaneously, pre-registered 19:05, identity −0.0000% — **spectral allocation at half the int8 budget: +0.502% ΔPPL (LIVE) vs naive +1.304% at identical bytes (×2.6 damage reduction); ×4 cache compression versus stored fp16 for half a percent of perplexity on a 15.7B MLA model**. T14: the encoder ported to CUDA runs ×16–24 faster than the CPU prototype (0.4 ms per 1k tokens per layer, RTX 3060), closing the "no working code" objection in engineering terms. T16: a real rANS coder over the int8 stream measures ×1.11 (round-trip verified) — honest demotion of entropy coding from "reserve" to "secondary factor": geometry is the product. A naive-hook bug caught by the methodology on the first attempt (576→512 reshape poisoning) was fixed and re-adjudicated the same hour — identity transparency and shape asserts are now mandatory on every codec hook.
- **11.12.2026, night-late (T15 + cross-rig replication)** — the 8192-token-window adjudication: **both coded modes are quality-free at long context** — spectral allocation at 87% of the int8 bytes scores **−0.003% ΔPPL** (marginally better than the fp32 spine, LIVE), naive int8 +0.011% — and the same run was **replicated on a second machine**: spine PPL identical to four decimals (7.3724), verdicts agreeing within 0.002 pp (`evidence/t15_mla-codec-ppl-8k-dsv2lite.json`). T17: dense-wire rANS measured ×1.72 (zlib ×1.55); the measured Step-0 diagnostics (covariance + noise edge + bit floor) clocked **3.3 s on a laptop CPU**.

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
evidence/                           — machine-readable run results (JSON), incl. t11 MoE wire, t12 MLA spectra, t13 MLA codec verdict, t14 CUDA bench, t16 rANS
assets/                             — figures
```

## Disclosure boundary

Three constructions are proprietary know-how declared by their defining, falsifiable properties (Part I, §4.3–4.4, Appendix B): the spectral floor's exact identity/constants, the allocation rule's calibration, and the **MoE expert-ID wire protocol implementation (Part III)**. Everything else — classical mathematics, protocols, all reported numbers — is public here. Requests for the full-method version or the MoE-wire implementation: open an issue or write to the author.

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

Домашний кластер из четырёх обычных машин, модели 1.5B–32B, 24 дня экспериментов. Доказано: разрез модели по слоям через сеть не портит качество (fp16/int8), наивный 8-битный квант границы — победитель по байтам, любой обучаемый предиктор проигрывает при равном бюджете (опровергнуто трижды), а теперь и объяснимо почему (спектральная статистика остатка). Построен предиктивный контур: один калибровочный прогон → аналитический нижний уровень битов канала → вердикт, какой кодек может работать, — с подтверждением против независимого инструмента из теории случайных матриц (~10%). KV-кэш как канал связи: адаптивное распределение бит впервые обыграло наивный квант при равных байтах — там, где теория и предсказывала. Главный вывод для практики: задержка сплита — это архитектура кэша (×9…×70), а не сеть (≤9%). Part III (11.12.2026): явный провод экспертных ID для MoE-сплита — 273 байта/токен на весь 26-слойный MoE-стек DeepSeek-V2-Lite, ×15 против одной fp16-активации границы и ×390 против всего fp16-стека (исправлено 12.12.2026); предсказать маршруты нельзя (покрытие 1.9%), но при такой цене провода это и не нужно. Замер прямо на MLA-кэше той же модели: 13.5% направлений латента выше шума Марченко–Пастура и ×6.3 спектрального запаса против хранимого fp16 — MLA сжала размерность, но не выбелила спектр; доля структурированных направлений у GQA и MLA совпадает (~14%), то есть анизотропия — свойство сигнала, а не архитектуры. Суд той же ночью (T13, предрег 19:05, identity −0.0000%): все 27 MLA-латентов под кодеком — **половина int8-бюджета (×4 против fp16) стоит +0.502% PPL — вердикт LIVE, наивный квант при тех же байтах +1.304%: аллокатор в 2.6 раза лучше**. CUDA-энкодер — ×16–24 быстрее CPU-прототипа (0.4 мс на 1k токенов/слой, RTX 3060). Живой rANS поверх int8 дал ×1.11 (roundtrip проверен) — честное понижение энтропийного кодирования из «резерва» во «вторичный множитель»: продукт делает спектральная геометрия. На плотном проводе тот же rANS дал ×1.72 — в паре с int8 это ×3.4 по кабелю (t17): кэш почти нежимой, провод живёт, и мы это различаем. Диагностический шаг замерен секундомером: 3,3 с на ноутбучном CPU. 8k-вердикт (t15: аллокатор −0.003% при 87% int8-байт, наивный +0.011%) повторён на второй машине — spine 7.3724 совпал до четвёртого знака: возражение «одна площадка» закрыто. Реализация провода экспертных ID проприетарна — лицензирование по запросу. Приоритет зафиксирован депозитами на Zenodo.
