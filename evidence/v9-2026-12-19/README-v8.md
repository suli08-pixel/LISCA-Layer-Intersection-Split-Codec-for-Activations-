# README-v8 — evidence package for the v8 record (19.12.2026 evening)

Contents (machine-readable results and run logs for tests named in the paper):

- **t7b32k_results.json — CORRECTED in v8.** `speedup_x` now means `prefill_s / kv_step_s`
  (full-recompute new-token latency ÷ warm-KV decode-step latency): ×28.74 at L=8192, ×36.64 at L=32768,
  matching the record text (×28.7 / ×36.6). The JSON published with v7 printed `speedup_x` as
  `ref_tok_s / kv_step_s` (0.004 / 0.001) — a mixed metric caught by external review. All raw timings
  (`prefill_s`, `kv_step_s`, `ref_tok_s`, `peak_rss_gb`) are byte-identical to the v7 file.
- **t49_results.json + t49_console.log — NEW (T49).** Adjudication of the reviewer-predicted
  attention-sink hypothesis at the Qwen2.5-7B value cache (pre-registration commit 402f8c7,
  19.12.2026 17:52 MSK, before any verdict digit). Verdict: REFUTED as the cause of the
  allocation-side loss (+24.526% plain equal-budget vs +23.511% with fp16 sink arc S=4);
  reproduction gates in `rows`: spine 9.086388 (gate |Δ|≤0.002), T36b anchors within 0.001 pp.
  The `nv_*` rows carry the companion finding: the same arc reduces the naive-baseline damage
  from +3.590% to +0.588% at equal budget.
- t40_results.json / t40-run.log, t41_results.json / t41-run.log, t41b_results.json / t41b-run.log —
  adversarial clipping audit (T40/T41/T41b).
- t42_profile.json / t42-run.log — decode-step profile (94.8% kv_b_proj).
- t28_v4_*.json — DeepSeek-V4.1-Flash canonical spectra, index/value split, water-filling bench (T45/T46).
- t28q3_final_AB.json + T28V4Q3-AB-VERDICT-2026-12-19.md + dump-sha256.txt — paired weight-quantization
  A/B (T47; IQ2 dump dbfc2269…, Q3 dump 5e5a8091…, both 139 125 790 B).
- T7W1-VERDICT-2026-12-19.md + t7_w1_results.json + head.log — support-matched w1 refit (T7-w1).
- canon_ab.py — reconstructed canonical trim-5% σ² estimator, byte-verified against the T45 numbers.

Not included (available under NDA): superseded first-pass logs of the T36/T41 errata, spectra tensor
dumps, harness sources, T49 harness script.
