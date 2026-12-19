# README-v9 — what this package adds over evidence-v8

evidence-v9.zip = the full published evidence set of the v8.0 record (see
README-v8.md inside; contents byte-identical) **plus the disclosure artifacts of
the v9.0 full-method edition**:

- `method_ref_v9.py` — reference implementation of the three constructions
  disclosed in §1.1 of the paper (S1 spectral-floor normalization/pricing/
  stabilization, S2 distortion-point calibration, S3 allocation rule with the
  headroom factor 12). NumPy only; no proprietary constant outside the
  disclosed formulas.
- Self-test (runs in seconds on any CPU): `python3 method_ref_v9.py`
  verifies three closure identities on synthetic anisotropic Gaussians:
  (b) zeta–half-logdet identity, rel. error 9.15e-08;
  (c) Marchenko–Pastur closure, top bulk level / analytic edge = 0.980,
      excess information of a structureless channel −0.076 (≈0);
  (a) codec rate identity, predicted 3084 vs realized 3076 bits/token
      (0.26% deficit, concentrated in r<1 directions and amax tails).
  Reference run: 19.12.2026, HP Z6 (Linux, NumPy).

Reproducing the deposited PPL spines (9.0864 / 10.3935 / 16.1747) additionally
requires the calibration captures and model weights used by the T13/T36/T49
harnesses; those remain available to reviewers and companies under NDA.

The remaining proprietary scope of the v9 record is the engineering layer only:
production kernels, per-model basis maps, and the served product (§1.1, §8).
