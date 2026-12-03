# Phase 41: Decoder Diagnostics C1–C4 (`DEC-DIAG-C1-C4`)

## 1. Study Scope & Integrity

- **Cloud training runs (C1+C3+C4)**: **24 / 24 `PASS`**, 0 NaN/Inf, SHA-256 verified (`elapsed_sec=913.5s`).
- **Local zero-training audit (C2)**: **45 checkpoints** across 5 folds (`max_fidelity_ade_diff=9.87e-08`).

## 2. Core Findings (OBSERVATION)

### C1 — 5-fold Equal-Weight `ART_M1_v2b` vs Phase 40 Route B (`D0..D3`)
- `D0..D3` outperform same-encoder/same-loss `ART_M1_v2b` across all 4 sparse folds (`eth`, `hotel`, `zara01`, `zara02`), lifting `zara02` `D3` by `J_cov +2.84 pp CI[+1.82, +4.34]` and `minFDE +9.06%`; counterexample: on `hotel`, `D3` worsens `hard_minFDE` by `-9.36% CI[-16.37, -4.18]`.
- `univ` is the **sole fold** where Phase 40 `D0..D3` trails `ART_M1_v2b` (`44.74%` vs `46.70%`).

### C2 — Zero-Residual Bypass Audit (`45` Phase 40 `D1/D2/D3` checkpoints)
- Residual magnitude is small (`raw_rms_ratio`: `D1 0.0134`, `D2 0.0123`, `D3 0.0169`), yet zeroing the residual drops 5-fold `J_cov` from `55.39% -> 54.67%` (`D1`), `55.57% -> 55.10%` (`D2`), and `55.44% -> 55.35%` (`D3`).

### C3 — `univ` Mechanism Cross-Test (Decisive Finding)
- `D0_E_only_M1`: `minADE 0.2235 / minFDE 0.3993 / J_cov 44.05%` (still trails Phase 40 `ART_M1_v2b` by `-2.65 pp`).
- `ART_h_pool_M1` (feeding encoder `h_pool` to `ART`): **`minADE 0.2170 / minFDE 0.3805 / J_cov 48.27%`**, beating Phase 40 `ART_M1_v2b` by **`+1.57 pp`** (`CI +1.10..+2.05`) and Phase 40 `D0` by **`+3.92 pp`**.
- **Interpretation**: Dropping encoder pooled features `h_pool`—rather than timeline residual structure—accounts for Route B's `univ` deficit.

### C4 — `zara02` Subsampling to `9,919` Targets (Matching `univ` Scale)
- `sub9900_D0_vs_sub9900_ART`: `J_cov` gain shrinks from full `+1.67 pp` to `-0.61 pp` (`CI -1.41..+0.14`, all 3 seeds negative), showing `D0` depends more heavily on training sample volume.

## 3. Reproducibility Verification

```bash
python -I -B tools/reanalyze.py
```
