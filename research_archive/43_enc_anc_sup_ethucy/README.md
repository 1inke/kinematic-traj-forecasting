# Phase 43: GT Future-Encounter Anchor Supervision (`EXP-ANC-SUP` / `ENC-ANC-SUP-ETHUCY`)

## 1. Study Scope & Precheck (`PC1`–`PC3`) Integrity

- **Full local RTX 5070 execution**: **26 / 26 `PASS`**, 0 NaN/Inf, SHA-256 verified (`elapsed_sec=5926.7s`).
- **`PC1` dense kNN-16 recall gap (`>=3%` threshold, `r_lab=1.0 m`, `m_cap=16`)**: `univ/test` missed `6.10%` (`3618/59294` positive pairs across `23762` dense targets); `zara01/val[students]` missed `3.54%` (`148/4176` across `2266` dense targets) -> **`PRECHECK_PASS=true`**.
- **`PC2` positive supervision density (`>=10%` threshold)**: `univ/train` `72.05%` (`7114/9874`), `zara01/train` `84.31%` (`24092/28577`).
- **`PC3` unlabeled non-target agent fraction**: `univ/train 36.65%`, `univ/test 27.01%`, `zara01/train 29.58%`, `zara01/val[students] 31.72%`.
- **Manipulation checks `MC2–MC4`**: `A0` / `A2` / `A3` share identical `110,100` parameters (`MC2_identical=true`), exact `0.0` `ep1_step0_traj` across all 3 seeds in both `S-U` and `S-Z` (`MC3`), and `16.00` dense candidate pool size (`MC4`).

## 2. `S-U` (`univ/test`: 24,334 overall / 23,762 dense windows across 714 tracks, top-10 share 9.49%)

| Alias | Arm | ov minADE | ov minFDE | ov J_cov | ov Top1_FDE | dn minADE | dn minFDE | dn J_cov | E1 | E2b (Stage-1) | E2c (Stage-1) | MC5 (<=2m) | MC1 disp |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A0 | `M1_v22s_fixanc_M16` | 0.2192 | 0.3821 | 50.47% | 1.2512 | 0.2178 | 0.3795 | 50.76% | 96.55% | 22.26% | 95.33% | 99.74% | 0.000m |
| A2 | `M1_v22s_L1_p09` | 0.2198 | 0.3826 | 50.71% | 1.2826 | 0.2184 | 0.3796 | 51.04% | 83.77% | 31.58% | 83.18% | 87.26% | 4.650m |
| A3 | `M1_v22s_gtanc_p09` | 0.2201 | 0.3838 | 50.69% | 1.2985 | 0.2188 | 0.3812 | 51.02% | 96.40% | 30.21% | 95.91% | 98.88% | 1.948m |
| R1 | `M1_v22s_knn_M16` | 0.2199 | 0.3822 | 49.53% | 1.2460 | 0.2187 | 0.3801 | 49.85% | 95.40% | 18.39% | 93.56% | 99.98% | 0.000m |
| R2 | `full_tsa_L1` | 0.2185 | 0.3775 | 50.25% | 1.2194 | 0.2172 | 0.3750 | 50.52% | 100.00% | 100.00% | 100.00% | 100.00% | 0.000m |

## 3. `S-Z` (`zara01`: `val_students_dense` 2,266 dense windows / 115 tracks, top-10 share 30.14%; `crowds_zara01` test 2,356 windows)

| Alias | Arm | val dn minADE | val dn minFDE | val dn J_cov | E1 | E2b | E2c | MC5 (<=2m) | MC1 disp | test minADE | test minFDE | test J_cov |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A0 | `M1_v22s_fixanc_M16` | 0.2088 | 0.3624 | 53.49% | 98.28% | 36.65% | 97.34% | 99.99% | 0.000m | 0.1945 | 0.3374 | 61.15% |
| A2 | `M1_v22s_L1_p09` | 0.2081 | 0.3577 | 54.13% | 86.62% | 47.18% | 85.59% | 89.80% | 4.429m | 0.1953 | 0.3412 | 60.74% |
| A3 | `M1_v22s_gtanc_p09` | 0.2091 | 0.3623 | 53.56% | 98.70% | 43.79% | 98.32% | 99.90% | 1.595m | 0.1945 | 0.3380 | 61.22% |

## 4. Paired Track-Clustered Bootstrap (2,000 Draws) & Pre-Registered §6 Verdict

- **Hypothesis test `A3` vs `A0` (`S-U`)**: Supervision meaningfully shifts dynamic anchors (`MC1 = 1.948m > 0.3m` PASS) and raises `E2b` recall (`+7.95 pp CI[+7.36, +8.56]`) and `E2c` recall (`+0.58 pp CI[+0.24, +0.93]`, stage-2 `+1.71 pp`), while preserving `MC5` near-field recall (`-0.85 pp >= -2.0 pp` PASS). However, `E2c` Stage-1 recall gain (`+0.58 pp`) misses the pre-registered `+1.0 pp` threshold (recording split: `students003 +1.26 pp` vs `students001 +0.14 pp`), and forecasting accuracy fails to improve (`dnADE {a3_a0['dense_minADE']['gain_pct']:+.2f}% CI[{a3_a0['dense_minADE']['ci95_pct'][0]:+.2f}, {a3_a0['dense_minADE']['ci95_pct'][1]:+.2f}]`, `dnFDE {a3_a0['dense_minFDE']['gain_pct']:+.2f}%`, `dnJ_cov {a3_a0['dense_J_cov_pp']['gain_pct']:+.2f} pp`, `dnTop1_FDE {a3_a0['dense_Top1_FDE']['gain_pct']:+.2f}%`).
- **Anchor stabilization vs free-moving `A2` (`A3` vs `A2` on `S-U`)**: Ground-truth encounter supervision rescues `A2`'s near-field collapse (`E1 +12.64 pp`, `E2c +12.73 pp CI[+11.95, +13.56]`, `MC5 +11.63 pp`), but trails `A2` on `E2b` (`-1.36 pp CI[-2.08, -0.65]`, recording split `students001 -3.79 pp` vs `students003 +2.31 pp`; `E2b_stage2 -0.06 pp`) and leaves trajectory accuracy statistically tied (`dnJ_cov -0.02 pp`).
- **Vs non-anchor kNN-16 baseline (`A3` vs `R1` on `S-U`)**: `E2b +11.83 pp`, `E2c +2.35 pp`, `dnJ_cov +1.17 pp CI[+0.79, +1.53]`, `dnTop1_FDE -4.21%`.
- **`S-Z` (`zara01/val[students]`) replication**: Consistent mechanism — `A3` vs `A0` lifts `E2b +7.14 pp` and `E2c +0.98 pp`, with flat dense `minFDE` (`+0.02%`) and `J_cov` (`+0.07 pp`); `A3` vs `A2` recovers `E2c +12.73 pp` and `MC5 +10.11 pp` while trailing `E2b -3.40 pp`.
- **Pre-registered §6 Verdict**: **`INEFFECTIVE`** (archived as `SUCCESS_SCIENTIFIC_NEGATIVE`: explicit GT future-encounter anchor supervision stabilizes near-field coverage compared to unsupervised dynamic anchors and improves Stage-1 recall over fixed anchors/kNN-16, but yields `<1.0 pp` `E2c` gain over fixed anchors and does not translate candidate-pool recall gains into downstream trajectory accuracy or `J_cov` improvement).

## 5. Reproducibility Verification

```bash
python -I -B tools/reanalyze.py
```
