# Phase 42: Reference-Admitted Top-p Secondary Sparse Encoder (`ENC-REF-TOPP-ETHUCY`)

## 1. Study Scope & Integrity

- **Runs**: **76 / 76 `PASS`**, 0 NaN/Inf across `univ_ref_abl` (`23` runs, `2387.9s`) and `other4_ref_core` (`53` runs, `4839.5s`).
- **Design**: Replaces self-link sink Top-p (`M1_free_ste`) with `mirror_ste + ref_cutoff + logit_prior` (`R_mirror_prior`), plus a 2×2 factorization on `univ` (`A_mirror_ste`, `A_free_prior`), distractor stress tests (`E-R2`), counterfactual causal probes (`E-R3`), density drift (`E-R4`), and threshold sweeps (`E-R5`).

## 2. 5-Fold Equal-Weight Macro Averages (OBSERVATION)

| Arm | `minADE` | `minFDE` | `J_cov` | `Top1_FDE` | `eff_good_clusters` | `mean k*` | `nonsolo_zero` | `ref_cutoff` stop share |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `full_tsa_L1` | 0.2326 | 0.3819 | 55.15% | 1.0877 | 0.9287 | 13.05 | 0.00% | 0.0% |
| `M0_tsa_L1_p09` | 0.2312 | 0.3830 | 55.31% | 1.0907 | 0.9057 | 7.91 | 0.00% | 0.0% |
| `M1_free_ste` | 0.2317 | 0.3807 | 54.73% | 1.0682 | 0.9064 | 6.70 | 0.51% | 0.0% |
| `R_mirror_prior` | 0.2344 | 0.3843 | 56.04% | 1.0944 | 0.8853 | 4.64 | 11.71% | 73.3% |

## 3. Per-Fold Gains & Counterexamples (CRITICAL)

- **Strong sparse gains (`hotel`, `zara01`, `zara02`)**: `R_mirror_prior` vs `M1_free_ste` achieves `J_cov +1.48 pp CI[+0.65, +2.32]` (`hotel`), `+2.83 pp CI[+1.38, +4.35]` (`zara01`), and `+1.85 pp CI[+1.03, +3.07]` (`zara02`, all 3 seeds positive), alongside `minFDE` gains of `+5.51%`, `+6.13%`, and `+6.22%`.
- **Counterexample 1 (`eth` s42 regression)**: On `eth`, `R` seed 42 degrades sharply (`minADE 0.5441` vs `M1 0.4469`, `-21.75%`), pulling 5-fold macro `minADE/minFDE` (`0.2344/0.3843`) slightly worse than `M1_free_ste` (`0.2317/0.3807`) even though `eth J_cov` is `+0.73 pp` higher.
- **Counterexample 2 (`univ` crowded fold)**: `univ` is the sole fold where `R_mirror_prior` (`50.47%`) trails `M1_free_ste` (`50.83%`, `-0.36 pp`, net `-87.3`) and `M0` (`51.24%`, `-0.77 pp`, net `-187.7`), with `eff_good_clusters` dropping `0.8795 -> 0.7776`.
- **Counterexample 3 (Ref-cutoff dominates Top-p / over-pruning)**: Across 5 folds, `ref_cutoff` causes **`73.3%`** of terminations (`top_p` only **`4.4%`**) and raises `nonsolo_zero_nb_rate` to **`11.71%`** (`eth 15.06%`, `hotel 14.28%`, `zara01 14.81%`, `zara02 10.99%`, `univ 3.39%`). On `univ` 2×2 factorization, `A_mirror_ste` (without `logit_prior`) achieves lowest `minADE 0.2176` and `0.02%` `nonsolo_zero`, pinpointing `logit_prior` + hard cutoff as the primary over-pruning driver.
- **Mechanism probes (`E-R2`, `E-R3`, `E-R4`)**: Across all 5 folds, `R_mirror_prior` yields the lowest distractor admission (`mc2 <= 1.0e-6`, `mc3_shift <= 2.1e-7`) and fixes `M1`'s near-random/inverted counterfactual probe alignment (`full_tsa_L1` Spearman `-0.151..-0.029` raised to `auroc_005m 0.543–0.767`, `impact_ratio 1.23x–1.95x`).

## 4. Reproducibility Verification

```bash
python -I -B tools/reanalyze.py
```
