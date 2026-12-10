# EXP-BZ-DIAG (Phase 56) 零训练分组与机制诊断报告

**实验日期**：2026-12-10  
**执行方式**：本机 CPU 零训练诊断（基于 Phase 55 全部 `375/375` `METRICS.npz` + `eth_ucy_raw_labels.zip` 原始标注重建，耗时约 15 秒）  
**冒烟测试**：`test_diag_smoke.py` **6/6 `ALL_PASS`**  
**操纵检查**：`MC1_window_keys_equal = True`、`MC2_max_abs_diff = 0.0`、`MC3_group_agreement = 1.0`（5/5 折完全一致）、`MC4_hotel_table_maxabs = 0.0`、`MC5_univ_rec_maxabs = 0.0`

---

## 一、Q1–Q6 诊断结果总览（OBSERVATION）

| 问题 | 判据结果 | 核心实测证据 |
| :--- | :--- | :--- |
| **Q1（噪声代价落点）** | **`L1 = True`**（`univ`, `zara02`） | `univ` 低速组 `-5.28%` (`est-`, `students001 -6.48%` / `students003 -3.15%`) vs 移动组 `+0.08%` (`none`)；`zara02` 低速组 `-17.81%` vs 移动组 `+0.64%` |
| **Q2（先验在各组得失）** | **`P2 = True`, `DR3 = True`** | `B4` (`C3phi_inc vs C1_inc`)：`univ` 低速 `+7.82%` (`est+`, `z=+8.33`)、移动 `+1.69%` (`est+`, `z=+2.21`)；`zara02` 低速 `+24.76%` (`est+`)；**`hotel` 低速 `-37.24%` (`est-`)** |
| **Q3（外推可靠性翻转）** | **`P3_flip = False`**（3/6 格翻转） | `univ/static` (`+19.9% / -4.2%`)、`univ/slow` (`+5.7% / -0.7%`)、`zara02/static` (`+28.3% / -25.1%`) 翻转；`univ/moving`、`zara02/slow`、`zara02/moving` 未翻转（`< 75%` 门槛） |
| **Q4（门控 AUC vs 简单特征）** | **仅 1 格满足 O8 条件**（`< 2` 门槛） | `hotel/low` (`0.833` vs `0.839`)、`zara01/moving` (`0.676` vs `0.736`)、`zara02/moving` (`0.714` vs `0.746`) 门控已接近简单特征；仅 `zara02/low` (`0.215` vs `0.789`) 存在落差；`univ` 上简单特征自身仅 `0.571–0.644` |
| **Q5（成分 A 短板落点）** | **晚期发散、集中于 `fast`** | `univ` `C1_inc vs A0`：`early_ADE -0.24% -> mid_ADE -2.06% -> late_ADE -3.82% -> minFDE -4.57%` (`onset_type = False`)；集中度比 `fast = 1.70x`、`crowded = 1.04x`、`hard = 0.40x`；`spread_ratio = 1.072` |
| **Q6（速度死区路由代理）** | **5/5 条路由 `route_ok = False`** | 全部 5 条 `R[低速无先验 | 移动有先验]` 在 `Macro4` 均劣于较优单臂（`-0.01% ~ -0.87%`），最差折亏损 `-3.06% ~ -8.57%` |

---

## 二、预注册决策规则输出

- **`recommendation_rule_output`**：**`O7_conditioning_or_keep`**
- **否决 O2（速度死区先验）**：`hotel` 与 `univ/zara02` 低速组先验效应完全反向（`-37.2%` vs `+7.8% / +24.8%`），全部 5 条路由代理均未过门槛。
- **暂缓 O8（门控监督）**：`P3_flip = False` 且仅 1 格满足简单特征可分但门控弱的条件（`< 2`）。
- **O7 指向**：无先验贝塞尔 `C1_inc` 在 `univ` 的短板（成分 A）并非起始段问题，也非转向 `hard` 子集，而是集中在 **`fast` 子集晚期（`late_ADE / minFDE`）**。
