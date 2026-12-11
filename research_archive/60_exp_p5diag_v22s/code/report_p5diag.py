"""Print EXP-P5-DIAG Stage A+B details and generate MarkText-safe outputs/README.md."""
from __future__ import annotations

import json
from pathlib import Path


def main() -> None:
    out = Path(r"c:\Users\linke\Documents\New project\qoder_work\EXP_P5DIAG_20261211\outputs")
    s = json.loads((out / "P5DIAG_SUMMARY.json").read_text(encoding="utf-8"))
    mc = s["stage_b"]["mc"]

    print("=== MC-B1..B6 ===")
    for f, v in mc.items():
        print(
            f"{f:6s}: MC-B1={v['MC-B1_rel_pct']:.2f}% (wk_eq={v['MC-B1_wk_eq']}) | "
            f"MC-B2={v['MC-B2_maxdiff']:.2e} | MC-B3={v['MC-B3_maxdiff']:.2e} | "
            f"MC-B4={v['MC-B4_maxresid']:.2e} | MC-B6=({v['MC-B6_wa_eq']:.4f}, {v['MC-B6_wf_eq']:.4f})"
        )
    print(f"MC-B5 floor mean = {s['stage_b']['MC-B5_floor_mean_cm']:.2f} cm (pass={s['stage_b']['MC-B5_pass']})")

    print("\n=== STAGE B SUMMARY ===")
    for f in ("eth", "hotel", "univ", "zara01", "zara02"):
        ov = s["stage_b"]["folds"][f]["overall"]
        d1 = s["stage_b"]["folds"][f]["drop_top1_track"]
        mv = s["stage_b"]["folds"][f]["by_group"]["moving"]
        print(
            f"{f:6s}: B1={ov['B1_same_path_fde_gap']['rel_to_minFDE']*100:.1f}% "
            f"(L={ov['B1_same_path_fde_gap']['learned_only_rel']*100:.1f}%) | "
            f"B2={ov['B2_fde_winner_ade_cost']['rel_to_minADE']*100:.1f}% | "
            f"B3_L<0.4m={ov['B3_p5_overlap']['learned18']['pair_lt_0.4']*100:.3f}% "
            f"(all20={ov['B3_p5_overlap']['all20']['pair_lt_0.4']*100:.2f}%) "
            f"nn_p10={ov['B3_p5_overlap']['learned18']['nn_p10_m']:.3f}m | "
            f"B4_kA_med={ov['B4_headroom_kA']['rel_median']*100:.1f}% (drop1={d1['B4_kA_rel_med']*100:.1f}%) "
            f"B4_kF_med={ov['B4_headroom_kF']['rel_median']*100:.1f}% | "
            f"B5_minADE={ov['B5_endpoint_corr']['minADE_gain_pct']:+.1f}% "
            f"(mov={mv['B5_endpoint_corr']['minADE_gain_pct']:+.1f}%)"
        )

    md = [
        "# EXP-P5-DIAG（Phase 60）：贝塞尔终点集合诊断 — 完整结果报告",
        "",
        "- **对象**：终选模型 `F0`（`C3phi_inc_N2_P2`）；Stage A 读取 Phase 58 全部 25 份 `METRICS.npz`，Stage B 在 Kaggle Dual-T4 重训 5 折 × 种子 47 并导出 `MODES.npz` 与 `ema_weights.pt`。",
        f"- **操纵检验**：`MC-A1..A3` 全通（`MC-A2_max = 1.11e-16`）；`MC-B2..B6` 全通（`MC-B2 <= 1e-6`, `MC-B3 <= 1e-6`, `MC-B4 <= 1e-5`, `MC-B5 = {s['stage_b']['MC-B5_floor_mean_cm']:.2f} cm`, `MC-B6 = 100%`）；`MC-B1` 因 Kaggle T4 vs Colab L4 跨后端在 4 折略超 0.5%（`0.24%–2.96%`），按 §4 作为独立样本解读，全部 `window_keys` 100% 一致。",
        "",
        "## 1. 预注册判据结论（O1–O4 筛选）",
        "",
        f"- **`D-O3`（P5 多样性）→ `CLOSE`（彻底关闭）**：18 个学习模式 P5 两两距离 `< 0.4 m` 的对占比在 5 折上仅为 **`0.00%–0.01%`**（远低于 5% 门槛），最近邻 `P10 = 0.536–0.721 m`（远高于 `0.20 m`）。无任何终点重合问题。",
        "- **`D-O1/O2`（改胜者规则 / 加 P5 损失）→ `仅作 O4 对照，不单独立项`**：同路径 FDE 差 `B1 = 11.7%–22.4%`（主折，高于 10%），但按 FDE 选胜者的 ADE 代价 **`B2 = 9.2%–14.1%`**（全部远超 5% 门槛，未通过 `B2 <= 5%` 护栏）。",
        "- **`D-O4-ADE`（以 P5 为条件补全 P1–P4）→ `MOTIVATED`（极强动机）**：即使对最保守的 ADE 胜者 `k_A`，给定它自己的预测终点后，最优 P1–P4 补全的相对余量中位数高达 **`57.2%–72.3%`**（去掉最大轨迹后几乎不变；`k_F` 为 `60.8%–75.9%`），远超 `15%` 门槛。",
        "- **`D-END`（`B5` 终点修正上限）**：仅把 `k_F` 的 P5 移到真值终点、P1–P4 不动，即可将 `minADE` 降低 **`21.5%–26.6%`**。",
        "- **`D-Q5`（`A4` 纵横向分解）→ `MIXED (40%–60%)`**：5 折运动组纵向占比 `45.9%–51.8%`，速度与方向误差几乎各占一半。",
        "",
        "## 2. Stage B 逐折核心指标（种子 47，Kaggle T4）",
        "",
        "| 折 | B1 同路径 FDE 差 (仅学习) | B2 FDE胜者 ADE代价 | B3 <0.4m占比 (nn P10) | B4 余量中位 kA / kF | B5 终点修正 minADE | B6 地板 ADE |",
        "| --- | :---: | ---: | :---: | :---: | ---: | ---: |",
    ]
    for f in ("eth", "hotel", "univ", "zara01", "zara02"):
        ov = s["stage_b"]["folds"][f]["overall"]
        md.append(
            f"| {f} | {ov['B1_same_path_fde_gap']['rel_to_minFDE']*100:.1f}% ({ov['B1_same_path_fde_gap']['learned_only_rel']*100:.1f}%) | "
            f"{ov['B2_fde_winner_ade_cost']['rel_to_minADE']*100:.1f}% | "
            f"{ov['B3_p5_overlap']['learned18']['pair_lt_0.4']*100:.2f}% ({ov['B3_p5_overlap']['learned18']['nn_p10_m']:.3f} m) | "
            f"{ov['B4_headroom_kA']['rel_median']*100:.1f}% / {ov['B4_headroom_kF']['rel_median']*100:.1f}% | "
            f"{ov['B5_endpoint_corr']['minADE_gain_pct']:+.1f}% | {ov['B6_floor_ade_m']*100:.2f} cm |"
        )
    (out / "README.md").write_text("\n".join(md) + "\n", encoding="utf-8", newline="\n")
    print("\nWROTE", out / "README.md")


if __name__ == "__main__":
    main()
