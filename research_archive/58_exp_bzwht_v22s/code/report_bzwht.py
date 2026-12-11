"""Print full EXP-BZ-WHT summary and generate MarkText-safe outputs/README.md."""
from __future__ import annotations

import json
from pathlib import Path


def main() -> None:
    out = Path(r"c:\Users\linke\Documents\New project\qoder_work\EXP_BZWHT_20261211\outputs")
    s = json.loads((out / "BZWHT_SUMMARY.json").read_text(encoding="utf-8"))

    print("=== ARM TABLE (5-seed mean, seeds 47..51, Colab L4) ===")
    for r in s["arm_table"]:
        print(
            f"{r['arm']:11s} | eth={r['eth_fde_mean']:.4f} hot={r['hotel_fde_mean']:.4f} "
            f"uni={r['univ_fde_mean']:.4f} z1={r['zara01_fde_mean']:.4f} z2={r['zara02_fde_mean']:.4f} | "
            f"M4_fde={r['macro4_fde']:.4f} M5_fde={r['macro5_fde']:.4f} | "
            f"M4_ade={r['macro4_ade']:.4f} M5_ade={r['macro5_ade']:.4f} | "
            f"Jcov={r['macro5_jcov']*100:.2f}% jerk={r['macro5_jerk_p95']:.3f} v2b40={r['ep40_v2b_macro5']:.4f}"
        )

    print("\n=== MC CHECKS ===")
    mc = s["mc"]
    print("mc_all_pass:", mc["mc_all_pass"])
    print("MC-W1:", mc["MC-W1"])
    print("MC-W3:", mc["MC-W3"])
    print("MC-W4:", mc["MC-W4"])
    print("MC-W5:", mc["MC-W5"])
    print("MC-REPRO:", {k: round(v["macro4_absdiff_pct"], 3) for k, v in mc["MC-REPRO"].items()})

    print("\n=== HYPOTHESES ===")
    for k in ["H_W1", "H_W2", "H_W2_aniso", "H_W3", "H_W3_swht"]:
        h = s[k]
        if not h:
            continue
        fs = ", ".join(f"{f}:{h['folds'][f][0]:+.2f}%(z={h['folds'][f][1]:+.2f})" for f in ("eth", "hotel", "univ", "zara01", "zara02"))
        ci = [round(x, 2) for x in h.get("macro4_ci", [0, 0])]
        print(
            f"{k:10s} ({h['a']} vs {h['b']}): {h['verdict']:12s} | M4={h['macro4']:+.2f}% CI={ci} "
            f"z={h['macro4_z']:+.2f} paired={h['paired_pos_seeds_macro4']}/5 | M5={h['macro5']:+.2f}% | {fs}"
        )

    print("\n=== H_W1_opt (C1_wht vs C1_inc) ===")
    o1 = s["H_W1_opt"]
    print(
        f"ep40_v2b: OPT_BETTER={o1['ep40_v2b']['OPT_BETTER']} M5={o1['ep40_v2b']['macro5_gain_pct']:+.2f}% "
        f"z={o1['ep40_v2b']['macro5_z']:+.2f} n>=1%={o1['ep40_v2b']['n_folds_ge_1pct']}/5 | "
        f"FASTER={o1['convergence']['FASTER']} ({o1['convergence']['n_primary_earlier_ge_5ep']}/4)"
    )
    for f, v in o1["ep40_v2b"]["folds"].items():
        print(f"  {f:6s}: wht={v['a']:.4f} inc={v['b']:.4f} gain={v['gain_pct']:+.2f}% z={v['z']:+.2f} conv_ep={o1['convergence']['folds'][f]['first_epoch_le_ctrl40']}")
    st = o1["stability"]
    print(f"stability: STABLER={st['STABLER']} sd_a={st['sd_a']:.5f} sd_b={st['sd_b']:.5f} ratio={st['sd_ratio']:.3f} CI={[round(x, 3) for x in st['sd_ratio_ci']]}")

    print("\n=== H_W3_opt (F_wht vs F0) ===")
    o3 = s["H_W3_opt"]
    st3 = o3["stability"]
    print(
        f"ep40_v2b: OPT_BETTER={o3['ep40_v2b']['OPT_BETTER']} M5={o3['ep40_v2b']['macro5_gain_pct']:+.2f}% "
        f"z={o3['ep40_v2b']['macro5_z']:+.2f} n>=1%={o3['ep40_v2b']['n_folds_ge_1pct']}/5 | "
        f"FASTER={o3['convergence']['FASTER']} | STABLER={st3['STABLER']} ratio={st3['sd_ratio']:.3f}"
    )

    print("\n=== H_W4 (Spearman) ===")
    print("spearman_rho:", round(s["H_W4"]["spearman_rho"], 4), s["H_W4"]["folds"])

    print("\n=== H_W5 (Best Bezier vs A0_N2) ===")
    h5 = s["H_W5"]["vs_A0_N2"]
    ci5 = [round(x, 2) for x in h5.get("macro4_ci", [0, 0])]
    print(
        f"best_bezier={s['H_W5']['best_bezier']} vs A0_N2: M4={h5['macro4']:+.2f}% CI={ci5} "
        f"z={h5['macro4_z']:+.2f} | M5={h5['macro5']:+.2f}% z={h5['macro5_z']:+.2f} | "
        f"ADE_M4={h5['minADE_macro4'][0]:+.2f}%(z={h5['minADE_macro4'][1]:+.2f}) "
        f"ADE_M5={h5['minADE_macro5'][0]:+.2f}%(z={h5['minADE_macro5'][1]:+.2f})"
    )

    # Also write MarkText-safe README.md
    md = [
        "# EXP-BZ-WHT（Phase 58）：增量控制点的全局白化与按速度缩放 — 实测结果报告",
        "",
        "- **执行后端**：单一后端 `colab_l4`（NVIDIA L4，4 并发），Stage T1（6 臂 × 5 折 × 5 种子 = 150 runs）+ 触发 Stage T2（2 臂 × 5 折 × 5 种子 = 50 runs），合计 **200/200 PASS**（0 失败），种子 `47..51`。",
        f"- **操纵检验**：`mc_all_pass = {mc['mc_all_pass']}`（`MC-W1` 最大初始 RMS 相对差 `{max(v['max_rel_diff'] for v in mc['MC-W1']['pairs'].values()):.2e}`，`MC-W3` 参数量全等，`MC-W4` `C1_wht` 实现条件数均值 `{mc['MC-W4']['arms']['C1_wht']['mean']:.3f}` / 最大 `{mc['MC-W4']['arms']['C1_wht']['max']:.3f}` <= 1.5，`F_wht` `{mc['MC-W4']['arms']['F_wht']['mean']:.3f}` < `F0` `{mc['MC-W4']['arms']['F0']['mean']:.3f}`，`MC-W5` Stage 0 `OK`）。",
        "",
        "## 1. 全 8 臂五折均值表（5 种子 `47..51`）",
        "",
        "| 臂 | eth | hotel | univ | zara01 | zara02 | Macro4 FDE | Macro5 FDE | Macro4 ADE | Macro5 ADE | Macro5 J_cov | jerk_p95 | ep40 v2b |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in s["arm_table"]:
        md.append(
            f"| `{r['arm']}` | {r['eth_fde_mean']:.4f} | {r['hotel_fde_mean']:.4f} | {r['univ_fde_mean']:.4f} | "
            f"{r['zara01_fde_mean']:.4f} | {r['zara02_fde_mean']:.4f} | **{r['macro4_fde']:.4f}** | **{r['macro5_fde']:.4f}** | "
            f"{r['macro4_ade']:.4f} | {r['macro5_ade']:.4f} | {r['macro5_jcov']*100:.2f}% | {r['macro5_jerk_p95']:.3f} | {r['ep40_v2b_macro5']:.4f} |"
        )
    md += [
        "",
        "## 2. 预注册假设判定",
        "",
        "| 判据 | 比较 | 判定 | Macro4 gain% (95% CI, z) | 成对种子 | Macro5 gain% |",
        "| --- | --- | --- | --- | :---: | ---: |",
    ]
    for k in ["H_W1", "H_W2", "H_W2_aniso", "H_W3", "H_W3_swht"]:
        h = s[k]
        if not h:
            continue
        ci = h.get("macro4_ci", [0, 0])
        md.append(
            f"| `{k}` | `{h['a']}` vs `{h['b']}` | **{h['verdict']}** | "
            f"{h['macro4']:+.2f}% [{ci[0]:+.2f}%, {ci[1]:+.2f}%], z={h['macro4_z']:+.2f} | "
            f"{h['paired_pos_seeds_macro4']}/5 | {h['macro5']:+.2f}% |"
        )
    md += [
        "",
        "## 3. 优化指标（`H-W1-opt`：`C1_wht` vs `C1_inc`）",
        "",
        f"- **训练终值（ep40 `v2b`）**：`OPT_BETTER = {o1['ep40_v2b']['OPT_BETTER']}`（Macro5 `{o1['ep40_v2b']['macro5_gain_pct']:+.2f}%`，`z = {o1['ep40_v2b']['macro5_z']:+.2f}`，`>=1%` 折数 `{o1['ep40_v2b']['n_folds_ge_1pct']}/5`）。",
        f"- **收敛速度**：`FASTER = {o1['convergence']['FASTER']}`（主折提前 `>=5` 轮折数 `{o1['convergence']['n_primary_earlier_ge_5ep']}/4`）。",
        f"- **跨种子稳定**：`STABLER = {st['STABLER']}`（Macro4 minFDE 种子标准差 `{st['sd_a']:.5f}` vs `{st['sd_b']:.5f}`，比值 `{st['sd_ratio']:.3f}`，bootstrap 95% CI `[{st['sd_ratio_ci'][0]:.3f}, {st['sd_ratio_ci'][1]:.3f}]`）。",
        "",
        "## 4. 论文主表对比（`H-W5`：同后端 `colab_l4`）",
        "",
        f"- 最优贝塞尔臂 **`{s['H_W5']['best_bezier']}`** vs `A0_N2`：Macro4 minFDE `{h5['macro4']:+.2f}%` CI `[{ci5[0]:+.2f}%, {ci5[1]:+.2f}%]` (`z={h5['macro4_z']:+.2f}`)，Macro5 minFDE `{h5['macro5']:+.2f}%` (`z={h5['macro5_z']:+.2f}`)，Macro5 minADE `{h5['minADE_macro5'][0]:+.2f}%` (`z={h5['minADE_macro5'][1]:+.2f}`)。",
    ]
    (out / "README.md").write_text("\n".join(md) + "\n", encoding="utf-8", newline="\n")
    print("\nWROTE", out / "README.md")


if __name__ == "__main__":
    main()
