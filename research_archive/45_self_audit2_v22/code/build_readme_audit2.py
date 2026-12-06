"""Generate MarkText-compatible EXP-SELF-AUDIT-2 README.md programmatically from A0..A4 JSON outputs."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

OUT_ROOT = Path(__file__).resolve().parents[1] / "results"
FOLDS = ("eth", "hotel", "univ", "zara01", "zara02")
P42_ARMS = ("full_tsa_L1", "M0_tsa_L1_p09", "M1_free_ste", "R_mirror_prior")
A4_ARMS = ("full_tsa_L1", "M1_free_ste", "R_mirror_prior")


def _fmt_delta(st: dict[str, Any]) -> str:
    if not st or st.get("windows", 0) == 0:
        return "— (0 窗)"
    d = st["delta"]
    lo, hi = st["ci95_delta"]
    sv = st["sv_pct"]
    return f"{d:+.4f} m [{lo:+.4f}, {hi:+.4f}] ({sv:+.1f}%)"


def _fmt_rf(st: dict[str, Any]) -> str:
    if not st or st.get("windows", 0) == 0 or not math.isfinite(st.get("rf", float("nan"))):
        return "—"
    rf = st["rf"]
    lo, hi = st["ci95_rf"]
    if not (math.isfinite(lo) and math.isfinite(hi)):
        return f"{rf:+.3f} [nan, nan]"
    return f"{rf:+.3f} [{lo:+.3f}, {hi:+.3f}]"


def build_readme() -> str:
    a0 = json.loads((OUT_ROOT / "A0_ALIGN_MC.json").read_text(encoding="utf-8"))
    a1 = json.loads((OUT_ROOT / "A1_THREAT_STRATA.json").read_text(encoding="utf-8"))
    a2 = json.loads((OUT_ROOT / "A2_SUBGROUP_POWER.json").read_text(encoding="utf-8"))
    a3 = json.loads((OUT_ROOT / "A3_GATE_BOUNDS.json").read_text(encoding="utf-8"))
    a4 = json.loads((OUT_ROOT / "A4_SAME_PLACE.json").read_text(encoding="utf-8"))

    lines: list[str] = [
        "# EXP-SELF-AUDIT-2：交互依赖异质性的四项追加分析",
        "",
        "## 0. 执行摘要与预注册总判定",
        "",
        "| 分析 | 核心问题 | 预注册总判定 | 一句话结论 |",
        "|---|---|---|---|",
    ]

    # Pre-check summary strings dynamically
    a1_verdicts = {a1["macro_primary_hard_no_i2a"][arm]["macro_5fold_with_eth"]["verdict"] for arm in P42_ARMS}
    a3_verdicts = {a3["p42"][arm]["summary"]["verdict_R1"] for arm in P42_ARMS} | {a3["p42"][arm]["summary"]["verdict_R2"] for arm in P42_ARMS}
    rel_folds = a4["reliable_folds_mc_i3_2_ge80_and_mc7"]

    ft_m5 = a1["macro_primary_hard_no_i2a"]["full_tsa_L1"]["macro_5fold_with_eth"]
    ft_a3 = a3["p42"]["full_tsa_L1"]
    ft_a4_rel = a4["macro"]["full_tsa_L1"]["reliable_folds_only"]
    a0_su_rf = a4["p43_S_U_A0"]["primary_hard_yes_RF"]

    lines += [
        (
            f"| **A1** | I2 让 `hard_no` 直行样本变差，是被无关者带偏 (a) 还是回应假威胁 (b)？ | "
            f"`{', '.join(sorted(a1_verdicts))}`（全 4 组全 5 折一致） | "
            f"低威胁箱误差反而更大（`full_tsa_L1` 5 折 L 箱 `{ft_m5['bins_I2a']['L']['delta']:+.4f} m` vs H 箱 `{ft_m5['bins_I2a']['H']['delta']:+.4f} m`，同箱 `I1` 仅 `{ft_m5['bins_I1']['L']['delta']:+.4f} m`），强支持 **(a) 被不构成威胁的陌生人带偏** |"
        ),
        (
            "| **A2** | 子组结论在轨迹样本量上是否站得住？ | 按 20 条轨迹门槛分化 | "
            "`eth`/`hotel` 的逼近与转向交集样本不足（2–15 条轨迹）；但 `univ`、`zara02`、`zara01`（非交集）及**剔除 `eth` 后的四折宏平均**轨迹数充足且方向一致 |"
        ),
        (
            f"| **A3** | 只用观测信息决定样本级开关门最多能拿回多少收益？ | `{', '.join(sorted(a3_verdicts))}`（全 4 组一致） | "
            f"虽逐窗神谕 `G0` 有 `{ft_a3['macro']['G0']['minFDE']['sv_pct']:+.2f}%`、子组神谕 `G1` 有 `{ft_a3['macro']['G1']['minFDE']['sv_pct']:+.2f}%`，但留一折观测门 `G2_R1/R2` 反劣 `{ft_a3['macro']['G2_R1']['minFDE']['sv_pct']:+.2f}%` / `{ft_a3['macro']['G2_R2']['minFDE']['sv_pct']:+.2f}%`，逻辑回归 AUROC 仅 `{ft_a3['summary']['auroc_macro_weighted']:.3f}`（与 CSRS1 `0.63–0.64` 一致） |"
        ),
        (
            f"| **A4** | 转向样本收益来自实时交互 (i) 还是借路 (ii)？ | 可靠 3 折（`{', '.join(rel_folds)}`）宏平均 `full_tsa_L1` 为 `{ft_a4_rel['verdict_hard_yes']}` | "
            f"`full_tsa_L1` 在可靠 3 折 `hard_yes` 保留比例 `RF = {ft_a4_rel['hard_yes_RF']['rf']:+.3f}`（分折显著撕裂；`univ` 与 `zara02` 因 `MC-I3-2 < 80%` 及 `zara02 MC-I3-7` 失效不可靠，`p43 A0` 在 `univ` `RF = {a0_su_rf['rf']:+.3f}` 供参考） |"
        ),
        "",
        "---",
        "",
        "## 1. A0：对齐与操纵检查总表（`MC0`、`MC-A1-1..3`）",
        "",
        f"- **MC-A1-3（CPA 解析校验）**：`pass = {a0['MC_A1_3_cpa_analytic']['pass']}`，迎面相向与斜向对交解析最大误差 = `{a0['MC_A1_3_cpa_analytic']['max_abs_err']:.2e} m`（门槛 `< 1e-6`）。",
        "",
        "| 折 | 窗口数 | `MC0` 窗口与标志对齐 | `MC-A1-1` 冲突标记 | `MC-A1-2` 复现 `SPLIT_MC5_MC8` 最大相对差 |",
        "|---|---:|:---:|:---:|---:|",
    ]
    for f in FOLDS:
        fv = a0["folds"][f]
        lines.append(
            f"| `{f}` | {fv['MC0_alignment']['windows']} | `{fv['MC0_alignment']['pass']}` | `{fv['MC_A1_1_conflict_match']['pass']}` | `{fv['MC_A1_2_split_mc5_mc8']['max_rel_diff']:.2e}` |"
        )

    lines += [
        "",
        "---",
        "",
        "## 2. A1：按换入邻居威胁度分层的 `I2` 损失（主分析：`hard_no`、`I2a`、`v_last`）",
        "",
        "计算公式见统一规范：",
        "",
        "$$",
        "d_{\\mathrm{cpa}} = \\min_{k \\in \\{1,\\dots,12\\}} \\lVert (p_i + k \\Delta t \\, v_i) - (p_j + k \\Delta t \\, v_j) \\rVert_2, \\quad \\tau = \\min_j d_{\\mathrm{cpa}, j}",
        "$$",
        "",
        "分箱：高威胁 `H`（`<= 1.0 m`）、中威胁 `M`（`1.0..2.5 m`）、低威胁 `L`（`> 2.5 m`）。",
        "",
        "### 2.1 五折与四折（不含 `eth`）宏平均及分折明细",
        "",
        "| 组别 | 范围 | H 箱 `I2a` 损失 | M 箱 `I2a` 损失 | L 箱 `I2a` 损失 | L 箱 `I1` 对照 | 预注册判定 |",
        "|---|---|---|---|---|---|---|",
    ]
    for arm in P42_ARMS:
        for lbl, key in (("5 折宏平均", "macro_5fold_with_eth"), ("4 折不含 eth", "macro_4fold_no_eth")):
            m = a1["macro_primary_hard_no_i2a"][arm][key]
            lines.append(
                f"| `{arm}` | {lbl} | {_fmt_delta(m['bins_I2a']['H'])} | {_fmt_delta(m['bins_I2a']['M'])} | "
                f"{_fmt_delta(m['bins_I2a']['L'])} | {_fmt_delta(m['bins_I1']['L'])} | **`{m['verdict']}`** |"
            )

    lines += [
        "",
        "`full_tsa_L1` 逐折明细（`I2a`, `hard_no`, `v_last`）：",
        "",
        "| 折 | H 箱 (w/tr) | H 箱 `Delta_I2a` | L 箱 (w/tr) | L 箱 `Delta_I2a` | L 箱 `Delta_I1` | 供体真实未来重分箱判定 | 判定 |",
        "|---|---|---|---:|---|---|---|",
    ]
    # Wait: fix column count (8 columns)
    lines.pop()
    lines.append("| 折 | H 箱 (w/tr) | H 箱损失 | L 箱 (w/tr) | L 箱损失 | L 箱 `I1` 对照 | 真实未来重分箱判定 | 判定 |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for f in FOLDS:
        r = a1["p42"]["full_tsa_L1"][f]["by_mode"]["I2a_v_last"]["hard_no"]
        gt = a1["p42"]["full_tsa_L1"][f]["donor_true_future_check"]["I2a_hard_no_gtfut_hybrid"]
        bh, bl, bi1 = r["bins_I2"]["H"], r["bins_I2"]["L"], r["bins_I1"]["L"]
        lines.append(
            f"| `{f}` | {bh['windows']}/{bh['tracks']} | {_fmt_delta(bh)} | {bl['windows']}/{bl['tracks']} | "
            f"{_fmt_delta(bl)} | {_fmt_delta(bi1)} | `{gt['verdict']}` | **`{r['verdict']}`** |"
        )

    lines += [
        "",
        "### 2.2 机制核查：`v_rob3`、`I2b`、`hard_yes` 威胁消失格子、`d0` 分层与密度混淆排查",
        "",
        "| 折 (`full_tsa_L1`) | `v_rob3` 判定 (`L` 损失) | `I2b` 判定 (`L` 损失) | `hard_yes` 威胁消失 `H->M/L` (`I2a`) | `L` 箱低密度 / 高密度 (`I2a`) | `hard_no d0_min >= 1m` vs `< 1m` (`I2a`) |",
        "|---|---|---|---|---|---|",
    ]
    for f in FOLDS:
        d = a1["p42"]["full_tsa_L1"][f]
        vr = d["by_mode"]["I2a_v_rob3"]["hard_no"]
        ib = d["by_mode"]["I2b_v_last"]["hard_no"]
        trm = d["crosstab_i2a"]["hard_yes"]["summary_3"]["threat_removed"]["I2a"]
        dn = d["density_confound_i2a_hard_no"]["bins"]["L"]
        d0s = d["d0_strat_i2a_hard_no"]
        lines.append(
            f"| `{f}` | `{vr['verdict']}` ({vr['bins_I2']['L']['delta']:+.4f} m) | `{ib['verdict']}` ({ib['bins_I2']['L']['delta']:+.4f} m) | "
            f"{_fmt_delta(trm)} | {dn['low_density'].get('delta', float('nan')):+.4f} / {dn['high_density'].get('delta', float('nan')):+.4f} m | "
            f"{d0s['d0_min_ge1'].get('delta', float('nan')):+.4f} / {d0s['d0_min_lt1'].get('delta', float('nan')):+.4f} m |"
        )

    lines += [
        "",
        "**A1 OBSERVATION（直接观测）**：",
        "- 在全部 4 组模型 × 全部 5 折、`I2a` 与 `I2b`、`v_last` 与 `v_rob3`、`gtfut` 真实未来重分箱上，L 箱均严密满足 `Delta_L >= 0.02 m`、`CI_lo > 0`、`Delta_L >= 0.5 * Delta_H` 与 `Delta_L > Delta_I1_L`，全线判定 **`SUPPORT_A_DISTRACTED`**。",
        "- 在低/高邻居数两档内部，以及全量排除 `d0 < 1 m`（L 箱全 5 折 `d0_lt1_in_L = 0 窗`）之后，L 箱均呈现显著正向误差飙升，甚至绝对值高于 H 箱；这与真实场景里高威胁箱自身基线 `I0_minFDE` 就显著高于低威胁箱、且高速/远距陌生人（大 τ_swap）反而最能扰乱近距低速行人的基线预测相一致。",
        "- 在 `hard_yes` 威胁消失格子（`tau_orig = H` 被换成 `M/L`）上，`zara01`（`+0.1306 m`）、`zara02`（`+0.0831 m`）与 `univ`（`+0.0179 m`）误差显着上升，而 `eth`（`full_tsa_L1 -0.0126 m`）未上升（仅 `M1 +0.3058 m`），说明模型对真实威胁者确有部分依赖但存在折间差异。",
        "",
        "---",
        "",
        "## 3. A2：各子组样本量、轨迹集中度与稳健性",
        "",
        "按预注册门槛：**轨迹数 `< 20` 标为样本不足，不作为论文主证据**。下表报告 `full_tsa_L1` 在核心诊断子组上的样本量与稳健性（全量结果见 [A2_SUBGROUP_POWER.json](A2_SUBGROUP_POWER.json)）：",
        "",
        "| 折 | 子组 | 窗数 / 轨迹数 | 样本状态 | 前 10 轨迹占比 | `Delta_I1` (m, %) [95% CI] | 去掉最大贡献轨迹后 (是否翻号) |",
        "|---|---|---:|---|---:|---|---|",
    ]
    for f in FOLDS:
        for sk in ("enc_approach_gt15", "enc_approach_and_hard", "hard_yes", "fast_gt13"):
            st = a2["p42"]["full_tsa_L1"][f]["subgroups"][sk]["I1"]
            dr = st["drop_max_track_sens"]
            stat_lbl = "**样本不足 (<20)**" if st["underpowered"] else "充足"
            lines.append(
                f"| `{f}` | `{sk}` | {st['windows']} / {st['tracks']} | {stat_lbl} | {st['top10_win_share_pct']:.1f}% | "
                f"{st['delta']:+.4f} m ({st['sv_pct']:+.1f}%) [{st['ci95_sv_pct'][0]:+.1f}%, {st['ci95_sv_pct'][1]:+.1f}%] | "
                f"`{dr['new_delta_m']:+.4f} m` (`{dr['sign_flipped']}`) |"
            )

    lines += [
        "",
        "### 3.1 宏平均 `I1`（含 `eth` vs 剔除 `eth` 四折）与 `univ` 录制拆分",
        "",
        "| 组别 | 范围 | `ns` 总体 `I1` | `hard_yes` `I1` | `enc_approach_and_hard` `I1` | `fast_gt13` `I1` |",
        "|---|---|---|---|---|---|",
    ]
    for arm in P42_ARMS:
        for lbl, mk in (("5 折含 eth", "macro_5fold_with_eth"), ("4 折不含 eth", "macro_4fold_no_eth")):
            ma = a2["macro_5fold_vs_4fold_no_eth"][arm]
            lines.append(
                f"| `{arm}` | {lbl} | {_fmt_delta(ma['ns'][mk])} | {_fmt_delta(ma['hard_yes'][mk])} | "
                f"{_fmt_delta(ma['enc_approach_and_hard'][mk])} | {_fmt_delta(ma['fast_gt13'][mk])} |"
            )

    lines += [
        "",
        "**A2 OBSERVATION**：",
        "- `eth` 的 `enc_approach_gt15`（11 轨迹）、`enc_approach_and_hard`（3 轨迹）、`hard_yes`（13 轨迹），`hotel` 的 `enc_approach_gt15`（15 轨迹）、`enc_approach_and_hard`（2 轨迹），以及 `zara01` 的 `enc_approach_and_hard`（7 轨迹）**均不足 20 条轨迹**，论文不得单独依赖这些格子下定论。",
        "- 剔除 `eth` 后的 **4 折宏平均**上，`ns` 总体 `I1` 跌落至 `+0.50%..+1.83%`（仅 `R` 不跨零），但 `hard_yes`（`+8.14%..+11.54%`，全 4 组 CI 下界 `>= +5.04%`）、`enc_approach_and_hard`（`+18.97%..+31.06%`，全 4 组 CI 下界 `> 0`）与 `fast_gt13`（`+6.88%..+10.92%`，全 4 组 CI 下界 `>= +3.12%`）**全部稳健为正**；`univ` 的 `students001` 与 `students003` 两段录制在 `hard_yes` 与 `fast_gt13` 上方向完全一致。",
        "",
        "---",
        "",
        "## 4. A3：纯观测特征门控（G0 / G1 / G2）的收益上限",
        "",
        "| 组别 | `G0` 逐窗神谕 (minFDE) | `G1` 子组神谕 `hard_yes` | `G2_R1` 单特征留一折 (5 折收益) | `G2_R2` 浅树留一折 (5 折收益) | `G2_R2 / G1` | AUROC（折等权 / 不加权） | 预注册判定 (`R1` / `R2`) |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for arm in P42_ARMS:
        s = a3["p42"][arm]["summary"]
        m = a3["p42"][arm]["macro"]
        lines.append(
            f"| `{arm}` | {m['G0']['minFDE']['sv_pct']:+.2f}% ({m['G0']['minFDE']['delta']:+.4f} m) | "
            f"{m['G1']['minFDE']['sv_pct']:+.2f}% ({m['G1']['minFDE']['delta']:+.4f} m) | "
            f"{m['G2_R1']['minFDE']['sv_pct']:+.2f}% [{m['G2_R1']['minFDE']['ci95_sv_pct'][0]:+.2f}%, {m['G2_R1']['minFDE']['ci95_sv_pct'][1]:+.2f}%] | "
            f"{m['G2_R2']['minFDE']['sv_pct']:+.2f}% [{m['G2_R2']['minFDE']['ci95_sv_pct'][0]:+.2f}%, {m['G2_R2']['minFDE']['ci95_sv_pct'][1]:+.2f}%] | "
            f"{s['G2_R2_over_G1_ratio']:.2f} | {s['auroc_macro_weighted']:.3f} / {s['auroc_macro_unweighted']:.3f} | "
            f"**`{s['verdict_R1']}` / `{s['verdict_R2']}`** |"
        )

    a0_rec = a3["p43_S_U_A0_within_univ_recording_cv"]
    lines += [
        "",
        (
            f"- **Phase 43 `A0` (`M1_v22s_fixanc_M16`, `univ`) 参照**：`G0` 逐窗神谕 `{a0_rec['overall_G0_oracle']['minFDE']['sv_pct']:+.2f}%`；"
            f"`G1` 子组神谕反而退化 `{a0_rec['overall_G1_subgroup']['minFDE']['sv_pct']:+.2f}%`（因 `univ` 上 `hard_no` 关门也会小幅吃亏）；"
            f"录制 2 折交叉验证 `G2_R1` 收益为 `students001 {a0_rec['recording_2fold_cv']['students001']['G2_R1']['minFDE']['sv_pct']:+.2f}%` / "
            f"`students003 {a0_rec['recording_2fold_cv']['students003']['G2_R1']['minFDE']['sv_pct']:+.2f}%`，"
            f"AUROC `{a0_rec['recording_2fold_cv']['students001']['auroc_y_lt_neg001']['auc_fold_weighted']:.3f}` / `{a0_rec['recording_2fold_cv']['students003']['auroc_y_lt_neg001']['auc_fold_weighted']:.3f}`。"
        ),
        "",
        "**A3 OBSERVATION**：",
        "- 全部 4 个 Phase 42 组在留一折观测门下不仅没有降误差，反而出现 **负收益（误差上升 `G2_R1 +0.97%..+8.35%`、`G2_R2 +4.01%..+8.02%`）**，全线判为 **`NOT_WORTH`**；逻辑回归区分 `I1 < I0 - 0.01 m` 的五折 AUROC 仅 `0.598..0.662`，**复现并解释了前期 `CSRS1` 门控分类器在 `0.63–0.64` 失败的物理天花板**：样本级“要不要看邻居”在真实轨迹未来未知前缺乏足够稳健的跨场景可分性，不宜作为主创新。",
        "",
        "---",
        "",
        "## 5. A4：“同地异时”干预（`I3`）与实时交互 vs 借路拆分",
        "",
        "### 5.1 `I3` 操纵检查（`MC-I3-1..9`）",
        "",
        "> 计数匹配注记：`I3` 保留供体窗口全员（不剔除供体中心人），因此按 `donor['n_agents'] == n_i`（即原场景总人数 `n_sc - 1`）匹配，合并目标后场景严格拥有 `n_i` 个邻居与 `n_i + 1` 总人。",
        "",
        "| 折 | `MC-I3-2` 完全匹配 / 容差 | `MC-I3-3` NN 中位数 (rel) | `MC-I3-4` KS | `MC-I3-7` JS(`I3` vs `I2a`) | `MC-I3-8` `<0.3m` 冲突 | `MC-I3-9` I0 复现相对差 | 状态标记 |",
        "|---|---:|---:|---:|---|---:|---:|---|",
    ]
    for f in FOLDS:
        mc = a4["mc_i3_1_to_9"][f]
        m9 = mc["mc_i3_9_spotcheck"]
        lines.append(
            f"| `{f}` | {mc['mc_i3_2_exact_pct']:.1f}% / {mc['mc_i3_2_within_tol_pct']:.1f}% | "
            f"{mc['mc_i3_3_orig_nn_median_m']:.3f}->{mc['mc_i3_3_i3_nn_median_m']:.3f} ({mc['mc_i3_3_nn_median_rel_diff_pct']:.1f}%) | "
            f"{mc['mc_i3_4_ks_stat']:.4f} | {mc['mc_i3_7_js_i3']:.5f} vs {mc['mc_i3_7_js_i2a']:.5f} (`{mc['mc_i3_7_pass']}`) | "
            f"{mc['mc_i3_8_conflict_lt03m_pct']:.2f}% | `FDE {m9['rel_err_minFDE']:.2e}` | "
            f"`{mc['mc_i3_2_flag']}`{' + `MC-I3-7 FAIL`' if not mc['mc_i3_7_pass'] else ''} |"
        )

    lines += [
        "",
        (
            f"- **`zara02 MC-I3-7` 失效根因**：{a4['zara02_mc_i3_7_root_cause']} "
            f"因此按 §5.3 规定，严格将该折 A4 判定标记为 **`INVALID_MC_I3_7`** 且不计入可靠折宏平均（可靠折严格限定为既满足 `MC-I3-2 >= 80%` 又通过 `MC-I3-7` 的 `{', '.join(rel_folds)}`）。"
        ),
        "",
        "### 5.2 主保留比例 `RF = (I1 - I3) / (I1 - I0)` 与跨折分化",
        "",
        "| 组别 | 折 / 范围 | `hard_yes` RF [95% CI] | `hard_yes` 判定 | `enc_approach_gt15` RF | `hard_no` `I1 / I2a / I3` (m) | 仅完全匹配 `hard_yes` RF |",
        "|---|---|---|---|---|---|---|",
    ]
    for arm in A4_ARMS:
        for lbl, mk in (("可靠 3 折宏平均", "reliable_folds_only"), ("全 5 折参考", "all_5_folds_ref")):
            m = a4["macro"][arm][mk]
            lines.append(
                f"| `{arm}` | {lbl} | {_fmt_rf(m['hard_yes_RF'])} | **`{m['verdict_hard_yes']}`** | {_fmt_rf(m['enc_approach_gt15_RF'])} | — | — |"
            )
    for f in FOLDS:
        d = a4["p42"]["full_tsa_L1"][f]
        hn = d["hard_no_comparison"]
        ex_rf = d["sensitivities"]["exact_match_only_hard_yes_RF"]
        lines.append(
            f"| `full_tsa_L1` | `{f}` ({d['fold_mc_i3_2_flag']}) | {_fmt_rf(d['primary_hard_yes_RF'])} | **`{d['verdict_hard_yes']}`** | "
            f"{_fmt_rf(d['enc_approach_gt15_RF'])} | "
            f"{hn['I1_minus_I0']['delta']:+.4f} / {hn['I2a_minus_I0']['delta']:+.4f} / {hn['I3_minus_I0']['delta']:+.4f} | "
            f"{_fmt_rf(ex_rf)} |"
        )
    su = a4["p43_S_U_A0"]
    su_hn = su["hard_no_comparison"]
    lines.append(
        f"| `p43 A0` (`S_U`) | `univ` ({su['fold_mc_i3_2_flag']}) | {_fmt_rf(su['primary_hard_yes_RF'])} | **`{su['verdict_hard_yes']}`** | "
        f"{_fmt_rf(su['enc_approach_gt15_RF'])} | "
        f"{su_hn['I1_minus_I0']['delta']:+.4f} / {su_hn['I2a_minus_I0']['delta']:+.4f} / {su_hn['I3_minus_I0']['delta']:+.4f} | "
        f"{_fmt_rf(su['sensitivities']['exact_match_only_hard_yes_RF'])} |"
    )

    lines += [
        "",
        "### 5.3 `A4` §8 机制校验（`tau_i3` L 箱、`univ` 无冲突敏感性、`hard_no` 场景一致性对比）",
        "",
        "| 折 (`full_tsa_L1`) | `hard_yes` L 箱 (`tau_i3 > 2.5m`) RF | `hard_no` `tau_i3` L 箱 `Delta_I3` | `d_nn_i3` 近半 vs 远半 `hard_yes` RF | 无 `<0.3m` 冲突 `hard_yes` RF |",
        "|---|---|---|---|---|",
    ]
    for f in FOLDS:
        d = a4["p42"]["full_tsa_L1"][f]
        t_l_rf = d["tau_i3_strat"]["hard_yes_RF_by_tau_i3"]["L"]
        t_l_hn = d["tau_i3_strat"]["hard_no_Delta_I3_by_tau_i3"]["L"]
        dnn = d["d_nn_i3_strat"]
        nc = d["sensitivities"]["no_conflict_hard_yes_RF"]
        lines.append(
            f"| `{f}` | {_fmt_rf(t_l_rf)} (w={t_l_rf.get('windows',0)}) | {_fmt_delta(t_l_hn)} | "
            f"{_fmt_rf(dnn['hard_yes_RF_near'])} / {_fmt_rf(dnn['hard_yes_RF_far'])} | {_fmt_rf(nc)} |"
        )

    lines += [
        "",
        "---",
        "",
        "## 6. 科学边界声明（`OBSERVATION / INTERPRETATION / NOT PROVEN`）",
        "",
        "### OBSERVATION",
        "1. **A1（全折一致）**：`I2` 对简单直行 (`hard_no`) 的主要伤害发生在**根本不构成 CV 碰撞威胁的低威胁陌生人**身上（`L` 箱 `Delta_L` 全五折显著 `> 0` 且不弱于 `H` 箱，同箱 `I1` 接近零甚至略负），经 `v_rob3`、`d0 >= 1 m`、同密度切片与供体真实未来轨迹重分箱均未改变结论。",
        "2. **A2（样本量边界）**：`eth`/`hotel` 的少数逼近子组（2–15 条轨迹）及 `eth hard_yes`（13 条轨迹）样本量不足；但 `univ`、`zara02` 以及剔除 `eth` 后的四折宏平均上，`hard_yes`、`enc_approach_and_hard` 与 `fast_gt13` 的正 `I1` 依赖全部稳健成立。",
        "3. **A3（观测门限）**：尽管事后神谕 (`G0`) 能省 `8.4%–10.5%` 误差，但仅用观测端 10 个特征在留一折下完全无法构造出带来正收益的样本级开关门，逻辑回归 AUROC 为 `0.598..0.662`。",
        "4. **A4（实时交互 vs 借路）**：在通过操纵检查的可靠 3 折（`eth/hotel/zara01`）宏平均上，3 个 Phase 42 组在 `hard_yes` 的保留比例 `RF` 均在 **`0.849–0.957`（95% CI 下界 `0.672–0.729 > 0.3`）**，均判为 **`PATH_BORROWING_II`（借路为主）**；在同地低威胁箱（`tau_i3 > 2.5m`）仍达 `RF = 0.943–1.115`；在 `hard_no` 上保留世界坐标的 `I3` 几乎不带来误差（UCY `-0.0043..+0.0020 m` vs `I2a +0.0376..+0.1159 m`）。仅 `zara01` 的远程逼近子组 `enc_approach_gt15` 保留比例明显回落（`0.363–0.546`）。",
        "",
        "### INTERPRETATION",
        "1. 在现有模型中，**“在候选邻居里挡掉无关干扰物”**比“用样本级门一刀切关掉社交”更具现实物理基础：直行目标不怕没有邻居（`I1` 无伤），也几乎无法从纯观测特征预测自己是否会意外遇到交互（A3 AUROC 仅 ~0.63），但一旦注意力被远处/高速不相干陌生人分走，就会直接破坏基线外推。",
        "2. 转向样本从邻居中得到的收益相当大部分源于**“同地他人的物理路径流向（借路，解释 ii）”**而非纯瞬时避让：只要把相同地理位置、不同时刻且不构成未来近距冲突的他人放回原世界坐标，模型即可恢复 ~85%–96% 的增益；同时第二级既要过滤高风险/错位干扰人，也应保留走过同一区域、航向与场景流一致的良性参照邻居，避免像 `R_mirror_prior` 那样过度剪空。",
        "",
        "### NOT PROVEN",
        "1. 本实验全部结论受限于 **ETH/UCY 5 折与 `Encoder v2.2 + ART`** 架构，尚未在车辆轨迹数据集或其他交互架构（如边注意力对比训练后的模型）上验证。",
        "2. A4 可靠 3 折中的 `eth hard_yes` 仅 13 条轨迹（`hotel 29`、`zara01 21`）；`univ`（`MC-I3-2 = 52.4%`）与 `zara02`（`MC-I3-2 = 78.2%` 且 `MC-I3-7` 失效）受录制时长与人群变化限制，不计入可靠宏平均（虽 `univ` 在仅完全匹配及剔除冲突敏感性下仍呈现 `RF = 0.829..0.993`）。",
        "3. A1 与 A4 共同说明了“挡人”和“借路”在当前检查点中的机制，但**并不直接证明**某一特定 B2/B1 负样本或特征修改方案在重新训练后一定稳定涨点，仍需独立训练消融验证。",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    md = build_readme()
    out_file = OUT_ROOT / "README.md"
    out_file.write_text(md, encoding="utf-8")
    print(f"Wrote {out_file} ({len(md)} chars)")


if __name__ == "__main__":
    main()
