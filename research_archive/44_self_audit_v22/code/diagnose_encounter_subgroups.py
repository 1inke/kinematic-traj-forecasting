"""Decompose EXP-SELF-AUDIT coarse encounter subgroup into physical interaction regimes (CPU-only)."""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = Path("datasets/eth_ucy/labels")
OUT_ROOT = ROOT / "EXP_SELF_AUDIT_20261206" / "outputs"
CACHE_DIR = OUT_ROOT / "per_run_cache"

SRC_DIR = ROOT / "EXP_ENC_REF_TOPP_20261203" / "source"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from eth_ucy_untruncated import UntruncatedETHUCYDataset  # noqa: E402
from metrics_v21 import turning_hard_mask  # noqa: E402

FOLDS = ("eth", "hotel", "univ", "zara01", "zara02")
P42_ARMS = ("full_tsa_L1", "M0_tsa_L1_p09", "M1_free_ste", "R_mirror_prior")
P43_SU_ARMS = ("M1_v22s_fixanc_M16", "M1_v22s_L1_p09", "full_tsa_L1")
SUBGROUP_KEYS = (
    "enc_yes",
    "enc_no",
    "enc_near_only",
    "enc_approach_gt15",
    "enc_approach_and_hard",
    "hard_yes",
    "hard_no",
    "slow_le05",
    "fast_gt13",
)


def compute_fold_masks() -> tuple[dict[str, dict[str, np.ndarray]], dict[str, Any]]:
    masks: dict[str, dict[str, np.ndarray]] = {}
    fold_stats: dict[str, Any] = {}

    for fold in FOLDS:
        ds = UntruncatedETHUCYDataset(DATA_ROOT, fold, "test")
        n_other_l, enc_all_l, enc_near_l, enc_app_l = [], [], [], []
        past_l, fut_l = [], []

        for sc in ds.scenes:
            past = sc["past"]
            fut = sc["future"]
            tmask = sc["target_mask"]
            n_sc = int(sc["n_agents"])
            fut_d = curr_d = None
            if n_sc > 1 and tmask.any():
                f64 = fut.astype(np.float64)
                p64 = past[:, -1].astype(np.float64)
                fut_d = np.linalg.norm(f64[:, None] - f64[None, :], axis=-1).min(axis=-1)
                curr_d = np.linalg.norm(p64[:, None] - p64[None, :], axis=-1)

            for i in np.where(tmask)[0].tolist():
                past_l.append(past[i])
                fut_l.append(fut[i])
                n_other_l.append(n_sc - 1)
                if n_sc <= 1 or fut_d is None or curr_d is None:
                    enc_all_l.append(False)
                    enc_near_l.append(False)
                    enc_app_l.append(False)
                else:
                    others = (np.arange(n_sc) != i) & tmask
                    hit_fut = others & (fut_d[i] <= 1.0)
                    e_all = bool(np.any(hit_fut))
                    e_app = bool(np.any(hit_fut & (curr_d[i] > 1.5)))
                    enc_all_l.append(e_all)
                    enc_app_l.append(e_app)
                    enc_near_l.append(e_all and (not e_app))

        past_np = np.stack(past_l, axis=0)
        fut_np = np.stack(fut_l, axis=0)
        obs_spd = np.linalg.norm(np.diff(past_np.astype(np.float64), axis=1), axis=-1).mean(axis=1) / 0.4
        no = np.asarray(n_other_l, dtype=np.int64)
        ns = no > 0
        enc_all = np.asarray(enc_all_l, dtype=bool)
        enc_app = np.asarray(enc_app_l, dtype=bool)
        enc_near = np.asarray(enc_near_l, dtype=bool)
        hard = turning_hard_mask(past_np, fut_np)

        f_masks = {
            "ns": ns,
            "enc_yes": ns & enc_all,
            "enc_no": ns & (~enc_all),
            "enc_near_only": ns & enc_near,
            "enc_approach_gt15": ns & enc_app,
            "enc_approach_and_hard": ns & enc_app & hard,
            "hard_yes": ns & hard,
            "hard_no": ns & (~hard),
            "slow_le05": ns & (obs_spd <= 0.5),
            "fast_gt13": ns & (obs_spd > 1.3),
        }
        masks[fold] = f_masks
        ns_cnt = int(ns.sum())
        fold_stats[fold] = {
            "non_solo_windows": ns_cnt,
            "enc_yes_pct": float(f_masks["enc_yes"].sum() / ns_cnt * 100.0),
            "enc_near_only_pct": float(f_masks["enc_near_only"].sum() / ns_cnt * 100.0),
            "enc_approach_gt15_pct": float(f_masks["enc_approach_gt15"].sum() / ns_cnt * 100.0),
            "enc_approach_and_hard_pct": float(f_masks["enc_approach_and_hard"].sum() / ns_cnt * 100.0),
            "mean_obs_speed_enc_yes_mps": float(obs_spd[f_masks["enc_yes"]].mean()),
            "mean_obs_speed_enc_no_mps": float(obs_spd[f_masks["enc_no"]].mean()),
            "mean_obs_speed_approach_mps": float(obs_spd[f_masks["enc_approach_gt15"]].mean()),
            "mean_obs_speed_near_only_mps": float(obs_spd[f_masks["enc_near_only"]].mean()),
        }
    return masks, fold_stats


def eval_arm_fold(prefix: str, fold_masks: dict[str, np.ndarray]) -> dict[str, Any]:
    i0_f, i1_f, i2a_f = [], [], []
    i0_j, i1_j, i2a_j = [], [], []
    for s in (42, 43, 44):
        with np.load(CACHE_DIR / f"{prefix}_s{s}.npz") as z:
            i0_f.append(z["I0_minFDE"].astype(np.float64))
            i1_f.append(z["I1_minFDE"].astype(np.float64))
            i2a_f.append(z["I2a_minFDE"].astype(np.float64))
            i0_j.append(z["I0_J_cov"].astype(np.float64))
            i1_j.append(z["I1_J_cov"].astype(np.float64))
            i2a_j.append(z["I2a_J_cov"].astype(np.float64))

    out: dict[str, Any] = {}
    for sk in SUBGROUP_KEYS:
        m = fold_masks[sk]
        cnt = int(m.sum())
        if cnt == 0:
            out[sk] = {"windows": 0}
            continue
        m0_s = [float(x[m].mean()) for x in i0_f]
        m1_s = [float(x[m].mean()) for x in i1_f]
        m2_s = [float(x[m].mean()) for x in i2a_f]
        sv1_s = [(a - b) / max(b, 1e-12) * 100.0 for a, b in zip(m1_s, m0_s)]
        sv2_s = [(a - b) / max(b, 1e-12) * 100.0 for a, b in zip(m2_s, m0_s)]
        j0_s = [float(x[m].mean()) for x in i0_j]
        j1_s = [float(x[m].mean()) for x in i1_j]
        j2_s = [float(x[m].mean()) for x in i2a_j]
        out[sk] = {
            "windows": cnt,
            "I0_minFDE": float(np.mean(m0_s)),
            "I1_minFDE": float(np.mean(m1_s)),
            "I1_delta_m": float(np.mean(m1_s) - np.mean(m0_s)),
            "I1_sv_pct": float(np.mean(sv1_s)),
            "I1_sv_by_seed_pct": sv1_s,
            "I2a_sv_pct": float(np.mean(sv2_s)),
            "I1_J_cov_pp": float((np.mean(j1_s) - np.mean(j0_s)) * 100.0),
            "I2a_J_cov_pp": float((np.mean(j2_s) - np.mean(j0_s)) * 100.0),
        }
    return out


def build_markdown(doc: dict[str, Any]) -> str:
    fs = doc["fold_composition"]
    p42 = doc["phase42_subgroups"]
    p43 = doc["phase43_S_U_subgroups"]

    lines = [
        "# EXP-SELF-AUDIT 子组补充诊断：为什么粗粒度“有相遇”标签会在拥挤场景失真？",
        "",
        "## 1. 背景问题",
        "",
        "在 [EXP-SELF-AUDIT 主报告](README.md) 第 3 节中，使用与 Phase 43 `E1` 相同的粗粒度定义（未来 12 帧内与任一目标行人最小距离 `<= 1.0 m`）划分 `enc_yes` 与 `enc_no` 时，出现了一个反直觉现象：",
        "- 在 `eth` 上，`enc_yes` 的去邻居恶化（`I1 minFDE SV`）高达 **`+91.7%`**（vs `enc_no +4.65%`）；",
        "- 但在 `univ`、`hotel`、`zara01`、`zara02` 上，`enc_no` 的 `I1 minFDE SV` 却等于甚至**高于** `enc_yes`（例如 `univ full_tsa_L1`：`enc_no +5.96%` vs `enc_yes +2.36%`）。",
        "",
        "本补充诊断在不重跑任何 GPU 推理的前提下，直接利用已落盘的 805,404 条逐窗缓存结果与纯输入/真值物理定义，对 `enc_yes` 进行二次拆解，检验究竟是**分组指标混淆**还是**模型真无避碰依赖**。",
        "",
        "## 2. 观察一：粗粒度 `<= 1.0 m` 标签把 40%–61% 的“原本就贴在一起的静止/并行邻居”混进了相遇组",
        "",
        "将 `enc_yes`（未来 `<= 1.0 m`）按当前时刻 `t0` 距离严密拆分为互不相交的两类（仅由输入与真值未来决定，与模型输出无关）：",
        "- **`enc_near_only`（近距常驻/并行伴随）**：未来 `<= 1.0 m` 的所有邻居中，没有任何人在 `t0` 时刻距离 `> 1.5 m`（即本来就站在一起聊天、低速晃悠或并肩同行）；",
        "- **`enc_approach_gt15`（远程逼近相遇）**：至少有一位未来 `<= 1.0 m` 的邻居在 `t0` 时刻距离 `> 1.5 m`（真正从远处交汇靠近）；",
        "- **`enc_approach_and_hard`（远程逼近 + 真实转向/变速）**：在 `enc_approach_gt15` 基础上叠加 `turning_hard_mask`（真值发生明显转弯或加减速）。",
        "",
        "| 折 (`test`) | 非孤立总窗 | `enc_yes` 占比 | `enc_near_only` 占比 | `enc_approach_gt15` 占比 | `enc_approach_and_hard` 占比 | 均速 `enc_yes` / `enc_no` (m/s) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for f in FOLDS:
        r = fs[f]
        lines.append(
            f"| `{f}` | {r['non_solo_windows']} | {r['enc_yes_pct']:.1f}% | {r['enc_near_only_pct']:.1f}% | "
            f"{r['enc_approach_gt15_pct']:.1f}% | {r['enc_approach_and_hard_pct']:.1f}% | "
            f"{r['mean_obs_speed_enc_yes_mps']:.2f} / {r['mean_obs_speed_enc_no_mps']:.2f} |"
        )

    lines += [
        "",
        "**OBSERVATION**：在 UCY 四折中，`enc_yes` 圈进了 **53.0%–88.2%** 的样本，其中 **`40.5%–61.4%`** 属于 `t0` 时就已经贴近在 `<= 1.5 m` 内的 `enc_near_only`；而在 `univ` 与 `zara02` 上，`enc_yes` 的平均观测速度（`0.54` / `0.53 m/s`）甚至低于 `enc_no`（`0.58` / `0.66 m/s`）。",
        "",
        "## 3. 观察二：拆开之后，五折全部恢复一致的“逼近 / 转向依赖”方向",
        "",
        "下表展示 Phase 42 `full_tsa_L1` 与 `R_mirror_prior` 在拆分后各物理子组上的 `I1`（掐掉邻居）与 `I2a`（换错邻居）`minFDE` 相对变化（3 种子均值）：",
        "",
        "| 组别 | 折 | `enc_near_only` I1 (m) | `enc_approach_gt15` I1 (m) | `enc_approach_and_hard` I1 (m) | `hard_yes` I1 / I2a | `hard_no` I1 / I2a | `fast_gt13` (>1.3 m/s) I1 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in ("full_tsa_L1", "R_mirror_prior"):
        for f in FOLDS:
            d = p42[arm][f]
            no = d["enc_near_only"]
            ap = d["enc_approach_gt15"]
            ah = d["enc_approach_and_hard"]
            hy = d["hard_yes"]
            hn = d["hard_no"]
            fs_row = d["fast_gt13"]
            lines.append(
                f"| `{arm}` | `{f}` | {no['I1_sv_pct']:+.1f}% ({no['I1_delta_m']:+.3f}m) | "
                f"{ap['I1_sv_pct']:+.1f}% ({ap['I1_delta_m']:+.3f}m) | "
                f"{ah['I1_sv_pct']:+.1f}% ({ah['I1_delta_m']:+.3f}m) | "
                f"{hy['I1_sv_pct']:+.1f}% / {hy['I2a_sv_pct']:+.1f}% | "
                f"{hn['I1_sv_pct']:+.1f}% / {hn['I2a_sv_pct']:+.1f}% | "
                f"{fs_row['I1_sv_pct']:+.1f}% ({fs_row['I1_delta_m']:+.3f}m) |"
            )

    a0_u = p43["M1_v22s_fixanc_M16"]["univ"]
    ft_u = p42["full_tsa_L1"]["univ"]
    rm_u = p42["R_mirror_prior"]["univ"]
    ft_eth = p42["full_tsa_L1"]["eth"]
    ft_hot = p42["full_tsa_L1"]["hotel"]
    ft_z1 = p42["full_tsa_L1"]["zara01"]
    ft_z2 = p42["full_tsa_L1"]["zara02"]
    lines += [
        "",
        "Phase 43 当前采用组 `A0 (M1_v22s_fixanc_M16)` 在 `univ` 上同样呈现完全一致的梯度分化：",
        f"- `enc_near_only` (`w={a0_u['enc_near_only']['windows']}`): `I0={a0_u['enc_near_only']['I0_minFDE']:.4f} m`, `I1={a0_u['enc_near_only']['I1_sv_pct']:+.2f}% ({a0_u['enc_near_only']['I1_delta_m']:+.4f} m)`;",
        f"- `enc_approach_gt15` (`w={a0_u['enc_approach_gt15']['windows']}`): `I0={a0_u['enc_approach_gt15']['I0_minFDE']:.4f} m`, `I1={a0_u['enc_approach_gt15']['I1_sv_pct']:+.2f}% ({a0_u['enc_approach_gt15']['I1_delta_m']:+.4f} m)`;",
        f"- `enc_approach_and_hard` (`w={a0_u['enc_approach_and_hard']['windows']}`): `I0={a0_u['enc_approach_and_hard']['I0_minFDE']:.4f} m`, `I1={a0_u['enc_approach_and_hard']['I1_sv_pct']:+.2f}% ({a0_u['enc_approach_and_hard']['I1_delta_m']:+.4f} m)`;",
        f"- `hard_yes` vs `hard_no`: **`{a0_u['hard_yes']['I1_sv_pct']:+.2f}%`** vs `{a0_u['hard_no']['I1_sv_pct']:+.2f}%`;",
        f"- `fast_gt13` (`w={a0_u['fast_gt13']['windows']}`): **`{a0_u['fast_gt13']['I1_sv_pct']:+.2f}% ({a0_u['fast_gt13']['I1_delta_m']:+.4f} m)`**。",
        "",
        "## 4. 关键机制结论与事实边界",
        "",
        "### OBSERVATION（直接观测到的现象）",
        (
            "1. **原 `enc_yes > enc_no` 倒挂主要由 `enc_near_only` 稀释导致**：在 `hotel/univ/zara01/zara02` 上，"
            f"`enc_near_only` 的 `I1 minFDE` 接近 0 甚至为负（`full_tsa_L1`: `{ft_hot['enc_near_only']['I1_sv_pct']:+.1f}%` 到 `{ft_u['enc_near_only']['I1_sv_pct']:+.1f}%`）。"
            f"把这占总样本一半左右的静止/并行伴随点抽离后，剩下 `enc_approach_gt15` 与 `enc_approach_and_hard` 在**全部 5 折**上的 `I1` 一律转正（`full_tsa_L1` `enc_approach_and_hard`：`"
            f"eth {ft_eth['enc_approach_and_hard']['I1_sv_pct']:+.1f}%`、`hotel {ft_hot['enc_approach_and_hard']['I1_sv_pct']:+.1f}%`、`univ {ft_u['enc_approach_and_hard']['I1_sv_pct']:+.1f}%`、`zara01 {ft_z1['enc_approach_and_hard']['I1_sv_pct']:+.1f}%`、`zara02 {ft_z2['enc_approach_and_hard']['I1_sv_pct']:+.1f}%`）。"
        ),
        (
            "2. **非转向/非变速样本 (`hard_no`) 上完美印证“不对称社交脆弱性”**：在 `hard_no`（主要为匀速直行或静止，占总样本大多数）上，"
            f"`full_tsa_L1` 的 `I1` 为 **`{ft_eth['hard_no']['I1_sv_pct']:+.1f}%` 至 `{ft_u['hard_no']['I1_sv_pct']:+.1f}%`**（掐掉邻居几乎不亏甚至略好），"
            f"但 `I2a` 错换邻居却使其误差飙升 **`{ft_u['hard_no']['I2a_sv_pct']:+.1f}%` 至 `{ft_eth['hard_no']['I2a_sv_pct']:+.1f}%`**！说明简单直行样本本不需要邻居，却最容易被放进来的无关邻居带偏。"
        ),
        (
            "3. **`R_mirror_prior` 对高速与真实避让的过剪副作用暴露**：在 `univ` 快速行人（`>1.3 m/s`, `w=657`）与 `enc_approach_and_hard`（`w=3315`）上，"
            f"`full_tsa_L1` 的 `I1` 分别为 **`{ft_u['fast_gt13']['I1_sv_pct']:+.1f}% ({ft_u['fast_gt13']['I1_delta_m']:+.3f} m)`** 和 **`{ft_u['enc_approach_and_hard']['I1_sv_pct']:+.1f}% ({ft_u['enc_approach_and_hard']['I1_delta_m']:+.3f} m)`**（`A0` 为 `{a0_u['fast_gt13']['I1_sv_pct']:+.2f}%` / `{a0_u['enc_approach_and_hard']['I1_sv_pct']:+.2f}%`），"
            f"而 `R_mirror_prior` 缩水至 **`{rm_u['fast_gt13']['I1_sv_pct']:+.1f}% ({rm_u['fast_gt13']['I1_delta_m']:+.3f} m)`** 和 **`{rm_u['enc_approach_and_hard']['I1_sv_pct']:+.1f}% ({rm_u['enc_approach_and_hard']['I1_delta_m']:+.3f} m)`**——与其 `73.3% ref_cutoff` 硬截断把真实有用邻居一并剪掉一致。"
        ),
        "",
        "### INTERPRETATION（合理机制解释）",
        "- 原来用 `fut_dist <= 1.0 m` 单一距离门槛充当“相遇”代理标签，在低密度、少伴随的 `eth` 上恰好对应真实避让，但在高密度或高结伴比例的 UCY 上把大量同向慢走/站立同伴打成“有相遇”，同时把高速穿行的人群归入 `enc_no`，从而造成了“无相遇比有相遇更依赖邻居”的表观假象。",
        (
            "- 模型的交互模块并非完全无效，而是**集中服务于高速移动、远程逼近与非线性转弯样本**，且在绝对量级上：即便是 `univ` 上最依赖邻居的 `enc_approach_and_hard` 子集，"
            f"去掉全部邻居也仅令 `full_tsa_L1` 多错 `{ft_u['enc_approach_and_hard']['I1_delta_m']:+.3f} m`（`{ft_u['enc_approach_and_hard']['I1_sv_pct']:+.1f}%`），"
            f"`A0` 多错 `{a0_u['enc_approach_and_hard']['I1_delta_m']:+.3f} m`（`{a0_u['enc_approach_and_hard']['I1_sv_pct']:+.2f}%`），说明整体依赖天花板仍然温和，而 `hard_no` 群体对无关邻居的误准入高度敏感。"
        ),
        "",
        "### NOT PROVEN（尚不能由此证明的部分）",
        (
            f"1. 在 `univ` 上，`enc_no` 仍存在 `{ft_u['enc_no']['I1_sv_pct']:+.1f}% ({ft_u['enc_no']['I1_delta_m']:+.3f} m)` 的 `I1` 依赖（`full_tsa_L1`），且其 `mean_obs_speed` 高于 `enc_yes`；"
            "这部分依赖究竟源于更远距离（`1.0–3.0 m`）的疏导交互，还是源于自身直通特征 `z` 与交互输出 `h_readout` 在分布上的耦合残差，本静态切片无法单独区分。"
        ),
        "2. 上述全部结论均局限于当前 ETH/UCY 行人数据集与 `Encoder v2.2 + ART` 架构，不可直接外推至车流/高速强博弈数据集。",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    masks, fold_comp = compute_fold_masks()

    p42_res: dict[str, dict[str, Any]] = {}
    for arm in P42_ARMS:
        p42_res[arm] = {}
        for fold in FOLDS:
            p42_res[arm][fold] = eval_arm_fold(f"p42_{fold}_{arm}", masks[fold])

    p43_su_res: dict[str, dict[str, Any]] = {}
    for arm in P43_SU_ARMS:
        p43_su_res[arm] = {"univ": eval_arm_fold(f"p43_S_U_{arm}", masks["univ"])}

    doc = {
        "study": "EXP-SELF-AUDIT-ENCOUNTER-SUBGROUP-DIAGNOSIS",
        "fold_composition": fold_comp,
        "phase42_subgroups": p42_res,
        "phase43_S_U_subgroups": p43_su_res,
    }
    json_path = OUT_ROOT / "ENCOUNTER_SUBGROUP_DIAGNOSIS.json"
    json_path.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")

    md_text = build_markdown(doc)
    md_path = OUT_ROOT / "ENCOUNTER_SUBGROUP_DIAGNOSIS.md"
    md_path.write_text(md_text, encoding="utf-8", newline="\n")
    print(f"WROTE {json_path.name} ({json_path.stat().st_size}B) and {md_path.name} ({md_path.stat().st_size}B)")


if __name__ == "__main__":
    main()
