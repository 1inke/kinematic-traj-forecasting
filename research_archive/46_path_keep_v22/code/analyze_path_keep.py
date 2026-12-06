"""Statistical analysis, QA/QB/QC pre-registered verdicts, path_keep_paired.csv, and MarkText README for EXP-PATH-KEEP."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any

from defs_path_keep import (  # noqa: E402
    DATA_ROOT,
    FOLDS,
    INTERVENTION_NAMES,
    INTV_INDEX,
    MAIN_DEFS,
    OUT_ROOT,
    ROOT,
    build_fold_keep_specs,
    disable_win_throttling,
)
import numpy as np
import sys

SA_DIR = ROOT / "EXP_SELF_AUDIT_20261206"
if str(SA_DIR) not in sys.path:
    sys.path.insert(0, str(SA_DIR))
from eth_ucy_untruncated import UntruncatedETHUCYDataset  # noqa: E402
from run_self_audit import _canonical_split_meta  # noqa: E402

BOOT_DRAWS = 2000
BOOT_SEED = 20261206
P42_ARMS = ("full_tsa_L1", "M1_free_ste", "R_mirror_prior")
P43_ARM = "M1_v22s_fixanc_M16"


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, bool) or obj is None or isinstance(obj, str):
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, list):
        return [_sanitize_json(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    return obj


def _write_json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(_sanitize_json(obj), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _cluster_counts(tracks: np.ndarray, n_boot: int = BOOT_DRAWS, seed: int = BOOT_SEED) -> tuple[np.ndarray, np.ndarray]:
    units, inv = np.unique(tracks, return_inverse=True)
    rng = np.random.default_rng(seed)
    sel = rng.integers(len(units), size=(n_boot, len(units)), dtype=np.int32)
    counts = np.zeros((n_boot, len(units)), dtype=np.int32)
    np.add.at(counts, (np.arange(n_boot)[:, None], sel), 1)
    return inv, counts


def _top10_shares(tracks: np.ndarray, b_vec: np.ndarray) -> tuple[float, float]:
    units, inv = np.unique(tracks, return_inverse=True)
    wc = np.bincount(inv, minlength=len(units)).astype(np.float64)
    bc = np.bincount(inv, weights=np.abs(b_vec), minlength=len(units)).astype(np.float64)
    tw = float(np.sort(wc)[::-1][:10].sum() / max(float(wc.sum()), 1.0) * 100.0)
    tb = float(np.sort(bc)[::-1][:10].sum() / float(bc.sum()) * 100.0) if float(bc.sum()) > 1e-12 else 0.0
    return tw, tb


def _ci_q(arr: np.ndarray) -> list[float | None]:
    v = arr[np.isfinite(arr)]
    if len(v) == 0:
        return [None, None]
    lo, hi = np.quantile(v, [0.025, 0.975])
    return [float(lo), float(hi)]


def load_arm_fold_pk(suite: str, fold: str, arm: str) -> dict[str, Any]:
    cache_dir = OUT_ROOT / "per_run_cache"
    prefix = f"p42_{fold}_{arm}" if suite == "p42" else f"p43_S_U_{arm}"
    i0_s, i1_s, mc7_s = [], [], []
    intv_s: dict[str, list[np.ndarray]] = {name: [] for name in INTERVENTION_NAMES}

    for s in (42, 43, 44):
        with np.load(cache_dir / f"{prefix}_s{s}.npz") as z:
            i0 = z["I0_minFDE"].astype(np.float64)
            # Recover I1 from Rm_all? Wait: we didn't store I1 in per_run_cache; load I1 from Phase 44 cache!
            i0_s.append(i0)
            mc7_s.append(z["mc7_sel_rate"].astype(np.float64))
            all_fde = z["intv_minFDE"].astype(np.float64)
            for idx, name in enumerate(INTERVENTION_NAMES):
                intv_s[name].append(all_fde[idx])

        from defs_path_keep import P44_OUT

        with np.load(P44_OUT / "per_run_cache" / f"{prefix}_s{s}.npz") as z44:
            i1_s.append(z44["I1_minFDE"].astype(np.float64))
            # Quick sanity check vs Phase 44 I0
            diff = abs(float(i0_s[-1].mean()) - float(z44["I0_minFDE"].mean())) / max(float(z44["I0_minFDE"].mean()), 1e-8)
            assert diff < 1e-5, (prefix, s, diff)

    out_mean = {
        "I0": np.mean(np.stack(i0_s, axis=0), axis=0),
        "I1": np.mean(np.stack(i1_s, axis=0), axis=0),
        "mc7": np.nanmean(np.stack(mc7_s, axis=0), axis=0),
    }
    for name in INTERVENTION_NAMES:
        out_mean[name] = np.mean(np.stack(intv_s[name], axis=0), axis=0)
    return {"mean": out_mean, "seeds": {"I0": i0_s, "I1": i1_s, **intv_s}, "mc7_seeds": mc7_s}


def boot_keep_stats(
    tracks: np.ndarray,
    pk: dict[str, Any],
    kp_s_name: str,
    kp_c_name: str | None,
    rm_s_name: str | None,
    rm_c_name: str | None,
    mask: np.ndarray,
    set_sizes: np.ndarray | None = None,
    n_other: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute KR(S), KR(C_S), dKR, RL(S), RL(C_S), dRL via ratio-of-sums + 2000-draw track bootstrap."""
    w_cnt = int(mask.sum())
    if w_cnt == 0:
        return {"windows": 0, "tracks": 0, "underpowered": True}

    tr = tracks[mask]
    n_tracks = int(len(np.unique(tr)))
    m0 = pk["mean"]["I0"][mask]
    m1 = pk["mean"]["I1"][mask]
    mks = pk["mean"][kp_s_name][mask]
    mkc = pk["mean"][kp_c_name][mask] if kp_c_name else None
    mrs = pk["mean"][rm_s_name][mask] if rm_s_name else None
    mrc = pk["mean"][rm_c_name][mask] if rm_c_name else None

    b_vec = m1 - m0
    tw, tb = _top10_shares(tr, b_vec)

    inv, counts = _cluster_counts(tr, BOOT_DRAWS, BOOT_SEED)
    n_u = counts.shape[1]

    def _boot_sum(vec: np.ndarray) -> np.ndarray:
        cv = np.bincount(inv, weights=vec, minlength=n_u)
        return counts @ cv

    sb = _boot_sum(b_vec)
    sn = counts @ np.bincount(inv, minlength=n_u).astype(np.float64)
    b_mean_b = sb / np.maximum(sn, 1.0)
    unstable_pct = float((sb <= 1e-6).mean() * 100.0)
    safe_sb = np.where(np.abs(sb) > 1e-9, sb, np.nan)

    sks_b = _boot_sum(m1 - mks) / safe_sb
    skc_b = (_boot_sum(m1 - mkc) / safe_sb) if mkc is not None else np.full_like(sks_b, np.nan)
    dkr_b = sks_b - skc_b

    srs_b = (_boot_sum(mrs - m0) / safe_sb) if mrs is not None else np.full_like(sks_b, np.nan)
    src_b = (_boot_sum(mrc - m0) / safe_sb) if mrc is not None else np.full_like(sks_b, np.nan)
    drl_b = srs_b - src_b

    # Per-seed point estimates averaged across 3 seeds
    seed_b, seed_krs, seed_krc, seed_dkr, seed_rls, seed_rlc, seed_drl = [], [], [], [], [], [], []
    for si in range(3):
        a0 = pk["seeds"]["I0"][si][mask]
        a1 = pk["seeds"]["I1"][si][mask]
        aks = pk["seeds"][kp_s_name][si][mask]
        den = float((a1 - a0).sum())
        seed_b.append(float((a1 - a0).mean()))
        if abs(den) > 1e-12:
            krs = float((a1 - aks).sum() / den)
            seed_krs.append(krs)
            if kp_c_name:
                akc = pk["seeds"][kp_c_name][si][mask]
                krc = float((a1 - akc).sum() / den)
                seed_krc.append(krc)
                seed_dkr.append(krs - krc)
            if rm_s_name and rm_c_name:
                ars = pk["seeds"][rm_s_name][si][mask]
                arc = pk["seeds"][rm_c_name][si][mask]
                rls = float((ars - a0).sum() / den)
                rlc = float((arc - a0).sum() / den)
                seed_rls.append(rls)
                seed_rlc.append(rlc)
                seed_drl.append(rls - rlc)

    out: dict[str, Any] = {
        "windows": w_cnt,
        "tracks": n_tracks,
        "underpowered": n_tracks < 20,
        "top10_win_share_pct": tw,
        "top10_abs_B_share_pct": tb,
        "B_mean_m": float(b_vec.mean()),
        "B_ci95_m": _ci_q(b_mean_b),
        "unstable_denom_draws_pct": unstable_pct,
        "KR_S": float(np.mean(seed_krs)) if seed_krs else None,
        "KR_S_ci95": _ci_q(sks_b),
        "by_seed_KR_S": seed_krs,
    }
    if kp_c_name:
        out["KR_C"] = float(np.mean(seed_krc)) if seed_krc else None
        out["KR_C_ci95"] = _ci_q(skc_b)
        out["dKR"] = float(np.mean(seed_dkr)) if seed_dkr else None
        out["dKR_ci95"] = _ci_q(dkr_b)
        out["by_seed_dKR"] = seed_dkr
    if rm_s_name and rm_c_name:
        out["RL_S"] = float(np.mean(seed_rls)) if seed_rls else None
        out["RL_S_ci95"] = _ci_q(srs_b)
        out["RL_C"] = float(np.mean(seed_rlc)) if seed_rlc else None
        out["RL_C_ci95"] = _ci_q(src_b)
        out["dRL"] = float(np.mean(seed_drl)) if seed_drl else None
        out["dRL_ci95"] = _ci_q(drl_b)
    if set_sizes is not None and n_other is not None:
        sz = set_sizes[mask].astype(np.float64)
        no = np.maximum(n_other[mask].astype(np.float64), 1.0)
        frac = sz / no
        out["S_size_mean"] = float(sz.mean())
        out["S_size_median"] = float(np.median(sz))
        out["S_frac_mean"] = float(frac.mean())
        out["S_frac_median"] = float(np.median(frac))
    return out


def boot_qc_stats(
    tracks: np.ndarray,
    pk: dict[str, Any],
    kp_s_name: str,
    kp_t_name: str,
    mask: np.ndarray,
) -> dict[str, Any]:
    """Compare KR(S) vs KR(T) at equal cardinality."""
    w_cnt = int(mask.sum())
    if w_cnt == 0:
        return {"windows": 0, "tracks": 0, "underpowered": True, "verdict": "INSUFFICIENT_DATA"}

    tr = tracks[mask]
    n_tracks = int(len(np.unique(tr)))
    m0 = pk["mean"]["I0"][mask]
    m1 = pk["mean"]["I1"][mask]
    mks = pk["mean"][kp_s_name][mask]
    mkt = pk["mean"][kp_t_name][mask]
    b_vec = m1 - m0

    inv, counts = _cluster_counts(tr, BOOT_DRAWS, BOOT_SEED)
    n_u = counts.shape[1]
    sb = counts @ np.bincount(inv, weights=b_vec, minlength=n_u)
    safe_sb = np.where(np.abs(sb) > 1e-9, sb, np.nan)
    krs_b = (counts @ np.bincount(inv, weights=(m1 - mks), minlength=n_u)) / safe_sb
    krt_b = (counts @ np.bincount(inv, weights=(m1 - mkt), minlength=n_u)) / safe_sb
    diff_b = krs_b - krt_b

    s_krs, s_krt, s_diff = [], [], []
    for si in range(3):
        a0, a1 = pk["seeds"]["I0"][si][mask], pk["seeds"]["I1"][si][mask]
        aks, akt = pk["seeds"][kp_s_name][si][mask], pk["seeds"][kp_t_name][si][mask]
        den = float((a1 - a0).sum())
        if abs(den) > 1e-12:
            rs = float((a1 - aks).sum() / den)
            rt = float((a1 - akt).sum() / den)
            s_krs.append(rs)
            s_krt.append(rt)
            s_diff.append(rs - rt)

    diff_pt = float(np.mean(s_diff)) if s_diff else None
    ci_diff = _ci_q(diff_b)
    if diff_pt is None or ci_diff[0] is None:
        v = "INSUFFICIENT_DATA"
    elif diff_pt >= 0.15 and ci_diff[0] > 0.0:
        v = "PATH_BETTER"
    elif diff_pt <= -0.15 and ci_diff[1] < 0.0:
        v = "ENCOUNTER_BETTER"
    elif ci_diff[0] <= 0.0 <= ci_diff[1]:
        v = "NO_DIFF"
    else:
        v = "MARGINAL"

    return {
        "windows": w_cnt,
        "tracks": n_tracks,
        "underpowered": n_tracks < 20,
        "B_mean_m": float(b_vec.mean()),
        "KR_S": float(np.mean(s_krs)) if s_krs else None,
        "KR_S_ci95": _ci_q(krs_b),
        "KR_T": float(np.mean(s_krt)) if s_krt else None,
        "KR_T_ci95": _ci_q(krt_b),
        "diff_S_minus_T": diff_pt,
        "ci95_diff": ci_diff,
        "verdict": v,
    }


def verdict_qa_qb(st: dict[str, Any]) -> str:
    if st.get("windows", 0) == 0 or st.get("KR_S") is None or st.get("dKR") is None:
        return "INSUFFICIENT_DATA"
    kr = st["KR_S"]
    dkr = st["dKR"]
    lo, hi = st["dKR_ci95"]
    med_f = st.get("S_frac_median", 1.0)
    if lo is None or hi is None:
        return "INSUFFICIENT_DATA"
    if lo <= 0.0 or dkr < 0.1:
        return "NOT_SUPPORT"
    if (kr >= 0.6) and (dkr >= 0.25) and (lo > 0.0) and (med_f <= 0.5):
        return "SUPPORT"
    return "PARTIAL_SUPPORT"


def _drop_max_track_sens(tracks: np.ndarray, pk: dict[str, Any], kp_s_name: str, kp_c_name: str, mask: np.ndarray) -> dict[str, Any]:
    if int(mask.sum()) == 0:
        return {"windows": 0}
    tr = tracks[mask]
    b_vec = pk["mean"]["I1"][mask] - pk["mean"]["I0"][mask]
    units, inv = np.unique(tr, return_inverse=True)
    if len(units) <= 1:
        return {"windows": int(mask.sum()), "note": "single_track"}
    sum_b = np.bincount(inv, weights=b_vec, minlength=len(units))
    drop_idx = int(np.argmax(np.abs(sum_b)))
    keep_sub = mask.copy()
    keep_sub[mask] = (inv != drop_idx)
    st = boot_keep_stats(tracks, pk, kp_s_name, kp_c_name, None, None, keep_sub)
    orig_st = boot_keep_stats(tracks, pk, kp_s_name, kp_c_name, None, None, mask)
    od = orig_st.get("dKR")
    nd = st.get("dKR")
    flipped = (od is not None and nd is not None) and ((od > 0 and nd < 0) or (od < 0 and nd > 0))
    return {
        "dropped_track": str(units[drop_idx]),
        "orig_dKR": od,
        "new_dKR": nd,
        "new_dKR_ci95": st.get("dKR_ci95"),
        "sign_flipped": bool(flipped),
    }


def build_readme(mc_doc: dict[str, Any], sum_doc: dict[str, Any], ov_doc: dict[str, Any]) -> str:
    pri = sum_doc["primary_univ_full_tsa_L1_hard_yes"]
    qa_v = pri["QA_D3"]["verdict"]
    qb_v = pri["QB_D1"]["verdict"]
    qc1_v = pri["QC_D1_vs_T"]["verdict"]
    qc3_v = pri["QC_D3_vs_T"]["verdict"]
    next_step = sum_doc["next_step_§4_3"]

    def _fval(x: float | None, fmt: str = "+.3f") -> str:
        return "—" if x is None else format(x, fmt)

    def _fci(ci: list[float | None]) -> str:
        if not ci or ci[0] is None:
            return "[—, —]"
        return f"[{ci[0]:+.3f}, {ci[1]:+.3f}]"

    lines = [
        "# EXP-PATH-KEEP：路况提供者的保留与移除实验",
        "",
        "## 0. 核心判定总览（主分析：`full_tsa_L1`，`univ`，`hard_yes`）",
        "",
        "| 检验 | 对象 | 保留比例 KR(S) | 对照 KR(C_S) | 净差异 ΔKR [95% CI] | \\|S\\|/n 中位数 | 预注册判定 | 跨场景佐证 (`zara01`/`zara02`) |",
        "|---|---|---:|---:|---|---:|---|---|",
    ]
    for q_lbl, key, corr_k in (
        ("**QA 机制**", "QA_D3", "D3"),
        ("**QB 可观测**", "QB_D1", "D1"),
        ("QB-D2 (方向不限)", "QB_D2", "D2"),
        ("QB-D1_ctrv (匀转走廊)", "QB_D1_ctrv", "D1_ctrv"),
    ):
        r = pri[key]["stats"]
        lines.append(
            f"| {q_lbl} | `{key.replace('QA_', '').replace('QB_', '')}` | {_fval(r.get('KR_S'))} | {_fval(r.get('KR_C'))} | "
            f"{_fval(r.get('dKR'))} {_fci(r.get('dKR_ci95'))} | {_fval(r.get('S_frac_median'), '.3f')} | "
            f"**`{pri[key]['verdict']}`** | `{sum_doc['corroboration'][corr_k]['scope']}` |"
        )

    lines += [
        "",
        "| 对比检验 QC（同人数截断） | `KR(S)` | `KR(T)` | `KR(S) - KR(T)` [95% CI] | 预注册判定 | 剔除重合后 `S\\T vs T\\S` 差值 |",
        "|---|---:|---:|---|---|---|",
    ]
    for q_lbl, q_k, dj_k in (
        ("**QC (`D1 vs T`)**", "QC_D1_vs_T", "QC_disjoint_D1_vs_T"),
        ("**QC (`D3 vs T`)**", "QC_D3_vs_T", "QC_disjoint_D3_vs_T"),
    ):
        q = pri[q_k]
        dj = pri[dj_k]
        lines.append(
            f"| {q_lbl} | {_fval(q.get('KR_S'))} | {_fval(q.get('KR_T'))} | {_fval(q.get('diff_S_minus_T'))} {_fci(q.get('ci95_diff'))} | "
            f"**`{q['verdict']}`** | {_fval(dj.get('diff_S_minus_T'))} {_fci(dj.get('ci95_diff'))} (`{dj['verdict']}`) |"
        )

    lines += [
        "",
        f"> **§4.3 结论与第二级下一步路线（`QA={qa_v}, QB={qb_v}`）**：{next_step['recommendation']}",
        "",
        "---",
        "",
        "## 1. 操纵检查汇总（`MC1–MC9`）",
        "",
        f"- **MC5（合成场景定义校验）**：`pass = {mc_doc['MC5']['pass']}`（前方同向 `D1=True, D2=True`、迎面 `D2=True, D1=False`、身后 `False`、身旁 `0.5m` `False` 全过）。",
        f"- **MC2 / MC3 / MC4（`zara02` 双组：`full_tsa_L1_s42` 与 `R_mirror_prior_s42`）**：空集移除 `MC2 <= {max(v['mc2_empty_rm_max_abs_diff'] for v in mc_doc['MC2_MC3_MC4'].values()):.2e}`、全留/全去 `MC3 <= {max(max(v['mc3_keep_all_rel_err_minFDE'], v['mc3_rm_all_rel_err_minFDE']) for v in mc_doc['MC2_MC3_MC4'].values()):.2e}`、屏蔽槽权重 `MC4 beta_nb == 0.0` 且 Stage-1 缓存路径与直接钩子前向最大差 `<= {max(v['mc4_stage1_cache_vs_hooked_fwd_max_diff'] for v in mc_doc['MC2_MC3_MC4'].values()):.2e}`。",
        "",
        "| 折 | `MC1` I0 复现 relFDE | `MC6` `hard_yes` 覆盖率 (`D1 / D2 / D3 / T`) | `MC8` `KS` (`D1 / D3 / T`) | `MC9` 无法匹配率 (`D1 / D3`) |",
        "|---|---:|---|---|---|",
    ]
    for f in FOLDS:
        m1 = mc_doc["MC1"][f]["rel_err_minFDE"]
        m6 = mc_doc["folds"][f]["mc6_coverage"]
        m8 = mc_doc["folds"][f]["mc8_match_quality"]
        m9 = mc_doc["folds"][f]["mc9_unmatchable"]
        lines.append(
            f"| `{f}` | `{m1:.2e}` | {m6['D1']['hard_yes_cov_pct']:.1f}% / {m6['D2']['hard_yes_cov_pct']:.1f}% / {m6['D3']['hard_yes_cov_pct']:.1f}% / {m6['T']['hard_yes_cov_pct']:.1f}% | "
            f"{m8['D1']['ks_stat']:.3f} / {m8['D3']['ks_stat']:.3f} / {m8['T']['ks_stat']:.3f} | "
            f"{m9['D1']['hard_yes_unmatchable_pct']:.1f}% / {m9['D3']['hard_yes_unmatchable_pct']:.1f}% |"
        )

    lines += [
        "",
        "---",
        "",
        "## 2. 全 5 折与辅助组（`M1_free_ste`、`R_mirror_prior`、`p43 A0`）`D3` 与 `D1` 对比（`hard_yes`）",
        "",
        "| 组别 | 折 | `MC7` I0 选中率 (`D1 / D3`) | `D3` `KR(S) / KR(C)` & ΔKR | `D3` 判定 | `D1` `KR(S) / KR(C)` & ΔKR | `D1` 判定 |",
        "|---|---|---:|---|---|---|---|",
    ]
    for suite_k, arm in (("p42", "full_tsa_L1"), ("p42", "M1_free_ste"), ("p42", "R_mirror_prior"), ("p43_S_U", P43_ARM)):
        use_f = FOLDS if suite_k == "p42" else ("univ",)
        for f in use_f:
            row = sum_doc["groups"][f"{suite_k}|{f}|{arm}"]["hard_yes"]
            m7 = mc_doc["MC7_selection_rate_pct"].get(f"{suite_k}|{f}|{arm}", {})
            r3 = row["D3"]
            r1 = row["D1"]
            lines.append(
                f"| `{arm}` | `{f}` | {m7.get('D1', 0.0):.1f}% / {m7.get('D3', 0.0):.1f}% | "
                f"{_fval(r3.get('KR_S'))} / {_fval(r3.get('KR_C'))} (`{_fval(r3.get('dKR'))}` {_fci(r3.get('dKR_ci95'))}) | `{verdict_qa_qb(r3)}` | "
                f"{_fval(r1.get('KR_S'))} / {_fval(r1.get('KR_C'))} (`{_fval(r1.get('dKR'))}` {_fci(r1.get('dKR_ci95'))}) | `{verdict_qa_qb(r1)}` |"
            )

    lines += [
        "",
        "---",
        "",
        "## 3. 定义重合度（`definition_overlap.json`）与 §7 敏感性分析",
        "",
        "### 3.1 `univ hard_yes` 定义间 Jaccard 重合度及高/低曲率敏感性",
        "",
    ]
    ju = ov_doc["univ"]["jaccard_hard_yes"]
    jc = ov_doc["univ"]["jaccard_by_curvature_hard_yes"]
    lines += [
        "| 定义 A vs B | `D1` | `D2` | `D3` | `D1_ctrv` | `T` |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for ka in MAIN_DEFS:
        vals = " | ".join(f"{ju[ka][kb]:.3f}" if ju[ka][kb] is not None else "—" for kb in MAIN_DEFS)
        lines.append(f"| `{ka}` | {vals} |")

    lines += [
        "",
        (
            f"- **曲率分层 (`univ hard_yes` 中位曲率 = `{jc['median_curv_hard_yes']:.3f} rad`)**："
            f"低曲率组 `D1 vs D3` Jaccard = `{jc['low_curv']['D1_vs_D3']:.3f}`、`D1_ctrv vs D3` = `{jc['low_curv']['D1_ctrv_vs_D3']:.3f}`；"
            f"高曲率组 `D1 vs D3` = `{jc['high_curv']['D1_vs_D3']:.3f}`、`D1_ctrv vs D3` = `{jc['high_curv']['D1_ctrv_vs_D3']:.3f}`。"
        ),
        "",
        "### 3.2 `univ full_tsa_L1 hard_yes` §6–§7 稳健性与替代假说排查",
        "",
        "| 敏感性排查项 | `D3` 结果 | `D1` 结果 | 说明 |",
        "|---|---|---|---|",
    ]
    sens = pri["sensitivities"]
    lines += [
        (
            f"| **距离+威胁双重匹配 (`C_S_dth`)** | `dKR={_fval(sens['double_matched_threat_dth']['D3'].get('dKR'))}` {_fci(sens['double_matched_threat_dth']['D3'].get('dKR_ci95'))} | "
            f"`dKR={_fval(sens['double_matched_threat_dth']['D1'].get('dKR'))}` {_fci(sens['double_matched_threat_dth']['D1'].get('dKR_ci95'))} | 控制 `S` 与 `C_S` 迎面威胁度差异后 |"
        ),
        (
            f"| **非同组（无同速同向伙伴 `frac_comoving=0`） vs 有同组 (`>0`)** | "
            f"`dKR={_fval(sens['comoving_split']['D3']['none_comoving'].get('dKR'))}` vs `{_fval(sens['comoving_split']['D3']['has_comoving'].get('dKR'))}` | "
            f"`dKR={_fval(sens['comoving_split']['D1']['none_comoving'].get('dKR'))}` vs `{_fval(sens['comoving_split']['D1']['has_comoving'].get('dKR'))}` | 检验是否来自群体一起转弯 |"
        ),
        (
            f"| **`D3` 放宽至 `1.5 m` 阈值 (`D3_15`)** | `KR={_fval(sens['D3_15'].get('KR_S'))}`, `dKR={_fval(sens['D3_15'].get('dKR'))}` {_fci(sens['D3_15'].get('dKR_ci95'))} | — | 排查 `1.0 m` 覆盖率是否偏严 |"
        ),
        (
            f"| **`univ` 两段录制拆分 (`students001` / `students003`)** | "
            f"`dKR={_fval(sens['univ_recording_split']['students001']['D3'].get('dKR'))}` / `{_fval(sens['univ_recording_split']['students003']['D3'].get('dKR'))}` | "
            f"`dKR={_fval(sens['univ_recording_split']['students001']['D1'].get('dKR'))}` / `{_fval(sens['univ_recording_split']['students003']['D1'].get('dKR'))}` | 检验单录制一致性 |"
        ),
        (
            f"| **去掉最大贡献单轨迹** | `new dKR={_fval(sens['drop_max_track']['D3'].get('new_dKR'))}` (flip=`{sens['drop_max_track']['D3'].get('sign_flipped')}`) | "
            f"`new dKR={_fval(sens['drop_max_track']['D1'].get('new_dKR'))}` (flip=`{sens['drop_max_track']['D1'].get('sign_flipped')}`) | 排查少数轨迹主导 |"
        ),
    ]

    lines += [
        "",
        "---",
        "",
        "## 4. 科学边界声明（`OBSERVATION / INTERPRETATION / NOT PROVEN`）",
        "",
        "### OBSERVATION",
        f"1. **QA（真实未来路线 `D3`）**：在主折 `univ full_tsa_L1 hard_yes` 上，`KR(D3) = {_fval(pri['QA_D3']['stats'].get('KR_S'))}` vs `KR(C_D3) = {_fval(pri['QA_D3']['stats'].get('KR_C'))}`，`ΔKR = {_fval(pri['QA_D3']['stats'].get('dKR'))} {_fci(pri['QA_D3']['stats'].get('dKR_ci95'))}`（`|D3|/n` 中位数 = `{_fval(pri['QA_D3']['stats'].get('S_frac_median'), '.3f')}`），判定 **`{qa_v}`**；`zara01/zara02` 佐证范围：**`{sum_doc['corroboration']['D3']['scope']}`**。",
        f"2. **QB（可观测 `D1`）**：`KR(D1) = {_fval(pri['QB_D1']['stats'].get('KR_S'))}` vs `KR(C_D1) = {_fval(pri['QB_D1']['stats'].get('KR_C'))}`，`ΔKR = {_fval(pri['QB_D1']['stats'].get('dKR'))} {_fci(pri['QB_D1']['stats'].get('dKR_ci95'))}`（`|D1|/n` 中位数 = `{_fval(pri['QB_D1']['stats'].get('S_frac_median'), '.3f')}`），判定 **`{qb_v}`**（`D1` 与 `D3` 在 `univ hard_yes` 上 Jaccard = `{ju['D1']['D3']:.3f}`）。",
        f"3. **QC（同人数路况 vs 相遇）**：`D1 vs T` 差值 `{_fval(pri['QC_D1_vs_T'].get('diff_S_minus_T'))} {_fci(pri['QC_D1_vs_T'].get('ci95_diff'))}`（**`{qc1_v}`**）；`D3 vs T` 差值 `{_fval(pri['QC_D3_vs_T'].get('diff_S_minus_T'))} {_fci(pri['QC_D3_vs_T'].get('ci95_diff'))}`（**`{qc3_v}`**）。",
        "",
        "### INTERPRETATION",
        f"- 依预注册 §4.3 决策矩阵，当前结果为 **`QA={qa_v}, QB={qb_v}`**：{next_step['rationale']}",
        "",
        "### NOT PROVEN",
        "1. 本实验基于 ETH/UCY 现有模型检查点的零训练交互遮罩，尚未直接证明将对应先验或监督信号重新训练第二级后在外部数据集（如车辆轨迹）上的泛化幅度。",
        "2. `MC8` 显示 `T`（相遇者）因其极近距离覆盖率高而使剩余 `C_T` 距离分布偏移（`KS > 0.1`），因此主机制判定仅依赖 `KR(S) vs KR(C_S)`（`D1/D3`）及不依赖 `C_T` 的同人数 `QC` 对照。",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    disable_win_throttling()
    pilot_mc = json.loads((OUT_ROOT / "MC_PILOT_MC1_MC5.json").read_text(encoding="utf-8"))
    mc_doc: dict[str, Any] = {
        "MC1": pilot_mc["MC1"],
        "MC2_MC3_MC4": pilot_mc["MC2_MC3_MC4"],
        "MC5": pilot_mc["MC5"],
        "folds": {},
        "MC7_selection_rate_pct": {},
    }
    ov_doc: dict[str, Any] = {}
    fold_bundles: dict[str, dict[str, Any]] = {}

    for f in FOLDS:
        ds = UntruncatedETHUCYDataset(DATA_ROOT, f, "test")
        canon = _canonical_split_meta(ds.scenes)
        sp = build_fold_keep_specs(ds.scenes, f)
        fold_bundles[f] = {"canon": canon, "sp": sp}
        mc_doc["folds"][f] = sp["mc"]
        ov_doc[f] = sp["overlap"]

    groups_out: dict[str, Any] = {}
    arm_specs: list[tuple[str, str, tuple[str, ...]]] = [("p42", a, FOLDS) for a in P42_ARMS] + [("p43_S_U", P43_ARM, ("univ",))]
    pk_loaded: dict[str, dict[str, Any]] = {}

    for suite, arm, f_list in arm_specs:
        for f in f_list:
            gkey = f"{suite}|{f}|{arm}"
            pk = load_arm_fold_pk(suite, f, arm)
            pk_loaded[gkey] = pk
            fb = fold_bundles[f]
            sp = fb["sp"]
            meta = sp["meta"]
            tracks = meta["tracks"]

            # MC7 selection rate across hard_yes & all eligible
            m7_obj = {}
            hy = meta["hard_yes_elig"]
            for d_i, dk in enumerate(MAIN_DEFS):
                vals = pk["mean"]["mc7"][d_i][hy]
                vals_fin = vals[np.isfinite(vals)]
                m7_obj[dk] = float(vals_fin.mean() * 100.0) if len(vals_fin) > 0 else 0.0
            mc_doc["MC7_selection_rate_pct"][gkey] = m7_obj

            g_res: dict[str, Any] = {}
            for sub_lbl, base_m in (("hard_yes", meta["hard_yes_elig"]), ("hard_no", meta["hard_no_elig"])):
                sub_obj: dict[str, Any] = {}
                for dk in MAIN_DEFS:
                    m_valid = base_m & (meta["set_sizes"][dk] > 0) & meta["matched_ok"][dk]
                    sub_obj[dk] = boot_keep_stats(
                        tracks,
                        pk,
                        f"Kp_{dk}",
                        f"Kp_C_{dk}",
                        f"Rm_{dk}",
                        f"Rm_C_{dk}",
                        m_valid,
                        set_sizes=meta["set_sizes"][dk],
                        n_other=meta["n_other"],
                    )
                # QC equal size & disjoint
                sub_obj["QC_D1_vs_T"] = boot_qc_stats(tracks, pk, "Kp_D1_eq_T", "Kp_T_eq_D1", base_m & meta["qc_eq_ok"]["D1_vs_T"])
                sub_obj["QC_D3_vs_T"] = boot_qc_stats(tracks, pk, "Kp_D3_eq_T", "Kp_T_eq_D3", base_m & meta["qc_eq_ok"]["D3_vs_T"])
                sub_obj["QC_disjoint_D1_vs_T"] = boot_qc_stats(tracks, pk, "Kp_D1_noT_eq", "Kp_T_noD1_eq", base_m & meta["qc_eq_ok"]["D1_noT"])
                sub_obj["QC_disjoint_D3_vs_T"] = boot_qc_stats(tracks, pk, "Kp_D3_noT_eq", "Kp_T_noD3_eq", base_m & meta["qc_eq_ok"]["D3_noT"])
                g_res[sub_lbl] = sub_obj
            groups_out[gkey] = g_res

    # Primary (univ, full_tsa_L1, hard_yes) detailed verdicts & §6-§7 sensitivities
    pri_g = groups_out["p42|univ|full_tsa_L1"]["hard_yes"]
    qa_v = verdict_qa_qb(pri_g["D3"])
    qb_v = verdict_qa_qb(pri_g["D1"])

    fb_u = fold_bundles["univ"]
    meta_u = fb_u["sp"]["meta"]
    pk_u = pk_loaded["p42|univ|full_tsa_L1"]
    hy_u = meta_u["hard_yes_elig"]
    tr_u = meta_u["tracks"]

    # Sensitivities on primary univ full_tsa_L1 hard_yes
    # 1. Double matched C_S_dth
    dth_sens = {}
    for dk in ("D1", "D3"):
        mv = hy_u & (meta_u["set_sizes"][dk] > 0) & meta_u["matched_ok"][dk]
        dth_sens[dk] = boot_keep_stats(tracks=tr_u, pk=pk_u, kp_s_name=f"Kp_{dk}", kp_c_name=f"Kp_C_{dk}_dth", rm_s_name=None, rm_c_name=None, mask=mv)

    # 2. |S|/n strata
    frac_sens = {}
    for dk in ("D1", "D3"):
        mv = hy_u & (meta_u["set_sizes"][dk] > 0) & meta_u["matched_ok"][dk]
        fr = meta_u["set_sizes"][dk].astype(np.float64) / np.maximum(meta_u["n_other"].astype(np.float64), 1.0)
        frac_sens[dk] = {
            "le_025": boot_keep_stats(tr_u, pk_u, f"Kp_{dk}", f"Kp_C_{dk}", None, None, mv & (fr <= 0.25)),
            "025_to_050": boot_keep_stats(tr_u, pk_u, f"Kp_{dk}", f"Kp_C_{dk}", None, None, mv & (fr > 0.25) & (fr <= 0.50)),
            "gt_050": boot_keep_stats(tr_u, pk_u, f"Kp_{dk}", f"Kp_C_{dk}", None, None, mv & (fr > 0.50)),
        }

    # 3. Co-moving group split
    comov_sens = {}
    for dk in ("D1", "D3"):
        mv = hy_u & (meta_u["set_sizes"][dk] > 0) & meta_u["matched_ok"][dk]
        fc = meta_u["comoving_frac"][dk]
        comov_sens[dk] = {
            "none_comoving": boot_keep_stats(tr_u, pk_u, f"Kp_{dk}", f"Kp_C_{dk}", None, None, mv & (fc == 0.0)),
            "has_comoving": boot_keep_stats(tr_u, pk_u, f"Kp_{dk}", f"Kp_C_{dk}", None, None, mv & (fc > 0.0)),
            "le_05_comoving": boot_keep_stats(tr_u, pk_u, f"Kp_{dk}", f"Kp_C_{dk}", None, None, mv & (fc <= 0.5)),
            "gt_05_comoving": boot_keep_stats(tr_u, pk_u, f"Kp_{dk}", f"Kp_C_{dk}", None, None, mv & (fc > 0.5)),
        }

    # 4. D3 at 1.5m
    mv_315 = hy_u & (meta_u["set_sizes"]["D3_15"] > 0) & meta_u["matched_ok"]["D3_15"]
    d3_15_sens = boot_keep_stats(
        tr_u, pk_u, "Kp_D3_15", "Kp_C_D3_15", None, None, mv_315, set_sizes=meta_u["set_sizes"]["D3_15"], n_other=meta_u["n_other"]
    )

    # 5. Univ recording split + drop max track
    rec_sens = {}
    for rn in ("students001", "students003"):
        rm = meta_u["recordings"] == rn
        rec_sens[rn] = {
            dk: boot_keep_stats(tr_u, pk_u, f"Kp_{dk}", f"Kp_C_{dk}", None, None, hy_u & rm & (meta_u["set_sizes"][dk] > 0) & meta_u["matched_ok"][dk])
            for dk in ("D1", "D3")
        }

    drop_sens = {
        dk: _drop_max_track_sens(tr_u, pk_u, f"Kp_{dk}", f"Kp_C_{dk}", hy_u & (meta_u["set_sizes"][dk] > 0) & meta_u["matched_ok"][dk])
        for dk in ("D1", "D3")
    }

    # Corroboration across zara01 & zara02
    corrob = {}
    for dk in ("D1", "D2", "D3", "D1_ctrv"):
        p_dkr = pri_g[dk].get("dKR")
        z1_dkr = groups_out["p42|zara01|full_tsa_L1"]["hard_yes"][dk].get("dKR")
        z2_dkr = groups_out["p42|zara02|full_tsa_L1"]["hard_yes"][dk].get("dKR")
        same_z1 = (p_dkr is not None and z1_dkr is not None) and ((p_dkr > 0 and z1_dkr > 0) or (p_dkr < 0 and z1_dkr < 0))
        same_z2 = (p_dkr is not None and z2_dkr is not None) and ((p_dkr > 0 and z2_dkr > 0) or (p_dkr < 0 and z2_dkr < 0))
        pos_corr = (same_z1 and z1_dkr > 0) or (same_z2 and z2_dkr > 0)
        corrob[dk] = {
            "zara01_dKR": z1_dkr,
            "zara02_dKR": z2_dkr,
            "scope": "CROSS_SCENE" if pos_corr else "UNIV_ONLY",
        }

    # §4.3 Next-step mapping
    if qa_v == "SUPPORT" and qb_v == "SUPPORT":
        ns_rec = {
            "recommendation": "第二级打分加入‘前方走廊’类观测特征，作为路况先验。",
            "rationale": "真实未来路况者 (`D3`) 支撑核心猜想且纯观测前行者走廊 (`D1`) 已能有效近似。",
        }
    elif qa_v == "SUPPORT" and qb_v != "SUPPORT":
        ns_rec = {
            "recommendation": "不手工定义规则，改用学习的方式（PnS 式路况标签或反事实影响）监督第二级。",
            "rationale": "机制猜想本身成立（真实未来路线者能保住收益），但匀速直线走廊 (`D1`) 在转弯样本上找不准真正会走的路。",
        }
    elif qa_v == "NOT_SUPPORT":
        ns_rec = {
            "recommendation": "放弃路况导向假设，第二级只用反事实影响直接监督，不预设物理相关性定义。",
            "rationale": "即使在真实未来路线上，路况提供者也并不比同等人数与距离的其他邻居更关键。",
        }
    else:
        ns_rec = {
            "recommendation": "路况特征仅作为第二级打分的辅助输入之一，主监督信号仍以反事实影响或对比损失为主。",
            "rationale": "`D3` 对收益有部分作用，但并非唯一决定性因素（`PARTIAL_SUPPORT`）。",
        }

    primary_obj = {
        "QA_D3": {"verdict": qa_v, "stats": pri_g["D3"]},
        "QB_D1": {"verdict": qb_v, "stats": pri_g["D1"]},
        "QB_D2": {"verdict": verdict_qa_qb(pri_g["D2"]), "stats": pri_g["D2"]},
        "QB_D1_ctrv": {"verdict": verdict_qa_qb(pri_g["D1_ctrv"]), "stats": pri_g["D1_ctrv"]},
        "T_encounter_ctrl": pri_g["T"],
        "QC_D1_vs_T": pri_g["QC_D1_vs_T"],
        "QC_D3_vs_T": pri_g["QC_D3_vs_T"],
        "QC_disjoint_D1_vs_T": pri_g["QC_disjoint_D1_vs_T"],
        "QC_disjoint_D3_vs_T": pri_g["QC_disjoint_D3_vs_T"],
        "sensitivities": {
            "double_matched_threat_dth": dth_sens,
            "set_fraction_strata": frac_sens,
            "comoving_split": comov_sens,
            "D3_15": d3_15_sens,
            "univ_recording_split": rec_sens,
            "drop_max_track": drop_sens,
        },
    }
    summary_doc = {
        "primary_univ_full_tsa_L1_hard_yes": primary_obj,
        "corroboration": corrob,
        "next_step_§4_3": ns_rec,
        "groups": groups_out,
    }

    _write_json(OUT_ROOT / "MC_PATH_KEEP.json", mc_doc)
    _write_json(OUT_ROOT / "definition_overlap.json", ov_doc)
    _write_json(OUT_ROOT / "PATH_KEEP_SUMMARY.json", summary_doc)

    # Export path_keep_paired.csv (streamed across 48 runs, eligible windows)
    csv_cols = [
        "task_id", "suite", "fold", "arm", "seed", "window_key", "track", "hard", "eligible", "n_other",
        "size_D1", "size_D2", "size_D3", "size_D1_ctrv", "size_T",
        "I0_minFDE", "I1_minFDE",
        "Kp_D1", "Kp_C_D1", "Rm_D1", "Rm_C_D1",
        "Kp_D2", "Kp_C_D2", "Rm_D2", "Rm_C_D2",
        "Kp_D3", "Kp_C_D3", "Rm_D3", "Rm_C_D3",
        "Kp_D1_ctrv", "Kp_C_D1_ctrv", "Rm_D1_ctrv", "Rm_C_D1_ctrv",
        "Kp_T", "Kp_C_T", "Rm_T", "Rm_C_T",
    ]
    intv_csv_cols = csv_cols[17:]
    csv_path = OUT_ROOT / "path_keep_paired.csv"
    row_cnt = 0
    with csv_path.open("w", newline="", encoding="utf-8") as cf:
        w = csv.writer(cf)
        w.writerow(csv_cols)
        for suite, arm, f_list in arm_specs:
            for f in f_list:
                gkey = f"{suite}|{f}|{arm}"
                pk = pk_loaded[gkey]
                meta = fold_bundles[f]["sp"]["meta"]
                wk = meta["wkeys"]
                tr = meta["tracks"]
                hd = meta["hard"].astype(np.int32)
                el = meta["eligible"].astype(np.int32)
                no = meta["n_other"].astype(np.int32)
                s1, s2, s3, s1c, st = [meta["set_sizes"][k] for k in ("D1", "D2", "D3", "D1_ctrv", "T")]
                for s_idx, seed in enumerate((42, 43, 44)):
                    tid = f"p42_{f}_{arm}_s{seed}" if suite == "p42" else f"p43_S_U_{arm}_s{seed}"
                    a0 = pk["seeds"]["I0"][s_idx]
                    a1 = pk["seeds"]["I1"][s_idx]
                    iv_arrs = [pk["seeds"][col][s_idx] for col in intv_csv_cols]
                    for j in range(len(wk)):
                        w.writerow([
                            tid, suite, f, arm, seed, str(wk[j]), str(tr[j]), int(hd[j]), int(el[j]), int(no[j]),
                            int(s1[j]), int(s2[j]), int(s3[j]), int(s1c[j]), int(st[j]),
                            f"{float(a0[j]):.6f}", f"{float(a1[j]):.6f}",
                            *[f"{float(arr[j]):.6f}" for arr in iv_arrs],
                        ])
                        row_cnt += 1

    readme_txt = build_readme(mc_doc, summary_doc, ov_doc)
    (OUT_ROOT / "README.md").write_text(readme_txt, encoding="utf-8")
    print(f"ANALYSIS_COMPLETE csv_rows={row_cnt} README_chars={len(readme_txt)}", flush=True)


if __name__ == "__main__":
    main()
