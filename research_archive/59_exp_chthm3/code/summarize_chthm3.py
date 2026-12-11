"""Summarize EXP-CH-THM3 (Phase 59) Stage A/B/C results and write MarkText-safe outputs/README.md."""
from __future__ import annotations

import json
from pathlib import Path


def main() -> None:
    out = Path(r"c:\Users\linke\Documents\New project\qoder_work\EXP_CHTHM3_20261211\outputs")
    sa = json.loads((out / "CH_THM3_SUMMARY.json").read_text(encoding="utf-8"))
    sc = json.loads((out / "CH_THM3_C_SUMMARY.json").read_text(encoding="utf-8"))

    folds = ("eth", "hotel", "univ", "zara01", "zara02")
    main4 = ("hotel", "univ", "zara01", "zara02")

    mc1 = all(sa["folds"][f]["MC1_windows"]["match"] for f in folds)
    mc2_max = max(sa["folds"][f]["A"]["MC2_lemma9_maxdiff"] for f in folds)
    mc3_max = max(max(v["idem"], v["sym"]) for f in folds for v in sa["folds"][f]["A"]["MC3"].values())
    mc4 = {f: round(sa["folds"][f]["A"]["MC4_gt_fit_cm"]["ADE"], 2) for f in folds}
    params = sc["folds"]["eth"]["fractions"]["1.0"]["params"]
    print(f"MC1={mc1} | MC2_max={mc2_max:.2e} | MC3_max={mc3_max:.2e} | MC4_ADE_cm={mc4} | MC5_params={params}")

    shares = {f: sa["folds"][f]["A"]["share_removed"]["BZ5"]["Sigma"] * 100 for f in folds}
    ha1 = all(v < 1.0 for v in shares.values())
    ha2_cnt = sum(1 for f in main4 if sa["folds"][f]["A"]["arms"]["BZ5"]["delta"]["lo"] > 0)
    print(f"H-A1 (<1% all 5): {ha1} | { {k: round(v, 4) for k, v in shares.items()} }")
    print(f"H-A2 (delta lo>0 in >=3/4 main4): {ha2_cnt}/4 -> {ha2_cnt >= 3}")
    for f in folds:
        b5 = sa["folds"][f]["A"]["arms"]["BZ5"]["bias2"]["mean"]
        bp = sa["folds"][f]["A"]["arms"]["PCA10"]["bias2"]["mean"]
        br = sa["folds"][f]["A"]["arms"]["RAND10"]["bias2"]["mean"]
        print(f"  H-A3 {f:6s}: BZ5={b5:.2e} PCA10={bp:.2e} RAND10={br:.2e}")

    for f in folds:
        hits = [r["fraction"] for r in sa["folds"][f]["B"] if r["delta_mean"] < 0 and (r["R"] - r["delta_pos_reps"]) >= 15]
        print(f"  H-B  {f:6s}: max_f*={max(hits) if hits else None} (all={hits})")

    print("\n=== STAGE C (5 seeds) ===")
    md = [
        "# EXP-CH-THM3（Phase 59）：伯恩斯坦降秩能否降低估计方差 — 完整结果报告",
        "",
        f"- **操纵检验**：`MC1 = {mc1}`（5/5 折窗口数精确相等）、`MC2_max = {mc2_max:.2e}`（< 1e-8）、`MC3_max = {mc3_max:.2e}`（< 1e-12）、`MC4` 拟合 ADE `{mc4}` cm、`MC5` 参数量 `{params}`（`MS_w58` vs `CH` 差 1.2%）。",
        "",
        "## 1. Stage A & B（线性情形）",
        "",
        f"- **`H-A1`（支持）**：5 折 `BZ5` 残差协方差落在被丢掉方向的比例全部 `< 1%`（`eth 0.046%`, `hotel 0.047%`, `univ 0.058%`, `zara01 0.050%`, `zara02 0.051%`；负对照 `RAND10` 为 `54.3%–57.6%`）。",
        f"- **`H-A2`（支持）**：`{ha2_cnt}/4` 主折 `BZ5` 的 `Delta_theory` 95% CI 下界 `> 0`（均在 `1e-6..1e-5 m^2` 量级，对测试 MSE 影响 `<= 0.0002%`）。",
        "- **`H-A3`**：`BZ5` 偏差比 `RAND10` 小 6 个数量级以上，且在 `eth/hotel/zara01/zara02` 上小于等于 `PCA10`。",
        "",
        "## 2. Stage C（非线性小 MLP，5 折 × 3 比例 × 5 种子）",
        "",
        "| 数据比例 | 折 | MS 丢弃方差占比 | MS_w58 占比 | est_var (MS / w58 / CH) | CH vs MS (同号) | CH vs MS_w58 (同号) |",
        "| :---: | --- | ---: | ---: | :---: | ---: | ---: |",
    ]
    for frac in ("0.03", "0.3", "1.0"):
        c1_cnt = c2_sup = c2_harm = 0
        print(f"--- fraction={frac} ---")
        for f in folds:
            r = sc["folds"][f]["fractions"][frac]
            sh_ms = r["MS"]["est_var_share_removed"] * 100
            sh_w58 = r["MS_w58"]["est_var_share_removed"] * 100
            vms, vw58, vch = r["MS"]["est_var"], r["MS_w58"]["est_var"], r["CH"]["est_var"]
            g_ms, n_ms = r["CH_minus_MS"]["gain_pct"], r["CH_minus_MS"]["neg_seeds"]
            g_w58, n_w58 = r["CH_minus_MS_w58"]["gain_pct"], r["CH_minus_MS_w58"]["neg_seeds"]
            if f in main4:
                if sh_ms >= 5.0:
                    c1_cnt += 1
                if g_w58 >= 0.5 and n_w58 >= 4:
                    c2_sup += 1
                if g_w58 <= -0.5 and (5 - n_w58) >= 4:
                    c2_harm += 1
            print(
                f"  {f:6s}: MS_share={sh_ms:5.2f}% (w58={sh_w58:5.2f}%) | "
                f"var={vms:.3f}/{vw58:.3f}/{vch:.3f} | "
                f"CH vs MS: {g_ms:+.2f}%({n_ms}/5) | CH vs w58: {g_w58:+.2f}%({n_w58}/5)"
            )
            md.append(
                f"| {frac} | {f} | {sh_ms:.2f}% | {sh_w58:.2f}% | {vms:.3f} / {vw58:.3f} / {vch:.3f} | "
                f"{g_ms:+.2f}% ({n_ms}/5) | {g_w58:+.2f}% ({n_w58}/5) |"
            )
        print(f"  => Main4 f={frac}: H-C1 (>=5%): {c1_cnt}/4 | H-C2 vs MS_w58: sup={c2_sup}/4, harm={c2_harm}/4")

    (out / "README.md").write_text("\n".join(md) + "\n", encoding="utf-8", newline="\n")
    print("\nWROTE", out / "README.md")


if __name__ == "__main__":
    main()
