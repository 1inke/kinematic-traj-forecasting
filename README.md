# Kinematic Trajectory Forecasting (`f16-research`)

Versioned research codebase, protocol governance, independent audit suite, and phase-organized experimental archive for multimodal kinematic pedestrian trajectory forecasting.

> **Repository Sync Policy**: Tracked code, configuration manifests, documentation, and metric archives mirror the GitHub repository (`1inke/kinematic-traj-forecasting`), excluding raw datasets and binary model weights. Recent archives additionally retain compact, checksum-verified per-window analysis arrays for independent CPU aggregate reanalysis.

## Bezier endpoint set diagnostics for O1–O4 screening (EXP-P5-DIAG, 2026-12-11)

- **Phase 60（`EXP-P5-DIAG`，Stage A 25 份本地 `F0` `METRICS.npz` + Stage B Kaggle Dual-T4 5 折 `MODES.npz` 导出，`D-O3 CLOSE`、`D-O1/O2 仅作对照`、`D-O4-ADE MOTIVATED`、`D-Q5 MIXED`）**：`MC-A1..A3` 与 `MC-B2..B6` 全通（`MC-B5` 地板 ADE `1.85 cm`、`MC-B6 = 100%`）。**`D-O3` 彻底关闭**：18 个学习模式 P5 两两距离 `< 0.4 m` 占比仅 **`0.000%–0.011%`**（最近邻 `P10 = 0.536–0.721 m`），无终点重合问题；**`D-O1/O2` 不单独立项**：同路径 FDE 差 `B1 = 11.7%–22.4%`，但 FDE 胜者 ADE 代价 `B2 = 9.2%–14.1%` 远超 `5%` 护栏；**`D-O4-ADE` 极强动机**：给定预测终点 P5 后，即使对保守 ADE 胜者 `k_A`，最优 P1–P4 补全相对余量中位数达 **`57.2%–72.3%`**（`k_F` `60.8%–75.9%`），且仅修正 `k_F` 终点即给 `minADE` 带来 **`+21.5%..+26.6%`** 上限（`B5`）；`A4` 运动组纵向误差占比 `45.9%–51.8%`（速度/方向混合）。 [报告与复核](research_archive/60_exp_p5diag_v22s/) · [状态](research_archive/60_exp_p5diag_v22s/STATUS.json)

## Reduced-rank variance check for anchored Bernstein subspace (EXP-CH-THM3, 2026-12-11)

- **Phase 59（`EXP-CH-THM3`，Stage A+B 5 折线性分解 + Stage C 225 次小 MLP 全量，`MC1–MC5` 全过，`H-A1/A2` 成立，`H-C1/C2` 不成立）**：检验 Continuous Horizon 定理 3 能否论证“伯恩斯坦降秩降低估计方差”。线性情形 `BZ5` 残差协方差落在被丢掉方向的比例仅 **`0.046%–0.058%`**（负对照 `RAND10` `54.3%–57.6%`），对测试 MSE 影响 `<= 0.0002%`；非线性小 MLP（5 折 × 3 比例 × 5 种子）下 `MS` 丢弃方差占比仅在 `f=0.03` 有 `2/4` 主折 `>= 5%`，在 `f=0.3 / 1.0` 均为 `0/4`（全数据 `1.16%–1.77%`），容量对齐 `CH vs MS_w58` 全数据等效（`-0.21%..+0.30%`）、小数据偏负（`-2.77%..-2.32%`），且总估计方差未降。放弃“降秩降方差提精度”口径，保留“过滤被 `jerk` 放大的少量高频成分”平滑性定位。 [报告与复核](research_archive/59_exp_chthm3/) · [状态](research_archive/59_exp_chthm3/STATUS.json)

## Whitened and speed-scaled increment control points (EXP-BZ-WHT, 2026-12-11)

- **Phase 58（`EXP-BZ-WHT`，`200/200 PASS`，`mc_all_pass = True`，`H-W1 INCONCLUSIVE`，`H-W1-opt OPT_BETTER=False/FASTER=False`，`H-W2 INCONCLUSIVE`，`H-W2-aniso SUPPORTED`，`H-W3 INCONCLUSIVE`，最优臂 `F_swht` `Macro5 = 0.2041 / 0.3451`）**：Stage 0 本地拟合（25 份 `WHITEN_*.json`，`cond_head = 1.000`，`OK`）与 RTX 5070 预检（修复 `whiten_modes.py:218` CUDA 设备错配）通过后，单一后端 Colab L4（4 并发）完成 Stage T1（6 臂 × 5 折 × 5 种子 = 150 runs）并因满足 §4.2 条件无缝续跑 Stage T2（`F_swht`、`C1_swht_iso` = 50 runs）。`MC-W1/W3/W4/W5` 与 `MC-REPRO`（`F0 0.24%`、`A0_N2 0.30%`、`C1_inc 1.99%`）全通。核心结论：**全局白化未带来精度或训练损失收益**——`H-W1`（`C1_wht vs C1_inc`）偏负（`Macro4 -0.97% CI[-1.52%, -0.41%] z=-1.29`，`zara02 -2.83%`），`H-W1-opt` 5/5 折 ep40 `v2b` 均略高于对照（`-0.70%`）、收敛均 `NOT_REACHED`（仅种子方差比 `0.454`，CI 跨 1），`H-W4` 条件数改善与收益呈负相关（Spearman `-0.70`），`H-W3`（`F_wht vs F0`）等价（`-0.02%`），按 §5 决策树**保留现行增量头 `CumsumLinear`**；无先验按速度缩放 `H-W2` 偏负（`-0.80%`）且各向同性显著优于各向异性（`H-W2-aniso +1.61% z=+3.51`），但有先验 B 族的 **`F_swht`** 相对 `F0` 5/5 折全正、5/5 成对种子全胜（`Macro4 +0.58% CI[+0.11%, +1.08%] z=+1.13`，`eth +2.30% z=+3.17` 首次压至 `0.5970`，`Macro5 = 0.2041 / 0.3451`），同后端 `H-W5` 相对 `A0_N2` 达 **`Macro4 +2.89% z=+4.25`、`Macro5 +6.45% z=+4.64`、`jerk_p95` 降 `3.5×`（`1.296 vs 4.530`）**。 [报告与复核](research_archive/58_exp_bzwht_v22s/) · [状态](research_archive/58_exp_bzwht_v22s/STATUS.json)

## Physics hypothesis modes (18+2) and confirmation round (EXP-BZ-PHYS, 2026-12-10)

- **Phase 57（`EXP-BZ-PHYS`，`325/325 PASS`，`mc_all_pass = True`，`H-P1b SUPPORTED`，`H-P1a INCONCLUSIVE`，`H-P3 SUPERIOR`，`H-P4 NOISE_COMPATIBLE`，`H-IB DROP_IB`，终版选择 `C3phi_inc_N2_P2`）**：Stage 0 零训练上限通过（`GO`：`C1_inc +7.72%`、`A0 +7.56%`）后，Kaggle Dual-T4（`100/100`）、Colab T4（`135/135`）与本机 RTX 5070（`90/90`）协同完成 13 臂（原 12 臂 + 门控先验叠加物理模式臂 `C3phi_inc_N2_P2`）× 5 折 × 5 确认种子（`47..51`）及 `+2 cm` 测试加噪评估。`MC-P1/P3/P4/P5/P6/K18/L/E/N` 与 `MC-REPRO`（4/4 对照 5 折全过）全通。核心结论：**`H-P1b`（`A0_P2 vs A0`）`SUPPORTED`**（`Macro4 +3.74% CI[+2.12%, +5.04%] z=+13.96`，`0.2936 → 0.2826`，零退步折）；**`H-P1a`（`C1inc_P2 vs C1_inc`）** `Macro4 +3.02% CI[+1.32%, +4.37%] z=+3.97`（`hotel +10.42%` / `zara02 +7.29%` / `eth +4.65%` / `univ +1.50%`），仅因 `zara01 -3.17%` 单折护栏判 `INCONCLUSIVE`，机制拆解 `H-P1-iso` 为 `physics_added (+6.27%) + learned_removed (-3.25%)`；**`H-P3`（`C1inc_P2 vs C3phi_inc_N2`）`SUPERIOR`**（`+2.09% z=+3.23`）；**`H-P4`** 与观测噪声兼容（`+1.20% / +0.22%`，零 UCY 退步）且 **`C1inc_P2_N2`** 满足 `+2 cm` 鲁棒（`+0.97 pp`）；**`H-IB`（`C1_inc_noIB vs C1_inc`）`DROP_IB`**（`Macro4 +1.75%`，`univ +2.35%` 追平 `A0`，`zara01 0.3159` 全场最佳）；新增融合臂 **`C3phi_inc_N2_P2`**（18 学习模式 + 2 物理模式 `zero/last`）以零退步折胜出为预注册终版选择，达成**全历史首次 `Macro5 < 0.350`**（**`Macro5 = 0.3498`**、`Macro4 = 0.2845`、`eth = 0.6108`、`hotel = 0.1777`、`zara02 = 0.2298`；相对 `A0_N2` `Macro4 +2.38% z=+4.84`、`Macro5 +3.56% z=+5.30`）。 [报告与复核](research_archive/57_exp_bzphys_v22s/) · [状态](research_archive/57_exp_bzphys_v22s/STATUS.json)

## Zero-training speed-group, CV-reliability, and gate-quality diagnostics (EXP-BZ-DIAG, 2026-12-10)

- **Phase 56（`EXP-BZ-DIAG`，零训练 CPU 诊断，冒烟 `6/6 PASS`，`MC1–MC5` 全过，规则输出 `O7_conditioning_or_keep`）**：基于 Phase 55 全部 375 份 `METRICS.npz` 与原始标注重建窗口，定位噪声代价、先验得失与无先验短板。**Q1（`L1=True`）**：`univ` 噪声代价 100%+ 落在低速组（`-5.28% est-` vs 移动组 `+0.08% none`，`zara02` 低速 `-17.81%`）；**Q2（`P2=True, DR3=True`）**：`B4`（`C3phi_inc vs C1_inc`）在 `univ` 低速 `+7.82%` / 移动 `+1.69%`、`zara02` 低速 `+24.76%`，而在 `hotel` 低速 `-37.24%`（BIWI 与 UCY 低速组方向完全相反），导致 **Q6 全部 5 条速度死区路由代理 `route_ok=False`**（否决 O2）；**Q3/Q4**：`P3_flip=False`（仅 3/6 格翻转），门控在 `hotel/low`（`0.833 vs 0.839`）与 `zara/moving` 已接近简单特征，仅 `zara02/low` 存在落差（`< 2` 格门槛，暂缓 O8）；**Q5**：无先验短板成分 A（`C1_inc vs A0` on `univ`）属**晚期发散**（`early -0.24% → mid -2.06% → late -3.82% → FDE -4.57%`）且显著集中于 **`fast` 子集（`1.70×`）**而非 `hard`（`0.40×`）。 [报告与复核](research_archive/56_exp_bzdiag_v22s/) · [状态](research_archive/56_exp_bzdiag_v22s/STATUS.json)

## Selective noise gating, incremental control points, and prior attribution (EXP-BZ-SEL, 2026-12-10)

- **Phase 55（`EXP-BZ-SEL`，`375/375 PASS`，`H-S1 INCONCLUSIVE`，`H-S2 NOT_SHOWN`，`H-I1(N2) SUPPORTED`，`H-D MIXED`，`H-A1 PRIOR_TRANSFERS`，`H-A2 DECODER_AGNOSTIC`，终版选择 `C3phi6_inc_N2`）**：Kaggle 三路 Dual-T4 完成 15 臂 × 5 折 × 5 种子（`42..46`）及 E 阶段测试期加噪评估（`1 cm / 2 cm`）。`MC-V4/E/N/I/H/L` 操纵检验全通（5 折测试输入哈希全唯一、`MC-I` 初始 RMS 比 `0.991`、先验通路编码器干净率 `100%`、矩阵化速度库+折叠降 T4 延迟 `47%–61%`）。端到端网络中 `φ6` 未复现先验预演的 UCY 选择性（`univ +0.01%`，移动 `w_last 0.552 vs 0.534`），只加先验通路噪声亦未去 `univ` 代价；Stage A 归因彻底落地——`A0_last` 完整复现 `zara02 +7.43% / hotel -10.05%` 的先验取舍，同门控先验下 `C3phi6_N2` 与 `A0_phi6_N2` 精度等价（`-0.58% CI[-3.39%, +1.29%]`），而贝塞尔独立贡献约 `3–4×` 更低 `jerk_p95`；无先验诊断 `C1_inc` 在 `eth` 显著胜 `C1_init2` **`+7.49%`**（`z=+3.26`）证实超越初始化尺度的条件数收益；加噪增量门控 **`C3phi6_inc_N2`**（`H-I1_inc_N2 SUPPORTED`，`Macro5 +1.17%`）成为唯一通过预注册零折退步护栏的贝塞尔终版候选（`Macro5 = 0.3587`、`Macro4 = 0.2906`、`hotel = 0.2006`、`minADE = 0.2122`、`jerk_p95 = 1.37`；最强无先验对照 `A0_N2` `Macro5 = 0.3562`，E `+2cm` 退化 `+2.8%`，但 `jerk_p95 = 4.48`）。 [报告与复核](research_archive/55_exp_bzsel_v22s/) · [状态](research_archive/55_exp_bzsel_v22s/STATUS.json)

## Observation noise augmentation, BIWI re-weighting, and prior-free Bezier diagnostics (EXP-BZ-NOISE, 2026-12-09)

- **Phase 54（`EXP-BZ-NOISE`，`375/375 PASS`，`H-N1 INCONCLUSIVE`，`H-N3(N2) BEZIER_GATE_SPECIFIC`，`H-R1 NOT_SUPPORTED`，`H-R2 EQUIVALENT_LIGHTER`，`H-D(C1_inc) EXPLAINS_GAP`）**：Kaggle 三路 Dual-T4 并发/接力完成 15 臂 × 5 折 × 5 种子（`42..46`）。`MC-N1/N2/W/H/L` 操纵检验全通（5 折测试集 `eval_first10_sha256` 唯一，静态加速度 RMS 误差 `0.4%`）。合成观测噪声精准唤醒 `C3` 速度门控（`hotel` 静止组 `last` 权重 `0.910→0.175`、`zero+mean2` 升至 `0.805`），令 `C3_N2` 在 `hotel` 大幅提升 **`+8.98%`**（`z=+6.58`，`0.2211→0.2012` 优于 `A0 0.2074`）且具显著门控特异性（`DiD=+5.61% [+1.83%, +9.57%]`），但无条件加噪拖累干净 `univ`（`C3_N1 -1.68% / C3_N2 -3.01%`）触发 UCY 护栏；真实 BIWI 重加权 `C3_W15`（`hotel +0.005%`）无效；30 参数纯运动学门控 `C3phi` 等价更轻，且加噪 **`C3phi_N1`** 取得全 15 臂最低 `Macro5 minFDE = 0.3633`；无先验诊断证实增量累积控制点 **`C1_inc`**（`CumsumLinear`）直接解释 Phase 53 `C1` 差距（相对 `C1`：`univ +3.90% z=+4.05`、`eth +12.20% z=+3.66`，`hotel=0.2010` 优于 `A0`，`Macro4=0.2905` 优于 `A0 0.2934` `+0.99%`，T4 折叠延迟 `0.974 ms`），而去 I-B 损失 `C1_noIB` 未解释差距。 [报告与复核](research_archive/54_exp_bzn_v22s/) · [状态](research_archive/54_exp_bzn_v22s/STATUS.json)

## Free Bezier head center, prior, and parameterization optimization (EXP-BZ-OPT, 2026-12-09)

- **Phase 53（`EXP-BZ-OPT`，`135/135 PASS`，`MC-A PASS`，`H-C SUPPORTED`，`H-A INCONCLUSIVE`）**：Stage 0 零训练诊断 + Kaggle 双内核并发完成 9 个贝塞尔自由头变体 × 5 折 × 3 种子（复用 Phase 52 `A0_R_ART`）。`H-C`（`C2_mean4 vs C0`）5/5 折精确同号（`eth +10.58% / hotel +7.26% / univ -6.16% / zara01 -2.03% / zara02 -5.16%`），因果证实自由贝塞尔头直接继承先验偏差；`H-B` 证实 UCY 精度收益来自显式末步 CV 先验（去先验 `C1` 在 UCY 与 `A0` 持平，但 `hotel` 立刻升 `+9.57%`），贝塞尔参数化本身贡献 3–4× 更低 `jerk_p95`；2×2 分解显示轻量门控 **`C3_gate`**（`macro5 +1.73%`，3/3 种子全正，`macro4=0.2904` 追平 `A0`）优于 `C5_gate_center`（`+1.58%`，因 `C4` 无监督中心头拉偏 `hotel/zara02`）；4 阶 `S1_order4`（`+1.07%`）略优于 5 阶，且推理折叠（`MC-G`）在 T4 上实测提速 ~26%（`0.935–0.963 ms`）。 [报告与复核](research_archive/53_exp_bzopt_v22s/) · [状态](research_archive/53_exp_bzopt_v22s/STATUS.json)

## Pedestrian-adapted Bezier control-point codebook decoder verification (EXP-CPCB, 2026-12-09)

- **Phase 52（`EXP-CPCB`，`165/165 PASS`，主假设 `H1 REVERSED / SUCCESS_SCIENTIFIC_NEGATIVE`）**：Kaggle 双内核并发完成 11 臂 × 5 折 × 3 种子。`MC8` 基准复现精准通过（`A0_R_ART` 五折均值 `0.3670 m` vs Phase 48 `R_ART 0.3661 m`，偏差 `+0.24%`），`MC1/MC2/MC4/MC9` 全过。主验证假设 **`H1`（`A2_full vs A1B_free_IB`）显著反向**：4 主折去 `eth` 种子层面 `minFDE@20` 为 **`-5.10% [-7.29%, -2.91%]`**（`A2_full 0.3032` vs `A1B_free_IB 0.2885` vs `A0_R_ART 0.2904`；T4 延迟 `2.455 ms` vs `1.335 ms` / `0.765 ms`）。阶段 2 消融证实全部码本变体均劣于自由头，仅 `H6`（`P_mean` 头）显著为正（`+3.59%`），`H2`（离散度 $\sigma$）无可靠收益且 `L_cal` 在重尾 `eth` 折引发 `-19.10%` 退化；按预注册判据放弃 `PA-CPCB` 码本主线，保留简洁高效的 `R_ART`（或轻量自由贝塞尔头 `A1B_free_IB`）。 [报告与复核](research_archive/52_exp_cpcb_v22s/) · [状态](research_archive/52_exp_cpcb_v22s/STATUS.json)

## Self-history information ceiling and known-leader gate diagnostics (EXP-SELF-INFO & EXP-N2-KNOWN, 2026-12-08)

- **Phase 50（`EXP-N2-KNOWN`，`36/36 PASS`，判定 `INCONCLUSIVE / MC-A FAIL`）**：在 `univ`（`3,727` 条）与 `zara02`（`2,343` 条）测试集注入距目标中位 `1.85 cm` 的无噪/加噪真领航 `L` 与干扰项 `D`。`MC-T/P/B/C/D` 全过，但满注意力基线 `B1_inj` 利用无噪真领航 `L(0)` 的 `minFDE` 收益在 `univ` 仅 **`+0.78%`**、在 `zara02` 仅 **`+2.80%`**（均低于 `5%` 的 `MC-A` 门槛）；该弱信号下主臂 `N2_l1e2` 的 `P1`（`AR_L0 - AR_D`）仅 `+3.38 pp / +0.59 pp`、`N2_l5e2` 门控坍塌至 `~0%`（`P3 FAIL`），而固定物理规则 `W2C_inj` 反而达到 **`+6.41 pp / +18.73 pp`** 与最低 `Clean minFDE`。 [报告与复核](research_archive/50_exp_n2_known_v22s/) · [状态](research_archive/50_exp_n2_known_v22s/STATUS.json)
- **Phase 51（`EXP-SELF-INFO`，`75/75 PASS`，联合判定 `T1=INFORMATIVE, T2a=PARTIAL, T2b=PARTIAL`）**：Kaggle Dual-T4（`60/75`）与 Colab T4（`15/75`）协同完成 5 臂 × 5 折 × 3 种子。端到端 **`T1_SELF_K8 over K2`** 在 4 主折宏平均 `minFDE` 获 **`+3.20% [+2.02%, +4.70%]`**（`3/4` 折同向、`7/9` 种子对为正，`eth` `+6.40%`，`univ -0.28%`）；T2 探针（`MC-T2a/b` 全过）显示超末步速度原始历史信息高度场景异质（`hotel +29.57%`、`eth +5.06%`，而 `univ/zara01/zara02` 仅 `+1.84%..+2.07%`），编码器 `E_SELF8` 已保留绝大部分自身信号（拼接 `R8` 额外降 `-1.40%..+2.24%`），而在含社交 `E_BASE8` 上 `hotel/eth` 出现 `+7.80% / +8.34%` 自身信息挤占。 [报告与复核](research_archive/51_exp_self_info_v22s/) · [状态](research_archive/51_exp_self_info_v22s/STATUS.json)

## Diagnostic localization of social minFDE deficit (EXP-WHERE, 2026-12-08)

在 Kaggle Dual-T4（`sky0911/exp-where-all-t4`）统一完成 **`P0` 零训练（21 historical ckpt `MC0` `max_diff=3.32e-8`、`E5`/`E4`/`E2a`）+ `69/69` 训练运行 `PASS`**（`MC-E1a/b/c`、`MC-E2b`、`MC-E3b` 与 `zara01 MC-E3a` 通过；`eth MC-E3a +2.30%` 超 `2%` 门槛由 44 轨迹跨种子波动及 Colab/Kaggle T4 差异引起），系统定位 Phase 47/48 社交通路 `minFDE` 不及预期根因：**L1 信息上限（`E1`/`E5`）**：`univ BASE over SELF` 仅 **`+0.23%`**（`zara01 +6.17%` 借路）；`E1_GT over BASE` 表面 `+10.59% / +20.52%` 几乎由 **`group` 同伴共行（`+16.24% / +34.47%`）** 贡献，剥离同伴后 `nongroup` 在 `zara01` 为 **`-2.01%`**、在 `univ` 为 **`+3.15%`**（`GT over CV +1.24%`）；`E5` 证伪稀释（`N2_star vs B1 threat +0.08%`），`Top1_FDE` 恶化 `+4.99%` 而 `S_D1/S_D0` 使 `col02` 碰撞率大涨 `+20.30% / +19.27%`；**L2 提取（`E1 CV`）**：未过 `>=2%` 门槛（`univ +1.72%` 置零未退化、`zara01 +1.38%` CI 跨零）；**L3 门控（`E4`）**：`N2_0` STE 方向有效（$\rho_{\mathrm{within}} = 0.70\text{--}0.79$，`AUROC 0.77–0.81`），$\lambda=0.003$ 偏重（$\lambda_{\mathrm{eq}} \approx 2.54\times 10^{-4}\text{--}1.00\times 10^{-3}$），但逐对 `dminFDE` 跨种子 Spearman 仅 **`0.066–0.098`**；**L4 协议（`E2a`/`E2b`/`E3`/`H4d`）**：`zara02` 下采至 9.9k 目标令 `S_D1 over R_ART` 从 `+7.07%` 跌至 **`+2.28%`**（CI 跨零），`k=6` 截断仅恢复 `S_D1 -0.04%` 而 `k=0` 在 `S_D0/S_D1` 降 **`-7.15% / -2.64%`**（邻近 token 主动干扰），且 `L_v2b` 相对 `L_anc` 增益（`+9.78% / +6.72%`）属强非线性交互（单改 `F2_ade` 暴跌 `-21.59% / -6.49%`）。

[诊断报告、代码与复核](research_archive/49_exp_where_v22s/) · [状态](research_archive/49_exp_where_v22s/STATUS.json)

## Fair retest of DeMo-style social-context decoder (EXP-DEMO-FAIR, 2026-12-07)

在 Kaggle T4（`k4` 4 折 90 runs）与 Colab T4（`eth` 21 runs）联合完成 **111/111 `PASS`** 公平复测（`MC1/MC2/MC3/MC5/MC6` 全通过，`MC4` 在 `univ` 及 5 折宏平均内通过、但在 4 个中小折偏离 `+15.1%..+37.0%` 触发 §8.4 标记）：**F1 旁路压制证实**（`S_D1_byp` `U1 time_mean` 仅 `-0.06%`，而去旁路 `S_D1` 恶化 **`+330.78%`**、`shuffle_batch +41.71%`，且 `S_D1` 比 `S_D1_byp` 五折 `minFDE` 高 `+1.27%`、`minADE +2.25%`）；主判据上 **`G1`（`S_D1 vs S_D0`）通过**（`+2.59% CI[+1.06%,+4.27%]`），但容量对照 **`G2`（`S_D1 vs S_D0_wide`）未过**（`+0.70% CI[-0.94%,+1.96%]`）；且社交上下文未胜过自身历史（`S_D1 vs H_D1 -0.05%`，在 `univ` 上 `H_D1` 显著优于 `S_D1` `+5.01%`、`R_ART` 优于全部查询解码器）。按 §7.3 判定为 **`CAPACITY_GAIN_ONLY_NO_Q2`**（`Q2` 不立项，解码端保持 `R_ART`）。

[设计、结果与复核](research_archive/48_demo_fair_v22s/) · [状态](research_archive/48_demo_fair_v22s/STATUS.json)

## Paid admission gate replacing self-loop Top-p (EXP-N2-GATE, 2026-12-07)

在 Colab T4（Google Drive 断点持久化）完成 Stage 1 验证集选价（25/25 `PASS`）与 Stage 2 主实验（60/60 `PASS`），`MC1–MC8` 全通过（`MC7` `B0_A0 univ 0.3854` vs `0.3821`，差 `0.857%`）：Stage 1 无任何 $\lambda > 0$ 满足验证零保留率 $\le 10\%$（`0.003` 已达 `64.80%`），按 §5.2 回退 $\lambda^{\ast} = 0.003$ 并标为 `price_constrained = true`；`N2_0`（$\lambda=0$）5 折保留池 `95.7%`（`>=90%`，**`Q4 = PAID_NECESSARY`**，`§7.3 = FORM_VIABLE_SIGNAL_INSUFFICIENT`）；`N2_star` 5 折 `minFDE` 增益 `+1.74%`（主要由 `eth` s42 `+11.33%` 拉动，去 `eth` 仅 `+0.67%`），但在 `univ` 机制上 **`C3` 严重过剪**（`Z_hy=85.18%`，5 折 `Z=72.61%`）、**`C1` 反号**（`ΔZ=-2.87 pp`）、**`C2` 反号且 `D3` 暴跌**（`S_D1=51.99%`, `S_D3=44.92%`, `ΔS=-7.06 pp`），总判定 **`DO_NOT_ADOPT`**（需逐人反事实监督 `L2` 或转 `N5`）。

[设计、结果与复核](research_archive/47_n2_paid_gate_v22s/) · [状态](research_archive/47_n2_paid_gate_v22s/STATUS.json)

## Path-provider keep/remove mechanism test (EXP-PATH-KEEP, 2026-12-06)

本机 RTX 5070 完成 48 个模型 × 32 项逐人保留/移除遮罩干预实验（`406.5s`；`MC1–MC5` 全通过，`MC4` 缓存与直接钩子前向最大差 `0.00e+00`）：在主分析（`full_tsa_L1`，`univ hard_yes`）上，**QA 机制验证 `D3` 为 `SUPPORT`**（`CROSS_SCENE`）——仅保留占总人数 `0.068`（中位 3 人）的真实未来路线者即保住 **`KR(D3) = +0.625`**（vs 随机对照 `+0.370`，净差异 `+0.255 CI[+0.048,+0.546]`），且经距离+威胁双重匹配、非同组筛选与两段录制拆分均稳健成立；**QB 可观测走廊 `D1`/`D2`/`D1_ctrv` 均判 `NOT_SUPPORT`**（`D1` `KR=-0.457` vs `+0.633`，净差异 `-1.089`，与 `D3` 重合 Jaccard 仅 `0.202`）；**QC 同人数截断对比相遇者 `T`**：`D3 vs T` 差 `+0.255`（**`PATH_BETTER`**），而 `D1 vs T` 差 `-1.049`（**`ENCOUNTER_BETTER`**）。依 §4.3 结论转向**基于学习（PnS 式标签或反事实影响）的第二级选邻监督**。

[设计、结果与复核](research_archive/46_path_keep_v22/) · [状态](research_archive/46_path_keep_v22/STATUS.json)

## Interaction dependence heterogeneity follow-ups A1–A4 (EXP-SELF-AUDIT-2, 2026-12-06)

在 `EXP-SELF-AUDIT`（Phase 44）的基础上完成 A1–A4 四项追加分析（CPU 重建 + 本机 RTX 5070 48 次 `I3` 同地异时 GPU 推理；`MC0`/`MC-A1-1..3` 误差 `0.0`，`MC-I3-9` 抽检误差 `<= 5.19e-08`）：**A1（`SUPPORT_A_DISTRACTED`，全 4 组全 5 折一致）**：`hard_no` 直行样本在 `I2a` 下主要由低 CV 威胁陌生人（`L` 箱 `tau > 2.5m`）带偏，`full_tsa_L1` 5 折 `L` 箱 `+0.2962 m`（vs `H` 箱 `+0.1542 m`，同箱 `I1 -0.0142 m`）；**A2**：按 `20` 轨迹门槛，剔除 `eth` 后的 4 折宏平均上 `hard_yes`（`+8.14%..+11.54%`）、`enc_approach_and_hard`（`+18.97%..+31.06%`）与 `fast_gt13`（`+6.88%..+10.92%`）95% CI 全严格 $>0$；**A3（`NOT_WORTH`，全 4 组一致）**：纯观测门 `G2_R1/R2` 留一折收益分别为 `+2.54%` / `+6.68%`，AUROC 仅 `0.662`（与 CSRS1 `0.63–0.64` 一致）；**A4（`PATH_BORROWING_II`，“借路”占主导）**：在通过 `MC-I3-2 >= 80%` 与 `MC-I3-7` 的可靠 3 折（`eth, hotel, zara01`）`hard_yes` 上，保留比例 `RF = (I1 - I3)/(I1 - I0)` 达 `full_tsa_L1 +0.849`、`R_mirror_prior +0.957`（`p43 A0` 在 `univ` 为 `+0.915`；`zara02` 因 `MC-I3-7` 失效标为 `INVALID_MC_I3_7`）。

[设计、结果与复核](research_archive/45_self_audit2_v22/) · [状态](research_archive/45_self_audit2_v22/STATUS.json)

## Zero-training interaction dependence audit (EXP-SELF-AUDIT, 2026-12-06)

本机 RTX 5070 完成对 Phase 42（66 ckpt）与 Phase 43（15 ckpt）共 **81 个模型 / 87 项评测任务**的零训练交互依赖审计（`I0` 原样 / `I1` 切断邻居只看自己 / `I2a` 同场地几何匹配换人 / `I2b` 100% 跨录制对照；全 87 项通过 `MC1 < 1e-5` 与孤立目标 `MC3 = 0.0` 校验）。预注册 §4 判定在 Phase 42 五折宏平均上均为 **`INCONCLUSIVE_BETWEEN_THRESHOLDS`**（`full_tsa_L1`: `I1 +8.08% CI[+1.98,+17.64]`、`I2a +26.62%`；`R_mirror_prior`: `I1 +4.76% CI[+1.00,+9.35]`、`I2a +17.67%`），根源在于极端跨折分化：`eth` 少数强相遇轨迹主导了五折均值（`+16.97%..+35.40%`），剔除 `eth` 后的 4 折 `I1 minFDE` 均值仅 `+0.31%..+1.71%`；高拥挤 `univ` 全 9 组呈稳定小幅正依赖（Phase 43 `A0` `I1 +2.95% CI[+2.13,+3.81]`），但无相遇与有相遇样本依赖相近；`hotel/zara01/zara02` 去掉邻居误差几乎不变甚至升高 `J_cov`（`+1.17..+4.10 pp`），但换成错误邻居（`I2a/I2b` 剔除 `<0.3 m` 冲突后仍恶化 `+12.6%..+37.9%`），证明“错塞无关邻居比完全不看邻居破坏大得多”。

[设计、结果与复核](research_archive/44_self_audit_v22/) · [状态](research_archive/44_self_audit_v22/STATUS.json)

## GT future-encounter anchor supervision (EXP-ANC-SUP, 2026-12-05)

本机 RTX 5070 完成 `EXP-ANC-SUP`（`M_cap=16` 动态锚点加显式 GT 未来相遇偏移监督）在 `S-U`（`univ/test`）与 `S-Z`（`zara01` + `students` 稠密验证集）的全量 26 组实验（**26/26 `PASS`**，0 NaN/Inf，`PRECHECK_PC1_PC3` 通过，`MC2–MC4` 严格校验参数 `110,100` 与 `ep1_step0_traj` 差值 `0.0`），预注册结论判定为 **`INEFFECTIVE`**（高价值科学阴性结论）。在 `S-U` 拥挤测试集上，监督组 `A3`（`M1_v22s_gtanc_p09`：`0.2201 / 0.3838 / 50.69%`）相对无监督自由锚点 `A2`（`0.2198 / 0.3826 / 50.71%`）显著挽回近场召回崩塌（`E2c +12.73 pp`、`MC5 +11.63 pp`），相对固定锚点 `A0`（`0.2192 / 0.3821 / 50.47%`）推动锚点位移 `MC1=1.948m` 并提升 `E2b` 召回 `+7.95 pp`，但 `E2c` 仅 `+0.58 pp`（未达 `+1.0 pp` 阈值，且呈 `students003 +1.26 pp / students001 +0.14 pp` 录制分裂），未能转化为下游稠密 `minADE/minFDE/J_cov`（`-0.47% / -0.44% / +0.25 pp`）改善；`S-Z` 验证集复现完全一致的机制分化。

[设计、结果与复核](research_archive/43_enc_anc_sup_ethucy/) · [状态](research_archive/43_enc_anc_sup_ethucy/STATUS.json)

## Reference-admitted Top-p sparse encoder 5-fold validation (2026-12-03)

Kaggle 双 T4 完成参照准入 Top-p 二次稀疏编码器（`R_mirror_prior` + `univ` 2×2 因子拆解 + `E-R2/3/4/5`）五折全量验证（**76/76 `PASS`**，0 NaN/Inf）。五折宏平均上 `R_mirror_prior` 将 `J_cov` 推升至 **`56.04%`**（vs `M1_free_ste 54.73%`），并在 `hotel/zara01/zara02` 分别取得 `+1.48/+2.83/+1.85 pp` 显著覆盖增益，同时在全部 5 折显著压低干扰物准入（`E-R2`）并修复反事实因果倒挂（`E-R3`）；反例与瓶颈在于：`ref_cutoff` 终止占比达 `73.3%`、`nonsolo_zero_nb_rate` 升至 `11.71%`，且 `eth` s42 单种子退化（`-21.75% minADE`）与拥挤折 `univ` 略降（`50.47% vs 50.83%`）拉低 5 折 `minADE/minFDE` 均值（`0.2344/0.3843` vs `0.2317/0.3807`），`univ` 2×2 拆解将其定位至 `logit_prior` 硬截断而非 `mirror_ste`。

[设计、五折汇总与复核](research_archive/42_enc_ref_topp_ethucy/) · [状态](research_archive/42_enc_ref_topp_ethucy/STATUS.json)

## Route B decoder diagnostics C1–C4 (2026-12-03)

Colab T4（**24/24 `PASS`**）与本机 RTX 5070 零训练旁路审计（`45` Phase 40 ckpt，`max_fidelity_ade_diff=9.87e-08`）完成 Phase 40 路线 B 解码器机制诊断。C1 五折同配置显示 `D0..D3` 宏观均优于 `ART_M1_v2b`（仅 `univ` 例外）；C3 在 `univ` 将编码池化特征 `h_pool` 喂回 `ART`（`ART_h_pool_M1`：`0.2170 / 0.3805 / 48.27%`）显著反超 `Phase 40 ART`（`+1.57 pp`）与 `D0_E_only_M1`（`44.05%`，`+4.22 pp`），直接定位出路线 B 在 `univ` 落后的根因是丢弃 `h_pool` 而非时空结构本身弱。

[诊断结果、代码与复核](research_archive/41_dec_diag_c1_c4/) · [状态](research_archive/41_dec_diag_c1_c4/STATUS.json)

## Route B stabilized timeline decoder v2B (2026-12-03)

在 Kaggle 双 T4 上完成路线 B 轻量化稳定时间线解码器五折验证（**72/72 `PASS`**，0 NaN/Inf，0 种子塌缩）。五折宏观均值下，`D1_v2b_M1` 达 `minADE 0.2147`、`D3_v2b_M1` 达 `minFDE 0.3514 / J_cov 55.44% / jerk_p95 2.515`，相对 Phase 38 `EncoderV22Spec + ART` 五折宏观均值（`0.2331 / 0.3846 / 55.09% / 5.142`）在精度与运动学平滑度上大幅改善；反例是高密度 `univ` 折同损失下 `ART_M1_v2b`（`0.2185 / 0.3854 / 46.70%`）仍高于 `D3_v2b_M1`（`0.2216 / 0.4023 / 44.74%`），且损失权重/退火调和影响待单列消融。

[设计、结果与复核](research_archive/40_dec_timeline_v2_route_b/) · [状态](research_archive/40_dec_timeline_v2_route_b/STATUS.json)

## Timeline-continuation decoder v1 — `univ` collapse diagnosis (2026-12-02)

Kaggle 双 T4 完成初版时间线续写意图-状态解耦解码器五折验证（**78/78 `PASS`**），记为高价值科学阴性结果（`SUCCESS_SCIENTIFIC_NEGATIVE`）。`v1`（`223k` 重耦合解码器 + `w_ts=1.0, w_cls=1.0` + 纯硬 WTA）在 `univ` 出现死模式塌缩（`D3_timeline_vel_M1`: `minADE 0.3393 / minFDE 0.6869 / J_cov 37.52%`），降权诊断（`w_ts=0.5 / 0.0`）定位出辅助损失淹没回归与缺失残差旁路的根因，直接指导 Phase 40 改造。

[实验、诊断与复核](research_archive/39_dec_timeline_v1_ethucy/) · [状态](research_archive/39_dec_timeline_v1_ethucy/STATUS.json)

## Encoder v2.2 Spec 5-fold untruncated ETH/UCY validation (2026-12-02)

Kaggle 双 T4 完成修订版稀疏交互编码器 `EncoderV22Spec`（`temporal_self_attn` + 自环 sink Top-p + 边感知稀疏空间注意力）五折验证（**96/96 `PASS`**）。在拥挤折 `univ` 上，`M1_v22s_L1_p09` 将平均活跃邻居从 `full_tsa_L1` 的 `38.15` 压缩至 `11.31`（`-70.4%`）且 `J_cov` 升至 `50.72%`（vs `49.58%`），并在 T4 `N=128` 显著提速、避免 `N=256` 稠密 `OOM`；五折宏观均值 `0.2331 / 0.3846 / 55.09%`，并如实记录稀疏折相对 Phase 37 `gated_recurrence` 的退步。

[设计、结果与复核](research_archive/38_enc_v22_spec_ethucy/) · [状态](research_archive/38_enc_v22_spec_ethucy/STATUS.json)

## Encoder v2.2 Internal Bugfix 5-fold local baseline (2026-12-01)

本机 RTX 5070 完成修复帧处理与梯度隔离缺陷的 `Encoder v2.2i` 五折基线（**63/63 `PASS`**）。`M1_v22_clean_p09` 五折宏观均值为 `minADE 0.2294 / minFDE 0.3726 / J_cov 55.94% / mean_k_star 7.48`。

[结果与复核](research_archive/37_enc_v22_internal_5fold/) · [状态](research_archive/37_enc_v22_internal_5fold/STATUS.json)

## Encoder v2.1 5-fold untruncated ETH/UCY validation (2026-12-01)

Kaggle 双 T4 完成首版动态锚点 + 自环 Top-p 稀疏编码器 `Encoder v2.1` 五折评测（**87/87 `PASS`**）。`M1_elite_L1_p09` 五折宏观均值为 `minADE 0.2297 / minFDE 0.3758 / J_cov 55.23%`，并附 `V21_EFFICIENCY` T4 稀疏缩放基准。

[结果与复核](research_archive/36_enc_v21_ethucy/) · [状态](research_archive/36_enc_v21_ethucy/STATUS.json)

## R1 encoder C1/C2 and cascade cover-order decoder screening (2026-11-28)

Kaggle 双 T4 完成研究一编码端（`E0..E6` + `V2` 稀疏缩放，21 组）与解码/联合端（`M0..M6, JM4`，24 组）的 `C0` 筛选（仅 ETH/UCY）。编码端关系令牌（`E0 vs E1`）带来 `minFDE +1.28%`（CI `[+0.10%, +2.42%]`），`C2` 物理时间偏置未带来精度收益（`-0.76%`），`V2` 证实 `N=128` 提速 `6.93×` 且 `N=256` 稀疏零 `OOM`。解码端 `M4` 较 `M0` 使 `J_cov +5.37 pp`、`minFDE@20 +5.51%`、`cov_sel@3/5 +5.96%/+5.09%`、`fast J_cov +12.18 pp`（`JM4 +14.29 pp`），且 `M4 vs M5` 证实冗余特征显著有效（`G4=true`），但伴随 `Top1_FDE -4.66%` 代价且 `G1–G3/G5` 未同时达标（`DECODER_STAGE1_PASS=false`），暂未启动五折。

[设计、结果与复核](research_archive/35_r1_encoder_decoder_c0/) · [状态](research_archive/35_r1_encoder_decoder_c0/STATUS.json)

## Collision-time sparse attention screening (2026-11-26)

Kaggle 双 T4 完成 EXP-TAU 的 12 组 C0 筛选。T2 的 minFDE 退步 1.76%，超过 1% 的晋级上限，判定为 `STOP`。仅加能量偏置的 T3 小幅改善 0.19%，95% 区间跨零。

[设计、结果和复算](research_archive/32_tau_sparse_attention/) · [状态](research_archive/32_tau_sparse_attention/STATUS.json)

## Encoder ablation and collision-time sensitivity (2026-11-26)

Kaggle E-3/E-5 的逐样本复算完成。稀疏因子化编码器单独使用时，C0 minFDE 改善 4.22%；状态模块单独使用时退步 2.10%。碰撞参数网格的 minFDE 范围为基准的 1.51%，超过预设 1% 稳定性门槛。

[分析、逐窗指标和复算](research_archive/34_tau_encoder_sensitivity/) · [状态](research_archive/34_tau_encoder_sensitivity/STATUS.json)

## Collision-time selection follow-ups (2026-11-26)

Colab L4 完成 E-1/E-2 的 30 组 C0 补充实验。全量数据下，T2 的三项对照均未达到预设判据。训练数据降到 25% 后，T2 的 minFDE 比同邻居数的距离 top-k 低 1.24%，比 ART 式 top-p 高 1.27%。

[分析、逐窗指标和复算](research_archive/33_tau_selection_followups/) · [状态](research_archive/33_tau_selection_followups/STATUS.json)

## Prefix-cover training screening (2026-11-25)

Colab L4 上 15 组 C0 筛选全部完成，判定为 `STOP`。前缀训练相对同样使用覆盖重排的 B0，minFDE@3 改善 0.86%，minFDE@20 变差 1.84%。五折未启动。

[实验设计、结果与复算](research_archive/31_prefix_cover/) · [状态](research_archive/31_prefix_cover/STATUS.json)

## Latest local decoder studies (2026-11-24)

新增六项本机实验，包括 LAYER-POOL、四个单层解码探针和 MCUS 配对消融。固定 20 条的跨层混合未通过机会判据。MCUS 的部分设置改善 UNIV，ETH 仍有退步。各项结果按原评估范围报告。

[代码、结果和复核](research_archive/30_local_decoder_followups/) · [状态](research_archive/30_local_decoder_followups/STATUS.json)

## Five-fold diagnostic: EXP-REFINE-PRED (2026-11-23)

34 组冻结重放全部完成，预设判定为 `STOP`。E0 的匀速组在五折均有改善。HOTEL、ZARA02 和 UNIV 的减速组 minFDE 变化区间均跨零，纵向散布收缩也未达到减速组的预设判据。

[实验设计、结果和复算](research_archive/29_refine_pred/) · [状态](research_archive/29_refine_pred/STATUS.json)

## Earlier local diagnostics (2026-11-23)

QRANK 冻结重放发现，ETH 与 ZARA01 的高速减速组在末层误差上升。后续诊断显示，Top-1 在初层已常有纵向过冲，ZARA01 最佳候选的误差增长主要来自横向。E-A 等邻居数比较中，UNIV 的冲突选邻未改善预测。

[三项诊断的结果、代码与复算](research_archive/28_qrank_followups_and_ea/) · [状态](research_archive/28_qrank_followups_and_ea/STATUS.json)

## Latest completed study: quality-aware trajectory confidence (2026-11-23)

33 组 C0 筛选和 51 组正式五折已完成。QFL 和 E0 的五折平均 minFDE 分别改善 6.36% 和 5.70%，ETH 分别退步 2.63% 和 3.75%，两臂均未通过 ETH 保护。保留 B0 为主基线，P2 备用消融暂缓。

[实验结果、代码和复核](research_archive/27_qrank_mldec/EXP_QRANK_MLDEC_L4_20261122/) · [状态](research_archive/27_qrank_mldec/EXP_QRANK_MLDEC_L4_20261122/STATUS.json)

## Earlier completed study: three decoder directions (2026-11-22)

Z2 候选池诊断、33 组 C0 筛选和 30 组正式五折已完成。R2 的五折平均 minFDE 改善 3.33%，ETH 折退步 2.85%，未通过预设泛化判据。五折 Top-1 FDE 平均退步 4.89%，保留 B0 为主基线。

[实验结果、代码和复核](research_archive/26_advisor_3dir/EXP_ADVISOR_3DIR_20261121/) · [状态](research_archive/26_advisor_3dir/EXP_ADVISOR_3DIR_20261121/STATUS.json)

## Earlier completed study: conditional bias diagnosis (2026-11-20)

低速组与高速组的概率加权中心存在方向一致的纵向偏差。P1 达标，观测特征驱动的线性平移和概率倾斜均未通过修正判据。

[实验结果、代码和复核](research_archive/25_cond_bias_diag/EXP_COND_BIAS_DIAG_20261120/)

## Earlier completed study: centered candidate spread (2026-11-20)

固定均值路径后，按观测调节散布让总体 minFDE 平均改善 1.16%，转向难组退步 2.69%。两个留出 seed 复现了总体改善方向。C1H 和 C5 达标，主分析的收益和稳健性要求仍未达到。已知未来动作时，总体改善 4.43%，主要来自减速与稳定运动。保留 B0 基线。

[结果解读、代码和复核](research_archive/24_adapt_width_centered/EXP_ADAPT_WIDTH_CENTERED_20261120/) · [状态](research_archive/24_adapt_width_centered/EXP_ADAPT_WIDTH_CENTERED_20261120/STATUS.json)

## Earlier completed study: adaptive width and energy score (2026-11-20)

P1、P2 均已完成。此阶段以末观测点为中心缩放，倍率选择以 Phase 24 的固定均值路径分析为准。P2 中不依赖缩放的模型排序保留。原始分析完整归档。

[实验报告、代码和复核](research_archive/23_adapt_es_precheck/EXP_ADAPT_ES_PRECHECK_20261120/) · [状态](research_archive/23_adapt_es_precheck/EXP_ADAPT_ES_PRECHECK_20261120/STATUS.json)

## Earlier completed study: score coupling (2026-11-20)

两阶段在 C0 上完成。诊断中 K1 达标，K2 的推离真值标记未达到。九组冻结编码器对照均已完成。切断评分几何输入的梯度后，三个 seed 的难组 J 覆盖率均下降，平均降低 1.50 个百分点。阶段二只有 S0 达标。

[Analysis, code and reanalysis](research_archive/22_score_coupling/EXP_SCORE_COUPLING_20261120/) · [Status](research_archive/22_score_coupling/EXP_SCORE_COUPLING_20261120/STATUS.json)

## Earlier completed study: width-cause diagnosis (2026-11-20)

五个 B0@64 seed 的 C0 诊断已完成。整体缩到 0.8 倍时，近静止组的 dev minFDE 改善 7.03%，fit 原训练损失上升 1.84%。只有 M2 通过。非赢家仍有明显梯度，少胜候选直接内收未通过主判据。

[实验报告、代码和复核](research_archive/21_width_cause_diag/EXP_WIDTH_CAUSE_DIAG_20261120/) · [执行状态](research_archive/21_width_cause_diag/EXP_WIDTH_CAUSE_DIAG_20261120/STATUS.json)

## Earlier completed studies: set calibration and refinement (2026-11-19)

三项 C0 实验已完成。B0 的名义 90% 总体覆盖为 92.3%，近静止组为 97.8%，近静止 minFDE 比量化参照高 8.4%。二次修正的总体收益集中于匀速直行，静止和转向均有损失。冻结消融中，mode 表征和候选自身几何合用的总体表现优于只保留其中一类输入。增加集合中心信息仅改善 0.02% minFDE，低速限幅未达到静止组改善门槛。

[Reports, code, per-window results and CPU reanalysis](research_archive/20_calibration_refinement/EXP_CALIBRATION_REFINEMENT_20261119/) · [Status](research_archive/20_calibration_refinement/EXP_CALIBRATION_REFINEMENT_20261119/STATUS.json)

## Earlier completed studies: precision slot diagnostics and pilot (2026-11-19)

**三项实验已完成。32 轮学习型 CV 单槽组合未通过初筛。** Offline replacement with exact CV improved B0 minADE/minFDE by 3.25%/2.92% at K=20 across five seeds. The trained CV slot plus E3_self improved 1.54%/0.50% over E3_self and failed maneuver and motion protection. For the trained model, restoring CV in near-stationary histories improved minFDE by 1.12% without losing joint coverage. The protected groups still failed against E3_self, so the 64-epoch confirmation was not started.

[Precision-slot archive and CPU reanalysis](research_archive/19_precision_slot/EXP_PRECISION_SLOT_20261119/) · [结论与状态](research_archive/19_precision_slot/EXP_PRECISION_SLOT_20261119/STATUS.json)

## Earlier completed study: decoder information probe — NO_INFO_GAIN (2026-11-17)

**18 次训练全部完成，独立复算通过。** A1 reproduced the 1.29% minFDE improvement over B0, but reading extra target or neighbor tokens did not improve minFDE over A1. Candidate-path risk changed the neighbors read, but its 0.161% gain over distance selection fell below the 0.5% threshold and the mechanism check failed. This result is limited to the frozen B0 interface and C0 dev. B0 remains the baseline.

[Code, derived metrics and CPU reanalysis](research_archive/18_dec_info_probe/EXP_DEC_INFO_PROBE_20261117/) · [中文结果解读](research_archive/18_dec_info_probe/EXP_DEC_INFO_PROBE_20261117/RESULT_INTERPRETATION_ZH.md)

## Earlier completed study: frozen-cache set interaction probe — NO_SET_GAIN (2026-11-17)

**18次探索训练全部完成并独立核验；未支持候选交互加再分配方案，baseline不变。** Self-only refinement improves minFDE by 1.29% over frozen B0, but generic interaction adds only 0.041%, below the fixed 0.5% threshold. Sparse interaction and reallocation comparisons fail. All mean protection checks pass; no end-to-end B stage follows.

[Code, per-window metrics and CPU reanalysis](research_archive/17_set_interact_probe/EXP_SET_INTERACT_PROBE_20261117/) · [结果解读](research_archive/17_set_interact_probe/EXP_SET_INTERACT_PROBE_20261117/RESULT_INTERPRETATION_ZH.md) · [Status](research_archive/17_set_interact_probe/EXP_SET_INTERACT_PROBE_20261117/STATUS.json)

Six arms × three refiner seeds, 20 epochs each, one frozen B0 seed42, C0 fit/dev only; 954.69 seconds. The negative result concerns this frozen, bounded local-refinement proxy, not all possible end-to-end interaction models. Exact source/evidence, 19 derived per-window metric arrays and NumPy-only aggregate reanalysis are archived; no raw coordinates, full predictions or weights are published.

## Earlier completed study: kinematic anchor oracle — NOT_SUPPORTED (2026-11-17)

**零训练模板检验已完成：150次聚类，固定判定NOT_SUPPORTED，baseline不变。** K improves ETH ADE/FDE by 27.73%/21.07% versus P, but other-fold FDE, five-fold validation errors and pooled deceleration/stop constraints fail. C1 and C6 pass; C2–C5 fail. This rejects advancement of the tested fixed template design, not all kinematic decoders.

[Code, templates and CPU reanalysis](research_archive/16_kine_anchor_oracle/EXP_KINE_ANCHOR_ORACLE_20261117/) · [结果解读](research_archive/16_kine_anchor_oracle/EXP_KINE_ANCHOR_ORACLE_20261117/RESULT_INTERPRETATION_ZH.md) · [Status](research_archive/16_kine_anchor_oracle/EXP_KINE_ANCHOR_ORACLE_20261117/STATUS.json)

Five folds, four main arms, six fixed sensitivity variants and three clustering seeds; no network training or inference. Exact source/results, 21 compact template/metric arrays and independent local geometry-verification evidence are archived. Sensitivity outcomes do not replace the main configuration. No follow-up training or old five-fold resume occurred.

## Earlier completed study: deceleration diagnosis — selection issue, subtype unresolved (2026-11-17)

**零训练、零推理诊断已完成：ETH主判B（选择问题），B1/B2尚未满足，baseline不变。** Eight saved-output populations include three ETH models and five C0 seeds. In the ETH wide-speed model's 89 valid-heading deceleration windows, 78.7% have a longitudinally reachable candidate but 75.3% of Top1 trajectories overshoot; 48/70 reachable cases still select an overshooting Top1. Candidate counts and both error components also deteriorate after augmentation.

[Code, per-window results and CPU reanalysis](research_archive/15_decel_diag/EXP_DECEL_DIAG_20261117/) · [结果解读](research_archive/15_decel_diag/EXP_DECEL_DIAG_20261117/RESULT_INTERPRETATION_ZH.md) · [Status](research_archive/15_decel_diag/EXP_DECEL_DIAG_20261117/STATUS.json)

All five C0 seeds also meet the B main criterion; four meet the exploratory B2 conditions. This does not establish intrinsic unpredictability or a universal causal mechanism. No follow-up training, baseline upgrade or old five-fold resume occurred.

## Earlier completed study: ETH speed diagnostics and augmentation — promising with tradeoffs (2026-11-16)

**零训练诊断和一次条件增强训练均完成。ETH minADE/minFDE 改善11.40%/6.93%，但覆盖、Top1及减速/变化组存在代价，未升级baseline。** The fixed single-seed exploratory criterion passes; it does not establish broad generalization or a complete motion-state solution.

[Code, outputs and CPU reanalysis](research_archive/14_eth_speed/EXP_ETH_SPEED_20261116/) · [Detailed analysis (中文)](research_archive/14_eth_speed/EXP_ETH_SPEED_20261116/RESULT_ANALYSIS_ZH.md) · [Publication status](research_archive/14_eth_speed/EXP_ETH_SPEED_20261116/STATUS.json)

High-speed windows account for about 83% of aggregate ADE improvement, while deceleration-group FDE worsens 34.74%, change-group FDE worsens 15.54%, and overall Top1 FDE increases 8.52%. Joint coverage falls from 59 to 55 windows (13 rescued, 17 lost). Zero-training normalization already achieves similar aggregate errors. One ETH E64 seed42 run reuses the matched B0; all 64 epoch batch orders match. Raw coordinate-processing checks pass within the existing pipeline, without independent upstream physical calibration. Old five-fold training remains paused, and COMBO/extra seeds were not run.

## Earlier completed study: ETH-T1 — no help on primary errors (2026-11-16)

**实验一已完成：ETH / T1 / 64轮 / seed42，复用同设置B0，约68分钟。主指标判定为无帮助，实验二暂不运行。** The single-seed exploratory result worsens ETH minADE20 by 6.70% and minFDE20 by 8.79%, despite a 5.77 percentage-point gain in joint coverage. This is a negative scientific result from a successful execution, not a program failure or proof that all seeds/combinations fail.

[Experiment code, outputs and CPU reanalysis](research_archive/13_eth_t1/EXP_ETH_T1_20261116/) · [Detailed analysis and experiment-two decision (中文)](research_archive/13_eth_t1/EXP_ETH_T1_20261116/RESULT_ANALYSIS_ZH.md) · [Original primary result](research_archive/13_eth_t1/EXP_ETH_T1_20261116/snapshot/ETH_T1_RESULT.json)

Change-group minADE/minFDE worsen by 11.61%/27.54%; error growth among 274 jointly uncovered windows outweighs gains in newly covered cases. Observed speed shift is a diagnostic clue, not an established cause. The current C0 combo experiment remains shelved because it does not directly resolve this ETH failure; it was not executed. No baseline upgrade, extra seed or old five-fold resume occurred.

## Earlier completed study: EXPLORE_FAST — calibration not passed (2026-11-16)

**本轮实验已完成：8/8 次训练和评价，约 80 分钟。16/32 轮均未通过预设预算校准，未选出正式预算，未升级 baseline。** Execution completed successfully; this is not a method-confirmation success. The 32-epoch E3_self change-group coverage gain missed its fixed threshold by one window (21 net windows versus 22 required).

[Code, results and CPU reanalysis](research_archive/12_explore_fast/EXPLORE_FAST_20261116/) · [Results analysis (中文)](research_archive/12_explore_fast/EXPLORE_FAST_20261116/RESULT_ANALYSIS.md) · [Original budget decision](research_archive/12_explore_fast/EXPLORE_FAST_20261116/snapshot/EXPLORATION_BUDGET.json)

T1 shows a stronger change-group coverage signal and improved aggregate motion statistics at 32 epochs; E3_self gains mainly on stable windows. Both methods have only seed42, and their change-group Top1 good-trajectory rates decrease despite improved best-of-20 coverage. Reused development data do not establish stable rankings or independent generalization. No automatic 64/128 training or old five-fold resume occurred.

## Paused study: FIVEFOLD B0 — INCOMPLETE (2026-11-16)

**未执行完全：预算比较 10/10 完成；最终评测仅 2/15 完成，另有 2 次中途暂停、11 次未开始。** The study was paused by user request to prioritize short exploratory experiments. No final five-fold three-seed mean/SD or study-completion seal exists, and the baseline has not been upgraded.

[Incomplete study, code and CPU reanalysis](research_archive/11_fivefold_b0_incomplete/FIVEFOLD_B0_20261115/) · [All planned run statuses](research_archive/11_fivefold_b0_incomplete/FIVEFOLD_B0_20261115/RUN_STATUS.csv) · [Partial conclusions (中文)](research_archive/11_fivefold_b0_incomplete/FIVEFOLD_B0_20261115/reference_analysis/PARTIAL_CONCLUSION.md)

The archive preserves budget selection (E*=128), two completed ETH final evaluations, partial-checkpoint metadata, per-window metric arrays, recording-isolation audits and execution/recovery history. A separately labeled single-seed reference reuses 95%-training budget models; it does not fill missing 100%-training final runs. The package discloses earlier C0 development-data overlap with four benchmark test folds. Weights, raw datasets and full trajectory predictions remain local. The completed EXPLORE_FAST study is archived separately in Phase12.

## Earlier completed experiment: NEXT_PHASE E1–E4 (2026-11-15)

[Code, analysis inputs and reproducibility instructions](research_archive/10_next_phase_e1_e4/NEXT_PHASE_EXEC_20261114/) · [Results interpretation (中文)](research_archive/10_next_phase_e1_e4/NEXT_PHASE_EXEC_20261114/RESULTS_REVIEW_ZH.md) · [Original final report](research_archive/10_next_phase_e1_e4/NEXT_PHASE_EXEC_20261114/snapshot/RESULT_ANALYSIS.md)

The finite study completed successfully at 13:32:29 Asia/Shanghai: 47 new training runs, including 27 E2/E3/E4 method models, fixed 64-epoch method budgets, paired evaluation, geometry diagnostics, latency measurements and final bootstrap analysis. **None of the nine methods passed the full prespecified success screen; B0 remains the baseline.** E3_self shows promising overall coverage/error improvements with a stable-group kinematic tradeoff. No official test, five-fold study, factor combination or baseline upgrade was performed.

The publication includes compact saved-output statistics and a NumPy-only verifier that reconstructs all 11 comparisons and all saved 20,000-draw bootstrap interval endpoints without model weights or raw datasets.

---

## Repository Structure

| Path | Description |
| :--- | :--- |
| `src/f16/` | Maintained core Python package (`eval`, `data`, `preprocessing`, `hybrid`, `scene_prior`, `guardrails`, `governance`, `provenance`, `statistics`, `checkpoint`, `resource`, `paths`, `io`, `notifications`) |
| `config/` | Protocol contracts (`protocol_v1.json`, `data_manifest.v1.json`), design drafts (`A_scene_prior.draft.json`, `B_joint_hybrid.draft.json`), and path template (`paths.example.yaml`) |
| `audit/` | Independent evaluation verification (`verify.py`, `statistics_verify.py`), input digest locking (`freeze_inputs.py`), and source security scanner (`security_scan.py`) |
| `tests/` | Automated unit & contract test suite (`test_protocol.py`, `test_guardrails.py`, `test_frozen_audit.py`, `test_provenance.py`) |
| `experiments/` | Active formal protocol benchmark workspace (`2026-10-20_D0_protocol_calibration/`) |
| `reviews/` | Governance verification snapshots (`governance_20261020/`) |
| `archive/` | Historical migration notes (`MIGRATION_PLAN.md`), directory index (`INDEX.csv`, `build_index.py`), and legacy root readme snapshot |
| `docs/` | Organized architectural design specs (`docs/architecture/`), multi-series synthesis reviews (`docs/synthesis/`), and detailed study design notes |
| `research_archive/` | Chronological/thematic archive of experimental series (`01_` through `19_`), preserving scripts, configs, complete and incomplete studies, negative and positive results, and compact reanalysis inputs |
| `RESEARCH_INDEX.md` | Complete mapping from every legacy experiment folder to its phased path under `research_archive/` |

---

## Phased Research Archive (`research_archive/`)

1. `01_early_encoders_and_f16/` — Early F16 encoders, baseline sweeps, and attention variants (`AUTONOMOUS_EXPERIMENTS`, `EXP_*`)
2. `02_cross_dataset_and_efficiency/` — Cross-scene/dataset generalization (ETH-UCY, SDD, AV2) & runtime efficiency studies
3. `03_candidate_selection_and_ranking/` — Selector design, rankability probes, and local fine reranking
4. `04_anchors_residuals_and_social/` — Anchor corrections, residual heads, social stimulus verifiers, and interaction diagnostics
5. `05_generation_and_kinematic_refinement/` — Kinematic decoding, mode-preserving refinement, and generation cycles 1–5+
6. `06_protocol_audit_and_governance/` — Leakage audits, track-overlap checks, and arithmetic verification stages
7. `07_mode_sequence_and_local_fixes/` — Late observability probes, endpoint discrete set utility, and Q-mode sequences
8. `08_e2e_reset_and_dpp/` — End-to-end decoupled geometric optimization (`E2E_DGEO`/`UD`) and DPP conditional VAE feasibility studies
9. `09_misc_studies/` — Supporting utilities and exploratory notes
10. `10_next_phase_e1_e4/` — Completed E1 calibration, continuous-curve decoders, candidate refinement, training factors, compact reanalysis inputs and negative-result evidence
11. `11_fivefold_b0_incomplete/` — **PAUSED / INCOMPLETE** B0 five-fold study: 10/10 budget runs, 2/15 final runs, partial-checkpoint records and CPU aggregate reanalysis
12. `12_explore_fast/` — **Execution COMPLETE / calibration NOT_CALIBRATED**: eight short-budget B0/T1/E3_self runs, fixed 16/32-epoch decisions, analysis and compact CPU reanalysis inputs
13. `13_eth_t1/` — **Execution COMPLETE / primary verdict NO_HELP (single seed)**: ETH T1@64 versus reused B0@64, diagnostic error decomposition, observed-speed summaries and CPU reanalysis; combo remains shelved
14. `14_eth_speed/` — **Execution COMPLETE / PROMISING_SINGLE_SEED with tradeoffs**: ETH/HOTEL zero-training speed diagnostics, one conditional ETH wide-speed B0@64, paired error/coverage/maneuver analysis and CPU reanalysis; no baseline upgrade
15. `15_decel_diag/` — **Execution COMPLETE / B, subtype B_UNRESOLVED**: zero-training/inference saved-output candidate-generation/selection diagnosis across three ETH models and five C0 seeds, with per-window CPU reanalysis
16. `16_kine_anchor_oracle/` — **Execution COMPLETE / NOT_SUPPORTED**: five-fold zero-network-training kinematic-template oracle comparison, fixed sensitivity analysis, 150 clustering runs and per-seed CPU reanalysis
17. `17_set_interact_probe/` — **Execution COMPLETE / NO_SET_GAIN**: frozen B0 cache, six arms × three refiner seeds, complete training histories, fixed mechanism comparisons and CPU reanalysis
18. `18_dec_info_probe/` — **Execution COMPLETE / NO_INFO_GAIN**: frozen candidate refinement with target and neighbor tokens, matched-count neighbor permutation, and CPU reanalysis
19. `19_precision_slot/` — **Execution COMPLETE / pilot screen not passed**: saved-trajectory CV diagnostics, two 32-epoch precision-slot training runs, and observation-history interventions

---

## Quick Verification

```bash
pip install -e ".[test]"
pytest -q
python audit/security_scan.py
```

See [BASELINE.md](BASELINE.md), [PROTOCOL.md](PROTOCOL.md), [DESIGN_AB.md](DESIGN_AB.md), and [GEMINI.md](GEMINI.md) for scientific governance, anti-leakage rules, and evaluation priorities ($J$, Complete Good Candidate Coverage $ADE \le 0.2\text{m}, FDE \le 0.4\text{m}$, Net Rescue, Effective Good Clusters, Kinematic Plausibility).
