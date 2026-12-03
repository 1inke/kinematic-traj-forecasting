"""Arm definitions for Encoder v2.2 Spec studies (Stage 1 Gate + Stage 2 Ablations + 4-Fold Core)."""
from __future__ import annotations

from dataclasses import replace

from encoder_v22s import EncoderV22SpecConfig


def _base(**overrides) -> EncoderV22SpecConfig:
    cfg = EncoderV22SpecConfig(
        obs_len=8,
        d_model=64,
        n_heads=4,
        d_edge=16,
        d_scorer=32,
        num_layers=1,
        k_anchors=4,
        s_knn=4,
        r_explore=0,
        use_causal_targ=False,
        geo_dim=5,
        retriever_mode="anchor",
        selection_mode="M1",
        p_target=0.90,
        tau_s=1.0,
        b0_init=-0.5,
        temporal_mode="temporal_self_attn",
        use_time_decay=True,
        lam_t=2.0,
        dropout=0.1,
    )
    return replace(cfg, **overrides)


ARM_SPECS_V22S: dict[str, dict] = {
    # Stage 1 Gate (5 arms)
    "full_tsa_L1": {"cfg": _base(retriever_mode="all", selection_mode="full", p_target=1.0), "lam_anc": 0.0},
    "M0_tsa_L1_p09": {"cfg": _base(retriever_mode="anchor", selection_mode="M0", p_target=0.90), "lam_anc": 0.1},
    "M1_v22s_L1_p09": {"cfg": _base(retriever_mode="anchor", selection_mode="M1", p_target=0.90), "lam_anc": 0.1},
    "M1_v22s_L1_p10": {"cfg": _base(retriever_mode="anchor", selection_mode="M1", p_target=1.00), "lam_anc": 0.1},
    "M1_v22s_L1_p075": {"cfg": _base(retriever_mode="anchor", selection_mode="M1", p_target=0.75), "lam_anc": 0.1},
    # Stage 2 Ablations (11 arms)
    "M1_v22s_noste_p09": {"cfg": _base(retriever_mode="anchor", selection_mode="M1_no_ste", p_target=0.90), "lam_anc": 0.1},
    "M1_v22s_knn_M16": {"cfg": _base(retriever_mode="euclidean_knn", selection_mode="M1", p_target=0.90), "lam_anc": 0.0},
    "M1_v22s_fixanc_M16": {"cfg": _base(retriever_mode="fixed_anchor", selection_mode="M1", p_target=0.90), "lam_anc": 0.0},
    "M1_v22s_anc_M8": {"cfg": _base(s_knn=2, retriever_mode="anchor", selection_mode="M1", p_target=0.90), "lam_anc": 0.1},
    "M1_v22s_knn_M8": {"cfg": _base(s_knn=2, retriever_mode="euclidean_knn", selection_mode="M1", p_target=0.90), "lam_anc": 0.0},
    "M1_v22s_tpool_p09": {"cfg": _base(temporal_mode="temporal_attn_pool"), "lam_anc": 0.1},
    "M1_v22s_grec_p09": {"cfg": _base(temporal_mode="gated_recurrence"), "lam_anc": 0.1},
    "M1_v22s_ctarg_p09": {"cfg": _base(use_causal_targ=True), "lam_anc": 0.1},
    "M1_v22s_L2_p09": {"cfg": _base(num_layers=2), "lam_anc": 0.1},
    "M1_v22s_de8_p09": {"cfg": _base(d_edge=8), "lam_anc": 0.1},
    "M1_v22s_exp4_p09": {"cfg": _base(r_explore=4), "lam_anc": 0.1},
}

UNIV_GATE_ABL_ARMS = tuple(ARM_SPECS_V22S.keys())
OTHER4_CORE_ARMS = ("full_tsa_L1", "M0_tsa_L1_p09", "M1_v22s_L1_p09", "M1_v22s_noste_p09")
