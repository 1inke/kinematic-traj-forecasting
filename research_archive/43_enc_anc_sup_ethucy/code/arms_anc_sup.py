"""Arm specifications for EXP-ANC-SUP (GT encounter anchor supervision vs A0/A2/R1/R2)."""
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


ARM_SPECS_ANC_SUP: dict[str, dict] = {
    "M1_v22s_fixanc_M16": {
        "alias": "A0",
        "cfg": _base(retriever_mode="fixed_anchor", selection_mode="M1", p_target=0.90),
        "lam_anc": 0.0,
        "anc_label": "none",
        "r_lab": 1.0,
    },
    "M1_v22s_L1_p09": {
        "alias": "A2",
        "cfg": _base(retriever_mode="anchor", selection_mode="M1", p_target=0.90),
        "lam_anc": 0.1,
        "anc_label": "beta",
        "r_lab": 1.0,
    },
    "M1_v22s_gtanc_p09": {
        "alias": "A3",
        "cfg": _base(retriever_mode="anchor", selection_mode="M1", p_target=0.90),
        "lam_anc": 0.1,
        "anc_label": "gt",
        "r_lab": 1.0,
    },
    "M1_v22s_knn_M16": {
        "alias": "R1",
        "cfg": _base(retriever_mode="euclidean_knn", selection_mode="M1", p_target=0.90),
        "lam_anc": 0.0,
        "anc_label": "none",
        "r_lab": 1.0,
    },
    "full_tsa_L1": {
        "alias": "R2",
        "cfg": _base(retriever_mode="all", selection_mode="full", p_target=1.0),
        "lam_anc": 0.0,
        "anc_label": "none",
        "r_lab": 1.0,
    },
}

SU_ARMS = (
    "M1_v22s_fixanc_M16",
    "M1_v22s_L1_p09",
    "M1_v22s_gtanc_p09",
    "M1_v22s_knn_M16",
    "full_tsa_L1",
)
SZ_ARMS = (
    "M1_v22s_fixanc_M16",
    "M1_v22s_L1_p09",
    "M1_v22s_gtanc_p09",
)
SEEDS = (42, 43, 44)
REF_SEED = 99
