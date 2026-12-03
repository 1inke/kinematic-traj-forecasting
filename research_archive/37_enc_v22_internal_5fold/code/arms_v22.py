"""Core 4-arm definitions for v2.2 5-fold local study."""
from __future__ import annotations

from dataclasses import replace

from encoder_v22 import EncoderV22Config


def _base(**overrides) -> EncoderV22Config:
    cfg = EncoderV22Config(
        obs_len=8,
        d_model=64,
        n_heads=4,
        d_edge=16,
        d_scorer=32,
        num_layers=1,
        k_anchors=4,
        s_knn=4,
        r_explore=8,
        use_causal_targ=False,
        geo_dim=5,
        retriever_mode="anchor",
        selection_mode="M1",
        p_target=0.90,
        tau_s=1.0,
        b0_init=0.0,
        temporal_mode="gated_recurrence",
        teacher_mode="max_t",
        dropout=0.1,
    )
    return replace(cfg, **overrides)


ARM_SPECS_V22: dict[str, dict] = {
    "full_elite_L1": {
        "cfg": _base(retriever_mode="all", selection_mode="full", p_target=1.0),
        "lam_anc": 0.0,
        "lam_sp": 0.0,
    },
    "M0_elite_L1_p09": {
        "cfg": _base(retriever_mode="anchor", selection_mode="M0", p_target=0.90),
        "lam_anc": 0.1,
        "lam_sp": 0.0,
    },
    "M1_v22_clean_p09": {
        "cfg": _base(retriever_mode="anchor", selection_mode="M1", p_target=0.90),
        "lam_anc": 0.1,
        "lam_sp": 0.0,
    },
    "M1_v22_p09": {
        "cfg": _base(retriever_mode="anchor", selection_mode="M1", p_target=0.90),
        "lam_anc": 0.1,
        "lam_sp": 0.005,
    },
    "M1_v22_noste_p09": {
        "cfg": _base(retriever_mode="anchor", selection_mode="M1_no_ste", p_target=0.90),
        "lam_anc": 0.1,
        "lam_sp": 0.0,
    },
}

CORE_4_ARMS = ("full_elite_L1", "M0_elite_L1_p09", "M1_v22_p09", "M1_v22_noste_p09")
FIVEFOLD_ARMS = ("full_elite_L1", "M0_elite_L1_p09", "M1_v22_clean_p09", "M1_v22_noste_p09")
