"""Experiment arm definitions for Encoder v2.1 + ART Non-AR Decoder studies."""
from __future__ import annotations

from dataclasses import replace

from encoder_v21 import EncoderV21Config


def _base_cfg(**overrides) -> EncoderV21Config:
    cfg = EncoderV21Config(
        obs_len=8,
        d_model=64,
        n_heads=4,
        d_edge=16,
        d_scorer=32,
        num_layers=1,
        k_anchors=4,
        s_knn=4,
        r_explore=4,
        use_causal_targ=False,
        geo_dim=5,
        retriever_mode="anchor",
        selection_mode="M1",
        p_target=0.90,
        tau_s=1.0,
        b0_init=-0.5,
        linear_tail_eps=0.0,
        temporal_mode="gated_recurrence",
        teacher_mode="time_decay",
        lam_t=2.0,
        dropout=0.1,
    )
    return replace(cfg, **overrides)


ARM_SPECS: dict[str, dict] = {
    # Core Gate (5)
    "full_elite_L1": {
        "cfg": _base_cfg(retriever_mode="all", selection_mode="full", p_target=1.0),
        "lam_anc": 0.0,
        "group": "core_gate",
    },
    "M0_elite_L1_p09": {
        "cfg": _base_cfg(retriever_mode="anchor", selection_mode="M0", p_target=0.90),
        "lam_anc": 0.1,
        "group": "core_gate",
    },
    "M1_elite_L1_p10": {
        "cfg": _base_cfg(retriever_mode="anchor", selection_mode="M1", p_target=1.00),
        "lam_anc": 0.1,
        "group": "core_gate",
    },
    "M1_elite_L1_p09": {
        "cfg": _base_cfg(retriever_mode="anchor", selection_mode="M1", p_target=0.90),
        "lam_anc": 0.1,
        "group": "core_gate",
    },
    "M1_elite_L1_p075": {
        "cfg": _base_cfg(retriever_mode="anchor", selection_mode="M1", p_target=0.75),
        "lam_anc": 0.1,
        "group": "core_gate",
    },
    # Selection Ablations (2)
    "M1_noste_p09": {
        "cfg": _base_cfg(retriever_mode="anchor", selection_mode="M1_no_ste", p_target=0.90),
        "lam_anc": 0.1,
        "group": "selection_abl",
    },
    "M2_hc_L1": {
        "cfg": _base_cfg(retriever_mode="anchor", selection_mode="M2", p_target=0.90),
        "lam_anc": 0.1,
        "group": "selection_abl",
    },
    # P0 Complexity Ablations (3)
    "M1_ctarg_L1_p09": {
        "cfg": _base_cfg(retriever_mode="anchor", selection_mode="M1", use_causal_targ=True, p_target=0.90),
        "lam_anc": 0.1,
        "group": "complexity_abl",
    },
    "M1_elite_L2_p09": {
        "cfg": _base_cfg(retriever_mode="anchor", selection_mode="M1", num_layers=2, p_target=0.90),
        "lam_anc": 0.1,
        "group": "complexity_abl",
    },
    "M1_elite_L1_de8_p09": {
        "cfg": _base_cfg(retriever_mode="anchor", selection_mode="M1", d_edge=8, p_target=0.90),
        "lam_anc": 0.1,
        "group": "complexity_abl",
    },
    # Retriever / Teacher / Temporal Ablations (3)
    "M1_knn_L1_p09": {
        "cfg": _base_cfg(retriever_mode="euclidean_knn", selection_mode="M1", p_target=0.90),
        "lam_anc": 0.0,
        "group": "mechanism_abl",
    },
    "M1_maxt_L1_p09": {
        "cfg": _base_cfg(retriever_mode="anchor", selection_mode="M1", teacher_mode="max_t", p_target=0.90),
        "lam_anc": 0.1,
        "group": "mechanism_abl",
    },
    "M1_norec_L1_p09": {
        "cfg": _base_cfg(retriever_mode="anchor", selection_mode="M1", temporal_mode="none", p_target=0.90),
        "lam_anc": 0.1,
        "group": "mechanism_abl",
    },
}

UNIV_GATE_ABL_ARMS = tuple(ARM_SPECS.keys())
OTHER4_CORE_ARMS = ("full_elite_L1", "M0_elite_L1_p09", "M1_elite_L1_p09", "M1_elite_L1_p075")
