"""Arm specifications for Reference-Admitted Top-p Encoder studies (E-R1 through E-R5)."""
from __future__ import annotations

from dataclasses import replace

from encoder_ref_topp import EncoderRefTopPConfig


def _base(**overrides) -> EncoderRefTopPConfig:
    cfg = EncoderRefTopPConfig(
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
        selection_mode="ref_topp",
        ref_mode="mirror",
        grad_mode="logit_prior",
        r_c=1.2,
        k_max=12,
        p_target=0.90,
        tau_s=1.0,
        b0_init=-0.5,
        temporal_mode="temporal_self_attn",
        use_time_decay=True,
        lam_t=2.0,
        dropout=0.1,
    )
    return replace(cfg, **overrides)


ARM_SPECS_REF: dict[str, dict] = {
    # Core 4 arms (all 5 folds x 3 seeds)
    "full_tsa_L1": {
        "cfg": _base(retriever_mode="all", selection_mode="full", ref_mode="free_scalar", grad_mode="none", p_target=1.0),
        "lam_anc": 0.0,
    },
    "M0_tsa_L1_p09": {
        "cfg": _base(retriever_mode="anchor", selection_mode="M0", ref_mode="free_scalar", grad_mode="none", p_target=0.90),
        "lam_anc": 0.1,
    },
    "M1_free_ste": {
        "cfg": _base(retriever_mode="anchor", selection_mode="M1", ref_mode="free_scalar", grad_mode="ste", p_target=0.90),
        "lam_anc": 0.1,
    },
    "R_mirror_prior": {
        "cfg": _base(retriever_mode="anchor", selection_mode="ref_topp", ref_mode="mirror", grad_mode="logit_prior", r_c=1.2, k_max=12, p_target=0.90),
        "lam_anc": 0.1,
    },
    # 2x2 H1/H2 cross cells (univ x 3 seeds)
    "A_mirror_ste": {
        "cfg": _base(retriever_mode="anchor", selection_mode="ref_topp", ref_mode="mirror", grad_mode="ste", r_c=1.2, k_max=12, p_target=0.90),
        "lam_anc": 0.1,
    },
    "A_free_prior": {
        "cfg": _base(retriever_mode="anchor", selection_mode="ref_topp", ref_mode="free_scalar", grad_mode="logit_prior", k_max=12, p_target=0.90),
        "lam_anc": 0.1,
    },
    # E-R5 sensitivity grid (univ & zara01, seed 42)
    "R_rc08": {
        "cfg": _base(r_c=0.8),
        "lam_anc": 0.1,
    },
    "R_rc20": {
        "cfg": _base(r_c=2.0),
        "lam_anc": 0.1,
    },
    "R_kmax8": {
        "cfg": _base(k_max=8),
        "lam_anc": 0.1,
    },
    "R_kmax16": {
        "cfg": _base(k_max=16),
        "lam_anc": 0.1,
    },
    "R_p10": {
        "cfg": _base(p_target=1.0),
        "lam_anc": 0.1,
    },
}

UNIV_CORE_ARMS = ("full_tsa_L1", "M0_tsa_L1_p09", "M1_free_ste", "A_mirror_ste", "A_free_prior", "R_mirror_prior")
OTHER4_CORE_ARMS = ("full_tsa_L1", "M0_tsa_L1_p09", "M1_free_ste", "R_mirror_prior")
SENS_ARMS = ("R_rc08", "R_rc20", "R_kmax8", "R_kmax16", "R_p10")
