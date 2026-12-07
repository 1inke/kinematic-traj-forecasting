"""Arm specifications for EXP-DEMO-FAIR (shared A0 fixed_anchor M1 encoder + 8 decoder arms)."""
from __future__ import annotations

from dataclasses import replace

from demo_fair_decoder import DemoFairDecoderConfig
from encoder_v22s import EncoderV22SpecConfig


def _enc_a0(**overrides) -> EncoderV22SpecConfig:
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
        retriever_mode="fixed_anchor",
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


def _dec(**overrides) -> DemoFairDecoderConfig:
    cfg = DemoFairDecoderConfig(
        variant="S_D1",
        context_mode="social",
        has_state_branch=True,
        use_bypass=False,
        d_model=64,
        n_heads=4,
        d_ff=64,
        d_ff_mode=64,
        n_mode_sa_layers=1,
        n_state_sa_layers=1,
        n_couple_layers=1,
        obs_len=8,
        pred_len=12,
        num_modes=20,
        output_mode="pos",
        dropout=0.1,
        layerscale_init=0.1,
    )
    return replace(cfg, **overrides)


ARM_SPECS_DEMO_FAIR: dict[str, dict] = {
    "R_ART": {
        "enc_cfg": _enc_a0(),
        "dec_cfg": _dec(variant="ART", context_mode="none", has_state_branch=False),
        "lam_anc": 0.0, "w_cls": 0.2, "w_ts": 0.0, "w_m": 0.0, "soft_init": 0.15,
    },
    "R_D0": {
        "enc_cfg": _enc_a0(),
        "dec_cfg": _dec(variant="R_D0", context_mode="history", has_state_branch=False),
        "lam_anc": 0.0, "w_cls": 0.2, "w_ts": 0.0, "w_m": 0.0, "soft_init": 0.15,
    },
    "S_D0": {
        "enc_cfg": _enc_a0(),
        "dec_cfg": _dec(variant="S_D0", context_mode="social", has_state_branch=False),
        "lam_anc": 0.0, "w_cls": 0.2, "w_ts": 0.0, "w_m": 0.0, "soft_init": 0.15,
    },
    "S_D0_wide": {
        "enc_cfg": _enc_a0(),
        "dec_cfg": _dec(
            variant="S_D0_wide",
            context_mode="social",
            has_state_branch=False,
            d_ff_mode=224,
            n_mode_sa_layers=3,
        ),
        "lam_anc": 0.0, "w_cls": 0.2, "w_ts": 0.0, "w_m": 0.0, "soft_init": 0.15,
    },
    "S_D1": {
        "enc_cfg": _enc_a0(),
        "dec_cfg": _dec(variant="S_D1", context_mode="social", has_state_branch=True, use_bypass=False),
        "lam_anc": 0.0, "w_cls": 0.2, "w_ts": 0.25, "w_m": 0.5, "soft_init": 0.15,
    },
    "S_D1_byp": {
        "enc_cfg": _enc_a0(),
        "dec_cfg": _dec(variant="S_D1_byp", context_mode="social", has_state_branch=True, use_bypass=True),
        "lam_anc": 0.0, "w_cls": 0.2, "w_ts": 0.25, "w_m": 0.5, "soft_init": 0.15,
    },
    "H_D1": {
        "enc_cfg": _enc_a0(),
        "dec_cfg": _dec(variant="H_D1", context_mode="history", has_state_branch=True, use_bypass=False),
        "lam_anc": 0.0, "w_cls": 0.2, "w_ts": 0.25, "w_m": 0.5, "soft_init": 0.15,
    },
    "S_D1_noaux": {
        "enc_cfg": _enc_a0(),
        "dec_cfg": _dec(variant="S_D1_noaux", context_mode="social", has_state_branch=True, use_bypass=False),
        "lam_anc": 0.0, "w_cls": 0.2, "w_ts": 0.0, "w_m": 0.0, "soft_init": 0.15,
    },
}

MAIN7_ARMS = ("R_ART", "R_D0", "S_D0", "S_D0_wide", "S_D1", "S_D1_byp", "H_D1")
ALL8_ARMS = ("R_ART", "R_D0", "S_D0", "S_D0_wide", "S_D1", "S_D1_byp", "H_D1", "S_D1_noaux")
