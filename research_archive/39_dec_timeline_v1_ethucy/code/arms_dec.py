"""Arm specifications for Timeline-Continuation Intent-State Decoupled Decoder studies."""
from __future__ import annotations

from dataclasses import replace

from encoder_v22s import EncoderV22SpecConfig
from timeline_decoder import TimelineDecoderConfig


def _enc_m1(**overrides) -> EncoderV22SpecConfig:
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


def _dec(**overrides) -> TimelineDecoderConfig:
    cfg = TimelineDecoderConfig(
        variant="D3",
        d_model=64,
        n_heads=4,
        d_ff=128,
        obs_len=8,
        pred_len=12,
        num_modes=20,
        n_state_layers=2,
        n_couple_layers=1,
        output_mode="vel",
        dt=0.4,
        dropout=0.1,
    )
    return replace(cfg, **overrides)


ARM_SPECS_DEC: dict[str, dict] = {
    "ART_M1": {
        "enc_cfg": _enc_m1(),
        "dec_cfg": _dec(variant="ART", n_state_layers=0, n_couple_layers=0, output_mode="pos"),
        "lam_anc": 0.1, "w_cls": 1.0, "w_ts": 0.0, "w_m": 0.0,
    },
    "D0_query_M1": {
        "enc_cfg": _enc_m1(),
        "dec_cfg": _dec(variant="D0", n_state_layers=0, n_couple_layers=0, output_mode="pos"),
        "lam_anc": 0.1, "w_cls": 1.0, "w_ts": 0.0, "w_m": 0.0,
    },
    "D1_demo_pos_M1": {
        "enc_cfg": _enc_m1(),
        "dec_cfg": _dec(variant="D1", n_state_layers=2, n_couple_layers=1, output_mode="pos"),
        "lam_anc": 0.1, "w_cls": 1.0, "w_ts": 1.0, "w_m": 1.0,
    },
    "D2_timeline_pos_M1": {
        "enc_cfg": _enc_m1(),
        "dec_cfg": _dec(variant="D2", n_state_layers=2, n_couple_layers=1, output_mode="pos"),
        "lam_anc": 0.1, "w_cls": 1.0, "w_ts": 1.0, "w_m": 1.0,
    },
    "D3_timeline_vel_M1": {
        "enc_cfg": _enc_m1(),
        "dec_cfg": _dec(variant="D3", n_state_layers=2, n_couple_layers=1, output_mode="vel"),
        "lam_anc": 0.1, "w_cls": 1.0, "w_ts": 1.0, "w_m": 1.0,
    },
    "D3_no_lts_M1": {
        "enc_cfg": _enc_m1(),
        "dec_cfg": _dec(variant="D3", n_state_layers=2, n_couple_layers=1, output_mode="vel"),
        "lam_anc": 0.1, "w_cls": 1.0, "w_ts": 0.0, "w_m": 1.0,
    },
    "D3_lts05_M1": {
        "enc_cfg": _enc_m1(),
        "dec_cfg": _dec(variant="D3", n_state_layers=2, n_couple_layers=1, output_mode="vel"),
        "lam_anc": 0.1, "w_cls": 1.0, "w_ts": 0.5, "w_m": 1.0,
    },
    "D3_s1c1_M1": {
        "enc_cfg": _enc_m1(),
        "dec_cfg": _dec(variant="D3", n_state_layers=1, n_couple_layers=1, output_mode="vel"),
        "lam_anc": 0.1, "w_cls": 1.0, "w_ts": 1.0, "w_m": 1.0,
    },
    "D3_s2c2_M1": {
        "enc_cfg": _enc_m1(),
        "dec_cfg": _dec(variant="D3", n_state_layers=2, n_couple_layers=2, output_mode="vel"),
        "lam_anc": 0.1, "w_cls": 1.0, "w_ts": 1.0, "w_m": 1.0,
    },
    "D3_timeline_vel_full": {
        "enc_cfg": _enc_m1(retriever_mode="all", selection_mode="full", p_target=1.0),
        "dec_cfg": _dec(variant="D3", n_state_layers=2, n_couple_layers=1, output_mode="vel"),
        "lam_anc": 0.0, "w_cls": 1.0, "w_ts": 1.0, "w_m": 1.0,
    },
}

UNIV_DEC_ABL_ARMS = tuple(ARM_SPECS_DEC.keys())
OTHER4_DEC_CORE_ARMS = (
    "D0_query_M1",
    "D1_demo_pos_M1",
    "D2_timeline_pos_M1",
    "D3_timeline_vel_M1",
)
