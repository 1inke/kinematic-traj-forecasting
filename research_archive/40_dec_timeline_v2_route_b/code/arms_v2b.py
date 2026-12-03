"""Arm specifications for Route B Stabilized & Lightweight Timeline-Continuation Decoder."""
from __future__ import annotations

from dataclasses import replace

from encoder_v22s import EncoderV22SpecConfig
from timeline_decoder_v2b import TimelineDecoderV2BConfig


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


def _dec(**overrides) -> TimelineDecoderV2BConfig:
    cfg = TimelineDecoderV2BConfig(
        variant="D3",
        d_model=64,
        n_heads=4,
        d_ff_state=64,
        d_couple=32,
        n_heads_couple=4,
        d_ff_couple=64,
        obs_len=8,
        pred_len=12,
        num_modes=20,
        n_state_layers=2,
        n_couple_layers=1,
        output_mode="vel",
        dt=0.4,
        dropout=0.1,
        layerscale_init=0.1,
    )
    return replace(cfg, **overrides)


ARM_SPECS_V2B: dict[str, dict] = {
    "ART_M1_v2b": {
        "enc_cfg": _enc_m1(),
        "dec_cfg": _dec(variant="ART", n_state_layers=0, n_couple_layers=0, output_mode="pos"),
        "lam_anc": 0.1, "w_cls": 0.2, "w_ts": 0.0, "w_m": 0.0, "soft_init": 0.15,
    },
    "D0_v2b_M1": {
        "enc_cfg": _enc_m1(),
        "dec_cfg": _dec(variant="D0", n_state_layers=0, n_couple_layers=0, output_mode="pos"),
        "lam_anc": 0.1, "w_cls": 0.2, "w_ts": 0.0, "w_m": 0.0, "soft_init": 0.15,
    },
    "D1_v2b_M1": {
        "enc_cfg": _enc_m1(),
        "dec_cfg": _dec(variant="D1", n_state_layers=2, n_couple_layers=1, output_mode="pos"),
        "lam_anc": 0.1, "w_cls": 0.2, "w_ts": 0.25, "w_m": 0.5, "soft_init": 0.15,
    },
    "D2_v2b_M1": {
        "enc_cfg": _enc_m1(),
        "dec_cfg": _dec(variant="D2", n_state_layers=2, n_couple_layers=1, output_mode="pos"),
        "lam_anc": 0.1, "w_cls": 0.2, "w_ts": 0.25, "w_m": 0.5, "soft_init": 0.15,
    },
    "D3_v2b_M1": {
        "enc_cfg": _enc_m1(),
        "dec_cfg": _dec(variant="D3", n_state_layers=2, n_couple_layers=1, output_mode="vel"),
        "lam_anc": 0.1, "w_cls": 0.2, "w_ts": 0.25, "w_m": 0.5, "soft_init": 0.15,
    },
    "D1_v2b_lts05": {
        "enc_cfg": _enc_m1(),
        "dec_cfg": _dec(variant="D1", n_state_layers=2, n_couple_layers=1, output_mode="pos"),
        "lam_anc": 0.1, "w_cls": 0.2, "w_ts": 0.5, "w_m": 0.5, "soft_init": 0.15,
    },
    "D3_v2b_lts05": {
        "enc_cfg": _enc_m1(),
        "dec_cfg": _dec(variant="D3", n_state_layers=2, n_couple_layers=1, output_mode="vel"),
        "lam_anc": 0.1, "w_cls": 0.2, "w_ts": 0.5, "w_m": 0.5, "soft_init": 0.15,
    },
    "D3_v2b_full": {
        "enc_cfg": _enc_m1(retriever_mode="all", selection_mode="full", p_target=1.0),
        "dec_cfg": _dec(variant="D3", n_state_layers=2, n_couple_layers=1, output_mode="vel"),
        "lam_anc": 0.0, "w_cls": 0.2, "w_ts": 0.25, "w_m": 0.5, "soft_init": 0.15,
    },
}

UNIV_V2B_ARMS = tuple(ARM_SPECS_V2B.keys())
OTHER4_V2B_CORE_ARMS = (
    "D0_v2b_M1",
    "D1_v2b_M1",
    "D2_v2b_M1",
    "D3_v2b_M1",
)
