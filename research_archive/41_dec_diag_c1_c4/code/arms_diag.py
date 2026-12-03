"""Arm and job specifications for C1, C3, C4 diagnostic round."""
from __future__ import annotations

from dataclasses import replace

from encoder_v22s import EncoderV22SpecConfig
from timeline_decoder_diag import TimelineDecoderDiagConfig

SEEDS = (42, 43, 44)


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


def _dec(**overrides) -> TimelineDecoderDiagConfig:
    cfg = TimelineDecoderDiagConfig(
        variant="D0",
        d_model=64,
        n_heads=4,
        d_ff_state=64,
        d_couple=32,
        n_heads_couple=4,
        d_ff_couple=64,
        obs_len=8,
        pred_len=12,
        num_modes=20,
        n_state_layers=0,
        n_couple_layers=0,
        output_mode="pos",
        dt=0.4,
        dropout=0.1,
        layerscale_init=0.1,
    )
    return replace(cfg, **overrides)


ARM_SPECS_DIAG: dict[str, dict] = {
    "ART_M1_v2b": {
        "enc_cfg": _enc_m1(),
        "dec_cfg": _dec(variant="ART"),
        "lam_anc": 0.1, "w_cls": 0.2, "w_ts": 0.0, "w_m": 0.0, "soft_init": 0.15,
    },
    "D0_v2b_M1": {
        "enc_cfg": _enc_m1(),
        "dec_cfg": _dec(variant="D0"),
        "lam_anc": 0.1, "w_cls": 0.2, "w_ts": 0.0, "w_m": 0.0, "soft_init": 0.15,
    },
    "D0_E_only_M1": {
        "enc_cfg": _enc_m1(),
        "dec_cfg": _dec(variant="D0_E_only"),
        "lam_anc": 0.1, "w_cls": 0.2, "w_ts": 0.0, "w_m": 0.0, "soft_init": 0.15,
    },
    "ART_h_pool_M1": {
        "enc_cfg": _enc_m1(),
        "dec_cfg": _dec(variant="ART_h_pool"),
        "lam_anc": 0.1, "w_cls": 0.2, "w_ts": 0.0, "w_m": 0.0, "soft_init": 0.15,
    },
}


def build_diag_jobs() -> list[dict]:
    jobs: list[dict] = []
    # C1: 12 runs (sparse 4 folds x ART_M1_v2b x 3 seeds)
    for fold in ("eth", "hotel", "zara01", "zara02"):
        for seed in SEEDS:
            jobs.append({
                "group": "C1",
                "run_id": f"{fold}_ART_M1_v2b_s{seed}",
                "fold": fold,
                "arm": "ART_M1_v2b",
                "seed": seed,
                "target_budget": None,
                "subsample_seed": 20261203,
            })
    # C3: 6 runs (univ x {D0_E_only_M1, ART_h_pool_M1} x 3 seeds)
    for arm in ("D0_E_only_M1", "ART_h_pool_M1"):
        for seed in SEEDS:
            jobs.append({
                "group": "C3",
                "run_id": f"univ_{arm}_s{seed}",
                "fold": "univ",
                "arm": arm,
                "seed": seed,
                "target_budget": None,
                "subsample_seed": 20261203,
            })
    # C4: 6 runs (zara02 train subsampled to ~9900 targets x {ART_M1_v2b, D0_v2b_M1} x 3 seeds)
    for arm in ("ART_M1_v2b", "D0_v2b_M1"):
        for seed in SEEDS:
            jobs.append({
                "group": "C4",
                "run_id": f"zara02_sub9900_{arm}_s{seed}",
                "fold": "zara02",
                "arm": arm,
                "seed": seed,
                "target_budget": 9900,
                "subsample_seed": 20261203,
            })
    return jobs


DIAG_JOBS = tuple(build_diag_jobs())
