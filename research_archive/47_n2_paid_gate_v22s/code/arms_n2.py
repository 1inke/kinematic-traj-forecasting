"""Arm specifications for EXP-N2-GATE (Stage 1 lambda grid + Stage 2 four main arms)."""
from __future__ import annotations

from dataclasses import replace

from encoder_v22s import EncoderV22SpecConfig

STAGE1_LAM_GRID: dict[str, float] = {
    "N2_lam_0": 0.0,
    "N2_lam_0p003": 0.003,
    "N2_lam_0p01": 0.01,
    "N2_lam_0p03": 0.03,
    "N2_lam_0p1": 0.1,
}

MAIN_ARMS = ("B0_A0", "B1_full", "N2_0", "N2_star")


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


def get_stage1_grid() -> dict[str, float]:
    return dict(STAGE1_LAM_GRID)


def build_arm_spec(arm: str, lam_star: float = 0.0) -> dict:
    if arm == "B0_A0":
        return {
            "alias": "B0_A0",
            "cfg": _base(retriever_mode="fixed_anchor", selection_mode="M1", p_target=0.90),
            "lam_price": 0.0,
        }
    if arm == "B1_full":
        return {
            "alias": "B1_full",
            "cfg": _base(retriever_mode="fixed_anchor", selection_mode="full", p_target=1.0),
            "lam_price": 0.0,
        }
    if arm == "N2_0":
        return {
            "alias": "N2_0",
            "cfg": _base(retriever_mode="fixed_anchor", selection_mode="N2", p_target=1.0),
            "lam_price": 0.0,
        }
    if arm == "N2_star":
        return {
            "alias": "N2_star",
            "cfg": _base(retriever_mode="fixed_anchor", selection_mode="N2", p_target=1.0),
            "lam_price": float(lam_star),
        }
    if arm in STAGE1_LAM_GRID:
        lam_val = float(STAGE1_LAM_GRID[arm])
        return {
            "alias": arm,
            "cfg": _base(retriever_mode="fixed_anchor", selection_mode="N2", p_target=1.0),
            "lam_price": lam_val,
        }
    raise KeyError(f"Unknown N2 arm={arm!r}")
