"""Independent standard-library verifier for SELF-AUDIT-2-V22."""
from __future__ import annotations

from hashlib import sha256
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ASSETS_SHA256 = "80454a42143610b51f77c4b4b946819bfc87a921b98384fa9459b7800add4933"
FOLDS_5 = ("eth", "hotel", "univ", "zara01", "zara02")
P42_ARMS = ("full_tsa_L1", "M0_tsa_L1_p09", "M1_free_ste", "R_mirror_prior")
A4_ARMS = ("full_tsa_L1", "M1_free_ste", "R_mirror_prior")


def strict_loads(path: Path):
    def bad_const(val: str):
        raise ValueError(f"Disallowed JSON constant {val!r} in {path}")
    return json.loads(path.read_text(encoding="utf-8"), parse_constant=bad_const)


def verify_files() -> dict[str, str]:
    manifest = strict_loads(ROOT / "FILES.json")
    actual = {}
    for p in sorted(ROOT.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(ROOT).as_posix()
        if rel == "FILES.json" or "__pycache__" in p.parts:
            continue
        actual[rel] = sha256(p.read_bytes()).hexdigest()
    if actual != manifest:
        missing = sorted(set(manifest) - set(actual))
        extra = sorted(set(actual) - set(manifest))
        changed = sorted(k for k in set(actual) & set(manifest) if actual[k] != manifest[k])
        raise AssertionError(f"FILES.json mismatch: missing={missing}, extra={extra}, changed={changed}")
    return manifest


def check_finite_tree(obj, where: str) -> None:
    if isinstance(obj, bool) or obj is None or isinstance(obj, str):
        return
    if isinstance(obj, (int, float)):
        assert math.isfinite(float(obj)), f"Non-finite value at {where}: {obj}"
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            check_finite_tree(v, f"{where}[{i}]")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            check_finite_tree(v, f"{where}.{k}")


def main() -> None:
    manifest = verify_files()
    status = strict_loads(ROOT / "STATUS.json")
    assert status["execution"] == "COMPLETE"
    assert status["assets_sha256"] == ASSETS_SHA256

    a0 = strict_loads(ROOT / "results" / "A0_ALIGN_MC.json")
    check_finite_tree(a0, "A0_ALIGN_MC")
    assert a0["MC_A1_3_cpa_analytic"]["pass"] is True
    for f in FOLDS_5:
        fv = a0["folds"][f]
        assert fv["MC0_alignment"]["pass"] is True, f
        assert fv["MC_A1_1_conflict_match"]["pass"] is True, f
        assert fv["MC_A1_2_split_mc5_mc8"]["pass"] is True, f

    a1 = strict_loads(ROOT / "results" / "A1_THREAT_STRATA.json")
    a2 = strict_loads(ROOT / "results" / "A2_SUBGROUP_POWER.json")
    a3 = strict_loads(ROOT / "results" / "A3_GATE_BOUNDS.json")
    a4 = strict_loads(ROOT / "results" / "A4_SAME_PLACE.json")
    mc9 = strict_loads(ROOT / "results" / "MC_I3_9_SPOTCHECK.json")
    for name, doc in (("A1", a1), ("A2", a2), ("A3", a3), ("A4", a4), ("MC9", mc9)):
        check_finite_tree(doc, name)

    i3_jsons = sorted((ROOT / "results" / "i3_cache").glob("*.json"))
    assert len(i3_jsons) == int(status["total_a4_tasks"]) == 48
    for jf in i3_jsons:
        m = strict_loads(jf)
        assert float(m["solo_max_diff"]) < 1e-5, jf.name

    for f in FOLDS_5:
        mc = a4["mc_i3_1_to_9"][f]
        assert mc["mc_i3_1_pass"] is True, f
        assert mc["mc_i3_5_pass"] is True, f
        assert mc["mc_i3_6_pass"] is True, f
        assert mc["mc_i3_9_spotcheck"]["pass"] is True, f
        assert abs(float(mc["mc_i3_9_spotcheck"]["rel_err_minFDE"]) - float(mc9[f]["rel_err_minFDE"])) <= 1e-12, f
        if f != "zara02":
            assert mc["mc_i3_7_pass"] is True, f
        else:
            for arm in A4_ARMS:
                assert a4["p42"][arm][f]["verdict_hard_yes"] == "INVALID_MC_I3_7", (arm, f)

    # Cross-check STATUS numbers against A1, A3, A4
    for arm in P42_ARMS:
        s1 = status["a1_macro_5fold"][arm]
        r1 = a1["macro_primary_hard_no_i2a"][arm]["macro_5fold_with_eth"]
        assert s1["verdict"] == r1["verdict"]
        assert abs(float(s1["L_delta_m"]) - float(r1["bins_I2a"]["L"]["delta"])) <= 1e-9
        assert abs(float(s1["H_delta_m"]) - float(r1["bins_I2a"]["H"]["delta"])) <= 1e-9

        s3 = status["a3_macro_5fold"][arm]
        r3 = a3["p42"][arm]
        assert s3["verdict_R1"] == r3["summary"]["verdict_R1"]
        assert s3["verdict_R2"] == r3["summary"]["verdict_R2"]
        assert abs(float(s3["G2_R1_sv_pct"]) - float(r3["macro"]["G2_R1"]["minFDE"]["sv_pct"])) <= 1e-9
        assert abs(float(s3["G2_R2_sv_pct"]) - float(r3["macro"]["G2_R2"]["minFDE"]["sv_pct"])) <= 1e-9
        assert abs(float(s3["auroc_macro_weighted"]) - float(r3["summary"]["auroc_macro_weighted"])) <= 1e-9

    for arm in A4_ARMS:
        s4 = status["a4_reliable_macro_3fold"][arm]
        r4 = a4["macro"][arm]["reliable_folds_only"]
        assert s4["verdict_hard_yes"] == r4["verdict_hard_yes"]
        assert abs(float(s4["hard_yes_RF"]) - float(r4["hard_yes_RF"]["rf"])) <= 1e-9

    print(f"REANALYZE_PASS study={status['study']} files={len(manifest)} i3_tasks={len(i3_jsons)}")


if __name__ == "__main__":
    main()
