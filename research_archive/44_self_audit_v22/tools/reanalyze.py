"""Independent standard-library verifier for SELF-AUDIT-V22."""
from __future__ import annotations

from hashlib import sha256
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ASSETS_SHA256 = "80454a42143610b51f77c4b4b946819bfc87a921b98384fa9459b7800add4933"
FOLDS_5 = ("eth", "hotel", "univ", "zara01", "zara02")
CORE_ARMS = ("full_tsa_L1", "M0_tsa_L1_p09", "M1_free_ste", "R_mirror_prior")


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

    mc = strict_loads(ROOT / "results" / "SELF_AUDIT_MC.json")
    assert mc["MC1_reproduce_RESULT_json"]["all_87_pass"] is True
    assert mc["MC2_MC3_MC4_model_isolation"]["all_87_mc3_pass"] is True
    check_finite_tree(mc, "SELF_AUDIT_MC")

    splits_mc = strict_loads(ROOT / "results" / "SPLIT_MC5_MC8.json")
    for skey, srow in splits_mc.items():
        for mode in ("I2a", "I2b"):
            assert float(srow[mode]["mc5_max_abs_diff"]) == 0.0, (skey, mode)

    summary = strict_loads(ROOT / "results" / "SELF_AUDIT_SUMMARY.json")
    check_finite_tree(summary, "SELF_AUDIT_SUMMARY")

    diag = strict_loads(ROOT / "results" / "ENCOUNTER_SUBGROUP_DIAGNOSIS.json")
    check_finite_tree(diag, "ENCOUNTER_SUBGROUP_DIAGNOSIS")
    assert set(diag["fold_composition"].keys()) == set(FOLDS_5)

    cache_files = sorted((ROOT / "results" / "per_run_cache").glob("*.json"))
    assert len(cache_files) == int(status["total_tasks"]) == int(status["passed_mc1_tasks"]) == 87

    grouped = {}
    for cf in cache_files:
        m = strict_loads(cf)
        assert m["mc1"]["pass"] is True, cf.name
        assert float(m["mc3_solo_max_diff"]) < 1e-6, cf.name
        check_finite_tree(m["quick_sv_pct"], cf.name)
        gkey = f"{m['suite']}|{m['fold']}|{m['arm']}"
        grouped.setdefault(gkey, []).append(m)

    assert len(grouped) == len(summary["groups"]) == 29
    for gkey, items in sorted(grouped.items()):
        for iv in ("I1", "I2a", "I2b"):
            # per_run_cache uses float64 while SUMMARY reloads float32 arrays -> max diff <= 6e-7 < 1e-5
            mean_q = sum(float(it["quick_sv_pct"][f"{iv}_minFDE"]) for it in items) / len(items)
            s_val = float(summary["groups"][gkey]["interventions"][iv]["minFDE"]["sv_pct"])
            assert abs(mean_q - s_val) <= 1e-5, (gkey, iv, mean_q, s_val)

    for arm in CORE_ARMS:
        for iv in ("I1", "I2a", "I2b"):
            fold_means = [
                float(summary["groups"][f"p42|{f}|{arm}"]["interventions"][iv]["minFDE"]["sv_pct"])
                for f in FOLDS_5
            ]
            macro_recomp = sum(fold_means) / 5.0
            macro_sum = float(summary["fivefold_macro_p42_core"][arm][iv]["minFDE"]["sv_pct"])
            macro_st = float(status["fivefold_macro_p42_core"][arm][iv]["minFDE"]["sv_pct"])
            assert abs(macro_recomp - macro_sum) <= 1e-9, (arm, iv, macro_recomp, macro_sum)
            assert abs(macro_sum - macro_st) <= 1e-9, (arm, iv, macro_sum, macro_st)

    print(f"REANALYZE_PASS study={status['study']} files={len(manifest)} tasks={len(cache_files)}")


if __name__ == "__main__":
    main()
