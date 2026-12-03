"""Independent standard-library verifier for ENC-REF-TOPP-ETHUCY."""
from __future__ import annotations

from hashlib import sha256
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ASSETS_SHA256 = "80454a42143610b51f77c4b4b946819bfc87a921b98384fa9459b7800add4933"
SUMMARY_SPECS = [["results/univ_ref_abl/runs", "results/univ_ref_abl/STUDY_SUMMARY.json"], ["results/other4_ref_core/runs", "results/other4_ref_core/STUDY_SUMMARY.json"]]
EXTRA_JSON_CHECKS = ["results/FIVEFOLD_REF_TOPP_AUDIT.json", "results/univ_ref_abl/E_R2_DISTRACTOR.json", "results/univ_ref_abl/E_R3_COUNTERFACTUAL.json", "results/univ_ref_abl/E_R4_DENSITY_DRIFT.json", "results/other4_ref_core/E_R2_DISTRACTOR.json", "results/other4_ref_core/E_R3_COUNTERFACTUAL.json", "results/other4_ref_core/E_R4_DENSITY_DRIFT.json"]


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


def recompute_from_runs(runs_rel: str) -> dict:
    runs_dir = ROOT / runs_rel
    grouped = {}
    total = 0
    for rf in sorted(runs_dir.glob("*/RESULT.json")):
        total += 1
        j = strict_loads(rf)
        assert j["status"] == "PASS", rf
        ts = j["test_summary"]
        for k, v in ts.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                assert math.isfinite(float(v)), (rf, k, v)
        grouped.setdefault(("zara02_sub9900" if rf.parent.name.startswith("zara02_sub9900_") else j["fold"], j["arm"]), []).append(j)
    means = {}
    for (fold, arm), items in grouped.items():
        row = {"seeds": sorted(int(x["seed"]) for x in items)}
        for m in ("minADE", "minFDE", "Top1_ADE", "Top1_FDE", "J_cov", "J_cont", "eff_good_clusters", "brier_minFDE", "mean_k_star", "zero_nb_rate", "nonsolo_zero_nb_rate", "jerk_p95", "acc_p95"):
            vals = [x["test_summary"].get(m) for x in items]
            if all(v is not None for v in vals):
                row[m] = sum(float(v) for v in vals) / len(vals)
        means.setdefault(fold, {})[arm] = row
    return {"total": total, "means": means}


def main() -> None:
    manifest = verify_files()
    status = strict_loads(ROOT / "STATUS.json")
    assert status["execution"] == "COMPLETE"
    assert status["assets_sha256"] == ASSETS_SHA256

    grand_runs = 0
    seen_runs_dirs = set()
    all_means = {}
    for runs_rel, summary_rel in SUMMARY_SPECS:
        rec = recompute_from_runs(runs_rel)
        if runs_rel not in seen_runs_dirs:
            seen_runs_dirs.add(runs_rel)
            grand_runs += rec["total"]
        for f, amap in rec["means"].items():
            all_means.setdefault(f, {}).update(amap)
        if summary_rel:
            summ = strict_loads(ROOT / summary_rel)
            fs = summ.get("fold_summaries", {})
            if not fs:
                # Support C1/C3/C4 diagnostic summary blocks if keyed differently
                for blk in ("C1_sparse_folds_ART_M1_v2b",):
                    for fold, arow in summ.get(blk, {}).items():
                        arm = arow.get("arm")
                        if fold in rec["means"] and arm in rec["means"][fold]:
                            r_arm = rec["means"][fold][arm]
                            for m in ("minADE", "minFDE", "Top1_FDE", "J_cov"):
                                assert abs(r_arm[m] - float(arow[m]["mean"])) <= 1e-9, (fold, arm, m)
                for fold, blk in (("univ", "C3_univ_arms"), ("zara02_sub9900", "C4_zara02_sub9900_arms")):
                    for arm, arow in summ.get(blk, {}).items():
                        if fold in rec["means"] and arm in rec["means"][fold]:
                            r_arm = rec["means"][fold][arm]
                            for m in ("minADE", "minFDE", "Top1_FDE", "J_cov"):
                                assert abs(r_arm[m] - float(arow[m]["mean"])) <= 1e-9, (fold, arm, m)
            for fold, fobj in fs.items():
                if fold not in rec["means"]:
                    continue
                for arm, arow in fobj.get("arm_means", {}).items():
                    if arm not in rec["means"][fold]:
                        continue
                    r_arm = rec["means"][fold][arm]
                    for m in ("minADE", "minFDE", "Top1_FDE", "J_cov"):
                        if m in r_arm and isinstance(arow.get(m), dict) and "mean" in arow[m]:
                            assert abs(r_arm[m] - float(arow[m]["mean"])) <= 1e-9, (fold, arm, m)

    for rel in EXTRA_JSON_CHECKS:
        obj = strict_loads(ROOT / rel)
        assert obj, rel

    assert grand_runs == int(status["total_runs"]) == int(status["passed_runs"])
    for fold, amap in status.get("fold_arm_means", {}).items():
        for arm, row in amap.items():
            for m in ("minADE", "minFDE", "Top1_FDE", "J_cov"):
                if m in row:
                    assert abs(float(row[m]) - all_means[fold][arm][m]) <= 1e-9, (fold, arm, m)

    print(f"REANALYZE_PASS study={status['study']} files={len(manifest)} runs={grand_runs}")


if __name__ == "__main__":
    main()
