"""Independent standard-library verifier for ENC-ANC-SUP-ETHUCY."""
from __future__ import annotations

from hashlib import sha256
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ASSETS_SHA256 = "80454a42143610b51f77c4b4b946819bfc87a921b98384fa9459b7800add4933"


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


def recompute_and_verify(status: dict) -> int:
    runs_dir = ROOT / "results" / "local_anc_sup" / "runs"
    study_sum = strict_loads(ROOT / "results" / "local_anc_sup" / "STUDY_SUMMARY.json")
    grouped = {}
    total = 0
    for rf in sorted(runs_dir.glob("*/RESULT.json")):
        total += 1
        j = strict_loads(rf)
        assert j["status"] == "PASS", rf
        check_finite_tree(j["test_summary"], f"{rf.parent.name}.test_summary")
        if j.get("val_dense_summary") is not None:
            check_finite_tree(j["val_dense_summary"], f"{rf.parent.name}.val_dense_summary")
        setting = str(j["setting"])
        is_ref = ("_REF_" in rf.parent.name) or (int(j["seed"]) == 99)
        arm_key = "REF_full_tsa_L1" if is_ref else str(j["arm"])
        grouped.setdefault((setting, arm_key), []).append(j)

    def check_bucket(setting: str, summary_key: str, target_arms: dict, status_arms: dict, check_recall: bool) -> None:
        for (s, arm_key), items in sorted(grouped.items()):
            if s != setting:
                continue
            items_sorted = sorted(items, key=lambda x: int(x["seed"]))
            for sec in ("overall", "dense"):
                for m in ("minADE", "minFDE", "J_cov", "Top1_FDE", "eff_good_clusters", "jerk_p95"):
                    mean_val = sum(float(it[summary_key][sec][m]) for it in items_sorted) / len(items_sorted)
                    assert abs(mean_val - float(status_arms[arm_key][sec][m])) <= 1e-9, (setting, arm_key, sec, m)
                    if arm_key != "REF_full_tsa_L1" and arm_key in target_arms:
                        assert abs(mean_val - float(target_arms[arm_key][sec][m]["mean"])) <= 1e-9, (setting, arm_key, sec, m)
            if check_recall:
                for k_src, k_dst in (
                    ("E1_recall", "E1_recall"),
                    ("E2b_recall", "E2b_recall"),
                    ("E2c_recall", "E2c_recall"),
                ):
                    vals = [it[summary_key]["recall_stage1"].get(k_src) for it in items_sorted]
                    if all(v is not None for v in vals):
                        mean_val = sum(float(v) for v in vals) / len(vals)
                        assert abs(mean_val - float(status_arms[arm_key]["recall_and_mc"][k_dst])) <= 1e-9, (setting, arm_key, k_dst)
                        if arm_key != "REF_full_tsa_L1" and arm_key in target_arms:
                            assert abs(mean_val - float(target_arms[arm_key]["recall_and_mc"][k_dst]["mean"])) <= 1e-9, (setting, arm_key, k_dst)
                mc5_vals = [it[summary_key]["manipulation_checks"].get("MC5_near2m_recall_dense") for it in items_sorted]
                if all(v is not None for v in mc5_vals):
                    mc5_mean = sum(float(v) for v in mc5_vals) / len(mc5_vals)
                    assert abs(mc5_mean - float(status_arms[arm_key]["recall_and_mc"]["MC5_near_recall"])) <= 1e-9
                    if arm_key != "REF_full_tsa_L1" and arm_key in target_arms:
                        assert abs(mc5_mean - float(target_arms[arm_key]["recall_and_mc"]["MC5_near_recall"]["mean"])) <= 1e-9
                mc1_mean = sum(float(it[summary_key]["manipulation_checks"]["MC1_disp_m_all"]) for it in items_sorted) / len(items_sorted)
                assert abs(mc1_mean - float(status_arms[arm_key]["recall_and_mc"]["MC1_disp_m"])) <= 1e-9
                if arm_key != "REF_full_tsa_L1" and arm_key in target_arms:
                    assert abs(mc1_mean - float(target_arms[arm_key]["recall_and_mc"]["MC1_disp_m"]["mean"])) <= 1e-9

    sa = status["setting_arm_means"]
    check_bucket("S_U", "test_summary", study_sum["S_U"]["arms"], sa["S_U"], check_recall=True)
    check_bucket("S_Z", "test_summary", study_sum["S_Z"]["test_zara01"]["arms"], sa["S_Z_test_zara01"], check_recall=False)
    check_bucket("S_Z", "val_dense_summary", study_sum["S_Z"]["val_students_dense"]["arms"], sa["S_Z_val_students_dense"], check_recall=True)
    return total


def main() -> None:
    manifest = verify_files()
    status = strict_loads(ROOT / "STATUS.json")
    assert status["execution"] == "COMPLETE"
    assert status["assets_sha256"] == ASSETS_SHA256
    assert status["precheck_pass"] is True
    precheck = strict_loads(ROOT / "results" / "PRECHECK_PC1_PC3.json")
    assert precheck["PRECHECK_PASS"] is True
    local_status = strict_loads(ROOT / "results" / "local_anc_sup" / "STATUS.json")
    assert local_status["status"] == "COMPLETE"

    total = recompute_and_verify(status)
    assert total == int(status["total_runs"]) == int(status["passed_runs"]) == 26
    print(f"REANALYZE_PASS study={status['study']} files={len(manifest)} runs={total}")


if __name__ == "__main__":
    main()
