"""Independent standard-library verifier for PATH-KEEP-V22."""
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


def main() -> None:
    manifest = verify_files()
    status = strict_loads(ROOT / "STATUS.json")
    assert status["execution"] == "COMPLETE"
    assert status["assets_sha256"] == ASSETS_SHA256

    mc = strict_loads(ROOT / "results" / "MC_PATH_KEEP.json")
    summary = strict_loads(ROOT / "results" / "PATH_KEEP_SUMMARY.json")
    overlap = strict_loads(ROOT / "results" / "definition_overlap.json")
    for name, doc in (("MC_PATH_KEEP", mc), ("PATH_KEEP_SUMMARY", summary), ("definition_overlap", overlap)):
        check_finite_tree(doc, name)

    assert mc["MC5"]["pass"] is True
    for fold, row in mc["MC1"].items():
        assert row["pass"] is True, fold
    for tid, row in mc["MC2_MC3_MC4"].items():
        assert row["mc2_pass"] is True and row["mc3_pass"] is True and row["mc4_pass"] is True, tid

    cache_jsons = sorted((ROOT / "results" / "per_run_cache").glob("*.json"))
    assert len(cache_jsons) == int(status["total_tasks"]) == 48
    for jf in cache_jsons:
        m = strict_loads(jf)
        assert float(m["i0_rel_err_minFDE"]) < 1e-5, jf.name

    pri = summary["primary_univ_full_tsa_L1_hard_yes"]
    for qk in ("QA_D3", "QB_D1", "QB_D2", "QB_D1_ctrv"):
        assert status["primary_verdicts"][qk] == pri[qk]["verdict"]
        s_row = status["primary_metrics"][qk]
        r_row = pri[qk]["stats"]
        assert abs(float(s_row["KR_S"]) - float(r_row["KR_S"])) <= 1e-9
        assert abs(float(s_row["KR_C"]) - float(r_row["KR_C"])) <= 1e-9
        assert abs(float(s_row["dKR"]) - float(r_row["dKR"])) <= 1e-9

    for qk in ("QC_D1_vs_T", "QC_D3_vs_T"):
        assert status["primary_verdicts"][qk] == pri[qk]["verdict"]
        s_row = status["primary_metrics"][qk]
        r_row = pri[qk]
        assert abs(float(s_row["diff_S_minus_T"]) - float(r_row["diff_S_minus_T"])) <= 1e-9

    print(f"REANALYZE_PASS study={status['study']} files={len(manifest)} tasks={len(cache_jsons)}")


if __name__ == "__main__":
    main()
