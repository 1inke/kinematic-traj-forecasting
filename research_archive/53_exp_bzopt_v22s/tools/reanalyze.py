"""Independent standard-library verifier for EXP-BZ-OPT-V22S (Phase 53)."""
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
        raise AssertionError("FILES.json mismatch")
    return manifest


def check_finite_tree(obj, where: str) -> None:
    if isinstance(obj, bool) or obj is None or isinstance(obj, str):
        return
    if isinstance(obj, (int, float)):
        assert math.isfinite(float(obj)), f"Non-finite at {where}: {obj}"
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
    bsum = strict_loads(ROOT / "results" / "BZOPT_SUMMARY.json")
    m1 = strict_loads(ROOT / "results" / "RUN_MANIFEST_STAGE1.json")
    m2 = strict_loads(ROOT / "results" / "RUN_MANIFEST_STAGE2.json")
    for name, doc in (("BZOPT_SUMMARY", bsum), ("STAGE1", m1), ("STAGE2", m2)):
        check_finite_tree(doc, name)
    assert bsum["mc_A_repro_P52_A1B"]["pass"] is True
    assert m1["completed_jobs"] == 90 and m1["failed_jobs"] == []
    assert m2["completed_jobs"] == 45 and m2["failed_jobs"] == []
    runs = sorted((ROOT / "results" / "runs").rglob("RESULT.json"))
    assert len(runs) == 135, f"Expected 135 runs, got {len(runs)}"
    for rf in runs:
        doc = strict_loads(rf)
        assert doc.get("status") == "PASS"
        check_finite_tree(doc["test_summary"], rf.parent.name + ".test_summary")
    print(f"REANALYZE_PASS study={status['study']} files={len(manifest)} runs={len(runs)} MC_A={bsum['mc_A_repro_P52_A1B']['pass']} H_A={bsum['H_A_C5_vs_C0']['verdict']} H_C={bsum['H_C_C2_vs_C0']['verdict']}")


if __name__ == "__main__":
    main()
