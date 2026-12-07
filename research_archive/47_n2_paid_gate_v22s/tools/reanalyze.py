"""Independent standard-library verifier for N2-PAID-GATE-V22S (Phase 47)."""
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

    lam = strict_loads(ROOT / "results" / "LAMBDA_GRID_VAL.json")
    mc = strict_loads(ROOT / "results" / "MC_N2.json")
    summary = strict_loads(ROOT / "results" / "N2_SUMMARY.json")
    mech = strict_loads(ROOT / "results" / "N2_MECH_UNIV.json")
    for name, doc in (("LAMBDA_GRID_VAL", lam), ("MC_N2", mc), ("N2_SUMMARY", summary), ("N2_MECH_UNIV", mech)):
        check_finite_tree(doc, name)

    assert mc["all_pass"] is True
    assert status["mc_all_pass"] is True

    s1 = sorted((ROOT / "results" / "stage1_runs").glob("*/RESULT.json"))
    s2 = sorted((ROOT / "results" / "stage2_runs").glob("*/RESULT.json"))
    assert len(s1) == int(status["stage1_runs"]) == 25
    assert len(s2) == int(status["stage2_runs"]) == 60
    for jf in s1 + s2:
        r = strict_loads(jf)
        assert r["status"] == "PASS", jf.as_posix()

    assert status["verdicts"] == mech["verdicts"]
    assert abs(float(status["selected_lam_star"]) - float(lam["selection"]["selected_lam_star"])) <= 1e-12
    assert status["price_constrained"] == bool(lam["selection"]["price_constrained"])

    print(f"REANALYZE_PASS study={status['study']} files={len(manifest)} stage1={len(s1)} stage2={len(s2)}")


if __name__ == "__main__":
    main()
