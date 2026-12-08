"""Independent standard-library verifier for EXP-WHERE-V22S (Phase 49)."""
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

    zlog = strict_loads(ROOT / "results" / "WHERE_ZERO_LOG.json")
    zsum = strict_loads(ROOT / "results" / "WHERE_ZERO_SUMMARY.json")
    tsum = strict_loads(ROOT / "results" / "WHERE_TRAIN_SUMMARY.json")
    rman = strict_loads(ROOT / "results" / "RUN_MANIFEST.json")
    for name, doc in (
        ("WHERE_ZERO_LOG", zlog),
        ("WHERE_ZERO_SUMMARY", zsum),
        ("WHERE_TRAIN_SUMMARY", tsum),
        ("RUN_MANIFEST", rman),
    ):
        check_finite_tree(doc, name)

    mc0 = zlog["MC0"]
    mc0_checks = [v for v in mc0.values() if isinstance(v, dict) and "pass" in v]
    assert len(mc0_checks) == 21 and all(v["pass"] for v in mc0_checks), f"MC0 check failed: {len(mc0_checks)}"
    assert rman["completed_train_jobs"] == 69 and rman["failed_jobs"] == []

    runs = sorted((ROOT / "results" / "runs").rglob("RESULT.json"))
    assert len(runs) == 69, f"Expected 69 runs, got {len(runs)}"
    for rf in runs:
        doc = strict_loads(rf)
        assert doc.get("status") == "PASS", f"Non-PASS run: {rf}"
        check_finite_tree(doc["test_summary"], rf.parent.name)

    print(f"REANALYZE_PASS study={status['study']} files={len(manifest)} mc0={len(mc0_checks)} runs={len(runs)}")


if __name__ == "__main__":
    main()
