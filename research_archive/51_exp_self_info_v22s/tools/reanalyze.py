"""Independent standard-library verifier for EXP-SELF-INFO-V22S (Phase 51)."""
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
    t1 = strict_loads(ROOT / "results" / "SELFINFO_T1_SUMMARY.json")
    t2 = strict_loads(ROOT / "results" / "SELFINFO_T2_SUMMARY.json")
    rman = strict_loads(ROOT / "results" / "RUN_MANIFEST.json")
    for name, doc in (("T1", t1), ("T2", t2), ("RUN_MANIFEST", rman)):
        check_finite_tree(doc, name)
    assert rman["completed_jobs"] == 75 and rman["failed_jobs"] == []
    runs = sorted((ROOT / "results" / "runs").rglob("RESULT.json"))
    dumps = sorted((ROOT / "results" / "runs").rglob("DUMP.json"))
    assert len(runs) == 75 and len(dumps) == 75, f"Expected 75 runs & dumps, got {len(runs)}/{len(dumps)}"
    for rf in runs:
        doc = strict_loads(rf)
        assert doc.get("status") == "PASS"
    print(f"REANALYZE_PASS study={status['study']} files={len(manifest)} runs={len(runs)} T1={t1['T1_decision']['decision']} T2a={t2['combined']['T2a']} T2b={t2['combined']['T2b']}")


if __name__ == "__main__":
    main()
