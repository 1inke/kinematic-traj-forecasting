"""Independent local verifier & bootstrap report builder for downloaded EXP-ANC-SUP results."""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "source"
sys.path.insert(0, str(SRC))

from anc_sup_batch import build_summary  # noqa: E402


def main() -> None:
    local_dir = ROOT / "outputs" / "local_anc_sup"
    dl_root = local_dir if (local_dir / "STUDY_SUMMARY.json").is_file() else (ROOT / "outputs" / "kaggle_anc_sup")
    cands = list(dl_root.rglob("STUDY_SUMMARY.json"))
    assert len(cands) == 1, f"Expected 1 STUDY_SUMMARY.json under {dl_root}, got {cands}"
    res_dir = cands[0].parent

    runs = sorted((res_dir / "runs").glob("*/RESULT.json"))
    assert len(runs) == 26, f"Expected 26 RESULT.json files, got {len(runs)}"
    for rf in runs:
        j = json.loads(rf.read_bytes())
        assert j["status"] == "PASS", rf
        for k, v in j["test_summary"].items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                assert math.isfinite(float(v)), (rf, k, v)

    st = json.loads((res_dir / "STATUS.json").read_bytes())
    local_sum = build_summary(res_dir, elapsed_sec=float(st["elapsed_sec"]), remaining_pending=0)

    out_p = ROOT / "outputs" / "LOCAL_FULL_ANALYSIS_REPORT.json"
    out_p.write_text(json.dumps(local_sum, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"LOCAL_REANALYSIS_PASS runs={len(runs)} verdict_S_U={local_sum['verdict_S_U']} -> {out_p}")


if __name__ == "__main__":
    main()
