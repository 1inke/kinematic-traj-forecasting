"""Build offline private Kaggle Dual-T4 notebook for EXP-P5-DIAG Stage B (5 folds x F0 x seed 47)."""
from __future__ import annotations

import base64
from hashlib import sha256
import json
from pathlib import Path
import shutil
import tempfile
import zipfile
import zlib

ROOT = Path(r"c:\Users\linke\Documents\New project")
WORK = ROOT / "qoder_work" / "EXP_P5DIAG_20261211"
DS_DIR = ROOT / "qoder_work" / "EXP_ENC_V21_ETHUCY_20261201" / "dataset"
ASSETS_PATH = DS_DIR / "v21_assets.json"
ASSETS_SHA = sha256(ASSETS_PATH.read_bytes()).hexdigest()
CODE48 = ROOT / "github_exports" / "kinematic-traj-forecasting_20261115" / "research_archive" / "48_demo_fair_v22s" / "code"
CODE57 = ROOT / "github_exports" / "kinematic-traj-forecasting_20261115" / "research_archive" / "57_exp_bzphys_v22s" / "code"
CODE58 = ROOT / "qoder_work" / "EXP_BZWHT_20261211" / "source"

BOOTSTRAP_TEMPLATE = '''import base64
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import queue
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
import zlib


def checksum(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def unpack_raw_labels(source_dir, expected, work_data):
    info = expected["eth_ucy_raw_labels.zip"]
    zip_file = source_dir / "eth_ucy_raw_labels.zip"
    if zip_file.is_file():
        if checksum(zip_file) != info["sha256"]:
            raise ValueError("Archive digest mismatch")
        with zipfile.ZipFile(zip_file) as archive:
            for member, digest in info["members"].items():
                target = work_data / member
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(member) as src, target.open("xb") as dst:
                    shutil.copyfileobj(src, dst)
        return
    mounted_root = source_dir / "eth_ucy_raw_labels"
    if not mounted_root.is_dir():
        mounted_root = source_dir
    for member, digest in info["members"].items():
        original = mounted_root / member
        target = work_data / member
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(original, target)


def run_kaggle(input_dir, output_root, *, verify_only=False):
    input_dir = Path(input_dir)
    candidates = sorted({path.resolve() for path in input_dir.rglob("v21_assets.json") if checksum(path) == ASSETS})
    if len(candidates) < 1:
        raise RuntimeError(f"Expected >=1 v21_assets.json with sha {ASSETS}")
    manifest = candidates[0]

    raw_overlay = zlib.decompress(base64.b64decode(PAYLOAD))
    if hashlib.sha256(raw_overlay).hexdigest() != PROTOCOL:
        raise ValueError("Overlay payload digest mismatch")
    overlay = json.loads(raw_overlay)

    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="exp_p5diag_") as tmp:
        work = Path(tmp)
        data_dir = work / "raw_labels"
        code_root = work / "code_tree"
        out_dir = work / "stage_b_runs"
        stage0_dir = work / "stage0"
        for d in (data_dir, code_root, out_dir, stage0_dir):
            d.mkdir(parents=True, exist_ok=True)

        unpack_raw_labels(manifest.parent, json.loads(manifest.read_bytes()), data_dir)
        for rel_name, encoded in overlay.items():
            target = code_root / rel_name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(base64.b64decode(encoded))

        print(f"KAGGLE_P5DIAG_VERIFIED protocol={PROTOCOL}", flush=True)
        if verify_only:
            return

        t0 = time.perf_counter()
        import torch
        n_gpu = torch.cuda.device_count()
        gpus = [str(i) for i in range(max(1, n_gpu))]
        slot_q = queue.Queue()
        for _ in range(2):
            for g in gpus:
                slot_q.put(g)

        folds = ("hotel", "eth", "zara01", "zara02", "univ")

        def run_one(fold):
            g = slot_q.get()
            try:
                env = dict(
                    os.environ,
                    CUDA_VISIBLE_DEVICES=g,
                    PYTHONPATH=os.pathsep.join([
                        str(code_root / "code"),
                        str(code_root / "code58"),
                        str(code_root / "code57"),
                        str(code_root / "code48"),
                    ]),
                    OMP_NUM_THREADS="1",
                    MKL_NUM_THREADS="1",
                    OPENBLAS_NUM_THREADS="1",
                    PYTHONDONTWRITEBYTECODE="1",
                    PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
                )
                cmd = [
                    sys.executable, "-u", str(code_root / "code" / "train_eval_p5diag.py"),
                    "--data", str(data_dir),
                    "--out", str(out_dir / f"{fold}_F0_s47"),
                    "--whiten_dir", str(stage0_dir),
                    "--fold", fold, "--arm", "F0", "--seed", "47",
                    "--epochs", "40", "--batch-size", "32", "--device", "cuda", "--backend", "kaggle_t4x2",
                ]
                res = subprocess.run(cmd, env=env, capture_output=True, text=True)
                msg = (res.stdout or "").strip().splitlines()[-1] if (res.stdout or "").strip() else (res.stderr or "")[-500:]
                return fold, g, res.returncode, msg
            finally:
                slot_q.put(g)

        failed = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(gpus) * 2) as pool:
            for fold, g, rc, msg in pool.map(run_one, folds):
                print(f"[P5DIAG gpu={g}] {fold}: rc={rc} | {msg}", flush=True)
                if rc != 0:
                    failed.append((fold, msg))
        if failed:
            raise RuntimeError(f"Failed folds: {failed}")

        zip_out = output_root / "p5diag_stage_b.zip"
        with zipfile.ZipFile(zip_out, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
            for p in sorted(out_dir.rglob("*")):
                if p.is_file():
                    zf.write(p, f"stage_b_runs/{p.relative_to(out_dir).as_posix()}")
        print(f"KAGGLE_P5DIAG_ZIP_READY={zip_out} BYTES={zip_out.stat().st_size} ELAPSED={time.perf_counter()-t0:.1f}s", flush=True)
'''


def build_overlay() -> tuple[str, str]:
    encoded: dict[str, str] = {}
    for rel_prefix, src_dir, files in (
        ("code", WORK / "code", ["train_eval_p5diag.py"]),
        ("code58", CODE58, ["whiten_fit.py", "whiten_modes.py", "train_eval_bzwht.py"]),
        ("code57", CODE57, [p.name for p in sorted(CODE57.glob("*.py"))]),
        ("code48", CODE48, [p.name for p in sorted(CODE48.glob("*.py"))]),
    ):
        for name in files:
            py = src_dir / name
            blob = py.read_bytes()
            compile(blob, py.name, "exec")
            encoded[f"{rel_prefix}/{py.name}"] = base64.b64encode(blob).decode()
    raw = json.dumps(encoded, sort_keys=True, separators=(",", ":")).encode()
    return sha256(raw).hexdigest(), base64.b64encode(zlib.compress(raw, 9)).decode()


def main() -> None:
    protocol, payload = build_overlay()
    header = f"ASSETS = {ASSETS_SHA!r}\nPROTOCOL = {protocol!r}\nPAYLOAD = {payload!r}\n"
    verify_code = header + BOOTSTRAP_TEMPLATE
    full_code = verify_code + '\nrun_kaggle("/kaggle/input", "/kaggle/working")\n'

    kdir = WORK / "kaggle"
    kdir.mkdir(parents=True, exist_ok=True)
    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
        "cells": [
            {
                "cell_type": "code",
                "id": "exp-p5diag-stage-b",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": full_code.splitlines(keepends=True),
            }
        ],
    }
    nb_path = kdir / "run.ipynb"
    nb_path.write_text(json.dumps(nb, indent=2) + "\n", encoding="utf-8", newline="\n")
    meta = {
        "id": "sky0911/exp-p5diag-stage-b-t4",
        "title": "Exp P5Diag Stage B T4",
        "code_file": "run.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": False,
        "dataset_sources": ["sky0911/eth-ucy-raw-untruncated-v2"],
        "competition_sources": [],
        "kernel_sources": [],
        "machine_shape": "NvidiaTeslaT4",
    }
    (kdir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"BUILT_KAGGLE_OK: {nb_path} ({nb_path.stat().st_size} bytes) protocol={protocol[:16]}")


if __name__ == "__main__":
    main()
