"""Fast preflight check for Kaggle / Colab / local GPU runs.

Run this before any long training or evaluation job to catch missing packages,
broken PoseLib installs, CUDA issues, or missing dataset manifests in seconds.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent


def check_packages() -> None:
    required = ["torch", "torchvision", "timm", "cv2", "scipy", "numpy", "poselib", "yaml", "tqdm", "pandas"]
    missing = []
    for pkg in required:
        try:
            __import__(pkg)
        except Exception as exc:
            missing.append((pkg, str(exc)))
    if missing:
        msg = "\n".join(f"  - {p}: {e}" for p, e in missing)
        raise RuntimeError(f"Missing required Python packages:\n{msg}\nInstall with: pip install -r requirements.txt poselib")

    import numpy as np
    import poselib
    import torch

    pts1 = np.array([[0, 0], [100, 0], [100, 100], [0, 100], [40, 60]], dtype=np.float64)
    H, info = poselib.estimate_homography(pts1, pts1 + 5.0, {"max_reproj_error": 0.5})
    if H is None or int(np.count_nonzero(info["inliers"])) < 4:
        raise RuntimeError("PoseLib smoke check failed")

    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        vram_mb = torch.cuda.get_device_properties(0).total_memory // (1024 * 1024)
        print(f"[OK] CUDA device: {name} ({vram_mb} MiB VRAM), PyTorch {torch.__version__}")
    else:
        print(f"[WARN] CUDA not available; running on CPU (PyTorch {torch.__version__})")
    print("[OK] All required packages + PoseLib functional check passed.")


def check_paths(image_dir: str | None, pairs_csv: str | None, root_dir: str) -> None:
    if image_dir and not os.path.isdir(image_dir):
        raise FileNotFoundError(f"Stage 1 --image-dir not found: {image_dir}")
    if pairs_csv:
        if not os.path.isfile(pairs_csv):
            raise FileNotFoundError(f"Stage 2 --pairs-csv not found: {pairs_csv}")
        import csv
        with open(pairs_csv, "r", encoding="utf-8") as fp:
            rows = list(csv.DictReader(fp))
        if not rows:
            raise ValueError(f"Pairs CSV is empty: {pairs_csv}")
        sample = rows[0]
        p1 = os.path.join(root_dir, sample["img1_path"]) if root_dir else sample["img1_path"]
        p2 = os.path.join(root_dir, sample["img2_path"]) if root_dir else sample["img2_path"]
        if not (os.path.isfile(p1) and os.path.isfile(p2)):
            raise FileNotFoundError(f"Sample pair paths missing on disk: {p1}, {p2}")
        print(f"[OK] Verified {len(rows)} pairs in {pairs_csv}")


def run_smoke_checks() -> None:
    subprocess.run([sys.executable, str(ROOT_DIR / "tests" / "test_evaluator_guards.py")], check=True)
    with tempfile.TemporaryDirectory() as td:
        subprocess.run(
            [sys.executable, str(ROOT_DIR / "scripts" / "train.py"), "--smoke-test", "--output-dir", td],
            check=True,
        )
    print("[OK] Training & evaluator smoke checks passed.")


def main() -> None:
    p = argparse.ArgumentParser(description="Preflight validation for Kaggle/local runs")
    p.add_argument("--image-dir", default=None)
    p.add_argument("--pairs-csv", default=None)
    p.add_argument("--root-dir", default="")
    p.add_argument("--run-smoke", action="store_true")
    args = p.parse_args()

    check_packages()
    check_paths(args.image_dir, args.pairs_csv, args.root_dir)
    if args.run_smoke:
        run_smoke_checks()
    print("PREFLIGHT OK")


if __name__ == "__main__":
    main()
