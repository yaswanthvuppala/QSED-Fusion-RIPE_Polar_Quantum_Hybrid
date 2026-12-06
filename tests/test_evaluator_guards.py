"""Tests for evaluator checkpoint/dataset guards and unified benchmark helpers."""

import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.run_unified_benchmark import compute_new_image_size, compute_step_auc, load_and_preprocess_image
from src.feature.gated_fusion_model import QSEDFusionRipeModel, load_qsed_fusion_checkpoint


def test_unified_preprocessing_and_auc():
    assert compute_new_image_size(600, 800, "short", 480) == (480, 640)
    assert compute_new_image_size(800, 600, "long", 1200) == (1200, 900)

    with tempfile.TemporaryDirectory() as td:
        img_path = Path(td) / "sample.png"
        cv2.imwrite(str(img_path), np.full((600, 800, 3), 127, dtype=np.uint8))
        tensor, scale_mat, rgb_u8 = load_and_preprocess_image(str(img_path), "short", 480)
        assert tensor.shape == (3, 480, 640)
        assert rgb_u8.shape == (480, 640, 3)
        assert np.allclose(np.diag(scale_mat), [0.8, 0.8, 1.0])

    aucs = compute_step_auc([0.0, 2.0, 10.0], (1, 3, 5), "px")
    assert 30.0 < aucs["AUC@1px"] < 40.0
    assert aucs["Acc@3px"] > 60.0
    print("[PASS] Unified preprocessing and step-function AUC verified.")


def test_qsed_strict_checkpoint_guards():
    with tempfile.TemporaryDirectory() as td:
        bad_path = Path(td) / "missing.pt"
        try:
            load_qsed_fusion_checkpoint(str(bad_path), {"model": {}}, torch.device("cpu"))
            raise AssertionError("Expected FileNotFoundError for missing checkpoint")
        except FileNotFoundError:
            pass

        model = QSEDFusionRipeModel(backbone="resnet_lite", pretrained=False, fpn_channels=[32, 64, 128, 128])
        ckpt_path = Path(td) / "valid.pt"
        cfg = {"model": {"backbone": "resnet_lite", "pretrained": False, "fpn_channels": [32, 64, 128, 128]}}
        torch.save({"model_state_dict": model.state_dict(), "cfg": cfg, "stage": 1}, ckpt_path)
        loaded = load_qsed_fusion_checkpoint(str(ckpt_path), cfg, torch.device("cpu"))
        assert loaded.supervision == "H"

        corrupt_state = dict(model.state_dict())
        first_key = next(iter(corrupt_state))
        del corrupt_state[first_key]
        bad_ckpt = Path(td) / "corrupt.pt"
        torch.save({"model_state_dict": corrupt_state, "cfg": cfg}, bad_ckpt)
        try:
            load_qsed_fusion_checkpoint(str(bad_ckpt), cfg, torch.device("cpu"))
            raise AssertionError("Expected RuntimeError for missing state_dict key")
        except RuntimeError:
            pass
    print("[PASS] Strict QSED checkpoint existence and key validation verified.")


def test_qvn_evaluator_cli_guards():
    qvn_scripts = ROOT / "QVN-RIPE_EndToEnd_Quantum_RL" / "scripts"
    for script in ("eval_megadepth.py", "eval_oxford.py", "run_ablations.py"):
        res = subprocess.run([sys.executable, str(qvn_scripts / script)], capture_output=True, text=True)
        assert res.returncode != 0, f"{script} must fail without explicit checkpoint"
    print("[PASS] QVN evaluator CLI checkpoint guards verified.")


if __name__ == "__main__":
    test_unified_preprocessing_and_auc()
    test_qsed_strict_checkpoint_guards()
    test_qvn_evaluator_cli_guards()
    print("ALL EVALUATOR GUARD TESTS PASSED!")
