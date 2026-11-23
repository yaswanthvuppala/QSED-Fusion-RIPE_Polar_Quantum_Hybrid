"""Comprehensive verification suite for QVN-RIPE."""
import math, os, sys, time
import numpy as np
import torch
from torch.utils.data import DataLoader
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.feature.quantum_spectral_layer import NeuralDensityMatrixLayer
from src.feature.qvn_ripe_model import QVNRipeModel
from src.losses.qvn_losses import quantum_jensen_shannon_divergence
from src.data.datasets import SyntheticHomographyPairDataset, BinaryPairDataset
from src.training.trainer import QVNRipeTrainer


def test_illumination_invariance_and_fidelity():
    torch.manual_seed(0)
    layer = NeuralDensityMatrixLayer([16, 32, 64, 64], rank=8, out_dim=64).eval()
    z = torch.randn(2, 16, 9, 8)
    rho1, sv1, s1, _ = layer._compute_density_from_patch(z, 0)
    rho2, sv2, s2, _ = layer._compute_density_from_patch(5.0 * z, 0)
    assert (rho1 - rho2).abs().max().item() < 1e-5
    assert (sv1 - sv2).abs().max().item() < 1e-5
    assert (s1 - s2).abs().max().item() < 1e-5

    evals, evecs = torch.linalg.eigh(rho1[0])
    sqrt_rho = torch.matmul(evecs * torch.sqrt(evals.clamp(min=1e-6)).unsqueeze(-2), evecs.transpose(-2, -1))
    assert (torch.einsum("nij,mij->nm", sqrt_rho, sqrt_rho) - torch.matmul(sv1[0], sv1[0].T)).abs().max().item() < 2e-2
    assert quantum_jensen_shannon_divergence(rho1[0], rho1[0]).abs().max().item() < 1e-5
    assert (quantum_jensen_shannon_divergence(rho1[0], rho1[1]) >= 0).all()
    print("[PASS] Illumination invariance (<1e-5), exact quantum fidelity, and QJSD verified.")


def test_model_forward_backward_and_inference():
    torch.manual_seed(1)
    model = QVNRipeModel(backbone="convnext_lite", pretrained=False, fpn_channels=[32, 64, 128, 192])
    out = model(torch.rand(2, 3, 128, 128), mode="train")
    assert out["keypoints"].shape == (2, 256, 2)
    assert out["descriptors"].shape == (2, 256, 256)
    assert out["rho_fused"].shape == (2, 256, 8, 8)
    assert (out["descriptors"].norm(dim=-1) - 1.0).abs().max().item() < 1e-4
    (out["descriptors"].sum() + out["log_p"].sum() + 0.01 * out["keypoints"].sum()).backward()
    for n, p in model.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"NaN/Inf grad in {n}"
    kpts, descs, scores = model.detect_and_compute((np.random.rand(120, 160, 3) * 255).astype(np.uint8), top_k=128)
    assert kpts.shape[1] == 2 and descs.shape == (len(kpts), 256) and scores.shape == (len(kpts),)
    print(f"[PASS] Model forward/backward/inference verified ({len(kpts)} kpts).")


def test_two_stage_training_smoke():
    torch.manual_seed(2)
    cfg = {
        "model": {"backbone": "convnext_lite", "pretrained": False, "fpn_channels": [32, 64, 128, 192]},
        "training": {"batch_size": 2, "grad_accum_steps": 1, "use_amp": False},
    }
    trainer = QVNRipeTrainer(QVNRipeModel(**cfg["model"]), cfg, device=torch.device("cpu"), output_dir="/tmp/test_ckpt_qvn")
    m1 = trainer.train_stage(DataLoader(SyntheticHomographyPairDataset(None, 128, 8, 42), batch_size=2), stage=1, max_steps=2, log_interval=1, save_interval=2)
    assert math.isfinite(m1["loss"])
    m2 = trainer.train_stage(DataLoader(BinaryPairDataset(None, "", 128, 0.25, 8, 99), batch_size=2), stage=2, max_steps=2, log_interval=1, save_interval=2)
    assert math.isfinite(m2["loss"])
    print("[PASS] Stage-1 Homography & Stage-2 Binary-Pair RL training steps verified.")


if __name__ == "__main__":
    test_illumination_invariance_and_fidelity()
    test_model_forward_backward_and_inference()
    test_two_stage_training_smoke()
    print("ALL QVN-RIPE TESTS PASSED!")
