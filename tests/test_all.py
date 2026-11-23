"""Comprehensive verification suite for QSED-Fusion-RIPE (Polar Quantum Ring + Gated Fusion)."""
import math, os, sys, tempfile
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.feature.polar_quantum_ring import PolarQuantumRingDescriptor
from src.feature.gated_fusion_model import QSEDFusionRipeModel
from src.data.datasets import SyntheticHomographyPairDataset, BinaryPairDataset
from src.training.trainer import QSEDFusionTrainer


def test_polar_ring_rotation_and_illumination_invariance():
    torch.manual_seed(0)
    ring = PolarQuantumRingDescriptor(in_channels=16, rings=[2.0, 4.5, 8.0], sectors=8, rank=6).eval()

    # Create a 64x64 feature map and verify 90-degree exact rotation equivariance + illumination scaling invariance
    fmap = torch.randn(1, 16, 64, 64)
    kpt = torch.tensor([[[31.5, 31.5]]])  # Exact center of 64x64 grid
    o0 = torch.tensor([[[1.0, 0.0]]])     # theta = 0 deg
    ls = torch.zeros(1, 1)

    out_base = ring(fmap, kpt, o0, ls, (64, 64))
    # 1. Exact multiplicative illumination invariance: fmap -> 7.5 * fmap
    out_scaled = ring(7.5 * fmap, kpt, o0, ls, (64, 64))
    assert (out_base["polar_quantum"] - out_scaled["polar_quantum"]).abs().max().item() < 1e-5, "Polar ring failed illumination invariance!"

    # 2. Exact 90-degree CCW image rotation equivariance:
    # Rotating fmap by +90 deg CCW (torch.rot90 k=1 on H,W) maps (x, y) around center to (y, H-1-x),
    # which in image coordinates (y downwards) corresponds to -90 deg (cos=0, sin=-1).
    fmap_rot90 = torch.rot90(fmap, k=1, dims=(2, 3))
    o_rot = torch.tensor([[[0.0, -1.0]]])
    out_rot = ring(fmap_rot90, kpt, o_rot, ls, (64, 64))
    diff_rot = (out_base["polar_quantum"] - out_rot["polar_quantum"]).abs().max().item()
    assert diff_rot < 1e-4, f"Polar ring failed 90-deg rotation invariance (max diff={diff_rot})!"
    print(f"[PASS] Polar Quantum Ring illumination (<1e-5) & 90-deg rotation invariance (diff={diff_rot:.2e}) verified.")


def test_model_forward_backward_and_inference():
    torch.manual_seed(1)
    model = QSEDFusionRipeModel(backbone="resnet_lite", pretrained=False, fpn_channels=[32, 64, 128, 128])
    out = model(torch.rand(2, 3, 128, 128), mode="train")
    assert out["keypoints"].shape == (2, 256, 2)
    assert out["descriptors"].shape == (2, 256, 256)
    assert out["polar_quantum"].shape == (2, 256, 48)
    assert (out["descriptors"].norm(dim=-1) - 1.0).abs().max().item() < 1e-4
    (out["descriptors"].sum() + out["polar_quantum"].sum() + out["orient"].sum()).backward()
    for n, p in model.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"NaN/Inf grad in {n}"
    kpts, descs, scores = model.detect_and_compute((np.random.rand(120, 160, 3) * 255).astype(np.uint8), top_k=128)
    assert kpts.shape[1] == 2 and descs.shape == (len(kpts), 256) and scores.shape == (len(kpts),)
    print(f"[PASS] QSED-Fusion-RIPE forward/backward/inference verified ({len(kpts)} kpts).")


def test_two_stage_training_smoke():
    torch.manual_seed(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(torch.cuda.is_available())
    cfg = {
        "model": {"backbone": "resnet_lite", "pretrained": False, "fpn_channels": [32, 64, 128, 128]},
        "training": {"batch_size": 2, "grad_accum_steps": 1, "use_amp": use_amp},
    }
    with tempfile.TemporaryDirectory() as td:
        trainer = QSEDFusionTrainer(QSEDFusionRipeModel(**cfg["model"]), cfg, device=device, output_dir=td)
        m1 = trainer.train_stage(DataLoader(SyntheticHomographyPairDataset(None, 128, 8, 42), batch_size=2), stage=1, max_steps=2, log_interval=1, save_interval=2)
        assert math.isfinite(m1["loss"])
        m2 = trainer.train_stage(DataLoader(BinaryPairDataset(None, "", 128, 0.25, 8, 99), batch_size=2), stage=2, max_steps=2, log_interval=1, save_interval=2)
        assert math.isfinite(m2["loss"])
    print(f"[PASS] Stage-1 Covariant Warmup & Stage-2 Epipolar Contrastive training steps verified ({device.type}, AMP={use_amp}).")


def test_robustness_edge_cases():
    torch.manual_seed(3)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    from src.losses.hybrid_epipolar_losses import mutual_nearest_neighbor_gpu, estimate_fundamental_and_sampson, Stage2EpipolarContrastiveLoss
    # 1. Empty mutual nearest neighbor
    e1, e2 = mutual_nearest_neighbor_gpu(torch.empty(0, 256, device=device), torch.empty(0, 256, device=device))
    assert e1.numel() == 0 and e2.numel() == 0
    # 2. Degenerate fundamental matrix estimation (<8 points)
    f, mask, s = estimate_fundamental_and_sampson(np.zeros((3, 2)), np.zeros((3, 2)))
    assert f is None and mask.sum() == 0
    # 3. Negative pair under AMP in Stage2EpipolarContrastiveLoss
    loss_fn = Stage2EpipolarContrastiveLoss().to(device)
    kpts = torch.rand(2, 64, 2, device=device) * 128.0
    descs = F.normalize(torch.randn(2, 64, 256, device=device), p=2, dim=-1)
    polars = torch.rand(2, 64, 48, device=device)
    scores = torch.rand(2, 64, device=device)
    logits = torch.randn(2, 64, device=device)
    o1 = {"keypoints": kpts, "descriptors": descs, "polar_quantum": polars, "scores": scores, "logits": logits}
    o2 = {"keypoints": kpts, "descriptors": descs, "polar_quantum": polars, "scores": scores, "logits": logits}
    labels = torch.tensor([-1.0, 1.0], device=device)
    use_amp = bool(torch.cuda.is_available())
    from src.feature.fast_quantum_ops import amp_autocast
    with amp_autocast(device.type, enabled=use_amp):
        out = loss_fn(o1, o2, labels)
        assert math.isfinite(float(out["loss"].item()))
    print(f"[PASS] Edge case robustness (empty MNN, degenerate F-matrix, negative AMP pairs) verified ({device.type}).")


if __name__ == "__main__":
    test_polar_ring_rotation_and_illumination_invariance()
    test_model_forward_backward_and_inference()
    test_two_stage_training_smoke()
    test_robustness_edge_cases()
    print("ALL QSED-FUSION-RIPE TESTS PASSED!")
