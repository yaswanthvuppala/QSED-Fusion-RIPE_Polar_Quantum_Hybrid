"""QSED-Fusion-RIPE: Fast Single-GPU Covariant Polar Quantum Ring + Gated Fusion Network.

Key Architectural Upgrades over Previous QSED Runs & RIPE:
  1. Fast ResNet34-FPN (with optional frozen backbone + LoRA lateral adapters for low-VRAM GPUs).
  2. CovariantEntropyDetector: predicts keypoint heatmap H, sub-pixel refinement (dx, dy),
     canonical orientation (cos theta, sin theta), and local log-scale (log sigma).
  3. PolarQuantumRingDescriptor: 24-probe (3 rings x 8 sectors) rotation- & scale-aligned
     Von Neumann entropy + purity vector (48-D) fixing fixed-grid viewpoint collapse.
  4. GatedQuantumSemanticFusion: FiLM + residual gating combining the 48-D Polar Quantum Ring
     with the 256-D multi-scale hypercolumn inside a single L2-normalized hypersphere,
     fixing the 0.17% cross-image Euclidean concatenation collapse.
"""

from __future__ import annotations
import math
import os
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
try:
    from src.feature.polar_quantum_ring import PolarQuantumRingDescriptor
except (ImportError, ModuleNotFoundError):
    pass


class ResBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.short = (
            nn.Sequential(nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False), nn.BatchNorm2d(out_ch))
            if (stride != 1 or in_ch != out_ch) else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.gelu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.gelu(out + self.short(x))


class LoRALateralConv(nn.Module):
    """1x1 FPN lateral projection augmented with a low-rank trainable residual adapter."""
    def __init__(self, in_ch: int, out_ch: int, rank: int = 8):
        super().__init__()
        self.base = nn.Conv2d(in_ch, out_ch, 1)
        self.lora_down = nn.Conv2d(in_ch, rank, 1, bias=False)
        self.lora_up = nn.Conv2d(rank, out_ch, 1, bias=False)
        nn.init.zeros_(self.lora_up.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.lora_up(self.lora_down(x))


class FastResNetFPNEncoder(nn.Module):
    """Fast 4-scale encoder (strides 1, 2, 4, 8) using timm ResNet34 or built-in ResNetLite."""
    def __init__(self, fpn_channels: List[int] = [64, 128, 256, 256], backbone: str = "resnet34", pretrained: bool = True, freeze_backbone: bool = False, use_timm: Optional[bool] = None):
        super().__init__()
        c1, c2, c3, c4 = fpn_channels
        self.stem_s1 = nn.Sequential(
            nn.Conv2d(3, c1, 3, padding=1, bias=False),
            nn.BatchNorm2d(c1),
            nn.GELU(),
            ResBlock(c1, c1),
        )
        self.use_timm = False
        self.timm_net = None
        if use_timm is True or (use_timm is None and pretrained and backbone.startswith("resnet")):
            try:
                import timm
                self.timm_net = timm.create_model(backbone, pretrained=pretrained, features_only=True, out_indices=(0, 1, 2))
                ch = self.timm_net.feature_info.channels()  # [64, 64, 128] for resnet34
                if freeze_backbone:
                    for p in self.timm_net.parameters():
                        p.requires_grad = False
                self.proj2 = nn.Conv2d(ch[0], c2, 1)
                self.proj3 = nn.Conv2d(ch[1], c3, 1)
                self.proj4 = nn.Conv2d(ch[2], c4, 1)
                self.use_timm = True
            except Exception:
                if use_timm is True:
                    raise
                self.use_timm = False
        if not self.use_timm:
            self.s2 = nn.Sequential(ResBlock(c1, c2, stride=2), ResBlock(c2, c2))
            self.s3 = nn.Sequential(ResBlock(c2, c3, stride=2), ResBlock(c3, c3))
            self.s4 = nn.Sequential(ResBlock(c3, c4, stride=2), ResBlock(c4, c4))

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        f1 = self.stem_s1(x)
        if self.use_timm and self.timm_net is not None:
            feats = self.timm_net(x)
            h, w = x.shape[-2:]
            f2 = F.interpolate(self.proj2(feats[0]), size=(max(1, h // 2), max(1, w // 2)), mode="bilinear", align_corners=False)
            f3 = F.interpolate(self.proj3(feats[1]), size=(max(1, h // 4), max(1, w // 4)), mode="bilinear", align_corners=False)
            f4 = F.interpolate(self.proj4(feats[2]), size=(max(1, h // 8), max(1, w // 8)), mode="bilinear", align_corners=False)
            return [f1, f2, f3, f4]
        f2 = self.s2(f1)
        f3 = self.s3(f2)
        f4 = self.s4(f3)
        return [f1, f2, f3, f4]


class CovariantFPNDecoder(nn.Module):
    """Predicts full-res keypoint heatmap + covariant orientation (cos, sin) + log-scale."""
    def __init__(self, fpn_channels: List[int], dec_dim: int = 64, lora_rank: int = 8):
        super().__init__()
        self.laterals = nn.ModuleList([LoRALateralConv(ch, dec_dim, rank=lora_rank) for ch in fpn_channels])
        self.smooths = nn.ModuleList([
            nn.Sequential(nn.Conv2d(dec_dim, dec_dim, 3, padding=1, bias=False), nn.BatchNorm2d(dec_dim), nn.GELU())
            for _ in fpn_channels
        ])
        self.score_head = nn.Conv2d(dec_dim, 1, 1)
        self.orient_head = nn.Conv2d(dec_dim, 2, 1)  # (cos theta, sin theta)
        self.scale_head = nn.Conv2d(dec_dim, 1, 1)   # log sigma
        nn.init.zeros_(self.scale_head.weight)
        nn.init.zeros_(self.scale_head.bias)

    def forward(self, feats: List[torch.Tensor]) -> Dict[str, torch.Tensor]:
        p = self.smooths[-1](self.laterals[-1](feats[-1]))
        for idx in range(len(feats) - 2, -1, -1):
            lat = self.laterals[idx](feats[idx])
            p = self.smooths[idx](F.interpolate(p, size=lat.shape[-2:], mode="bilinear", align_corners=False) + lat)
        heatmap = self.score_head(p)
        orient_raw = self.orient_head(p)
        orient = F.normalize(orient_raw + 1e-6, p=2, dim=1)  # Unit (cos, sin) field
        log_scale = torch.tanh(self.scale_head(p)) * 0.7     # Bounded to ~[0.5x, 2.0x]
        return {"heatmap": heatmap, "orient_map": orient, "log_scale_map": log_scale, "dec_feat": p}


class GatedQuantumSemanticFusion(nn.Module):
    """Adaptive FiLM + Residual Gating combining 256-D hypercolumn with 48-D Polar Quantum Ring."""
    def __init__(self, sem_dim: int = 256, quant_dim: int = 48, use_gated: bool = True, residual_weight: Optional[float] = None):
        super().__init__()
        self.use_gated = use_gated
        self.residual_weight = residual_weight
        self.q_proj = nn.Sequential(
            nn.Linear(quant_dim, sem_dim),
            nn.LayerNorm(sem_dim),
            nn.GELU(),
            nn.Linear(sem_dim, sem_dim),
        )
        if use_gated:
            # Per-keypoint cross-modal gate: relies on quantum entropy under night/lighting shifts,
            # and on deep semantics under extreme 3D viewpoint shifts.
            self.gate_net = nn.Sequential(
                nn.Linear(sem_dim + quant_dim, sem_dim),
                nn.GELU(),
                nn.Linear(sem_dim, sem_dim),
                nn.Sigmoid(),
            )
            # FiLM affine modulation conditioned on quantum spectrum
            self.film = nn.Linear(quant_dim, sem_dim * 2)
            nn.init.zeros_(self.film.weight)
            nn.init.zeros_(self.film.bias)

    def forward(self, h_sem: torch.Tensor, q_polar: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        q_emb = self.q_proj(q_polar)
        if not self.use_gated:
            if self.residual_weight is not None:
                q_emb = self.residual_weight * F.normalize(q_emb, dim=-1)
                return F.normalize(h_sem + q_emb, dim=-1), torch.full_like(h_sem[..., :1], self.residual_weight)
            fused = F.normalize(h_sem + 0.35 * q_emb, p=2, dim=-1)
            return fused, torch.full_like(h_sem[..., :1], 0.35)
        gate = self.gate_net(torch.cat([h_sem, q_polar], dim=-1))
        gamma, beta = self.film(q_polar).chunk(2, dim=-1)
        if self.residual_weight is not None:
            correction = h_sem * torch.tanh(gamma) + torch.tanh(beta) / math.sqrt(h_sem.shape[-1])
            correction = correction + gate * F.normalize(q_emb, dim=-1)
            correction = correction / correction.norm(dim=-1, keepdim=True).clamp_min(1.0)
            return F.normalize(h_sem + self.residual_weight * correction, dim=-1), gate.mean(dim=-1, keepdim=True)
        h_mod = h_sem * (1.0 + 0.25 * torch.tanh(gamma)) + 0.25 * beta
        fused = F.normalize(h_mod + gate * q_emb, p=2, dim=-1)
        return fused, gate.mean(dim=-1, keepdim=True)


class QSEDFusionRipeModel(nn.Module):
    """Complete QSED-Fusion-RIPE Model (Covariant Polar Quantum Ring + Gated Fusion)."""

    def __init__(
        self,
        backbone: str = "resnet34",
        pretrained: bool = True,
        freeze_backbone: bool = False,
        lora_rank: int = 8,
        fpn_channels: List[int] = [64, 128, 256, 256],
        descriptor_dim: int = 256,
        polar_rings: List[float] = [2.0, 4.5, 8.0],
        polar_sectors: int = 8,
        polar_rank: int = 6,
        use_polar_quantum: bool = True,
        use_gated_fusion: bool = True,
        train_top_k: int = 1024,
        quantum_residual_weight: Optional[float] = None,
        use_timm: Optional[bool] = None,
    ):
        super().__init__()
        self.descriptor_dim = descriptor_dim
        self.use_polar_quantum = use_polar_quantum
        self.train_top_k = train_top_k
        self.encoder = FastResNetFPNEncoder(fpn_channels, backbone, pretrained, freeze_backbone, use_timm)
        self.decoder = CovariantFPNDecoder(fpn_channels, dec_dim=64, lora_rank=lora_rank)

        self.hypercol_proj = nn.Sequential(
            nn.Linear(sum(fpn_channels), descriptor_dim),
            nn.LayerNorm(descriptor_dim),
            nn.GELU(),
            nn.Linear(descriptor_dim, descriptor_dim),
        )
        if use_polar_quantum:
            self.polar_ring = PolarQuantumRingDescriptor(
                in_channels=64, rings=polar_rings, sectors=polar_sectors, rank=polar_rank
            )
            self.fusion = GatedQuantumSemanticFusion(descriptor_dim, self.polar_ring.out_dim, use_gated_fusion, quantum_residual_weight)
            self.entropy_score_bias = nn.Parameter(torch.tensor(0.25))
        else:
            self.polar_ring = None
            self.fusion = None

        gy, gx = torch.meshgrid(torch.tensor([-1.0, 0.0, 1.0]), torch.tensor([-1.0, 0.0, 1.0]), indexing="ij")
        self.register_buffer("subpix_dx", gx.reshape(1, 1, 9))
        self.register_buffer("subpix_dy", gy.reshape(1, 1, 9))

    @staticmethod
    def _coords_to_norm(coords_xy: torch.Tensor, H: int, W: int) -> torch.Tensor:
        return torch.stack([(coords_xy[..., 0] + 0.5) / W * 2.0 - 1.0, (coords_xy[..., 1] + 0.5) / H * 2.0 - 1.0], dim=-1)

    def _refine_subpixel(self, heatmap: torch.Tensor, coords_xy: torch.Tensor, tau: float = 0.5) -> torch.Tensor:
        B, _, H, W = heatmap.shape
        N = coords_xy.shape[1]
        ix, iy = coords_xy[..., 0].long(), coords_xy[..., 1].long()
        px = (ix.unsqueeze(-1) + self.subpix_dx.long()).clamp(0, W - 1)
        py = (iy.unsqueeze(-1) + self.subpix_dy.long()).clamp(0, H - 1)
        patch = torch.gather(heatmap.view(B, H * W), 1, (py * W + px).view(B, N * 9)).view(B, N, 9)
        w = F.softmax(patch / tau, dim=-1)
        rx = (coords_xy[..., 0] + (w * self.subpix_dx).sum(dim=-1)).clamp(0.0, float(W - 1))
        ry = (coords_xy[..., 1] + (w * self.subpix_dy).sum(dim=-1)).clamp(0.0, float(H - 1))
        return torch.stack([rx, ry], dim=-1)

    def _select_grid_or_topk(self, heatmap: torch.Tensor, mode: str, top_k: int) -> Tuple[torch.Tensor, torch.Tensor]:
        B, _, H, W = heatmap.shape
        if mode == "train":
            m = 8
            Hc, Wc = H // m, W // m
            cells = heatmap[:, 0, :Hc * m, :Wc * m].view(B, Hc, m, Wc, m).permute(0, 1, 3, 2, 4).contiguous().view(B, Hc * Wc, m * m)
            top_logits, local_idx = cells.max(dim=-1)
            cell_y = torch.arange(Hc, device=heatmap.device).view(1, Hc, 1).expand(B, Hc, Wc).reshape(B, -1)
            cell_x = torch.arange(Wc, device=heatmap.device).view(1, 1, Wc).expand(B, Hc, Wc).reshape(B, -1)
            coords = torch.stack([(cell_x * m + local_idx % m).float(), (cell_y * m + local_idx // m).float()], dim=-1)
            if self.train_top_k and coords.shape[1] > self.train_top_k:
                top_logits, keep_idx = torch.topk(top_logits, k=self.train_top_k, dim=-1)
                coords = torch.gather(coords, 1, keep_idx.unsqueeze(-1).expand(-1, -1, 2))
            return coords, top_logits
        nms = heatmap == F.max_pool2d(heatmap, 3, stride=1, padding=1)
        border = torch.zeros_like(nms); border[:, :, 2:-2, 2:-2] = True
        masked = heatmap.masked_fill(~(nms & border), float("-inf")).view(B, H * W)
        top_logits, top_idx = torch.topk(masked, k=min(top_k, H * W), dim=-1)
        return torch.stack([(top_idx % W).float(), (top_idx // W).float()], dim=-1), top_logits

    def forward(self, image: torch.Tensor, mode: str = "train", top_k: int = 2048, explicit_kpts: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        B, _, H, W = image.shape
        feats = self.encoder(image)
        dec = self.decoder(feats)
        heatmap = dec["heatmap"]

        if explicit_kpts is not None:
            coords_refined = explicit_kpts
            raw_logits = F.grid_sample(heatmap, self._coords_to_norm(coords_refined, H, W).view(B, -1, 1, 2), mode="bilinear", align_corners=False).view(B, -1)
        else:
            coords_int, raw_logits = self._select_grid_or_topk(heatmap, mode, top_k)
            coords_refined = self._refine_subpixel(heatmap, coords_int)

        kpts_norm = self._coords_to_norm(coords_refined, H, W)
        grid = kpts_norm.view(B, -1, 1, 2)

        # Sample covariant orientation & scale at refined keypoints
        orient = F.normalize(
            F.grid_sample(dec["orient_map"], grid, mode="bilinear", padding_mode="border", align_corners=False).squeeze(-1).transpose(1, 2) + 1e-6,
            p=2, dim=-1,
        )
        log_scale = F.grid_sample(dec["log_scale_map"], grid, mode="bilinear", padding_mode="border", align_corners=False).squeeze(-1).squeeze(1)

        # Multi-scale hypercolumn semantic descriptor
        hc = torch.cat([
            F.grid_sample(f, grid, mode="bilinear", padding_mode="border", align_corners=False).squeeze(-1).transpose(1, 2)
            for f in feats
        ], dim=-1)
        h_sem = F.normalize(self.hypercol_proj(hc), p=2, dim=-1)

        if self.use_polar_quantum and self.polar_ring is not None and self.fusion is not None:
            p_out = self.polar_ring(dec["dec_feat"], coords_refined, orient, log_scale, (H, W))
            polar_q = p_out["polar_quantum"]  # (B, N, 48)
            descriptors, gate_mean = self.fusion(h_sem, polar_q)
            logits = raw_logits + self.entropy_score_bias * p_out["mean_entropy"].to(raw_logits.dtype)
        else:
            polar_q = torch.zeros(B, coords_refined.shape[1], 48, device=image.device, dtype=h_sem.dtype)
            descriptors = h_sem
            gate_mean = torch.zeros(B, coords_refined.shape[1], 1, device=image.device)
            logits = raw_logits

        return {
            "heatmap": heatmap,
            "keypoints": coords_refined,
            "descriptors": descriptors,
            "scores": torch.sigmoid(logits),
            "logits": logits,
            "orient": orient,           # (B, N, 2) unit (cos theta, sin theta)
            "log_scale": log_scale,     # (B, N)
            "polar_quantum": polar_q,   # (B, N, 48)
            "gate_mean": gate_mean,
        }

    @torch.no_grad()
    def detect_and_compute(self, image: np.ndarray, top_k: int = 2048, threshold: float = 0.0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        self.eval()
        device = next(self.parameters()).device
        img_rgb = np.stack([image] * 3, axis=-1) if image.ndim == 2 else image[..., :3]
        img_f = img_rgb.astype(np.float32)
        if img_f.max() > 1.5:
            img_f = img_f / 255.0
        h, w = img_f.shape[:2]
        pad_h, pad_w = (8 - h % 8) % 8, (8 - w % 8) % 8
        if pad_h or pad_w:
            img_f = np.pad(img_f, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect")
        out = self.forward(torch.from_numpy(img_f).permute(2, 0, 1).unsqueeze(0).to(device), mode="eval", top_k=top_k)
        kpts = out["keypoints"][0].cpu().numpy()
        descs = out["descriptors"][0].cpu().numpy()
        scores = out["scores"][0].cpu().numpy()
        valid = (kpts[:, 0] < w) & (kpts[:, 1] < h) & (scores > 0) & (scores >= threshold)
        kpts, descs, scores = kpts[valid], descs[valid], scores[valid]
        order = np.argsort(scores)[::-1][:top_k]
        return kpts[order].astype(np.float32), descs[order].astype(np.float32), scores[order].astype(np.float32)


def build_qsed_fusion_model(cfg: dict, checkpoint_state=None) -> QSEDFusionRipeModel:
    m = cfg.get("model", cfg)
    return QSEDFusionRipeModel(
        backbone=m.get("backbone", "resnet34"),
        pretrained=m.get("pretrained", True) if checkpoint_state is None else False,
        freeze_backbone=m.get("freeze_backbone", False),
        lora_rank=m.get("lora_rank", 8),
        fpn_channels=m.get("fpn_channels", [64, 128, 256, 256]),
        descriptor_dim=m.get("descriptor_dim", 256),
        polar_rings=m.get("polar_rings", [2.0, 4.5, 8.0]),
        polar_sectors=m.get("polar_sectors", 8),
        polar_rank=m.get("polar_rank", 6),
        use_polar_quantum=m.get("use_polar_quantum", True),
        use_gated_fusion=m.get("use_gated_fusion", True),
        train_top_k=m.get("train_top_k", 1024),
        quantum_residual_weight=m.get("quantum_residual_weight"),
        use_timm=None if checkpoint_state is None else any(k.startswith("encoder.timm_net.") for k in checkpoint_state),
    )


def load_qsed_fusion_checkpoint(path, fallback_cfg: dict, device: torch.device, *, quantum_residual_weight=None) -> QSEDFusionRipeModel:
    if not path or not os.path.isfile(path):
        raise FileNotFoundError(f"QSED checkpoint not found: {path}")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    state = checkpoint.get("model_state_dict", checkpoint)
    if not isinstance(state, dict) or not state:
        raise ValueError(f"Checkpoint contains no model state_dict: {path}")
    cfg = checkpoint.get("cfg", fallback_cfg)
    if quantum_residual_weight is not None:
        cfg = {"model": {**cfg.get("model", cfg), "quantum_residual_weight": quantum_residual_weight}}
    model = build_qsed_fusion_model(cfg, checkpoint_state=state)
    model_keys = set(model.state_dict().keys())
    ckpt_keys = set(state.keys())
    if model_keys != ckpt_keys:
        missing = sorted(model_keys - ckpt_keys)
        unexpected = sorted(ckpt_keys - model_keys)
        raise RuntimeError(
            f"State dict key mismatch for QSED checkpoint {path}: "
            f"missing={missing[:8]} (total {len(missing)}), unexpected={unexpected[:8]} (total {len(unexpected)})"
        )
    model.load_state_dict(state, strict=True)
    stage = checkpoint.get("stage")
    trained_on_pairs = checkpoint.get("cfg", {}).get("training", {}).get("stage2_real_pairs")
    model.supervision = "H" if stage == 1 else ("H+Pair" if stage == 2 and trained_on_pairs else "—")
    return model.to(device).eval()
