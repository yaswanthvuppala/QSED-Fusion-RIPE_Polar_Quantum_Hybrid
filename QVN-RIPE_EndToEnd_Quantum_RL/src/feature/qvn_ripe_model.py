"""QVN-RIPE: End-to-End Deep Quantum-Statistical Keypoint Network."""
from __future__ import annotations
import os
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from .quantum_spectral_layer import LearnableDirectionalStem, NeuralDensityMatrixLayer


class ConvNeXtBlock(nn.Module):
    def __init__(self, dim: int, expansion: int = 2):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.norm = nn.GroupNorm(1, dim)
        self.pwconv1 = nn.Conv2d(dim, dim * expansion, kernel_size=1)
        self.act = nn.GELU()
        self.pwconv2 = nn.Conv2d(dim * expansion, dim, kernel_size=1)
        self.gamma = nn.Parameter(1e-2 * torch.ones(1, dim, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.gamma * self.pwconv2(self.act(self.pwconv1(self.norm(self.dwconv(x)))))


class HybridQuantumEncoder(nn.Module):
    def __init__(self, fpn_channels: List[int] = [64, 128, 256, 384], backbone_name: str = "convnext_tiny", pretrained: bool = True, use_timm: Optional[bool] = None):
        super().__init__()
        c1, c2, c3, c4 = fpn_channels
        self.stem = LearnableDirectionalStem(3, c1)
        self.stage1 = nn.Sequential(ConvNeXtBlock(c1), ConvNeXtBlock(c1))
        self.use_timm = False
        self.timm_backbone = None
        if use_timm is True or (use_timm is None and pretrained and backbone_name.startswith("convnext")):
            try:
                import timm
                self.timm_backbone = timm.create_model(backbone_name, pretrained=pretrained, features_only=True, out_indices=(0, 1, 2))
                ch = self.timm_backbone.feature_info.channels()
                self.use_timm = True
                self.down2 = nn.Sequential(nn.Conv2d(c1, c2, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(c2), nn.GELU(), ConvNeXtBlock(c2))
                self.proj_s4 = nn.Conv2d(ch[0], c3, 1)
                self.proj_s8 = nn.Conv2d(ch[1], c4, 1)
                self.proj_s16 = nn.Conv2d(ch[2], c4, 1)
                self.fuse_s8 = nn.Sequential(nn.Conv2d(c4 * 2, c4, 3, padding=1, bias=False), nn.BatchNorm2d(c4), nn.GELU())
            except Exception:
                if use_timm is True:
                    raise
                self.use_timm = False
        if not self.use_timm:
            self.stage2 = nn.Sequential(nn.Conv2d(c1, c2, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(c2), nn.GELU(), ConvNeXtBlock(c2), ConvNeXtBlock(c2))
            self.stage3 = nn.Sequential(nn.Conv2d(c2, c3, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(c3), nn.GELU(), ConvNeXtBlock(c3), ConvNeXtBlock(c3))
            self.stage4 = nn.Sequential(nn.Conv2d(c3, c4, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(c4), nn.GELU(), ConvNeXtBlock(c4), ConvNeXtBlock(c4))

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        f1 = self.stage1(self.stem(x))
        if self.use_timm and self.timm_backbone is not None:
            f2 = self.down2(f1)
            t_feats = self.timm_backbone(x)
            f3 = self.proj_s4(t_feats[0])
            f4_base = self.proj_s8(t_feats[1])
            f16_up = F.interpolate(self.proj_s16(t_feats[2]), size=f4_base.shape[-2:], mode="bilinear", align_corners=False)
            f4 = self.fuse_s8(torch.cat([f4_base, f16_up], dim=1))
            h, w = x.shape[-2:]
            f3 = F.interpolate(f3, size=(max(1, h // 4), max(1, w // 4)), mode="bilinear", align_corners=False)
            f4 = F.interpolate(f4, size=(max(1, h // 8), max(1, w // 8)), mode="bilinear", align_corners=False)
            return [f1, f2, f3, f4]
        f2 = self.stage2(f1)
        f3 = self.stage3(f2)
        f4 = self.stage4(f3)
        return [f1, f2, f3, f4]


class LightweightFPNDecoder(nn.Module):
    def __init__(self, fpn_channels: List[int] = [64, 128, 256, 384], dec_dim: int = 64):
        super().__init__()
        self.laterals = nn.ModuleList([nn.Conv2d(ch, dec_dim, 1) for ch in fpn_channels])
        self.smooths = nn.ModuleList([
            nn.Sequential(nn.Conv2d(dec_dim, dec_dim, 3, padding=1, bias=False), nn.BatchNorm2d(dec_dim), nn.GELU())
            for _ in fpn_channels
        ])
        self.head = nn.Sequential(
            nn.Conv2d(dec_dim, dec_dim, 3, padding=1, bias=False),
            nn.BatchNorm2d(dec_dim),
            nn.GELU(),
            nn.Conv2d(dec_dim, 1, 1),
        )

    def forward(self, feats: List[torch.Tensor]) -> torch.Tensor:
        p = self.smooths[-1](self.laterals[-1](feats[-1]))
        for idx in range(len(feats) - 2, -1, -1):
            lat = self.laterals[idx](feats[idx])
            p = self.smooths[idx](F.interpolate(p, size=lat.shape[-2:], mode="bilinear", align_corners=False) + lat)
        return self.head(p)


class QVNRipeModel(nn.Module):
    def __init__(
        self,
        backbone: str = "convnext_tiny",
        pretrained: bool = True,
        fpn_channels: List[int] = [64, 128, 256, 384],
        cell_size: int = 8,
        density_rank: int = 8,
        semantic_dim: int = 192,
        quantum_dim: int = 64,
        descriptor_dim: int = 256,
        soft_argmax_tau: float = 0.5,
        max_deform_offset: float = 1.5,
        use_quantum_branch: bool = True,
        scalar_entropy_only: bool = False,
        use_entropy_gate: bool = True,
        train_max_cells: int = 1536,
        use_timm: Optional[bool] = None,
    ):
        super().__init__()
        self.cell_size = cell_size
        self.soft_argmax_tau = soft_argmax_tau
        self.use_quantum_branch = use_quantum_branch
        self.use_entropy_gate = use_entropy_gate and use_quantum_branch
        self.descriptor_dim = descriptor_dim
        self.train_max_cells = train_max_cells

        self.encoder = HybridQuantumEncoder(fpn_channels, backbone, pretrained, use_timm)
        self.decoder = LightweightFPNDecoder(fpn_channels, dec_dim=64)

        sem_out = semantic_dim if use_quantum_branch else descriptor_dim
        self.semantic_head = nn.Sequential(
            nn.Linear(sum(fpn_channels), descriptor_dim),
            nn.LayerNorm(descriptor_dim),
            nn.GELU(),
            nn.Linear(descriptor_dim, sem_out),
        )
        if use_quantum_branch:
            self.quantum_layer = NeuralDensityMatrixLayer(
                fpn_channels, density_rank, quantum_dim, max_deform_offset, scalar_entropy_only=scalar_entropy_only
            )
            self.spectral_gate_mlp = nn.Sequential(nn.Linear(len(fpn_channels) * 2, 32), nn.GELU(), nn.Linear(32, 1))
            self.gate_gamma = nn.Parameter(torch.tensor(0.5))
            self.alpha = nn.Parameter(torch.tensor(0.75))
            self.beta = nn.Parameter(torch.tensor(0.25))
            assert sem_out + quantum_dim == descriptor_dim
        else:
            self.quantum_layer = None
            self.spectral_gate_mlp = None

        gy, gx = torch.meshgrid(torch.tensor([-1.0, 0.0, 1.0]), torch.tensor([-1.0, 0.0, 1.0]), indexing="ij")
        self.register_buffer("subpix_dx", gx.reshape(1, 1, 9))
        self.register_buffer("subpix_dy", gy.reshape(1, 1, 9))

    @staticmethod
    def _coords_to_norm(coords_xy: torch.Tensor, H: int, W: int) -> torch.Tensor:
        return torch.stack([(coords_xy[..., 0] + 0.5) / W * 2.0 - 1.0, (coords_xy[..., 1] + 0.5) / H * 2.0 - 1.0], dim=-1)

    def _refine_subpixel(self, heatmap: torch.Tensor, coords_xy: torch.Tensor) -> torch.Tensor:
        B, _, H, W = heatmap.shape
        N = coords_xy.shape[1]
        ix, iy = coords_xy[..., 0].long(), coords_xy[..., 1].long()
        px = (ix.unsqueeze(-1) + self.subpix_dx.long()).clamp(0, W - 1)
        py = (iy.unsqueeze(-1) + self.subpix_dy.long()).clamp(0, H - 1)
        patch_logits = torch.gather(heatmap.view(B, H * W), 1, (py * W + px).view(B, N * 9)).view(B, N, 9)
        w = F.softmax(patch_logits / self.soft_argmax_tau, dim=-1)
        rx = (coords_xy[..., 0] + (w * self.subpix_dx).sum(dim=-1)).clamp(0.0, float(W - 1))
        ry = (coords_xy[..., 1] + (w * self.subpix_dy).sum(dim=-1)).clamp(0.0, float(H - 1))
        return torch.stack([rx, ry], dim=-1)

    def _sample_cells_train(self, heatmap: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, _, H, W = heatmap.shape
        m = self.cell_size
        Hc, Wc = H // m, W // m
        cells_flat = heatmap[:, 0, :Hc * m, :Wc * m].view(B, Hc, m, Wc, m).permute(0, 1, 3, 2, 4).contiguous().view(B, Hc * Wc, m * m)
        log_probs = F.log_softmax(cells_flat, dim=-1)
        sampled_idx = torch.multinomial(log_probs.exp().view(B * Hc * Wc, m * m).clamp(min=1e-8), 1).view(B, Hc * Wc)
        sampled_log_p = torch.gather(log_probs, -1, sampled_idx.unsqueeze(-1)).squeeze(-1)
        sampled_logit = torch.gather(cells_flat, -1, sampled_idx.unsqueeze(-1)).squeeze(-1)
        cell_y = torch.arange(Hc, device=heatmap.device).view(1, Hc, 1).expand(B, Hc, Wc).reshape(B, -1)
        cell_x = torch.arange(Wc, device=heatmap.device).view(1, 1, Wc).expand(B, Hc, Wc).reshape(B, -1)
        coords_xy = torch.stack([(cell_x * m + sampled_idx % m).float(), (cell_y * m + sampled_idx // m).float()], dim=-1)
        if self.train_max_cells and coords_xy.shape[1] > self.train_max_cells:
            _, top_c = torch.topk(sampled_logit, k=self.train_max_cells, dim=-1)
            coords_xy = torch.gather(coords_xy, 1, top_c.unsqueeze(-1).expand(-1, -1, 2))
            sampled_log_p = torch.gather(sampled_log_p, 1, top_c)
            sampled_logit = torch.gather(sampled_logit, 1, top_c)
        return coords_xy, sampled_log_p, sampled_logit

    def _select_topk_inference(self, heatmap: torch.Tensor, top_k: int = 2048, nms_radius: int = 1) -> Tuple[torch.Tensor, torch.Tensor]:
        B, _, H, W = heatmap.shape
        ksize = 2 * nms_radius + 1
        nms_mask = heatmap == F.max_pool2d(heatmap, kernel_size=ksize, stride=1, padding=nms_radius)
        border = torch.zeros_like(nms_mask); border[:, :, 2:-2, 2:-2] = True
        masked = heatmap.masked_fill(~(nms_mask & border), -1e9).view(B, H * W)
        top_logits, top_idx = torch.topk(masked, k=min(top_k, H * W), dim=-1)
        return torch.stack([(top_idx % W).float(), (top_idx // W).float()], dim=-1), top_logits

    def _extract_hypercolumn(self, feats: List[torch.Tensor], kpts_norm: torch.Tensor) -> torch.Tensor:
        B, N, _ = kpts_norm.shape
        grid = kpts_norm.view(B, N, 1, 2)
        hc = torch.cat([F.grid_sample(f, grid, mode="bilinear", padding_mode="border", align_corners=False).squeeze(-1).transpose(1, 2) for f in feats], dim=-1)
        return F.normalize(self.semantic_head(hc), p=2, dim=-1)

    def forward(self, image: torch.Tensor, mode: str = "train", top_k: int = 2048, explicit_kpts: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        B, _, H, W = image.shape
        feats = self.encoder(image)
        heatmap = self.decoder(feats)
        if explicit_kpts is not None:
            coords_refined = explicit_kpts
            raw_logits = F.grid_sample(heatmap, self._coords_to_norm(coords_refined, H, W).view(B, -1, 1, 2), mode="bilinear", align_corners=False).view(B, -1)
            log_p_sample = torch.zeros_like(raw_logits)
        elif mode == "train":
            coords_int, log_p_sample, raw_logits = self._sample_cells_train(heatmap)
            coords_refined = self._refine_subpixel(heatmap, coords_int)
        else:
            coords_int, raw_logits = self._select_topk_inference(heatmap, top_k=top_k)
            coords_refined = self._refine_subpixel(heatmap, coords_int)
            log_p_sample = torch.zeros_like(raw_logits)

        kpts_norm = self._coords_to_norm(coords_refined, H, W)
        u_sem = self._extract_hypercolumn(feats, kpts_norm)

        if self.use_quantum_branch and self.quantum_layer is not None:
            q_out = self.quantum_layer(feats, kpts_norm)
            v_quant, vn_entropy, purity = q_out["quantum_desc"], q_out["vn_entropy"], q_out["purity"]
            rho_fused, sqrt_vec_fused = q_out["rho_fused"], q_out["sqrt_vec_fused"]
            if self.use_entropy_gate and self.spectral_gate_mlp is not None:
                gate_bias = self.spectral_gate_mlp(torch.cat([vn_entropy, purity], dim=-1).to(raw_logits.dtype)).squeeze(-1)
                gated_logits = raw_logits + self.gate_gamma * gate_bias
            else:
                gated_logits = raw_logits
            descriptors = F.normalize(torch.cat([self.alpha * u_sem, self.beta * v_quant], dim=-1), p=2, dim=-1)
        else:
            gated_logits = raw_logits
            descriptors = u_sem
            vn_entropy = torch.zeros(B, coords_refined.shape[1], 4, device=image.device)
            purity = torch.zeros_like(vn_entropy)
            rho_fused = sqrt_vec_fused = None

        return {
            "heatmap": heatmap,
            "keypoints": coords_refined,
            "descriptors": descriptors,
            "scores": torch.sigmoid(gated_logits),
            "logits": gated_logits,
            "log_p": log_p_sample + F.logsigmoid(gated_logits),
            "vn_entropy": vn_entropy,
            "purity": purity,
            "rho_fused": rho_fused,
            "sqrt_vec_fused": sqrt_vec_fused,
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
        valid = (kpts[:, 0] < w) & (kpts[:, 1] < h) & (scores >= threshold)
        kpts, descs, scores = kpts[valid], descs[valid], scores[valid]
        order = np.argsort(scores)[::-1][:top_k]
        return kpts[order].astype(np.float32), descs[order].astype(np.float32), scores[order].astype(np.float32)


def build_qvn_ripe_model(cfg: dict, checkpoint_state=None) -> QVNRipeModel:
    m = cfg.get("model", cfg)
    return QVNRipeModel(
        backbone=m.get("backbone", "convnext_tiny"),
        pretrained=m.get("pretrained", True) if checkpoint_state is None else False,
        fpn_channels=m.get("fpn_channels", [64, 128, 256, 384]),
        cell_size=m.get("cell_size", 8),
        density_rank=m.get("density_rank", 8),
        semantic_dim=m.get("semantic_dim", 192),
        quantum_dim=m.get("quantum_dim", 64),
        descriptor_dim=m.get("descriptor_dim", 256),
        soft_argmax_tau=m.get("soft_argmax_tau", 0.5),
        max_deform_offset=m.get("max_deform_offset", 1.5),
        use_quantum_branch=m.get("use_quantum_branch", True),
        scalar_entropy_only=m.get("scalar_entropy_only", False),
        use_entropy_gate=m.get("use_entropy_gate", True),
        train_max_cells=m.get("train_max_cells", 1536),
        use_timm=None if checkpoint_state is None else any(k.startswith("encoder.timm_backbone.") for k in checkpoint_state),
    )


def load_qvn_ripe_checkpoint(path: str, fallback_cfg: dict, device: torch.device) -> QVNRipeModel:
    if not path or not os.path.isfile(path):
        raise FileNotFoundError(f"QVN checkpoint not found: {path}")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    state = checkpoint.get("model_state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint
    if not isinstance(state, dict) or not state:
        raise ValueError(f"Checkpoint contains no model state_dict: {path}")
    ckpt_cfg = checkpoint.get("cfg", fallback_cfg) if isinstance(checkpoint, dict) else fallback_cfg
    # Infer structural flags from saved weights if cfg omits them or differs
    m_cfg = dict(ckpt_cfg.get("model", ckpt_cfg))
    if "use_quantum_branch" not in m_cfg:
        m_cfg["use_quantum_branch"] = any(k.startswith("quantum_layer.") for k in state)
    if "use_entropy_gate" not in m_cfg:
        m_cfg["use_entropy_gate"] = any(k.startswith("spectral_gate_mlp.") for k in state)
    resolved_cfg = {"model": m_cfg}
    model = build_qvn_ripe_model(resolved_cfg, checkpoint_state=state)
    model_keys = set(model.state_dict().keys())
    ckpt_keys = set(state.keys())
    if model_keys != ckpt_keys:
        missing = sorted(model_keys - ckpt_keys)
        unexpected = sorted(ckpt_keys - model_keys)
        raise RuntimeError(
            f"State dict key mismatch for QVN checkpoint {path}: "
            f"missing={missing[:8]} (total {len(missing)}), unexpected={unexpected[:8]} (total {len(unexpected)})"
        )
    model.load_state_dict(state, strict=True)
    stage = checkpoint.get("stage") if isinstance(checkpoint, dict) else None
    trained_on_pairs = ckpt_cfg.get("training", {}).get("stage2_real_pairs") if isinstance(ckpt_cfg, dict) else None
    model.supervision = "H" if stage == 1 else ("H+Pair" if stage == 2 and trained_on_pairs else "—")
    return model.to(device).eval()
