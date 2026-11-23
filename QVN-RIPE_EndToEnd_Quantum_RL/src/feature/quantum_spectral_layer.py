"""Differentiable Quantum-Statistical Layers for QVN-RIPE."""
from __future__ import annotations
import math
from typing import Dict, List, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from .fast_quantum_ops import fast_quantum_spectral


def _make_8dir_sobel_gabor_kernels() -> torch.Tensor:
    gx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], dtype=torch.float32)
    gy = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]], dtype=torch.float32)
    kernels = []
    for k in range(8):
        theta = k * (math.pi / 8.0)
        kern = math.cos(theta) * gx + math.sin(theta) * gy
        kernels.append(kern / (kern.abs().sum() + 1e-6))
    return torch.stack(kernels, dim=0)


class LearnableDirectionalStem(nn.Module):
    """Hybrid stem combining 8 learnable directional Sobel-Gabor filters + RGB conv."""
    def __init__(self, in_channels: int = 3, out_channels: int = 64):
        super().__init__()
        self.dir_conv = nn.Conv2d(1, 8, kernel_size=3, padding=1, bias=False)
        with torch.no_grad():
            self.dir_conv.weight.copy_(_make_8dir_sobel_gabor_kernels().unsqueeze(1))
        rgb_out = out_channels - 8
        self.rgb_conv = nn.Sequential(
            nn.Conv2d(in_channels, rgb_out, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(rgb_out),
            nn.GELU(),
        )
        self.dir_norm = nn.Sequential(nn.InstanceNorm2d(8, affine=True), nn.GELU())
        self.fuse = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
        )
        self.register_buffer("luma_weights", torch.tensor([0.299, 0.587, 0.114], dtype=torch.float32).view(1, 3, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gray = (x * self.luma_weights.to(dtype=x.dtype)).sum(dim=1, keepdim=True) if x.shape[1] == 3 else x[:, :1]
        return self.fuse(torch.cat([self.dir_norm(self.dir_conv(gray)), self.rgb_conv(x)], dim=1))


class NeuralDensityMatrixLayer(nn.Module):
    """Differentiable multi-scale SPD density matrix and quantum-spectral extractor."""
    def __init__(
        self,
        scale_channels: List[int],
        rank: int = 8,
        out_dim: int = 64,
        max_deform_offset: float = 1.5,
        eps: float = 1e-5,
        scalar_entropy_only: bool = False,
    ):
        super().__init__()
        self.num_scales = len(scale_channels)
        self.rank = rank
        self.out_dim = out_dim
        self.max_deform_offset = max_deform_offset
        self.eps = eps
        self.scalar_entropy_only = scalar_entropy_only
        self.triu_dim = rank * (rank + 1) // 2

        gy, gx = torch.meshgrid(torch.tensor([-1.0, 0.0, 1.0]), torch.tensor([-1.0, 0.0, 1.0]), indexing="ij")
        self.register_buffer("base_offsets", torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=-1))

        triu_idx = torch.triu_indices(rank, rank)
        self.register_buffer("triu_row", triu_idx[0])
        self.register_buffer("triu_col", triu_idx[1])
        triu_scale = torch.where(triu_idx[0] == triu_idx[1], torch.ones(self.triu_dim), torch.full((self.triu_dim,), math.sqrt(2.0)))
        self.register_buffer("triu_scale", triu_scale)

        self.scale_projs = nn.ModuleList([nn.Linear(ch, rank, bias=False) for ch in scale_channels])
        self.offset_heads = nn.ModuleList([
            nn.Sequential(nn.Linear(ch, 32), nn.GELU(), nn.Linear(32, 18)) for ch in scale_channels
        ])
        for head in self.offset_heads:
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)
        self.weight_heads = nn.ModuleList([
            nn.Sequential(nn.Linear(rank, 16), nn.GELU(), nn.Linear(16, 1)) for _ in scale_channels
        ])
        self.rho_scale_logits = nn.Parameter(torch.zeros(self.num_scales))

        in_fuse_dim = self.num_scales * 2 if scalar_entropy_only else self.num_scales * (self.triu_dim + 2)
        self.quantum_proj = nn.Sequential(
            nn.Linear(in_fuse_dim, out_dim * 2),
            nn.LayerNorm(out_dim * 2),
            nn.GELU(),
            nn.Linear(out_dim * 2, out_dim),
        )

    def _compute_density_from_patch(self, z: torch.Tensor, scale_idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        z_fp32 = z.float()
        rms = torch.sqrt((z_fp32 ** 2).mean(dim=(-2, -1), keepdim=True).clamp(min=1e-12))
        z_norm = z_fp32 / rms
        w = F.softmax(self.weight_heads[scale_idx](z_norm).squeeze(-1), dim=-1).unsqueeze(-1)
        cov = torch.matmul(z_norm.transpose(-2, -1), z_norm * w)
        eye = torch.eye(self.rank, device=cov.device, dtype=torch.float32)
        cov = 0.5 * (cov + cov.transpose(-2, -1)) + self.eps * eye
        trace = cov.diagonal(dim1=-2, dim2=-1).sum(dim=-1, keepdim=True).unsqueeze(-1)
        rho = cov / trace.clamp(min=1e-8)

        rho_sqrt, vn_entropy, purity, _ = fast_quantum_spectral(rho, ns_iters=10)
        sqrt_vec = rho_sqrt[..., self.triu_row, self.triu_col] * self.triu_scale
        return rho, sqrt_vec, vn_entropy, purity

    def forward(self, feature_maps: List[torch.Tensor], kpts_norm: torch.Tensor) -> Dict[str, torch.Tensor]:
        B, N, _ = kpts_norm.shape
        device = kpts_norm.device
        rhos, sqrt_vecs, entropies, purities = [], [], [], []
        for s_idx, fmap in enumerate(feature_maps):
            _, _, Hs, Ws = fmap.shape
            center_feat = F.grid_sample(fmap, kpts_norm.view(B, N, 1, 2), mode="bilinear", padding_mode="border", align_corners=False).squeeze(-1).transpose(1, 2)
            deform = torch.tanh(self.offset_heads[s_idx](center_feat)).view(B, N, 9, 2)
            pixel_offsets = self.base_offsets.view(1, 1, 9, 2) + deform * self.max_deform_offset
            norm_scale = torch.tensor([2.0 / max(Ws, 1), 2.0 / max(Hs, 1)], device=device, dtype=kpts_norm.dtype).view(1, 1, 1, 2)
            sample_grid = (kpts_norm.unsqueeze(2) + pixel_offsets * norm_scale).clamp(-1.0, 1.0)
            patch_feats = F.grid_sample(fmap, sample_grid, mode="bilinear", padding_mode="border", align_corners=False).permute(0, 2, 3, 1)
            z = self.scale_projs[s_idx](patch_feats)
            rho_s, sqrt_vec_s, ent_s, pur_s = self._compute_density_from_patch(z, s_idx)
            rhos.append(rho_s); sqrt_vecs.append(sqrt_vec_s); entropies.append(ent_s); purities.append(pur_s)

        vn_entropy = torch.stack(entropies, dim=-1)
        purity = torch.stack(purities, dim=-1)
        scale_w = F.softmax(self.rho_scale_logits.float(), dim=0)
        rho_fused = sum(w * r for w, r in zip(scale_w, rhos))
        rho_fused_sqrt, _, _, _ = fast_quantum_spectral(rho_fused, ns_iters=10)
        sqrt_vec_fused = rho_fused_sqrt[..., self.triu_row, self.triu_col] * self.triu_scale

        raw_q = torch.cat([vn_entropy, purity], dim=-1) if self.scalar_entropy_only else torch.cat(sqrt_vecs + [vn_entropy, purity], dim=-1)
        quantum_desc = F.normalize(self.quantum_proj(raw_q.to(feature_maps[0].dtype)), p=2, dim=-1)
        return {
            "quantum_desc": quantum_desc,
            "vn_entropy": vn_entropy,
            "purity": purity,
            "rho_fused": rho_fused,
            "sqrt_vec_fused": sqrt_vec_fused,
        }
