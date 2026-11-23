"""Losses, Geometric Reward Engine, and Quantum Divergence Functions for QVN-RIPE."""
from __future__ import annotations
from typing import Dict, Optional, Tuple
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from ..feature.fast_quantum_ops import fast_vn_entropy_nats


def mutual_nearest_neighbor_gpu(desc1: torch.Tensor, desc2: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    sim = torch.matmul(desc1, desc2.transpose(0, 1))
    nn12 = sim.argmax(dim=1)
    nn21 = sim.argmax(dim=0)
    ids1 = torch.arange(desc1.shape[0], device=desc1.device)
    mutual = nn21[nn12] == ids1
    return ids1[mutual], nn12[mutual]


def _compute_sampson_distance(pts1: np.ndarray, pts2: np.ndarray, F_mat: np.ndarray) -> np.ndarray:
    n = pts1.shape[0]
    p1 = np.concatenate([pts1, np.ones((n, 1), dtype=np.float64)], axis=1)
    p2 = np.concatenate([pts2, np.ones((n, 1), dtype=np.float64)], axis=1)
    Fp1 = (F_mat @ p1.T).T
    Ftp2 = (F_mat.T @ p2.T).T
    num = np.sum(p2 * Fp1, axis=1) ** 2
    denom = Fp1[:, 0] ** 2 + Fp1[:, 1] ** 2 + Ftp2[:, 0] ** 2 + Ftp2[:, 1] ** 2
    return np.sqrt(num / np.maximum(denom, 1e-12))


def estimate_fundamental_and_sampson(pts1: np.ndarray, pts2: np.ndarray, ransac_thresh: float = 1.5) -> Tuple[Optional[np.ndarray], np.ndarray, np.ndarray]:
    M = pts1.shape[0]
    if M < 8:
        return None, np.zeros(M, dtype=bool), np.full(M, 1e6, dtype=np.float64)
    p1 = np.ascontiguousarray(pts1, dtype=np.float64)
    p2 = np.ascontiguousarray(pts2, dtype=np.float64)
    F_mat, inlier_mask = None, np.zeros(M, dtype=bool)
    # 1. Try poselib first if available
    try:
        import poselib
        F_est, info = poselib.estimate_fundamental(p1, p2, {"max_epipolar_error": float(ransac_thresh), "max_iterations": 2000})
        if F_est is not None and info is not None and "inliers" in info:
            F_mat = np.asarray(F_est, dtype=np.float64)
            inlier_mask = np.asarray(info["inliers"], dtype=bool)
    except Exception:
        pass

    # 2. Try OpenCV USAC_MAGSAC
    if F_mat is None:
        try:
            method = getattr(cv2, "USAC_MAGSAC", cv2.FM_RANSAC)
            F_est, mask = cv2.findFundamentalMat(p1, p2, method, ransac_thresh, 0.999, 2000)
            if F_est is not None and F_est.shape == (3, 3) and mask is not None:
                F_mat = F_est.astype(np.float64)
                inlier_mask = mask.ravel().astype(bool)
        except Exception:
            pass

    # 3. Fallback to standard FM_RANSAC (avoids USAC internal assertion quirks)
    if F_mat is None:
        try:
            F_est, mask = cv2.findFundamentalMat(p1, p2, cv2.FM_RANSAC, ransac_thresh, 0.99, 1000)
            if F_est is not None and F_est.shape >= (3, 3) and mask is not None:
                F_mat = F_est[:3, :3].astype(np.float64)
                inlier_mask = mask.ravel().astype(bool)
        except Exception:
            pass
    if F_mat is None or inlier_mask.sum() < 8:
        return None, np.zeros(M, dtype=bool), np.full(M, 1e6, dtype=np.float64)
    return F_mat, inlier_mask, _compute_sampson_distance(p1, p2, F_mat)


def _batch_vn_entropy_fp32(rho: torch.Tensor) -> torch.Tensor:
    return fast_vn_entropy_nats(rho, ns_iters=7)


def quantum_jensen_shannon_divergence(rho_p: torch.Tensor, rho_q: torch.Tensor) -> torch.Tensor:
    s_mid = _batch_vn_entropy_fp32(0.5 * (rho_p.float() + rho_q.float()))
    s_p = _batch_vn_entropy_fp32(rho_p)
    s_q = _batch_vn_entropy_fp32(rho_q)
    return (s_mid - 0.5 * (s_p + s_q)).clamp(min=0.0)


def dual_softmax_infonce_loss(desc1: torch.Tensor, desc2: torch.Tensor, pos_idx1: torch.Tensor, pos_idx2: torch.Tensor, tau: float = 0.07) -> torch.Tensor:
    if pos_idx1.numel() == 0:
        return desc1.sum() * 0.0
    logits_12 = torch.matmul(desc1[pos_idx1], desc2.transpose(0, 1)) / tau
    logits_21 = torch.matmul(desc2[pos_idx2], desc1.transpose(0, 1)) / tau
    return 0.5 * (F.cross_entropy(logits_12, pos_idx2) + F.cross_entropy(logits_21, pos_idx1))


def qjsd_hard_triplet_loss(rho1, rho2, desc1, desc2, pos_idx1, pos_idx2, margin: float = 0.25) -> torch.Tensor:
    if pos_idx1.numel() < 2 or rho1 is None or rho2 is None:
        return desc1.sum() * 0.0
    with torch.no_grad():
        sim = torch.matmul(desc1[pos_idx1], desc2.transpose(0, 1))
        sim[torch.arange(pos_idx1.numel(), device=sim.device), pos_idx2] = -1e9
        hard_neg_idx2 = sim.argmax(dim=1)
    d_pos = quantum_jensen_shannon_divergence(rho1[pos_idx1], rho2[pos_idx2])
    d_neg = quantum_jensen_shannon_divergence(rho1[pos_idx1], rho2[hard_neg_idx2])
    return F.relu(margin + d_pos - d_neg).mean()


class Stage1HomographyLoss(nn.Module):
    def __init__(self, infonce_tau: float = 0.07, qjsd_weight: float = 0.25, qjsd_margin: float = 0.25, match_radius_px: float = 3.0):
        super().__init__()
        self.infonce_tau = infonce_tau
        self.qjsd_weight = qjsd_weight
        self.qjsd_margin = qjsd_margin
        self.match_radius_px = match_radius_px

    @staticmethod
    def _warp_points(kpts: torch.Tensor, H_mat: torch.Tensor) -> torch.Tensor:
        hom = torch.cat([kpts, torch.ones_like(kpts[..., :1])], dim=-1)
        warped = torch.matmul(hom, H_mat.transpose(-2, -1))
        return warped[..., :2] / warped[..., 2:3].clamp(min=1e-6)

    def forward(self, out1, out2, H_1to2, img_hw):
        B = out1["keypoints"].shape[0]
        H_img, W_img = img_hw
        device = out1["keypoints"].device
        total_det = torch.tensor(0.0, device=device)
        total_desc = torch.tensor(0.0, device=device)
        total_qjsd = torch.tensor(0.0, device=device)
        valid_batches, total_matches = 0, 0
        warped_kpts1 = self._warp_points(out1["keypoints"], H_1to2)

        for b in range(B):
            k1_w, k2 = warped_kpts1[b], out2["keypoints"][b]
            in_bounds = (k1_w[:, 0] >= 2) & (k1_w[:, 0] < W_img - 2) & (k1_w[:, 1] >= 2) & (k1_w[:, 1] < H_img - 2)
            if in_bounds.sum() < 8:
                continue
            min_d, nn_idx2 = torch.cdist(k1_w, k2, p=2).min(dim=1)
            good = in_bounds & (min_d <= self.match_radius_px)
            if good.sum() < 8:
                continue
            pos1 = torch.nonzero(good, as_tuple=False).squeeze(-1)
            pos2 = nn_idx2[pos1]
            total_matches += int(pos1.numel())
            reproj = min_d[pos1].mean() / self.match_radius_px
            s1, s2 = out1["scores"][b][pos1], out2["scores"][b][pos2]
            repeat = F.mse_loss(s1, s2) - 0.1 * (s1.mean() + s2.mean())
            d_loss = dual_softmax_infonce_loss(out1["descriptors"][b], out2["descriptors"][b], pos1, pos2, self.infonce_tau)
            q_loss = qjsd_hard_triplet_loss(out1["rho_fused"][b], out2["rho_fused"][b], out1["descriptors"][b], out2["descriptors"][b], pos1, pos2, self.qjsd_margin) if out1["rho_fused"] is not None else torch.tensor(0.0, device=device)
            total_det = total_det + reproj + repeat
            total_desc = total_desc + d_loss
            total_qjsd = total_qjsd + q_loss
            valid_batches += 1

        if valid_batches == 0:
            zero = out1["descriptors"].sum() * 0.0
            return {"loss": zero, "loss_det": zero, "loss_desc": zero, "loss_qjsd": zero, "num_matches": torch.tensor(0.0, device=device)}
        ld, ls, lq = total_det / valid_batches, total_desc / valid_batches, total_qjsd / valid_batches
        return {"loss": ld + ls + self.qjsd_weight * lq, "loss_det": ld.detach(), "loss_desc": ls.detach(), "loss_qjsd": lq.detach(), "num_matches": torch.tensor(total_matches / valid_batches, device=device)}


class Stage2SampsonAdvantageRLLoss(nn.Module):
    def __init__(self, sampson_sigma=1.5, ransac_thresh=1.5, low_prob_eps=-7.0e-8, desc_loss_weight=5.0, infonce_tau=0.07, qjsd_weight=0.25, qjsd_margin=0.25, neg_margin=1.0, ema_momentum=0.99, min_inliers=16, min_inlier_ratio=0.25):
        super().__init__()
        self.sampson_sigma = sampson_sigma
        self.ransac_thresh = ransac_thresh
        self.low_prob_eps = low_prob_eps
        self.desc_loss_weight = desc_loss_weight
        self.infonce_tau = infonce_tau
        self.qjsd_weight = qjsd_weight
        self.qjsd_margin = qjsd_margin
        self.neg_margin = neg_margin
        self.ema_momentum = ema_momentum
        self.min_inliers = min_inliers
        self.min_inlier_ratio = min_inlier_ratio
        self.register_buffer("ema_baseline", torch.tensor(0.0))
        self.register_buffer("ema_var", torch.tensor(1.0))

    def forward(self, out1, out2, pair_labels, low_prob_scale: float = 1.0):
        B, device = pair_labels.shape[0], pair_labels.device
        total_rl = torch.tensor(0.0, device=device)
        total_low = torch.tensor(0.0, device=device)
        total_desc = torch.tensor(0.0, device=device)
        total_qjsd = torch.tensor(0.0, device=device)
        total_inliers, valid_pairs, valid_positives = 0, 0, 0

        for b in range(B):
            lam = float(pair_labels[b].item())
            k1, k2 = out1["keypoints"][b], out2["keypoints"][b]
            d1, d2 = out1["descriptors"][b], out2["descriptors"][b]
            lp1, lp2 = out1["log_p"][b], out2["log_p"][b]
            total_low = total_low - (lp1.sum() + lp2.sum()) * (self.low_prob_eps * low_prob_scale)

            with torch.no_grad():
                idx1, idx2 = mutual_nearest_neighbor_gpu(d1.detach(), d2.detach())
                if idx1.numel() == 0:
                    continue
                if lam > 0:
                    _, inlier_mask, sampson_err = estimate_fundamental_and_sampson(
                        k1[idx1].detach().cpu().numpy(), k2[idx2].detach().cpu().numpy(), self.ransac_thresh
                    )
                    inlier_mask &= np.isfinite(sampson_err) & (sampson_err <= self.ransac_thresh)
                    if inlier_mask.sum() < max(self.min_inliers, self.min_inlier_ratio * len(inlier_mask)):
                        continue
                    mask_t = torch.from_numpy(inlier_mask).to(device)
                    in1, in2 = idx1[mask_t], idx2[mask_t]
                    total_inliers += in1.numel()
                    valid_positives += 1
                    err_t = torch.as_tensor(sampson_err[inlier_mask], device=device, dtype=torch.float32)
                    rewards = torch.full((idx1.numel(),), -0.25, device=device)
                    rewards[mask_t] = torch.exp(-0.5 * (err_t / self.sampson_sigma).square())
                    self.ema_baseline.lerp_(rewards.mean(), 1.0 - self.ema_momentum)
                    self.ema_var.lerp_(rewards.var(unbiased=False).clamp_min(1e-4), 1.0 - self.ema_momentum)
                    adv = (rewards - self.ema_baseline) / torch.sqrt(self.ema_var + 1e-6)
                else:
                    in1, in2 = idx1, idx2
                    adv = torch.full((idx1.numel(),), -0.25, device=device)

            total_rl = total_rl - ((lp1[idx1] + lp2[idx2]) * adv).mean()
            if lam > 0:
                l_desc = dual_softmax_infonce_loss(d1, d2, in1, in2, self.infonce_tau)
                l_qjsd = qjsd_hard_triplet_loss(out1["rho_fused"][b], out2["rho_fused"][b], d1, d2, in1, in2, self.qjsd_margin) if out1["rho_fused"] is not None else torch.tensor(0.0, device=device)
            else:
                l_desc = F.relu(self.neg_margin - torch.norm(d1[in1] - d2[in2], p=2, dim=-1)).mean()
                l_qjsd = F.relu(self.qjsd_margin - quantum_jensen_shannon_divergence(out1["rho_fused"][b][in1], out2["rho_fused"][b][in2])).mean() if out1["rho_fused"] is not None else torch.tensor(0.0, device=device)
                l_desc, l_qjsd = 0.25 * l_desc, 0.25 * l_qjsd
            total_desc = total_desc + l_desc
            total_qjsd = total_qjsd + l_qjsd
            valid_pairs += 1

        denom = max(valid_pairs, 1)
        lrl, ll, lds, lq = total_rl / denom, total_low / max(B, 1), total_desc / denom, total_qjsd / denom
        return {"loss": lrl + ll + self.desc_loss_weight * (lds + self.qjsd_weight * lq),
                "loss_rl": lrl.detach(), "loss_low": ll.detach(), "loss_desc": lds.detach(), "loss_qjsd": lq.detach(),
                "avg_inliers": pair_labels.new_tensor(total_inliers / max(valid_positives, 1)),
                "valid_positive_pairs": pair_labels.new_tensor(valid_positives),
                "negative_pairs": pair_labels.new_tensor(valid_pairs - valid_positives)}
