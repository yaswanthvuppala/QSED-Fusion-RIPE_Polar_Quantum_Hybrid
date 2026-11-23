"""Covariant Homography Warmup & Weakly-Supervised Epipolar Contrastive Losses."""
from __future__ import annotations
from typing import Dict, Optional, Tuple
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def mutual_nearest_neighbor_gpu(desc1: torch.Tensor, desc2: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    if desc1.numel() == 0 or desc2.numel() == 0 or desc1.shape[0] == 0 or desc2.shape[0] == 0:
        empty = torch.empty(0, dtype=torch.long, device=desc1.device)
        return empty, empty
    sim = torch.matmul(desc1, desc2.transpose(0, 1))
    nn12 = sim.argmax(dim=1)
    nn21 = sim.argmax(dim=0)
    ids1 = torch.arange(desc1.shape[0], device=desc1.device)
    mutual = nn21[nn12] == ids1
    return ids1[mutual], nn12[mutual]


def estimate_fundamental_and_sampson(pts1: np.ndarray, pts2: np.ndarray, ransac_thresh: float = 1.5):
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
            if F_est is not None and F_est.shape[0] >= 3 and mask is not None:
                F_mat = F_est[:3, :3].astype(np.float64)
                inlier_mask = mask.ravel().astype(bool)
        except Exception:
            pass

    # 3. Fallback to standard OpenCV FM_RANSAC (avoids USAC internal assertion failures on degenerate pairs)
    if F_mat is None:
        try:
            F_est, mask = cv2.findFundamentalMat(p1, p2, cv2.FM_RANSAC, ransac_thresh, 0.99, 1000)
            if F_est is not None and F_est.shape[0] >= 3 and mask is not None:
                F_mat = F_est[:3, :3].astype(np.float64)
                inlier_mask = mask.ravel().astype(bool)
        except Exception:
            pass

    if F_mat is None or inlier_mask.sum() < 8:
        return None, np.zeros(M, dtype=bool), np.full(M, 1e6, dtype=np.float64)
    p1_h = np.concatenate([p1, np.ones((M, 1))], axis=1)
    p2_h = np.concatenate([p2, np.ones((M, 1))], axis=1)
    Fp1 = (F_mat @ p1_h.T).T
    Ftp2 = (F_mat.T @ p2_h.T).T
    sampson = np.sqrt((np.sum(p2_h * Fp1, axis=1) ** 2) / np.maximum(Fp1[:, 0] ** 2 + Fp1[:, 1] ** 2 + Ftp2[:, 0] ** 2 + Ftp2[:, 1] ** 2, 1e-12))
    return F_mat, inlier_mask, sampson


def dual_softmax_infonce(desc1: torch.Tensor, desc2: torch.Tensor, i1: torch.Tensor, i2: torch.Tensor, tau: float = 0.07, weights: Optional[torch.Tensor] = None) -> torch.Tensor:
    if i1.numel() == 0:
        return desc1.sum() * 0.0
    l12 = F.cross_entropy(torch.matmul(desc1[i1], desc2.transpose(0, 1)) / tau, i2, reduction="none")
    l21 = F.cross_entropy(torch.matmul(desc2[i2], desc1.transpose(0, 1)) / tau, i1, reduction="none")
    pair_loss = 0.5 * (l12 + l21)
    if weights is not None:
        return (pair_loss * weights).sum() / weights.sum().clamp(min=1e-6)
    return pair_loss.mean()


class Stage1CovariantWarmupLoss(nn.Module):
    """Trains repeatability, orientation/scale equivariance, Dual-Softmax InfoNCE, and Polar Quantum consistency."""

    def __init__(self, infonce_tau=0.07, orient_weight=0.5, scale_weight=0.5, polar_consistency_weight=0.3, match_radius_px=3.0):
        super().__init__()
        self.infonce_tau = infonce_tau
        self.orient_weight = orient_weight
        self.scale_weight = scale_weight
        self.polar_consistency_weight = polar_consistency_weight
        self.match_radius_px = match_radius_px

    @staticmethod
    def _warp(kpts, homography):
        warped = torch.cat([kpts, torch.ones_like(kpts[..., :1])], dim=-1) @ homography.T
        return warped[:, :2] / warped[:, 2:3]

    def forward(self, out1, out2, H_1to2, delta_angle, delta_scale, img_hw):
        height, width = img_hw
        anchor = sum(out[key].float().sum() * 0.0 for out in (out1, out2)
                     for key in ("descriptors", "scores", "orient", "log_scale"))
        tot_det = tot_eq = tot_desc = tot_polar = anchor
        valid, total_matches = 0, 0

        for b, H in enumerate(H_1to2.float()):
            k1, k2 = out1["keypoints"][b].float(), out2["keypoints"][b].float()
            with torch.autocast(device_type=H.device.type, enabled=False):
                kw = self._warp(k1, H)
                backward = self._warp(k2, torch.linalg.inv(H))
                margin = 2
                in1 = ((kw[:, 0] >= margin) & (kw[:, 0] < width - margin)
                       & (kw[:, 1] >= margin) & (kw[:, 1] < height - margin))
                in2 = ((backward[:, 0] >= margin) & (backward[:, 0] < width - margin)
                       & (backward[:, 1] >= margin) & (backward[:, 1] < height - margin))
                if not in1.any() or not in2.any():
                    continue
                distances = torch.cdist(kw[in1], k2[in2])
                min_d, nn2 = distances.min(dim=1)
                nn1 = distances.argmin(dim=0)
                i1 = torch.arange(len(nn2), device=nn2.device)
                good = (min_d <= self.match_radius_px) & (nn1[nn2] == i1)

                if not good.any():
                    continue
                p1 = in1.nonzero(as_tuple=True)[0][good]
                p2 = in2.nonzero(as_tuple=True)[0][nn2[good]]
                # The homography Jacobian transports an orientation and local area scale.
                pts = k1[p1].detach()
                mapped = kw[p1].detach()
                denom = pts @ H[2, :2] + H[2, 2]
                jacobian = (H[:2, :2] - mapped[..., None] * H[2, :2]) / denom[:, None, None]
                transported = (jacobian @ out1["orient"][b, p1].float().unsqueeze(-1)).squeeze(-1)
                expected_scale = 0.5 * torch.linalg.det(jacobian).abs().clamp_min(1e-6).log()
                l_orient = (1.0 - (F.normalize(transported, dim=-1) * out2["orient"][b, p2]).sum(-1)).mean()
                l_scale = F.smooth_l1_loss(out2["log_scale"][b, p2] - out1["log_scale"][b, p1], expected_scale)
                l_det = min_d[good].mean() / self.match_radius_px
                for out, visible, matched in ((out1, in1, p1), (out2, in2, p2)):
                    logits = out["logits"][b].float()
                    l_det = l_det + 0.25 * F.softplus(-logits[matched]).mean()
                    unmatched = visible.clone()
                    unmatched[matched] = False
                    if unmatched.any():
                        l_det = l_det + 0.25 * F.softplus(logits[unmatched]).mean()

            l_desc = dual_softmax_infonce(out1["descriptors"][b], out2["descriptors"][b], p1, p2, self.infonce_tau)
            l_polar = F.mse_loss(out1["polar_quantum"][b, p1], out2["polar_quantum"][b, p2])
            tot_det = tot_det + l_det
            tot_eq = tot_eq + self.orient_weight * l_orient + self.scale_weight * l_scale
            tot_desc = tot_desc + l_desc
            tot_polar = tot_polar + l_polar
            total_matches += p1.numel()
            valid += 1

        denom = max(valid, 1)
        ld, le, ls, lp = tot_det / denom, tot_eq / denom, tot_desc / denom, tot_polar / denom
        return {"loss": ld + le + ls + self.polar_consistency_weight * lp,
                "loss_det": ld.detach(), "loss_equiv": le.detach(), "loss_desc": ls.detach(),
                "loss_polar": lp.detach(), "avg_matches": H_1to2.new_tensor(total_matches / len(H_1to2)),
                "valid_pairs": H_1to2.new_tensor(valid)}


class Stage2EpipolarContrastiveLoss(nn.Module):
    """Weakly-supervised Stage-2 loss using binary pair labels (+1 / -1) + optional teacher distillation."""

    def __init__(self, infonce_tau=0.07, epipolar_ransac_thresh=1.5, epipolar_sigma=1.5,
                 neg_margin=1.0, polar_consistency_weight=0.3, distill_weight=0.0,
                 min_inliers=16, min_inlier_ratio=0.25):
        super().__init__()
        self.infonce_tau = infonce_tau
        self.ransac_thresh = epipolar_ransac_thresh
        self.sigma = epipolar_sigma
        self.neg_margin = neg_margin
        self.polar_w = polar_consistency_weight
        self.distill_w = distill_weight
        self.min_inliers = min_inliers
        self.min_inlier_ratio = min_inlier_ratio

    def forward(self, out1, out2, pair_labels, teacher_desc1=None, teacher_desc2=None):
        anchor = sum(out[key].float().sum() * 0.0 for out in (out1, out2)
                     for key in ("descriptors", "scores", "orient", "log_scale") if key in out)
        pos_desc = neg_desc = tot_det = tot_polar = anchor
        positives, negatives, total_inliers = 0, 0, 0

        for b, label in enumerate(pair_labels):
            positive = label.item() > 0
            k1, k2 = out1["keypoints"][b], out2["keypoints"][b]
            d1, d2 = out1["descriptors"][b], out2["descriptors"][b]
            with torch.no_grad():
                idx1, idx2 = mutual_nearest_neighbor_gpu(d1, d2)
            if idx1.numel() == 0:
                continue
            if not positive:
                distance = (d1[idx1].float() - d2[idx2].float()).norm(dim=-1)
                neg_desc = neg_desc + F.relu(self.neg_margin - distance).mean()
                negatives += 1
                continue

            with torch.no_grad():
                matrix, inliers, sampson = estimate_fundamental_and_sampson(
                    k1[idx1].detach().cpu().numpy(), k2[idx2].detach().cpu().numpy(), self.ransac_thresh
                )
                inliers &= np.isfinite(sampson) & (sampson <= self.ransac_thresh)
                if matrix is None or inliers.sum() < max(self.min_inliers, self.min_inlier_ratio * len(inliers)):
                    continue
                mask = torch.from_numpy(inliers).to(k1.device)
                in1, in2 = idx1[mask], idx2[mask]
                residual = torch.as_tensor(sampson[inliers], device=k1.device, dtype=torch.float32)
                weights = torch.exp(-0.5 * (residual / self.sigma).square())

            pos_desc = pos_desc + dual_softmax_infonce(d1, d2, in1, in2, self.infonce_tau, weights=weights)
            polar_error = (out1["polar_quantum"][b, in1] - out2["polar_quantum"][b, in2]).square().mean(-1)
            tot_polar = tot_polar + (polar_error * weights).mean()
            for out, indices in ((out1, idx1), (out2, idx2)):
                logits = out["logits"][b, indices].float()
                tot_det = tot_det + 0.5 * (weights * F.softplus(-logits[mask])).mean()
                if (~mask).any():
                    tot_det = tot_det + 0.5 * F.softplus(logits[~mask]).mean()
            total_inliers += in1.numel()
            positives += 1

        denom = max(positives, 1)
        lds = pos_desc / denom + 0.25 * neg_desc / max(negatives, 1)
        ldt, lp = tot_det / denom, tot_polar / denom
        loss = lds + ldt + self.polar_w * lp

        if self.distill_w > 0 and teacher_desc1 is not None and teacher_desc2 is not None:
            l_dist = (1.0 - (out1["descriptors"] * teacher_desc1).sum(dim=-1)).mean()
            l_dist = l_dist + (1.0 - (out2["descriptors"] * teacher_desc2).sum(dim=-1)).mean()
            loss = loss + self.distill_w * 0.5 * l_dist

        return {"loss": loss, "loss_desc": lds.detach(), "loss_det": ldt.detach(),
                "loss_polar": lp.detach(), "avg_inliers": pair_labels.new_tensor(total_inliers / denom),
                "valid_positive_pairs": pair_labels.new_tensor(positives),
                "negative_pairs": pair_labels.new_tensor(negatives)}
