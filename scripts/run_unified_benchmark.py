"""Unified, reproducible benchmark runner for RIPE, QSED-Fusion-RIPE, and QVN-RIPE.

Enforces identical preprocessing (bilinear resize with antialiasing), top-K caps
(1024 for HPatches/Oxford, 2048 for MegaDepth), Mutual Nearest Neighbors matching,
PoseLib 0.5 px estimation, separate feature-extraction vs matching+PoseLib/ECC
latency logging, and SHA-256 provenance in JSON + per-pair CSV outputs.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import os
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as T
import yaml
from tqdm import tqdm

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.feature.gated_fusion_model import load_qsed_fusion_checkpoint
from src.feature.hpatches_adapter import (
    compute_corner_error,
    get_hpatches_sequences,
    get_sequence_pairs,
    load_homography,
    scale_homography,
)
from src.losses.hybrid_epipolar_losses import mutual_nearest_neighbor_gpu


GLUE_FACTORY_EXCLUSIONS = {
    "i_contruction",
    "i_crownnight",
    "i_dc",
    "i_pencils",
    "i_whitebuilding",
    "v_artisans",
    "v_astronautis",
    "v_talent",
}

OXFORD_SEQUENCES = {
    "graf": "Viewpoint (Planar)",
    "wall": "Viewpoint (Planar)",
    "boat": "Scale & Rotation",
    "bark": "Scale & Rotation",
    "bikes": "Image Blur",
    "trees": "Image Blur",
    "leuven": "Illumination Change",
    "ubc": "JPEG Compression",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fp:
        for chunk in iter(lambda: fp.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_strings(items: List[str]) -> str:
    h = hashlib.sha256()
    for item in items:
        h.update(item.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def compute_step_auc(errors: List[float], thresholds: Tuple[int, ...], unit: str) -> Dict[str, float]:
    """Compute exact step-function AUC matching Glue Factory's AUCMetric / cal_error_auc."""
    n = len(errors)
    if n == 0:
        out = {f"AUC@{t}{unit}": 0.0 for t in thresholds}
        for t in thresholds:
            out[f"Acc@{t}{unit}"] = 0.0
        return out
    errs_raw = np.asarray(errors, dtype=np.float64)
    errs_sorted = np.sort(errs_raw)
    recalls = np.concatenate([[0.0], np.arange(1, n + 1, dtype=np.float64) / n])
    errs = np.concatenate([[0.0], errs_sorted])
    trapz_fn = getattr(np, "trapezoid", getattr(np, "trapz", None))
    out: Dict[str, float] = {}
    for t in thresholds:
        mask = errs <= float(t)
        r_seg = np.concatenate([recalls[mask], [recalls[mask][-1]]])
        e_seg = np.concatenate([errs[mask], [float(t)]])
        out[f"AUC@{t}{unit}"] = float(trapz_fn(r_seg, e_seg) / float(t) * 100.0)
    for t in thresholds:
        out[f"Acc@{t}{unit}"] = float(np.sum(errs_raw < float(t)) / n * 100.0)
    return out


def compute_new_image_size(h: int, w: int, side: str, target_size: int) -> Tuple[int, int]:
    aspect_ratio = w / float(h)
    if side == "short":
        if aspect_ratio >= 1.0:
            return target_size, int(target_size * aspect_ratio)
        return int(target_size / aspect_ratio), target_size
    if side == "long":
        if aspect_ratio >= 1.0:
            return int(target_size / aspect_ratio), target_size
        return target_size, int(target_size * aspect_ratio)
    raise ValueError(f"Unsupported resize side: {side!r}")


def load_and_preprocess_image(
    path: str,
    side: str,
    target_size: int,
) -> Tuple[torch.Tensor, np.ndarray, np.ndarray]:
    """Read RGB image and apply bilinear resize with antialiasing (Glue Factory convention)."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Image file not found: {path}")
    raw = cv2.imread(path, cv2.IMREAD_COLOR)
    if raw is None:
        raise ValueError(f"Failed to decode image: {path}")
    rgb = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    new_h, new_w = compute_new_image_size(h, w, side, target_size)

    img_t = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).float() / 255.0
    if (new_h, new_w) != (h, w):
        img_t = F.interpolate(
            img_t.unsqueeze(0),
            size=(new_h, new_w),
            mode="bilinear",
            align_corners=False,
            antialias=True,
        ).squeeze(0).clamp(0.0, 1.0)

    scale_mat = np.diag([new_w / float(w), new_h / float(h), 1.0]).astype(np.float64)
    rgb_uint8 = (img_t.permute(1, 2, 0).numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
    return img_t, scale_mat, rgb_uint8


def _import_qvn_loader():
    """Import QVN's load_qvn_ripe_checkpoint cleanly without colliding with root `src`."""
    qvn_root = ROOT_DIR / "QVN-RIPE_EndToEnd_Quantum_RL"
    qvn_src = qvn_root / "src"
    pkg_name = "_qvn_isolated_src"
    if f"{pkg_name}.feature.qvn_ripe_model" not in sys.modules:
        pkg_spec = importlib.util.spec_from_file_location(
            pkg_name,
            str(qvn_src / "__init__.py"),
            submodule_search_locations=[str(qvn_src)],
        )
        pkg_mod = importlib.util.module_from_spec(pkg_spec)
        sys.modules[pkg_name] = pkg_mod
        pkg_spec.loader.exec_module(pkg_mod)

        feat_spec = importlib.util.spec_from_file_location(
            f"{pkg_name}.feature",
            str(qvn_src / "feature" / "__init__.py"),
            submodule_search_locations=[str(qvn_src / "feature")],
        )
        feat_mod = importlib.util.module_from_spec(feat_spec)
        sys.modules[f"{pkg_name}.feature"] = feat_mod
        feat_spec.loader.exec_module(feat_mod)

        for sub in ("fast_quantum_ops", "quantum_spectral_layer", "qvn_ripe_model"):
            sub_spec = importlib.util.spec_from_file_location(
                f"{pkg_name}.feature.{sub}",
                str(qvn_src / "feature" / f"{sub}.py"),
            )
            sub_mod = importlib.util.module_from_spec(sub_spec)
            sys.modules[f"{pkg_name}.feature.{sub}"] = sub_mod
            sub_spec.loader.exec_module(sub_mod)

    return sys.modules[f"{pkg_name}.feature.qvn_ripe_model"].load_qvn_ripe_checkpoint


class FeatureExtractorWrapper:
    """Unified inference wrapper for RIPE, QSED-Fusion-RIPE, and QVN-RIPE."""

    def __init__(
        self,
        model_name: str,
        checkpoint_path: str,
        config_path: Optional[str],
        device: torch.device,
        ripe_threshold: float = 1.0,
    ):
        self.model_name = model_name
        self.checkpoint_path = checkpoint_path
        self.device = device
        self.ripe_threshold = ripe_threshold
        self.resolved_model_cfg: Dict[str, Any] = {}

        if not os.path.isfile(checkpoint_path):
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

        if model_name == "qsed":
            cfg_file = config_path or str(ROOT_DIR / "configs" / "qsed_fusion_default.yaml")
            with open(cfg_file, encoding="utf-8") as fp:
                cfg = yaml.safe_load(fp)
            self.model = load_qsed_fusion_checkpoint(checkpoint_path, cfg, device)
            self.resolved_model_cfg = {"config_path": cfg_file, "supervision": getattr(self.model, "supervision", "—")}
        elif model_name == "qvn":
            cfg_file = config_path or str(ROOT_DIR / "QVN-RIPE_EndToEnd_Quantum_RL" / "configs" / "qvn_ripe_default.yaml")
            with open(cfg_file, encoding="utf-8") as fp:
                cfg = yaml.safe_load(fp)
            load_qvn_fn = _import_qvn_loader()
            self.model = load_qvn_fn(checkpoint_path, cfg, device)
            self.resolved_model_cfg = {"config_path": cfg_file, "supervision": getattr(self.model, "supervision", "—")}
        elif model_name == "ripe":
            ripe_repo = ROOT_DIR / "thirdparty" / "RIPE"
            if not ripe_repo.is_dir():
                raise FileNotFoundError(f"thirdparty/RIPE repository not found at {ripe_repo}")
            if str(ripe_repo) not in sys.path:
                sys.path.insert(0, str(ripe_repo))
            from ripe.model_zoo.vgg_hyper import vgg_hyper

            self.model = vgg_hyper(model_path=Path(checkpoint_path)).to(device).eval()
            self.ripe_normalizer = T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            self.resolved_model_cfg = {"backbone": "vgg19_hypercolumn", "threshold": ripe_threshold}
        else:
            raise ValueError(f"Unsupported model: {model_name!r}")

    @torch.inference_mode()
    def extract(self, img_t: torch.Tensor, top_k: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self.model_name in ("qsed", "qvn"):
            img_np = img_t.permute(1, 2, 0).contiguous().numpy()
            return self.model.detect_and_compute(img_np, top_k=top_k)

        im_norm = self.ripe_normalizer(img_t.to(self.device)).unsqueeze(0)
        try:
            kpts, descs, scores = self.model.detectAndCompute(
                im_norm, threshold=self.ripe_threshold, top_k=top_k
            )
        except RuntimeError as exc:
            if "No keypoints detected" in str(exc):
                return (
                    np.zeros((0, 2), dtype=np.float32),
                    np.zeros((0, 256), dtype=np.float32),
                    np.zeros((0,), dtype=np.float32),
                )
            raise
        return (
            kpts.detach().cpu().numpy().astype(np.float32),
            descs.detach().cpu().numpy().astype(np.float32),
            scores.detach().cpu().numpy().astype(np.float32),
        )


def estimate_homography_poselib(pts1: np.ndarray, pts2: np.ndarray, thresh: float) -> Tuple[Optional[np.ndarray], int]:
    import poselib

    if len(pts1) < 4:
        return None, 0
    H_est, info = poselib.estimate_homography(
        pts1.astype(np.float64), pts2.astype(np.float64), {"max_reproj_error": float(thresh)}
    )
    inl = int(np.count_nonzero(info["inliers"])) if info and "inliers" in info else 0
    if H_est is None or H_est.shape != (3, 3) or inl < 4:
        return None, inl
    return H_est, inl


def refine_homography_ecc(
    H: Optional[np.ndarray],
    ref_rgb: np.ndarray,
    tgt_rgb: np.ndarray,
    pts_ref: np.ndarray,
    pts_target: np.ndarray,
    ransac_thresh: float,
) -> Tuple[Optional[np.ndarray], bool]:
    if H is None or not np.isfinite(H).all():
        return H, False
    uv = cv2.perspectiveTransform(pts_ref[:, None, :], H)[:, 0]
    initial_error = np.linalg.norm(uv - pts_target, axis=1)
    support = initial_error <= max(2.0, ransac_thresh)
    if np.count_nonzero(support) < 16:
        return H, False

    h, w = ref_rgb.shape[:2]
    gray_ref = cv2.cvtColor(ref_rgb, cv2.COLOR_RGB2GRAY)
    gray_target = cv2.cvtColor(tgt_rgb, cv2.COLOR_RGB2GRAY)
    flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
    warped = cv2.warpPerspective(gray_target, H, (w, h), flags=flags)
    overlap = cv2.warpPerspective(np.full_like(gray_target, 255), H, (w, h), flags=flags)
    overlap = cv2.erode((overlap == 255).astype(np.uint8), np.ones((11, 11), dtype=np.uint8))
    if np.count_nonzero(overlap) < 0.2 * h * w:
        return H, False

    try:
        before = cv2.computeECC(gray_ref, warped, overlap)
        _, correction = cv2.findTransformECC(
            gray_ref,
            warped,
            np.eye(3, dtype=np.float32),
            cv2.MOTION_HOMOGRAPHY,
            (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 1e-5),
            overlap,
            5,
        )
    except cv2.error:
        return H, False
    if not np.isfinite(correction).all():
        return H, False
    refined = H @ correction
    displacement = compute_corner_error(H, refined, (h, w))
    updated_points = cv2.perspectiveTransform(pts_ref[support, None, :], refined)[:, 0]
    updated_error = np.linalg.norm(updated_points - pts_target[support], axis=1)
    if displacement > 8.0 or np.median(updated_error) > np.median(initial_error[support]) + 0.75:
        return H, False
    updated_warp = cv2.warpPerspective(gray_target, refined, (w, h), flags=flags)
    if not cv2.computeECC(gray_ref, updated_warp, overlap) > before:
        return H, False
    return refined, True


def estimate_pose_poselib(
    pts1: np.ndarray,
    pts2: np.ndarray,
    K1: np.ndarray,
    K2: np.ndarray,
    shape1: Tuple[int, ...],
    shape2: Tuple[int, ...],
    thresh: float,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], int]:
    import poselib

    if len(pts1) < 5:
        return None, None, 0

    def camera(K: np.ndarray, shape: Tuple[int, ...]) -> Dict[str, Any]:
        return {
            "model": "PINHOLE",
            "width": int(shape[1]),
            "height": int(shape[0]),
            "params": [float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])],
        }

    pose, info = poselib.estimate_relative_pose(
        pts1.astype(np.float64),
        pts2.astype(np.float64),
        camera(K1, shape1),
        camera(K2, shape2),
        {"max_epipolar_error": float(thresh)},
    )
    inl = int(np.count_nonzero(info["inliers"])) if info and "inliers" in info else 0
    if pose is None or inl < 5:
        return None, None, inl
    return pose.R, pose.t, inl


def compute_pose_error_deg(R_gt: np.ndarray, t_gt: np.ndarray, R_est: np.ndarray, t_est: np.ndarray) -> float:
    e_R = float(np.degrees(np.arccos(np.clip((np.trace(R_gt.T @ R_est) - 1.0) / 2.0, -1.0, 1.0))))
    n1, n2 = np.linalg.norm(t_gt), np.linalg.norm(t_est)
    e_t = 180.0 if (n1 < 1e-8 or n2 < 1e-8) else float(
        np.degrees(np.arccos(np.clip(abs(float(np.dot(t_gt.ravel(), t_est.ravel()))) / (n1 * n2), -1.0, 1.0)))
    )
    return max(e_R, e_t)


def refine_matches_ecc(
    gray0: np.ndarray, gray1: np.ndarray, pts0: np.ndarray, pts1: np.ndarray
) -> Tuple[np.ndarray, int]:
    radius, max_shift = 8, 1.5
    patch_size = (2 * radius + 1, 2 * radius + 1)
    margin = radius + 3
    size0, size1 = np.asarray(gray0.shape[::-1]), np.asarray(gray1.shape[::-1])
    valid0 = np.all((pts0 >= margin) & (pts0 < size0 - margin), axis=1)
    valid1 = np.all((pts1 >= margin) & (pts1 < size1 - margin), axis=1)
    criteria = cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 12, 1e-4
    updated = pts1.copy()
    accepted = 0
    for i in np.flatnonzero(valid0 & valid1):
        ref = cv2.getRectSubPix(gray0, patch_size, tuple(pts0[i]))
        target = cv2.getRectSubPix(gray1, patch_size, tuple(pts1[i]))
        if ref.std() < 4.0 or target.std() < 4.0:
            continue
        try:
            _, warp = cv2.findTransformECC(
                ref, target, np.eye(2, 3, dtype=np.float32), cv2.MOTION_TRANSLATION, criteria, None, 3
            )
            shift = warp[:, 2]
            if not np.isfinite(shift).all() or not (0.05 <= np.linalg.norm(shift) <= max_shift):
                continue
            candidate = pts1[i] + shift
            patch = cv2.getRectSubPix(gray1, patch_size, tuple(candidate))
            corr = cv2.computeECC(ref, patch)
            if corr >= 0.7 and corr > cv2.computeECC(ref, target) + 0.005:
                updated[i] = candidate
                accepted += 1
        except cv2.error:
            continue
    return updated, accepted


def load_megadepth_pairs(dataset_dir: str, indices_dir: str):
    root = Path(dataset_dir)
    if (root / "views.txt").is_file() and (root / "pairs.txt").is_file():
        views = {}
        for line in (root / "views.txt").read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            name, *fields = line.split()
            pose = np.eye(4, dtype=np.float64)
            pose[:3, :3] = np.asarray(fields[:9], dtype=np.float64).reshape(3, 3)
            pose[:3, 3] = np.asarray(fields[9:12], dtype=np.float64)
            camera_model, *params = fields[12:]
            if camera_model == "PINHOLE":
                fx, fy, cx, cy = map(float, params[2:])
            elif camera_model == "SIMPLE_PINHOLE":
                fx, cx, cy = map(float, params[2:])
                fy = fx
            else:
                raise ValueError(f"Unsupported MegaDepth camera model {camera_model!r} for {name}")
            intrinsics = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)
            views[name] = intrinsics, pose
        pairs = []
        for line in (root / "pairs.txt").read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            first, second = line.split()
            camera0, pose0 = views[first]
            camera1, pose1 = views[second]
            pairs.append((f"images/{first}", f"images/{second}", camera0, camera1, pose0, pose1))
        return pairs, "Glue Factory", 0.5

    indices_path = Path(indices_dir)
    list_path = indices_path / "megadepth_test_1500.txt"
    if not list_path.is_file():
        raise FileNotFoundError(f"MegaDepth index file not found: {list_path}")
    names = [line.strip() for line in list_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    pairs = []
    for name in names:
        npz_path = indices_path / (name if name.endswith(".npz") else f"{name}.npz")
        if not npz_path.is_file():
            raise FileNotFoundError(f"Missing MegaDepth index file: {npz_path}")
        loaded = np.load(npz_path, allow_pickle=True)
        with (nullcontext(loaded) if isinstance(loaded, dict) else loaded) as data:
            paths, intrinsics, poses = data["image_paths"], data["intrinsics"], data["poses"]
            for info in data["pair_infos"]:
                first, second = info[0]
                pairs.append((paths[first], paths[second], intrinsics[first], intrinsics[second], poses[first], poses[second]))
    return pairs, "LoFTR indices", 0.0


def find_oxford_img(folder: str, idx: int) -> str:
    for ext in ("ppm", "pgm", "png", "jpg"):
        p = os.path.join(folder, f"img{idx}.{ext}")
        if os.path.isfile(p):
            return p
    raise FileNotFoundError(f"img{idx} not found in {folder}")


def run_benchmark(args: argparse.Namespace) -> Dict[str, Any]:
    import poselib  # noqa: F401 - fail immediately if missing

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = args.dataset
    top_k = args.top_k if args.top_k is not None else (2048 if dataset == "megadepth" else 1024)
    if args.long_side is not None:
        resize_side, resize_target = "long", int(args.long_side)
    elif dataset == "megadepth":
        resize_side, resize_target = "long", 1200
    else:
        resize_side, resize_target = "short", 480

    default_dirs = {
        "hpatches": str(ROOT_DIR / "data" / "hpatches-sequences-release"),
        "megadepth": str(ROOT_DIR / "data" / "megadepth1500"),
        "oxford": str(ROOT_DIR / "data" / "oxford-affine"),
    }
    dataset_dir = args.dataset_dir or default_dirs[dataset]
    if not os.path.isdir(dataset_dir):
        raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")

    output_dir = args.output_dir or str(
        ROOT_DIR / "outputs" / "unified_benchmark" / f"{args.model}_{dataset}_{args.refinement}_{resize_side}{resize_target}"
    )
    os.makedirs(output_dir, exist_ok=True)

    extractor = FeatureExtractorWrapper(
        args.model, args.checkpoint, args.config, device, ripe_threshold=args.ripe_threshold
    )
    ckpt_sha256 = sha256_file(Path(args.checkpoint))

    # Build canonical pair list + verify all files exist up front
    pair_items: List[Dict[str, Any]] = []
    if dataset == "hpatches":
        sequences = get_hpatches_sequences(dataset_dir)
        if args.split == "glue-factory":
            sequences = [s for s in sequences if s["name"] not in GLUE_FACTORY_EXCLUSIONS]
            if len(sequences) != 108:
                raise ValueError(f"Expected 108 sequences for glue-factory split, found {len(sequences)}")
        for seq in sequences:
            seq_pairs = get_sequence_pairs(seq["path"])
            if len(seq_pairs) != 5:
                raise ValueError(f"Expected 5 pairs in {seq['path']}, found {len(seq_pairs)}")
            for sp in seq_pairs:
                for req_k in ("ref_path", "tgt_path", "H_path"):
                    if not os.path.isfile(sp[req_k]):
                        raise FileNotFoundError(f"Missing HPatches file: {sp[req_k]}")
                pair_items.append({
                    "seq": seq["name"],
                    "type": seq["type"],
                    "pair_id": f"{seq['name']}/{sp['pair_name']}",
                    "img0": sp["ref_path"],
                    "img1": sp["tgt_path"],
                    "H_path": sp["H_path"],
                })
        layout = f"HPatches ({args.split})"
        pixel_offset = 0.0
    elif dataset == "oxford":
        for seq_name, challenge in OXFORD_SEQUENCES.items():
            folder = os.path.join(dataset_dir, seq_name)
            if not os.path.isdir(folder):
                raise FileNotFoundError(f"Missing Oxford sequence directory: {folder}")
            p1 = find_oxford_img(folder, 1)
            for idx in range(2, 7):
                pk = find_oxford_img(folder, idx)
                h_path = os.path.join(folder, f"H1to{idx}p")
                if not os.path.isfile(h_path):
                    raise FileNotFoundError(f"Missing Oxford homography: {h_path}")
                pair_items.append({
                    "seq": seq_name,
                    "type": challenge,
                    "pair_id": f"{seq_name}/1-{idx}",
                    "img0": p1,
                    "img1": pk,
                    "H_path": h_path,
                })
        layout = "Oxford Affine (8 sequences)"
        pixel_offset = 0.0
    else:
        raw_pairs, layout, pixel_offset = load_megadepth_pairs(dataset_dir, args.indices_dir)
        for p0, p1, K0, K1, T0, T1 in raw_pairs:
            full0 = os.path.join(dataset_dir, str(p0))
            full1 = os.path.join(dataset_dir, str(p1))
            if not os.path.isfile(full0):
                raise FileNotFoundError(f"Missing MegaDepth image: {full0}")
            if not os.path.isfile(full1):
                raise FileNotFoundError(f"Missing MegaDepth image: {full1}")
            pair_items.append({
                "seq": "megadepth1500",
                "type": "relative_pose",
                "pair_id": f"{p0}::{p1}",
                "img0": full0,
                "img1": full1,
                "rel0": str(p0),
                "rel1": str(p1),
                "K0": K0,
                "K1": K1,
                "T0": T0,
                "T1": T1,
            })

    if args.num_pairs is not None:
        if args.num_pairs <= 0 or args.num_pairs > len(pair_items):
            raise ValueError(f"Invalid --num_pairs={args.num_pairs} for {len(pair_items)} available pairs")
        pair_items = pair_items[: args.num_pairs]

    pair_list_sha256 = sha256_strings([p["pair_id"] for p in pair_items])

    # Feature cache keyed by absolute image path (keeps only CPU arrays; frees GPU memory immediately)
    feat_cache: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, Tuple[int, int], Optional[np.ndarray]]] = {}
    extract_latencies: List[float] = []
    match_pose_ecc_latencies: List[float] = []
    wall_start = time.perf_counter()

    def get_features(img_path: str):
        if img_path in feat_cache:
            return feat_cache[img_path]
        img_t, scale_mat, rgb_uint8 = load_and_preprocess_image(img_path, resize_side, resize_target)
        sync_device(device)
        t0 = time.perf_counter()
        kpts, descs, _ = extractor.extract(img_t, top_k=top_k)
        sync_device(device)
        extract_latencies.append(time.perf_counter() - t0)
        if device.type == "cuda" and torch.cuda.memory_reserved(device) > 512 * 1024 * 1024:
            torch.cuda.empty_cache()
        extra_img = rgb_uint8 if args.refinement == "ecc" else None
        if dataset == "megadepth" and extra_img is not None:
            extra_img = cv2.cvtColor(extra_img, cv2.COLOR_RGB2GRAY)
        entry = (kpts, descs, scale_mat, (img_t.shape[1], img_t.shape[2]), extra_img)
        feat_cache[img_path] = entry
        return entry

    csv_rows: List[List[Any]] = []
    errors_all: List[float] = []
    errors_by_type: Dict[str, List[float]] = {}
    num_ecc_accepted = 0
    pose_workers = min(6, os.cpu_count() or 1)
    if pose_workers > 1:
        cv2.setNumThreads(1)

    def solve_pair_geometry(item, k0_len, k1_len, pts0, pts1, s0, s1, shape0, shape1, extra0, extra1, num_matches, mnn_lat):
        t_pose0 = time.perf_counter()
        ecc_accepted = 0
        num_inliers = 0
        if dataset in ("hpatches", "oxford"):
            H_gt = s1 @ load_homography(item["H_path"]) @ np.linalg.inv(s0)
            if k0_len < 4 or k1_len < 4 or num_matches < 4:
                err = float("inf")
            else:
                H_est, num_inliers = estimate_homography_poselib(pts0, pts1, args.ransac_thresh)
                if args.refinement == "ecc" and H_est is not None:
                    H_new, accepted = refine_homography_ecc(H_est, extra0, extra1, pts0, pts1, args.ransac_thresh)
                    if accepted:
                        H_est = H_new
                        ecc_accepted = 1
                err = compute_corner_error(H_gt, H_est, shape0) if H_est is not None else float("inf")
        else:
            K0_s = s0 @ item["K0"].astype(np.float64)
            K1_s = s1 @ item["K1"].astype(np.float64)
            T_rel = item["T1"] @ np.linalg.inv(item["T0"])
            if k0_len < 5 or k1_len < 5 or num_matches < 5:
                err = 180.0
            else:
                if args.refinement == "ecc" and num_matches > 0:
                    refined_pts1, acc_cnt = refine_matches_ecc(extra0, extra1, pts0, pts1)
                    ecc_accepted = acc_cnt
                    if acc_cnt > 0:
                        pts1 = refined_pts1
                R_est, t_est, num_inliers = estimate_pose_poselib(
                    pts0 + pixel_offset, pts1 + pixel_offset, K0_s, K1_s, shape0, shape1, args.ransac_thresh
                )
                err = 180.0 if R_est is None else compute_pose_error_deg(T_rel[:3, :3], T_rel[:3, 3], R_est, t_est)
        pair_lat = mnn_lat + (time.perf_counter() - t_pose0)
        return item, k0_len, k1_len, num_matches, num_inliers, ecc_accepted, err, pair_lat

    def record_result(res):
        nonlocal num_ecc_accepted
        item, k0_len, k1_len, num_matches, num_inliers, ecc_accepted, err, pair_lat = res
        if ecc_accepted > 0:
            num_ecc_accepted += 1
        match_pose_ecc_latencies.append(pair_lat)
        errors_all.append(err)
        errors_by_type.setdefault(item["type"], []).append(err)
        if dataset == "oxford":
            errors_by_type.setdefault(f"seq:{item['seq']}", []).append(err)
        csv_rows.append([
            item["seq"],
            item["type"],
            item["pair_id"],
            k0_len,
            k1_len,
            num_matches,
            num_inliers,
            ecc_accepted,
            err,
            f"{pair_lat:.6f}",
        ])

    pending = deque()
    desc_bar = f"{args.model.upper()} | {dataset} | {args.refinement} | {resize_side}={resize_target}"
    with ThreadPoolExecutor(max_workers=pose_workers) as pool, tqdm(total=len(pair_items), desc=desc_bar) as progress:
        for item in pair_items:
            k0, d0, s0, shape0, extra0 = get_features(item["img0"])
            k1, d1, s1, shape1, extra1 = get_features(item["img1"])

            sync_device(device)
            t_mnn0 = time.perf_counter()
            min_k = 4 if dataset in ("hpatches", "oxford") else 5
            if len(k0) < min_k or len(k1) < min_k:
                num_matches = 0
                pts0 = np.zeros((0, 2), dtype=np.float32)
                pts1 = np.zeros((0, 2), dtype=np.float32)
            else:
                i0, i1 = mutual_nearest_neighbor_gpu(
                    torch.from_numpy(d0).to(device), torch.from_numpy(d1).to(device)
                )
                num_matches = int(i0.numel())
                pts0 = k0[i0.cpu().numpy()]
                pts1 = k1[i1.cpu().numpy()]
            sync_device(device)
            mnn_lat = time.perf_counter() - t_mnn0

            pending.append(pool.submit(
                solve_pair_geometry,
                item, len(k0), len(k1), pts0, pts1, s0, s1, shape0, shape1, extra0, extra1, num_matches, mnn_lat,
            ))
            if len(pending) >= 2 * pose_workers:
                record_result(pending.popleft().result())
                progress.update()
        while pending:
            record_result(pending.popleft().result())
            progress.update()

    total_wall_s = time.perf_counter() - wall_start

    if dataset in ("hpatches", "oxford"):
        metrics: Dict[str, Any] = {
            "all": compute_step_auc(errors_all, (1, 3, 5, 10), "px"),
            "num_pairs": len(errors_all),
            "num_ecc_accepted_pairs": num_ecc_accepted,
        }
        if dataset == "hpatches":
            metrics["illumination"] = compute_step_auc(errors_by_type.get("illumination", []), (1, 3, 5, 10), "px")
            metrics["viewpoint"] = compute_step_auc(errors_by_type.get("viewpoint", []), (1, 3, 5, 10), "px")
        else:
            metrics["per_sequence"] = {
                seq: compute_step_auc(errors_by_type.get(f"seq:{seq}", []), (1, 3, 5), "px")
                for seq in OXFORD_SEQUENCES
            }
    else:
        metrics = {
            **compute_step_auc(errors_all, (5, 10, 20), "deg"),
            "num_pairs": len(errors_all),
            "num_ecc_accepted_pairs": num_ecc_accepted,
        }

    latency_summary = {
        "num_unique_images": len(extract_latencies),
        "mean_feature_extraction_s_per_image": float(np.mean(extract_latencies)) if extract_latencies else 0.0,
        "median_feature_extraction_s_per_image": float(np.median(extract_latencies)) if extract_latencies else 0.0,
        "total_feature_extraction_s": float(np.sum(extract_latencies)),
        "num_pairs": len(match_pose_ecc_latencies),
        "mean_match_pose_ecc_s_per_pair": float(np.mean(match_pose_ecc_latencies)) if match_pose_ecc_latencies else 0.0,
        "median_match_pose_ecc_s_per_pair": float(np.median(match_pose_ecc_latencies)) if match_pose_ecc_latencies else 0.0,
        "total_match_pose_ecc_s": float(np.sum(match_pose_ecc_latencies)),
        "total_wall_s": float(total_wall_s),
    }

    resolved_config = {
        "model": args.model,
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "model_details": extractor.resolved_model_cfg,
        "dataset": dataset,
        "dataset_layout": layout,
        "dataset_dir": str(Path(dataset_dir).resolve()),
        "split": args.split if dataset == "hpatches" else "all",
        "refinement": args.refinement,
        "preprocessing": {
            "resize_side": resize_side,
            "resize_target": resize_target,
            "interpolation": "bilinear",
            "antialias": True,
        },
        "top_k": top_k,
        "matcher": "mutual_nearest_neighbor",
        "estimator": "poselib",
        "ransac_thresh_px": float(args.ransac_thresh),
        "pixel_offset": pixel_offset,
        "device": str(device),
    }

    payload = {
        "resolved_config": resolved_config,
        "checkpoint_sha256": ckpt_sha256,
        "pair_list_sha256": pair_list_sha256,
        "metrics": metrics,
        "latency": latency_summary,
    }

    json_path = Path(output_dir) / "results.json"
    csv_path = Path(output_dir) / "per_pair.csv"
    with open(json_path, "w", encoding="utf-8") as fp:
        json.dump(payload, fp, indent=2)
    with open(csv_path, "w", newline="", encoding="utf-8") as fp:
        writer = csv.writer(fp)
        err_col = "corner_error_px" if dataset in ("hpatches", "oxford") else "pose_error_deg"
        writer.writerow([
            "sequence", "type", "pair_id", "num_kpts0", "num_kpts1",
            "num_matches", "num_inliers", "ecc_accepted", err_col, "match_pose_ecc_latency_s",
        ])
        writer.writerows(csv_rows)

    print("=" * 80)
    print(f"Unified Benchmark: model={args.model} | dataset={dataset} ({layout}) | refinement={args.refinement}")
    print(f"Resize: {resize_side}={resize_target} (bilinear+antialias) | top_k={top_k} | PoseLib thresh={args.ransac_thresh}px")
    print(f"Checkpoint SHA-256: {ckpt_sha256}")
    print(f"Pair-List  SHA-256: {pair_list_sha256} ({len(pair_items)} pairs)")
    print(f"Extraction latency: {latency_summary['mean_feature_extraction_s_per_image']:.4f}s/img "
          f"(total {latency_summary['total_feature_extraction_s']:.2f}s over {latency_summary['num_unique_images']} imgs)")
    print(f"Match+PoseLib/ECC:  {latency_summary['mean_match_pose_ecc_s_per_pair']:.4f}s/pair "
          f"(total {latency_summary['total_match_pose_ecc_s']:.2f}s over {latency_summary['num_pairs']} pairs)")
    if dataset in ("hpatches", "oxford"):
        a = metrics["all"]
        print(f"All AUC@1/3/5px: {a['AUC@1px']:.2f} / {a['AUC@3px']:.2f} / {a['AUC@5px']:.2f}%")
        if dataset == "hpatches":
            il, vw = metrics["illumination"], metrics["viewpoint"]
            print(f"Illum@1/3/5px:   {il['AUC@1px']:.2f} / {il['AUC@3px']:.2f} / {il['AUC@5px']:.2f}%")
            print(f"View @1/3/5px:   {vw['AUC@1px']:.2f} / {vw['AUC@3px']:.2f} / {vw['AUC@5px']:.2f}%")
    else:
        print(f"Pose AUC@5/10/20deg: {metrics['AUC@5deg']:.2f} / {metrics['AUC@10deg']:.2f} / {metrics['AUC@20deg']:.2f}%")
    print(f"Saved JSON: {json_path}")
    print(f"Saved CSV:  {csv_path}")
    print("=" * 80)
    return payload


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Unified Benchmark Runner (RIPE / QSED / QVN)")
    p.add_argument("--model", choices=["ripe", "qsed", "qvn"], required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--dataset", choices=["hpatches", "megadepth", "oxford"], required=True)
    p.add_argument("--refinement", choices=["none", "ecc"], default="none")
    p.add_argument("--long_side", type=int, default=None)
    p.add_argument("--config", default=None)
    p.add_argument("--dataset_dir", default=None)
    p.add_argument("--indices_dir", default=str(ROOT_DIR / "indices" / "megadepth_indices"))
    p.add_argument("--split", choices=["glue-factory", "all"], default="glue-factory")
    p.add_argument("--top_k", type=int, default=None)
    p.add_argument("--ransac_thresh", type=float, default=0.5)
    p.add_argument("--num_pairs", type=int, default=None)
    p.add_argument("--ripe_threshold", type=float, default=1.0)
    p.add_argument("--output_dir", default=None)
    return p.parse_args()


if __name__ == "__main__":
    run_benchmark(parse_args())
