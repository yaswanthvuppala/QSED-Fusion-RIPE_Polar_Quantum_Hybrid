"""Datasets for Stage-1 Homography Warmup and Stage-2 Weakly-Supervised Binary Pairs."""
from __future__ import annotations
import csv, glob, os
from typing import Dict, List, Optional, Tuple
import cv2
cv2.setNumThreads(0)
cv2.ocl.setUseOpenCL(False)
import numpy as np
import torch
from torch.utils.data import Dataset


def _resize_and_pad(image: np.ndarray, size: int) -> Tuple[np.ndarray, float]:
    h, w = image.shape[:2]
    scale = size / max(h, w)
    nh, nw = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
    resized = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((size, size, 3), dtype=np.uint8)
    canvas[:nh, :nw] = resized
    return canvas, scale


def _strong_photometric_and_night_aug(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    out = img.astype(np.float32) / 255.0
    if rng.random() < 0.7:
        out = np.power(np.clip(out, 1e-4, 1.0), float(rng.uniform(0.45, 2.4)))
    out = np.clip(out * rng.uniform(0.6, 1.4, size=(1, 1, 3)).astype(np.float32) + rng.uniform(-0.15, 0.15), 0.0, 1.0)
    if rng.random() < 0.25:
        out = np.clip(out * np.array([0.45, 0.50, 0.70], dtype=np.float32) + rng.normal(0.0, 0.03, size=out.shape).astype(np.float32), 0.0, 1.0)
    out_u8 = (out * 255.0).astype(np.uint8)
    if rng.random() < 0.35:
        k = int(rng.choice([3, 5]))
        out_u8 = cv2.GaussianBlur(out_u8, (k, k), float(rng.uniform(0.3, 1.8)))
    return out_u8


def _sample_homography(size: int, rng: np.random.Generator) -> Tuple[np.ndarray, float, float]:
    src = np.float32([[0, 0], [size - 1, 0], [size - 1, size - 1], [0, size - 1]])
    center = np.array([size / 2.0, size / 2.0], dtype=np.float32)
    angle = float(np.deg2rad(rng.uniform(-45.0, 45.0)))
    scale = float(rng.uniform(0.70, 1.35))
    rot = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]], dtype=np.float32)
    dst = (src - center) @ rot.T * scale + center
    dst += rng.uniform(-0.08 * size, 0.08 * size, size=(1, 2)).astype(np.float32)
    dst += rng.uniform(-0.08 * size, 0.08 * size, size=(4, 2)).astype(np.float32)
    return cv2.getPerspectiveTransform(src, dst.astype(np.float32)), angle, scale


class SyntheticHomographyPairDataset(Dataset):
    def __init__(self, image_dir: Optional[str] = None, image_size: int = 560, length: int = 2000, seed: int = 42, *, require_images: bool = False):
        self.image_size, self.length, self.seed = image_size, length, seed
        self.require_images = require_images
        self.epoch = 0
        self.paths: List[str] = []
        if image_dir and os.path.isdir(image_dir):
            for ext in ("**/*.jpg", "**/*.jpeg", "**/*.png", "**/*.ppm"):
                self.paths.extend(glob.glob(os.path.join(image_dir, ext), recursive=True))
            self.paths.sort()
        if require_images and not self.paths:
            raise ValueError(f"No training images found under {image_dir!r}")

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return max(len(self.paths), self.length) if self.paths else self.length

    def _make_procedural_scene(self, rng: np.random.Generator) -> np.ndarray:
        s = self.image_size
        img = rng.integers(30, 220, size=(s, s, 3), dtype=np.uint8)
        img = cv2.GaussianBlur(img, (5, 5), 1.5)
        for _ in range(35):
            pt1 = tuple(int(v) for v in rng.integers(0, s, size=2))
            pt2 = tuple(int(v) for v in rng.integers(0, s, size=2))
            color = tuple(int(v) for v in rng.integers(0, 255, size=3))
            if rng.random() < 0.5:
                cv2.rectangle(img, pt1, pt2, color, -1)
            else:
                cv2.circle(img, pt1, int(rng.integers(8, max(9, s // 6))), color, -1)
        return img

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        rng = np.random.default_rng([self.seed, self.epoch, idx])
        if self.paths:
            img = cv2.imread(self.paths[idx % len(self.paths)], cv2.IMREAD_COLOR)
            if img is None:
                if self.require_images:
                    raise ValueError(f"Unreadable training image: {self.paths[idx % len(self.paths)]}")
                img = self._make_procedural_scene(rng)
            else:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                h, w = img.shape[:2]
                side = min(h, w)
                y, x = int(rng.integers(h - side + 1)), int(rng.integers(w - side + 1))
                img = cv2.resize(img[y:y + side, x:x + side], (self.image_size, self.image_size), interpolation=cv2.INTER_AREA)
        else:
            img = self._make_procedural_scene(rng)
        H, angle, scale = _sample_homography(self.image_size, rng)
        img2 = cv2.warpPerspective(img, H, (self.image_size, self.image_size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        t1 = torch.from_numpy(_strong_photometric_and_night_aug(img, rng)).permute(2, 0, 1).float() / 255.0
        t2 = torch.from_numpy(_strong_photometric_and_night_aug(img2, rng)).permute(2, 0, 1).float() / 255.0
        return {
            "img1": t1, "img2": t2,
            "H_1to2": torch.from_numpy(H.astype(np.float32)),
            "delta_angle": torch.tensor(angle, dtype=torch.float32),
            "delta_scale": torch.tensor(scale, dtype=torch.float32),
            "label": torch.tensor(1.0, dtype=torch.float32),
        }


class BinaryPairDataset(Dataset):
    def __init__(self, pairs_csv: Optional[str] = None, root_dir: str = "", image_size: int = 560, neg_ratio: float = 0.25, length: int = 2000, seed: int = 42):
        self.root_dir, self.image_size, self.neg_ratio, self.length, self.seed = root_dir, image_size, neg_ratio, length, seed
        self.pairs: List[Tuple[str, str, float]] = []
        if pairs_csv:
            with open(pairs_csv, "r", encoding="utf-8-sig", newline="") as fp:
                reader = csv.DictReader(fp)
                if not {"img1_path", "img2_path", "label"}.issubset(reader.fieldnames or []):
                    raise ValueError("Pair CSV requires img1_path,img2_path,label")
                for row in reader:
                    p1 = os.path.join(root_dir, row["img1_path"]) if root_dir else row["img1_path"]
                    p2 = os.path.join(root_dir, row["img2_path"]) if root_dir else row["img2_path"]
                    label = float(row["label"])
                    if label not in (-1.0, 0.0, 1.0):
                        raise ValueError(f"Invalid pair label at CSV line {reader.line_num}: {label}")
                    if not os.path.isfile(p1) or not os.path.isfile(p2):
                        raise FileNotFoundError(f"Missing training image at CSV line {reader.line_num}: {p1!r}, {p2!r}")
                    self.pairs.append((p1, p2, 1.0 if label > 0 else -1.0))
            if not any(label > 0 for _, _, label in self.pairs):
                raise ValueError(f"Pair CSV has no same-scene examples: {pairs_csv}")
        self._fallback = SyntheticHomographyPairDataset(root_dir if (not self.pairs and os.path.isdir(root_dir)) else None, image_size, length, seed)

    def __len__(self) -> int:
        return len(self.pairs) if self.pairs else self.length

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        if self.pairs:
            p1, p2, lab = self.pairs[idx]
            i1, i2 = cv2.imread(p1, cv2.IMREAD_COLOR), cv2.imread(p2, cv2.IMREAD_COLOR)
            if i1 is None or i2 is None:
                raise ValueError(f"Unreadable training pair: {p1!r}, {p2!r}")
            i1 = _resize_and_pad(cv2.cvtColor(i1, cv2.COLOR_BGR2RGB), self.image_size)[0]
            i2 = _resize_and_pad(cv2.cvtColor(i2, cv2.COLOR_BGR2RGB), self.image_size)[0]
            return {"img1": torch.from_numpy(i1).permute(2, 0, 1).float() / 255.0, "img2": torch.from_numpy(i2).permute(2, 0, 1).float() / 255.0, "label": torch.tensor(lab, dtype=torch.float32)}
        rng = np.random.default_rng(self.seed + idx)
        if rng.random() < self.neg_ratio:
            return {"img1": self._fallback[idx]["img1"], "img2": self._fallback[(idx + 17) % len(self._fallback)]["img1"], "label": torch.tensor(-1.0, dtype=torch.float32)}
        s = self._fallback[idx]
        return {"img1": s["img1"], "img2": s["img2"], "label": torch.tensor(1.0, dtype=torch.float32)}
