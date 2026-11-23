"""Prepares data/train_pairs.csv and associated image pairs from the disjoint training pool."""
import csv, glob, os, sys, cv2, numpy as np
from tqdm import tqdm

def sample_homography(size: int, rng: np.random.Generator):
    src = np.float32([[0, 0], [size - 1, 0], [size - 1, size - 1], [0, size - 1]])
    center = np.array([size / 2.0, size / 2.0], dtype=np.float32)
    angle = float(np.deg2rad(rng.uniform(-35.0, 35.0)))
    scale = float(rng.uniform(0.75, 1.30))
    rot = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]], dtype=np.float32)
    dst = (src - center) @ rot.T * scale + center
    dst += rng.uniform(-0.06 * size, 0.06 * size, size=(1, 2)).astype(np.float32)
    dst += rng.uniform(-0.06 * size, 0.06 * size, size=(4, 2)).astype(np.float32)
    return cv2.getPerspectiveTransform(src, dst.astype(np.float32))

def photometric_aug(img: np.ndarray, rng: np.random.Generator):
    out = img.astype(np.float32) / 255.0
    if rng.random() < 0.7:
        out = np.power(np.clip(out, 1e-4, 1.0), float(rng.uniform(0.5, 2.0)))
    out = np.clip(out * rng.uniform(0.7, 1.3, size=(1, 1, 3)).astype(np.float32) + rng.uniform(-0.1, 0.1), 0.0, 1.0)
    out_u8 = (out * 255.0).astype(np.uint8)
    if rng.random() < 0.3:
        k = int(rng.choice([3, 5]))
        out_u8 = cv2.GaussianBlur(out_u8, (k, k), float(rng.uniform(0.3, 1.5)))
    return out_u8

def generate_pairs(input_dir="data/coco_val2017/val2017", output_dir="data/train_pairs", csv_path="data/train_pairs.csv", num_scenes=2000, seed=42):
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(os.path.dirname(csv_path) or ".", exist_ok=True)
    rng = np.random.default_rng(seed)

    raw_images = sorted(glob.glob(os.path.join(input_dir, "*.jpg")))
    if not raw_images:
        raise ValueError(f"No images found in {input_dir}")
    
    selected = raw_images[:num_scenes] if len(raw_images) >= num_scenes else raw_images
    print(f"Generating training pairs from {len(selected)} disjoint scene images...")

    pairs = []
    # For each scene image, create two overlapping views
    for i, path in enumerate(tqdm(selected, desc="Creating scene pairs")):
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None:
            continue
        h, w = img.shape[:2]
        s = min(h, w, 480)
        # Random square crop
        y = int(rng.integers(0, max(1, h - s + 1)))
        x = int(rng.integers(0, max(1, w - s + 1)))
        crop = img[y:y+s, x:x+s]
        crop = cv2.resize(crop, (480, 480), interpolation=cv2.INTER_AREA)

        # View 1: Photometric variation of crop
        v1 = photometric_aug(crop, rng)
        # View 2: Perspective warp + independent photometric variation
        H = sample_homography(480, rng)
        v2 = cv2.warpPerspective(crop, H, (480, 480), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        v2 = photometric_aug(v2, rng)

        fn1 = f"scene_{i:05d}_v1.jpg"
        fn2 = f"scene_{i:05d}_v2.jpg"
        p1_full = os.path.join(output_dir, fn1)
        p2_full = os.path.join(output_dir, fn2)
        cv2.imwrite(p1_full, v1, [cv2.IMWRITE_JPEG_QUALITY, 92])
        cv2.imwrite(p2_full, v2, [cv2.IMWRITE_JPEG_QUALITY, 92])

        # Paths relative to --root-dir data
        rel_p1 = os.path.join("train_pairs", fn1).replace("\\", "/")
        rel_p2 = os.path.join("train_pairs", fn2).replace("\\", "/")
        # Positive pair
        pairs.append((rel_p1, rel_p2, 1))

    # Add negative pairs (from different scenes)
    num_pos = len(pairs)
    num_neg = int(num_pos * 0.25)
    print(f"Adding {num_neg} negative cross-scene pairs...")
    for _ in range(num_neg):
        i1 = int(rng.integers(0, num_pos))
        i2 = int(rng.integers(0, num_pos))
        while i1 == i2:
            i2 = int(rng.integers(0, num_pos))
        p1 = pairs[i1][0]
        p2 = pairs[i2][1]
        pairs.append((p1, p2, -1))

    rng.shuffle(pairs)
    with open(csv_path, "w", newline="", encoding="utf-8") as fp:
        w = csv.writer(fp)
        w.writerow(["img1_path", "img2_path", "label"])
        for r in pairs:
            w.writerow(r)

    print(f"[OK] Wrote {len(pairs)} pairs ({num_pos} positive, {num_neg} negative) to {csv_path}")

if __name__ == "__main__":
    generate_pairs()
