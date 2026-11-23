"""MegaDepth-1500 relative pose evaluation for QSED-Fusion-RIPE."""
import argparse, os, sys, time, yaml, cv2, numpy as np, torch
from tqdm import tqdm
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.feature.gated_fusion_model import load_qsed_fusion_checkpoint
from src.losses.hybrid_epipolar_losses import mutual_nearest_neighbor_gpu

RIPE_MEGADEPTH = {
    "Eff. LoFTR (CVPR'24)": ("Dense", "D", 64.63, 78.03, 87.21),
    "RoMa (CVPR'24)": ("Dense", "D", 68.28, 80.53, 88.77),
    "SIFT (IJCV'04)": ("128", "—", 37.29, 50.61, 61.89),
    "SuperPoint (CVPRW'18)": ("256", "H", 49.50, 62.51, 72.12),
    "DISK (NeurIPS'20)": ("128", "P/D", 51.83, 64.49, 74.30),
    "ALIKED (TIM'23)": ("128", "P+H", 56.71, 69.86, 79.54),
    "DeDoDe-B (3DV'24)": ("256", "P", 55.02, 67.99, 77.31),
    "RIPE (Künzel et al. 2025)": ("256", "Pair", 55.11, 68.34, 78.03),
    "QSED-24D (Prev Baseline)": ("24", "Entr", 0.20, 0.77, 3.58),
}


def compute_pose_error_deg(R_gt, t_gt, R_est, t_est):
    e_R = float(np.degrees(np.arccos(np.clip((np.trace(R_gt.T @ R_est) - 1.0) / 2.0, -1.0, 1.0))))
    n1, n2 = np.linalg.norm(t_gt), np.linalg.norm(t_est)
    e_t = 180.0 if (n1 < 1e-8 or n2 < 1e-8) else float(np.degrees(np.arccos(np.clip(abs(float(np.dot(t_gt.ravel(), t_est.ravel()))) / (n1 * n2), -1.0, 1.0))))
    return max(e_R, e_t)


def compute_pose_auc(errors, thresholds=(5, 10, 20)):
    errs = np.sort(np.asarray(errors, dtype=np.float64))
    n = len(errs)
    if n == 0:
        return {f"AUC@{t}": 0.0 for t in thresholds}
    recalls = np.concatenate([[0.0], np.arange(1, n + 1, dtype=np.float64) / n])
    errs = np.concatenate([[0.0], errs])
    trapz_fn = getattr(np, "trapezoid", getattr(np, "trapz", None))
    out = {}
    for t in thresholds:
        m = errs <= t
        out[f"AUC@{t}"] = float(trapz_fn(np.concatenate([recalls[m], [recalls[m][-1]]]), np.concatenate([errs[m], [float(t)]])) / t * 100.0)
    return out


def estimate_relative_pose(pts1, pts2, K1, K2, thresh=0.5):
    if len(pts1) < 5:
        return None, None
    p1_n = cv2.undistortPoints(pts1.reshape(-1, 1, 2).astype(np.float64), K1, None).reshape(-1, 2)
    p2_n = cv2.undistortPoints(pts2.reshape(-1, 1, 2).astype(np.float64), K2, None).reshape(-1, 2)
    f_avg = 0.25 * (K1[0, 0] + K1[1, 1] + K2[0, 0] + K2[1, 1])
    E, mask = cv2.findEssentialMat(p1_n, p2_n, np.eye(3), method=cv2.RANSAC, prob=0.9999, threshold=thresh / max(f_avg, 1.0))
    if E is None or mask is None:
        return None, None
    _, R, t, _ = cv2.recoverPose(E[:3, :3], p1_n, p2_n, np.eye(3), mask=mask)
    return R, t.ravel()


def estimate_pose_poselib(pts1, pts2, K1, K2, shape1, shape2, thresh):
    import poselib

    if len(pts1) < 5:
        return None, None

    def camera(K, shape):
        return {"model": "PINHOLE", "width": shape[1], "height": shape[0],
                "params": [K[0, 0], K[1, 1], K[0, 2], K[1, 2]]}

    pose, info = poselib.estimate_relative_pose(
        pts1.astype(np.float64), pts2.astype(np.float64),
        camera(K1, shape1), camera(K2, shape2), {"max_epipolar_error": thresh},
    )
    if pose is None or np.count_nonzero(info["inliers"]) < 5:
        return None, None
    return pose.R, pose.t


def load_resized_long_side(path: str, long_side: int = 1200):
    raw = cv2.imread(path, cv2.IMREAD_COLOR)
    if raw is None:
        return None, None
    img = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)
    h, w = img.shape[:2]
    scale = long_side / max(h, w)
    if abs(scale - 1.0) > 1e-4:
        img = cv2.resize(img, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)
    return img, np.diag([img.shape[1] / w, img.shape[0] / h, 1.0])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/qsed_fusion_default.yaml")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--dataset-dir", default="data/megadepth_test_1500")
    p.add_argument("--indices-dir", default="indices/megadepth_indices")
    p.add_argument("--num-pairs", type=int, default=1500)
    p.add_argument("--top-k", type=int, default=2048)
    p.add_argument("--long-side", type=int, default=1200)
    p.add_argument("--ransac-thresh", type=float, default=0.5)
    p.add_argument("--estimator", choices=("poselib", "opencv"), default="poselib")
    p.add_argument("--output-dir", default="outputs/megadepth_qsed_fusion")
    args = p.parse_args()
    if not os.path.isdir(args.dataset_dir):
        p.error(f"MegaDepth image directory is missing: {args.dataset_dir}")
    if args.num_pairs <= 0:
        p.error("--num-pairs must be positive")
    if args.estimator == "poselib":
        try:
            import poselib
        except ImportError:
            p.error("Install poselib or explicitly select --estimator opencv for a local comparison")
    with open(args.config) as fp:
        cfg = yaml.safe_load(fp)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    list_txt = os.path.join(args.indices_dir, "megadepth_test_1500.txt")
    npz_names = []
    if os.path.isfile(list_txt):
        with open(list_txt) as fp:
            npz_names = [line.strip() for line in fp if line.strip()]
    elif os.path.isdir(args.indices_dir):
        npz_names = [f for f in os.listdir(args.indices_dir) if f.endswith(".npz")]

    pairs = []
    for name in npz_names:
        npz_p = os.path.join(args.indices_dir, name if name.endswith(".npz") else f"{name}.npz")
        with np.load(npz_p, allow_pickle=True) as data:
            paths, intrinsics, poses = data["image_paths"], data["intrinsics"], data["poses"]
            for info in data["pair_infos"]:
                i0, i1 = info[0]
                pairs.append((paths[i0], paths[i1], intrinsics[i0], intrinsics[i1], poses[i0], poses[i1]))

    if len(pairs) < args.num_pairs:
        p.error(f"Requested {args.num_pairs} MegaDepth pairs, found {len(pairs)} under {args.indices_dir}")
    pairs = pairs[:args.num_pairs]
    for name in {str(path) for pair in pairs for path in pair[:2]}:
        if not os.path.isfile(os.path.join(args.dataset_dir, name)):
            p.error(f"MegaDepth image listed in the index is missing: {name}")
    model = load_qsed_fusion_checkpoint(args.checkpoint, cfg, device)

    errors, latencies = [], []
    for p0, p1, K0, K1, T0, T1 in tqdm(pairs, desc="MegaDepth-1500"):
        img0, s0 = load_resized_long_side(os.path.join(args.dataset_dir, str(p0)), args.long_side)
        img1, s1 = load_resized_long_side(os.path.join(args.dataset_dir, str(p1)), args.long_side)
        if img0 is None or img1 is None:
            raise ValueError(f"Unreadable MegaDepth pair: {p0!r}, {p1!r}")
        t0 = time.perf_counter(); k0, d0, _ = model.detect_and_compute(img0, args.top_k); latencies.append(time.perf_counter() - t0)
        t0 = time.perf_counter(); k1, d1, _ = model.detect_and_compute(img1, args.top_k); latencies.append(time.perf_counter() - t0)
        K0_s, K1_s = s0 @ K0, s1 @ K1
        try:
            T_rel = T1 @ np.linalg.inv(T0)
        except Exception:
            errors.append(180.0)
            continue
        if len(k0) < 5 or len(k1) < 5:
            errors.append(180.0); continue
        i0, i1 = mutual_nearest_neighbor_gpu(torch.from_numpy(d0).to(device), torch.from_numpy(d1).to(device))
        pts0, pts1 = k0[i0.cpu().numpy()], k1[i1.cpu().numpy()]
        if args.estimator == "poselib":
            R_est, t_est = estimate_pose_poselib(pts0, pts1, K0_s, K1_s, img0.shape, img1.shape, args.ransac_thresh)
        else:
            R_est, t_est = estimate_relative_pose(pts0, pts1, K0_s, K1_s, args.ransac_thresh)
        errors.append(180.0 if R_est is None else compute_pose_error_deg(T_rel[:3, :3], T_rel[:3, 3], R_est, t_est))

    aucs = compute_pose_auc(errors)
    os.makedirs(args.output_dir, exist_ok=True)
    lines = ["=" * 78, "  MegaDepth-1500 Comparison (RIPE Table 2 Left vs QSED-Fusion-RIPE)", "=" * 78]
    lines.append(f"Pairs: {len(pairs)} | Top K: {args.top_k} | Long side: {args.long_side} | Estimator: {args.estimator} | RANSAC threshold: {args.ransac_thresh}px")
    for m, (dim, lab, a5, a10, a20) in RIPE_MEGADEPTH.items():
        lines.append(f"  {m:<27} | {dim:>5} | {lab:^5} | {a5:>6.2f}% | {a10:>6.2f}% | {a20:>6.2f}%")
    lines.append(f"  {'QSED-Fusion-RIPE (Ours)':<27} | {model.descriptor_dim:>5} | {model.supervision:^5} | {aucs['AUC@5']:>6.2f}% | {aucs['AUC@10']:>6.2f}% | {aucs['AUC@20']:>6.2f}%")
    report = "\n".join(lines)
    print(report)
    with open(os.path.join(args.output_dir, "megadepth_results.txt"), "w", encoding="utf-8") as fp:
        fp.write(report + "\n")


if __name__ == "__main__":
    main()
