"""HPatches Homography Evaluation for QVN-RIPE (Exact RIPE Table 2 Right Protocol)."""
import argparse, csv, os, sys, time, yaml, cv2, numpy as np, torch
from tqdm import tqdm
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.feature.qvn_ripe_model import load_qvn_ripe_checkpoint
from src.feature.hpatches_adapter import load_homography, scale_homography, compute_corner_error, compute_homography_auc, get_hpatches_sequences, get_sequence_pairs, format_ripe_comparison_table
from src.losses.qvn_losses import mutual_nearest_neighbor_gpu


def load_hpatches_rgb_short_side(path: str, short_side: int = 480):
    if not os.path.isfile(path):
        raise FileNotFoundError(f"HPatches image not found: {path}")
    raw = cv2.imread(path, cv2.IMREAD_COLOR)
    if raw is None:
        raise ValueError(f"Unreadable HPatches image: {path}")
    img = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)
    h, w = img.shape[:2]
    scale = short_side / min(h, w)
    if abs(scale - 1.0) > 1e-4:
        img = cv2.resize(img, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA)
    else:
        scale = 1.0
    return img, scale


def estimate_homography_robust(pts1: np.ndarray, pts2: np.ndarray, thresh: float = 0.5, estimator: str = "poselib"):
    if len(pts1) < 4:
        return None
    if estimator == "poselib":
        import poselib
        H_est, info = poselib.estimate_homography(
            pts1.astype(np.float64), pts2.astype(np.float64), {"max_reproj_error": float(thresh)}
        )
        if H_est is not None and H_est.shape == (3, 3) and np.count_nonzero(info["inliers"]) >= 4:
            return H_est
        return None
    if estimator == "opencv":
        H_est, _ = cv2.findHomography(pts1.astype(np.float32), pts2.astype(np.float32), getattr(cv2, "USAC_MAGSAC", cv2.RANSAC), thresh)
        return H_est
    raise ValueError(f"Unsupported estimator: {estimator!r}")


def evaluate_hpatches(model, dataset_dir: str, top_k: int = 1024, short_side: int = 480, ransac_thresh: float = 0.5, output_dir: str = "outputs/hpatches_qvn_ripe", model_label: str = "QVN-RIPE (Ours)", estimator: str = "poselib"):
    if estimator == "poselib":
        import poselib  # noqa: F401
    device = next(model.parameters()).device
    sequences = get_hpatches_sequences(dataset_dir)
    os.makedirs(output_dir, exist_ok=True)
    errors_all, errors_illum, errors_view, latencies, rows = [], [], [], [], []
    for seq in tqdm(sequences, desc=f"HPatches ({model_label})"):
        pairs = get_sequence_pairs(seq["path"])
        if len(pairs) != 5:
            raise ValueError(f"Expected 5 pairs in HPatches sequence {seq['path']}, found {len(pairs)}")
        ref_img, scale_ref = load_hpatches_rgb_short_side(pairs[0]["ref_path"], short_side)
        t0 = time.perf_counter()
        kpts_ref, desc_ref, _ = model.detect_and_compute(ref_img, top_k=top_k)
        latencies.append(time.perf_counter() - t0)
        desc_ref_t = torch.from_numpy(desc_ref).to(device)
        for pair in pairs:
            tgt_img, scale_tgt = load_hpatches_rgb_short_side(pair["tgt_path"], short_side)
            t0 = time.perf_counter()
            kpts_tgt, desc_tgt, _ = model.detect_and_compute(tgt_img, top_k=top_k)
            latencies.append(time.perf_counter() - t0)
            H_gt = scale_homography(load_homography(pair["H_path"]), scale_ref, scale_tgt)
            if len(kpts_ref) < 4 or len(kpts_tgt) < 4:
                err, num_m = float("inf"), 0
            else:
                i1, i2 = mutual_nearest_neighbor_gpu(desc_ref_t, torch.from_numpy(desc_tgt).to(device))
                num_m = int(i1.numel())
                H_est = estimate_homography_robust(kpts_ref[i1.cpu().numpy()], kpts_tgt[i2.cpu().numpy()], ransac_thresh, estimator=estimator)
                err = compute_corner_error(H_gt, H_est, ref_img.shape[:2]) if H_est is not None else float("inf")
            errors_all.append(err)
            (errors_illum if seq["type"] == "illumination" else errors_view).append(err)
            rows.append([seq["name"], seq["type"], pair["pair_name"], num_m, err])

    auc_all = compute_homography_auc(errors_all, [1, 3, 5, 10])
    auc_ill = compute_homography_auc(errors_illum, [1, 3, 5, 10])
    auc_vw = compute_homography_auc(errors_view, [1, 3, 5, 10])
    mean_lat = float(np.mean(latencies)) if latencies else 0.0
    table = format_ripe_comparison_table(auc_all["AUC@1px"], auc_all["AUC@3px"], auc_all["AUC@5px"], model_name=model_label, dim=256)
    print(f"\nLatency: {mean_lat:.4f}s | Illum@1/3/5: {auc_ill['AUC@1px']:.2f}/{auc_ill['AUC@3px']:.2f}/{auc_ill['AUC@5px']:.2f} | View@1/3/5: {auc_vw['AUC@1px']:.2f}/{auc_vw['AUC@3px']:.2f}/{auc_vw['AUC@5px']:.2f}")
    print(table)
    with open(os.path.join(output_dir, "hpatches_per_pair.csv"), "w", newline="") as fp:
        w = csv.writer(fp); w.writerow(["sequence", "type", "pair", "num_matches", "corner_error_px"]); w.writerows(rows)
    with open(os.path.join(output_dir, "hpatches_results.txt"), "w", encoding="utf-8") as fp:
        fp.write(f"Mean latency: {mean_lat:.4f}s\nIllumination: {auc_ill}\nViewpoint: {auc_vw}\nAll: {auc_all}\n\n{table}\n")
    return {"all": auc_all, "illumination": auc_ill, "viewpoint": auc_vw, "latency_s": mean_lat}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/qvn_ripe_default.yaml")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--dataset-dir", default="data/hpatches-sequences-release")
    p.add_argument("--top-k", type=int, default=1024)
    p.add_argument("--short-side", type=int, default=480)
    p.add_argument("--ransac-thresh", type=float, default=None)
    p.add_argument("--estimator", choices=("poselib", "opencv"), default="poselib")
    p.add_argument("--output-dir", default="outputs/hpatches_qvn_ripe")
    args = p.parse_args()
    if args.estimator == "poselib":
        try:
            import poselib
        except ImportError:
            p.error("Install poselib or explicitly select --estimator opencv")
    with open(args.config) as fp:
        cfg = yaml.safe_load(fp)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_qvn_ripe_checkpoint(args.checkpoint, cfg, device)
    thresh = args.ransac_thresh if args.ransac_thresh is not None else (0.5 if args.estimator == "poselib" else 3.0)
    evaluate_hpatches(model, args.dataset_dir, args.top_k, args.short_side, thresh, args.output_dir, estimator=args.estimator)


if __name__ == "__main__":
    main()
