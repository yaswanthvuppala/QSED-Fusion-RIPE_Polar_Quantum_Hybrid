"""HPatches homography evaluation for QSED-Fusion-RIPE."""
import argparse, csv, os, sys, time, yaml, cv2, numpy as np, torch
from tqdm import tqdm
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.feature.gated_fusion_model import load_qsed_fusion_checkpoint
from src.feature.hpatches_adapter import load_homography, scale_homography, compute_corner_error, compute_homography_auc, get_hpatches_sequences, get_sequence_pairs, format_ripe_comparison_table
from src.losses.hybrid_epipolar_losses import mutual_nearest_neighbor_gpu

GLUE_FACTORY_EXCLUSIONS = {
    "i_contruction", "i_crownnight", "i_dc", "i_pencils", "i_whitebuilding",
    "v_artisans", "v_astronautis", "v_talent",
}


def load_hpatches_rgb_short_side(path: str, short_side: int = 480):
    raw = cv2.imread(path, cv2.IMREAD_COLOR)
    if raw is None:
        return None, 1.0
    img = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)
    h, w = img.shape[:2]
    scale = short_side / min(h, w)
    if abs(scale - 1.0) > 1e-4:
        img = cv2.resize(img, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA)
    else:
        scale = 1.0
    return img, scale


def estimate_homography_robust(pts1: np.ndarray, pts2: np.ndarray, thresh: float = 3.0, estimator: str = "auto"):
    if len(pts1) < 4:
        return None
    if estimator != "opencv":
        try:
            import poselib
        except ImportError:
            if estimator == "poselib":
                raise
        else:
            H_est, info = poselib.estimate_homography(
                pts1.astype(np.float64), pts2.astype(np.float64), {"max_reproj_error": float(thresh)}
            )
            if H_est is not None and H_est.shape == (3, 3) and np.count_nonzero(info["inliers"]) >= 4:
                return H_est
            if estimator == "poselib":
                return None
    H_est, _ = cv2.findHomography(pts1.astype(np.float32), pts2.astype(np.float32), getattr(cv2, "USAC_MAGSAC", cv2.RANSAC), thresh)
    return H_est


def refine_homography_ecc(H, ref, target, pts_ref, pts_target, ransac_thresh):
    """Align the overlap photometrically, keeping the sparse estimate on failure."""
    if H is None or not np.isfinite(H).all():
        return H
    uv = cv2.perspectiveTransform(pts_ref[:, None, :], H)[:, 0]
    initial_error = np.linalg.norm(uv - pts_target, axis=1)
    support = initial_error <= max(2.0, ransac_thresh)
    if np.count_nonzero(support) < 16:
        return H

    h, w = ref.shape[:2]
    gray_ref = cv2.cvtColor(ref, cv2.COLOR_RGB2GRAY)
    gray_target = cv2.cvtColor(target, cv2.COLOR_RGB2GRAY)
    flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
    warped = cv2.warpPerspective(gray_target, H, (w, h), flags=flags)
    overlap = cv2.warpPerspective(np.full_like(gray_target, 255), H, (w, h), flags=flags)
    overlap = cv2.erode((overlap == 255).astype(np.uint8), np.ones((11, 11), dtype=np.uint8))
    if np.count_nonzero(overlap) < 0.2 * h * w:
        return H

    try:
        before = cv2.computeECC(gray_ref, warped, overlap)
        _, correction = cv2.findTransformECC(
            gray_ref, warped, np.eye(3, dtype=np.float32), cv2.MOTION_HOMOGRAPHY,
            (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 1e-5), overlap, 5,
        )
    except cv2.error:
        return H
    if not np.isfinite(correction).all():
        return H
    refined = H @ correction
    displacement = compute_corner_error(H, refined, (h, w))
    updated_points = cv2.perspectiveTransform(pts_ref[support, None, :], refined)[:, 0]
    updated_error = np.linalg.norm(updated_points - pts_target[support], axis=1)
    if displacement > 8.0 or np.median(updated_error) > np.median(initial_error[support]) + 0.75:
        return H
    updated_warp = cv2.warpPerspective(gray_target, refined, (w, h), flags=flags)
    if not cv2.computeECC(gray_ref, updated_warp, overlap) > before:
        return H
    return refined


def evaluate_hpatches(model, dataset_dir: str, top_k: int = 1024, short_side: int = 480, ransac_thresh: float = 3.0, output_dir: str = "outputs/hpatches_qsed_fusion", model_label: str = "QSED-Fusion-RIPE (Ours)", estimator: str = "auto", split: str = "all", refine_ecc: bool = False):
    device = next(model.parameters()).device
    sequences = get_hpatches_sequences(dataset_dir)
    if split == "glue-factory":
        sequences = [seq for seq in sequences if seq["name"] not in GLUE_FACTORY_EXCLUSIONS]
        if len(sequences) != 108:
            raise ValueError(f"Expected 108 sequences for the Glue Factory split, found {len(sequences)}")
    if not sequences:
        raise ValueError(f"No HPatches sequences found in {dataset_dir}")
    os.makedirs(output_dir, exist_ok=True)
    errors_all, errors_illum, errors_view, latencies, rows = [], [], [], [], []
    num_refined = 0
    for seq in tqdm(sequences, desc=f"HPatches ({model_label})"):
        pairs = get_sequence_pairs(seq["path"])
        if split == "glue-factory" and len(pairs) != 5:
            raise ValueError(f"Expected five HPatches pairs in {seq['path']}, found {len(pairs)}")
        if not pairs:
            continue
        ref_img, scale_ref = load_hpatches_rgb_short_side(pairs[0]["ref_path"], short_side)
        if ref_img is None:
            if split == "glue-factory":
                raise ValueError(f"Unreadable HPatches reference image: {pairs[0]['ref_path']}")
            continue
        t0 = time.perf_counter()
        kpts_ref, desc_ref, _ = model.detect_and_compute(ref_img, top_k=top_k)
        latencies.append(time.perf_counter() - t0)
        desc_ref_t = torch.from_numpy(desc_ref).to(device)
        for pair in pairs:
            tgt_img, scale_tgt = load_hpatches_rgb_short_side(pair["tgt_path"], short_side)
            if tgt_img is None:
                if split == "glue-factory":
                    raise ValueError(f"Unreadable HPatches target image: {pair['tgt_path']}")
                errors_all.append(float("inf"))
                (errors_illum if seq["type"] == "illumination" else errors_view).append(float("inf"))
                continue
            t0 = time.perf_counter()
            kpts_tgt, desc_tgt, _ = model.detect_and_compute(tgt_img, top_k=top_k)
            latencies.append(time.perf_counter() - t0)
            H_gt = scale_homography(load_homography(pair["H_path"]), scale_ref, scale_tgt)
            if len(kpts_ref) < 4 or len(kpts_tgt) < 4:
                err, num_m = float("inf"), 0
            else:
                i1, i2 = mutual_nearest_neighbor_gpu(desc_ref_t, torch.from_numpy(desc_tgt).to(device))
                num_m = int(i1.numel())
                pts_ref, pts_target = kpts_ref[i1.cpu().numpy()], kpts_tgt[i2.cpu().numpy()]
                H_est = estimate_homography_robust(pts_ref, pts_target, ransac_thresh, estimator)
                if refine_ecc and H_est is not None:
                    new_H = refine_homography_ecc(H_est, ref_img, tgt_img, pts_ref, pts_target, ransac_thresh)
                    num_refined += new_H is not H_est
                    H_est = new_H
                err = compute_corner_error(H_gt, H_est, ref_img.shape[:2]) if H_est is not None else float("inf")
            errors_all.append(err)
            (errors_illum if seq["type"] == "illumination" else errors_view).append(err)
            rows.append([seq["name"], seq["type"], pair["pair_name"], num_m, err])

    auc_all = compute_homography_auc(errors_all, [1, 3, 5, 10])
    auc_ill = compute_homography_auc(errors_illum, [1, 3, 5, 10])
    auc_vw = compute_homography_auc(errors_view, [1, 3, 5, 10])
    mean_lat = float(np.mean(latencies)) if latencies else 0.0
    if not errors_all:
        raise ValueError(f"No HPatches pairs evaluated in {dataset_dir}")
    table = format_ripe_comparison_table(auc_all["AUC@1px"], auc_all["AUC@3px"], auc_all["AUC@5px"], model_name=model_label, dim=model.descriptor_dim, supervision=getattr(model, "supervision", "—"))
    settings = f"Pairs: {len(errors_all)} | Split: {split} | Top K: {top_k} | Short side: {short_side} | Estimator: {estimator} | RANSAC threshold: {ransac_thresh}px | ECC refinements: {num_refined if refine_ecc else 'off'}"
    print(settings)
    print(f"\nLatency: {mean_lat:.4f}s | Illum@1/3/5: {auc_ill['AUC@1px']:.2f}/{auc_ill['AUC@3px']:.2f}/{auc_ill['AUC@5px']:.2f} | View@1/3/5: {auc_vw['AUC@1px']:.2f}/{auc_vw['AUC@3px']:.2f}/{auc_vw['AUC@5px']:.2f}")
    print(table)
    with open(os.path.join(output_dir, "hpatches_per_pair.csv"), "w", newline="") as fp:
        w = csv.writer(fp); w.writerow(["sequence", "type", "pair", "num_matches", "corner_error_px"]); w.writerows(rows)
    with open(os.path.join(output_dir, "hpatches_results.txt"), "w", encoding="utf-8") as fp:
        fp.write(f"{settings}\nMean feature extraction latency: {mean_lat:.4f}s\nIllumination: {auc_ill}\nViewpoint: {auc_vw}\nAll: {auc_all}\n\n{table}\n")
    return {"all": auc_all, "illumination": auc_ill, "viewpoint": auc_vw, "latency_s": mean_lat}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/qsed_fusion_default.yaml")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--dataset-dir", default="data/hpatches-sequences-release")
    p.add_argument("--top-k", type=int, default=1024)
    p.add_argument("--short-side", type=int, default=480)
    p.add_argument("--ransac-thresh", type=float, default=None)
    p.add_argument("--estimator", choices=("poselib", "opencv", "auto"), default="poselib")
    p.add_argument("--split", choices=("glue-factory", "all"), default=None)
    p.add_argument("--quantum-residual-weight", type=float, default=None, help="Override fusion strength for a frozen-checkpoint ablation")
    p.add_argument("--refine-ecc", action="store_true", help="Run a separate sparse-plus-photometric homography experiment")
    p.add_argument("--output-dir", default="outputs/hpatches_qsed_fusion")
    args = p.parse_args()
    with open(args.config) as fp:
        cfg = yaml.safe_load(fp)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.estimator == "poselib":
        try:
            import poselib
        except ImportError:
            p.error("Install poselib or explicitly select --estimator opencv for a local comparison")
    model = load_qsed_fusion_checkpoint(args.checkpoint, cfg, device, quantum_residual_weight=args.quantum_residual_weight)
    label = "QSED-Fusion-RIPE (Ours)"
    if args.quantum_residual_weight is not None:
        label = f"QSED residual={args.quantum_residual_weight:g}"
    if args.refine_ecc:
        label += " + ECC"
        cv2.setNumThreads(2)
    threshold = args.ransac_thresh if args.ransac_thresh is not None else (0.5 if args.estimator == "poselib" else 3.0)
    split = args.split or ("glue-factory" if args.estimator == "poselib" else "all")
    print(f"Loaded checkpoint: {args.checkpoint}", flush=True)
    evaluate_hpatches(model, args.dataset_dir, args.top_k, args.short_side, threshold, args.output_dir, label, args.estimator, split, args.refine_ecc)


if __name__ == "__main__":
    main()
