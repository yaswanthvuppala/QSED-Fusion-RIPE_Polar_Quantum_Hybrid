"""Oxford Affine Covariant Regions Benchmark Evaluation for QSED-Fusion-RIPE."""
import argparse, os, sys, tarfile, urllib.request, yaml, cv2, numpy as np, torch
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.feature.gated_fusion_model import load_qsed_fusion_checkpoint
from src.feature.hpatches_adapter import load_homography, compute_corner_error, compute_homography_auc
from src.losses.hybrid_epipolar_losses import mutual_nearest_neighbor_gpu
from scripts.eval_hpatches import estimate_homography_robust

OXFORD_SEQUENCES = {
    "graf": "Viewpoint (Planar)", "wall": "Viewpoint (Planar)",
    "boat": "Scale & Rotation", "bark": "Scale & Rotation",
    "bikes": "Image Blur", "trees": "Image Blur",
    "leuven": "Illumination Change", "ubc": "JPEG Compression",
}


def download_oxford(target_dir: str):
    os.makedirs(target_dir, exist_ok=True)
    import ssl
    ctx = ssl._create_unverified_context() if hasattr(ssl, "_create_unverified_context") else None
    for seq in OXFORD_SEQUENCES:
        folder = os.path.join(target_dir, seq)
        if os.path.isdir(folder) and any(f.startswith("img1.") for f in os.listdir(folder)):
            continue
        os.makedirs(folder, exist_ok=True)
        tar_path = os.path.join(target_dir, f"{seq}.tar.gz")
        try:
            url = f"https://thor.robots.ox.ac.uk/affine/{seq}.tar.gz"
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, context=ctx, timeout=30) as resp, open(tar_path, "wb") as out_f:
                out_f.write(resp.read())
            with tarfile.open(tar_path, "r:gz") as tar:
                tar.extractall(path=folder, filter="data") if sys.version_info >= (3, 12) else tar.extractall(path=folder)
            if os.path.isfile(tar_path):
                os.remove(tar_path)
        except Exception as e:
            print(f"[Warning] Failed to download Oxford sequence '{seq}': {e}", flush=True)


def find_img(folder: str, idx: int) -> str:
    for ext in ("ppm", "pgm", "png", "jpg"):
        p = os.path.join(folder, f"img{idx}.{ext}")
        if os.path.isfile(p):
            return p
    raise FileNotFoundError(f"img{idx} not found in {folder}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/qsed_fusion_default.yaml")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--dataset-dir", default="data/oxford-affine")
    p.add_argument("--download", action="store_true")
    p.add_argument("--top-k", type=int, default=1024)
    p.add_argument("--estimator", choices=("poselib", "opencv"), default="poselib")
    p.add_argument("--ransac-thresh", type=float, default=None)
    p.add_argument("--output-dir", default="outputs/oxford_qsed_fusion")
    args = p.parse_args()
    if args.estimator == "poselib":
        try:
            import poselib  # noqa: F401
        except ImportError:
            p.error("Install poselib or explicitly select --estimator opencv")
    if args.download:
        download_oxford(args.dataset_dir)
    if not os.path.isdir(args.dataset_dir):
        raise FileNotFoundError(f"Oxford Affine dataset directory not found: {args.dataset_dir}")
    for seq in OXFORD_SEQUENCES:
        folder = os.path.join(args.dataset_dir, seq)
        if not os.path.isdir(folder):
            raise FileNotFoundError(f"Missing Oxford sequence directory: {folder}")
        find_img(folder, 1)
        for idx in range(2, 7):
            find_img(folder, idx)
            h_path = os.path.join(folder, f"H1to{idx}p")
            if not os.path.isfile(h_path):
                raise FileNotFoundError(f"Missing Oxford homography file: {h_path}")

    with open(args.config) as fp:
        cfg = yaml.safe_load(fp)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_qsed_fusion_checkpoint(args.checkpoint, cfg, device)
    thresh = args.ransac_thresh if args.ransac_thresh is not None else (0.5 if args.estimator == "poselib" else 3.0)

    all_errs, lines = [], ["Sequence   | Challenge            | AUC@1px | AUC@3px | AUC@5px", "-" * 66]
    for seq, desc in OXFORD_SEQUENCES.items():
        folder = os.path.join(args.dataset_dir, seq)
        p1 = find_img(folder, 1)
        raw1 = cv2.imread(p1, cv2.IMREAD_COLOR)
        if raw1 is None:
            raise ValueError(f"Unreadable Oxford image: {p1}")
        img1 = cv2.cvtColor(raw1, cv2.COLOR_BGR2RGB)
        k1, d1, _ = model.detect_and_compute(img1, args.top_k)
        d1_t = torch.from_numpy(d1).to(device)
        seq_errs = []
        for idx in range(2, 7):
            pk = find_img(folder, idx)
            rawk = cv2.imread(pk, cv2.IMREAD_COLOR)
            if rawk is None:
                raise ValueError(f"Unreadable Oxford image: {pk}")
            img_k = cv2.cvtColor(rawk, cv2.COLOR_BGR2RGB)
            H_gt = load_homography(os.path.join(folder, f"H1to{idx}p"))
            kk, dk, _ = model.detect_and_compute(img_k, args.top_k)
            if len(k1) < 4 or len(kk) < 4:
                err = float("inf")
            else:
                i1, ik = mutual_nearest_neighbor_gpu(d1_t, torch.from_numpy(dk).to(device))
                H_est = estimate_homography_robust(k1[i1.cpu().numpy()], kk[ik.cpu().numpy()], thresh=thresh, estimator=args.estimator)
                err = compute_corner_error(H_gt, H_est, img1.shape[:2]) if H_est is not None else float("inf")
            seq_errs.append(err); all_errs.append(err)
        aucs = compute_homography_auc(seq_errs, [1, 3, 5])
        lines.append(f"{seq:<10} | {desc:<20} | {aucs['AUC@1px']:>6.2f}% | {aucs['AUC@3px']:>6.2f}% | {aucs['AUC@5px']:>6.2f}%")
    ov = compute_homography_auc(all_errs, [1, 3, 5])
    lines.append("=" * 66)
    lines.append(f"{'OVERALL':<10} | {'All 8 Sequences':<20} | {ov['AUC@1px']:>6.2f}% | {ov['AUC@3px']:>6.2f}% | {ov['AUC@5px']:>6.2f}%")
    out = "\n".join(lines); print(out)
    os.makedirs(args.output_dir, exist_ok=True)
    with open(os.path.join(args.output_dir, "oxford_results.txt"), "w", encoding="utf-8") as fp:
        fp.write(out + "\n")


if __name__ == "__main__":
    main()
