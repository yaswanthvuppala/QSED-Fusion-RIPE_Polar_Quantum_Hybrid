"""Visualizes QVN-RIPE keypoints and matches on Oxford Affine pairs."""
import os, sys, cv2, torch, numpy as np, matplotlib.pyplot as plt

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import yaml
from src.feature.qvn_ripe_model import build_qvn_ripe_model
from src.losses.qvn_losses import mutual_nearest_neighbor_gpu

def draw_matches(img1, kpts1, img2, kpts2, matches, title="QVN-RIPE Keypoint Matches"):
    h1, w1 = img1.shape[:2]
    h2, w2 = img2.shape[:2]
    canvas = np.zeros((max(h1, h2), w1 + w2, 3), dtype=np.uint8)
    canvas[:h1, :w1] = img1
    canvas[:h2, w1:w1 + w2] = img2

    plt.figure(figsize=(14, 7), dpi=150)
    plt.imshow(canvas)
    plt.axis("off")
    plt.title(title, fontsize=14, fontweight="bold", pad=12)

    # Plot sample of matches (up to 75 lines for clean rendering)
    if len(matches) > 0:
        sample_idx = np.random.choice(len(matches), size=min(75, len(matches)), replace=False)
        for idx in sample_idx:
            i1, i2 = matches[idx]
            x1, y1 = kpts1[i1]
            x2, y2 = kpts2[i2]
            plt.plot([x1, x2 + w1], [y1, y2], color="lime", alpha=0.6, linewidth=1.2)
            plt.scatter([x1], [y1], color="cyan", s=10, zorder=5)
            plt.scatter([x2 + w1], [y2], color="yellow", s=10, zorder=5)

    plt.tight_layout()

def main():
    with open("configs/qvn_ripe_default.yaml") as fp:
        cfg = yaml.safe_load(fp)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_qvn_ripe_model(cfg).to(device)
    ckpt_path = "checkpoints/qvn_ripe/qvn_ripe_final.pt"
    if os.path.exists(ckpt_path):
        model.load_state_dict(torch.load(ckpt_path, map_location=device)["model_state_dict"])
        print(f"Loaded {ckpt_path}")

    # Oxford leuven (Illumination Change)
    img1_path = "../data/oxford-affine/leuven/img1.ppm"
    img2_path = "../data/oxford-affine/leuven/img3.ppm"
    
    img1 = cv2.cvtColor(cv2.imread(img1_path), cv2.COLOR_BGR2RGB)
    img2 = cv2.cvtColor(cv2.imread(img2_path), cv2.COLOR_BGR2RGB)

    kpts1, desc1, _ = model.detect_and_compute(img1, top_k=1024)
    kpts2, desc2, _ = model.detect_and_compute(img2, top_k=1024)

    d1_t = torch.from_numpy(desc1).to(device)
    d2_t = torch.from_numpy(desc2).to(device)
    i1, i2 = mutual_nearest_neighbor_gpu(d1_t, d2_t)

    matches = list(zip(i1.cpu().numpy(), i2.cpu().numpy()))
    print(f"Detected {len(kpts1)} and {len(kpts2)} keypoints; found {len(matches)} MNN matches.")

    os.makedirs("outputs", exist_ok=True)
    draw_matches(img1, kpts1, img2, kpts2, matches, f"QVN-RIPE (Ours) - Oxford Leuven (Illumination Change) | {len(matches)} Mutual NN Matches")
    out_path = "outputs/qvn_ripe_visual_matches.png"
    plt.savefig(out_path, bbox_inches="tight", dpi=150)
    plt.close()
    print(f"Saved visualization to {out_path}")

if __name__ == "__main__":
    main()
