"""Automated Controlled Ablation Suite for QVN-RIPE."""
import argparse, copy, csv, os, sys, yaml, torch
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.feature.qvn_ripe_model import build_qvn_ripe_model
from scripts.eval_hpatches import evaluate_hpatches


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/qvn_ripe_default.yaml")
    p.add_argument("--dataset-dir", default="data/hpatches-sequences-release")
    p.add_argument("--ckpt-no-quantum", default=None)
    p.add_argument("--ckpt-scalar-only", default=None)
    p.add_argument("--ckpt-full", default=None)
    p.add_argument("--output-csv", default="outputs/qvn_ripe_ablation_table.csv")
    args = p.parse_args()
    with open(args.config) as fp:
        base_cfg = yaml.safe_load(fp)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    variants = [
        ("Variant 1: No Quantum (Semantic+SubPix+AdvRL)", {"use_quantum_branch": False, "scalar_entropy_only": False, "use_entropy_gate": False}, args.ckpt_no_quantum),
        ("Variant 2: Scalar VN Entropy Only", {"use_quantum_branch": True, "scalar_entropy_only": True, "use_entropy_gate": True}, args.ckpt_scalar_only),
        ("Variant 3: Full QVN-RIPE", {"use_quantum_branch": True, "scalar_entropy_only": False, "use_entropy_gate": True}, args.ckpt_full),
    ]
    rows = [
        ["Prev Baseline: QSED-24D (n=5,y=3)", "24", "22.10", "37.85", "43.18", "35.62", "9.04", "1.56"],
        ["Prev Baseline: QSED-120D Euclidean (n=11,y=3)", "120", "24.34", "47.37", "56.66", "-", "-", "6.76"],
        ["Paper Target: RIPE (Künzel et al. 2025)", "256", "37.93", "58.93", "69.20", "-", "-", "0.47"],
    ]
    for name, overrides, ckpt in variants:
        cfg = copy.deepcopy(base_cfg); cfg["model"].update(overrides)
        model = build_qvn_ripe_model(cfg).to(device)
        if ckpt and os.path.isfile(ckpt):
            model.load_state_dict(torch.load(ckpt, map_location=device)["model_state_dict"])
        res = evaluate_hpatches(model, args.dataset_dir, output_dir=f"outputs/ablation_{name[:9].replace(' ', '_')}", model_label=name)
        rows.append([name, "256", f"{res['all']['AUC@1px']:.2f}", f"{res['all']['AUC@3px']:.2f}", f"{res['all']['AUC@5px']:.2f}", f"{res['illumination']['AUC@1px']:.2f}", f"{res['viewpoint']['AUC@1px']:.2f}", f"{res['latency_s']:.4f}"])
    os.makedirs(os.path.dirname(args.output_csv) or ".", exist_ok=True)
    with open(args.output_csv, "w", newline="") as fp:
        w = csv.writer(fp); w.writerow(["Method", "Dim", "All_AUC@1px", "All_AUC@3px", "All_AUC@5px", "Illum_AUC@1px", "View_AUC@1px", "Latency_s"]); w.writerows(rows)


if __name__ == "__main__":
    main()
