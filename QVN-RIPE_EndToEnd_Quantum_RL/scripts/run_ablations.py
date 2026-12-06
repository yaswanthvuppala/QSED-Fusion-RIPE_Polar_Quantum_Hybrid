"""Automated Controlled Ablation Suite for QVN-RIPE."""
import argparse, copy, csv, os, sys, yaml, torch
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.feature.qvn_ripe_model import load_qvn_ripe_checkpoint
from scripts.eval_hpatches import evaluate_hpatches


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/qvn_ripe_default.yaml")
    p.add_argument("--dataset-dir", default="data/hpatches-sequences-release")
    p.add_argument("--ckpt-no-quantum", default=None)
    p.add_argument("--ckpt-scalar-only", default=None)
    p.add_argument("--ckpt-full", default=None)
    p.add_argument("--estimator", choices=("poselib", "opencv"), default="poselib")
    p.add_argument("--output-csv", default="outputs/qvn_ripe_ablation_table.csv")
    args = p.parse_args()
    if not any([args.ckpt_no_quantum, args.ckpt_scalar_only, args.ckpt_full]):
        p.error("At least one explicit checkpoint path (--ckpt-no-quantum, --ckpt-scalar-only, or --ckpt-full) is required")
    if args.estimator == "poselib":
        try:
            import poselib
        except ImportError:
            p.error("Install poselib or explicitly select --estimator opencv")
    with open(args.config) as fp:
        base_cfg = yaml.safe_load(fp)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    variants = [
        ("Variant 1: No Quantum (Semantic+SubPix+AdvRL)", {"use_quantum_branch": False, "scalar_entropy_only": False, "use_entropy_gate": False}, args.ckpt_no_quantum),
        ("Variant 2: Scalar VN Entropy Only", {"use_quantum_branch": True, "scalar_entropy_only": True, "use_entropy_gate": True}, args.ckpt_scalar_only),
        ("Variant 3: Full QVN-RIPE", {"use_quantum_branch": True, "scalar_entropy_only": False, "use_entropy_gate": True}, args.ckpt_full),
    ]
    rows = [
        ["[Historical Baseline] QSED-24D (n=5,y=3)", "24", "22.10", "37.85", "43.18", "35.62", "9.04", "1.56"],
        ["[Historical Baseline] QSED-120D Euclidean (n=11,y=3)", "120", "24.34", "47.37", "56.66", "-", "-", "6.76"],
        ["[Paper-Reported Reference] RIPE (Künzel et al. 2025)", "256", "37.93", "58.93", "69.20", "-", "-", "0.47"],
    ]
    thresh = 0.5 if args.estimator == "poselib" else 3.0
    for name, overrides, ckpt in variants:
        if ckpt is None:
            continue
        if not os.path.isfile(ckpt):
            raise FileNotFoundError(f"Checkpoint not found for {name}: {ckpt}")
        cfg = copy.deepcopy(base_cfg)
        cfg["model"].update(overrides)
        model = load_qvn_ripe_checkpoint(ckpt, cfg, device)
        scalar_only = bool(model.quantum_layer.scalar_entropy_only) if model.quantum_layer is not None else False
        actual = (bool(model.use_quantum_branch), scalar_only, bool(model.use_entropy_gate))
        expected = (overrides["use_quantum_branch"], overrides["scalar_entropy_only"], overrides["use_entropy_gate"])
        if actual != expected:
            p.error(f"Checkpoint architecture {actual} does not match {name} expected {expected}: {ckpt}")
        res = evaluate_hpatches(model, args.dataset_dir, ransac_thresh=thresh, output_dir=f"outputs/ablation_{name[:9].replace(' ', '_')}", model_label=name, estimator=args.estimator)
        rows.append([name, "256", f"{res['all']['AUC@1px']:.2f}", f"{res['all']['AUC@3px']:.2f}", f"{res['all']['AUC@5px']:.2f}", f"{res['illumination']['AUC@1px']:.2f}", f"{res['viewpoint']['AUC@1px']:.2f}", f"{res['latency_s']:.4f}"])
    os.makedirs(os.path.dirname(args.output_csv) or ".", exist_ok=True)
    with open(args.output_csv, "w", newline="", encoding="utf-8") as fp:
        w = csv.writer(fp); w.writerow(["Method", "Dim", "All_AUC@1px", "All_AUC@3px", "All_AUC@5px", "Illum_AUC@1px", "View_AUC@1px", "Latency_s"]); w.writerows(rows)


if __name__ == "__main__":
    main()
