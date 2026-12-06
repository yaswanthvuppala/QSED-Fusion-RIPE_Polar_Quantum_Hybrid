"""Controlled Ablations for QSED-Fusion-RIPE (No Polar Ring vs Additive Fusion vs Full Gated FiLM Fusion)."""
import argparse, copy, csv, os, sys, yaml, torch
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.feature.gated_fusion_model import load_qsed_fusion_checkpoint
from scripts.eval_hpatches import evaluate_hpatches


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/qsed_fusion_default.yaml")
    p.add_argument("--dataset-dir", default="data/hpatches-sequences-release")
    p.add_argument("--ckpt-no-polar", default=None)
    p.add_argument("--ckpt-no-gate", default=None)
    p.add_argument("--ckpt-full", default=None)
    p.add_argument("--output-csv", default="outputs/qsed_fusion_ablation_table.csv")
    args = p.parse_args()
    if not any([args.ckpt_no_polar, args.ckpt_no_gate, args.ckpt_full]):
        p.error("At least one explicit checkpoint path (--ckpt-no-polar, --ckpt-no-gate, or --ckpt-full) is required")
    with open(args.config) as fp:
        base_cfg = yaml.safe_load(fp)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    variants = [
        ("Variant 1: FPN Hypercolumn Only (No Polar Ring)", {"use_polar_quantum": False, "use_gated_fusion": False}, args.ckpt_no_polar),
        ("Variant 2: Polar Quantum Ring + Static Additive Fusion", {"use_polar_quantum": True, "use_gated_fusion": False}, args.ckpt_no_gate),
        ("Variant 3: Full QSED-Fusion-RIPE (Polar Ring + FiLM Gate)", {"use_polar_quantum": True, "use_gated_fusion": True}, args.ckpt_full),
    ]
    rows = [
        ["[Historical Baseline] QSED-24D (n=5,y=3)", "24", "22.10", "37.85", "43.18", "35.62", "9.04", "1.56"],
        ["[Historical Baseline] QSED Entropy+Euclidean Aug", "1072", "0.17", "0.17", "0.17", "-", "-", "3.32"],
        ["[Paper-Reported Reference] RIPE (Künzel et al. 2025)", "256", "37.93", "58.93", "69.20", "-", "-", "0.47"],
    ]
    for name, overrides, ckpt in variants:
        if ckpt is None:
            continue
        cfg = copy.deepcopy(base_cfg)
        cfg["model"].update(overrides)
        model = load_qsed_fusion_checkpoint(ckpt, cfg, device)
        uses_polar = model.polar_ring is not None
        uses_gate = uses_polar and model.fusion.use_gated
        if (uses_polar, uses_gate) != (overrides["use_polar_quantum"], overrides["use_gated_fusion"]):
            p.error(f"Checkpoint architecture does not match {name}: {ckpt}")
        res = evaluate_hpatches(model, args.dataset_dir, output_dir=f"outputs/ablation_fusion_{name[:9].replace(' ', '_')}", model_label=name)
        rows.append([name, "256", f"{res['all']['AUC@1px']:.2f}", f"{res['all']['AUC@3px']:.2f}", f"{res['all']['AUC@5px']:.2f}", f"{res['illumination']['AUC@1px']:.2f}", f"{res['viewpoint']['AUC@1px']:.2f}", f"{res['latency_s']:.4f}"])
    os.makedirs(os.path.dirname(args.output_csv) or ".", exist_ok=True)
    with open(args.output_csv, "w", newline="", encoding="utf-8") as fp:
        w = csv.writer(fp); w.writerow(["Method", "Dim", "All_AUC@1px", "All_AUC@3px", "All_AUC@5px", "Illum_AUC@1px", "View_AUC@1px", "Latency_s"]); w.writerows(rows)


if __name__ == "__main__":
    main()
