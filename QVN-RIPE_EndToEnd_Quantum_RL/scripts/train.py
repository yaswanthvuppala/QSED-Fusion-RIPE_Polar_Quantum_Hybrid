"""CLI training script for QVN-RIPE (Stage 1 Homography Warmup & Stage 2 Binary-Pair RL)."""
import argparse, faulthandler, os, sys, yaml, torch
faulthandler.enable()
from torch.utils.data import DataLoader
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.feature.qvn_ripe_model import build_qvn_ripe_model
from src.data.datasets import SyntheticHomographyPairDataset, BinaryPairDataset
from src.training.trainer import QVNRipeTrainer


def main():
    p = argparse.ArgumentParser(description="Train QVN-RIPE Keypoint Extractor")
    p.add_argument("--config", type=str, default="configs/qvn_ripe_default.yaml")
    p.add_argument("--stage", type=str, default="both", choices=["1", "2", "both"])
    p.add_argument("--image-dir", type=str, default=None)
    p.add_argument("--pairs-csv", type=str, default=None)
    p.add_argument("--root-dir", type=str, default="")
    p.add_argument("--resume", type=str, default=None)
    p.add_argument("--output-dir", type=str, default="checkpoints/qvn_ripe_geometry")
    p.add_argument("--steps-stage1", type=int, default=None)
    p.add_argument("--steps-stage2", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--smoke-test", action="store_true")
    args = p.parse_args()
    if not args.smoke_test:
        if args.stage in ("1", "both") and not args.image_dir:
            p.error("--image-dir is required for Stage 1")
        if args.stage in ("2", "both") and not args.pairs_csv:
            p.error("--pairs-csv with real same-scene pairs is required for Stage 2")
        if args.stage == "2" and not args.resume:
            p.error("--resume with a trained warmup checkpoint is required for Stage 2")

    with open(args.config, "r", encoding="utf-8") as fp:
        cfg = yaml.safe_load(fp)
    tcfg = cfg.get("training", {})
    seed = int(tcfg.get("seed", 42))
    torch.manual_seed(seed)

    if args.smoke_test:
        cfg["model"]["pretrained"] = False
        tcfg["image_size"], tcfg["batch_size"], tcfg["grad_accum_steps"] = 128, 2, 1
        steps1, steps2 = 2, 2
    else:
        steps1 = args.steps_stage1 or int(tcfg.get("stage1_steps", 15000))
        steps2 = args.steps_stage2 or int(tcfg.get("stage2_steps", 65000))
        if args.batch_size:
            tcfg["batch_size"] = args.batch_size

    state = None
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=True)
        state = checkpoint["model_state_dict"]
        cfg["model"].update(checkpoint.get("cfg", {}).get("model", {}))
    model = build_qvn_ripe_model(cfg, checkpoint_state=state)
    if state is not None:
        model.load_state_dict(state)
    trainer = QVNRipeTrainer(model, cfg, output_dir=args.output_dir)

    img_size, bs = int(tcfg.get("image_size", 560)), int(tcfg.get("batch_size", 6))
    ds2 = BinaryPairDataset(args.pairs_csv, args.root_dir, img_size, 0.25, max(bs * 10, 1000), seed + 1000) if args.stage in ("2", "both") else None
    if args.stage in ("1", "both"):
        ds1 = SyntheticHomographyPairDataset(args.image_dir, img_size, max(bs * 10, 1000), seed)
        if not args.smoke_test and not ds1.paths:
            p.error(f"No Stage 1 training images found under {args.image_dir!r}")
        dl1 = DataLoader(ds1, batch_size=bs, shuffle=True, drop_last=True, num_workers=0, pin_memory=torch.cuda.is_available())
        trainer.train_stage(dl1, stage=1, max_steps=steps1, log_interval=max(1, steps1 // 20))
    if ds2 is not None:
        dl2 = DataLoader(ds2, batch_size=bs, shuffle=True, num_workers=0, pin_memory=torch.cuda.is_available())
        trainer.train_stage(dl2, stage=2, max_steps=steps2, log_interval=max(1, steps2 // 20))
    ckpt = trainer.save_checkpoint("qvn_ripe_final.pt", steps2 if ds2 is not None else steps1, 2 if ds2 is not None else 1)
    print(f"Saved final checkpoint: {ckpt}")


if __name__ == "__main__":
    main()
