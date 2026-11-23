"""CLI training script for QSED-Fusion-RIPE with Single-GPU and Multi-GPU DDP support."""
import argparse, faulthandler, os, sys, yaml, torch
import torch.nn as nn
faulthandler.enable()
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.feature.gated_fusion_model import build_qsed_fusion_model
from src.data.datasets import SyntheticHomographyPairDataset, BinaryPairDataset
from src.training.trainer import QSEDFusionTrainer


def main():
    p = argparse.ArgumentParser(description="Train QSED-Fusion-RIPE")
    p.add_argument("--config", default="configs/qsed_fusion_default.yaml")
    p.add_argument("--stage", default="both", choices=["1", "2", "both"])
    p.add_argument("--image-dir", default=None)
    p.add_argument("--pairs-csv", default=None)
    p.add_argument("--root-dir", default="")
    p.add_argument("--resume", default=None)
    p.add_argument("--output-dir", default="checkpoints/qsed_fusion_geometry")
    p.add_argument("--steps-stage1", type=int, default=None)
    p.add_argument("--steps-stage2", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--image-size", type=int, default=None)
    p.add_argument("--grad-accum-steps", type=int, default=None)
    p.add_argument("--smoke-test", action="store_true")
    args = p.parse_args()
    if not args.smoke_test:
        if args.stage in ("1", "both") and not args.image_dir:
            p.error("--image-dir is required for Stage 1")
        if args.stage in ("2", "both") and not args.pairs_csv:
            p.error("--pairs-csv with real same-scene pairs is required for Stage 2")
        if args.stage == "2" and not args.resume:
            p.error("--resume with a trained warmup checkpoint is required for Stage 2")

    # Detect DDP environment (set automatically by torchrun)
    local_rank = int(os.environ.get("LOCAL_RANK", -1))
    is_ddp = local_rank != -1
    if is_ddp:
        backend = "nccl" if torch.distributed.is_nccl_available() else "gloo"
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
        torch.distributed.init_process_group(backend=backend)
        device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
        is_main = torch.distributed.get_rank() == 0
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        is_main = True

    with open(args.config) as fp:
        cfg = yaml.safe_load(fp)
    tcfg = cfg.get("training", {})
    tcfg["stage2_real_pairs"] = bool(args.pairs_csv) and args.stage in ("2", "both")
    seed = int(tcfg.get("seed", 42)) + (local_rank if is_ddp else 0)
    torch.manual_seed(seed)

    if args.smoke_test:
        cfg["model"]["pretrained"] = False
        tcfg["image_size"], tcfg["batch_size"], tcfg["grad_accum_steps"] = 128, 2, 1
        steps1, steps2 = 2, 2
    else:
        steps1 = args.steps_stage1 or int(tcfg.get("stage1_steps", 8000))
        steps2 = args.steps_stage2 or int(tcfg.get("stage2_steps", 25000))
        if args.batch_size:
            tcfg["batch_size"] = args.batch_size
        if args.image_size:
            tcfg["image_size"] = args.image_size
        if args.grad_accum_steps:
            tcfg["grad_accum_steps"] = args.grad_accum_steps

    img_size, bs = int(tcfg.get("image_size", 480)), int(tcfg.get("batch_size", 8))
    ds1 = ds2 = None
    if args.stage in ("1", "both"):
        ds1 = SyntheticHomographyPairDataset(args.image_dir, img_size, max(bs * 10, 1000), seed, require_images=not args.smoke_test)
    if args.stage in ("2", "both"):
        ds2 = BinaryPairDataset(args.pairs_csv, args.root_dir, img_size, 0.25, max(bs * 10, 1000), seed + 1000)

    resume_state = None
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=True)
        resume_state = checkpoint.get("model_state_dict", checkpoint)
        # Warm-start the saved encoder while using the new training configuration.
        saved = checkpoint.get("cfg", {}).get("model", {})
        residual = cfg["model"].get("quantum_residual_weight")
        cfg["model"].update(saved)
        if residual is not None:
            cfg["model"]["quantum_residual_weight"] = residual
    model = build_qsed_fusion_model(cfg, checkpoint_state=resume_state).to(device)
    if resume_state is not None:
        model.load_state_dict(resume_state)
    if is_ddp:
        gpu_ids = [local_rank] if device.type == "cuda" else None
        model = nn.parallel.DistributedDataParallel(model, device_ids=gpu_ids)

    trainer = QSEDFusionTrainer(model, cfg, device=device, output_dir=args.output_dir)

    if ds1 is not None:
        sampler1 = DistributedSampler(ds1, shuffle=True) if is_ddp else None
        dl1 = DataLoader(ds1, batch_size=bs, shuffle=(sampler1 is None), sampler=sampler1, drop_last=True, num_workers=0, pin_memory=torch.cuda.is_available())
        trainer.train_stage(dl1, stage=1, max_steps=steps1, log_interval=max(1, steps1 // 20))
        if is_main:
            trainer.save_checkpoint(f"qsed_fusion_stage1_step{steps1}.pt", steps1, 1)

    if ds2 is not None:
        sampler2 = DistributedSampler(ds2, shuffle=True) if is_ddp else None
        dl2 = DataLoader(ds2, batch_size=bs, shuffle=(sampler2 is None), sampler=sampler2, num_workers=0, pin_memory=torch.cuda.is_available())
        trainer.train_stage(dl2, stage=2, max_steps=steps2, log_interval=max(1, steps2 // 20))
        if is_main:
            trainer.save_checkpoint(f"qsed_fusion_stage2_step{steps2}.pt", steps2, 2)

    if is_main:
        steps_final = steps1 if args.stage == "1" else steps2
        stage_final = 1 if args.stage == "1" else 2
        ckpt = trainer.save_checkpoint("qsed_fusion_final.pt", steps_final, stage_final)
        print(f"Saved final checkpoint: {ckpt}", flush=True)

    if is_ddp:
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
