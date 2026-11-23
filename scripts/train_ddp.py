"""Robust Multi-GPU DDP & Single-GPU Training Script for QSED-Fusion-RIPE."""
import os
import sys

# Critical: Ensure project root is at the head of sys.path for DDP child processes
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
if os.getcwd() not in sys.path:
    sys.path.insert(0, os.getcwd())

import argparse
import yaml
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from src.feature.gated_fusion_model import build_qsed_fusion_model
from src.training.trainer import QSEDFusionTrainer
from src.data.datasets import SyntheticHomographyPairDataset, BinaryPairDataset


def main():
    p = argparse.ArgumentParser(description="Train QSED-Fusion-RIPE with DDP")
    p.add_argument("--config", default="configs/qsed_fusion_default.yaml")
    p.add_argument("--output-dir", default="checkpoints/qsed_fusion_geometry")
    p.add_argument("--steps-stage1", type=int, default=None)
    p.add_argument("--steps-stage2", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--image-dir", default="data/coco_val2017/val2017")
    p.add_argument("--pairs-csv", default="")
    p.add_argument("--root-dir", default="")
    p.add_argument("--smoke-test", action="store_true")
    args = p.parse_args()
    if not args.smoke_test and not args.pairs_csv:
        p.error("--pairs-csv with real same-scene pairs is required for Stage 2")

    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    is_ddp = world_size > 1

    if is_ddp:
        backend = "nccl" if torch.distributed.is_nccl_available() else "gloo"
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            device = torch.device(f"cuda:{local_rank}")
        else:
            device = torch.device("cpu")
        dist.init_process_group(backend=backend)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    is_main = (local_rank == 0)

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    tcfg = cfg.get("training", {})
    tcfg["stage2_real_pairs"] = bool(args.pairs_csv)
    if args.smoke_test:
        cfg["model"]["pretrained"] = False
        tcfg["image_size"], tcfg["batch_size"], tcfg["grad_accum_steps"] = 128, 2, 1
        steps_s1, steps_s2, bs = 2, 2, 2
    else:
        steps_s1 = args.steps_stage1 or int(tcfg.get("stage1_steps", 8000))
        steps_s2 = args.steps_stage2 or int(tcfg.get("stage2_steps", 20000))
        bs = args.batch_size or int(tcfg.get("batch_size", 4))

    img_size = tcfg.get("image_size", 384)
    seed = tcfg.get("seed", 42) + local_rank
    ckpt_dir = args.output_dir
    os.makedirs(ckpt_dir, exist_ok=True)

    if is_main:
        print(f"\n=======================================================", flush=True)
        print(f"  STARTING DDP TRAINING | World Size: {world_size} GPU(s)", flush=True)
        print(f"  Stage 1: {steps_s1} steps | Stage 2: {steps_s2} steps | Per-GPU Batch: {bs} (Global: {bs * world_size})", flush=True)
        print(f"=======================================================\n", flush=True)

    torch.manual_seed(seed)
    ds2 = BinaryPairDataset(args.pairs_csv, args.root_dir, img_size, 0.25, max(bs * world_size * 20, 2000), seed + 1000)
    model = build_qsed_fusion_model(cfg).to(device)
    if is_ddp:
        model = DDP(
            model,
            device_ids=[local_rank] if torch.cuda.is_available() else None,
            output_device=local_rank if torch.cuda.is_available() else None,
            find_unused_parameters=False
        )

    trainer = QSEDFusionTrainer(model, cfg, device=device, output_dir=ckpt_dir)

    # --- Check for Already Completed Final Checkpoint ---
    final_ckpt = os.path.join(ckpt_dir, "qsed_fusion_final.pt")
    if os.path.isfile(final_ckpt):
        if is_main:
            print(f"[OK] Found existing final checkpoint: {final_ckpt}. All training is already complete!\n", flush=True)
        if is_ddp:
            dist.destroy_process_group()
        return

    # --- STAGE 1: Covariant Homography Warmup ---
    stage1_ckpt = os.path.join(ckpt_dir, f"qsed_fusion_stage1_step{steps_s1}.pt")
    if os.path.isfile(stage1_ckpt):
        if is_main:
            print(f"[OK] Found existing Stage 1 checkpoint: {stage1_ckpt}. Skipping Stage 1!\n", flush=True)
    else:
        if is_main:
            print(f"--- Launching Stage 1: Covariant Warmup ({steps_s1} steps) ---", flush=True)

        ds1 = SyntheticHomographyPairDataset(args.image_dir, img_size, max(bs * world_size * 20, 2000), seed, require_images=not args.smoke_test)
        sampler1 = DistributedSampler(ds1, num_replicas=world_size, rank=local_rank, shuffle=True) if is_ddp else None
        dl1 = DataLoader(ds1, batch_size=bs, sampler=sampler1, shuffle=(sampler1 is None), drop_last=True, num_workers=0, pin_memory=torch.cuda.is_available())
        trainer.train_stage(dl1, stage=1, max_steps=steps_s1, log_interval=max(1, steps_s1 // 20), save_interval=1000)

        if is_ddp:
            dist.barrier()

        if is_main:
            stage1_ckpt = trainer.save_checkpoint(f"qsed_fusion_stage1_step{steps_s1}.pt", steps_s1, 1)
            print(f"[OK] Stage 1 finished. Saved: {stage1_ckpt}\n", flush=True)

        if is_ddp:
            dist.barrier()

    # --- STAGE 2: Epipolar Contrastive Fine-Tuning (with Smart Auto-Resume) ---
    import glob, re
    s2_ckpts = glob.glob(os.path.join(ckpt_dir, "qsed_fusion_stage2_step*.pt"))
    latest_s2_step = 0
    latest_s2_ckpt = None
    for cp in s2_ckpts:
        m = re.search(r"step(\d+)", cp)
        if m:
            st = int(m.group(1))
            if st > latest_s2_step:
                latest_s2_step = st
                latest_s2_ckpt = cp

    if latest_s2_step >= steps_s2:
        if is_main:
            print(f"[OK] Stage 2 already reached {latest_s2_step} steps ({latest_s2_ckpt}). Skipping Stage 2 training!", flush=True)
            trainer.load_checkpoint(latest_s2_ckpt)
            final_ckpt = trainer.save_checkpoint("qsed_fusion_final.pt", steps_s2, 2)
            print(f"[OK] Checkpoint saved: {final_ckpt}\n", flush=True)
    else:
        if latest_s2_ckpt is not None:
            if is_main:
                print(f"--- Resuming Stage 2 from step {latest_s2_step} using {latest_s2_ckpt} ({steps_s2 - latest_s2_step} steps remaining) ---", flush=True)
            trainer.load_checkpoint(latest_s2_ckpt)
            start_s2_step = latest_s2_step
        else:
            if is_main:
                print(f"--- Launching Stage 2: Epipolar Contrastive Fine-Tuning ({steps_s2} steps) ---", flush=True)
            trainer.load_checkpoint(stage1_ckpt)
            start_s2_step = 0

        sampler2 = DistributedSampler(ds2, num_replicas=world_size, rank=local_rank, shuffle=True) if is_ddp else None
        dl2 = DataLoader(ds2, batch_size=bs, sampler=sampler2, shuffle=(sampler2 is None), num_workers=0, pin_memory=torch.cuda.is_available())
        trainer.train_stage(dl2, stage=2, max_steps=steps_s2, start_step=start_s2_step, log_interval=max(1, steps_s2 // 20), save_interval=1000)

        if is_ddp:
            dist.barrier()

        if is_main:
            final_ckpt = trainer.save_checkpoint("qsed_fusion_final.pt", steps_s2, 2)
            print(f"\n[OK] Training Complete! Final Checkpoint: {final_ckpt}\n", flush=True)

    if is_ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
