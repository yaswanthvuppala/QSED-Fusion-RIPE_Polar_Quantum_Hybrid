"""Fast Single-GPU & Multi-GPU DDP Curriculum Trainer for QSED-Fusion-RIPE."""
from __future__ import annotations
import contextlib, math, os, time
from typing import Dict, Optional
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
try:
    from src.losses.hybrid_epipolar_losses import Stage1CovariantWarmupLoss, Stage2EpipolarContrastiveLoss
except (ImportError, ModuleNotFoundError):
    pass
try:
    from src.feature.fast_quantum_ops import amp_autocast, make_grad_scaler
except (ImportError, ModuleNotFoundError):
    pass


class QSEDFusionTrainer:
    def __init__(self, model: nn.Module, cfg: dict, device: Optional[torch.device] = None, output_dir: str = "checkpoints/qsed_fusion"):
        self.model = model
        self.cfg = cfg
        self.tcfg = cfg.get("training", {})
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda":
            torch.backends.cudnn.benchmark = True
        self.model.to(self.device)
        self.raw_model = getattr(self.model, "module", self.model)
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)

        backbone_params = [p for p in self.raw_model.encoder.parameters() if p.requires_grad]
        b_ids = {id(p) for p in self.raw_model.encoder.parameters()}
        head_params = [p for p in self.raw_model.parameters() if id(p) not in b_ids and p.requires_grad]
        groups = [{"params": head_params, "lr": float(self.tcfg.get("lr_heads", 1e-3))}]
        if backbone_params:
            groups.insert(0, {"params": backbone_params, "lr": float(self.tcfg.get("lr_backbone", 3e-4))})
        self.optimizer = torch.optim.AdamW(groups, weight_decay=float(self.tcfg.get("weight_decay", 1e-4)))
        self.base_lrs = [group["lr"] for group in self.optimizer.param_groups]

        self.use_amp = bool(self.tcfg.get("use_amp", True)) and self.device.type == "cuda"
        self.amp_dtype = torch.float16 if self.use_amp else torch.float32
        self.scaler = make_grad_scaler(self.use_amp)

        self.stage1_loss = Stage1CovariantWarmupLoss(
            infonce_tau=float(self.tcfg.get("infonce_tau", 0.07)),
            orient_weight=float(self.tcfg.get("orient_weight", 0.5)),
            scale_weight=float(self.tcfg.get("scale_weight", 0.5)),
            polar_consistency_weight=float(self.tcfg.get("polar_consistency_weight", 0.3)),
        ).to(self.device)
        self.stage2_loss = Stage2EpipolarContrastiveLoss(
            infonce_tau=float(self.tcfg.get("infonce_tau", 0.07)),
            epipolar_ransac_thresh=float(self.tcfg.get("epipolar_ransac_thresh", 1.5)),
            epipolar_sigma=float(self.tcfg.get("epipolar_sigma", 1.5)),
            neg_margin=float(self.tcfg.get("neg_margin", 1.0)),
            polar_consistency_weight=float(self.tcfg.get("polar_consistency_weight", 0.3)),
            distill_weight=float(self.tcfg.get("distill_weight", 0.0)),
            min_inliers=int(self.tcfg.get("epipolar_min_inliers", 16)),
            min_inlier_ratio=float(self.tcfg.get("epipolar_min_inlier_ratio", 0.25)),
        ).to(self.device)

    def save_checkpoint(self, name: str, step: int, stage: int):
        path = os.path.join(self.output_dir, name)
        torch.save({"stage": stage, "step": step, "model_state_dict": self.raw_model.state_dict(), "cfg": self.cfg}, path)
        return path

    def load_checkpoint(self, path: str) -> int:
        ckpt = torch.load(path, map_location=self.device)
        state_dict = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
        self.raw_model.load_state_dict(state_dict)
        return int(ckpt.get("step", 0)) if isinstance(ckpt, dict) else 0

    def train_stage(self, dataloader: DataLoader, stage: int = 1, max_steps: int = 1000, start_step: int = 0, log_interval: int = 50, save_interval: int = 1000) -> Dict[str, float]:
        self.model.train()
        grad_accum = int(self.tcfg.get("grad_accum_steps", 2))
        grad_clip = float(self.tcfg.get("grad_clip_norm", 1.0))
        if len(dataloader) == 0:
            raise ValueError("Training loader has no batches. Reduce the batch size or add more samples.")
        lr_scale = float(self.tcfg.get("stage2_lr_scale", 0.2)) if stage == 2 else 1.0
        min_lr = float(self.tcfg.get("min_lr", 1e-6))
        for group, lr in zip(self.optimizer.param_groups, self.base_lrs):
            group["lr"] = group["initial_lr"] = lr * lr_scale
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer,
            [lambda i, floor=min(min_lr / g["lr"], 1.0): floor + (1 - floor) *
             (1 + math.cos(math.pi * min(i + start_step, max_steps) / max(1, max_steps))) / 2
             for g in self.optimizer.param_groups],
        )
        self.optimizer.zero_grad(set_to_none=True)
        step, micro, last_metrics, t0 = start_step, 0, {}, time.time()
        is_main = not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0
        is_ddp = isinstance(self.model, torch.nn.parallel.DistributedDataParallel)

        epoch = 0
        while step < max_steps:
            for source in (dataloader.dataset, dataloader.sampler):
                if hasattr(source, "set_epoch"):
                    source.set_epoch(epoch)
            epoch += 1
            for batch in dataloader:
                if step >= max_steps:
                    break
                img1 = batch["img1"].to(self.device, non_blocking=True)
                img2 = batch["img2"].to(self.device, non_blocking=True)
                should_sync = (micro + 1) % grad_accum == 0
                sync_ctx = contextlib.nullcontext() if (not is_ddp or should_sync) else self.model.no_sync()
                with sync_ctx:
                    with amp_autocast(self.device.type, enabled=self.use_amp, dtype=self.amp_dtype):
                        if is_ddp:
                            # One DDP forward prevents a second buffer broadcast before backward.
                            pair = self.model(torch.cat((img1, img2)), mode="train")
                            out1 = {key: value[:len(img1)] for key, value in pair.items()}
                            out2 = {key: value[len(img1):] for key, value in pair.items()}
                        else:
                            out1 = self.model(img1, mode="train")
                            out2 = self.model(img2, mode="train")
                        if stage == 1:
                            losses = self.stage1_loss(
                                out1, out2,
                                batch["H_1to2"].to(self.device),
                                batch["delta_angle"].to(self.device),
                                batch["delta_scale"].to(self.device),
                                img1.shape[-2:],
                            )
                        else:
                            losses = self.stage2_loss(out1, out2, batch["label"].to(self.device))
                        loss_scaled = losses["loss"] / grad_accum
                    if self.scaler is not None:
                        self.scaler.scale(loss_scaled).backward()
                    else:
                        loss_scaled.backward()
                micro += 1
                if should_sync:
                    if self.scaler is not None:
                        self.scaler.unscale_(self.optimizer)
                        nn.utils.clip_grad_norm_(self.raw_model.parameters(), grad_clip)
                        scale_prev = self.scaler.get_scale()
                        self.scaler.step(self.optimizer)
                        self.scaler.update()
                        if scale_prev <= self.scaler.get_scale():
                            scheduler.step()
                    else:
                        nn.utils.clip_grad_norm_(self.raw_model.parameters(), grad_clip)
                        self.optimizer.step()
                        scheduler.step()
                    self.optimizer.zero_grad(set_to_none=True)
                    step += 1
                    if self.device.type == "cuda" and step % 50 == 0:
                        torch.cuda.empty_cache()
                    last_metrics = {k: float(v.detach().cpu().item()) if torch.is_tensor(v) else float(v) for k, v in losses.items()}
                    if is_main and (step % log_interval == 0 or step == 1 or step == max_steps):
                        msg = " | ".join(f"{k}={v:.4f}" for k, v in last_metrics.items())
                        print(f"[Stage {stage} | Step {step}/{max_steps} | {time.time()-t0:.1f}s] {msg}", flush=True)
                    if is_main and (step % save_interval == 0 or step == max_steps):
                        self.save_checkpoint(f"qsed_fusion_stage{stage}_step{step}.pt", step, stage)
        return last_metrics
