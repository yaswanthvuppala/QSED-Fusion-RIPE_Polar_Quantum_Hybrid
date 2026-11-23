"""Two-Stage Curriculum Trainer for QVN-RIPE."""
from __future__ import annotations
import os, time
from typing import Dict, Optional
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from ..losses.qvn_losses import Stage1HomographyLoss, Stage2SampsonAdvantageRLLoss
from ..feature.fast_quantum_ops import amp_autocast, make_grad_scaler


class QVNRipeTrainer:
    def __init__(self, model: nn.Module, cfg: dict, device: Optional[torch.device] = None, output_dir: str = "checkpoints/qvn_ripe"):
        self.model = model
        self.cfg = cfg
        self.tcfg = cfg.get("training", {})
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda":
            torch.backends.cudnn.benchmark = True
        self.model.to(self.device)
        self.raw_model = self.model
        # Single-GPU execution (avoids nn.DataParallel + AMP thread-local SIGSEGV on CUDA 13 / PyTorch 2.11)
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)

        backbone_params = list(self.raw_model.encoder.parameters())
        b_ids = {id(p) for p in backbone_params}
        head_params = [p for p in self.model.parameters() if id(p) not in b_ids]
        self.optimizer = torch.optim.AdamW([
            {"params": backbone_params, "lr": float(self.tcfg.get("lr_backbone", 5e-4))},
            {"params": head_params, "lr": float(self.tcfg.get("lr_heads", 1e-3))},
        ], weight_decay=float(self.tcfg.get("weight_decay", 1e-4)))

        self.use_amp = bool(self.tcfg.get("use_amp", True)) and self.device.type == "cuda"
        if self.use_amp and self.tcfg.get("amp_dtype", "bfloat16") == "bfloat16" and torch.cuda.is_bf16_supported():
            self.amp_dtype, self.scaler = torch.bfloat16, None
        elif self.use_amp:
            self.amp_dtype, self.scaler = torch.float16, make_grad_scaler(True)
        else:
            self.amp_dtype, self.scaler = torch.float32, None

        self.stage1_loss = Stage1HomographyLoss(
            infonce_tau=float(self.tcfg.get("infonce_tau", 0.07)),
            qjsd_weight=float(self.tcfg.get("qjsd_weight", 0.25)),
            qjsd_margin=float(self.tcfg.get("qjsd_margin", 0.25)),
        ).to(self.device)
        self.stage2_loss = Stage2SampsonAdvantageRLLoss(
            sampson_sigma=float(self.tcfg.get("sampson_sigma", 1.5)),
            ransac_thresh=float(self.tcfg.get("ransac_thresh", 1.5)),
            low_prob_eps=float(self.tcfg.get("low_prob_eps", -7.0e-8)),
            desc_loss_weight=float(self.tcfg.get("desc_loss_weight", 5.0)),
            infonce_tau=float(self.tcfg.get("infonce_tau", 0.07)),
            qjsd_weight=float(self.tcfg.get("qjsd_weight", 0.25)),
            qjsd_margin=float(self.tcfg.get("qjsd_margin", 0.25)),
            neg_margin=float(self.tcfg.get("neg_margin", 1.0)),
            ema_momentum=float(self.tcfg.get("ema_baseline_momentum", 0.99)),
            min_inliers=int(self.tcfg.get("epipolar_min_inliers", 16)),
            min_inlier_ratio=float(self.tcfg.get("epipolar_min_inlier_ratio", 0.25)),
        ).to(self.device)

    def save_checkpoint(self, name: str, step: int, stage: int):
        path = os.path.join(self.output_dir, name)
        torch.save({"stage": stage, "step": step, "model_state_dict": self.raw_model.state_dict(), "optimizer_state_dict": self.optimizer.state_dict(), "cfg": self.cfg}, path)
        return path

    def load_checkpoint(self, path: str):
        ckpt = torch.load(path, map_location=self.device)
        self.raw_model.load_state_dict(ckpt["model_state_dict"])
        return ckpt

    def train_stage(self, dataloader: DataLoader, stage: int = 1, max_steps: int = 1000, log_interval: int = 50, save_interval: int = 1000) -> Dict[str, float]:
        self.model.train()
        grad_accum = int(self.tcfg.get("grad_accum_steps", 4))
        grad_clip = float(self.tcfg.get("grad_clip_norm", 1.0))
        ramp_frac = float(self.tcfg.get("low_prob_ramp_frac", 0.33))
        if len(dataloader) == 0:
            raise ValueError("Training loader has no batches. Reduce the batch size or add more samples.")
        lr_scale = float(self.tcfg.get("stage2_lr_scale", 0.2)) if stage == 2 else 1.0
        for group, name, default in zip(self.optimizer.param_groups, ("lr_backbone", "lr_heads"), (5e-4, 1e-3)):
            group["lr"] = group["initial_lr"] = float(self.tcfg.get(name, default)) * lr_scale
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=max(1, max_steps), eta_min=float(self.tcfg.get("min_lr", 1e-6)))
        self.optimizer.zero_grad(set_to_none=True)
        step, micro, last_metrics, t0 = 0, 0, {}, time.time()

        while step < max_steps:
            for batch in dataloader:
                if step >= max_steps:
                    break
                img1 = batch["img1"].to(self.device, non_blocking=True)
                img2 = batch["img2"].to(self.device, non_blocking=True)
                with amp_autocast(self.device.type, enabled=self.use_amp, dtype=self.amp_dtype):
                    out1 = self.model(img1, mode="train")
                    out2 = self.model(img2, mode="train")
                    if stage == 1:
                        losses = self.stage1_loss(out1, out2, batch["H_1to2"].to(self.device, non_blocking=True), img1.shape[-2:])
                    else:
                        ramp = min(1.0, (step + 1) / max(1.0, max_steps * ramp_frac))
                        losses = self.stage2_loss(out1, out2, batch["label"].to(self.device, non_blocking=True), low_prob_scale=ramp)
                    loss_scaled = losses["loss"] / grad_accum

                if self.scaler is not None:
                    self.scaler.scale(loss_scaled).backward()
                else:
                    loss_scaled.backward()
                micro += 1
                if micro % grad_accum == 0:
                    if self.scaler is not None:
                        self.scaler.unscale_(self.optimizer)
                        nn.utils.clip_grad_norm_(self.model.parameters(), grad_clip)
                        self.scaler.step(self.optimizer)
                        self.scaler.update()
                    else:
                        nn.utils.clip_grad_norm_(self.model.parameters(), grad_clip)
                        self.optimizer.step()
                    self.optimizer.zero_grad(set_to_none=True)
                    scheduler.step()
                    step += 1
                    if self.device.type == "cuda" and step % 25 == 0:
                        torch.cuda.empty_cache()
                    last_metrics = {k: float(v.detach().cpu().item()) if torch.is_tensor(v) else float(v) for k, v in losses.items()}
                    if step % log_interval == 0 or step == 1 or step == max_steps:
                        msg = " | ".join(f"{k}={v:.4f}" for k, v in last_metrics.items())
                        print(f"[Stage {stage} | Step {step}/{max_steps} | {time.time()-t0:.1f}s] {msg}")
                    if step % save_interval == 0 or step == max_steps:
                        self.save_checkpoint(f"qvn_ripe_stage{stage}_step{step}.pt", step, stage)
        return last_metrics
