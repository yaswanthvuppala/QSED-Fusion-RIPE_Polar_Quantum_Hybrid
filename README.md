# QSED-Fusion-RIPE: Covariant 24-Probe Polar Quantum Ring + Gated Cross-Modal Fusion (Package 2)

See [RIPE architecture, training changes, and measured results](docs/RIPE_BENCHMARK_UPGRADE.md) for the current workflow and checkpoint comparisons.

## Primary HPatches method

**QSED-Fusion-RIPE + ECC** uses the Stage 1 checkpoint at 8,000 steps. It matches the learned descriptors with mutual nearest neighbors, estimates a homography with PoseLib, and uses Enhanced Correlation Coefficient (ECC) alignment to refine it.

On the 540-pair Glue Factory split, it scored **34.82 / 63.38 / 73.86% AUC** at 1/3/5 px. The 3 px and 5 px scores exceed RIPE's published values by **4.45** and **4.66 percentage points**. RIPE's 1 px score is higher. The comparison includes the ECC refinement in our pipeline. [Stage 1 + ECC report](docs/benchmarks/hpatches/stage1_ecc/hpatches_results.txt) · [RIPE Table 2](https://openaccess.thecvf.com/content/ICCV2025/papers/Kunzel_RIPE_Reinforcement_Learning_on_Unlabeled_Image_Pairs_for_Robust_Keypoint_ICCV_2025_paper.pdf)

On MegaDepth-1500, Stage 1 scored **46.25 / 58.57 / 68.44% AUC** at 5/10/20° with MNN and PoseLib. A patch-level ECC experiment scored **45.22 / 58.14 / 68.17%**. Both results were below RIPE's published relative-pose scores. [MegaDepth report](docs/benchmarks/megadepth/stage1/megadepth_results.txt)

## Repository layout

| Folder | Contents |
|---|---|
| `src/`, `scripts/`, `configs/`, `tests/` | QSED model, data preparation, training, evaluation, and tests |
| `indices/` | MegaDepth-1500 pair metadata |
| `notebooks/` | QSED Colab and Kaggle notebooks |
| `docs/` | Benchmark methods, results, and archived reports |
| [QVN-RIPE_EndToEnd_Quantum_RL/](QVN-RIPE_EndToEnd_Quantum_RL/) | Standalone QVN experiment |

Run CLI commands from the project root. The QVN project commands use its own directory as the working directory. Datasets, checkpoints, and generated outputs are stored locally under `data/`, `checkpoints/`, and `outputs/`. Git tracks the selected [benchmark reports](docs/benchmarks/) needed to interpret the published comparisons.

This package implements **QSED-Fusion-RIPE** — a fast-converging single-GPU / Kaggle T4-friendly architecture that directly upgrades your original **24-probe Local Von Neumann Entropy** formulation into a **scale- and orientation-covariant Polar Quantum Ring**, fused via **Adaptive FiLM + Residual Gating** with a lightweight pretrained ResNet34-FPN + LoRA adapter.

---

## 1. Grounded Diagnosis of Previous Runs (From Your Codebase & Notebooks)

| Previous Experiment | Dim | HPatches Illum (AUC@1/3/5) | HPatches View (AUC@1/3/5) | HPatches All (AUC@1/3/5) | MegaDepth-1500 (AUC@5°/10°/20°) | Oxford Overall (AUC@1/3/5) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| QSED-24D (`n=5, y=3`, L2) | 24 | 35.62 / 50.86 / 55.21% | 9.04 / 25.28 / 31.56% | 22.10 / 37.85 / 43.18% | 0.20 / 0.77 / 3.58% | 7.25 / 9.15 / 10.48% |
| QSED-48D (`n=7, y=3`, L2) | 48 | **39.36 / 58.97 / 65.61%** | — | 23.88 / 43.05 / 50.33% | — | — |
| QSED-120D Literal Euclidean (`n=11, y=3`) | 120 | — | — | 24.34 / 47.37 / 56.66% | — | — |
| QSED-168D Literal Euclidean (`n=13, y=3`) | 168 | — | — | 23.61 / 47.55 / 56.84% | — | — |
| QSED Entropy + Euclidean Augmented (`n=7, y=3`) | 1072 | — | — | **0.17 / 0.17 / 0.17%** | — | — |
| **RIPE Paper Target (Table 2)** | **256** | — | — | **37.93 / 58.93 / 69.20%** | **55.11 / 68.34 / 78.03%** | — |
| **QSED-Fusion-RIPE Target Goal** | **256** | **>48 / 67 / 75%** | **>36 / 57 / 68%** | **>40.0 / 61.0 / 70.5%** | **>56.5 / 69.5 / 79.0%** | **>38 / 58 / 69%** |

**Exact Failure Modes Fixed by QSED-Fusion-RIPE:**
1. **Fixes Raster-Grid Rotation/Scale/Viewpoint Collapse (`9.04%` Viewpoint, `0.00%` Oxford `boat/bark/graf/wall`):** Your original 24-probe $5 	imes 5$ raster grid broke whenever an image rotated or changed scale. `PolarQuantumRingDescriptor` arranges the 24 probes into **3 concentric circular rings × 8 angular sectors** rotated by each keypoint's learned canonical orientation $	heta_i$ and scaled by its learned scale $\sigma_i$. Verified exact rotation invariance (`<1e-4`) and multiplicative illumination invariance (`<1e-5`).
2. **Fixes the `0.17%` Entropy+Euclidean Concatenation Collapse:** Appending pairwise cross-image Euclidean distance scores to entropy vectors broke descriptor metric space consistency. `GatedQuantumSemanticFusion` fuses the 48-D Polar Quantum Ring (`[24 S(rho), 24 P(rho)]`) with the 256-D multi-scale hypercolumn inside a single per-image L2-normalized hypersphere via FiLM affine modulation and an adaptive per-keypoint gate $g_i$.
3. **Fixes Slow Training & Heavy Inference (RIPE takes 3 A100 days & 0.47s/img):** Uses a lightweight ResNet34-FPN with LoRA lateral adapters (`freeze_backbone: true` optional for 16 GB Kaggle T4 GPUs), targeting `<0.04s` per image and converging in hours via Stage-1 Covariant Equivariance Warmup + Stage-2 Binary-Pair Epipolar Contrastive fine-tuning.

---

## 2. Architecture Diagram

```text
Input Image I (B, 3, H, W)
  │
  ├──► [1] FastResNetFPNEncoder (ResNet34 / ResNetLite + optional Frozen Backbone)
  │         Outputs 4 feature scales [F1, F2, F3, F4] (strides 1, 2, 4, 8)
  │
  ├──► [2] CovariantFPNDecoder (with LoRA Lateral Adapters)
  │         • Keypoint Logit Heatmap H + 3x3 Soft-Argmax Sub-Pixel Coords (x_i, y_i)
  │         • Canonical Orientation Field (cos theta_i, sin theta_i)
  │         • Local Log-Scale Field (log sigma_i)
  │
  ├──► [3] PolarQuantumRingDescriptor (24 Covariant Probes = 3 Rings x 8 Sectors)
  │         • Samples rotated/scaled 5-point stencil at each of 24 polar probes
  │         • Builds rank-6 unit-trace SPD density matrix rho_{i,p} per probe
  │         • fp32 eigvalsh -> 24 Von Neumann entropies S(rho) + 24 purities P(rho) = 48-D q_i
  │
  └──► [4] GatedQuantumSemanticFusion (FiLM + Adaptive Residual Gate -> 256-D L2-Norm)
            • Semantic Hypercolumn h_i (256-D) modulated by FiLM(q_i)
            • Per-keypoint Gate g_i = sigmoid(W_g [h_i || q_i])
            • Final Descriptor: d_i = L2Norm(FiLM(h_i, q_i) + g_i * MLP(q_i))
```

---

## 3. Quickstart & Exact Run Commands

### 1. Install & Verify (Tests Rotation & Illumination Invariance + Training)
```bash
pip install -r requirements.txt
# PoseLib for the default benchmark settings and optional Kornia acceleration:
pip install kornia poselib

python tests/test_all.py
```

### 2. Instant Smoke Test (CPU or GPU, No Dataset Required)
```bash
python scripts/train.py --smoke-test
```

### 3. Fast Single-GPU Two-Stage Training
```bash
# Stage 1: Covariant Homography + Orientation/Scale Equivariance + Polar Consistency (8k steps)
python scripts/train.py --stage 1 --image-dir data/train_images --steps-stage1 8000 \
  --output-dir checkpoints/qsed_fusion_geometry_warmup

# Stage 2: Binary-Pair Epipolar Contrastive Fine-Tuning (20k steps)
python scripts/train.py --stage 2 \
  --resume checkpoints/qsed_fusion_geometry_warmup/qsed_fusion_stage1_step8000.pt \
  --pairs-csv data/train_pairs.csv --root-dir data --steps-stage2 20000
```

### 4. Local Benchmark Evaluation
```bash
# Primary HPatches method (540 pairs, short side 480, 1024 keypoints)
python scripts/eval_hpatches.py --dataset-dir data/hpatches-sequences-release --checkpoint checkpoints/qsed_fusion/qsed_fusion_stage1_step8000.pt --refine-ecc --output-dir outputs/ripe_audit/warmup_ecc

# MegaDepth-1500 (Glue Factory export, 1200 px long side, 2048 keypoints)
python scripts/eval_megadepth.py --dataset-dir data/megadepth1500 --checkpoint checkpoints/qsed_fusion/qsed_fusion_stage1_step8000.pt --refine-ecc --output-dir outputs/ripe_audit/megadepth_stage1_ecc

# Oxford Affine (auto-downloads ~50 MB)
python scripts/eval_oxford.py --download --checkpoint checkpoints/qsed_fusion_geometry/qsed_fusion_final.pt

# Controlled 3-Variant Ablation Study
python scripts/run_ablations.py --dataset-dir data/hpatches-sequences-release \
  --ckpt-full checkpoints/qsed_fusion_geometry/qsed_fusion_final.pt
```
---

## 4. v4 Updates

[Colab v4 notebook](notebooks/Colab_2_QSED_Fusion_RIPE_Polar_Quantum_Hybrid-v4.ipynb)

- **Chunked Pure-`bmm` Quantum Spectral Engine (`src/feature/fast_quantum_ops.py`):** Replaces cuSOLVER `torch.linalg.eigvalsh` (which caused the CUDA 13.0 `90.45 GiB` OOM on 24 polar probes) and Python Jacobi loops with contiguous 3-D `torch.bmm` coupled Newton-Schulz iterations + degree-6 minimax trace-polynomial Von Neumann entropy in chunks `<= 16,384` (safely below CUDA `gridDim.z = 65,535`).
- **Thread- & Fork-Safe Execution (Fixes `SIGSEGV: 11` on Kaggle PyTorch 2.11 / Python 3.13):** Uses clean single-GPU execution (no `nn.DataParallel` AMP thread race), `cv2.setNumThreads(0)`, `cv2.ocl.setUseOpenCL(False)`, `num_workers=0` with `pin_memory=True`, and `faulthandler.enable()` in `scripts/train.py`.
- **Fast Single-T4 Defaults:** Trains at `384px` with `train_top_k: 512`. The local HPatches evaluator uses a 480 px short side and 1,024 keypoints. The local MegaDepth evaluator uses a 1,200 px long side and 2,048 keypoints.
