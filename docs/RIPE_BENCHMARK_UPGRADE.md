# QSED-Fusion-RIPE and QVN-RIPE benchmark upgrade

## Primary method for planar homography estimation

QSED-Fusion-RIPE + ECC uses the Stage 1 model warmed up for 8,000 steps. The model extracts keypoints and 256-dimensional descriptors. Mutual nearest neighbors produce the sparse correspondences, PoseLib estimates the initial homography, and ECC refines it in the overlapping image region. The implementation accepts the refinement when image correlation improves and the update stays consistent with the sparse correspondences. The sparse Stage 1 run and the Stage 2 experiments provide comparison points. [Evaluator](../scripts/eval_hpatches.py#L50) · [Stage 1 + ECC report](benchmarks/hpatches/stage1_ecc/hpatches_results.txt)

## What the saved runs show

RIPE Table 2 reports **37.93 / 58.93 / 69.20** on HPatches at 1/3/5 px and **55.11 / 68.34 / 78.03** on MegaDepth-1500 at 5/10/20°. Scores are AUC percentages. The reference uses mutual nearest neighbors and PoseLib. [RIPE paper](https://openaccess.thecvf.com/content/ICCV2025/papers/Kunzel_RIPE_Reinforcement_Learning_on_Unlabeled_Image_Pairs_for_Robust_Keypoint_ICCV_2025_paper.pdf)

| HPatches run | Pairs and estimator | AUC@1 px | AUC@3 px | AUC@5 px |
|---|---|---:|---:|---:|
| RIPE Table 2 | Published | 37.93 | 58.93 | 69.20 |
| QSED archive report | Original evaluator | 8.84 | 24.96 | 33.48 |
| QVN supplied report | Original evaluator | 16.70 | 42.86 | 54.32 |
| QSED archived final, full weights loaded | 580, OpenCV 3 px | 20.15 | 55.55 | 68.66 |
| **QSED Stage 1 step 8,000, full weights loaded** | 580, OpenCV 3 px | **29.34** | **62.37** | **74.04** |
| Same QSED warmup with bounded fusion at inference | 580, OpenCV 3 px | 27.67 | 61.54 | 73.67 |
| QSED Stage 1 step 8,000 | 540, PoseLib 0.5 px | **31.23** | **55.67** | **67.60** |
| QSED Stage 1 with quadratic peak localization experiment | 540, PoseLib 0.5 px | 28.83 | 54.83 | 66.77 |
| **QSED-Fusion-RIPE + ECC (primary)** | 540, PoseLib 0.5 px + ECC | **34.82** | **63.38** | **73.86** |
| QSED Stage 2 step 20,000 | 540, PoseLib 0.5 px | 23.23 | 44.28 | 56.41 |
| QSED Stage 2 step 20,000 with ECC | 540, PoseLib 0.5 px + ECC | 30.33 | 56.57 | 66.77 |

The like-for-like OpenCV rerun puts the warmup checkpoint **+9.20 / +6.81 / +5.39 percentage points** ahead of the archived final checkpoint. On the PoseLib split, warmup scored **47.77 / 73.70 / 83.08** on illumination changes and **15.87 / 38.93 / 53.22** on viewpoint changes. Its overall gaps to the published row are **6.70 / 3.26 / 1.60 points**. The 580-pair OpenCV figures use different solver settings and a different split from the paper comparison.

The Stage 1 pipeline with ECC exceeded RIPE's published HPatches values by **4.45 points at 3 px** and **4.66 points at 5 px**. It fell **3.11 points short at 1 px**. The gain was concentrated in the viewpoint split, which reached **31.56 / 59.17 / 68.76**. Both pipelines use mutual nearest-neighbor (MNN) matching and PoseLib. QSED additionally applies ECC to refine the estimated homography using image intensities. The comparison concerns the complete HPatches pipeline with ECC. [Evaluator](../scripts/eval_hpatches.py#L134) · [Stage 1 ECC report](benchmarks/hpatches/stage1_ecc/hpatches_results.txt)

The final Stage 2 checkpoint records 20,000 steps. Its manifest contains 2,000 positives made by warping COCO crops and 500 negatives from different source images. The final model scored below the warmup and the published RIPE row at all three thresholds, including with ECC. Fine-tuning on separately captured views remains untested. [Pair generator](../scripts/prepare_pairs.py) · [Stage 2 sparse report](benchmarks/hpatches/stage2_sparse/hpatches_results.txt) · [Stage 2 ECC report](benchmarks/hpatches/stage2_ecc/hpatches_results.txt)

## MegaDepth-1500 results

| Method | AUC@5° | AUC@10° | AUC@20° |
|---|---:|---:|---:|
| RIPE Table 2 | 55.11 | 68.34 | 78.03 |
| Historical QSED-24D baseline reported in the README | 0.20 | 0.77 | 3.58 |
| QSED Stage 1 step 8,000, MNN + PoseLib | 46.25 | 58.57 | 68.44 |
| QSED Stage 1 step 8,000, MNN + patch ECC + PoseLib | 45.22 | 58.14 | 68.17 |

The full run used 2,048 keypoints, a 1,200 px long side, and PoseLib at 0.5 px. Patch ECC accepted 207,518 keypoint updates and lowered pose AUC at all three thresholds. Sparse Stage 1 also remained below RIPE by 8.86, 9.77, and 9.59 percentage points. [Benchmark report](benchmarks/megadepth/stage1/megadepth_results.txt) · [Per-pair pose errors](benchmarks/megadepth/stage1/megadepth_per_pair.csv) · [RIPE Table 2](https://openaccess.thecvf.com/content/ICCV2025/papers/Kunzel_RIPE_Reinforcement_Learning_on_Unlabeled_Image_Pairs_for_Robust_Keypoint_ICCV_2025_paper.pdf)

The evaluator accepts the official Glue Factory export with `views.txt`, `pairs.txt`, and `images/`. It also reads standard NPZ files and the bundled LoFTR indices, which load as pickled dictionaries. The official export contains 1,500 pairs of 806 unique images. Camera calibration and ground-truth poses come from its metadata. [Official dataset archive](https://cvg-data.inf.ethz.ch/megadepth/) · [Pair indices](../indices/megadepth_indices/) · [QSED pose evaluator](../scripts/eval_megadepth.py)

MegaDepth estimates calibrated relative pose across 3D scenes. Its ECC variant aligns a small patch around each tentative match and refines the target keypoint before PoseLib. The HPatches method uses whole-image ECC to refine a homography. Both MegaDepth runs use the same Stage 1 weights and mutual nearest-neighbor matches. Patch refinement uses the image intensities, and ground-truth poses are used to score the estimates.

```text
python scripts/eval_megadepth.py --dataset-dir data/megadepth1500 --checkpoint checkpoints/qsed_fusion/qsed_fusion_stage1_step8000.pt --refine-ecc --output-dir outputs/ripe_audit/megadepth_stage1_ecc
```

1. The QSED archive contains the same checkpoint as the local final file, byte for byte. Its metadata says Stage 2 step **18,000**. The log shows the run launched without `--pairs-csv`, so it used synthetic fallback pairs. Logged average inliers fell from **203.25** at the first Stage 2 step to **13.50** at step 18,000. The log subsequently shows a missing PoseLib import. The warmup checkpoint is the strongest measured starting point under the controlled OpenCV comparison.
2. QSED's archived warmup and final files require the timm ResNet encoder. The old evaluator could silently load only the compatible weights into the local ResNet fallback. The first local warmup run reproduced that bug. Its **20.06 / 44.51 / 55.18** result is invalid for comparing these checkpoints. The revised loader reconstructs the encoder from saved weights and loads the full state strictly.
3. The supplied QVN final checkpoint records just **50** Stage 2 steps and uses the built-in ConvNeXt-style encoder. The declared 65,000-step schedule in its YAML is a training target. The archived result measures the saved short run.

## Architecture and training changes

### QSED-Fusion-RIPE

```text
RGB image
  -> four-scale ResNet feature pyramid
  -> LoRA lateral projections and FPN decoder
  -> keypoint logits, subpixel coordinates, orientation, log-scale
       |                                         |
       -> sample 256-D semantic hypercolumn      -> sample 3 rings × 8 probes
                                                    -> rank-6 density matrices
                                                    -> 24 entropy + 24 purity values
       -> gated FiLM fusion of semantic and polar features
       -> L2-normalized 256-D descriptor
```

- **Homography warmup.** Stage 1 accepts one-to-one correspondences from reciprocal spatial nearest neighbors inside the overlapping views. Detector loss rewards matched points and penalizes unmatched candidates inside the overlap. The homography's local Jacobian transports orientation and gives the area scale at each match. Dual-softmax InfoNCE and a polar consistency term train the fused descriptor. Real training photos are cropped and receive fresh transforms each epoch.
- **Real-pair fine-tuning.** Stage 2 starts at one fifth of the base learning rate. It accepts same-scene candidates when fundamental-matrix estimation gives at least 16 inliers and 25% support within the Sampson error threshold. Inliers train the descriptor and detector. Outliers from a supported positive pair give the detector a negative signal. Matches between different scenes train descriptor separation without a fundamental-matrix fit. Logs show accepted positive pairs, negative pairs, and mean inliers.
- **Bounded fusion experiment.** Setting `model.quantum_residual_weight: 0.25` limits the norm of the quantum-conditioned correction to 0.25 relative to a unit semantic vector before final normalization. The default uses the checkpoint's original fusion. The frozen inference ablation lowered all three metrics, so the bounded variant needs its own training run before judging it.
- **Optional homography refinement.** ECC aligns grayscale images within the overlap estimated by the sparse homography. It keeps the refined result only when intensity correlation improves and the update stays consistent with the sparse matches. Of 540 pairs, 318 accepted a refinement. This step adds per-pair CPU time and is available for planar homography evaluation.
- **Execution fixes.** The effective batch includes every configured accumulation microbatch, including the last update. DDP uses one forward for the pair and encloses unsynchronized forwards and backwards in `no_sync()`. This addresses the buffer-version error seen in the supplied DDP log. The new default checkpoint directory is `checkpoints/qsed_fusion_geometry`.

### QVN-RIPE

QVN still uses a directional stem and a four-scale ConvNeXt-style pyramid. A neural density-matrix branch contributes 64 spectral descriptor dimensions alongside the 192-dimensional semantic hypercolumn. The detector uses spectral saliency and sampled-cell acceptance.

The Stage 2 policy now uses Sampson-weighted inlier rewards and a small outlier penalty on supported positive pairs. Cross-scene matches can contribute a negative reward and descriptor separation directly. QVN also restarts its learning-rate schedule at the stage boundary, respects the configured accumulation factor, validates its pair manifest, and infers the saved encoder architecture when warm-starting or evaluating HPatches. Revised checkpoints default to `QVN-RIPE_EndToEnd_Quantum_RL/checkpoints/qvn_ripe_geometry` when run from that project.

## Reproduce and train

Use the Python files in the workspace for this revision. The archived notebooks and ZIP packages contain earlier snapshots.

### 1. Reproduce the primary method and sparse comparison

Run from the QSED project root. `timm` is required by the supplied QSED checkpoint and `poselib` is required by the default benchmark.

```text
python -m pip install -r requirements.txt
python -m pip install poselib
python scripts/eval_hpatches.py --checkpoint checkpoints/qsed_fusion/qsed_fusion_stage1_step8000.pt --refine-ecc --output-dir outputs/ripe_audit/warmup_ecc
python scripts/eval_hpatches.py --checkpoint checkpoints/qsed_fusion/qsed_fusion_stage1_step8000.pt --output-dir outputs/ripe_audit/warmup_glue_factory
```

The local defaults use 480 px on the short side, 1,024 keypoints, mutual nearest neighbors, PoseLib at 0.5 px, and the eight sequence exclusions from the RIPE authors' Glue Factory fork. The local resize and AUC implementations differ slightly from Glue Factory. The authors' fork also configures a 1,600 px long side for MegaDepth under `ripe+NN`, while Table 2 specifies 1,200 px for sparse methods. Record the actual configuration in any published comparison. [Authors' reproduction instructions](https://github.com/fraunhoferhhi/RIPE#reproduce-the-results) · [Glue Factory configuration](https://github.com/JohannesK14/glue-factory/blob/main/gluefactory/configs/ripe%2BNN.yaml)

### 2. Fine-tune on real training pairs

Provide a CSV with one same-scene pair per row labeled `1`. Different-scene pairs may use `0` or `-1`. Paths can be absolute or relative to `--root-dir`. Same-scene pairs should show real overlap, and training scenes should be disjoint from HPatches, Oxford Affine, and the MegaDepth-1500 scenes. Missing paths, unreadable images, and a manifest without positives stop training. Synthetic fallback is available in CLI smoke tests.

```csv
img1_path,img2_path,label
train/scene_a/view_01.jpg,train/scene_a/view_07.jpg,1
train/scene_a/view_01.jpg,train/scene_b/view_02.jpg,-1
```

```text
python scripts/train.py --stage 2 --resume checkpoints/qsed_fusion/qsed_fusion_stage1_step8000.pt --pairs-csv data/train_pairs.csv --root-dir data --steps-stage2 20000 --output-dir checkpoints/qsed_fusion_geometry
python scripts/eval_hpatches.py --checkpoint checkpoints/qsed_fusion_geometry/qsed_fusion_final.pt --output-dir outputs/ripe_audit/real_pair_finetune
python scripts/eval_megadepth.py --dataset-dir data/megadepth1500 --checkpoint checkpoints/qsed_fusion_geometry/qsed_fusion_final.pt
```

For a fresh QSED warmup, use `python scripts/train.py --stage 1 --image-dir data/train_images --steps-stage1 8000 --output-dir checkpoints/qsed_fusion_geometry_warmup`. Evaluate intermediate checkpoints on a validation split drawn from training scenes before running the final test benchmarks. A low accepted-pair rate is a reason to inspect pair overlap and match quality before extending the schedule.

To run the QVN comparison, start inside `QVN-RIPE_EndToEnd_Quantum_RL` and train with the same real pair manifest.

```text
python scripts/train.py --stage both --image-dir ../data/train_images --pairs-csv ../data/train_pairs.csv --root-dir ../data
python scripts/eval_hpatches.py --dataset-dir ../data/hpatches-sequences-release --checkpoint checkpoints/qvn_ripe_geometry/qvn_ripe_final.pt
```

## Verification and remaining benchmark work

- Both projects' test suites passed on the local RTX 3050. Two CPU Gloo ranks also completed both QSED stages with gradient accumulation using a file rendezvous. CUDA/NCCL DDP remains unverified locally.
- The HPatches and MegaDepth comparisons use the saved QSED weights. The MegaDepth run processed all 1,500 official pairs, and its AUCs were recomputed from the saved errors. Both training loops were smoke-tested, and Stage 2 completed with the COCO-derived manifest.
- Synthetic homographies supply supervision during warmup. Report the completed method's supervision as **H + Pair** when both stages are used. The RIPE paper's published row uses pair labels.

The [benchmark archive](benchmarks/) documents the retained result files. The Stage 1 PoseLib score for 540 pairs was recomputed from the [580-pair CSV](benchmarks/hpatches/stage1_sparse_all_sequences/hpatches_per_pair.csv) using the eight Glue Factory exclusions.
