# Benchmark reports

The text reports and per-pair CSVs in this folder are snapshots of local evaluation outputs. The [benchmark write-up](../RIPE_BENCHMARK_UPGRADE.md) explains the checkpoint and settings behind each result.

| Report | Evaluation |
|---|---|
| [QSED-Fusion-RIPE + ECC (primary)](hpatches/stage1_ecc/) | Stage 1 checkpoint evaluated on 540 HPatches pairs with MNN, PoseLib at 0.5 px, and ECC photometric refinement |
| [Stage 1 sparse](hpatches/stage1_sparse_all_sequences/) | All 580 HPatches pairs with PoseLib at 0.5 px. The write-up applies the eight Glue Factory sequence exclusions to the CSV for the 540-pair comparison. |
| [Stage 2 sparse](hpatches/stage2_sparse/) | 540 HPatches pairs, MNN and PoseLib at 0.5 px |
| [Stage 2 + ECC](hpatches/stage2_ecc/) | 540 HPatches pairs with photometric refinement |
| [Stage 2 Oxford Affine](oxford/stage2/oxford_results.txt) | Eight Oxford Affine sequences |
| [Stage 1 MegaDepth-1500](megadepth/stage1/) | All 1,500 pairs using Stage 1, with sparse and patch ECC pose estimates at 1,200 px |

The [MegaDepth-1500 comparison](../RIPE_BENCHMARK_UPGRADE.md#megadepth-1500-results) includes RIPE's published reference values and the historical QSED-24D baseline.
