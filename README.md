# OpenVLA: Single-GPU LoRA Fine-tuning & Stability Analysis

An independent reproduction and engineering study of OpenVLA-7B on LIBERO-Spatial under a single NVIDIA A100 40 GB GPU budget. The project explores training instability during parameter-efficient adaptation, gradient clipping, and the gap between action-token training metrics and closed-loop manipulation performance.

[中文项目说明](docs/README_zh.md) · [Reproduction guide](docs/reproduce.md) · [Analysis details](docs/analysis_notes.md) · [Attribution](NOTICE.md) · [中文项目技术档案](docs/project_record_zh.md)

## Matched rollout comparison

![Four-policy rollout comparison](assets/figures/rollout_comparison.gif)

*LIBERO-Spatial task ID 1, trial 2, seed 7: pick up the black bowl next to the ramekin and place it on the plate. The successful episodes stop early; the animation holds their last frames. This is a deliberately selected example, not the overall success rate.*

[Static keyframes](assets/figures/rollout_comparison.png) · [Original videos and details](assets/README.md)

## What was implemented

- Reproduced OpenVLA inference and closed-loop LIBERO simulation using pretrained checkpoints.
- Adapted the upstream LoRA training loop for single-GPU BF16 training, eight-step gradient accumulation, adapter-only checkpointing, and per-optimizer-step CSV logging.
- Implemented adapter warm starts and pre-clip gradient-norm monitoring, with global L2 gradient clipping at 1.0 after accumulation and before AdamW updates.
- Extended evaluation to load and merge adapters, load dataset action statistics, and record model actions, executed commands, end-effector displacements and rollouts.
- Compared five policies across 45 simulation episodes, and built reproducible analysis of training curves and low-motion behavior.

## Project evidence at a glance

This section provides an indexed record of the engineering work and its supporting evidence. See the [detailed Chinese project record](docs/project_record_zh.md) for the experiment timeline, implementation details, metric definitions, failure cases and technical review questions.

| Workstream | Recorded evidence | Where to inspect |
|---|---|---|
| Single-GPU adaptation | OpenVLA-7B, BF16 LoRA r=16, effective batch 8; 16.99 GiB peak allocated / 24.86 GiB peak reserved in the clipped branch | [Training script](upstream_overrides/vla-scripts/finetune_lora_clip.py), [memory plot](results/figures/05_gpu_memory.png) |
| Training engineering | Adapter-only checkpointing every 1,000 optimizer updates; weight-only warm start; per-update metrics and pre-clip global gradient norm | [Original training script](upstream_overrides/vla-scripts/finetune_lora.py), [clipped variant](upstream_overrides/vla-scripts/finetune_lora_clip.py) |
| Stability study | Two 3,000-update branches from the same 7k adapter; training loss −22.49%, normalized action L1 −57.55%, action-token accuracy +8.14 pp | [Raw export](data/openvla_analysis.zip), [summary](results/tables/warmstart_means.csv) |
| Closed-loop diagnostics | Five checkpoints × nine episodes; near-zero translation ratio 85.56% → 67.49% for the two 10k branches | [Evaluation script](upstream_overrides/experiments/robot/libero/run_libero_eval_lora.py), [episode table](results/tables/episode_results.csv) |
| Task execution | Official reference 8/9; independently fine-tuned clipped adapter 1/9; other three evaluated policies 0/9 | [Evaluation summary](results/tables/evaluation_summary.csv), [selected rollouts](assets/README.md) |

The figures are observed results, not causal estimates. The official reference is not a self-trained model, action L1 is a training-time normalized metric, and the nine-episode sample is too small to establish a success-rate improvement. The archived Chinese record also documents earlier smoke tests and failed runs rather than presenting only successful results. Analysis/presentation materials were prepared with AI assistance; see [NOTICE](NOTICE.md).

## Experimental setup

| Setting | Value |
|---|---|
| Hardware | 1 × NVIDIA A100-SXM4-40GB |
| Dataset | LIBERO-Spatial (`libero_spatial_no_noops`) |
| Data size (project record) | 432 trajectories / 52,970 transitions |
| Fine-tuning | LoRA rank 16, alpha 16, all-linear, dropout 0 |
| Optimization | AdamW, constant LR 5e-4, BF16, no quantization |
| Batch | Micro-batch 1 × accumulation 8 = effective batch 8 |
| Data processing | Image augmentation; shuffle buffer 1,000 |
| Warm-start study | Shared 7k adapter → two 3k-update branches |
| GPU memory (clipped branch) | Peak allocated ~16.99 GiB; peak reserved ~24.86 GiB |
| Evaluation | First 3 Spatial tasks × first 3 initial states, seed 7, center crop, 220 policy-step cap |

## Results

### 1. Training stability

![Training loss comparison](results/figures/01_warmstart_train_loss.png)

Both branches start from the same 7,000-update adapter. The unclipped branch shows a sharp increase in loss after step 8,000. The clipped branch does not show a comparable sustained deterioration in this run.

| Mean over updates 7001–10000 | No clipping | Clip 1.0 | Observed change |
|---|---:|---:|---:|
| Training loss | 3.2052 | 2.4842 | −22.49% |
| Action-token accuracy | 29.48% | 37.62% | +8.14 pp |
| Decoded normalized action L1 | 0.2400 | 0.1019 | −57.55% |

![Normalized action L1 comparison](results/figures/03_warmstart_action_l1_loss.png)

The clipped branch recorded 3,000/3,000 pre-clip norms above 1.0 (mean 2.6657, max 11.25). These metrics are computed during training, not on a held-out validation dataset. The branches restart the optimizer and do not share an exactly restored RNG/data-stream state. The unclipped run has no gradient-norm log; the cause of its anomaly is not established.

[Accuracy](results/figures/02_warmstart_action_accuracy.png) · [Gradient norm](results/figures/04_gradient_norm.png) · [GPU memory](results/figures/05_gpu_memory.png) · [Full training history](results/figures/08_full_training_loss.png)

### 2. Closed-loop manipulation

![Five-model success rate](results/figures/06_success_rate.png)

| Policy | Task 0 | Task 1 | Task 2 | Total |
|---|---:|---:|---:|---:|
| Original base checkpoint | 0/3 | 0/3 | 0/3 | 0/9 (0.0%) |
| LoRA 7k | 0/3 | 0/3 | 0/3 | 0/9 (0.0%) |
| LoRA 10k, no clip | 0/3 | 0/3 | 0/3 | 0/9 (0.0%) |
| LoRA 10k, clip 1.0 | 0/3 | 1/3 | 0/3 | 1/9 (11.1%) |
| Official Spatial checkpoint | 3/3 | 3/3 | 2/3 | 8/9 (88.9%) |

The official checkpoint verifies that the evaluation pipeline supports successful task execution. Its result is a reference, **not** the success rate of the independently trained adapter. This is a small, matched subset of LIBERO-Spatial, not the full benchmark; 0/9 versus 1/9 is descriptive, not statistically established improvement.

### 3. Failure-mode analysis

![Low-motion comparison](results/figures/07_low_motion.png)

| Policy | Near-zero translation command | Low end-effector displacement |
|---|---:|---:|
| Base | 0.05% | 0.05% |
| LoRA 7k | 83.18% | 77.27% |
| LoRA 10k, no clip | 85.56% | 80.96% |
| LoRA 10k, clip 1.0 | 67.49% | 63.38% |
| Official Spatial | 1.48% | 0.25% |

Near-zero translation means `||action[:3]||₂ < 0.01`; low displacement means `||eef_after - eef_before||₂ < 0.0001 m`. Each episode's fraction is computed first and then averaged equally across the nine trials. The clipped branch showed fewer near-zero commands (−18.06 pp) than the unclipped branch. The base policy can move without effective task completion; the fine-tuned policies often stall. These thresholds are project-defined, not official LIBERO metrics. Appropriate pauses and early termination of successful episodes affect the ratios; motion alone is not a measure of manipulation quality.

## Reproduce the analysis (CPU only)

From this repository root, using a Python environment with the analysis dependencies:

```bash
python -m pip install -r analysis/requirements.txt
python analysis/analyze.py data/openvla_analysis.zip analysis_output
```

The raw export, plots (PNG/SVG), episode-level and per-step tables are included. No model download or GPU is needed for the analysis. See [the training/evaluation guide](docs/reproduce.md) for GPU workflows and outstanding environment provenance.

## Repository layout

```text
assets/               # selected rollouts, GIFs and keyframes
analysis/             # CPU analysis code and dependencies
data/                 # original experiment export
results/figures/       # eight data-derived plots in PNG and SVG
results/tables/        # six CSV tables
upstream_overrides/    # three modified upstream training/evaluation scripts
docs/                 # experiment notes and reproduction instructions
```

## Limitations and next steps

Single training run per arm, unmatched training randomness, no held-out action-validation set, and a small closed-loop evaluation set. The official reference was not trained under the same budget. The exact cause of the original instability and repeated near-zero actions remains unresolved; possibilities include training scale, action distribution, and training/inference implementation differences. Future work could compare seeds, fixed evaluation horizons, learning rates and clipping thresholds, and continuous/action-chunk policy architectures. No further training is claimed here.

## Source provenance

- OpenVLA source checkout HEAD (reported by the original server): `c8f03f48af692657d3060c19588038c7220e9af9`. This identifies the checkout base, not every local edit.
- LIBERO: the original directory has no accessible Git repository metadata; exact revision is unknown.
- See [provenance](docs/provenance.md) for remaining environment, checkpoint and dataset provenance gaps.

## Credits

Based on [OpenVLA](https://github.com/openvla/openvla) ([paper](https://arxiv.org/abs/2406.09246)) and [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO). This is an independent experimental study, not an official release. See [NOTICE](NOTICE.md) and [upstream MIT license](LICENSE). Model weights and datasets are not included.
