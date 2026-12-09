# OpenVLA single-GPU LoRA: experiment analysis

Source: `openvla_analysis.zip` (original training CSVs, evaluation logs and modified source scripts). No synthetic measurements. Run `python analyze.py openvla_analysis.zip analysis_output` with pandas, numpy and matplotlib.

## Results

- Warm starts (steps 7001–10000, 3000 optimizer updates per arm): mean training loss 3.205215 → 2.484215 (−22.49%); action token accuracy 29.481% → 37.622% (+8.141 percentage points); decoded normalized action L1 0.240007 → 0.101892 (−57.55%). These are training metrics, not held-out validation metrics or physical action errors. Curves show raw values and trailing 100-step means.
- Gradient norm: pre-clip mean 2.6657, median 2.5938, maximum 11.25; 3000/3000 steps exceeded 1.0. No gradient norms recorded for the unclipped arm; cause of the step-8000 anomaly is not established. The arms restart AdamW from the shared adapter; optimizer/RNG/data stream not restored or strictly matched.
- 45 episodes, first three LIBERO-Spatial tasks, three trials per model. Seed 7 and matched evaluation configuration as indicated by run labels and commands; script uses initial_states[episode_idx]. Base 0/9, LoRA 7k 0/9, LoRA 10k without clipping 0/9, LoRA 10k with clipping 1/9, official Spatial 8/9. All five local logs recovered, including Base. These are small-sample descriptive results, not the full benchmark. The official checkpoint is a reference, not a controlled training comparison.
- Near-zero translation: Euclidean norm of first three logged model action components < 0.01. Low end-effector motion: logged move_norm < 0.0001 m. These are analyst-chosen descriptive thresholds, computed for each episode then averaged equally across the nine episodes per model. Rounded log values and early stopping on success affect comparison; these proxies do not measure grasp success, oscillation or root cause. The gripper is excluded from the translation norm. A low translation command can also be appropriate during gripping.
- The 7506-step initial training log is not a continuous branch beyond step 7000 for the warm-start runs; the full-history plot uses only the shared first 7000 steps and then appends each branch. The 100-step mean crosses the branch boundary for that plot.
- GPU allocated/reserved values are PyTorch memory allocator metrics, not total device usage.

## Outputs

8 figures, each in PNG and SVG; episode_results.csv (45 rows), action_steps.csv (one row per recorded policy step), evaluation_summary.csv, warmstart_means.csv, warmstart_500step_means.csv, gradient_summary.csv. Video paths point to original server files and do not include video bytes. No model weights or datasets included.
