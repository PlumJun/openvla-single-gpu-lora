# Reproduction guide

## 1. Provenance and setup

Recorded experimental environment: Python 3.11, PyTorch 2.2.1+cu121, torchvision 0.17.1+cu121, one A100-SXM4-40GB. Training and simulation used separate virtual environments. The original OpenVLA checkout HEAD was subsequently reported as `c8f03f48af692657d3060c19588038c7220e9af9`. The LIBERO directory has no accessible Git metadata; its exact revision, complete dependency freezes and checkpoint/dataset revisions remain unknown. See [provenance.md](provenance.md). The CPU analysis is independently runnable with the included export. The following GPU commands reconstruct the recorded experimental configuration and have not been run anew in the packaging environment.

Install the compatible OpenVLA and LIBERO dependencies following [OpenVLA setup](https://github.com/openvla/openvla#installation) and [LIBERO setup](https://github.com/Lifelong-Robot-Learning/LIBERO). Prepare the same base checkpoint used in the experiments (local directory `openvla-7b-base`), the official Spatial checkpoint, and RLDS dataset `libero_spatial_no_noops`. Verify the base model identity/revision from your downloaded checkpoint; a local directory name alone does not prove a Hub revision. No weights/data are shipped in this repository.

In a separate OpenVLA checkout, set absolute paths, and copy the three experiment scripts into their corresponding upstream locations:

```bash
export PROJECT=/absolute/path/to/openvla-single-gpu-lora
export OPENVLA=/absolute/path/to/openvla
export LIBERO=/absolute/path/to/LIBERO
export BASE=/absolute/path/to/openvla-7b-base
export OFFICIAL=/absolute/path/to/openvla-libero-spatial
export DATA=/absolute/path/to/datasets
export OUT=/absolute/path/to/new_experiment_outputs
mkdir -p "$OUT"
cp "$PROJECT/upstream_overrides/vla-scripts/finetune_lora.py" "$OPENVLA/vla-scripts/"
cp "$PROJECT/upstream_overrides/vla-scripts/finetune_lora_clip.py" "$OPENVLA/vla-scripts/"
cp "$PROJECT/upstream_overrides/experiments/robot/libero/run_libero_eval_lora.py" "$OPENVLA/experiments/robot/libero/"
cd "$OPENVLA"
export PYTHONPATH="$LIBERO:$PWD"
export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=offline
```

Do not reuse a previous output directory/run ID: the training scripts append to CSV files. Use a fresh output directory for every repeat of the study. If using offline Hugging Face mode, ensure the cache and all checkpoint files are already available.

## 2. Train a common adapter

Activate your OpenVLA training environment. Bash commands below use an array to keep the common settings identical between arms.

```bash
common=(--vla_path "$BASE" --data_root_dir "$DATA" --dataset_name libero_spatial_no_noops
        --run_root_dir "$OUT/results" --use_lora True --lora_rank 16
        --lora_dropout 0.0 --batch_size 1 --grad_accumulation_steps 8
        --learning_rate 0.0005 --shuffle_buffer_size 1000 --image_aug True
        --use_quantization False --save_steps 1000)
python -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=1 \
  vla-scripts/finetune_lora.py "${common[@]}" \
  --max_steps 7000 --run_id_note common7k
```

The historical 10k-intended run was interrupted after the shared 7k checkpoint was saved. Stopping at 7k is a reconstruction of that checkpoint schedule, not a guarantee of identical weights. Check the generated adapter files and stats. If the original checkpoint is available, use it instead of retraining for the direct comparison.

## 3. Run the two 3k-update warm starts

```bash
PREFIX="$(basename "$BASE")+libero_spatial_no_noops+b8+lr-0.0005+lora-r16+dropout-0.0"
CKPT7="$OUT/results/$PREFIX--common7k--image_aug/adapter-step-007000"
python -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=1 \
  vla-scripts/finetune_lora.py "${common[@]}" \
  --resume_adapter_path "$CKPT7" --resume_step 7000 --max_steps 10000 \
  --run_id_note spatial_lora_r16_warmstart7000_to10000
python -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=1 \
  vla-scripts/finetune_lora_clip.py "${common[@]}" \
  --resume_adapter_path "$CKPT7" --resume_step 7000 --max_steps 10000 \
  --run_id_note spatial_lora_r16_gradclip7000_to10000
```

These commands perform 3,000 new optimizer updates per arm, not 10,000 additional updates. Only adapter weights are loaded; AdamW, data iteration and RNG are not restored. The clipped script records the global gradient norm before clipping (max norm 1.0, error on non-finite norm) after all eight backward passes and before the optimizer update. Both scripts save adapter/processor/statistics at each checkpoint and training CSV at each update.

## 4. Evaluate five policies

Activate the LIBERO evaluation environment. Run from `$OPENVLA`, with `PYTHONPATH="$LIBERO:$PWD"`. Set the checkpoint paths according to the actual directories (if using the original 7k adapter, adjust `CKPT7`).

```bash
NOC="$OUT/results/$PREFIX--spatial_lora_r16_warmstart7000_to10000--image_aug/adapter-step-010000"
CLIP="$OUT/results/$PREFIX--spatial_lora_r16_gradclip7000_to10000--image_aug/adapter-step-010000"
args=(--model_family openvla --task_suite_name libero_spatial --center_crop True
      --max_tasks 3 --num_trials_per_task 3 --seed 7 --use_wandb False
      --local_log_dir "$OUT/eval_logs")
run_eval() { python -m experiments.robot.libero.run_libero_eval_lora "${args[@]}" "$@"; }
run_eval --pretrained_checkpoint "$BASE" --norm_stats_path "$OFFICIAL/dataset_statistics.json" --run_id_note raw_base_spatial_3tasks_3trials_seed7
run_eval --pretrained_checkpoint "$BASE" --adapter_path "$CKPT7" --norm_stats_path "$CKPT7/dataset_statistics.json" --run_id_note lora7000_spatial_3tasks_3trials_seed7
run_eval --pretrained_checkpoint "$BASE" --adapter_path "$NOC" --norm_stats_path "$NOC/dataset_statistics.json" --run_id_note noclip10000_spatial_3tasks_3trials_seed7
run_eval --pretrained_checkpoint "$BASE" --adapter_path "$CLIP" --norm_stats_path "$CLIP/dataset_statistics.json" --run_id_note gradclip10000_spatial_3tasks_3trials_seed7
run_eval --pretrained_checkpoint "$OFFICIAL" --norm_stats_path "$OFFICIAL/dataset_statistics.json" --run_id_note official_spatial_3tasks_3trials_seed7
```

The script indexes the first three initial states for each of the first three tasks, waits 10 simulator steps before policy actions, uses a 220-step policy horizon, and ends on the environment success flag. It saves complete per-step action logs, even though the terminal displays only a subset. It applies the normalizing/binarizing and inversion convention for gripper commands used by upstream OpenVLA/LIBERO. Rollout video names include success status. Local logs are authoritative for the reported results.

## 5. Recreate the included figures and tables

```bash
cd "$PROJECT"
python -m pip install -r analysis/requirements.txt
python analysis/analyze.py data/openvla_analysis.zip analysis_output
```

This command reads the historical export rather than newly generated experiments. The analysis script expects the original named run suffixes and all five matched evaluation logs. To analyze fresh runs, export them in the same directory layout, update the analysis mapping for the common 7k run if needed, and check the episode/step assertions. Do not mix repeated runs with the archived data.

## 6. Outstanding provenance

The OpenVLA checkout HEAD is recorded in [provenance.md](provenance.md). Capture remaining working-tree changes, dependency freezes, checkpoint/dataset revisions and LIBERO provenance if available; do not invent an unavailable LIBERO revision. The included three source snapshots do not capture all possible local changes to upstream dependencies. The current CPU analysis is verified from the exported data; the complete GPU setup is not independently validated by this package.
