# Provenance checklist

- OpenVLA checkout HEAD: `c8f03f48af692657d3060c19588038c7220e9af9` (reported by `git -C /hy-tmp/OpenVLA/openvla rev-parse HEAD` in the original environment). This is the base checkout identifier; local modifications may differ from that commit.
- LIBERO: `git -C /hy-tmp/OpenVLA/LIBERO rev-parse HEAD` returned `fatal: not a git repository (or any parent up to mount point /)`. Exact Git revision is unknown. This does not invalidate the recorded evaluation results; do not substitute the current upstream HEAD.
- Raw data and modified Python scripts: `data/openvla_analysis.zip`, exported from the original cloud experiment.
- Selected rollouts: original four MP4s in `assets/videos/`, with derived presentation GIFs and keyframes.
- Analysis outputs: generated from raw CSVs and complete evaluation logs; no synthetic measurements.
- Recorded environment (project record): Python 3.11.8, PyTorch 2.2.1+cu121, torchvision 0.17.1+cu121; separate inference and training virtual environments. Full dependency versions for each environment have not yet been exported.
- Remaining gaps: OpenVLA working-tree changes beyond the archived three scripts; exact LIBERO revision; full train/eval dependency freezes; checkpoint and dataset revisions; redistribution terms for rollout media. Full clean-machine training/evaluation reproduction has not been independently tested.

## Optional original-server capture (CPU only)

Run these on the original server, not on a new machine, if the environments are still available. Review output for private paths or URLs before publishing.

```bash
cd /hy-tmp/OpenVLA
git -C openvla status --short > finetune_project/openvla_git_status.txt
venv/bin/python -m pip freeze > finetune_project/eval_requirements_freeze.txt
train_env311/bin/python -m pip freeze > finetune_project/train_requirements_freeze.txt
```

A freeze is a historical record, not necessarily a portable installation lockfile. Do not reinstall dependencies solely to create these records.
