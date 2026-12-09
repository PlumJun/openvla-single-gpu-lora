# Selected LIBERO-Spatial rollouts

Task ID 1, trial 2 (episode 5 in the three-task run), seed 7. Instruction: *pick up the black bowl next to the ramekin and place it on the plate*.

![Matched rollout comparison](figures/rollout_comparison.png)

![Synchronized rollout comparison](figures/rollout_comparison.gif)

| Model | Selected outcome | Overall (3 tasks × 3 trials) | Original video |
|---|---|---|---|
| Official Spatial | Success | 8/9 | [MP4](videos/01_official_spatial_success.mp4) |
| LoRA 10k, gradient clipping | Success | 1/9 | [MP4](videos/02_lora_gradclip_success.mp4) |
| LoRA 10k, no clipping | Failure | 0/9 | [MP4](videos/03_lora_noclip_failure.mp4) |
| OpenVLA-7B Base | Failure | 0/9 | [MP4](videos/04_base_model_failure.mp4) |

The selected trial illustrates different behaviors and is not a representative estimate of success rate. The two successful rollouts stop earlier; comparison visuals hold their final frames rather than extending simulated motion. Original MP4s are unchanged. GIFs sample every other frame (approximately 15 fps). Frame indices are video indices, not policy step indices or wall-clock inference times. The small evaluation set and uncontrolled training randomness limit causal conclusions.
