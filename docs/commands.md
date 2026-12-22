# Commands

Tested with `lerobot==0.7.0` and Python 3.12. The runs use the same flags through
`notebooks/train_eval_kaggle.ipynb`, except `--save_freq=30000` to save disk space.

## Install

```bash
pip install "lerobot[pusht,training,diffusion]==0.7.0"
```

All three extras are needed: `pusht` (simulator), `training` (accelerate for `lerobot-train`) and
`diffusion` (diffusers for Diffusion Policy). Diffusion Policy downloads ImageNet ResNet-18 weights
on first use.

## Train

Image:

```bash
lerobot-train \
  --dataset.repo_id=lerobot/pusht \
  --policy.type=diffusion --policy.device=cuda --policy.push_to_hub=false \
  --env.type=pusht \
  --steps=30000 --batch_size=64 \
  --env_eval_freq=10000 --eval.n_episodes=50 --save_freq=10000 \
  --output_dir=outputs/diffusion_image --seed=1000
```

Keypoints. The default `normalization_mapping` has no `ENV` entry, so it is set here. Without it, the
keypoints enter the network as raw pixel positions.

```bash
lerobot-train \
  --dataset.repo_id=lerobot/pusht_keypoints \
  --policy.type=diffusion --policy.device=cuda --policy.push_to_hub=false \
  --env.type=pusht --env.obs_type=environment_state_agent_pos \
  --policy.normalization_mapping='{"VISUAL": "MEAN_STD", "STATE": "MIN_MAX", "ENV": "MIN_MAX", "ACTION": "MIN_MAX"}' \
  --steps=30000 --batch_size=64 \
  --env_eval_freq=0 --save_freq=10000 \
  --output_dir=outputs/diffusion_keypoints --seed=1000
```

`scripts/check_inputs.py` takes the same flags. It prints the value range of every input as the
network receives it and stops if one is not normalized:

```bash
python scripts/check_inputs.py <lerobot-train flags> --steps=1 --save_checkpoint=false
```

One checkpoint takes about 2.9 GB, including the optimizer state.

## Evaluate

Image, with videos of the first 10 episodes:

```bash
lerobot-eval --policy.path=outputs/diffusion_image/checkpoints/last/pretrained_model \
  --env.type=pusht --eval.n_episodes=100 --eval.batch_size=50 \
  --output_dir=outputs/eval_image --seed=100000
```

Keypoints, without videos, because the observation contains no camera image:

```bash
python scripts/eval_no_video.py \
  --policy.path=outputs/diffusion_keypoints/checkpoints/last/pretrained_model \
  --env.type=pusht --env.obs_type=environment_state_agent_pos \
  --eval.n_episodes=100 --eval.batch_size=50 \
  --output_dir=outputs/eval_keypoints --seed=100000
```

The same `--seed` gives both policies the same start states.

Results land in `<output_dir>/eval_info.json`. `overall` holds `pc_success`, `pc_success_ci95` (Wilson
interval) and `avg_max_reward` (mean of the best reward per episode, where the reward is
`coverage / 0.95`, clipped to 1). `per_task[0]["metrics"]` holds the per-episode lists.
