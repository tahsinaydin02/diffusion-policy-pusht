# Training runs

All runs: 2026-12-22, one Tesla T4 on Kaggle, `lerobot==0.7.0`, `torch==2.15.0+cu132`, 30000 steps,
batch size 64, seed 1000. The final checkpoint is evaluated on 100 episodes with seed 100000.

| Run | Training time | s/step late in training | Final loss | Success | 95% Wilson CI | Avg max reward |
|---|---|---|---|---|---|---|
| Image | 6.77 h (with in-training eval) | 0.75 | 0.005 | 36% | 27.3 to 45.8 | 0.874 |
| **Keypoints** | 5.07 h | 0.61 | 0.007 | **60%** | 50.2 to 69.1 | 0.982 |
| Keypoints, not normalized | 5.46 h | 0.65 | 0.014 | 12% | 7.0 to 19.8 | 0.602 |

- The two keypoint runs differ only in `--policy.normalization_mapping`. On the same start states, 55
  episodes were solved only with normalization and 7 only without.
- Only the image run was evaluated during training (50 episodes each): 16% at step 10000, 46% at step
  20000, 40% at step 30000. The intervals of the last two overlap widely, so this is not evidence of a
  decline.
- Policy size: 263M parameters with images, 249M with keypoints.
- An untrained policy does not score 0 on the average max reward. After 2 training steps, a policy got
  0.580 on the first start state, because the T-block already covers 55% of the target at reset.
