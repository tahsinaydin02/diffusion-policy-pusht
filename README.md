# Diffusion Policy on PushT: camera image vs. object keypoints

A small robot-learning study with [Hugging Face LeRobot](https://github.com/huggingface/lerobot).
The same policy is trained by imitation learning on the same 206 human demonstrations, once from
camera images and once from object keypoints. Which input solves the task more often?

**PushT:** a round agent pushes a T-shaped block onto a target of the same shape. An episode counts
as solved when more than 95% of the target is covered, within 300 steps.

## Results

| Policy input | Success rate | 95% Wilson interval | Mean best reward | Episodes |
|---|---|---|---|---|
| Image (96x96 RGB) + agent position | 36% | 27.3 to 45.8 | 0.874 | 100 |
| **Keypoints (16 values) + agent position** | **60%** | 50.2 to 69.1 | 0.982 | 100 |
| Keypoints, not normalized (see below) | 12% | 7.0 to 19.8 | 0.602 | 100 |

The reward is `coverage / 0.95`, clipped to 1. The mean best reward averages the best value of each
episode, so it also counts near misses.

![Success rate per run with 95% Wilson interval](results/figures/success_rate.png)

- **Keypoints beat images in this setup.** Both policies faced the same 100 start states. 41 were
  solved only by the keypoint policy, 17 only by the image policy, 19 by both and 23 by neither
  (exact McNemar test, p = 0.002).
- **Most failures of the keypoint policy are near misses.** It reached a best reward of at least
  0.95 in 95 episodes, but solved only 60. The image policy reached that in 71 episodes, and in 5
  episodes it scored almost nothing.
- **Training loss does not rank the policies.** The image policy ended with the lower loss (0.005
  vs. 0.007) but solved fewer episodes. Only rollouts in the simulator show how good a policy is.

![Distribution of the best reward per episode](results/figures/max_reward_distribution.png)

### Rollouts of the image policy

| Solved (episode 3) | Near miss (episode 5, best reward 0.990) |
|---|---|
| ![The image policy solves an episode](media/image_policy_success.gif) | ![The image policy narrowly fails an episode](media/image_policy_near_miss.gif) |

Shown at twice the simulation speed. Videos exist only for the first 10 evaluation episodes, and
episode 3 is the only one of them that was solved.

## Why the keypoints need normalization

In LeRobot 0.7.0, the default `normalization_mapping` of Diffusion Policy covers images, robot state and
actions, but not `ENV`, the type of the keypoints. With the default, they enter the network as raw pixel
positions (about 50 to 500) next to inputs scaled to -1 to 1. There is no warning, and the loss still
goes down.

The first keypoint run used this default and reached only 12%. Training again with only `ENV: MIN_MAX`
added gave 60%. [`scripts/check_inputs.py`](scripts/check_inputs.py) runs before each training run in the
notebook. It prints the range of every input as the network receives it, and stops if one is not
normalized.

## Setup

| | |
|---|---|
| Policy | Diffusion Policy: a U-Net that turns noise into a sequence of actions, LeRobot 0.7.0 defaults except for the keypoint normalization |
| Actions | Predicts 64 steps from the last 2 observations, executes 32, then plans again |
| Image encoder | ResNet-18, pretrained on ImageNet, trained together with the policy |
| Data | [`lerobot/pusht`](https://huggingface.co/datasets/lerobot/pusht) and [`lerobot/pusht_keypoints`](https://huggingface.co/datasets/lerobot/pusht_keypoints), 206 demonstrations |
| Training | 30,000 steps, batch size 64, seed 1000, one Tesla T4 on Kaggle |
| Training time | Image 6.8 h (including evaluation during training), keypoints 5.1 h |
| Evaluation | Final checkpoint, 100 episodes, seed 100000, so both policies get the same start states |

## Limits

- **One training seed per run.** The intervals cover the variation between episodes, not between
  training runs. Another seed could shift the numbers.
- **Short training, no tuning.** Settings are the defaults apart from the keypoint normalization, and
  30,000 steps were chosen to fit one GPU session. The image policy might gain more from longer training. This was not tested.
- **Keypoints are privileged information.** The simulator provides them exactly. A real robot would
  have to estimate them from a camera, with errors.
- **Simulation only**, and a single task.
- **Learning speed was not compared.** Only the image run was evaluated during training.

## Reproduce

Everything runs from one notebook,
[`notebooks/train_eval_kaggle.ipynb`](notebooks/train_eval_kaggle.ipynb). It installs LeRobot, checks
the inputs, trains, evaluates and packs the results into `pusht_results.zip`.

**1. Local environment** (Python 3.12, for the analysis and the Kaggle command line):

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python "lerobot[pusht,training,diffusion]==0.7.0" matplotlib kaggle==2.2.6
```

**2. Train and evaluate on Kaggle** (T4 GPU, internet on). Each command prepares one run and prints
the commands to start it and to fetch the results:

```bash
.venv/bin/kaggle auth login
.venv/bin/python scripts/prepare_kaggle.py --user <kaggle-username> image --steps 30000
.venv/bin/python scripts/prepare_kaggle.py --user <kaggle-username> keypoints --steps 30000
```

**3. Analyze.** Unzip the results, copy `eval_image/` and `eval_keypoints/` into `results/`, then:

```bash
.venv/bin/python scripts/analyze.py --results-dir results
```

The plain `lerobot-train` and `lerobot-eval` commands are in [`docs/commands.md`](docs/commands.md).

## Repository

| Path | Content |
|---|---|
| `notebooks/train_eval_kaggle.ipynb` | Install, input check, training, evaluation, packaging |
| `scripts/` | Input check, evaluation without video, Kaggle preparation, analysis |
| `results/` | Raw `eval_info.json` of all three runs, and the figures |
| `docs/commands.md` | Install, training and evaluation commands |
| `docs/runs.md` | Settings, timings and results of the runs |

## License

[MIT](LICENSE)
