"""Turn LeRobot eval results into a Markdown table and two figures.

Reads every `<results-dir>/eval_<run>/eval_info.json` (as written by `lerobot-eval` and
`scripts/eval_no_video.py`) and:

- prints a results table and an episode-by-episode comparison of image vs. keypoints
  (with an exact McNemar test),
- saves `success_rate.png` and `max_reward_distribution.png` to `<results-dir>/figures/`.

    python scripts/analyze.py --results-dir results

PushT's reward is `coverage / 0.95`, clipped to 1, so a best reward of 1 means the episode was
solved. A policy that never touches the T-block still scores its starting overlap, not 0.
"""
import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write files, no window
import matplotlib.pyplot as plt
import numpy as np

STUDY_EPISODES = 100  # the study design evaluates every run on 100 episodes

# Each run keeps its color in every figure, whichever other runs are present.
RUN_COLORS = {"image": "#257de0", "keypoints": "#f47230"}
EXTRA_COLORS = ["#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK_SOFT, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def load_run(path):
    """Read one eval_info.json and check that its parts agree with each other."""
    info = json.loads(path.read_text())
    overall = info["overall"]
    metrics = [task["metrics"] for task in info["per_task"]]
    max_rewards = np.array([r for m in metrics for r in m["max_rewards"]], dtype=float)
    successes = np.array([s for m in metrics for s in m["successes"]], dtype=bool)

    n = overall["n_episodes"]
    if not len(max_rewards) == len(successes) == n:
        raise ValueError(f"{path}: n_episodes={n}, but {len(max_rewards)} rewards, {len(successes)} successes")
    if not np.isclose(100 * successes.mean(), overall["pc_success"]):
        raise ValueError(f"{path}: pc_success does not match the per-episode successes")
    if not np.isclose(max_rewards.mean(), overall["avg_max_reward"]):
        raise ValueError(f"{path}: avg_max_reward does not match the per-episode rewards")

    return {
        "n": n,
        "pc_success": overall["pc_success"],
        "ci95": overall["pc_success_ci95"],
        "avg_max_reward": overall["avg_max_reward"],
        "max_rewards": max_rewards,
        "successes": successes,
    }


def load_results(results_dir):
    """Return {run name: data}, with image and keypoints first and other runs by name."""
    found = {p.parent.name.removeprefix("eval_"): p for p in results_dir.glob("eval_*/eval_info.json")}
    if not found:
        raise SystemExit(f"No eval_*/eval_info.json in {results_dir}. Copy the results there first.")
    names = [n for n in RUN_COLORS if n in found] + sorted(n for n in found if n not in RUN_COLORS)
    return {name: load_run(found[name]) for name in names}


def assign_colors(names):
    extras = [n for n in names if n not in RUN_COLORS]
    if len(extras) > len(EXTRA_COLORS):
        raise SystemExit(f"Too many runs for one figure: {len(names)}")
    return {**RUN_COLORS, **dict(zip(extras, EXTRA_COLORS))}


def results_table(runs):
    lines = [
        "| Run | Success % | 95% Wilson CI | Avg max reward | Best reward >= 0.95 | Episodes |",
        "|---|---|---|---|---|---|",
    ]
    for name, r in runs.items():
        lo, hi = r["ci95"]
        lines.append(
            f"| {name} | {r['pc_success']:.1f} | [{lo:.1f}, {hi:.1f}] | {r['avg_max_reward']:.3f} "
            f"| {np.sum(r['max_rewards'] >= 0.95)} | {r['n']} |"
        )
    return "\n".join(lines)


def mcnemar_p(only_a, only_b):
    """Exact two-sided McNemar test on the episodes that only one of the two policies solved.

    If both policies were equally good, each such episode would go to either one like a coin flip.
    """
    n = only_a + only_b
    tail = sum(math.comb(n, k) for k in range(min(only_a, only_b) + 1)) / 2**n
    return min(1.0, 2 * tail)


def paired_comparison(a, b):
    """Compare image and keypoints on the same start states.

    Only valid if both evals used the same --seed: then episode i starts identically in both.
    """
    sa, sb = a["successes"], b["successes"]
    diff = b["max_rewards"] - a["max_rewards"]
    p = mcnemar_p(int(np.sum(sa & ~sb)), int(np.sum(~sa & sb)))
    return "\n".join([
        "| Same start state, solved by | Episodes |",
        "|---|---|",
        f"| both | {np.sum(sa & sb)} |",
        f"| image only | {np.sum(sa & ~sb)} |",
        f"| keypoints only | {np.sum(~sa & sb)} |",
        f"| neither | {np.sum(~sa & ~sb)} |",
        "",
        f"Exact McNemar test: p = {p:.4f}",
        f"Mean difference in best reward (keypoints - image): {diff.mean():+.3f}",
    ])


def style_axes(ax, grid_axis):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(colors=INK_SOFT, length=0)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_success(runs, colors, path):
    """Success rate per run as a dot with its 95% Wilson interval."""
    fig, ax = plt.subplots(figsize=(7, 1.5 + 0.6 * len(runs)), layout="constrained")
    for y, (name, r) in enumerate(runs.items()):
        lo, hi = r["ci95"]
        ax.plot([lo, hi], [y, y], color=colors[name], linewidth=2, solid_capstyle="round")
        ax.plot(r["pc_success"], y, "o", color=colors[name], markersize=10, markeredgecolor="white", markeredgewidth=2)
        ax.annotate(
            f"{r['pc_success']:.0f}%", (r["pc_success"], y), xytext=(0, 9),
            textcoords="offset points", ha="center", color=INK,
        )
    ax.set_yticks(range(len(runs)), [f"{name} (n={r['n']})" for name, r in runs.items()])
    ax.set_ylim(len(runs) - 0.5, -0.6)
    ax.set_xlim(-3, 103)
    ax.set_xlabel("Success rate in %, with 95% Wilson interval", color=INK_SOFT)
    ax.set_title("PushT success rate by policy input", loc="left", color=INK)
    style_axes(ax, "x")
    ax.tick_params(axis="y", colors=INK)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_distribution(runs, colors, path):
    """Histogram of the best reward per episode, one panel per run on shared axes."""
    fig, axes = plt.subplots(
        len(runs), 1, figsize=(7, 1.2 + 1.7 * len(runs)), sharex=True, sharey=True,
        squeeze=False, layout="constrained",
    )
    bins = np.linspace(0, 1, 21)
    for ax, (name, r) in zip(axes[:, 0], runs.items()):
        share = np.full(r["n"], 100 / r["n"])  # percent, so runs with different n stay comparable
        ax.hist(r["max_rewards"], bins=bins, weights=share, color=colors[name], rwidth=0.9)
        ax.axvline(r["avg_max_reward"], color=INK, linewidth=1.2, linestyle="--")
        ax.set_title(f"{name}: mean {r['avg_max_reward']:.2f} (dashed), n={r['n']}", loc="left", color=INK, fontsize=10)
        ax.set_ylabel("% of episodes", color=INK_SOFT)
        style_axes(ax, "y")
    axes[-1, 0].set_xlim(0, 1)
    axes[-1, 0].set_xlabel("Best reward in the episode (coverage / 0.95, 1 = solved)", color=INK_SOFT)
    fig.suptitle("How close each episode came to solving PushT", x=0.01, ha="left", color=INK)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    args = parser.parse_args()

    runs = load_results(args.results_dir)
    print(results_table(runs))

    if "image" in runs and "keypoints" in runs:
        a, b = runs["image"], runs["keypoints"]
        if a["n"] == b["n"]:
            print("\n" + paired_comparison(a, b))
        else:
            print(f"\nNo episode-by-episode comparison: image has {a['n']} episodes, keypoints {b['n']}.")

    for name, r in runs.items():
        if r["n"] < STUDY_EPISODES:
            print(f"\nWARNING: {name} has only {r['n']} episodes, the study needs {STUDY_EPISODES}. Not a final result.")

    fig_dir = args.results_dir / "figures"
    fig_dir.mkdir(exist_ok=True)
    colors = assign_colors(runs)
    plot_success(runs, colors, fig_dir / "success_rate.png")
    plot_distribution(runs, colors, fig_dir / "max_reward_distribution.png")
    print(f"\nFigures saved to {fig_dir}/")


if __name__ == "__main__":
    main()
