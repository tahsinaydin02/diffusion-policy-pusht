"""Run `lerobot-eval` with video rendering turned off.

The keypoint policy observes only state (obs_type=environment_state_agent_pos). Its observation
contains no camera image, so there are no frames to write as video.

This wrapper forces `max_episodes_rendered=0` and otherwise runs the stock
evaluator unchanged, so it accepts exactly the same command-line flags:

    python scripts/eval_no_video.py --policy.path=... --env.type=pusht \
        --env.obs_type=environment_state_agent_pos --eval.n_episodes=100 ...
"""
import functools

from lerobot.scripts import lerobot_eval

_original = lerobot_eval.eval_policy_all


@functools.wraps(_original)
def _eval_policy_all_no_video(*args, **kwargs):
    kwargs["max_episodes_rendered"] = 0
    kwargs["videos_dir"] = None
    return _original(*args, **kwargs)


lerobot_eval.eval_policy_all = _eval_policy_all_no_video

if __name__ == "__main__":
    import sys
    from pathlib import Path

    # The stock evaluator creates --output_dir only as a side effect of writing
    # videos, so with videos off we create it ourselves.
    for arg in sys.argv[1:]:
        if arg.startswith("--output_dir="):
            Path(arg.split("=", 1)[1]).mkdir(parents=True, exist_ok=True)
    lerobot_eval.main()
