"""Check that every policy input is normalized, before a long training run.

Why this exists: in LeRobot 0.7.0, the default `normalization_mapping` of Diffusion Policy has
no entry for ENV, the type of `observation.environment_state` (the PushT keypoints). Such inputs
reach the network as raw values, without a warning, and the training loss still goes down.

Takes the same flags as `lerobot-train`, builds the same data pipeline and looks at the first
batch the policy really receives. Use it with --steps=1 --save_checkpoint=false:

    python scripts/check_inputs.py <lerobot-train flags> --steps=1 --save_checkpoint=false

Exits with an error if an input has no normalization or its values are far from the unit scale.
"""
from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy
from lerobot.scripts.lerobot_train import main

# MIN_MAX gives [-1, 1] and MEAN_STD a few standard deviations. Raw pixel positions reach 512.
MAX_ABS = 20.0

_original_forward = DiffusionPolicy.forward
checked = False


def _checked_forward(self, batch, *args, **kwargs):
    global checked
    problems = []
    print("\nInput check, first training batch as the network receives it:")
    features = {**self.config.input_features, **self.config.output_features}
    for key, feature in features.items():
        mode = self.config.normalization_mapping.get(feature.type.value)
        mode = getattr(mode, "value", mode) or "MISSING"
        low, high = batch[key].min().item(), batch[key].max().item()
        print(f"  {key:<32} type {feature.type.value:<7} {mode:<9} range [{low:.2f}, {high:.2f}]")
        if mode in ("MISSING", "IDENTITY"):
            problems.append(f"{key} is not normalized ({feature.type.value}: {mode})")
        elif max(abs(low), abs(high)) > MAX_ABS:
            problems.append(f"{key} has values up to {max(abs(low), abs(high)):.0f}")
    if problems:
        raise SystemExit("INPUT CHECK FAILED: " + "; ".join(problems))
    checked = True
    return _original_forward(self, batch, *args, **kwargs)


if __name__ == "__main__":
    DiffusionPolicy.forward = _checked_forward
    main()
    if not checked:
        raise SystemExit("INPUT CHECK FAILED: the policy never received a batch")
    print("INPUT CHECK PASSED")
