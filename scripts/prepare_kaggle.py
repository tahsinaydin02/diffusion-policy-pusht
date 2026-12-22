"""Prepare a Kaggle run of notebooks/train_eval_kaggle.ipynb.

Copies the notebook with changed parameters and a kernel-metadata.json (private, T4 GPU,
internet on) into outputs/kaggle/<slug>/. It uploads nothing: it prints the push command.

    python scripts/prepare_kaggle.py --user <kaggle-username> speed-test
    python scripts/prepare_kaggle.py --user <kaggle-username> image --steps 30000
    python scripts/prepare_kaggle.py --user <kaggle-username> keypoints --steps 30000

`image` (run A) and `keypoints` (run B) each train and evaluate one policy in its own session,
because both together come too close to Kaggle's 12 h limit. Use the same --steps for both.
"""
import argparse
import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
NOTEBOOK = REPO / "notebooks" / "train_eval_kaggle.ipynb"


def set_params(notebook, params):
    """Replace `NAME = value` lines in the parameter cell, the first code cell."""
    cell = next(c for c in notebook["cells"] if c["cell_type"] == "code")
    src = "".join(cell["source"])
    for name, value in params.items():
        src, n = re.subn(rf"^{name} = .*$", f"{name} = {value!r}", src, flags=re.M)
        if n != 1:
            raise ValueError(f"Expected one line '{name} = ...' in the parameter cell, found {n}")
    cell["source"] = src.splitlines(keepends=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--user", required=True, help="Kaggle username")
    parser.add_argument("mode", choices=["speed-test", "image", "keypoints"])
    parser.add_argument("--steps", type=int, help="training steps, required for image and keypoints")
    args = parser.parse_args()

    if args.mode == "speed-test":
        params = {f"RUN_{x}": False for x in ("TRAIN_A", "TRAIN_B", "EVAL_A", "EVAL_B")}
        timeout_s = 3600  # cap, in case a run hangs
    else:
        if not args.steps:
            parser.error(f"'{args.mode}' needs --steps, chosen from the measured speed")
        other = "B" if args.mode == "image" else "A"
        params = {"STEPS": args.steps, "RUN_SPEED_TEST": False, f"RUN_TRAIN_{other}": False, f"RUN_EVAL_{other}": False}
        timeout_s = 12 * 3600

    title = f"PushT Diffusion Policy {args.mode.replace('-', ' ')}"
    slug = title.lower().replace(" ", "-")
    folder = REPO / "outputs" / "kaggle" / slug
    folder.mkdir(parents=True, exist_ok=True)

    notebook = json.loads(NOTEBOOK.read_text())
    set_params(notebook, params)
    (folder / NOTEBOOK.name).write_text(json.dumps(notebook, indent=1) + "\n")
    metadata = {
        "id": f"{args.user}/{slug}",
        "title": title,
        "code_file": NOTEBOOK.name,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "machine_shape": "NvidiaTeslaT4",
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }
    (folder / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")

    path = folder.relative_to(REPO)
    print(f"Prepared {path} with {params}")
    print(f"Start:  .venv/bin/kaggle kernels push -p {path} --timeout {timeout_s}")
    print(f"Status: .venv/bin/kaggle kernels status {args.user}/{slug}")
    # Only the zip: a training run also leaves a 3 GB checkpoint in the Kaggle output.
    print(
        f"Fetch:  .venv/bin/kaggle kernels output {args.user}/{slug} "
        f"-p outputs/kaggle_out/{slug} --file-pattern pusht_results.zip"
    )


if __name__ == "__main__":
    main()
