"""Resume LeRobot training from a checkpoint using its saved configuration and training state."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "checkpoint", type=Path, help="Checkpoint directory, pretrained_model directory, or train_config.json"
    )
    parser.add_argument("--steps", type=int, required=True, help="New total training steps, including completed steps")
    args = parser.parse_args()

    config_path = args.checkpoint.expanduser().resolve()
    if config_path.is_dir():
        if (config_path / "pretrained_model").is_dir():
            config_path = config_path / "pretrained_model"
        config_path = config_path / "train_config.json"
    if not config_path.is_file() or config_path.name != "train_config.json":
        parser.error(f"Training configuration not found: {config_path}")

    state_path = config_path.parent.parent / "training_state/training_step.json"
    if not state_path.is_file():
        parser.error(f"Training state not found: {state_path}")
    with state_path.open() as file:
        completed_steps = json.load(file)["step"]
    if args.steps <= completed_steps:
        parser.error(f"--steps must exceed the checkpoint's {completed_steps} completed steps")

    with config_path.open() as file:
        config = json.load(file)
    dataset_root = config["dataset"]["root"]
    if dataset_root and not (Path(dataset_root) / "meta/info.json").is_file():
        parser.error(f"Saved training dataset not found: {dataset_root}; run in the original training environment")

    print(f"Resuming from step {completed_steps} to {args.steps} total steps", flush=True)
    if config["policy"]["type"] == "act_history":
        # Register the local config before LeRobot parses its saved "act_history" type;
        # the registry then locates the model/processor using the same naming conventions as training.
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        import configuration_act_history  # noqa: F401 -- register the optional history policy
        from lerobot.scripts.lerobot_train import train

        sys.argv = [sys.argv[0], f"--config_path={config_path}", "--resume=true", f"--steps={args.steps}"]
        train()
        sys.exit(0)

    subprocess.run(
        [
            sys.executable,
            "-m",
            "lerobot.scripts.lerobot_train",
            f"--config_path={config_path}",
            "--resume=true",
            f"--steps={args.steps}",
        ],
        check=True,
    )
