"""Train LeRobot ACT on all demonstrations recorded by mujoco_render.py.

Run in the LeRobot environment (e.g. /root/mujoco_venv/bin/python):
    python src/robot_sim/train_act.py --device cuda
    python src/robot_sim/train_act.py --steps 10 --batch-size 1 --device cpu

Uses both recorded cameras and observation.state to predict chunks of the
recorded six-component actions. Before training, removes idle frames from each
episode, retaining motion and gripper transitions in a separate LeRobot dataset.
Episode boundaries are preserved. --episodes optionally selects source episodes.
Pauses are compressed; retained actions are consecutive at the original FPS.
LeRobot infers feature shapes and normalization statistics from the dataset,
samples future actions at the dataset FPS, and masks padding at episode ends.
Checkpoints include model weights, processors, config, and optimizer state.

Reference: https://huggingface.co/docs/lerobot/act
"""

import argparse
import json
from functools import partial
from pathlib import Path

DEFAULT_DATASET_ROOT = Path(__file__).resolve().parent / "demo_data"


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def main(*, configure_parser=None, policy_config_factory=None) -> None:
    # Direct execution leaves these hooks unset and uses standard ACT.
    # train_act_history.py supplies callbacks to add history arguments and build its config.
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--repo-id", default="jjluhilson/henry_pnp_repo", help="LeRobot dataset identifier")
    parser.add_argument("--episodes", type=int, nargs="+", default=None, help="Source episode indices (default: all)")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/train/act_henry"))
    parser.add_argument("--steps", type=positive_int, default=100_000, help="Number of optimizer updates")
    parser.add_argument("--batch-size", type=positive_int, default=8)
    parser.add_argument("--chunk-size", type=positive_int, default=100, help="Number of future actions to predict")
    parser.add_argument(
        "--n-action-steps",
        type=positive_int,
        default=None,
        help="Actions executed per inference call at deployment (defaults to chunk size)",
    )
    parser.add_argument("--lr", type=float, default=1e-5, help="ACT learning rate; backbone uses LeRobot's default")
    parser.add_argument("--device", choices=("cuda", "cpu"), default=None, help="Default: CUDA if available, else CPU")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--log-freq", type=positive_int, default=100)
    parser.add_argument("--save-freq", type=positive_int, default=5_000)
    parser.add_argument(
        "--motion-epsilon",
        type=float,
        default=1e-4,
        help="Discard idle frames when all four motion deltas are within this tolerance and gripper states do not change",
    )
    if configure_parser is not None:
        configure_parser(parser)
    args = parser.parse_args()

    n_action_steps = (
        args.n_action_steps if args.n_action_steps is not None else args.chunk_size
    )  # only used at inference time - now stored within the trained model but can change without retraining
    if n_action_steps > args.chunk_size:
        parser.error("--n-action-steps must be no greater than --chunk-size")
    if not 0 < args.lr < float("inf"):
        parser.error("--lr must be positive and finite")
    if args.num_workers < 0:
        parser.error("--num-workers must be non-negative")
    if not 0 <= args.motion_epsilon < float("inf"):
        parser.error("--motion-epsilon must be non-negative and finite")

    dataset_root = args.dataset_root.expanduser().resolve()
    info_path = dataset_root / "meta/info.json"
    if not info_path.is_file():
        parser.error(f"No LeRobot metadata at {info_path}; set --dataset-root to your recorded demo_data directory")
    with info_path.open() as file:
        info = json.load(file)
    if info["total_frames"] == 0 or info["total_episodes"] == 0:
        parser.error("The dataset must contain at least one saved, non-empty episode")
    if args.episodes is not None:
        if any(index < 0 or index >= info["total_episodes"] for index in args.episodes):
            parser.error(f"--episodes must contain indices between 0 and {info['total_episodes'] - 1}")
        args.episodes = list(dict.fromkeys(args.episodes))
    required_features = {"observation.workspace_image", "observation.end_effector_image", "observation.state", "action"}
    missing_features = required_features - info["features"].keys()
    if missing_features:
        parser.error(f"Dataset is missing required features: {sorted(missing_features)}")

    output_dir = args.output_dir.expanduser().resolve()
    if output_dir.exists():
        parser.error(f"Output directory already exists: {output_dir}; choose a new --output-dir")

    # Import after argument parsing so --help works outside the training environment.
    import torch
    from lerobot.configs.default import DatasetConfig
    from lerobot.configs.train import TrainPipelineConfig
    from lerobot.policies.act.configuration_act import ACTConfig
    from lerobot.scripts.lerobot_train import train

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this Python environment; use --device cpu or a CUDA-enabled PyTorch")

    from preprocess_demonstrations import preprocess_dataset

    training_root = output_dir.parent / "datasets" / output_dir.name
    training_repo_id = preprocess_dataset(
        args.repo_id, dataset_root, training_root, episodes=args.episodes, motion_epsilon=args.motion_epsilon
    )
    make_policy_config = (
        ACTConfig if policy_config_factory is None else partial(policy_config_factory, args, info["fps"])
    )
    # For history, partial binds (args, fps) to make_history_config; the shared
    # device/chunk/optimizer arguments below are then passed through **kwargs.
    config = TrainPipelineConfig(
        dataset=DatasetConfig(repo_id=training_repo_id, root=str(training_root)),
        env=None,  # No rollout evaluation: MujocoEnv is not a LeRobot evaluation environment
        policy=make_policy_config(
            device=device,
            push_to_hub=False,
            chunk_size=args.chunk_size,
            n_action_steps=n_action_steps,
            optimizer_lr=args.lr,
        ),
        output_dir=output_dir,
        job_name="act_henry",
        steps=args.steps,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
        log_freq=args.log_freq,
        save_freq=args.save_freq,
        save_checkpoint=True,
    )
    print(
        f"Training ACT on all preprocessed episodes at {info['fps']} FPS, chunk size {args.chunk_size}, device {device}",
        flush=True,
    )
    # LeRobot creates the policy from config.policy.type. For "act_history", its
    # registry finds ACTHistoryConfig, then imports modeling_act_history.ACTHistoryPolicy
    # by naming convention. Standard "act" resolves to LeRobot's built-in ACTPolicy.
    # The dataset factory also reads observation_delta_indices: history requests
    # past images/states; standard ACT requests only the current observation.
    train(config)
    print(f"Latest checkpoint: {output_dir / 'checkpoints/last/pretrained_model'}")


if __name__ == "__main__":
    main()
