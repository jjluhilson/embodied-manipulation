"""Train the experimental ACT history variant with ordered image/state observations.

Uses the same preprocessing and training loop as train_act.py. The history
variant adds temporal embeddings and recency-biased attention to LeRobot ACT.

    python src/robot_sim/train_act_history.py --device cuda --n-obs-steps 4
"""

from pathlib import Path

from train_act import main as train_act
from train_act import positive_int


def configure_parser(parser):
    parser.description = __doc__
    parser.set_defaults(output_dir=Path(__file__).resolve().parent / "outputs/train/act_history")
    parser.add_argument(
        "--n-obs-steps",
        type=positive_int,
        default=4,
        help="Image/state observations across the preceding second; 1 uses only the current observation",
    )
    parser.add_argument(
        "--history-half-life",
        type=float,
        default=0.5,
        help="Seconds for an observation's attention prior to halve (default: 0.5)",
    )


def make_history_config(args, fps, **kwargs):
    # Importing this module registers "act_history" with LeRobot before train() runs.
    from configuration_act_history import ACTHistoryConfig

    config = ACTHistoryConfig(
        n_obs_steps=args.n_obs_steps,
        history_fps=fps,
        history_half_life_s=args.history_half_life,
        **kwargs,
    )
    print(
        f"History offsets: {config.observation_delta_indices}; "
        f"relative recency weights: {[round(weight, 3) for weight in config.history_weights]}",
        flush=True,
    )
    return config


def main():
    # Only the parser/configuration differ; preprocessing and LeRobot's training loop
    # are shared. Returning ACTHistoryConfig selects the history model through its registry.
    train_act(configure_parser=configure_parser, policy_config_factory=make_history_config)


if __name__ == "__main__":
    main()
