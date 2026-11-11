"""Deploy an experimental ACT history checkpoint using the shared ACT simulation loop.

The checkpoint determines observation count and recency weighting. History is
updated every recorded frame, including while queued actions execute.

    python src/robot_sim/infer_act_history.py
    python src/robot_sim/infer_act_history.py --checkpoint path/to/pretrained_model
"""

from pathlib import Path

from configuration_act_history import ACTHistoryConfig
from infer_act import main as infer_act
from modeling_act_history import ACTHistoryPolicy

DEFAULT_CHECKPOINT = Path(__file__).resolve().parent / "outputs/train/act_history/checkpoints/last/pretrained_model"


def configure_parser(parser):
    parser.description = __doc__
    parser.set_defaults(checkpoint=str(DEFAULT_CHECKPOINT))


def main():
    # These explicit class arguments replace the standard defaults in infer_act.main.
    # ACTHistoryPolicy itself maintains history; this entry point adds no second buffer.
    infer_act(
        configure_parser=configure_parser,
        config_class=ACTHistoryConfig,
        policy_class=ACTHistoryPolicy,
    )


if __name__ == "__main__":
    main()
