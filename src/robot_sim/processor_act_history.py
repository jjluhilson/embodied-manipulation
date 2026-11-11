"""Use LeRobot's ACT normalization and device processors for observation histories."""

# Fresh training looks for make_<config.type>_pre_post_processors in the matching
# processor_* module. This alias supplies that required name while using standard
# ACT processing unchanged; LeRobot does not fall back based on the config's parent class.
from lerobot.policies.act.processor_act import (
    make_act_pre_post_processors as make_act_history_pre_post_processors,
)

__all__ = ["make_act_history_pre_post_processors"]
