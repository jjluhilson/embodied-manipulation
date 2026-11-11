"""LeRobot ACT configuration for ordered observations over one second."""

import math
from dataclasses import dataclass

import numpy as np
from lerobot.configs import PreTrainedConfig
from lerobot.policies.act.configuration_act import ACTConfig


def observation_history_offsets(fps: float, n_obs_steps: int = 4) -> list[int]:
    """Ordered observations across the preceding second; one step uses only now."""
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("Observation history requires positive, finite FPS")
    if isinstance(n_obs_steps, bool) or not isinstance(n_obs_steps, (int, np.integer)) or n_obs_steps < 1:
        raise ValueError("n_obs_steps must be a positive integer")
    if n_obs_steps == 1:
        return [0]
    offsets = np.rint(np.linspace(-fps, 0, n_obs_steps)).astype(int)
    if len(np.unique(offsets)) != n_obs_steps:
        raise ValueError(f"Cannot fit {n_obs_steps} distinct observations in one second at {fps:g} FPS")
    return offsets.tolist()


# Importing this module registers "act_history" -> ACTHistoryConfig.
# LeRobot's factories then use these naming conventions:
#   configuration_act_history.ACTHistoryConfig -> modeling_act_history.ACTHistoryPolicy
#   processor_act_history.make_act_history_pre_post_processors
# Keep these entry-point names consistent; inheriting ACTConfig does not provide a processor fallback.
@PreTrainedConfig.register_subclass("act_history")
@dataclass
class ACTHistoryConfig(ACTConfig):
    n_obs_steps: int = 4  # multiple observation steps
    history_fps: float = 25.0
    history_half_life_s: float = 0.5

    def __post_init__(self):
        # ACTConfig rejects observation histories; retain its other constraints.
        PreTrainedConfig.__post_init__(self)
        observation_history_offsets(self.history_fps, self.n_obs_steps)
        if not math.isfinite(self.history_half_life_s) or self.history_half_life_s <= 0:
            raise ValueError("history_half_life_s must be positive and finite")
        if not self.vision_backbone.startswith("resnet"):
            raise ValueError("ACT history requires a ResNet vision backbone")
        if not 1 <= self.n_action_steps <= self.chunk_size:
            raise ValueError("n_action_steps must be between 1 and chunk_size")
        if self.temporal_ensemble_coeff is not None and self.n_action_steps != 1:
            raise ValueError("Temporal ensembling requires n_action_steps=1")

    def validate_features(self):
        super().validate_features()
        if not self.image_features or self.robot_state_feature is None:
            raise ValueError("ACT history requires camera images and observation.state")
        if self.env_state_feature is not None:
            raise ValueError("ACT history uses observation.state rather than environment-state features")

    @property
    def observation_delta_indices(self) -> list[int]:
        # LeRobot converts these frame offsets to seconds to sample historical
        # observation.* features during training. Preprocessing still writes single frames.
        # At 25 FPS, four observations use offsets [-25, -17, -8, 0], oldest to newest.
        return observation_history_offsets(self.history_fps, self.n_obs_steps)

    @property
    def history_weights(self) -> list[float]:
        """Relative attention priors; the current observation has weight one."""
        return [
            2 ** (offset / (self.history_fps * self.history_half_life_s)) for offset in self.observation_delta_indices
        ]
