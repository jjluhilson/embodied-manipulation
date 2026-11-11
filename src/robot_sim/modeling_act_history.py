"""ACT with temporal embeddings and a recency prior for image/state histories.

The action loss, action queue, optimizer groups, and CVAE objective remain those
of LeRobot ACT. Attention receives log(recency_weight) as an additive key bias,
so recent observations have a larger prior while learned attention can still
use relevant older observations. No historical observations are averaged away.
"""

from collections import deque

import torch
from configuration_act_history import ACTHistoryConfig
from lerobot.policies.act.modeling_act import (
    ACT,
    ACTDecoder,
    ACTDecoderLayer,
    ACTPolicy,
    ACTTemporalEnsembler,
    create_sinusoidal_pos_embedding,
)
from lerobot.policies.pretrained import PreTrainedPolicy
from lerobot.utils.constants import ACTION, OBS_IMAGES, OBS_STATE
from torch import Tensor, nn


class HistoryACTDecoderLayer(ACTDecoderLayer):
    """LeRobot's decoder layer with a recency bias on observation cross-attention."""

    def forward(self, x, encoder_out, decoder_pos_embed=None, encoder_pos_embed=None, key_padding_mask=None):
        skip = x
        if self.pre_norm:
            x = self.norm1(x)
        q = k = self.maybe_add_pos_embed(x, decoder_pos_embed)
        x = skip + self.dropout1(self.self_attn(q, k, value=x, need_weights=False)[0])
        x = x if self.pre_norm else self.norm1(x)
        skip = x
        if self.pre_norm:
            x = self.norm2(x)
        x = self.multihead_attn(
            query=self.maybe_add_pos_embed(x, decoder_pos_embed),
            key=self.maybe_add_pos_embed(encoder_out, encoder_pos_embed),
            value=encoder_out,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )[0]
        x = skip + self.dropout2(x)
        x = x if self.pre_norm else self.norm2(x)
        skip = x
        if self.pre_norm:
            x = self.norm3(x)
        x = skip + self.dropout3(self.linear2(self.dropout(self.activation(self.linear1(x)))))
        return x if self.pre_norm else self.norm3(x)


class HistoryACTDecoder(ACTDecoder):
    def __init__(self, config):
        nn.Module.__init__(self)
        self.layers = nn.ModuleList([HistoryACTDecoderLayer(config) for _ in range(config.n_decoder_layers)])
        self.norm = nn.LayerNorm(config.dim_model)

    def forward(self, x, encoder_out, decoder_pos_embed=None, encoder_pos_embed=None, key_padding_mask=None):
        for layer in self.layers:
            x = layer(x, encoder_out, decoder_pos_embed, encoder_pos_embed, key_padding_mask)
        return self.norm(x)


class HistoryACT(ACT):
    def __init__(self, config: ACTHistoryConfig):
        super().__init__(config)
        # The custom decoder passes the same recency bias to cross-attention.
        self.decoder = HistoryACTDecoder(config)
        # One learned position vector per history slot, ordered oldest to newest;
        # the same time vector identifies that slot's state and both camera views.
        self.temporal_pos_embed = nn.Embedding(config.n_obs_steps, config.dim_model)
        self.camera_pos_embed = nn.Embedding(len(config.image_features), config.dim_model)
        nn.init.normal_(self.temporal_pos_embed.weight, std=0.02)
        nn.init.normal_(self.camera_pos_embed.weight, std=0.02)
        self.register_buffer("history_log_weights", torch.tensor(config.history_weights).log())
        if config.use_vae:
            self.vae_encoder_pos_enc = create_sinusoidal_pos_embedding(
                1 + config.n_obs_steps + config.chunk_size, config.dim_model
            ).unsqueeze(0)

    def _latent(self, batch: dict[str, Tensor], states: Tensor):
        batch_size = states.shape[0]
        if not self.config.use_vae or not self.training:
            return states.new_zeros(batch_size, self.config.latent_dim), None, None

        cls = self.vae_encoder_cls_embed.weight.unsqueeze(0).expand(batch_size, -1, -1)
        state_tokens = self.vae_encoder_robot_state_input_proj(states) + self.temporal_pos_embed.weight
        action_tokens = self.vae_encoder_action_input_proj(batch[ACTION])
        tokens = torch.cat([cls, state_tokens, action_tokens], dim=1).transpose(0, 1)
        bias = (
            torch.cat(
                [
                    self.history_log_weights.new_zeros(1),
                    self.history_log_weights,
                    self.history_log_weights.new_zeros(self.config.chunk_size),
                ]
            )
            .to(dtype=tokens.dtype)
            .unsqueeze(0)
            .expand(batch_size, -1)
            .clone()
        )
        bias[:, 1 + self.config.n_obs_steps :].masked_fill_(batch["action_is_pad"].bool(), float("-inf"))
        encoded = self.vae_encoder(
            tokens,
            pos_embed=self.vae_encoder_pos_enc.transpose(0, 1).to(dtype=tokens.dtype),
            key_padding_mask=bias,
        )[0]
        mu, log_variance = self.vae_encoder_latent_output_proj(encoded).chunk(2, dim=-1)
        latent = mu + (0.5 * log_variance).exp() * torch.randn_like(mu)
        return latent, mu, log_variance

    def forward(self, batch: dict[str, Tensor]):
        states = batch[OBS_STATE]
        if states.ndim != 3 or states.shape[1] != self.config.n_obs_steps:
            raise ValueError(f"Expected observation.state with shape (batch, {self.config.n_obs_steps}, state_dim)")
        batch_size, history_steps = states.shape[:2]
        latent, mu, log_variance = self._latent(batch, states)

        tokens = [self.encoder_latent_input_proj(latent).unsqueeze(0)]
        positions = [self.encoder_1d_feature_pos_embed.weight[0].view(1, 1, -1).expand(1, batch_size, -1)]
        biases = [self.history_log_weights.new_zeros(1)]

        tokens.append(self.encoder_robot_state_input_proj(states).transpose(0, 1))
        state_positions = self.temporal_pos_embed.weight + self.encoder_1d_feature_pos_embed.weight[1]
        positions.append(state_positions.unsqueeze(1).expand(-1, batch_size, -1))
        biases.append(self.history_log_weights)

        for camera_index, images in enumerate(batch[OBS_IMAGES]):
            if images.ndim != 5 or images.shape[:2] != states.shape[:2]:
                raise ValueError(
                    f"Expected each camera history with shape (batch, {self.config.n_obs_steps}, 3, height, width)"
                )
            features = self.backbone(images.flatten(0, 1))["feature_map"]
            spatial_positions = self.encoder_cam_feat_pos_embed(features).to(dtype=features.dtype)
            spatial_positions = spatial_positions.expand(batch_size * history_steps, -1, -1, -1)
            features = self.encoder_img_feat_input_proj(features)
            channels = features.shape[1]
            pixels = features.shape[-2] * features.shape[-1]
            features = features.reshape(batch_size, history_steps, channels, pixels).permute(1, 3, 0, 2)
            spatial_positions = spatial_positions.reshape(batch_size, history_steps, channels, pixels).permute(
                1, 3, 0, 2
            )
            image_positions = (
                spatial_positions
                + self.temporal_pos_embed.weight[:, None, None, :]
                + self.camera_pos_embed.weight[camera_index]
            )
            tokens.append(features.reshape(history_steps * pixels, batch_size, channels))
            positions.append(image_positions.reshape(history_steps * pixels, batch_size, channels))
            biases.append(self.history_log_weights.repeat_interleave(pixels))

        tokens = torch.cat(tokens, dim=0)
        positions = torch.cat(positions, dim=0).to(dtype=tokens.dtype)
        # A float key_padding_mask is added to attention scores before softmax.
        # Adding log(weight) gives each observation its configured recency prior.
        bias = torch.cat(biases).to(dtype=tokens.dtype).unsqueeze(0).expand(batch_size, -1)
        encoded = self.encoder(tokens, pos_embed=positions, key_padding_mask=bias)
        decoder_input = tokens.new_zeros(self.config.chunk_size, batch_size, self.config.dim_model)
        decoded = self.decoder(
            decoder_input,
            encoded,
            decoder_pos_embed=self.decoder_pos_embed.weight.unsqueeze(1),
            encoder_pos_embed=positions,
            key_padding_mask=bias,
        )
        return self.action_head(decoded.transpose(0, 1)), (mu, log_variance)


# LeRobot discovers this class from ACTHistoryConfig's module/class names.
# ACTPolicy still supplies the loss, optimizer grouping, and action queue.
class ACTHistoryPolicy(ACTPolicy):
    config_class = ACTHistoryConfig
    name = "act_history"
    # These strings reference layer class names for optional distributed wrapping.
    _fsdp_wrap_modules = ["ACTEncoderLayer", "HistoryACTDecoderLayer"]

    def __init__(self, config: ACTHistoryConfig, **kwargs):
        PreTrainedPolicy.__init__(self, config)
        config.validate_features()
        # Inherited ACTPolicy.forward()/predict_action_chunk() call self.model,
        # so this is where the neural computation switches to the history model.
        self.model = HistoryACT(config)
        if config.temporal_ensemble_coeff is not None:
            self.temporal_ensembler = ACTTemporalEnsembler(config.temporal_ensemble_coeff, config.chunk_size)
        self.reset()

    def reset(self):
        super().reset()
        # Retain enough consecutive frames to reach the oldest requested offset.
        self._observation_history = deque(maxlen=1 - min(self.config.observation_delta_indices))

    # Training calls inherited forward() with dataset-sampled (B, T, ...) histories.
    # Inference calls select_action() with one (B, ...) observation, so we assemble history here.
    @torch.no_grad()
    def select_action(self, batch: dict[str, Tensor]) -> Tensor:
        # Keep every observation, including while ACT consumes its action queue.
        self._observation_history.append({key: batch[key] for key in self.config.input_features})
        frames = list(self._observation_history)
        # At episode start, repeat the earliest frame to match training's history padding.
        selected = [frames[max(0, len(frames) - 1 + offset)] for offset in self.config.observation_delta_indices]
        history_batch = dict(batch)
        for key in self.config.input_features:
            # Time axis: states become (B, T, 6), camera images become (B, T, 3, H, W).
            history_batch[key] = torch.stack([frame[key] for frame in selected], dim=1)
        # Base ACT predicts only when its action queue is empty. Buffering above
        # happens every call, so queued actions do not prevent history updates.
        return super().select_action(history_batch)
