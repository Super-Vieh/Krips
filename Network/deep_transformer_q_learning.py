import math

import torch
import torch.nn as nn
import numpy as np
from typing import Optional, Union
from Network import (
    ObservationEmbeddingRepresentation,
    ActionEmbeddingRepresentation,
)
from Network import PosEnum, PositionEncoding
from Network import GRUGate, ResGate
from Network import TransformerLayer, TransformerIdentityLayer

#Initialisiert gewichte
def init_weights(module):
    if isinstance(module, (nn.Linear, nn.Embedding)):
        module.weight.data.normal_(mean=0.0, std=0.02)
        if isinstance(module, nn.Linear) and module.bias is not None:
            module.bias.data.zero_()
    elif isinstance(module, nn.MultiheadAttention):
        module.in_proj_weight.data.normal_(mean=0.0, std=0.02)
        module.out_proj.weight.data.normal_(mean=0.0, std=0.02)
        module.in_proj_bias.data.zero_()
    elif isinstance(module, nn.LayerNorm):
        module.bias.data.zero_()
        module.weight.data.fill_(1.0)


class DTQN(nn.Module):
    """Deep Transformer Q-Network for partially observable reinforcement learning.

    Args:
        obs_dim:            The length of the observation vector.
        num_actions:        The number of possible environments actions.
        embed_per_obs_dim:  Used for discrete observation space. Length of the embed for each
            element in the observation dimension.
        action_dim:         The number of features to give the action.
        inner_embed_size:   The dimensionality of the network. Referred to as d_k by the
            original transformer.
        num_heads:          The number of heads to use in the MultiHeadAttention.
        num_layers:         The number of transformer blocks to use.
        history_len:        The maximum number of observations to take in.
        dropout:            Dropout percentage. Default: `0.0`
        gate:               Which layer to use after the attention and feedforward submodules (choices: `res`
            or `gru`). Default: `res`
        identity:           Whether or not to use identity map reordering. Default: `False`
        pos:                The kind of position encodings to use. `0` uses no position encodings, `1` uses
            learned position encodings, and `sin` uses sinusoidal encodings. Default: `1`
        discrete:           Whether or not the environment has discrete observations. Default: `False`
        vocab_sizes:        If discrete env only. Represents the number of observations in the
            environment. If the environment has multiple obs dims with different number
            of observations in each dim, this can be supplied as a vector. Default: `None`
    """

    def __init__(
        self,
        obs_dim: int, #=1776
        num_actions: int,
        embed_per_obs_dim: int,# embeding vektor länge
        action_dim: int,
        inner_embed_size: int,# Größe des encodierten State
        num_heads: int,
        num_layers: int,
        history_len: int,
        dropout: float = 0.0,
        gate: str = "res",
        identity: bool = False,
        pos: Union[str, int] = 1,
        discrete: bool = False,
        vocab_sizes: Optional[Union[np.ndarray, int]] = None,#Menge and ellementen die encodiert werden müssen
        bag_size: int = 0,
        qk_norm: str = "none",
        attention_entropy_regularization: bool = False,
        attention_entropy_target_fraction: float = 0.8,
        attention_entropy_targets: Optional[Union[list, tuple]] = None,
        attention_entropy_temperature_init: float = 0.01,
        attention_entropy_temperature_min: float = 1e-4,
        attention_entropy_temperature_max: float = 10.0,
        aux_card_task: bool = False,
        aux_card_hidden: int = 64,
        aux_card_stock_depth: int = 13,
        aux_card_reserve_depth: int = 13,
        aux_card_position_stride: int = 1,
        aux_card_types: int = 52,
        aux_feedback_experimental: bool = False,
        aux_feedback_steps: int = 1,
        aux_feedback_hidden: int = 32,
        aux_feedback_detach: bool = False,
        **kwargs,
    ):
        super().__init__()
        self.obs_dim = obs_dim
        self.discrete = discrete
        # Input Embedding: Allocate space for the action embedding
        obs_output_dim = inner_embed_size - action_dim
        if action_dim > 0:
            self.action_embedding = ActionEmbeddingRepresentation(
                num_actions=num_actions, action_dim=action_dim
            )
        else:
            self.action_embedding = None
        # Image observation domains
        if isinstance(obs_dim, tuple):
            self.obs_embedding = (
                ObservationEmbeddingRepresentation.make_image_representation(
                    obs_dim=obs_dim, outer_embed_size=obs_output_dim
                )
            )
        # Discrete or MultiDiscrete observation domains
        elif discrete:
            self.obs_embedding = (
                ObservationEmbeddingRepresentation.make_discrete_representation(
                    vocab_sizes=vocab_sizes,
                    obs_dim=obs_dim,
                    embed_per_obs_dim=embed_per_obs_dim,
                    outer_embed_size=obs_output_dim,
                )
            )
        # Continuous observation domains
        else:
            self.obs_embedding = (
                ObservationEmbeddingRepresentation.make_continuous_representation(
                    obs_dim=obs_dim, outer_embed_size=obs_output_dim
                )
            )

        pos_function_map = {
            PosEnum.LEARNED: PositionEncoding.make_learned_position_encoding,
            PosEnum.SIN: PositionEncoding.make_sinusoidal_position_encoding,
            PosEnum.NONE: PositionEncoding.make_empty_position_encoding,
        }
        self.position_embedding = pos_function_map[PosEnum(pos)](
            context_len=history_len, embed_dim=inner_embed_size
        )

        self.dropout = nn.Dropout(dropout)

        if gate == "gru":
            attn_gate = GRUGate(embed_size=inner_embed_size)
            mlp_gate = GRUGate(embed_size=inner_embed_size)
        elif gate == "res":
            attn_gate = ResGate()
            mlp_gate = ResGate()
        else:
            raise ValueError("Gate must be one of `gru`, `res`")

        if identity:
            transformer_block = TransformerIdentityLayer
        else:
            transformer_block = TransformerLayer
        self.transformer_layers = nn.Sequential(
            *[
                transformer_block(
                    num_heads,
                    inner_embed_size,
                    history_len,
                    dropout,
                    attn_gate,
                    mlp_gate,
                    qk_norm=qk_norm,
                )
                for _ in range(num_layers)
            ]
        )

        self.qk_norm = qk_norm
        self.use_attention_entropy = bool(attention_entropy_regularization)
        self.attention_entropy_target_fraction = float(
            attention_entropy_target_fraction
        )
        self.attention_entropy_temperature_min = float(
            attention_entropy_temperature_min
        )
        self.attention_entropy_temperature_max = float(
            attention_entropy_temperature_max
        )
        if self.use_attention_entropy:
            if attention_entropy_targets is not None:
                targets = torch.tensor(
                    attention_entropy_targets, dtype=torch.float32
                )
                if targets.ndim != 2 or targets.shape[0] != num_layers:
                    raise ValueError(
                        "attention_entropy_targets must have shape (num_layers, 2)"
                    )
                self.register_buffer(
                    "attention_entropy_targets_buffer", targets
                )
            else:
                self.register_buffer(
                    "attention_entropy_targets_buffer",
                    torch.zeros((num_layers, 2), dtype=torch.float32),
                )
            self.attention_entropy_targets_explicit = (
                attention_entropy_targets is not None
            )
            self.attention_entropy_temperature = nn.Parameter(
                torch.full(
                    (num_layers, 2),
                    math.log(float(attention_entropy_temperature_init)),
                )
            )
        else:
            self.attention_entropy_targets_explicit = False
            self.attention_entropy_temperature = None
        self.aux_card_task = bool(aux_card_task)
        self.aux_card_types = int(aux_card_types)
        self.aux_card_position_stride = max(1, int(aux_card_position_stride))
        self.aux_card_slot_count = (
            2 * int(aux_card_stock_depth) + 2 * int(aux_card_reserve_depth)
            if self.aux_card_task
            else 0
        )
        if self.aux_card_task:
            if self.aux_card_slot_count <= 0:
                raise ValueError("aux_card_task requires positive depths")
            self.aux_card_head = nn.Sequential(
                nn.Linear(inner_embed_size, aux_card_hidden),
                nn.ReLU(),
                nn.Linear(
                    aux_card_hidden,
                    self.aux_card_slot_count * self.aux_card_types,
                ),
            )
        else:
            self.aux_card_head = None
        self.aux_feedback_experimental = bool(aux_feedback_experimental)
        if self.aux_feedback_experimental and not self.aux_card_task:
            raise ValueError(
                "aux_feedback_experimental requires aux_card_task"
            )
        self.aux_feedback_steps = (
            max(1, int(aux_feedback_steps))
            if self.aux_feedback_experimental
            else 0
        )
        self.aux_feedback_detach = bool(aux_feedback_detach)
        if self.aux_feedback_experimental:
            feedback_input_size = (
                self.aux_card_slot_count * self.aux_card_types
            )
            self.aux_feedback_proj = nn.Sequential(
                nn.Linear(
                    feedback_input_size,
                    max(1, int(aux_feedback_hidden)),
                ),
                nn.ReLU(),
                nn.Linear(
                    max(1, int(aux_feedback_hidden)),
                    inner_embed_size,
                ),
            )
        else:
            self.aux_feedback_proj = None

        self.bag_size = bag_size
        self.bag_attn_weights = None
        if bag_size > 0:
            self.bag_attention = nn.MultiheadAttention(
                inner_embed_size,
                num_heads,
                dropout=dropout,
                batch_first=True,
            )
            self.ffn = nn.Sequential(
                nn.Linear(inner_embed_size * 2, inner_embed_size),
                nn.ReLU(),
                nn.Linear(inner_embed_size, num_actions),
            )
        else:
            self.ffn = nn.Sequential(
                nn.Linear(inner_embed_size, inner_embed_size),
                nn.ReLU(),
                nn.Linear(inner_embed_size, num_actions),
            )

        self.history_len = history_len
        self.apply(init_weights)

    def encode_observations(self, obss: torch.Tensor) -> torch.Tensor:
        if not self.discrete:
            target_dtype = self.position_embedding.position_encoding.dtype
            if obss.dtype != target_dtype:
                obss = obss.to(target_dtype)
        return self.obs_embedding(obss)

    def attention_entropy_losses(
        self,
        entropies: list[torch.Tensor],
        lengths: torch.Tensor,
    ) -> torch.Tensor:
        device = entropies[0].device
        batch, _, seq_len = entropies[0].shape
        positions = torch.arange(seq_len, device=device)
        valid_other = positions.unsqueeze(0) < (lengths.unsqueeze(1) - 1)
        last_positions = (lengths - 1).clamp_min(0)
        batch_index = torch.arange(batch, device=device)
        layer_means = []
        for entropy in entropies:
            head_mean = entropy.mean(dim=1)
            last_mean = head_mean[batch_index, last_positions].mean()
            if valid_other.any():
                other_mean = head_mean[valid_other].mean()
            else:
                other_mean = last_mean
            layer_means.append(torch.stack([other_mean, last_mean]))
        group_means = torch.stack(layer_means)
        temperature = torch.exp(self.attention_entropy_temperature).clamp(
            min=self.attention_entropy_temperature_min,
            max=self.attention_entropy_temperature_max,
        )
        temperature_no_grad = temperature.detach()
        if self.attention_entropy_targets_explicit:
            targets = self.attention_entropy_targets_buffer.to(group_means.dtype)
        else:
            max_entropy = torch.log(
                torch.arange(
                    seq_len, device=device, dtype=group_means.dtype
                ) + 1.0
            )
            last_max = max_entropy[-1]
            if seq_len > 1:
                other_max = max_entropy[1:].mean()
            else:
                other_max = last_max
            group_targets = torch.stack([other_max, last_max]) * (
                self.attention_entropy_target_fraction
            )
            targets = group_targets.unsqueeze(0).expand_as(group_means)
        attention_loss = -(temperature_no_grad * group_means).mean()
        temperature_loss = (
            temperature * (group_means.detach() - targets)
        ).mean()
        return attention_loss + temperature_loss

    def aux_card_position_indices(self, seq_len: int, device) -> Optional[torch.Tensor]:
        stride = self.aux_card_position_stride
        if stride <= 1:
            return None
        positions = torch.arange(
            seq_len - 1, -1, -stride, device=device
        )
        return torch.flip(positions, dims=(0,))

    def aux_card_logits_from_hidden(self, hidden_state: torch.Tensor) -> torch.Tensor:
        positions = self.aux_card_position_indices(
            hidden_state.size(1), hidden_state.device
        )
        selected = (
            hidden_state
            if positions is None
            else hidden_state.index_select(1, positions)
        )
        logits = self.aux_card_head(selected)
        return logits.view(
            hidden_state.size(0),
            selected.size(1),
            self.aux_card_slot_count,
            self.aux_card_types,
        )

    def forward(
        self,
        obss: torch.Tensor,
        actions: Optional[torch.Tensor] = None,
        bag_obss: Optional[torch.Tensor] = None,
        bag_actions: Optional[torch.Tensor] = None,
        precomputed_obs_embedding: Optional[torch.Tensor] = None,
        return_extras: bool = False,
        capture_attention: bool = False,
        valid_lengths: Optional[torch.Tensor] = None,
        noise_std: Optional[float] = None,
        compute_aux_card: bool = True,
        use_aux_feedback: bool = False,
    ):
        """
        obss    is  batch x seq_len  x obs_dim
        actions is  batch x seq_len  x       1
        bag     is  batch x bag_size x obs_dim
        """
        history_len = obss.size(1)
        assert (
            history_len <= self.history_len
        ), "Cannot forward, history is longer than expected."

        # If the observations are images, obs_dim is the dimensions of the image
        obs_dim = obss.size()[2:] if len(obss.size()) > 3 else obss.size(2)
        assert (
            obs_dim == self.obs_dim
        ), f"Obs dim is incorrect. Expected {self.obs_dim} got {obs_dim}"

        if precomputed_obs_embedding is None:
            token_embeddings = self.encode_observations(obss)
        else:
            token_embeddings = precomputed_obs_embedding

        # Just to keep shapes correct if we choose to disble including actions
        if self.action_embedding is not None:
            # [batch x seq_len x 1] -> [batch x seq_len x action_embed]
            action_embed = self.action_embedding(actions)

            if history_len > 1:
                action_embed = torch.roll(action_embed, 1, 1)
                # First observation in the sequence doesn't have a previous action, so zero the features
                action_embed[:, 0, :] = 0.0
            token_embeddings = torch.concat([action_embed, token_embeddings], dim=-1)

        feedback = None
        passes = (
            self.aux_feedback_steps
            if self.aux_feedback_proj is not None and use_aux_feedback
            else 0
        )
        for pass_index in range(passes + 1):
            final_pass = pass_index == passes
            pass_tokens = (
                token_embeddings
                if feedback is None
                else token_embeddings + feedback
            )
            hidden = self.dropout(
                pass_tokens
                + self.position_embedding()[:, :history_len, :]
            )
            return_entropy = bool(
                final_pass
                and return_extras
                and self.use_attention_entropy
            )
            capture_step = bool(
                final_pass and capture_attention and return_extras
            )
            for layer in self.transformer_layers:
                hidden = layer(
                    hidden,
                    noise_std=noise_std,
                    capture_attention=capture_step,
                    return_entropy=return_entropy,
                    valid_lengths=valid_lengths,
                )
            if not final_pass:
                all_logits = self.aux_card_head(hidden)
                all_logits = all_logits.view(
                    hidden.size(0),
                    history_len,
                    self.aux_card_slot_count,
                    self.aux_card_types,
                )
                feedback_distribution = torch.softmax(all_logits, dim=-1)
                if self.aux_feedback_detach:
                    feedback_distribution = feedback_distribution.detach()
                projected = self.aux_feedback_proj(
                    feedback_distribution.flatten(2)
                )
                if history_len > 1:
                    feedback = torch.cat(
                        (
                            torch.zeros_like(projected[:, :1, :]),
                            projected[:, :-1, :],
                        ),
                        dim=1,
                    )
                else:
                    feedback = torch.zeros_like(projected)
        working_memory = hidden

        if self.bag_size > 0:
            # [batch x bag_size x action_embed] + [batch x bag_size x obs_embed] -> [batch x bag_size x model_embed]
            if self.action_embedding is not None:
                bag_embeddings = torch.concat(
                    [self.action_embedding(bag_actions), self.obs_embedding(bag_obss)],
                    dim=-1,
                )
            else:
                bag_embeddings = self.obs_embedding(bag_obss)
            # [batch x seq_len x model_embed] x [batch x bag_size x model_embed] -> [batch x seq_len x model_embed]
            persistent_memory, self.attn_weights = self.bag_attention(
                working_memory, bag_embeddings, bag_embeddings
            )
            output = self.ffn(torch.concat([working_memory, persistent_memory], dim=-1))
        else:
            output = self.ffn(working_memory)

        output = output[:, -history_len:, :]
        if not return_extras:
            return output
        extras = {}
        if capture_attention:
            extras["attention_stats"] = [
                layer.last_attention_stats
                for layer in self.transformer_layers
            ]
        if self.use_attention_entropy:
            extras["attention_entropies"] = [
                layer.last_attention_entropy
                for layer in self.transformer_layers
            ]
        if self.aux_card_task:
            extras["hidden_state"] = working_memory
            if compute_aux_card:
                extras["aux_card_logits"] = self.aux_card_logits_from_hidden(
                    working_memory
                )
                positions = self.aux_card_position_indices(
                    working_memory.size(1), working_memory.device
                )
                if positions is not None:
                    extras["aux_card_positions"] = positions
        return output, extras