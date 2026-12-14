from __future__ import annotations

import torch as T
import torch.nn.functional as F

from Agent.agent_dqn import AgentDQN
from Network.normal_q_learning import QNetwork


class AgentDoubleDQN(AgentDQN):
    """Double DQN: Das Online-Netz wählt a*, das Target-Netz bewertet a*."""

    def compute_loss(self, batch: list[tuple]) -> T.Tensor:
        """batch: (state, action, legal_actions, next_state, next_legal_actions, reward, discount, done)."""
        if not batch:
            raise ValueError("Empty batch")

        states = T.stack([
            T.as_tensor(sample[0], dtype=T.float32)
            for sample in batch
        ])
        zero_state = T.zeros_like(states[0])
        next_states = T.stack([
            T.as_tensor(sample[3], dtype=T.float32)
            if sample[3] is not None else zero_state
            for sample in batch
        ])

        q_values = self.nn.forward(states)
        device = q_values.device
        actions = T.as_tensor(
            [int(sample[1]) for sample in batch],
            dtype=T.long, device=device,
        )
        q_values_action = q_values[T.arange(q_values.shape[0], device=device), actions]

        target_network: QNetwork = self.target_nn if self.target_nn is not None else self.nn
        with T.no_grad():
            next_masks = self.build_action_masks(
                [sample[4] for sample in batch],
                q_values.shape[1], device,
            )
            # Double DQN: Auswahl durch das Online-Netz ...
            online_next = self.nn.forward(next_states).masked_fill(~next_masks, float("-inf"))
            next_actions = online_next.argmax(dim=1, keepdim=True)

            # ... Bewertung durch das Target-Netz.
            target_next = target_network.forward(next_states).masked_fill(~next_masks, float("-inf"))
            max_next_q = target_next.gather(1, next_actions).squeeze(1)
            max_next_q = T.where(next_masks.any(dim=1), max_next_q, T.zeros_like(max_next_q))

        rewards = T.as_tensor(
            [float(sample[5]) for sample in batch],
            dtype=q_values.dtype, device=device,
        )
        discounts = T.as_tensor(
            [float(sample[6]) for sample in batch],
            dtype=q_values.dtype, device=device,
        )
        dones = T.as_tensor(
            [bool(sample[7]) for sample in batch],
            dtype=T.bool, device=device,
        )

        target_values = T.where(dones, rewards, rewards + discounts * max_next_q)
        if self.loss_name in ("smooth_l1", "huber"):
            return F.smooth_l1_loss(q_values_action, target_values)
        return F.mse_loss(q_values_action, target_values)
