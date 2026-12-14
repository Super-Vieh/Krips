from __future__ import annotations

import os

import numpy as np
import torch as T
import torch.nn.functional as F

from Agent.agent import Agent
from Network.normal_q_learning import QNetwork


class AgentDQN(Agent):
    def __init__(
        self,
        nn: QNetwork,
        target_nn: QNetwork | None = None,
        loss: str = "mse",
        gradient_clip_norm: float | None = None,
    ) -> None:
        self.nn: QNetwork = nn
        self.target_nn: QNetwork | None = target_nn
        self.loss_name: str = loss
        self.gradient_clip_norm: float | None = gradient_clip_norm

    def sync_target(self) -> None:
        if self.target_nn is not None:
            self.target_nn.load_state_dict(self.nn.state_dict())

    def select_action(self, batch: list[tuple[np.ndarray, list[int]]], epsilon: float) -> list[int]:
        """batch: (state, legal_actions) pro Sample."""
        if not batch:
            raise ValueError("Empty batch")

        with T.no_grad():
            states = T.stack([T.as_tensor(sample[0], dtype=T.float32) for sample in batch])
            q_values = self.mask_actions(
                self.nn.forward(states),
                [sample[1] for sample in batch],
            )
            greedy_actions = q_values.argmax(dim=1)

        selected_actions: list[int] = []
        for row, (_, legal_actions) in enumerate(batch):
            if epsilon > np.random.random():
                selected_actions.append(int(np.random.choice(legal_actions)))
            else:
                selected_actions.append(int(greedy_actions[row]))
        return selected_actions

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
            next_qvalues = target_network.forward(next_states)
            next_qvalues = next_qvalues.masked_fill(~next_masks, float("-inf"))
            max_next_q = next_qvalues.max(dim=1).values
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

    def update_network(self, loss: T.Tensor) -> None:
        self.nn.optimizer.zero_grad()
        loss.backward()
        if self.gradient_clip_norm is not None:
            T.nn.utils.clip_grad_norm_(self.nn.parameters(), self.gradient_clip_norm)
        self.nn.optimizer.step()

    def train_one_turn(self, batch: list[tuple]) -> float:
        loss: T.Tensor = self.compute_loss(batch)
        self.update_network(loss)
        return float(loss.item())

    def mask_actions(self, q_values: T.Tensor, legal_actions_per_sample: list[list[int]]) -> T.Tensor:
        masks = self.build_action_masks(
            legal_actions_per_sample,
            q_values.shape[1],
            q_values.device,
        )
        return q_values.masked_fill(~masks, float("-inf"))

    def build_action_masks(self, legal_actions_per_sample: list, action_count: int, device: T.device) -> T.Tensor:
        rows: list[int] = []
        columns: list[int] = []
        for row, indices in enumerate(legal_actions_per_sample):
            if indices is None or len(indices) == 0:
                continue
            rows.extend([row] * len(indices))
            columns.extend(indices)
        masks = T.zeros((len(legal_actions_per_sample), action_count), dtype=T.bool, device=device)
        if rows:
            mask_rows = T.as_tensor(rows, dtype=T.long, device=device)
            mask_columns = T.as_tensor(columns, dtype=T.long, device=device)
            masks[mask_rows, mask_columns] = True
        return masks

    def save(self, path: str) -> None:
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        T.save(self.nn.state_dict(), path)

    def load(self, path: str) -> None:
        self.nn.load_state_dict(T.load(path))
