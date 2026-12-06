from __future__ import annotations

import numpy as np
import torch as T
import torch.nn.functional as F
import torch.optim as optim

from Neuralnetwork_Stuff.normal_q_learning import QNetwork

class Agent():
    def __init__(self,nn:QNetwork,target_nn:QNetwork | None = None) -> None:
        self.nn: QNetwork = nn
        self.target_nn: QNetwork | None = target_nn

    def sync_target(self) -> None:
        if self.target_nn is not None:
            self.target_nn.load_state_dict(self.nn.state_dict())








    def select_action(self,batch: list[tuple[np.ndarray, list[int]]],epsilon: float)->list[int]:
        """batch: (state, legal_actions) pro Sample."""
        if not batch:
            raise ValueError("Empty batch")

        states = T.stack([T.as_tensor(sample[0], dtype=T.float32) for sample in batch])
        q_values = self.nn.forward(states)
        masks = self.build_action_masks(
            [sample[1] for sample in batch],
            q_values.shape[1], q_values.device,
        )
        q_values = q_values.masked_fill(~masks, float("-inf"))
        greedy_actions = q_values.argmax(dim=1)

        selected_actions: list[int] = []
        for row, (_, legal_actions) in enumerate(batch):
            if epsilon > np.random.random():
                selected_actions.append(int(np.random.choice(legal_actions)))
            else:
                selected_actions.append(int(greedy_actions[row]))
        return selected_actions


    def compute_loss(self,batched_episode_state: list[tuple])->T.Tensor:
        """batched_episode_state: (state, action, legal_actions, next_state, next_legal_actions, return_, discount, done)."""
        if not batched_episode_state:
            raise ValueError("Empty batch")

        states = T.stack([
            T.as_tensor(episode_state[0], dtype=T.float32)
            for episode_state in batched_episode_state
        ])
        zero_state = T.zeros_like(states[0])
        next_states = T.stack([
            T.as_tensor(episode_state[3], dtype=T.float32)
            if episode_state[3] is not None else zero_state
            for episode_state in batched_episode_state
        ])

        q_values = self.nn.forward(states)
        device = q_values.device
        actions = T.as_tensor(
            [int(episode_state[1]) for episode_state in batched_episode_state],
            dtype=T.long, device=device,
        )
        q_values_action = q_values[T.arange(q_values.shape[0], device=device), actions]

        target_network: QNetwork = self.target_nn if self.target_nn is not None else self.nn
        with T.no_grad():
            next_qvalues = target_network.forward(next_states)
            next_masks = self.build_action_masks(
                [episode_state[4] for episode_state in batched_episode_state],
                q_values.shape[1], device,
            )
            next_qvalues = next_qvalues.masked_fill(~next_masks, float("-inf"))
            max_next_q = next_qvalues.max(dim=1).values
            max_next_q = T.where(next_masks.any(dim=1), max_next_q, T.zeros_like(max_next_q))

        returns = T.as_tensor(
            [float(episode_state[5]) for episode_state in batched_episode_state],
            dtype=q_values.dtype, device=device,
        )
        discounts = T.as_tensor(
            [float(episode_state[6]) for episode_state in batched_episode_state],
            dtype=q_values.dtype, device=device,
        )
        dones = T.as_tensor(
            [bool(episode_state[7]) for episode_state in batched_episode_state],
            dtype=T.bool, device=device,
        )

        target_values = T.where(dones, returns, returns + discounts * max_next_q)
        return F.mse_loss(q_values_action, target_values)




    @staticmethod
    def update_network(optimizer: optim.Optimizer, loss_batch: T.Tensor)->None:
        optimizer.zero_grad()
        loss_batch.backward()
        optimizer.step()

    def train_one_turn(self, batch_episode_state: list[tuple]) -> float:
        loss: T.Tensor = self.compute_loss(batch_episode_state)
        self.update_network(self.nn.optimizer, loss)
        return loss.item()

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