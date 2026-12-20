import os

import numpy as np
import torch as T
import torch.nn.functional as F

from Agent import Agent
from Network import DTQN
from Transitions import Transition


class AgentDTQN(Agent):
    def __init__(
        self,
        nn: DTQN,
        target_nn: DTQN | None = None,
        learning_rate: float = 0.0003,
        gamma: float = 0.99,
        history: int = 50,
        gradient_clip_norm: float | None = 1.0,
        target_update_frequency: int = 10_000,
    ) -> None:
        if history < 1:
            raise ValueError("history must be at least 1")
        if target_update_frequency < 1:
            raise ValueError("target_update_frequency must be at least 1")
        self.nn: DTQN = nn
        self.target_nn: DTQN | None = target_nn
        self.gamma: float = gamma
        self.history: int = history
        self.gradient_clip_norm: float | None = gradient_clip_norm
        self.target_update_frequency: int = target_update_frequency
        self.num_train_steps: int = 0
        self.optimizer: T.optim.Optimizer = T.optim.Adam(
            self.nn.parameters(), lr=learning_rate
        )
        if self.target_nn is not None:
            self.target_nn.eval()

    def select_action(self, batch: list[list[Transition]], epsilon: float) -> list[int]:
        if not batch:
            raise ValueError("Empty batch")

        sequences = [list(sequence)[-self.nn.history_len:] for sequence in batch]
        if any(not sequence for sequence in sequences):
            raise ValueError("Empty transition sequence")

        current_legal_actions = [sequence[-1].legal_actions for sequence in sequences]
        if any(not legal_actions for legal_actions in current_legal_actions):
            raise ValueError("No legal actions")

        observations, actions, lengths = self._build_batch(sequences)
        model_actions = T.zeros_like(actions) if observations.size(1) == 1 else actions
        device = observations.device

        was_training = self.nn.training
        self.nn.eval()
        try:
            with T.no_grad():
                q_values = self.nn(observations, model_actions)
        finally:
            self.nn.train(was_training)

        row_indices = T.arange(len(sequences), device=device)
        last_indices = T.as_tensor(
            [length - 1 for length in lengths], dtype=T.long, device=device
        )
        q_values = self.mask_actions(
            q_values[row_indices, last_indices],
            current_legal_actions,
        )
        greedy_actions = q_values.argmax(dim=1)

        selected_actions: list[int] = []
        for row, legal_actions in enumerate(current_legal_actions):
            if epsilon > np.random.random():
                selected_actions.append(int(np.random.choice(legal_actions)))
            else:
                selected_actions.append(int(greedy_actions[row].item()))
        return selected_actions

    def compute_loss(self, batch: list[list[Transition]]) -> T.Tensor:
        if not batch:
            raise ValueError("Empty batch")

        sequences = [list(sequence)[-self.nn.history_len:] for sequence in batch]
        if any(not sequence for sequence in sequences):
            raise ValueError("Empty transition sequence")

        observations, actions, lengths = self._build_batch(sequences)
        device = observations.device
        max_len = observations.size(1)
        model_actions = T.zeros_like(actions) if max_len == 1 else actions

        q_values = self.nn(observations, model_actions)
        q_selected = q_values.gather(-1, actions).squeeze(-1)

        next_observations, next_actions = self._build_next_batch(sequences)
        target_network = self.target_nn if self.target_nn is not None else self.nn
        with T.no_grad():
            online_next_q = self.nn(next_observations, next_actions)
            target_next_q = target_network(next_observations, next_actions)
            next_legal_mask = self._build_next_legal_mask(
                sequences, max_len, q_values.shape[-1], device
            )
            masked_online_next_q = online_next_q.masked_fill(
                ~next_legal_mask, float("-inf")
            )
            next_actions_argmax = masked_online_next_q.argmax(dim=-1, keepdim=True)
            next_q = target_next_q.gather(-1, next_actions_argmax).squeeze(-1)
            has_next_legal = next_legal_mask.any(dim=-1)
            next_q = T.where(has_next_legal, next_q, T.zeros_like(next_q))

        target_values = T.zeros_like(q_selected)
        for row, sequence in enumerate(sequences):
            for column, transition in enumerate(sequence):
                reward = float(transition.reward)
                if transition.done or transition.next_player_state is None:
                    target_values[row, column] = reward
                else:
                    target_values[row, column] = reward + self.gamma * next_q[row, column]

        loss_mask = T.zeros((len(sequences), max_len), dtype=T.bool, device=device)
        for row, length in enumerate(lengths):
            start = max(0, length - self.history)
            loss_mask[row, start:length] = True

        return F.mse_loss(q_selected[loss_mask], target_values[loss_mask])

    def update_network(self, loss: T.Tensor) -> None:
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if self.gradient_clip_norm is not None:
            T.nn.utils.clip_grad_norm_(
                self.nn.parameters(),
                self.gradient_clip_norm,
                error_if_nonfinite=True,
            )
        self.optimizer.step()

    def train_one_turn(self, batch: list[list[Transition]]) -> float:
        loss = self.compute_loss(batch)
        self.update_network(loss)
        self.num_train_steps += 1
        if self.num_train_steps % self.target_update_frequency == 0:
            self.sync_target()
        return float(loss.item())

    def sync_target(self) -> None:
        if self.target_nn is not None:
            self.target_nn.load_state_dict(self.nn.state_dict())

    def mask_actions(
        self,
        q_values: T.Tensor,
        legal_actions_per_sample: list[list[int]],
    ) -> T.Tensor:
        if q_values.ndim != 2:
            raise ValueError("q_values must have shape [batch, action_count]")
        masks = T.zeros_like(q_values, dtype=T.bool)
        for row, legal_actions in enumerate(legal_actions_per_sample):
            if not legal_actions:
                continue
            legal_indices = T.as_tensor(
                legal_actions, dtype=T.long, device=q_values.device
            )
            masks[row, legal_indices] = True
        return q_values.masked_fill(~masks, float("-inf"))

    def save(self, path: str) -> None:
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        T.save(self.nn.state_dict(), path)

    def load(self, path: str) -> None:
        self.nn.load_state_dict(T.load(path))

    def _build_batch(
        self,
        sequences: list[list[Transition]],
    ) -> tuple[T.Tensor, T.Tensor, list[int]]:
        device = next(self.nn.parameters()).device
        obs_shape = self.nn.obs_dim if isinstance(self.nn.obs_dim, tuple) else (self.nn.obs_dim,)
        obs_dtype = T.long if self.nn.discrete else T.float32
        max_len = max(len(sequence) for sequence in sequences)

        observations = T.zeros(
            (len(sequences), max_len, *obs_shape),
            dtype=obs_dtype,
            device=device,
        )
        actions = T.zeros(
            (len(sequences), max_len, 1),
            dtype=T.long,
            device=device,
        )
        lengths: list[int] = []
        for row, sequence in enumerate(sequences):
            for column, transition in enumerate(sequence):
                observations[row, column] = T.as_tensor(
                    transition.state, dtype=obs_dtype, device=device
                )
                actions[row, column, 0] = int(transition.action)
            lengths.append(len(sequence))
        return observations, actions, lengths

    def _build_next_batch(
        self,
        sequences: list[list[Transition]],
    ) -> tuple[T.Tensor, T.Tensor]:
        device = next(self.nn.parameters()).device
        obs_shape = self.nn.obs_dim if isinstance(self.nn.obs_dim, tuple) else (self.nn.obs_dim,)
        obs_dtype = T.long if self.nn.discrete else T.float32
        max_len = max(len(sequence) for sequence in sequences)

        next_observations = T.zeros(
            (len(sequences), max_len, *obs_shape),
            dtype=obs_dtype,
            device=device,
        )
        next_actions = T.zeros(
            (len(sequences), max_len, 1),
            dtype=T.long,
            device=device,
        )
        for row, sequence in enumerate(sequences):
            for column, transition in enumerate(sequence):
                if transition.next_player_state is not None:
                    next_observations[row, column] = T.as_tensor(
                        transition.next_player_state,
                        dtype=obs_dtype,
                        device=device,
                    )
                if column + 1 < len(sequence):
                    next_actions[row, column, 0] = int(sequence[column + 1].action)
        return next_observations, next_actions

    def _build_next_legal_mask(
        self,
        sequences: list[list[Transition]],
        max_len: int,
        action_count: int,
        device: T.device,
    ) -> T.Tensor:
        mask = T.zeros(
            (len(sequences), max_len, action_count),
            dtype=T.bool,
            device=device,
        )
        for row, sequence in enumerate(sequences):
            for column, transition in enumerate(sequence):
                legal_actions = transition.next_legal_player_actions
                if not legal_actions:
                    continue
                legal_indices = T.as_tensor(
                    legal_actions, dtype=T.long, device=device
                )
                mask[row, column, legal_indices] = True
        return mask
