import copy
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
        n_steps: int = 1,
        loss: str = "mse",
    ) -> None:
        if history < 1:
            raise ValueError("history must be at least 1")
        if target_update_frequency < 1:
            raise ValueError("target_update_frequency must be at least 1")
        if n_steps < 1:
            raise ValueError("n_steps must be at least 1")
        self.nn: DTQN = nn
        self.target_nn: DTQN | None = target_nn
        self.gamma: float = gamma
        self.history: int = history
        self.n_steps: int = n_steps
        self.loss_name: str = loss
        self.gradient_clip_norm: float | None = gradient_clip_norm
        self.target_update_frequency: int = target_update_frequency
        self.num_train_steps: int = 0
        self._target_version: int = 0
        self._cache_owner = object()
        self._slot_counter: int = 0
        self._target_cache: T.Tensor | None = None
        self._raw_sequence_cache: dict[int, tuple] = {}
        self._dev_obs: T.Tensor | None = None
        self._dev_actions: T.Tensor | None = None
        self._dev_next_legal: T.Tensor | None = None
        self._dev_aux: T.Tensor | None = None
        self._dev_lengths: T.Tensor | None = None
        self._next_obs_buf: T.Tensor | None = None
        self._next_actions_buf: T.Tensor | None = None
        self._compiled_forward_cache: dict[tuple[int, int], object] = {}
        self._shape_call_counts: dict[tuple[int, int], int] = {}
        self._compiled_loss_cache: dict[tuple[int, ...], object] = {}
        self._loss_call_counts: dict[tuple[int, ...], int] = {}
        self._compiled_disabled: bool = False
        self._ring_obs: T.Tensor | None = None
        self._ring_actions: T.Tensor | None = None
        self._ring_cursor: np.ndarray | None = None
        self._ring_lengths: np.ndarray | None = None
        self._ring_row_index: T.Tensor | None = None
        self._ring_capacity: int = 0
        self._slots_ring: list[dict] | None = None
        self._slots_ring_cursor: int = 0
        self._pending_ring: list[dict] | None = None
        self._pending_ring_cursor: int = 0
        self._pending_stage_key = None
        self._pending_stage_dev: dict | None = None
        self._finite_ring: list[dict] = []
        self._finite_cursor: int = 0
        self.optimizer: T.optim.Optimizer = T.optim.Adam(
            self.nn.parameters(), lr=learning_rate
        )
        if self.target_nn is not None:
            self.target_nn.eval()
        device = next(self.nn.parameters()).device
        self._amp_nn: DTQN | None = None
        self._amp_parameters: list[T.nn.Parameter] = []
        if device.type == "xpu":
            amp_dtype = T.bfloat16 if self.target_nn is not None else T.float16
            self._amp_nn = copy.deepcopy(self.nn).to(
                dtype=amp_dtype, device=device
            )
            self._amp_nn.requires_grad_(self.target_nn is not None)
            self._amp_parameters = list(self._amp_nn.parameters())
        self._master_grad_buffers = (
            [
                T.empty_like(parameter) if parameter.requires_grad else None
                for parameter in self.nn.parameters()
            ]
            if self._amp_nn is not None
            else None
        )
        self._selection_needs_eval = any(
            isinstance(module, T.nn.Dropout) and module.p > 0
            for module in self.nn.modules()
        )
        self._clip_norm_tensor: T.Tensor | None = (
            None
            if gradient_clip_norm is None
            else T.tensor(gradient_clip_norm, dtype=T.float32, device=device)
        )

    def reserve_caches(self, capacity: int, max_len: int) -> None:
        device = next(self.nn.parameters()).device
        obs_shape = (
            self.nn.obs_dim
            if isinstance(self.nn.obs_dim, tuple)
            else (self.nn.obs_dim,)
        )
        action_count = self.nn.ffn[-1].out_features
        if (
            self._dev_obs is None
            or self._dev_obs.size(0) < capacity
            or self._dev_obs.size(1) < max_len
        ):
            new_slots = max(64, capacity)
            new_len = max_len
            if self._dev_obs is not None:
                new_slots = max(new_slots, self._dev_obs.size(0))
                new_len = max(new_len, self._dev_obs.size(1))
            new_obs = T.zeros(
                (new_slots, new_len, *obs_shape), dtype=T.int8, device=device
            )
            new_actions = T.zeros(
                (new_slots, new_len, 1), dtype=T.long, device=device
            )
            new_next_legal = T.zeros(
                (new_slots, new_len, action_count), dtype=T.bool, device=device
            )
            new_aux = T.zeros(
                (new_slots, new_len, 3), dtype=T.float32, device=device
            )
            new_lengths = T.zeros(new_slots, dtype=T.long, device=device)
            if self._dev_obs is not None:
                old_slots = self._dev_obs.size(0)
                old_len = self._dev_obs.size(1)
                new_obs[:old_slots, :old_len] = self._dev_obs
                new_actions[:old_slots, :old_len] = self._dev_actions
                new_next_legal[:old_slots, :old_len] = self._dev_next_legal
                new_aux[:old_slots, :old_len] = self._dev_aux
                new_lengths[:old_slots] = self._dev_lengths
            self._dev_obs = new_obs
            self._dev_actions = new_actions
            self._dev_next_legal = new_next_legal
            self._dev_aux = new_aux
            self._dev_lengths = new_lengths
        if (
            self._target_cache is None
            or self._target_cache.size(0) < capacity
            or self._target_cache.size(1) < max_len
        ):
            new_slots = max(512, capacity)
            new_len = max_len
            dtype = T.float32
            if self._target_cache is not None:
                new_slots = max(new_slots, self._target_cache.size(0))
                new_len = max(new_len, self._target_cache.size(1))
                dtype = self._target_cache.dtype
            new_cache = T.zeros(
                (new_slots, new_len, action_count),
                dtype=dtype,
                device=device,
            )
            if self._target_cache is not None:
                old = self._target_cache
                new_cache[: old.size(0), : old.size(1), : old.size(2)] = old
            self._target_cache = new_cache

    def reset_sequence_cache(self) -> None:
        if self._pending_ring is not None or self._dev_obs is not None:
            device = next(self.nn.parameters()).device
            if device.type == "xpu":
                T.xpu.current_stream(device).synchronize()
        self._cache_owner = object()
        self._slot_counter = 0
        self._target_version = 0
        self._target_cache = None
        self._dev_obs = None
        self._dev_actions = None
        self._dev_next_legal = None
        self._dev_aux = None
        self._dev_lengths = None
        self._next_obs_buf = None
        self._next_actions_buf = None
        self._pending_ring = None
        self._pending_ring_cursor = 0
        self._pending_stage_key = None
        self._pending_stage_dev = None
        self._raw_sequence_cache = {}

    def init_selection_cache(self, capacity: int) -> None:
        device = next(self.nn.parameters()).device
        history_len = self.nn.history_len
        obs_shape = (
            self.nn.obs_dim
            if isinstance(self.nn.obs_dim, tuple)
            else (self.nn.obs_dim,)
        )
        total = capacity * history_len
        self._ring_obs = T.zeros((total + 1, *obs_shape), dtype=T.int8, device=device)
        self._ring_actions = T.zeros(total + 1, dtype=T.long, device=device)
        self._ring_cursor = np.zeros(capacity, dtype=np.int64)
        self._ring_lengths = np.zeros(capacity, dtype=np.int64)
        self._ring_row_index = T.arange(capacity, dtype=T.long, device=device)
        self._ring_offsets = np.arange(history_len, dtype=np.int64)
        self._ring_capacity = capacity
        self._ring_pinned = device.type == "xpu"
        if self._ring_pinned:
            slots = 4
            action_count = self.nn.ffn[-1].out_features
            n_meta = capacity * history_len + 2 * capacity
            self._ring_slot_cursor = 0
            self._ring_obs_pin = [
                T.empty((capacity, *obs_shape), dtype=T.int8, pin_memory=True)
                for _ in range(slots)
            ]
            self._ring_obs_pin_np = [tensor.numpy() for tensor in self._ring_obs_pin]
            self._ring_obs_dev = [
                T.empty((capacity, *obs_shape), dtype=T.int8, device=device)
                for _ in range(slots)
            ]
            self._ring_meta_pin = [
                T.empty(n_meta, dtype=T.long, pin_memory=True)
                for _ in range(slots)
            ]
            self._ring_meta_pin_np = [tensor.numpy() for tensor in self._ring_meta_pin]
            self._ring_meta_dev = [
                T.empty(n_meta, dtype=T.long, device=device)
                for _ in range(slots)
            ]
            self._ring_chosen_pin = [
                T.empty(capacity, dtype=T.long, pin_memory=True)
                for _ in range(slots)
            ]
            self._ring_chosen_pin_np = [tensor.numpy() for tensor in self._ring_chosen_pin]
            self._ring_chosen_dev = [
                T.empty(capacity, dtype=T.long, device=device)
                for _ in range(slots)
            ]
            self._ring_q_pin = [None] * slots
            self._ring_q_pin_np = [None] * slots
            self._ring_q_dtype = [None] * slots
            self._ring_action_count = action_count
            self._ring_gather_obs = T.empty(
                (capacity * history_len, *obs_shape), dtype=T.int8, device=device
            )
            self._ring_gather_actions = T.empty(
                capacity * history_len, dtype=T.long, device=device
            )

    def launch_action_ring(
        self,
        indices: list[int],
        observations: np.ndarray,
        legal_actions_per_sample: list[list[int]],
        epsilon: float,
    ):
        if not getattr(self, "_ring_pinned", False):
            return self._launch_action_ring_generic(
                indices, observations, legal_actions_per_sample, epsilon
            )
        if not indices:
            raise ValueError("Empty batch")
        device = next(self.nn.parameters()).device
        history_len = self.nn.history_len
        obs_shape = (
            self.nn.obs_dim
            if isinstance(self.nn.obs_dim, tuple)
            else (self.nn.obs_dim,)
        )
        count = len(indices)
        slot = self._ring_slot_cursor % len(self._ring_obs_pin)
        self._ring_slot_cursor += 1
        obs_pin = self._ring_obs_pin[slot]
        obs_pin_np = self._ring_obs_pin_np[slot]
        if observations.dtype == np.int8:
            np.copyto(obs_pin_np[:count], observations)
        else:
            obs_pin_np[:count] = observations.astype(np.int8)
        obs_dev = self._ring_obs_dev[slot]
        obs_dev[:count].copy_(obs_pin[:count], non_blocking=True)
        idx_np = np.asarray(indices, dtype=np.int64)
        pos_np = self._ring_cursor[idx_np]
        new_cursor_np = (pos_np + 1) % history_len
        self._ring_cursor[idx_np] = new_cursor_np
        new_lengths_np = np.minimum(self._ring_lengths[idx_np] + 1, history_len)
        self._ring_lengths[idx_np] = new_lengths_np
        write_slots_np = idx_np * history_len + pos_np
        seq_len = int(new_lengths_np.max())
        offsets = self._ring_offsets[:seq_len]
        ring_idx = (
            new_cursor_np[:, None] - new_lengths_np[:, None] + offsets[None, :]
        ) % history_len
        mask = offsets[None, :] < new_lengths_np[:, None]
        zero_row = self._ring_obs.size(0) - 1
        nflat = count * seq_len
        meta_pin = self._ring_meta_pin[slot]
        meta_pin_np = self._ring_meta_pin_np[slot]
        flat_2d = meta_pin_np[:nflat].reshape(count, seq_len)
        flat_2d[:] = zero_row
        np.copyto(flat_2d, idx_np[:, None] * history_len + ring_idx, where=mask)
        meta_pin_np[nflat : nflat + count] = write_slots_np
        meta_pin_np[nflat + count : nflat + 2 * count] = new_lengths_np
        meta_dev = self._ring_meta_dev[slot]
        meta_n = nflat + 2 * count
        meta_dev[:meta_n].copy_(meta_pin[:meta_n], non_blocking=True)
        flat_t = meta_dev[:nflat]
        write_slots = meta_dev[nflat : nflat + count]
        new_lengths = meta_dev[nflat + count : meta_n]
        self._ring_obs.index_copy_(0, write_slots, obs_dev[:count])
        gather_obs = self._ring_gather_obs[:nflat]
        T.index_select(self._ring_obs, 0, flat_t, out=gather_obs)
        observations_t = gather_obs.view(count, seq_len, *obs_shape)
        gather_actions = self._ring_gather_actions[:nflat]
        T.index_select(self._ring_actions, 0, flat_t, out=gather_actions)
        actions_t = gather_actions.view(count, seq_len, 1)
        model_actions = T.zeros_like(actions_t) if seq_len == 1 else actions_t
        forward_nn = self._amp_nn if self._amp_nn is not None else self.nn
        was_training = forward_nn.training
        if self._selection_needs_eval:
            forward_nn.eval()
        try:
            with T.no_grad():
                q_values = forward_nn(observations_t, model_actions)
        finally:
            if self._selection_needs_eval:
                forward_nn.train(was_training)
        rows = self._ring_row_index[:count]
        q_last_tensor = q_values[rows, new_lengths - 1]
        return (
            slot,
            q_last_tensor,
            legal_actions_per_sample,
            epsilon,
            write_slots,
            device,
            count,
        )

    def finish_action_ring(self, handle) -> list[int]:
        if len(handle) == 5:
            return self._finish_action_ring_generic(handle)
        (
            slot,
            q_last_tensor,
            legal_actions_per_sample,
            epsilon,
            write_slots,
            device,
            count,
        ) = handle
        q_dtype = q_last_tensor.dtype
        effective_dtype = (
            q_dtype if q_dtype in (T.float16, T.float32, T.float64) else T.float32
        )
        if self._ring_q_dtype[slot] != effective_dtype:
            q_pin = T.empty(
                (self._ring_capacity, self._ring_action_count),
                dtype=effective_dtype,
                pin_memory=True,
            )
            self._ring_q_pin[slot] = q_pin
            self._ring_q_pin_np[slot] = q_pin.numpy()
            self._ring_q_dtype[slot] = effective_dtype
        q_pin = self._ring_q_pin[slot]
        q_pin[:count].copy_(q_last_tensor, non_blocking=True)
        T.xpu.current_stream(device).synchronize()
        q_last = self._ring_q_pin_np[slot][:count]
        selected_actions: list[int] = []
        for row, legal_actions in enumerate(legal_actions_per_sample):
            if epsilon > np.random.random():
                selected_actions.append(int(np.random.choice(legal_actions)))
            else:
                legal_values = q_last[row, legal_actions]
                selected_actions.append(
                    int(legal_actions[int(np.argmax(legal_values))])
                )
        chosen_pin = self._ring_chosen_pin[slot]
        self._ring_chosen_pin_np[slot][:count] = selected_actions
        chosen_dev = self._ring_chosen_dev[slot]
        chosen_dev[:count].copy_(chosen_pin[:count], non_blocking=True)
        self._ring_actions.index_copy_(0, write_slots, chosen_dev[:count])
        return selected_actions

    def _launch_action_ring_generic(
        self,
        indices: list[int],
        observations: np.ndarray,
        legal_actions_per_sample: list[list[int]],
        epsilon: float,
    ):
        if not indices:
            raise ValueError("Empty batch")
        device = next(self.nn.parameters()).device
        history_len = self.nn.history_len
        obs_shape = (
            self.nn.obs_dim
            if isinstance(self.nn.obs_dim, tuple)
            else (self.nn.obs_dim,)
        )
        count = len(indices)
        idx_np = np.asarray(indices, dtype=np.int64)
        pos_np = self._ring_cursor[idx_np]
        new_cursor_np = (pos_np + 1) % history_len
        self._ring_cursor[idx_np] = new_cursor_np
        new_lengths_np = np.minimum(self._ring_lengths[idx_np] + 1, history_len)
        self._ring_lengths[idx_np] = new_lengths_np
        write_slots_np = idx_np * history_len + pos_np
        seq_len = int(new_lengths_np.max())
        offsets = self._ring_offsets[:seq_len]
        ring_idx = (
            new_cursor_np[:, None] - new_lengths_np[:, None] + offsets[None, :]
        ) % history_len
        mask = offsets[None, :] < new_lengths_np[:, None]
        zero_row = self._ring_obs.size(0) - 1
        flat = np.where(mask, idx_np[:, None] * history_len + ring_idx, zero_row)
        flat_flat = flat.reshape(-1)
        meta_np = np.concatenate([flat_flat, write_slots_np, new_lengths_np])
        meta_t = T.as_tensor(meta_np, dtype=T.long, device=device)
        flat_t = meta_t[: flat_flat.size]
        write_slots = meta_t[flat_flat.size : flat_flat.size + count]
        new_lengths = meta_t[flat_flat.size + count :]
        obs_t = T.as_tensor(observations, dtype=T.int8, device=device).reshape(
            count, *obs_shape
        )
        self._ring_obs.index_copy_(0, write_slots, obs_t)
        observations_t = self._ring_obs.index_select(0, flat_t).view(
            count, seq_len, *obs_shape
        )
        actions_t = self._ring_actions.index_select(0, flat_t).view(
            count, seq_len, 1
        )
        model_actions = (
            T.zeros_like(actions_t) if seq_len == 1 else actions_t
        )
        forward_nn = self._amp_nn if self._amp_nn is not None else self.nn
        was_training = forward_nn.training
        if self._selection_needs_eval:
            forward_nn.eval()
        try:
            with T.no_grad():
                q_values = forward_nn(observations_t, model_actions)
        finally:
            if self._selection_needs_eval:
                forward_nn.train(was_training)
        rows = self._ring_row_index[:count]
        q_last_tensor = q_values[rows, new_lengths - 1]
        return (
            q_last_tensor,
            legal_actions_per_sample,
            epsilon,
            write_slots,
            device,
        )

    def _finish_action_ring_generic(self, handle) -> list[int]:
        q_last_tensor, legal_actions_per_sample, epsilon, write_slots, device = handle
        if q_last_tensor.dtype in (T.float16, T.float32, T.float64):
            q_last = q_last_tensor.cpu().numpy()
        else:
            q_last = q_last_tensor.float().cpu().numpy()
        selected_actions: list[int] = []
        for row, legal_actions in enumerate(legal_actions_per_sample):
            if epsilon > np.random.random():
                selected_actions.append(int(np.random.choice(legal_actions)))
            else:
                legal_values = q_last[row, legal_actions]
                selected_actions.append(
                    int(legal_actions[int(np.argmax(legal_values))])
                )
        chosen = T.as_tensor(selected_actions, dtype=T.long, device=device)
        self._ring_actions.index_copy_(0, write_slots, chosen)
        return selected_actions

    def select_action_ring(
        self,
        indices: list[int],
        observations: np.ndarray,
        legal_actions_per_sample: list[list[int]],
        epsilon: float,
    ) -> list[int]:
        return self.finish_action_ring(
            self.launch_action_ring(
                indices, observations, legal_actions_per_sample, epsilon
            )
        )

    def select_action(self, batch: list[list[Transition]], epsilon: float) -> list[int]:
        if not batch:
            raise ValueError("Empty batch")

        sequences = [list(sequence)[-self.nn.history_len:] for sequence in batch]
        if any(not sequence for sequence in sequences):
            raise ValueError("Empty transition sequence")

        current_legal_actions = [sequence[-1].legal_actions for sequence in sequences]
        if any(not legal_actions for legal_actions in current_legal_actions):
            raise ValueError("No legal actions")

        device = next(self.nn.parameters()).device
        obs_shape = (
            self.nn.obs_dim
            if isinstance(self.nn.obs_dim, tuple)
            else (self.nn.obs_dim,)
        )
        compact = not self.nn.discrete and all(
            sequence[0].state.dtype == np.int8
            and sequence[-1].state.dtype == np.int8
            for sequence in sequences
        )
        max_len = max(len(sequence) for sequence in sequences)
        if compact:
            observations_np = np.zeros(
                (len(sequences), max_len, *obs_shape), dtype=np.int8
            )
            actions_np = np.zeros((len(sequences), max_len, 1), dtype=np.int64)
            lengths: list[int] = []
            for row, sequence in enumerate(sequences):
                length = len(sequence)
                if length:
                    observations_np[row, :length] = [
                        transition.state for transition in sequence
                    ]
                actions_np[row, :length, 0] = [
                    int(transition.action) for transition in sequence
                ]
                lengths.append(length)
            observations = T.as_tensor(observations_np, dtype=T.int8, device=device)
            actions = T.as_tensor(actions_np, dtype=T.long, device=device)
        else:
            observations, actions, lengths = self._build_batch(sequences)
        model_actions = T.zeros_like(actions) if max_len == 1 else actions

        forward_nn = self._amp_nn if self._amp_nn is not None else self.nn
        was_training = forward_nn.training
        if self._selection_needs_eval:
            forward_nn.eval()
        try:
            with T.no_grad():
                q_values = forward_nn(observations, model_actions)
        finally:
            if self._selection_needs_eval:
                forward_nn.train(was_training)

        row_indices = T.arange(len(sequences), device=device)
        last_indices = T.as_tensor(lengths, dtype=T.long, device=device) - 1
        q_last_tensor = q_values[row_indices, last_indices]
        if q_last_tensor.dtype in (T.float16, T.float32, T.float64):
            q_last = q_last_tensor.cpu().numpy()
        else:
            q_last = q_last_tensor.float().cpu().numpy()

        selected_actions: list[int] = []
        for row, legal_actions in enumerate(current_legal_actions):
            if epsilon > np.random.random():
                selected_actions.append(int(np.random.choice(legal_actions)))
            else:
                legal_values = q_last[row, legal_actions]
                selected_actions.append(int(legal_actions[int(np.argmax(legal_values))]))
        return selected_actions

    def compute_loss(self, batch: list[list[Transition]]) -> T.Tensor:
        if not batch:
            raise ValueError("Empty batch")

        history_len = self.nn.history_len
        prepared: list[dict] = []
        for sequence in batch:
            if (
                isinstance(sequence, dict)
                and sequence.get("history_len") == history_len
                and sequence.get("history") == self.history
                and sequence.get("n_steps") == self.n_steps
            ):
                prepared.append(sequence)
            else:
                prepared.append(self.prepare_sequence(sequence))
        counts = None
        sequences = prepared
        if len(prepared) > 1:
            ids = [id(sequence) for sequence in prepared]
            if len(set(ids)) < len(ids):
                unique: list[dict] = []
                index_by_id: dict[int, int] = {}
                count_list: list[int] = []
                for sequence in prepared:
                    key = id(sequence)
                    position = index_by_id.get(key)
                    if position is None:
                        index_by_id[key] = len(unique)
                        unique.append(sequence)
                        count_list.append(1)
                    else:
                        count_list[position] += 1
                sequences = unique
                counts = count_list

        compact = (
            not self.nn.discrete
            and all(
                sequence["observations"].dtype == np.int8
                and sequence["next_observations"] is None
                for sequence in sequences
            )
        )
        if compact:
            (
                observations,
                actions,
                lengths_t,
                next_legal_mask,
                aux,
                slots,
            ) = self._build_compact_batch(sequences)
            device = observations.device
            max_len = observations.size(1)
        else:
            observations, actions, lengths = self._build_batch_cached(sequences)
            device = observations.device
            max_len = observations.size(1)
            lengths_t = T.as_tensor(lengths, dtype=T.long, device=device)
            next_legal_mask = None
            aux = None
            slots = None
        model_actions = T.zeros_like(actions) if max_len == 1 else actions
        full_mask = (
            max_len <= self.history
            and all(sequence["length"] == max_len for sequence in sequences)
            and all(bool(np.all(sequence["valid"])) for sequence in sequences)
        )

        if compact:
            if (
                self._next_obs_buf is None
                or self._next_obs_buf.shape != observations.shape
                or self._next_obs_buf.device != observations.device
            ):
                self._next_obs_buf = T.zeros_like(observations)
                self._next_actions_buf = T.zeros_like(actions)
            next_observations = self._next_obs_buf
            next_actions = self._next_actions_buf
            shift = self.n_steps
            if max_len > shift:
                next_observations[:, :-shift].copy_(observations[:, shift:])
                next_actions[:, :-shift].copy_(actions[:, shift:])
            tail_start = max(0, max_len - shift)
            next_observations[:, tail_start:].zero_()
            next_actions[:, tail_start:].zero_()
        else:
            next_observations, next_actions = self._build_next_batch_cached(sequences)

        forward_nn = self._amp_nn if self._amp_nn is not None else self.nn
        if (
            compact
            and counts is None
            and self.target_nn is not None
            and self._amp_nn is not None
        ):
            action_count = self.nn.ffn[-1].out_features
            cache = self._fill_target_cache(
                sequences, max_len, action_count, device
            )
            compiled_loss = self._try_compiled_loss(
                observations,
                actions,
                next_observations,
                next_actions,
                next_legal_mask,
                aux,
                lengths_t,
                slots,
                cache,
                full_mask,
            )
            if compiled_loss is not None:
                return compiled_loss
        q_values, online_next_q = self._loss_forward_pair(
            forward_nn,
            observations,
            model_actions,
            next_observations,
            next_actions,
            compact
            or all(
                sequence["next_observations"] is None for sequence in sequences
            ),
        )
        q_selected = q_values.gather(-1, actions).squeeze(-1)
        if q_selected.dtype != self.nn.ffn[0].weight.dtype:
            q_selected = q_selected.to(self.nn.ffn[0].weight.dtype)
        action_count = self.nn.ffn[-1].out_features
        with T.no_grad():
            if next_legal_mask is None:
                next_legal_mask = self._build_next_legal_mask_cached(
                    sequences, max_len, action_count, device
                )
            masked_online_next_q = online_next_q.masked_fill(
                ~next_legal_mask, float("-inf")
            )
            next_actions_argmax = masked_online_next_q.argmax(dim=-1, keepdim=True)
            if self.target_nn is None:
                next_q = online_next_q.gather(-1, next_actions_argmax).squeeze(-1)
            else:
                next_q = self._target_next_q_selected(
                    sequences,
                    next_actions_argmax,
                    max_len,
                    action_count,
                    device,
                    slots,
                )
            has_next_legal = next_legal_mask.any(dim=-1)
            next_q = T.where(
                has_next_legal,
                next_q.to(q_selected.dtype),
                T.zeros_like(next_q, dtype=q_selected.dtype),
            )

        gamma_n = self.gamma ** self.n_steps
        if compact:
            if aux.dtype != q_selected.dtype:
                aux = aux.to(q_selected.dtype)
            rewards = aux[..., 0]
            nonterminal = aux[..., 1]
            valid_mask = aux[..., 2] > 0.5
            target_values = rewards + next_q * gamma_n * nonterminal
        else:
            aux_np = np.zeros((3, len(sequences), max_len), dtype=np.float32)
            for row, sequence in enumerate(sequences):
                length = sequence["length"]
                aux_np[0, row, :length] = sequence["rewards"]
                aux_np[1, row, :length] = sequence["terminal"]
                aux_np[2, row, :length] = sequence["valid"]
            aux = T.as_tensor(aux_np, dtype=q_selected.dtype, device=device)
            rewards = aux[0]
            terminal = aux[1].bool()
            valid_mask = aux[2] > 0.5
            target_values = T.where(
                terminal,
                rewards,
                rewards + gamma_n * next_q,
            )

        loss_values = self._per_element_loss(q_selected, target_values)
        if counts is None:
            if full_mask:
                return loss_values.mean()
            return loss_values[valid_mask].mean()
        weights = T.as_tensor(
            counts, dtype=q_selected.dtype, device=device
        ).unsqueeze(1)
        if full_mask:
            return (
                (loss_values * weights).sum() / (weights.sum() * max_len)
            )
        valid_weights = weights * valid_mask.to(q_selected.dtype)
        return (loss_values * valid_weights).sum() / valid_weights.sum()

    def _per_element_loss(
        self,
        q_values: T.Tensor,
        target_values: T.Tensor,
    ) -> T.Tensor:
        if self.loss_name in ("smooth_l1", "huber"):
            return F.smooth_l1_loss(q_values, target_values, reduction="none")
        if self.loss_name == "l1":
            return F.l1_loss(q_values, target_values, reduction="none")
        difference = q_values - target_values
        return difference * difference

    def _try_compiled_loss(
        self,
        observations: T.Tensor,
        actions: T.Tensor,
        next_observations: T.Tensor,
        next_actions: T.Tensor,
        next_legal_mask: T.Tensor,
        aux: T.Tensor,
        lengths: T.Tensor,
        slots: T.Tensor,
        target_cache: T.Tensor,
        full_mask: bool,
    ) -> T.Tensor | None:
        if self._compiled_disabled:
            return None
        key = (
            observations.shape[0],
            observations.shape[1],
            target_cache.shape[0],
            target_cache.shape[1],
            target_cache.shape[2],
            int(full_mask),
        )
        entry = self._compiled_loss_cache.get(key)
        if entry is None:
            count = self._loss_call_counts.get(key, 0) + 1
            self._loss_call_counts[key] = count
            if count >= 64 and len(self._compiled_loss_cache) < 8:
                try:
                    include = os.path.expanduser("~/.local/include")
                    library = os.path.expanduser("~/.local/lib")
                    if os.path.isdir(include) and "CPATH" not in os.environ:
                        os.environ["CPATH"] = include
                    if os.path.isdir(library) and "LIBRARY_PATH" not in os.environ:
                        os.environ["LIBRARY_PATH"] = library
                    amp = self._amp_nn
                    gamma_n = self.gamma ** self.n_steps
                    shift = self.n_steps
                    loss_name = self.loss_name
                    history = self.history
                    action_count = self.nn.ffn[-1].out_features
                    master_dtype = self.nn.ffn[0].weight.dtype
                    use_shared_obs = self._can_share_obs_embedding(amp)

                    use_full_mask = full_mask

                    def loss_function(
                        obs,
                        acts,
                        next_obs,
                        next_acts,
                        legal,
                        aux_t,
                        lengths_t,
                        slots_t,
                        cache,
                    ):
                        seq_len = obs.size(1)
                        if use_shared_obs:
                            obs_embed = amp.encode_observations(obs)
                            with T.no_grad():
                                obs_bias = (
                                    amp.obs_embedding.observation_embedding.bias
                                )
                                if shift < seq_len:
                                    next_obs_embed = T.cat(
                                        (
                                            obs_embed[:, shift:],
                                            obs_bias.view(1, 1, -1).expand(
                                                obs.size(0), shift, -1
                                            ),
                                        ),
                                        dim=1,
                                    )
                                else:
                                    next_obs_embed = obs_bias.view(1, 1, -1).expand(
                                        obs.size(0), seq_len, -1
                                    )
                            q_values = amp(
                                obs, acts, precomputed_obs_embedding=obs_embed
                            )
                            with T.no_grad():
                                online_next_q = amp(
                                    next_obs,
                                    next_acts,
                                    precomputed_obs_embedding=next_obs_embed,
                                )
                        else:
                            q_values = amp(obs, acts)
                            with T.no_grad():
                                online_next_q = amp(next_obs, next_acts)
                        q_selected = q_values.gather(-1, acts).squeeze(-1)
                        if q_selected.dtype != master_dtype:
                            q_selected = q_selected.to(master_dtype)
                        with T.no_grad():
                            masked = online_next_q.masked_fill(
                                ~legal, float("-inf")
                            )
                            argmax = masked.argmax(dim=-1, keepdim=True)
                            positions = T.arange(seq_len, device=obs.device)
                            flat = (
                                slots_t.unsqueeze(1)
                                * (cache.size(1) * action_count)
                                + positions.unsqueeze(0) * action_count
                                + argmax.squeeze(-1)
                            )
                            next_q = (
                                cache.view(-1)
                                .gather(0, flat.reshape(-1))
                                .view(obs.size(0), seq_len)
                            )
                            has_next = legal.any(dim=-1)
                            next_q = T.where(
                                has_next,
                                next_q.to(master_dtype),
                                T.zeros_like(next_q, dtype=master_dtype),
                            )
                            rewards = aux_t[..., 0].to(master_dtype)
                            nonterminal = aux_t[..., 1].to(master_dtype)
                            target_values = (
                                rewards + next_q * gamma_n * nonterminal
                            )
                            if not use_full_mask:
                                loss_mask = aux_t[..., 2] > 0.5
                        if loss_name in ("smooth_l1", "huber"):
                            loss_values = F.smooth_l1_loss(
                                q_selected, target_values, reduction="none"
                            )
                        elif loss_name == "l1":
                            loss_values = F.l1_loss(
                                q_selected, target_values, reduction="none"
                            )
                        else:
                            diff = q_selected - target_values
                            loss_values = diff * diff
                        if use_full_mask:
                            return loss_values.mean()
                        mask_float = loss_mask.to(master_dtype)
                        return (loss_values * mask_float).sum() / mask_float.sum()

                    entry = T.compile(loss_function, dynamic=False)
                except Exception:
                    entry = False
                    self._compiled_disabled = True
                self._compiled_loss_cache[key] = entry
            else:
                entry = False
        if entry:
            try:
                return entry(
                    observations,
                    actions,
                    next_observations,
                    next_actions,
                    next_legal_mask,
                    aux,
                    lengths,
                    slots,
                    target_cache,
                )
            except Exception:
                self._compiled_loss_cache[key] = False
                self._compiled_disabled = True
        return None

    def _fill_target_cache(
        self,
        sequences: list[dict],
        max_len: int,
        action_count: int,
        device: T.device,
    ) -> T.Tensor:
        missing: list[dict] = []
        missing_ids: set[int] = set()
        for sequence in sequences:
            if sequence.get("_dtqn_slot_owner") is not self._cache_owner:
                sequence["_dtqn_slot_owner"] = self._cache_owner
                sequence["_dtqn_slot"] = self._slot_counter
                self._slot_counter += 1
            if (
                sequence.get("_dtqn_target_owner") is not self._cache_owner
                or sequence.get("_dtqn_target_version") != self._target_version
            ):
                sequence_id = id(sequence)
                if sequence_id not in missing_ids:
                    missing_ids.add(sequence_id)
                    missing.append(sequence)
        if missing:
            compact_missing = (
                self.target_nn is not None
                and not self.nn.discrete
                and self._dev_obs is not None
                and all(
                    sequence["observations"].dtype == np.int8
                    and sequence["next_observations"] is None
                    and sequence.get("_dtqn_dev_owner") is self._cache_owner
                    for sequence in missing
                )
            )
            if compact_missing:
                max_missing_len = max(
                    sequence["length"] for sequence in missing
                )
                missing_slots = self._slots_to_device(
                    np.asarray(
                        [sequence["_dtqn_slot"] for sequence in missing],
                        dtype=np.int64,
                    )
                )
                gathered_obs = self._dev_obs.index_select(
                    0, missing_slots
                )[:, :max_missing_len]
                gathered_actions = self._dev_actions.index_select(
                    0, missing_slots
                )[:, :max_missing_len]
                missing_obs = T.zeros_like(gathered_obs)
                missing_actions = T.zeros_like(gathered_actions)
                shift = self.n_steps
                if max_missing_len > shift:
                    missing_obs[:, :-shift] = gathered_obs[:, shift:]
                    missing_actions[:, :-shift] = gathered_actions[:, shift:]
            else:
                missing_obs, missing_actions = self._build_next_batch_cached(
                    missing
                )
            target_q = self.target_nn(missing_obs, missing_actions)
            required_slots = self._slot_counter
            required_len = max(max_len, target_q.size(1))
            if (
                self._target_cache is None
                or self._target_cache.size(0) < required_slots
                or self._target_cache.size(1) < required_len
                or self._target_cache.dtype != target_q.dtype
            ):
                new_slots = max(512, required_slots)
                new_len = required_len
                if self._target_cache is not None:
                    new_slots = max(new_slots, self._target_cache.size(0) * 2)
                    new_len = max(new_len, self._target_cache.size(1))
                new_cache = T.zeros(
                    (new_slots, new_len, action_count),
                    dtype=target_q.dtype,
                    device=device,
                )
                if self._target_cache is not None:
                    old = self._target_cache
                    new_cache[: old.size(0), : old.size(1), : old.size(2)] = old
                self._target_cache = new_cache
            for row, sequence in enumerate(missing):
                length = sequence["length"]
                self._target_cache[sequence["_dtqn_slot"], :length] = target_q[
                    row, :length
                ]
                sequence["_dtqn_target_owner"] = self._cache_owner
                sequence["_dtqn_target_version"] = self._target_version
        return self._target_cache

    def _can_share_obs_embedding(self, forward_nn: DTQN) -> bool:
        obs_embedding = getattr(forward_nn, "obs_embedding", None)
        linear = getattr(obs_embedding, "observation_embedding", None)
        return (
            hasattr(forward_nn, "encode_observations")
            and not getattr(forward_nn, "discrete", True)
            and getattr(forward_nn, "bag_size", 0) == 0
            and isinstance(linear, T.nn.Linear)
            and linear.bias is not None
        )

    def _forward_pair_shared_embedding(
        self,
        forward_nn: DTQN,
        observations: T.Tensor,
        actions: T.Tensor,
        next_observations: T.Tensor,
        next_actions: T.Tensor,
    ) -> tuple[T.Tensor, T.Tensor]:
        obs_embed = forward_nn.encode_observations(observations)
        with T.no_grad():
            obs_bias = forward_nn.obs_embedding.observation_embedding.bias
            seq_len = obs_embed.size(1)
            shift = self.n_steps
            if shift < seq_len:
                next_obs_embed = T.cat(
                    (
                        obs_embed[:, shift:],
                        obs_bias.view(1, 1, -1).expand(
                            observations.size(0), shift, -1
                        ),
                    ),
                    dim=1,
                )
            else:
                next_obs_embed = obs_bias.view(1, 1, -1).expand(
                    observations.size(0), seq_len, -1
                )
        q_values = forward_nn(
            observations, actions, precomputed_obs_embedding=obs_embed
        )
        with T.no_grad():
            online_next_q = forward_nn(
                next_observations,
                next_actions,
                precomputed_obs_embedding=next_obs_embed,
            )
        return q_values, online_next_q

    def _loss_forward_pair(
        self,
        forward_nn: DTQN,
        observations: T.Tensor,
        actions: T.Tensor,
        next_observations: T.Tensor,
        next_actions: T.Tensor,
        share_obs_embedding: bool,
    ) -> tuple[T.Tensor, T.Tensor]:
        if self._amp_nn is None or self._compiled_disabled:
            if share_obs_embedding and self._can_share_obs_embedding(forward_nn):
                return self._forward_pair_shared_embedding(
                    forward_nn,
                    observations,
                    actions,
                    next_observations,
                    next_actions,
                )
            q_values = forward_nn(observations, actions)
            with T.no_grad():
                online_next_q = forward_nn(next_observations, next_actions)
            return q_values, online_next_q
        use_shared_key = int(
            share_obs_embedding and self._can_share_obs_embedding(forward_nn)
        )
        key = (observations.shape[0], observations.shape[1], use_shared_key)
        entry = self._compiled_forward_cache.get(key)
        if entry is None:
            count = self._shape_call_counts.get(key, 0) + 1
            self._shape_call_counts[key] = count
            if count >= 64 and len(self._compiled_forward_cache) < 4:
                try:
                    include = os.path.expanduser("~/.local/include")
                    library = os.path.expanduser("~/.local/lib")
                    if os.path.isdir(include) and "CPATH" not in os.environ:
                        os.environ["CPATH"] = include
                    if os.path.isdir(library) and "LIBRARY_PATH" not in os.environ:
                        os.environ["LIBRARY_PATH"] = library
                    amp = self._amp_nn
                    use_shared_obs = bool(use_shared_key)
                    shift = self.n_steps

                    def pair_function(obs, acts, next_obs, next_acts):
                        if use_shared_obs:
                            obs_embed = amp.encode_observations(obs)
                            with T.no_grad():
                                obs_bias = (
                                    amp.obs_embedding.observation_embedding.bias
                                )
                                seq_len = obs.size(1)
                                if shift < seq_len:
                                    next_obs_embed = T.cat(
                                        (
                                            obs_embed[:, shift:],
                                            obs_bias.view(1, 1, -1).expand(
                                                obs.size(0), shift, -1
                                            ),
                                        ),
                                        dim=1,
                                    )
                                else:
                                    next_obs_embed = obs_bias.view(
                                        1, 1, -1
                                    ).expand(obs.size(0), seq_len, -1)
                            q = amp(obs, acts, precomputed_obs_embedding=obs_embed)
                            with T.no_grad():
                                next_q = amp(
                                    next_obs,
                                    next_acts,
                                    precomputed_obs_embedding=next_obs_embed,
                                )
                            return q, next_q
                        q = amp(obs, acts)
                        with T.no_grad():
                            next_q = amp(next_obs, next_acts)
                        return q, next_q

                    entry = T.compile(pair_function, dynamic=False)
                except Exception:
                    entry = False
                    self._compiled_disabled = True
                self._compiled_forward_cache[key] = entry
            else:
                entry = False
        if entry:
            try:
                return entry(
                    observations,
                    actions,
                    next_observations,
                    next_actions,
                )
            except Exception:
                self._compiled_forward_cache[key] = False
                self._compiled_disabled = True
        if use_shared_key and self._can_share_obs_embedding(forward_nn):
            return self._forward_pair_shared_embedding(
                forward_nn,
                observations,
                actions,
                next_observations,
                next_actions,
            )
        q_values = forward_nn(observations, actions)
        with T.no_grad():
            online_next_q = forward_nn(next_observations, next_actions)
        return q_values, online_next_q

    def _init_finite_ring(self) -> None:
        ring = []
        for _ in range(8):
            pin = T.empty(1, dtype=T.bool, pin_memory=True)
            ring.append(
                {
                    "pin": pin,
                    "pin_np": pin.numpy(),
                    "event": None,
                    "pending": False,
                }
            )
        self._finite_ring = ring
        self._finite_cursor = 0

    def _check_finite_ring(self, wait_all: bool = False) -> None:
        for entry in self._finite_ring:
            if not entry["pending"]:
                continue
            event = entry["event"]
            if event is None:
                continue
            if wait_all:
                event.synchronize()
            elif not event.query():
                continue
            value = bool(entry["pin_np"][0])
            entry["pending"] = False
            entry["event"] = None
            if not value:
                raise RuntimeError("Non-finite gradient norm")

    def _enqueue_finite_check(
        self, finite: T.Tensor, device: T.device
    ) -> None:
        if device.type != "xpu":
            if not bool(finite):
                raise RuntimeError("Non-finite gradient norm")
            return
        self._check_finite_ring()
        if not self._finite_ring:
            self._init_finite_ring()
        ring = self._finite_ring
        entry = None
        for _ in range(len(ring)):
            candidate = ring[self._finite_cursor % len(ring)]
            self._finite_cursor += 1
            if not candidate["pending"]:
                entry = candidate
                break
        if entry is None:
            self._check_finite_ring(wait_all=True)
            entry = ring[self._finite_cursor % len(ring)]
            self._finite_cursor += 1
        entry["pin"].copy_(finite.reshape(1), non_blocking=True)
        event = T.xpu.Event()
        event.record(T.xpu.current_stream(device))
        entry["event"] = event
        entry["pending"] = True

    def flush_finite_checks(self) -> None:
        self._check_finite_ring(wait_all=True)

    def update_network(self, loss: T.Tensor) -> None:
        self._check_finite_ring()
        self.optimizer.zero_grad(set_to_none=True)
        if self._amp_nn is not None:
            for parameter in self._amp_parameters:
                parameter.grad = None
        loss.backward()
        if self._amp_nn is not None:
            for index, (parameter, amp_parameter) in enumerate(
                zip(self.nn.parameters(), self._amp_parameters)
            ):
                if amp_parameter.grad is None:
                    continue
                buffer = self._master_grad_buffers[index]
                if buffer is not None:
                    buffer.copy_(amp_parameter.grad)
                    parameter.grad = buffer
                else:
                    parameter.grad = amp_parameter.grad.to(T.float32)
                amp_parameter.grad = None
        if self.gradient_clip_norm is not None:
            grads = [
                parameter.grad
                for parameter in self.nn.parameters()
                if parameter.grad is not None
            ]
            if grads:
                norms = T._foreach_norm(grads, 2.0)
                total_norm = T.linalg.vector_norm(T.stack(norms))
                self._enqueue_finite_check(
                    T.isfinite(total_norm),
                    next(self.nn.parameters()).device,
                )
                clip_coef = T.clamp(
                    self._clip_norm_tensor / (total_norm + 1e-6),
                    max=1.0,
                )
                T._foreach_mul_(grads, clip_coef)
        self.optimizer.step()
        if self._amp_nn is not None:
            with T.no_grad():
                for parameter, amp_parameter in zip(
                    self.nn.parameters(), self._amp_parameters
                ):
                    amp_parameter.copy_(parameter)

    def train_one_turn(self, batch: list[list[Transition]]) -> float:
        loss = self.compute_loss(batch)
        self.update_network(loss)
        self.num_train_steps += 1
        if self.num_train_steps % self.target_update_frequency == 0:
            self.sync_target()
        result = float(loss.item())
        self.flush_finite_checks()
        return result

    def sync_target(self) -> None:
        if self.target_nn is not None:
            self.target_nn.load_state_dict(self.nn.state_dict())
            self._target_version += 1

    def mask_actions(
        self,
        q_values: T.Tensor,
        legal_actions_per_sample: list[list[int]],
    ) -> T.Tensor:
        if q_values.ndim != 2:
            raise ValueError("q_values must have shape [batch, action_count]")
        mask_np = np.zeros(q_values.shape, dtype=bool)
        for row, legal_actions in enumerate(legal_actions_per_sample):
            if not legal_actions:
                continue
            mask_np[row, legal_actions] = True
        masks = T.as_tensor(mask_np, device=q_values.device)
        return q_values.masked_fill(~masks, float("-inf"))

    def save(self, path: str) -> None:
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        T.save(self.nn.state_dict(), path)

    def load(self, path: str) -> None:
        self.nn.load_state_dict(T.load(path))
        if self._amp_nn is not None:
            with T.no_grad():
                for parameter, amp_parameter in zip(
                    self.nn.parameters(), self._amp_parameters
                ):
                    amp_parameter.copy_(parameter)

    def prepare_sequence(
        self,
        sequence: list[Transition] | dict,
        cache: bool = True,
    ) -> dict:
        if isinstance(sequence, dict):
            if (
                sequence.get("history_len") == self.nn.history_len
                and sequence.get("history") == self.history
                and sequence.get("n_steps") == self.n_steps
                and sequence.get("gamma") == self.gamma
            ):
                return sequence
            sequence = sequence.get("transitions", [])
        elif cache:
            cache_key = id(sequence)
            cached = self._raw_sequence_cache.get(cache_key)
            if cached is not None:
                cached_list, first, last, cached_length, prepared = cached
                if (
                    cached_list is sequence
                    and len(sequence) == cached_length
                    and sequence
                    and sequence[0] is first
                    and sequence[-1] is last
                ):
                    return prepared
        raw_list = sequence
        sequence = list(sequence)[-self.nn.history_len:]
        if not sequence:
            raise ValueError("Empty transition sequence")

        obs_shape = (
            self.nn.obs_dim
            if isinstance(self.nn.obs_dim, tuple)
            else (self.nn.obs_dim,)
        )
        action_count = self.nn.ffn[-1].out_features
        all_arrays = [np.asarray(transition.state) for transition in sequence]
        all_arrays.extend(
            np.asarray(transition.next_player_state)
            for transition in sequence
            if transition.next_player_state is not None
        )
        compact = not self.nn.discrete and all(
            array.dtype == np.int8 for array in all_arrays
        )
        np_dtype = (
            np.int64
            if self.nn.discrete
            else (np.int8 if compact else np.float32)
        )
        length = len(sequence)
        observations = np.asarray(
            [transition.state for transition in sequence], dtype=np_dtype
        )
        actions = np.asarray(
            [int(transition.action) for transition in sequence], dtype=np.int64
        )
        rewards = np.asarray(
            [float(transition.reward) for transition in sequence], dtype=np.float32
        )
        base_terminal = np.asarray(
            [
                transition.done or transition.next_player_state is None
                for transition in sequence
            ],
            dtype=bool,
        )
        legal_mask = np.zeros((length, action_count), dtype=bool)
        for row, transition in enumerate(sequence):
            if transition.legal_actions:
                legal_mask[row, transition.legal_actions] = True

        next_observations = None
        next_legal_mask = None
        if self.n_steps == 1:
            rewards_final = rewards
            terminal = base_terminal
            valid = np.ones(length, dtype=bool)
            shift_ok = length == 0 or sequence[-1].next_player_state is None
            if shift_ok:
                for index in range(length - 1):
                    next_state = sequence[index].next_player_state
                    next_legal = sequence[index].next_legal_player_actions
                    next_transition = sequence[index + 1]
                    if next_state is None or not np.array_equal(
                        np.asarray(next_state), np.asarray(next_transition.state)
                    ):
                        shift_ok = False
                        break
                    if list(next_legal or []) != list(
                        next_transition.legal_actions or []
                    ):
                        shift_ok = False
                        break
            if not shift_ok:
                next_observations = np.zeros(
                    (length, *obs_shape), dtype=np_dtype
                )
                next_legal_mask = np.zeros((length, action_count), dtype=bool)
                for row, transition in enumerate(sequence):
                    if transition.next_player_state is not None:
                        next_observations[row] = np.asarray(
                            transition.next_player_state, dtype=np_dtype
                        )
                    if transition.next_legal_player_actions:
                        next_legal_mask[
                            row, transition.next_legal_player_actions
                        ] = True
        else:
            rewards_final = np.zeros(length, dtype=np.float32)
            terminal = np.ones(length, dtype=bool)
            valid = np.zeros(length, dtype=bool)
            gamma = self.gamma
            n_steps = self.n_steps
            for index in range(length):
                if base_terminal[index]:
                    rewards_final[index] = rewards[index]
                    terminal[index] = True
                    valid[index] = True
                    continue
                horizon_end = min(length, index + n_steps)
                stop = -1
                for probe in range(index, horizon_end):
                    if base_terminal[probe]:
                        stop = probe
                        break
                if stop >= 0:
                    total = 0.0
                    factor = 1.0
                    for step in range(index, stop + 1):
                        total += factor * float(rewards[step])
                        factor *= gamma
                    rewards_final[index] = total
                    terminal[index] = True
                    valid[index] = True
                elif index + n_steps < length:
                    total = 0.0
                    factor = 1.0
                    for step in range(index, index + n_steps):
                        total += factor * float(rewards[step])
                        factor *= gamma
                    rewards_final[index] = total
                    terminal[index] = False
                    valid[index] = True
                else:
                    rewards_final[index] = 0.0
                    terminal[index] = True
                    valid[index] = False

        prepared = {
            "length": length,
            "observations": observations,
            "actions": actions,
            "rewards": rewards_final,
            "terminal": terminal,
            "valid": valid,
            "legal_mask": legal_mask,
            "next_observations": next_observations,
            "next_legal_mask": next_legal_mask,
            "history_len": self.nn.history_len,
            "history": self.history,
            "n_steps": self.n_steps,
            "gamma": self.gamma,
            "transitions": sequence,
            "target_version": -1,
            "target_q": None,
        }
        if cache and not isinstance(raw_list, dict):
            self._raw_sequence_cache[id(raw_list)] = (
                raw_list,
                raw_list[0] if raw_list else None,
                raw_list[-1] if raw_list else None,
                len(raw_list),
                prepared,
            )
        return prepared

    def _prepare_sequences(self, batch) -> list[dict]:
        return [self.prepare_sequence(sequence) for sequence in batch]

    def _slots_to_device(self, values) -> T.Tensor:
        device = next(self.nn.parameters()).device
        if device.type != "xpu":
            return T.as_tensor(values, dtype=T.long, device=device)
        count = len(values)
        ring = self._slots_ring
        if ring is None or ring[0]["pin"].numel() < count:
            if ring is not None:
                T.xpu.current_stream(device).synchronize()
            capacity = 128
            while capacity < count:
                capacity *= 2
            ring = []
            for _ in range(8):
                pin = T.empty(capacity, dtype=T.long, pin_memory=True)
                ring.append(
                    {
                        "pin": pin,
                        "pin_np": pin.numpy(),
                        "dev": T.empty(capacity, dtype=T.long, device=device),
                        "event": None,
                    }
                )
            self._slots_ring = ring
            self._slots_ring_cursor = 0
        slot = ring[self._slots_ring_cursor % len(ring)]
        self._slots_ring_cursor += 1
        event = slot["event"]
        if event is not None:
            event.synchronize()
        slot["pin_np"][:count] = values
        slot["dev"][:count].copy_(slot["pin"][:count], non_blocking=True)
        event = T.xpu.Event()
        event.record(T.xpu.current_stream(device))
        slot["event"] = event
        return slot["dev"][:count]

    def _stage_pending(
        self,
        pending: list[dict],
        obs_shape: tuple[int, ...],
        action_count: int,
        stored_len: int,
        device: T.device,
    ) -> T.Tensor:
        count = len(pending)
        key = (stored_len, obs_shape, action_count)
        ring = self._pending_ring
        if (
            ring is None
            or self._pending_stage_key != key
            or ring[0]["obs_pin"].size(0) < count
        ):
            if ring is not None:
                T.xpu.current_stream(device).synchronize()
            capacity = 128
            while capacity < count:
                capacity *= 2
            ring = []
            for _ in range(8):
                obs_pin = T.empty(
                    (capacity, stored_len, *obs_shape),
                    dtype=T.int8,
                    pin_memory=True,
                )
                actions_pin = T.empty(
                    (capacity, stored_len, 1),
                    dtype=T.long,
                    pin_memory=True,
                )
                legal_pin = T.empty(
                    (capacity, stored_len, action_count),
                    dtype=T.bool,
                    pin_memory=True,
                )
                aux_pin = T.empty(
                    (capacity, stored_len, 3),
                    dtype=T.float32,
                    pin_memory=True,
                )
                lengths_pin = T.empty(capacity, dtype=T.long, pin_memory=True)
                ring.append(
                    {
                        "obs_pin": obs_pin,
                        "obs_pin_np": obs_pin.numpy(),
                        "actions_pin": actions_pin,
                        "actions_pin_np": actions_pin.numpy(),
                        "legal_pin": legal_pin,
                        "legal_pin_np": legal_pin.numpy(),
                        "aux_pin": aux_pin,
                        "aux_pin_np": aux_pin.numpy(),
                        "lengths_pin": lengths_pin,
                        "lengths_pin_np": lengths_pin.numpy(),
                        "event": None,
                    }
                )
            self._pending_ring = ring
            self._pending_ring_cursor = 0
            self._pending_stage_key = key
            self._pending_stage_dev = {
                "obs": T.empty(
                    (capacity, stored_len, *obs_shape), dtype=T.int8, device=device
                ),
                "actions": T.empty(
                    (capacity, stored_len, 1), dtype=T.long, device=device
                ),
                "legal": T.empty(
                    (capacity, stored_len, action_count),
                    dtype=T.bool,
                    device=device,
                ),
                "aux": T.empty(
                    (capacity, stored_len, 3), dtype=T.float32, device=device
                ),
                "lengths": T.empty(capacity, dtype=T.long, device=device),
            }
        slot = ring[self._pending_ring_cursor % len(ring)]
        self._pending_ring_cursor += 1
        event = slot["event"]
        if event is not None:
            event.synchronize()
        obs_np = slot["obs_pin_np"][:count]
        actions_np = slot["actions_pin_np"][:count]
        legal_np = slot["legal_pin_np"][:count]
        aux_np = slot["aux_pin_np"][:count]
        lengths_np = slot["lengths_pin_np"][:count]
        slots_np = np.zeros(count, dtype=np.int64)
        for row, sequence in enumerate(pending):
            length = sequence["length"]
            obs_np[row, :length] = sequence["observations"]
            if length < stored_len:
                obs_np[row, length:] = 0
            actions_np[row, :length, 0] = sequence["actions"]
            if length < stored_len:
                actions_np[row, length:, 0] = 0
            legal_row = legal_np[row]
            legal_row[:] = False
            shift = self.n_steps
            if sequence["next_legal_mask"] is not None:
                legal_row[:length] = sequence["next_legal_mask"]
            elif length > shift:
                legal_row[: length - shift] = sequence["legal_mask"][shift:]
            aux_np[row, :length, 0] = sequence["rewards"]
            aux_np[row, :length, 1] = ~sequence["terminal"]
            aux_np[row, :length, 2] = sequence["valid"]
            if length < stored_len:
                aux_np[row, length:] = 0.0
            lengths_np[row] = length
            slots_np[row] = sequence["_dtqn_slot"]
        dev = self._pending_stage_dev
        dev["obs"][:count].copy_(slot["obs_pin"][:count], non_blocking=True)
        dev["actions"][:count].copy_(
            slot["actions_pin"][:count], non_blocking=True
        )
        dev["legal"][:count].copy_(slot["legal_pin"][:count], non_blocking=True)
        dev["aux"][:count].copy_(slot["aux_pin"][:count], non_blocking=True)
        dev["lengths"][:count].copy_(
            slot["lengths_pin"][:count], non_blocking=True
        )
        event = T.xpu.Event()
        event.record(T.xpu.current_stream(device))
        slot["event"] = event
        pending_slots = self._slots_to_device(slots_np)
        self._dev_obs.index_copy_(0, pending_slots, dev["obs"][:count])
        self._dev_actions.index_copy_(0, pending_slots, dev["actions"][:count])
        self._dev_next_legal.index_copy_(
            0, pending_slots, dev["legal"][:count]
        )
        self._dev_aux.index_copy_(0, pending_slots, dev["aux"][:count])
        self._dev_lengths.index_copy_(
            0, pending_slots, dev["lengths"][:count]
        )
        for sequence in pending:
            sequence["_dtqn_dev_owner"] = self._cache_owner
        return pending_slots

    def _build_compact_batch(self, sequences: list[dict]):
        device = next(self.nn.parameters()).device
        obs_shape = (
            self.nn.obs_dim
            if isinstance(self.nn.obs_dim, tuple)
            else (self.nn.obs_dim,)
        )
        action_count = self.nn.ffn[-1].out_features
        slots_list: list[int] = []
        pending: list[dict] = []
        max_len = 0
        for sequence in sequences:
            if sequence.get("_dtqn_slot_owner") is not self._cache_owner:
                sequence["_dtqn_slot_owner"] = self._cache_owner
                sequence["_dtqn_slot"] = self._slot_counter
                self._slot_counter += 1
            slots_list.append(sequence["_dtqn_slot"])
            length = sequence["length"]
            if length > max_len:
                max_len = length
            if sequence.get("_dtqn_dev_owner") is not self._cache_owner:
                pending.append(sequence)
        required_slots = self._slot_counter
        if (
            self._dev_obs is None
            or self._dev_obs.size(0) < required_slots
            or self._dev_obs.size(1) < max_len
        ):
            new_slots = max(64, required_slots)
            new_len = max_len
            if self._dev_obs is not None:
                new_slots = max(new_slots, self._dev_obs.size(0) * 2)
                new_len = max(new_len, self._dev_obs.size(1))
            new_obs = T.zeros(
                (new_slots, new_len, *obs_shape), dtype=T.int8, device=device
            )
            new_actions = T.zeros((new_slots, new_len, 1), dtype=T.long, device=device)
            new_next_legal = T.zeros(
                (new_slots, new_len, action_count), dtype=T.bool, device=device
            )
            new_aux = T.zeros((new_slots, new_len, 3), dtype=T.float32, device=device)
            new_lengths = T.zeros(new_slots, dtype=T.long, device=device)
            if self._dev_obs is not None:
                old_slots = self._dev_obs.size(0)
                old_len = self._dev_obs.size(1)
                new_obs[:old_slots, :old_len] = self._dev_obs
                new_actions[:old_slots, :old_len] = self._dev_actions
                new_next_legal[:old_slots, :old_len] = self._dev_next_legal
                new_aux[:old_slots, :old_len] = self._dev_aux
                new_lengths[:old_slots] = self._dev_lengths
            self._dev_obs = new_obs
            self._dev_actions = new_actions
            self._dev_next_legal = new_next_legal
            self._dev_aux = new_aux
            self._dev_lengths = new_lengths
        if pending:
            if device.type == "xpu":
                self._stage_pending(
                    pending,
                    obs_shape,
                    action_count,
                    self._dev_obs.size(1),
                    device,
                )
            else:
                count = len(pending)
                stored_len = self._dev_obs.size(1)
                obs_np = np.zeros(
                    (count, stored_len, *obs_shape), dtype=np.int8
                )
                actions_np = np.zeros((count, stored_len, 1), dtype=np.int64)
                next_legal_np = np.zeros(
                    (count, stored_len, action_count), dtype=bool
                )
                aux_np = np.zeros((count, stored_len, 3), dtype=np.float32)
                lengths_np = np.zeros(count, dtype=np.int64)
                slots_np = np.zeros(count, dtype=np.int64)
                for row, sequence in enumerate(pending):
                    length = sequence["length"]
                    obs_np[row, :length] = sequence["observations"]
                    actions_np[row, :length, 0] = sequence["actions"]
                    shift = self.n_steps
                    if sequence["next_legal_mask"] is not None:
                        next_legal_np[row, :length] = sequence[
                            "next_legal_mask"
                        ]
                    elif length > shift:
                        next_legal_np[row, : length - shift] = sequence[
                            "legal_mask"
                        ][shift:]
                    aux_np[row, :length, 0] = sequence["rewards"]
                    aux_np[row, :length, 1] = ~sequence["terminal"]
                    aux_np[row, :length, 2] = sequence["valid"]
                    lengths_np[row] = length
                    slots_np[row] = sequence["_dtqn_slot"]
                pending_slots = T.as_tensor(
                    slots_np, dtype=T.long, device=device
                )
                self._dev_obs.index_copy_(
                    0,
                    pending_slots,
                    T.as_tensor(obs_np, dtype=T.int8, device=device),
                )
                self._dev_actions.index_copy_(
                    0,
                    pending_slots,
                    T.as_tensor(actions_np, dtype=T.long, device=device),
                )
                self._dev_next_legal.index_copy_(
                    0,
                    pending_slots,
                    T.as_tensor(next_legal_np, dtype=T.bool, device=device),
                )
                self._dev_aux.index_copy_(
                    0,
                    pending_slots,
                    T.as_tensor(aux_np, dtype=T.float32, device=device),
                )
                self._dev_lengths.index_copy_(
                    0,
                    pending_slots,
                    T.as_tensor(lengths_np, dtype=T.long, device=device),
                )
                for sequence in pending:
                    sequence["_dtqn_dev_owner"] = self._cache_owner
        slots = self._slots_to_device(slots_list)
        observations = self._dev_obs[:, :max_len].index_select(0, slots)
        actions = self._dev_actions[:, :max_len].index_select(0, slots)
        next_legal_mask = self._dev_next_legal[:, :max_len].index_select(0, slots)
        aux = self._dev_aux[:, :max_len].index_select(0, slots)
        lengths_t = self._dev_lengths.index_select(0, slots)
        return observations, actions, lengths_t, next_legal_mask, aux, slots

    def _target_next_q_selected(
        self,
        sequences: list[dict],
        next_actions_argmax: T.Tensor,
        max_len: int,
        action_count: int,
        device: T.device,
        slots: T.Tensor | None = None,
    ) -> T.Tensor:
        cache = self._fill_target_cache(
            sequences, max_len, action_count, device
        )
        if slots is None:
            slots = T.as_tensor(
                [sequence["_dtqn_slot"] for sequence in sequences],
                dtype=T.long,
                device=device,
            )
        positions = T.arange(max_len, device=device)
        flat_indices = (
            slots.unsqueeze(1) * (cache.size(1) * action_count)
            + positions.unsqueeze(0) * action_count
            + next_actions_argmax.squeeze(-1)
        )
        return cache.view(-1).gather(0, flat_indices.reshape(-1)).view_as(flat_indices)

    def _target_next_q(
        self,
        sequences: list[dict],
        next_observations: T.Tensor,
        next_actions: T.Tensor,
        max_len: int,
        device: T.device,
    ) -> T.Tensor:
        if self.target_nn is None:
            return self.nn(next_observations, next_actions)
        missing: list[dict] = []
        missing_ids: set[int] = set()
        for sequence in sequences:
            if (
                sequence.get("target_version") != self._target_version
                or sequence.get("target_q") is None
            ):
                sequence_id = id(sequence)
                if sequence_id not in missing_ids:
                    missing_ids.add(sequence_id)
                    missing.append(sequence)
        if missing:
            missing_obs, missing_actions = self._build_next_batch_cached(missing)
            target_q = self.target_nn(missing_obs, missing_actions)
            for row, sequence in enumerate(missing):
                sequence["target_q"] = target_q[row, : sequence["length"]].detach()
                sequence["target_version"] = self._target_version
        target_qs = [sequence["target_q"] for sequence in sequences]
        target_next_q = T.nn.utils.rnn.pad_sequence(target_qs, batch_first=True)
        if target_next_q.size(1) < max_len:
            padding = T.zeros(
                (
                    len(sequences),
                    max_len - target_next_q.size(1),
                    target_next_q.size(2),
                ),
                dtype=target_next_q.dtype,
                device=device,
            )
            target_next_q = T.cat([target_next_q, padding], dim=1)
        return target_next_q

    def _build_batch_cached(
        self,
        sequences: list[dict],
    ) -> tuple[T.Tensor, T.Tensor, list[int]]:
        device = next(self.nn.parameters()).device
        obs_shape = (
            self.nn.obs_dim
            if isinstance(self.nn.obs_dim, tuple)
            else (self.nn.obs_dim,)
        )
        compact = not self.nn.discrete and all(
            sequence["observations"].dtype == np.int8
            for sequence in sequences
        )
        obs_dtype = (
            T.long
            if self.nn.discrete
            else (T.int8 if compact else T.float32)
        )
        np_dtype = (
            np.int64
            if self.nn.discrete
            else (np.int8 if compact else np.float32)
        )
        max_len = max(sequence["length"] for sequence in sequences)
        observations_np = np.zeros(
            (len(sequences), max_len, *obs_shape), dtype=np_dtype
        )
        actions_np = np.zeros((len(sequences), max_len, 1), dtype=np.int64)
        lengths: list[int] = []
        for row, sequence in enumerate(sequences):
            length = sequence["length"]
            observations_np[row, :length] = sequence["observations"]
            actions_np[row, :length, 0] = sequence["actions"]
            lengths.append(length)
        observations = T.as_tensor(observations_np, dtype=obs_dtype, device=device)
        actions = T.as_tensor(actions_np, dtype=T.long, device=device)
        return observations, actions, lengths

    def _build_next_batch_cached(
        self,
        sequences: list[dict],
    ) -> tuple[T.Tensor, T.Tensor]:
        device = next(self.nn.parameters()).device
        obs_shape = (
            self.nn.obs_dim
            if isinstance(self.nn.obs_dim, tuple)
            else (self.nn.obs_dim,)
        )
        compact = not self.nn.discrete and all(
            sequence["observations"].dtype == np.int8
            for sequence in sequences
        )
        obs_dtype = (
            T.long
            if self.nn.discrete
            else (T.int8 if compact else T.float32)
        )
        np_dtype = (
            np.int64
            if self.nn.discrete
            else (np.int8 if compact else np.float32)
        )
        max_len = max(sequence["length"] for sequence in sequences)
        next_observations_np = np.zeros(
            (len(sequences), max_len, *obs_shape), dtype=np_dtype
        )
        next_actions_np = np.zeros((len(sequences), max_len, 1), dtype=np.int64)
        shift = self.n_steps
        for row, sequence in enumerate(sequences):
            length = sequence["length"]
            if sequence["next_observations"] is not None:
                next_observations_np[row, :length] = sequence["next_observations"]
            elif length > shift:
                next_observations_np[row, : length - shift] = sequence["observations"][shift:]
            if sequence["next_observations"] is None and length > shift:
                next_actions_np[row, : length - shift, 0] = sequence["actions"][shift:]
            elif sequence["next_observations"] is not None and length > 1:
                next_actions_np[row, : length - 1, 0] = sequence["actions"][1:]
        next_observations = T.as_tensor(
            next_observations_np, dtype=obs_dtype, device=device
        )
        next_actions = T.as_tensor(next_actions_np, dtype=T.long, device=device)
        return next_observations, next_actions

    def _build_next_legal_mask_cached(
        self,
        sequences: list[dict],
        max_len: int,
        action_count: int,
        device: T.device,
    ) -> T.Tensor:
        mask_np = np.zeros((len(sequences), max_len, action_count), dtype=bool)
        shift = self.n_steps
        for row, sequence in enumerate(sequences):
            length = sequence["length"]
            if sequence["next_legal_mask"] is not None:
                mask_np[row, :length] = sequence["next_legal_mask"]
            elif length > shift:
                mask_np[row, : length - shift] = sequence["legal_mask"][shift:]
        return T.as_tensor(mask_np, device=device)

    def _build_batch(
        self,
        sequences: list[list[Transition]],
    ) -> tuple[T.Tensor, T.Tensor, list[int]]:
        device = next(self.nn.parameters()).device
        obs_shape = self.nn.obs_dim if isinstance(self.nn.obs_dim, tuple) else (self.nn.obs_dim,)
        obs_dtype = T.long if self.nn.discrete else T.float32
        np_dtype = np.int64 if self.nn.discrete else np.float32
        max_len = max(len(sequence) for sequence in sequences)

        observations_np = np.zeros(
            (len(sequences), max_len, *obs_shape),
            dtype=np_dtype,
        )
        actions_np = np.zeros(
            (len(sequences), max_len, 1),
            dtype=np.int64,
        )
        lengths: list[int] = []
        for row, sequence in enumerate(sequences):
            length = len(sequence)
            observations_np[row, :length] = np.asarray(
                [transition.state for transition in sequence],
                dtype=np_dtype,
            )
            actions_np[row, :length, 0] = [
                int(transition.action) for transition in sequence
            ]
            lengths.append(length)

        observations = T.as_tensor(observations_np, dtype=obs_dtype, device=device)
        actions = T.as_tensor(actions_np, dtype=T.long, device=device)
        return observations, actions, lengths

    def _build_next_batch(
        self,
        sequences: list[list[Transition]],
    ) -> tuple[T.Tensor, T.Tensor]:
        device = next(self.nn.parameters()).device
        obs_shape = self.nn.obs_dim if isinstance(self.nn.obs_dim, tuple) else (self.nn.obs_dim,)
        obs_dtype = T.long if self.nn.discrete else T.float32
        np_dtype = np.int64 if self.nn.discrete else np.float32
        max_len = max(len(sequence) for sequence in sequences)

        next_observations_np = np.zeros(
            (len(sequences), max_len, *obs_shape),
            dtype=np_dtype,
        )
        next_actions_np = np.zeros(
            (len(sequences), max_len, 1),
            dtype=np.int64,
        )
        for row, sequence in enumerate(sequences):
            next_columns = [
                column
                for column, transition in enumerate(sequence)
                if transition.next_player_state is not None
            ]
            if next_columns:
                next_observations_np[row, next_columns] = np.asarray(
                    [sequence[column].next_player_state for column in next_columns],
                    dtype=np_dtype,
                )
            if len(sequence) > 1:
                next_actions_np[row, : len(sequence) - 1, 0] = [
                    int(transition.action) for transition in sequence[1:]
                ]

        next_observations = T.as_tensor(
            next_observations_np, dtype=obs_dtype, device=device
        )
        next_actions = T.as_tensor(next_actions_np, dtype=T.long, device=device)
        return next_observations, next_actions

    def _build_next_legal_mask(
        self,
        sequences: list[list[Transition]],
        max_len: int,
        action_count: int,
        device: T.device,
    ) -> T.Tensor:
        mask_np = np.zeros(
            (len(sequences), max_len, action_count),
            dtype=bool,
        )
        for row, sequence in enumerate(sequences):
            for column, transition in enumerate(sequence):
                legal_actions = transition.next_legal_player_actions
                if not legal_actions:
                    continue
                mask_np[row, column, legal_actions] = True
        return T.as_tensor(mask_np, device=device)
