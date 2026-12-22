import numpy as np
import torch as T


class ActionSelector:
    def __init__(self, on_q_last=None) -> None:
        self.on_q_last = on_q_last

    def choose(
        self,
        q_last,
        legal_actions_per_sample: list[list[int]],
        epsilon: float,
    ) -> list[int]:
        selected_actions: list[int] = []
        for row, legal_actions in enumerate(legal_actions_per_sample):
            if epsilon > np.random.random():
                selected_actions.append(int(np.random.choice(legal_actions)))
            else:
                legal_values = q_last[row, legal_actions]
                selected_actions.append(
                    int(legal_actions[int(np.argmax(legal_values))])
                )
        if self.on_q_last is not None:
            self.on_q_last(
                q_last,
                legal_actions_per_sample,
                epsilon,
                selected_actions,
            )
        return selected_actions


class ActionRing:
    def __init__(self, nn, precision, selection_needs_eval: bool, selector: ActionSelector) -> None:
        self.nn = nn
        self.precision = precision
        self._selection_needs_eval = selection_needs_eval
        self.selector = selector
        self._ring_obs: T.Tensor | None = None
        self._ring_actions: T.Tensor | None = None
        self._ring_cursor: np.ndarray | None = None
        self._ring_lengths: np.ndarray | None = None
        self._ring_row_index: T.Tensor | None = None
        self._ring_capacity: int = 0
        self._ring_pinned = False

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

    def launch(
        self,
        indices: list[int],
        observations: np.ndarray,
        legal_actions_per_sample: list[list[int]],
        epsilon: float,
    ):
        if not getattr(self, "_ring_pinned", False):
            return self._launch_generic(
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
        forward_nn = self.precision.forward_nn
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

    def finish(self, handle) -> list[int]:
        if len(handle) == 5:
            return self._finish_generic(handle)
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
        selected_actions = self.selector.choose(
            q_last, legal_actions_per_sample, epsilon
        )
        chosen_pin = self._ring_chosen_pin[slot]
        self._ring_chosen_pin_np[slot][:count] = selected_actions
        chosen_dev = self._ring_chosen_dev[slot]
        chosen_dev[:count].copy_(chosen_pin[:count], non_blocking=True)
        self._ring_actions.index_copy_(0, write_slots, chosen_dev[:count])
        return selected_actions

    def _launch_generic(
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
        forward_nn = self.precision.forward_nn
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

    def _finish_generic(self, handle) -> list[int]:
        q_last_tensor, legal_actions_per_sample, epsilon, write_slots, device = handle
        if q_last_tensor.dtype in (T.float16, T.float32, T.float64):
            q_last = q_last_tensor.cpu().numpy()
        else:
            q_last = q_last_tensor.float().cpu().numpy()
        selected_actions = self.selector.choose(
            q_last, legal_actions_per_sample, epsilon
        )
        chosen = T.as_tensor(selected_actions, dtype=T.long, device=device)
        self._ring_actions.index_copy_(0, write_slots, chosen)
        return selected_actions

    def select(
        self,
        indices: list[int],
        observations: np.ndarray,
        legal_actions_per_sample: list[list[int]],
        epsilon: float,
    ) -> list[int]:
        return self.finish(
            self.launch(
                indices, observations, legal_actions_per_sample, epsilon
            )
        )
