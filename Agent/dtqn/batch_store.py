from dataclasses import dataclass

import numpy as np
import torch as T


@dataclass
class BatchTensors:
    observations: T.Tensor
    actions: T.Tensor
    lengths: T.Tensor
    next_legal_mask: T.Tensor | None = None
    aux: T.Tensor | None = None
    slots: T.Tensor | None = None
    max_len: int = 0
    compact: bool = True
    aux_card_slots: T.Tensor | None = None
    aux_card_unseen: T.Tensor | None = None
    legal_mask: T.Tensor | None = None
    step_aux: T.Tensor | None = None


class BatchStore:
    def __init__(self, nn, target_nn, n_steps: int) -> None:
        self.nn = nn
        self.target_nn = target_nn
        self.target_evaluator = None
        self.n_steps = n_steps
        self._cache_owner = object()
        self._slot_counter: int = 0
        self.target_version: int = 0
        self._target_cache: T.Tensor | None = None
        self._dev_obs: T.Tensor | None = None
        self._dev_actions: T.Tensor | None = None
        self._dev_next_legal: T.Tensor | None = None
        self._dev_aux: T.Tensor | None = None
        self._dev_lengths: T.Tensor | None = None
        self._dev_aux_slots: T.Tensor | None = None
        self._dev_aux_unseen: T.Tensor | None = None
        self._dev_legal: T.Tensor | None = None
        self._dev_step_aux: T.Tensor | None = None
        self._next_obs_buf: T.Tensor | None = None
        self._next_actions_buf: T.Tensor | None = None
        self._slots_ring: list[dict] | None = None
        self._slots_ring_cursor: int = 0
        self._pending_ring: list[dict] | None = None
        self._pending_ring_cursor: int = 0
        self._pending_stage_key = None
        self._pending_stage_dev: dict | None = None

    @property
    def slot_count(self) -> int:
        return self._slot_counter

    def _resize_aux_cache(self, slots: int, length: int, device: T.device) -> None:
        aux_slot_count = int(getattr(self.nn, "aux_card_slot_count", 0))
        if aux_slot_count <= 0:
            self._dev_aux_slots = None
            self._dev_aux_unseen = None
            return
        card_types = int(getattr(self.nn, "aux_card_types", 52))
        old_slots = 0
        old_len = 0
        if self._dev_aux_slots is not None:
            old_slots = self._dev_aux_slots.size(0)
            old_len = self._dev_aux_slots.size(1)
            if old_slots >= slots and old_len >= length:
                return
        new_slots = max(slots, old_slots)
        new_len = max(length, old_len)
        new_aux_slots = T.full(
            (new_slots, new_len, aux_slot_count),
            -2,
            dtype=T.int8,
            device=device,
        )
        new_aux_unseen = T.zeros(
            (new_slots, new_len, card_types), dtype=T.int8, device=device
        )
        if self._dev_aux_slots is not None:
            old = self._dev_aux_slots
            new_aux_slots[: old_slots, :old_len, : old.size(2)] = old
            if self._dev_aux_unseen is not None:
                old_unseen = self._dev_aux_unseen
                new_aux_unseen[
                    :old_slots, :old_len, : old_unseen.size(2)
                ] = old_unseen
        self._dev_aux_slots = new_aux_slots
        self._dev_aux_unseen = new_aux_unseen

    def _cached_aux_card_tensors(
        self, max_len: int, slots: T.Tensor
    ) -> tuple[T.Tensor | None, T.Tensor | None]:
        if self._dev_aux_slots is None or self._dev_aux_unseen is None:
            return None, None
        return (
            self._dev_aux_slots[:, :max_len].index_select(0, slots),
            self._dev_aux_unseen[:, :max_len].index_select(0, slots),
        )

    def bump_target_version(self) -> None:
        self.target_version += 1

    def reserve_caches(self, capacity: int, max_len: int) -> None:
        device = next(self.nn.parameters()).device
        obs_shape = (
            self.nn.obs_dim
            if isinstance(self.nn.obs_dim, tuple)
            else (self.nn.obs_dim,)
        )
        action_count = self.nn.ffn[-1].out_features
        shift = self.n_steps
        old_window_len = (
            self._dev_obs.size(1) - shift if self._dev_obs is not None else 0
        )
        if (
            self._dev_obs is None
            or self._dev_obs.size(0) < capacity
            or old_window_len < max_len
        ):
            new_slots = max(64, capacity)
            new_window_len = max(max_len, old_window_len)
            new_len = new_window_len + shift
            if self._dev_obs is not None:
                new_slots = max(new_slots, self._dev_obs.size(0))
            new_obs = T.zeros(
                (new_slots, new_len, *obs_shape), dtype=T.int8, device=device
            )
            new_actions = T.zeros(
                (new_slots, new_len, 1), dtype=T.long, device=device
            )
            new_next_legal = T.zeros(
                (new_slots, new_window_len, action_count),
                dtype=T.bool,
                device=device,
            )
            new_aux = T.zeros(
                (new_slots, new_window_len, 3), dtype=T.float32, device=device
            )
            new_legal = T.zeros(
                (new_slots, new_window_len, action_count),
                dtype=T.bool,
                device=device,
            )
            new_step_aux = T.zeros(
                (new_slots, new_window_len, 3),
                dtype=T.float32,
                device=device,
            )
            new_lengths = T.zeros(new_slots, dtype=T.long, device=device)
            if self._dev_obs is not None:
                old_slots = self._dev_obs.size(0)
                old_ext_len = self._dev_obs.size(1)
                old_step_channels = self._dev_step_aux.size(2)
                new_obs[:old_slots, :old_ext_len] = self._dev_obs
                new_actions[:old_slots, :old_ext_len] = self._dev_actions
                new_next_legal[:old_slots, :old_window_len] = (
                    self._dev_next_legal
                )
                new_aux[:old_slots, :old_window_len] = self._dev_aux
                new_legal[:old_slots, :old_window_len] = self._dev_legal
                new_step_aux[
                    :old_slots, :old_window_len, :old_step_channels
                ] = self._dev_step_aux
                new_lengths[:old_slots] = self._dev_lengths
            self._dev_obs = new_obs
            self._dev_actions = new_actions
            self._dev_next_legal = new_next_legal
            self._dev_aux = new_aux
            self._dev_legal = new_legal
            self._dev_step_aux = new_step_aux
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

    def _stream_sync(self, device: T.device) -> None:
        if device.type == "cuda":
            T.cuda.current_stream(device).synchronize()
        else:
            T.xpu.current_stream(device).synchronize()

    def _create_event(self, device: T.device):
        if device.type == "cuda":
            return T.cuda.Event()
        return T.xpu.Event()

    def _record_event(self, event, device: T.device) -> None:
        if device.type == "cuda":
            event.record(T.cuda.current_stream(device))
        else:
            event.record(T.xpu.current_stream(device))

    def reset(self) -> None:
        device = next(self.nn.parameters()).device
        if self._pending_ring is not None or self._dev_obs is not None:
            if device.type in ("xpu", "cuda"):
                self._stream_sync(device)
        self._cache_owner = object()
        self._slot_counter = 0
        self.target_version = 0
        self._target_cache = None
        self._dev_obs = None
        self._dev_actions = None
        self._dev_next_legal = None
        self._dev_aux = None
        self._dev_lengths = None
        self._dev_aux_slots = None
        self._dev_aux_unseen = None
        self._dev_legal = None
        self._dev_step_aux = None
        self._next_obs_buf = None
        self._next_actions_buf = None
        self._pending_ring = None
        self._pending_ring_cursor = 0
        self._pending_stage_key = None
        self._pending_stage_dev = None
        if device.type == "xpu" and hasattr(T.xpu, "empty_cache"):
            T.xpu.empty_cache()
        elif device.type == "cuda" and hasattr(T.cuda, "empty_cache"):
            T.cuda.empty_cache()

    def deduplicate(
        self, prepared: list[dict]
    ) -> tuple[list[dict], list[int] | None]:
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
                return unique, count_list
        return prepared, None

    def build(self, sequences: list[dict]) -> BatchTensors:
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
            max_len = observations.size(1)
            card_slots, card_unseen = self._cached_aux_card_tensors(
                max_len, slots
            )
            if card_slots is None:
                card_slots, card_unseen = self._build_aux_card_tensors(
                    sequences, max_len, observations.device
                )
            return BatchTensors(
                observations=observations,
                actions=actions,
                lengths=lengths_t,
                next_legal_mask=next_legal_mask,
                aux=aux,
                slots=slots,
                max_len=max_len,
                compact=True,
                aux_card_slots=card_slots,
                aux_card_unseen=card_unseen,
                legal_mask=self._dev_legal[:, :max_len].index_select(0, slots),
                step_aux=self._dev_step_aux[:, :max_len].index_select(0, slots),
            )
        device = next(self.nn.parameters()).device
        observations, actions, lengths = self._build_batch_cached(sequences)
        max_len = observations.size(1)
        action_count = self.nn.ffn[-1].out_features
        lengths_t = T.as_tensor(lengths, dtype=T.long, device=device)
        card_slots, card_unseen = self._build_aux_card_tensors(
            sequences, max_len, device
        )
        legal_np = np.zeros(
            (len(sequences), max_len, action_count), dtype=bool
        )
        step_aux_np = np.full(
            (len(sequences), max_len, 3), -1.0, dtype=np.float32
        )
        for row, sequence in enumerate(sequences):
            length = sequence["length"]
            legal_np[row, :length] = sequence["legal_mask"]
            step_rewards = sequence.get("step_rewards")
            if step_rewards is None:
                step_rewards = sequence["rewards"]
            step_terminal = sequence.get("step_terminal")
            if step_terminal is None:
                step_terminal = sequence["terminal"]
            step_aux_np[row, :length, 0] = step_rewards
            step_aux_np[row, :length, 1] = step_terminal
            teacher_actions = sequence.get("teacher_actions")
            if teacher_actions is not None:
                step_aux_np[row, :length, 2] = teacher_actions
        return BatchTensors(
            observations=observations,
            actions=actions,
            lengths=lengths_t,
            max_len=max_len,
            compact=False,
            aux_card_slots=card_slots,
            aux_card_unseen=card_unseen,
            legal_mask=T.as_tensor(legal_np, dtype=T.bool, device=device),
            step_aux=T.as_tensor(step_aux_np, dtype=T.float32, device=device),
        )

    def _build_aux_card_tensors(self, sequences, max_len, device):
        active = [
            sequence
            for sequence in sequences
            if sequence.get("aux_card_slots") is not None
        ]
        if not active:
            return None, None
        slot_width = max(
            sequence["aux_card_slots"].shape[1] for sequence in active
        )
        if slot_width <= 0:
            return None, None
        slots_np = np.full(
            (len(sequences), max_len, slot_width), -2, dtype=np.int8
        )
        unseen_np = np.zeros((len(sequences), max_len, 52), dtype=np.int8)
        for row, sequence in enumerate(sequences):
            card_slots = sequence.get("aux_card_slots")
            card_unseen = sequence.get("aux_card_unseen")
            if card_slots is None:
                continue
            length = min(sequence["length"], max_len)
            width = min(card_slots.shape[1], slot_width)
            slots_np[row, :length, :width] = card_slots[:length, :width]
            if card_unseen is not None:
                unseen_width = min(card_unseen.shape[1], 52)
                unseen_np[row, :length, :unseen_width] = card_unseen[
                    :length, :unseen_width
                ]
        return (
            T.as_tensor(slots_np, dtype=T.int8, device=device),
            T.as_tensor(unseen_np, dtype=T.int8, device=device),
        )

    def next_states(
        self,
        sequences: list[dict],
        observations: T.Tensor,
        actions: T.Tensor,
        max_len: int,
        compact: bool,
        slots: T.Tensor | None = None,
    ) -> tuple[T.Tensor, T.Tensor]:
        if not compact:
            return self._build_next_batch_cached(sequences)
        if slots is None:
            slots = self._slots_to_device(
                [sequence["_dtqn_slot"] for sequence in sequences]
            )
        shift = self.n_steps
        next_observations = self._dev_obs[
            :, shift : shift + max_len
        ].index_select(0, slots)
        next_actions = self._dev_actions[
            :, shift : shift + max_len
        ].index_select(0, slots)
        return next_observations, next_actions

    def _slots_to_device(self, values) -> T.Tensor:
        device = next(self.nn.parameters()).device
        if device.type not in ("xpu", "cuda"):
            return T.as_tensor(values, dtype=T.long, device=device)
        count = len(values)
        ring = self._slots_ring
        if ring is None or ring[0]["pin"].numel() < count:
            if ring is not None:
                self._stream_sync(device)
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
        event = slot["event"]
        if event is None:
            event = self._create_event(device)
            slot["event"] = event
        self._record_event(event, device)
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
        shift = self.n_steps
        ext_len = stored_len + shift
        aux_slot_count = int(getattr(self.nn, "aux_card_slot_count", 0))
        aux_card_types = int(getattr(self.nn, "aux_card_types", 52))
        key = (
            stored_len,
            shift,
            obs_shape,
            action_count,
            aux_slot_count,
            aux_card_types,
        )
        ring = self._pending_ring
        if (
            ring is None
            or self._pending_stage_key != key
            or ring[0]["obs_pin"].size(0) < count
        ):
            if ring is not None:
                self._stream_sync(device)
            capacity = 128
            while capacity < count:
                capacity *= 2
            ring = []
            for _ in range(8):
                obs_pin = T.empty(
                    (capacity, ext_len, *obs_shape),
                    dtype=T.int8,
                    pin_memory=True,
                )
                actions_pin = T.empty(
                    (capacity, ext_len, 1),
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
                legal_cur_pin = T.empty(
                    (capacity, stored_len, action_count),
                    dtype=T.bool,
                    pin_memory=True,
                )
                step_aux_pin = T.empty(
                    (capacity, stored_len, 3),
                    dtype=T.float32,
                    pin_memory=True,
                )
                lengths_pin = T.empty(capacity, dtype=T.long, pin_memory=True)
                aux_slots_pin = (
                    T.empty(
                        (capacity, stored_len, aux_slot_count),
                        dtype=T.int8,
                        pin_memory=True,
                    )
                    if aux_slot_count > 0
                    else None
                )
                aux_unseen_pin = (
                    T.empty(
                        (capacity, stored_len, aux_card_types),
                        dtype=T.int8,
                        pin_memory=True,
                    )
                    if aux_slot_count > 0
                    else None
                )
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
                        "legal_cur_pin": legal_cur_pin,
                        "legal_cur_pin_np": legal_cur_pin.numpy(),
                        "step_aux_pin": step_aux_pin,
                        "step_aux_pin_np": step_aux_pin.numpy(),
                        "lengths_pin": lengths_pin,
                        "lengths_pin_np": lengths_pin.numpy(),
                        "aux_slots_pin": aux_slots_pin,
                        "aux_slots_pin_np": (
                            aux_slots_pin.numpy()
                            if aux_slots_pin is not None
                            else None
                        ),
                        "aux_unseen_pin": aux_unseen_pin,
                        "aux_unseen_pin_np": (
                            aux_unseen_pin.numpy()
                            if aux_unseen_pin is not None
                            else None
                        ),
                        "event": None,
                    }
                )
            self._pending_ring = ring
            self._pending_ring_cursor = 0
            self._pending_stage_key = key
            self._pending_stage_dev = {
                "obs": T.empty(
                    (capacity, ext_len, *obs_shape), dtype=T.int8, device=device
                ),
                "actions": T.empty(
                    (capacity, ext_len, 1), dtype=T.long, device=device
                ),
                "legal": T.empty(
                    (capacity, stored_len, action_count),
                    dtype=T.bool,
                    device=device,
                ),
                "aux": T.empty(
                    (capacity, stored_len, 3), dtype=T.float32, device=device
                ),
                "legal_cur": T.empty(
                    (capacity, stored_len, action_count),
                    dtype=T.bool,
                    device=device,
                ),
                "step_aux": T.empty(
                    (capacity, stored_len, 3),
                    dtype=T.float32,
                    device=device,
                ),
                "lengths": T.empty(capacity, dtype=T.long, device=device),
                "aux_slots": (
                    T.empty(
                        (capacity, stored_len, aux_slot_count),
                        dtype=T.int8,
                        device=device,
                    )
                    if aux_slot_count > 0
                    else None
                ),
                "aux_unseen": (
                    T.empty(
                        (capacity, stored_len, aux_card_types),
                        dtype=T.int8,
                        device=device,
                    )
                    if aux_slot_count > 0
                    else None
                ),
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
        legal_cur_np = slot["legal_cur_pin_np"][:count]
        step_aux_np = slot["step_aux_pin_np"][:count]
        lengths_np = slot["lengths_pin_np"][:count]
        slots_np = np.zeros(count, dtype=np.int64)
        aux_slots_np = None
        aux_unseen_np = None
        if aux_slot_count > 0:
            aux_slots_np = slot["aux_slots_pin_np"][:count]
            aux_unseen_np = slot["aux_unseen_pin_np"][:count]
            aux_slots_np[:] = -2
            aux_unseen_np[:] = 0
        for row, sequence in enumerate(pending):
            length = sequence["length"]
            obs_np[row, :] = 0
            actions_np[row, :] = 0
            obs_np[row, :length] = sequence["observations"]
            actions_np[row, :length, 0] = sequence["actions"]
            future_obs = sequence.get("future_observations")
            if future_obs is not None and len(future_obs):
                future_count = min(
                    len(future_obs), shift, ext_len - length
                )
                if future_count > 0:
                    obs_np[row, length : length + future_count] = future_obs[
                        :future_count
                    ]
                    future_actions = sequence.get("future_actions")
                    if future_actions is not None:
                        actions_np[
                            row, length : length + future_count, 0
                        ] = future_actions[:future_count]
            legal_row = legal_np[row]
            legal_row[:] = False
            if sequence["next_legal_mask"] is not None:
                legal_row[:length] = sequence["next_legal_mask"]
            else:
                if length > shift:
                    legal_row[: length - shift] = sequence["legal_mask"][
                        shift:
                    ]
                future_legal = sequence.get("future_legal_mask")
                if future_legal is not None and len(future_legal):
                    tail_start = max(0, length - shift)
                    for position in range(tail_start, length):
                        future_index = position + shift - length
                        if future_index < len(future_legal):
                            legal_row[position] = future_legal[future_index]
            aux_np[row, :length, 0] = sequence["rewards"]
            aux_np[row, :length, 1] = ~sequence["terminal"]
            aux_np[row, :length, 2] = sequence["valid"]
            aux_np[row, length:] = 0.0
            current_legal = legal_cur_np[row]
            current_legal[:] = False
            current_legal[:length] = sequence["legal_mask"]
            step_aux_np[row, :] = 0.0
            step_aux_np[row, :, 2] = -1.0
            step_rewards = sequence.get("step_rewards")
            if step_rewards is None:
                step_rewards = sequence["rewards"]
            step_terminal = sequence.get("step_terminal")
            if step_terminal is None:
                step_terminal = sequence["terminal"]
            step_aux_np[row, :length, 0] = step_rewards
            step_aux_np[row, :length, 1] = step_terminal
            teacher_actions = sequence.get("teacher_actions")
            if teacher_actions is not None:
                step_aux_np[row, :length, 2] = teacher_actions
            lengths_np[row] = length
            slots_np[row] = sequence["_dtqn_slot"]
            if aux_slot_count > 0:
                card_slots = sequence.get("aux_card_slots")
                card_unseen = sequence.get("aux_card_unseen")
                if card_slots is not None:
                    width = min(card_slots.shape[1], aux_slot_count)
                    aux_slots_np[row, :length, :width] = card_slots[
                        :length, :width
                    ]
                if card_unseen is not None:
                    width = min(card_unseen.shape[1], aux_card_types)
                    aux_unseen_np[row, :length, :width] = card_unseen[
                        :length, :width
                    ]
        dev = self._pending_stage_dev
        dev["obs"][:count].copy_(slot["obs_pin"][:count], non_blocking=True)
        dev["actions"][:count].copy_(
            slot["actions_pin"][:count], non_blocking=True
        )
        dev["legal"][:count].copy_(slot["legal_pin"][:count], non_blocking=True)
        dev["aux"][:count].copy_(slot["aux_pin"][:count], non_blocking=True)
        dev["legal_cur"][:count].copy_(
            slot["legal_cur_pin"][:count], non_blocking=True
        )
        dev["step_aux"][:count].copy_(
            slot["step_aux_pin"][:count], non_blocking=True
        )
        dev["lengths"][:count].copy_(
            slot["lengths_pin"][:count], non_blocking=True
        )
        if aux_slot_count > 0:
            dev["aux_slots"][:count].copy_(
                slot["aux_slots_pin"][:count], non_blocking=True
            )
            dev["aux_unseen"][:count].copy_(
                slot["aux_unseen_pin"][:count], non_blocking=True
            )
        event = slot["event"]
        if event is None:
            event = self._create_event(device)
            slot["event"] = event
        self._record_event(event, device)
        pending_slots = self._slots_to_device(slots_np)
        self._dev_obs.index_copy_(0, pending_slots, dev["obs"][:count])
        self._dev_actions.index_copy_(0, pending_slots, dev["actions"][:count])
        self._dev_next_legal.index_copy_(
            0, pending_slots, dev["legal"][:count]
        )
        self._dev_aux.index_copy_(0, pending_slots, dev["aux"][:count])
        self._dev_legal.index_copy_(
            0, pending_slots, dev["legal_cur"][:count]
        )
        self._dev_step_aux.index_copy_(
            0, pending_slots, dev["step_aux"][:count]
        )
        self._dev_lengths.index_copy_(
            0, pending_slots, dev["lengths"][:count]
        )
        if aux_slot_count > 0 and self._dev_aux_slots is not None:
            self._dev_aux_slots.index_copy_(
                0, pending_slots, dev["aux_slots"][:count]
            )
            self._dev_aux_unseen.index_copy_(
                0, pending_slots, dev["aux_unseen"][:count]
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
        shift = self.n_steps
        old_window_len = (
            self._dev_obs.size(1) - shift if self._dev_obs is not None else 0
        )
        if (
            self._dev_obs is None
            or self._dev_obs.size(0) < required_slots
            or old_window_len < max_len
        ):
            new_slots = max(64, required_slots)
            new_window_len = max(max_len, old_window_len)
            new_len = new_window_len + shift
            if self._dev_obs is not None:
                old_slots = self._dev_obs.size(0)
                new_slots = max(
                    new_slots, old_slots + max(1024, old_slots // 4)
                )
            new_obs = T.zeros(
                (new_slots, new_len, *obs_shape), dtype=T.int8, device=device
            )
            new_actions = T.zeros((new_slots, new_len, 1), dtype=T.long, device=device)
            new_next_legal = T.zeros(
                (new_slots, new_window_len, action_count),
                dtype=T.bool,
                device=device,
            )
            new_aux = T.zeros(
                (new_slots, new_window_len, 3),
                dtype=T.float32,
                device=device,
            )
            new_legal = T.zeros(
                (new_slots, new_window_len, action_count),
                dtype=T.bool,
                device=device,
            )
            new_step_aux = T.zeros(
                (new_slots, new_window_len, 3),
                dtype=T.float32,
                device=device,
            )
            new_lengths = T.zeros(new_slots, dtype=T.long, device=device)
            if self._dev_obs is not None:
                old_slots = self._dev_obs.size(0)
                old_ext_len = self._dev_obs.size(1)
                old_step_channels = self._dev_step_aux.size(2)
                new_obs[:old_slots, :old_ext_len] = self._dev_obs
                new_actions[:old_slots, :old_ext_len] = self._dev_actions
                new_next_legal[:old_slots, :old_window_len] = (
                    self._dev_next_legal
                )
                new_aux[:old_slots, :old_window_len] = self._dev_aux
                new_legal[:old_slots, :old_window_len] = self._dev_legal
                new_step_aux[
                    :old_slots, :old_window_len, :old_step_channels
                ] = self._dev_step_aux
                new_lengths[:old_slots] = self._dev_lengths
            self._dev_obs = new_obs
            self._dev_actions = new_actions
            self._dev_next_legal = new_next_legal
            self._dev_aux = new_aux
            self._dev_legal = new_legal
            self._dev_step_aux = new_step_aux
            self._dev_lengths = new_lengths
        self._resize_aux_cache(
            self._dev_obs.size(0), self._dev_obs.size(1) - shift, device
        )
        if pending:
            if device.type in ("xpu", "cuda"):
                self._stage_pending(
                    pending,
                    obs_shape,
                    action_count,
                    self._dev_obs.size(1) - shift,
                    device,
                )
            else:
                count = len(pending)
                stored_len = self._dev_obs.size(1) - shift
                ext_len = self._dev_obs.size(1)
                obs_np = np.zeros(
                    (count, ext_len, *obs_shape), dtype=np.int8
                )
                actions_np = np.zeros((count, ext_len, 1), dtype=np.int64)
                next_legal_np = np.zeros(
                    (count, stored_len, action_count), dtype=bool
                )
                aux_np = np.zeros((count, stored_len, 3), dtype=np.float32)
                legal_cur_np = np.zeros(
                    (count, stored_len, action_count), dtype=bool
                )
                step_aux_np = np.full(
                    (count, stored_len, 3), -1.0, dtype=np.float32
                )
                lengths_np = np.zeros(count, dtype=np.int64)
                slots_np = np.zeros(count, dtype=np.int64)
                aux_slot_count = int(getattr(self.nn, "aux_card_slot_count", 0))
                aux_card_types = int(getattr(self.nn, "aux_card_types", 52))
                aux_slots_np = (
                    np.full((count, stored_len, aux_slot_count), -2, dtype=np.int8)
                    if aux_slot_count > 0
                    else None
                )
                aux_unseen_np = (
                    np.zeros((count, stored_len, aux_card_types), dtype=np.int8)
                    if aux_slot_count > 0
                    else None
                )
                for row, sequence in enumerate(pending):
                    length = sequence["length"]
                    obs_np[row, :] = 0
                    actions_np[row, :] = 0
                    obs_np[row, :length] = sequence["observations"]
                    actions_np[row, :length, 0] = sequence["actions"]
                    future_obs = sequence.get("future_observations")
                    if future_obs is not None and len(future_obs):
                        future_count = min(
                            len(future_obs), shift, ext_len - length
                        )
                        if future_count > 0:
                            obs_np[
                                row, length : length + future_count
                            ] = future_obs[:future_count]
                            future_actions = sequence.get("future_actions")
                            if future_actions is not None:
                                actions_np[
                                    row, length : length + future_count, 0
                                ] = future_actions[:future_count]
                    legal_row = next_legal_np[row]
                    legal_row[:] = False
                    if sequence["next_legal_mask"] is not None:
                        legal_row[:length] = sequence["next_legal_mask"]
                    else:
                        if length > shift:
                            legal_row[: length - shift] = sequence[
                                "legal_mask"
                            ][shift:]
                        future_legal = sequence.get("future_legal_mask")
                        if future_legal is not None and len(future_legal):
                            tail_start = max(0, length - shift)
                            for position in range(tail_start, length):
                                future_index = position + shift - length
                                if future_index < len(future_legal):
                                    legal_row[position] = future_legal[
                                        future_index
                                    ]
                    aux_np[row, :length, 0] = sequence["rewards"]
                    aux_np[row, :length, 1] = ~sequence["terminal"]
                    aux_np[row, :length, 2] = sequence["valid"]
                    legal_cur_np[row, :length] = sequence["legal_mask"]
                    step_rewards = sequence.get("step_rewards")
                    if step_rewards is None:
                        step_rewards = sequence["rewards"]
                    step_terminal = sequence.get("step_terminal")
                    if step_terminal is None:
                        step_terminal = sequence["terminal"]
                    step_aux_np[row, :length, 0] = step_rewards
                    step_aux_np[row, :length, 1] = step_terminal
                    teacher_actions = sequence.get("teacher_actions")
                    if teacher_actions is not None:
                        step_aux_np[row, :length, 2] = teacher_actions
                    lengths_np[row] = length
                    slots_np[row] = sequence["_dtqn_slot"]
                    if aux_slot_count > 0:
                        card_slots = sequence.get("aux_card_slots")
                        card_unseen = sequence.get("aux_card_unseen")
                        if card_slots is not None:
                            width = min(card_slots.shape[1], aux_slot_count)
                            aux_slots_np[row, :length, :width] = card_slots[
                                :length, :width
                            ]
                        if card_unseen is not None:
                            width = min(card_unseen.shape[1], aux_card_types)
                            aux_unseen_np[row, :length, :width] = card_unseen[
                                :length, :width
                            ]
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
                self._dev_legal.index_copy_(
                    0,
                    pending_slots,
                    T.as_tensor(legal_cur_np, dtype=T.bool, device=device),
                )
                self._dev_step_aux.index_copy_(
                    0,
                    pending_slots,
                    T.as_tensor(step_aux_np, dtype=T.float32, device=device),
                )
                self._dev_lengths.index_copy_(
                    0,
                    pending_slots,
                    T.as_tensor(lengths_np, dtype=T.long, device=device),
                )
                if aux_slot_count > 0 and self._dev_aux_slots is not None:
                    self._dev_aux_slots.index_copy_(
                        0,
                        pending_slots,
                        T.as_tensor(aux_slots_np, dtype=T.int8, device=device),
                    )
                    self._dev_aux_unseen.index_copy_(
                        0,
                        pending_slots,
                        T.as_tensor(aux_unseen_np, dtype=T.int8, device=device),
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

    def _target_forward(
        self,
        observations: T.Tensor,
        actions: T.Tensor,
    ) -> T.Tensor:
        if self.target_evaluator is not None:
            return self.target_evaluator(observations, actions)
        return self.target_nn(observations, actions)

    def fill_target_cache(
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
                or sequence.get("_dtqn_target_version") != self.target_version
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
                shift = self.n_steps
                missing_obs = self._dev_obs.index_select(
                    0, missing_slots
                )[:, shift : shift + max_missing_len]
                missing_actions = self._dev_actions.index_select(
                    0, missing_slots
                )[:, shift : shift + max_missing_len]
            else:
                missing_obs, missing_actions = self._build_next_batch_cached(
                    missing
                )
            target_q = self._target_forward(missing_obs, missing_actions)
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
                    old_slots = self._target_cache.size(0)
                    new_slots = max(
                        new_slots, old_slots + max(1024, old_slots // 4)
                    )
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
                sequence["_dtqn_target_version"] = self.target_version
        return self._target_cache

    def target_next_q_selected(
        self,
        sequences: list[dict],
        next_actions_argmax: T.Tensor,
        max_len: int,
        action_count: int,
        device: T.device,
        slots: T.Tensor | None = None,
    ) -> T.Tensor:
        cache = self.fill_target_cache(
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

    def target_next_q(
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
                sequence.get("target_version") != self.target_version
                or sequence.get("target_q") is None
            ):
                sequence_id = id(sequence)
                if sequence_id not in missing_ids:
                    missing_ids.add(sequence_id)
                    missing.append(sequence)
        if missing:
            missing_obs, missing_actions = self._build_next_batch_cached(missing)
            target_q = self._target_forward(missing_obs, missing_actions)
            for row, sequence in enumerate(missing):
                sequence["target_q"] = target_q[row, : sequence["length"]].detach()
                sequence["target_version"] = self.target_version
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
            future_obs = sequence.get("future_observations")
            if future_obs is not None and len(future_obs):
                future_actions = sequence.get("future_actions")
                tail_start = max(0, length - shift)
                for position in range(tail_start, length):
                    future_index = position + shift - length
                    if future_index < len(future_obs):
                        next_observations_np[row, position] = future_obs[
                            future_index
                        ]
                        if future_actions is not None:
                            next_actions_np[
                                row, position, 0
                            ] = future_actions[future_index]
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
            else:
                if length > shift:
                    mask_np[row, : length - shift] = sequence["legal_mask"][
                        shift:
                    ]
                future_legal = sequence.get("future_legal_mask")
                if future_legal is not None and len(future_legal):
                    tail_start = max(0, length - shift)
                    for position in range(tail_start, length):
                        future_index = position + shift - length
                        if future_index < len(future_legal):
                            mask_np[row, position] = future_legal[
                                future_index
                            ]
        return T.as_tensor(mask_np, device=device)

    def _build_batch(
        self,
        sequences: list[list],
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
        sequences: list[list],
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
        sequences: list[list],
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
