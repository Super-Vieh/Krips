import numpy as np

from Transitions import Transition


class SequencePreparer:
    def __init__(self, nn, history: int, n_steps: int, gamma: float) -> None:
        self.nn = nn
        self.history = history
        self.n_steps = n_steps
        self.gamma = gamma
        self._raw_sequence_cache: dict[int, tuple] = {}

    def clear_cache(self) -> None:
        self._raw_sequence_cache = {}

    def prepare_batch(self, batch: list[list[Transition]]) -> list[dict]:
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
        return prepared

    def prepare_sequence(
        self,
        sequence: list[Transition] | dict,
        cache: bool = True,
        future: list[Transition] | None = None,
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
        teacher_actions = np.full(length, -1, dtype=np.int64)
        for row, transition in enumerate(sequence):
            if transition.legal_actions:
                legal_mask[row, transition.legal_actions] = True
            teacher_action = getattr(transition, "teacher_action", None)
            if teacher_action is not None:
                teacher_actions[row] = int(teacher_action)

        next_observations = None
        next_legal_mask = None
        future_observations = None
        future_actions = None
        future_legal_mask = None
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
            future_transitions = (
                list(future) if future is not None else []
            )
            if future_transitions:
                future_transitions = future_transitions[: self.n_steps]
            future_observations = None
            future_actions = None
            future_legal_mask = None
            if future_transitions:
                future_observations = np.asarray(
                    [transition.state for transition in future_transitions],
                    dtype=np_dtype,
                )
                future_actions = np.asarray(
                    [
                        int(transition.action)
                        for transition in future_transitions
                    ],
                    dtype=np.int64,
                )
                future_legal_mask = np.zeros(
                    (len(future_transitions), action_count), dtype=bool
                )
                for row, transition in enumerate(future_transitions):
                    if transition.legal_actions:
                        future_legal_mask[
                            row, transition.legal_actions
                        ] = True
            extended_rewards = [
                float(value) for value in rewards
            ] + [float(transition.reward) for transition in future_transitions]
            extended_terminal = list(base_terminal) + [
                bool(
                    transition.done
                    or transition.next_player_state is None
                )
                for transition in future_transitions
            ]
            full_length = length + len(future_transitions)
            rewards_final = np.zeros(length, dtype=np.float32)
            terminal = np.ones(length, dtype=bool)
            valid = np.zeros(length, dtype=bool)
            gamma = self.gamma
            n_steps = self.n_steps
            for index in range(length):
                if extended_terminal[index]:
                    rewards_final[index] = extended_rewards[index]
                    terminal[index] = True
                    valid[index] = True
                    continue
                horizon_end = min(full_length, index + n_steps)
                stop = -1
                for probe in range(index, horizon_end):
                    if extended_terminal[probe]:
                        stop = probe
                        break
                if stop >= 0:
                    total = 0.0
                    factor = 1.0
                    for step in range(index, stop + 1):
                        total += factor * extended_rewards[step]
                        factor *= gamma
                    rewards_final[index] = total
                    terminal[index] = True
                    valid[index] = True
                elif index + n_steps < full_length:
                    total = 0.0
                    factor = 1.0
                    for step in range(index, index + n_steps):
                        total += factor * extended_rewards[step]
                        factor *= gamma
                    rewards_final[index] = total
                    terminal[index] = False
                    valid[index] = True
                else:
                    rewards_final[index] = 0.0
                    terminal[index] = True
                    valid[index] = False

        card_slots = None
        card_unseen = None
        beliefs = [getattr(transition, "aux_card_belief", None) for transition in sequence]
        if any(belief is not None for belief in beliefs):
            slot_width = max(
                len(belief[0]) for belief in beliefs if belief is not None
            )
            card_slots = np.full((length, slot_width), -2, dtype=np.int8)
            card_unseen = np.zeros((length, 52), dtype=np.int8)
            for row, belief in enumerate(beliefs):
                if belief is None:
                    continue
                slots_row, unseen_row = belief
                width = min(len(slots_row), slot_width)
                card_slots[row, :width] = slots_row[:width]
                unseen_width = min(len(unseen_row), 52)
                card_unseen[row, :unseen_width] = unseen_row[:unseen_width]
        prepared = {
            "length": length,
            "observations": observations,
            "actions": actions,
            "rewards": rewards_final,
            "terminal": terminal,
            "valid": valid,
            "step_rewards": rewards,
            "step_terminal": base_terminal,
            "legal_mask": legal_mask,
            "teacher_actions": teacher_actions,
            "next_observations": next_observations,
            "next_legal_mask": next_legal_mask,
            "future_observations": future_observations,
            "future_actions": future_actions,
            "future_legal_mask": future_legal_mask,
            "history_len": self.nn.history_len,
            "history": self.history,
            "n_steps": self.n_steps,
            "gamma": self.gamma,
            "transitions": sequence,
            "aux_card_slots": card_slots,
            "aux_card_unseen": card_unseen,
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
