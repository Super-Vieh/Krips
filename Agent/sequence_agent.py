from typing import Protocol, runtime_checkable

import torch as T


@runtime_checkable
class SequenceAgent(Protocol):
    def prepare_sequence(
        self, sequence, cache: bool = True, future=None
    ) -> dict:
        ...

    def reserve_caches(self, capacity: int, max_len: int) -> None:
        ...

    def reset_sequence_cache(self) -> None:
        ...

    def init_selection_cache(self, capacity: int) -> None:
        ...

    def launch_action_ring(
        self,
        indices: list[int],
        observations,
        legal_actions_per_sample: list[list[int]],
        epsilon: float,
    ):
        ...

    def finish_action_ring(self, handle) -> list[int]:
        ...

    def select_action_ring(
        self,
        indices: list[int],
        observations,
        legal_actions_per_sample: list[list[int]],
        epsilon: float,
    ) -> list[int]:
        ...

    def flush_finite_checks(self) -> None:
        ...

    def compute_loss(self, batch) -> T.Tensor:
        ...

    def update_network(self, loss: T.Tensor) -> None:
        ...

    def sync_target(self) -> None:
        ...

    def save(self, path: str) -> None:
        ...

    @property
    def sequence_slot_count(self) -> int:
        ...
