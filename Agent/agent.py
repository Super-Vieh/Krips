from abc import ABC, abstractmethod

import numpy as np
import torch as T


class Agent(ABC):

    @abstractmethod
    def select_action(self, batch, epsilon: float) -> list[int]:
        ...

    @abstractmethod
    def compute_loss(self, batch) -> T.Tensor:
        ...

    @abstractmethod
    def update_network(self, loss: T.Tensor) -> None:
        ...

    @abstractmethod
    def train_one_turn(self, batch) -> float:
        ...

    @abstractmethod
    def sync_target(self) -> None:
        ...

    @abstractmethod
    def mask_actions(self, q_values: T.Tensor, legal_actions_per_sample: list[list[int]]) -> T.Tensor:
        ...

    @abstractmethod
    def save(self, path: str) -> None:
        ...

    @abstractmethod
    def load(self, path: str) -> None:
        ...
