from typing import NamedTuple

import numpy as np


class State(NamedTuple):
    state: np.ndarray
    action: int
    legal_actions: list[int]
    reward: float
    done: bool
    terminated: bool
    truncated: bool
    player_number: int
    off_turn: bool
    move_number: int
    aux_card_belief: tuple | None = None
    teacher_action: int | None = None
