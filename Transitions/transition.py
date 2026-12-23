from typing import NamedTuple

import numpy as np


class Transition(NamedTuple):
    state: np.ndarray
    action: int
    legal_actions: list[int]
    next_player_state: np.ndarray | None # Next move done by the player
    next_legal_player_actions: list[int] | None # Corresponding legal actions
    reward: float
    discount: float
    done: bool
    terminated:bool
    truncated:bool
    player_number: int
    off_turn: bool
    aux_card_belief: tuple | None = None
    teacher_action: int | None = None
