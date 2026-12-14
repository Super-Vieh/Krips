from __future__ import annotations

import random
from collections.abc import Iterator

import numpy as np

from Klassen import Game

from Transitions.episode import Episode
from Transitions.transition import Transition
from .history_buffer import HistoryBuffer
from Neuralnetwork_Stuff.reward_engine import RewardEngine


class EpisodeService:

    def __init__(self, history_buffer: HistoryBuffer | None = None) -> None:
        self.history_buffer: HistoryBuffer = (
            history_buffer if history_buffer is not None else HistoryBuffer()
        )

    # ---------- Episode-Lifecycle ----------

    def add_new_state(
        self,
        episode: Episode,
        state: np.ndarray,
        action: int,
        legal_actions: list[int],
        actor: int,
        off_turn: bool,
        reward: float,
        terminated: bool,
        truncated: bool,
        move_number: int,
    ) -> None:
        episode.add_new_state(
            state,
            action,
            legal_actions,
            actor,
            off_turn,
            reward,
            terminated,
            truncated,
            move_number,
        )

    def finalize_episode(
        self,
        episode: Episode,
        game: Game,
        reward_config: dict,
        gamma: float,
    ) -> None:
        episode.finalize_episode(
            RewardEngine.terminal_outcome(game, 1),
            RewardEngine.terminal_outcome(game, 2),
            reward_config["terminal_win"],
            reward_config["terminal_draw"],
            gamma,
        )

    def get_player_transitions(self, player_number: int) -> list[Transition]:
        if player_number not in (1, 2):
            raise ValueError(f"Unknown player_number {player_number!r}; expected 1 or 2")
        transitions: list[Transition] = []
        for episode in self.history_buffer.history:
            transitions.extend(episode.get_next_player_transition(player_number))
        return transitions

    def get_all_transitions(self) -> list[Transition]:
        transitions: list[Transition] = []
        for episode in self.history_buffer.history:
            transitions.extend(episode.get_all_transitions())
        return transitions

    # ---------- Buffer-Zugriffe ----------

    @property
    def history(self) -> list[Episode]:
        return self.history_buffer.history

    def next_episode_id(self) -> int:
        return self.history_buffer.next_episode_id()

    def save_episode(self, episode: Episode) -> None:
        self.history_buffer.save_episode(episode)

    def trim(self, max_episodes: int | None = None) -> None:
        self.history_buffer.trim(max_episodes)

    def get_next_episodes(self) -> Iterator[Episode]:
        return self.history_buffer.episodes()

    def get_episode_by_id(self, episode_id: int) -> Episode | None:
        return self.history_buffer.get_episode_by_id(episode_id)

    def get_random_transitions(
        self,
        amount: int,
        player_number: int = 1,
    ) -> list[Transition]:
        if amount <= 0:
            return []
        transitions = self.get_player_transitions(player_number)
        if not transitions:
            return []
        return random.sample(transitions, min(amount, len(transitions)))
