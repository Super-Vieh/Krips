from __future__ import annotations

import bisect
import random
from collections.abc import Iterator

import numpy as np

from Klassen import Game

from Transitions.episode import Episode
from .history_buffer import HistoryBuffer
from Neuralnetwork_Stuff.reward_engine import RewardEngine


class EpisodeService:

    def __init__(self, history_buffer: HistoryBuffer | None = None) -> None:
        self.history_buffer: HistoryBuffer = (
            history_buffer if history_buffer is not None else HistoryBuffer()
        )

    # ---------- Episode-Lifecycle ----------

    def add_new_step(
        self,
        episode: Episode,
        state: np.ndarray,
        action: int,
        legal_action: list[int],
        off_turn: bool,
        terminated: bool,
        reward: float,
        move_number: int,
    ) -> None:
        episode.add_new_step(
            state, action, legal_action, off_turn, terminated, reward, move_number
        )

    def finalize_pair(
        self,
        episode_player1: Episode,
        episode_player2: Episode,
        game: Game,
        reward_config: dict | None = None,
    ) -> None:
        """Berechnet Terminal-Reward und -Outcome beider Spieler und finalisiert sie."""
        for episode, player_number in ((episode_player1, 1), (episode_player2, 2)):
            episode.finalize(
                RewardEngine.terminal_reward(game, player_number, reward_config),
                RewardEngine.terminal_outcome(game, player_number),
            )

    def prepare_transitions(self, episode: Episode, gamma: float) -> list[tuple]:
        return episode.prepare_transitions(gamma)

    # ---------- Buffer-Zugriffe ----------

    @property
    def history(self) -> list[Episode]:
        return self.history_buffer.history

    def next_episode_id(self) -> int:
        return self.history_buffer.next_episode_id()

    def save_episode(self, episode: Episode) -> None:
        self.history_buffer.save_episode(episode)

    def save_pair(self, episode_player1: Episode, episode_player2: Episode) -> None:
        self.history_buffer.save_pair(episode_player1, episode_player2)

    def trim(self, max_episodes: int | None = None) -> None:
        self.history_buffer.trim(max_episodes)

    def get_next_episodes(self) -> Iterator[tuple[Episode, Episode]]:
        return self.history_buffer.pairs()

    def get_episodes_by_id(self, episode_id: int) -> list[Episode]:
        return self.history_buffer.get_episodes_by_id(episode_id)

    def get_random_transitions(
        self,
        amount: int,
        gamma: float,
        player_number: int | None = 1,
    ) -> list[tuple]:
        episodes: list[Episode] = self.history_buffer.by_player(player_number)
        lengths: list[int] = [episode.get_episode_length() for episode in episodes]
        total: int = sum(lengths)
        if total == 0:
            return []

        cumulative: list[int] = []
        running: int = 0
        for length in lengths:
            running += length
            cumulative.append(running)

        transitions: list[tuple] = []
        for position in random.sample(range(total), min(amount, total)):
            episode_index: int = bisect.bisect_right(cumulative, position)
            offset: int = position - (cumulative[episode_index - 1] if episode_index else 0)
            transitions.append(episodes[episode_index].prepare_transition(offset, gamma))
        return transitions
