from __future__ import annotations

from collections.abc import Iterator

from Transitions.episode import Episode


class HistoryBuffer:

    def __init__(self, max_episodes: int | None = None) -> None:
        self._episodes: dict[tuple[int, int], Episode] = {}
        self.max_episodes: int | None = max_episodes

    # ---------- Schreiben ----------

    def save_episode(self, episode: Episode) -> None:
        key = (episode.episode_id, episode.player_number)
        self._episodes[key] = episode

    def save_pair(self, episode_player1: Episode, episode_player2: Episode) -> None:
        self._validate_pair(episode_player1, episode_player2)
        self.save_episode(episode_player1)
        self.save_episode(episode_player2)

    def clear(self) -> None:
        self._episodes.clear()

    # ---------- Lesen ----------

    @property
    def history(self) -> list[Episode]:
        return list(self._episodes.values())

    def all(self) -> list[Episode]:
        return self.history

    def by_player(self, player_number: int | None = None) -> list[Episode]:
        return [
            episode for episode in self._episodes.values()
            if player_number is None or episode.player_number == player_number
        ]

    def by_id(self, episode_id: int) -> list[Episode]:
        return [
            episode for episode in self._episodes.values()
            if episode.episode_id == episode_id
        ]

    def get_episodes_by_id(self, episode_id: int) -> list[Episode]:
        return self.by_id(episode_id)

    def pairs(self) -> Iterator[tuple[Episode, Episode]]:
        by_id: dict[int, dict[int, Episode]] = {}
        for episode in self._episodes.values():
            by_id.setdefault(episode.episode_id, {})[episode.player_number] = episode
        for episode_id in sorted(by_id):
            pair = by_id[episode_id]
            if 1 in pair and 2 in pair:
                yield pair[1], pair[2]

    def next_episode_id(self) -> int:
        if not self._episodes:
            return 1
        return max(key[0] for key in self._episodes) + 1

    def game_count(self) -> int:
        return len({key[0] for key in self._episodes})

    def __len__(self) -> int:
        return len(self._episodes)

    def __iter__(self) -> Iterator[Episode]:
        return iter(self._episodes.values())

    def __contains__(self, key: tuple[int, int]) -> bool:
        return key in self._episodes

    # ---------- Retention ----------

    def trim(self, max_episodes: int | None = None) -> None:
        if max_episodes is not None:
            self.max_episodes = max_episodes
        if self.max_episodes is None:
            return
        while len(self._episodes) > self.max_episodes:
            oldest_episode_id = next(iter(self._episodes.values())).episode_id
            self._episodes = {
                key: episode
                for key, episode in self._episodes.items()
                if key[0] != oldest_episode_id
            }

    @staticmethod
    def _validate_pair(episode_player1: Episode, episode_player2: Episode) -> None:
        if episode_player1.episode_id != episode_player2.episode_id:
            raise ValueError("Episodes must belong to the same game")
        if episode_player1.player_number == episode_player2.player_number:
            raise ValueError("Both episodes have the same player number")
