from __future__ import annotations

from collections.abc import Iterator

from Transitions.episode import Episode


class HistoryBuffer:

    def __init__(self, max_episodes: int | None = None) -> None:
        self._episodes: dict[int, Episode] = {}
        self.max_episodes: int | None = max_episodes

    # ---------- Schreiben ----------

    def save_episode(self, episode: Episode) -> None:
        self._episodes[episode.episode_id] = episode

    def clear(self) -> None:
        self._episodes.clear()

    # ---------- Lesen ----------

    @property
    def history(self) -> list[Episode]:
        return list(self._episodes.values())

    def all(self) -> list[Episode]:
        return self.history

    def episodes(self) -> Iterator[Episode]:
        return iter(self._episodes.values())

    def by_id(self, episode_id: int) -> Episode | None:
        return self._episodes.get(episode_id)

    def get_episode_by_id(self, episode_id: int) -> Episode | None:
        return self.by_id(episode_id)

    def next_episode_id(self) -> int:
        if not self._episodes:
            return 1
        return max(self._episodes) + 1

    def game_count(self) -> int:
        return len(self._episodes)

    def __len__(self) -> int:
        return len(self._episodes)

    def __iter__(self) -> Iterator[Episode]:
        return iter(self._episodes.values())

    def __contains__(self, episode_id: int) -> bool:
        return episode_id in self._episodes

    # ---------- Retention ----------

    def trim(self, max_episodes: int | None = None) -> None:
        if max_episodes is not None:
            self.max_episodes = max_episodes
        if self.max_episodes is None:
            return
        while len(self._episodes) > self.max_episodes:
            oldest_episode_id = next(iter(self._episodes))
            del self._episodes[oldest_episode_id]
