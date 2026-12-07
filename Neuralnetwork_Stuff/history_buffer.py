import random

from Neuralnetwork_Stuff import Episode
class HistoryBuffer:

    def __init__(self):
        self.history : list[Episode] = []


    def add_new_episode(self,episode: Episode):
        self.history.append(episode)

    def trim(self,max_episodes:int)->None:
        if max_episodes is not None and len(self.history) > max_episodes:
            self.history = self.history[-max_episodes:]

    def get_episodes_by_id(self,episode_id:int)->list[Episode]:
        episodes = []
        for episode in self.history:
            if episode.episode_id == episode_id:
                episodes.append(episode)
        if episodes:return episodes

        raise ValueError(f"Episode with id {episode_id} not found in history buffer")

    def sample_random_transitions_from_buffer(self,amount:int,gamma:float,player_number:int | None = 1)->list[tuple]:
        episodes: list[Episode] = [
            episode for episode in self.history
            if player_number is None or episode.player_number == player_number
        ]
        lengths: list[int] = [episode.get_episode_length() for episode in episodes]
        total: int = sum(lengths)
        if total == 0:
            return []
        cumulative: list[int] = []
        running: int = 0
        for length in lengths:
            running += length
            cumulative.append(running)
        positions = random.sample(range(total), min(amount, total))
        transitions: list[tuple] = []
        for position in positions:
            episode_index: int = 0
            while cumulative[episode_index] <= position:
                episode_index += 1
            offset: int = position - (cumulative[episode_index - 1] if episode_index else 0)
            transitions.append(episodes[episode_index].prepare_transition(offset, gamma))
        return transitions



