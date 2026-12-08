
import numpy as np


class Episode:
    player_number: int
    episode_id: int
    seed: int


    def __init__(self,player_number:int,episode_number:int,seed:int):
        self.player_number:int = player_number
        self.episode_id = episode_number
        self.move_numbers: list[int] = []
        self.seed = seed
        self.states: list[np.ndarray] = []
        self.actions: list[np.ndarray] = []
        self.legal_actions: list[np.ndarray] = []
        self.off_turn: list[np.ndarray] = []
        self.terminated: list[np.ndarray] = []
        self.rewards: list[float] = []
        self.terminal_reward: float = 0.0
        self.terminal_outcome: str | None = None

    def add_new_step(self,state:np.ndarray,action:np.ndarray,legal_action:np.ndarray,off_turn:np.ndarray,terminated:np.ndarray,reward:float,move_number:int):
        if any(v is None for v in (state,action,legal_action,off_turn,terminated,reward,move_number)):
            raise ValueError("Step has Null Values")
        self.states.append(state)
        self.actions.append(action)
        self.legal_actions.append(legal_action)
        self.off_turn.append(off_turn)
        self.terminated.append(terminated)
        self.rewards.append(reward)
        self.move_numbers.append(move_number)

    def get_episode_length(self)->int:
        return len(self.states)
    def get_history_to_index(self,index:int)->tuple:
        if not 0 <= index < len(self.states):
            raise ValueError(f"index {index} out of range 0..{len(self.states) - 1}")
        values:tuple = (self.states[0:index + 1],
                    self.actions[0:index + 1],
                    self.legal_actions[0:index + 1],
                    self.off_turn[0:index + 1],
                    self.terminated[0:index + 1],
                    self.rewards[0:index + 1])

        return values

    def prepare_transition(self,index:int,gamma:float)->tuple:
        n: int = self.get_episode_length()
        done: bool = self.terminated[index] or index + 1 == n
        if done:
            next_state = None
            next_legal = None
            discount: float = 0.0
        else:
            next_state = self.states[index + 1]
            next_legal = self.legal_actions[index + 1]
            discount = gamma ** (self.move_numbers[index + 1] - self.move_numbers[index])
        return (self.states[index],
                self.actions[index],
                self.legal_actions[index],
                next_state,
                next_legal,
                self.rewards[index],
                discount,
                done)

    def prepare_transitions(self,gamma:float)->list[tuple]:
        return [self.prepare_transition(index, gamma) for index in range(self.get_episode_length())]
    def add_terminal_reward(self,reward:float):
        self.terminal_reward = reward
        if self.rewards:
            self.rewards[-1] += reward

    def get_total_rewards(self) -> float:
        return sum(self.rewards)