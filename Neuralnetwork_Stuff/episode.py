
import numpy as np


class Episode:
    VALID_TERMINAL_OUTCOMES: frozenset[str] = frozenset({"win", "loss", "draw", "truncated"})

    player_number: int
    episode_id: int
    seed: int

    def __init__(self, player_number: int, episode_number: int, seed: int):
        self.player_number: int = player_number
        self.episode_id = episode_number
        self.move_numbers: list[int] = []
        self.seed = seed
        self.states: list[np.ndarray] = []
        self.actions: list[int] = []
        self.legal_actions: list[list[int]] = []
        self.off_turn: list[bool] = []
        self.terminated: list[bool] = []
        self.rewards: list[float] = []
        self.terminal_reward: float = 0.0
        self.terminal_outcome: str | None = None
        self._finalized: bool = False

    @property
    def is_finalized(self) -> bool:
        return self._finalized

    def add_new_step(
        self,
        state: np.ndarray,
        action: int,
        legal_action: list[int],
        off_turn: bool,
        terminated: bool,
        reward: float,
        move_number: int,
    ) -> None:
        if self._finalized:
            raise RuntimeError(f"Episode {self.episode_id} is finalized; no further steps allowed")
        if any(v is None for v in (state, action, legal_action, off_turn, terminated, reward, move_number)):
            raise ValueError("Step has Null Values")
        self.states.append(state)
        self.actions.append(action)
        self.legal_actions.append(legal_action)
        self.off_turn.append(off_turn)
        self.terminated.append(terminated)
        self.rewards.append(reward)
        self.move_numbers.append(move_number)
        self._check_parallel_lengths()

    def get_episode_length(self) -> int:
        return len(self.states)

    def get_history_to_index(self, index: int) -> tuple:
        if not 0 <= index < len(self.states):
            raise ValueError(f"index {index} out of range 0..{len(self.states) - 1}")
        return (
            self.states[0:index + 1],
            self.actions[0:index + 1],
            self.legal_actions[0:index + 1],
            self.off_turn[0:index + 1],
            self.terminated[0:index + 1],
            self.rewards[0:index + 1],
        )

    def prepare_transition(self, index: int, gamma: float) -> tuple:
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
        reward: float = self.rewards[index]
        if index + 1 == n:
            reward += self.terminal_reward
        return (
            self.states[index],
            self.actions[index],
            self.legal_actions[index],
            next_state,
            next_legal,
            reward,
            discount,
            done,
        )

    def prepare_transitions(self, gamma: float) -> list[tuple]:
        return [self.prepare_transition(index, gamma) for index in range(self.get_episode_length())]

    def finalize(self, terminal_reward: float, terminal_outcome: str) -> None:
        """Setzt Terminal-Reward und -Outcome genau einmal.

        Der Terminal-Reward bleibt ein separates Feld und wird von
        ``prepare_transition``/``get_total_rewards`` genau einmal berücksichtigt.
        """
        if self._finalized:
            raise RuntimeError(f"Episode {self.episode_id} is already finalized")
        if terminal_outcome not in self.VALID_TERMINAL_OUTCOMES:
            raise ValueError(
                f"Unknown terminal outcome {terminal_outcome!r}; "
                f"expected one of {sorted(self.VALID_TERMINAL_OUTCOMES)}"
            )
        self._check_parallel_lengths()
        self.terminal_reward = float(terminal_reward)
        self.terminal_outcome = terminal_outcome
        self._finalized = True

    def _check_parallel_lengths(self) -> None:
        lengths: dict[str, int] = {
            "states": len(self.states),
            "actions": len(self.actions),
            "legal_actions": len(self.legal_actions),
            "off_turn": len(self.off_turn),
            "terminated": len(self.terminated),
            "rewards": len(self.rewards),
            "move_numbers": len(self.move_numbers),
        }
        if len(set(lengths.values())) != 1:
            raise RuntimeError(f"Episode {self.episode_id} has inconsistent step storage: {lengths}")

    def get_total_rewards(self) -> float:
        return sum(self.rewards) + self.terminal_reward
