from collections.abc import Iterator

import numpy as np
from .transition import Transition
from .state import State

class Episode:
    def __init__(self,episode_number:int,seed:int,):
        self.transition_history :list[Transition] = []
        self.state_history:list[State]=[]
        self.episode_id = episode_number
        self.seed = seed
        self.terminal_outcomes: dict[int, str] = {}
        self._finalized: bool = False

    def add_new_state(self,state: np.ndarray,
                    action: int,
                    legal_actions: list[int],
                    actor: int,
                    off_turn: bool,
                    reward: float,
                    terminated: bool,
                    truncated: bool,
                    move_number: int):
        if self._finalized:
            raise RuntimeError(f"Episode {self.episode_id} is finalized; no further steps allowed")
        if any(value is None for value in (
            state, action, legal_actions, actor, off_turn,
            reward, terminated, truncated, move_number,
        )):
            raise ValueError("Step has Null Values")
        if actor not in (1, 2):
            raise ValueError(f"Unknown actor {actor!r}; expected 1 or 2")
        if action not in legal_actions:
            raise ValueError(f"Action {action} is not in legal actions")
        if self.state_history and move_number <= self.state_history[-1].move_number:
            raise ValueError("move_number must be strictly increasing")
        self.state_history.append(
            State(
                state=state,
                action=action,
                legal_actions=legal_actions,
                reward=reward,
                done=terminated or truncated,
                terminated=terminated,
                truncated=truncated,
                player_number=actor,
                off_turn=off_turn,
                move_number=move_number,
            )
        )
    def finalize_episode(self,player_one_outcome:str,player_two_outcome:str,terminal_win,terminal_draw,gamma):
        # hier wird überprüft ob gewonnen verloren oder draw ist mit strings "done","terminated","truncated"
        # dann terminal_win oder terminal_draw oder -terminal_win
        # setz die Terminal rewards für Spieler 1 und Spieler 2 und fülle auf mit einem offturn mit  dem negativen reward des verlusstes.
        if self._finalized:
            raise RuntimeError(f"Episode {self.episode_id} is already finalized")
        if not self.state_history:
            raise ValueError(f"Episode {self.episode_id} has no states")
        terminal_rewards = self._terminal_rewards(
            player_one_outcome, player_two_outcome, terminal_win, terminal_draw
        )
        last_player = self.state_history[-1].player_number
        other_player = 2 if last_player == 1 else 1
        self._add_terminal_reward_to_last_state(last_player, terminal_rewards[last_player])
        if len(self.state_history) % 2 != 0:
            self._append_off_turn_terminal_state(other_player, terminal_rewards[other_player])
        else:
            self._add_terminal_reward_to_last_state(other_player, terminal_rewards[other_player])
        self.compute_all_transitions(gamma)
        self.terminal_outcomes = {
            1: player_one_outcome,
            2: player_two_outcome,
        }
        self._finalized = True
    def get_all_transitions(self)->list[Transition]:
        return self.transition_history
    def get_next_player_transition(self,player_number:int)-> Iterator[Transition]:
        # Gedacht für den DQImplementiere jetzt get_all_transitions und get_next_player_transitionN-Agenten welcher einzelne transitions verarbeitet.
        if player_number not in (1, 2):
            raise ValueError(f"Unknown player_number {player_number!r}; expected 1 or 2")
        return (transition for transition in self.transition_history if transition.player_number == player_number)

    def compute_all_transitions(self,gamma):
        self.transition_history = []
        for index, current in enumerate(self.state_history):
            next_state = None
            next_legal = None
            discount = 0.0
            next_found = False
            if not current.done:
                for next_index in range(index + 1, len(self.state_history)):
                    candidate = self.state_history[next_index]
                    if candidate.player_number == current.player_number:
                        next_state = candidate.state
                        next_legal = candidate.legal_actions
                        discount = gamma ** (candidate.move_number - current.move_number)
                        next_found = True
                        break
            done = current.done or not next_found
            terminated = current.terminated
            truncated = current.truncated
            if done and not (terminated or truncated) and self.state_history:
                last_state = self.state_history[-1]
                terminated = last_state.terminated
                truncated = last_state.truncated
            self.transition_history.append(
                Transition(
                    state=current.state,
                    action=current.action,
                    legal_actions=current.legal_actions,
                    next_player_state=next_state,
                    next_legal_player_actions=next_legal,
                    reward=current.reward,
                    discount=discount,
                    done=done,
                    terminated=terminated,
                    truncated=truncated,
                    player_number=current.player_number,
                    off_turn=current.off_turn,
                )
            )

                    # ---------- Hilfsmethoden ----------



    def _terminal_rewards(self, player_one_outcome: str, player_two_outcome: str, terminal_win, terminal_draw) -> dict[int, float]:
        valid_outcomes = {"win", "loss", "draw"}
        if player_one_outcome not in valid_outcomes or player_two_outcome not in valid_outcomes:
            raise ValueError("Unknown terminal outcome")
        if not (
            (player_one_outcome == "win" and player_two_outcome == "loss")
            or (player_one_outcome == "loss" and player_two_outcome == "win")
            or (player_one_outcome == "draw" and player_two_outcome == "draw")
        ):
            raise ValueError("Inconsistent terminal outcomes")
        terminal_win = float(terminal_win)
        terminal_draw = float(terminal_draw)
        rewards = {
            "win": terminal_win,
            "loss": -terminal_win,
            "draw": terminal_draw,
        }
        return {
            1: rewards[player_one_outcome],
            2: rewards[player_two_outcome],
        }

    def _add_terminal_reward_to_last_state(self, player_number: int, reward: float) -> None:
        for index in range(len(self.state_history) - 1, -1, -1):
            current = self.state_history[index]
            if current.player_number == player_number:
                self.state_history[index] = current._replace(
                    reward=current.reward + reward,
                    done=True,
                )
                return
        raise ValueError(f"No state for player {player_number} in episode {self.episode_id}")

    def _append_off_turn_terminal_state(self, player_number: int, reward: float) -> None:
        off_turn_krips_action = 182
        off_turn_skip_action = 183
        off_turn_legal_actions = [off_turn_krips_action, off_turn_skip_action]
        last_state = self.state_history[-1]
        self.state_history.append(
            State(
                state=last_state.state,
                action=off_turn_skip_action,
                legal_actions=list(off_turn_legal_actions),
                reward=reward,
                done=True,
                terminated=last_state.terminated,
                truncated=last_state.truncated,
                player_number=player_number,
                off_turn=True,
                move_number=last_state.move_number + 1,
            )
        )