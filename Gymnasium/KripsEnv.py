
import os
import sys

import gymnasium
import numpy as np
from gymnasium import spaces

from Klassen import DestinationType, Game, Move, OriginType
from Klassen.game_factory import GameFactory
from Neuralnetwork_Stuff import GameEngineEncoder, RewardEngine, Recorder
from Gymnasium import ActionMoveConverter


class KripsEnv(gymnasium.Env):

    def __init__(
        self,
        reward_config: dict,
        action_count: int = 184,
        observation_size: int = 1176,
        max_episode_steps: int | None = None,
    ):
        super().__init__()
        self.game: Game | None = None
        self.game_seed: int | None = None
        self.recorder: Recorder | None = None
        self.action_move_converter: ActionMoveConverter = ActionMoveConverter()
        self.reward_config: dict = reward_config
        self.max_episode_steps: int | None = max_episode_steps
        self.action_space: spaces.Discrete = spaces.Discrete(action_count)
        self.observation_space: spaces.MultiBinary = spaces.MultiBinary(observation_size)
        if action_count != self.action_move_converter.action_count:
            raise ValueError(
                f"action_count {action_count} passt nicht zum ActionMoveConverter "
                f"({self.action_move_converter.action_count})"
            )


    def reset(self, seed: int|None = None):
        super().reset(seed=seed)
        if seed is None:
            seed = int(self.np_random.integers(0, 2 ** 32 - 1))
        self.game_seed = seed
        factory = GameFactory()
        self.game = factory.set_up_game(seed)

        self.move_history = []
        observation = self._observe()
        self.recorder = Recorder(self.game, observation)
        return observation, self._info(False)

    def step(self, action: int, off_turn: bool):
        if self.game is None or not self.game.is_running:
            raise RuntimeError("step() called on a finished or uninitialized game")
        groups = None
        if off_turn:
            legal_moves = self.game.rules.get_legal_moves_when_not_playing()
        else:
            groups = self.game.rules._get_groups()
            legal_moves = list(groups[4])
        move = self.action_move_converter.convert_action_to_move(action)
        if move in legal_moves:
            if off_turn:
                self.game.play_move_off_turn(move)
            else:
                self.game.play_move(move, groups)
            self.move_history.append(move)
        observation = self._observe()
        self.recorder.add_state(observation)
        reward = self._reward()
        #print(reward)
        terminated = self._terminated()
        truncated = self._truncated()
        if off_turn:
            if move.origin_type is OriginType.KRIPS and move.origin_value == 1:
                groups_after = self.game.rules._legal_cache
            else:
                groups_after = self.game.rules._get_groups()
        else:
            groups_after = self.game.rules._legal_cache
        info = self._info(not off_turn, groups_after)


        return (observation,reward,terminated,truncated,info)

    def _observe(self) -> np.ndarray:
        return GameEngineEncoder.encode_states(self.game)

    def _reward(self):
        return RewardEngine.reward(self.game, self.recorder, self.reward_config)

    def _terminated(self):
        return not self.game.is_running
    def _truncated(self):
        if self.max_episode_steps is None:
            return False
        return len(self.move_history) >= self.max_episode_steps
    def _info(self,off_turn:bool, groups=None)-> dict:
        player_number = None
        if self.game and self.game.current_player:
            player_number = self.game.current_player.player_number

        if self.game is None or not self.game.is_running:
            legal_actions = []
        elif off_turn:
            legal_actions = list(self.action_move_converter.krips_actions)
        else:
            if groups is None:
                groups = self.game.rules._get_groups()
            legal_actions = self.action_move_converter.convert_groups_to_actions(groups)
        information :dict ={
            "legal_actions":legal_actions,
            "player_number":player_number
        }
        return information
    def legal_moves(self, off_turn: bool )->list[Move]:
        if self.game is None or not self.game.is_running:
            return []
        if  off_turn:
            return self.game.rules.get_legal_moves_when_not_playing()
        if not off_turn:
            return self.game.rules.get_all_legal_moves()


    def render(self):
        if self.game_seed is None:
            return None
        ui_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "UI")
        if ui_dir not in sys.path:
            sys.path.insert(0, ui_dir)
        from ui_game_replay import play_replay

        start_game = GameFactory().set_up_game(self.game_seed)
        return play_replay(start_game, list(self.move_history), seed=self.game_seed)
    def save(self):
        pass

    def close(self):
        self.game = None
        self.recorder = None
        self.previous_state = None
        self.before_previous_state = None
        self.oponnent_agent = None
