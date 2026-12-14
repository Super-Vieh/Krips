import os
import random
import shutil

from Klassen import Game
from Agent.agent_dqn import AgentDQN
from Agent.agent_double_dqn import AgentDoubleDQN
from Network.normal_q_learning import QNetwork
from Neuralnetwork_Stuff import TensorMetricBoard
from Gymnasium import KripsEnv,RandomBot

from Transitions.episode import Episode
from Transitions.transition import Transition
from Transitions.episode_service import EpisodeService
from Transitions.history_buffer import HistoryBuffer
from Neuralnetwork_Stuff.configs import CONFIG


class AgentTrainer:
    def __init__(self, configs: dict = CONFIG, history_buffer: HistoryBuffer | None = None):
        self.game: Game = None
        self.current_playing_agent: AgentDQN = None
        self.tensorboard: TensorMetricBoard = TensorMetricBoard(configs["tensorboard_log_dir"])
        self.update_step: int = 0
        self.history_buffer: HistoryBuffer = (
            history_buffer
            if history_buffer is not None
            else HistoryBuffer(max_episodes=configs.get("replay_buffer_size"))
        )
        self.episode_service: EpisodeService = EpisodeService(self.history_buffer)

        self.krips_env = KripsEnv(
            action_count=configs["action_count"],
            observation_size=configs["observation_size"],
            reward_config=configs["reward"],
            max_episode_steps=configs["max_episode_steps"],
        )

class AgentTrainer:
    def __init__(self, configs: dict = CONFIG, history_buffer: HistoryBuffer | None = None):
        self.game: Game = None
        self.current_playing_agent: AgentDQN = None
        self.tensorboard: TensorMetricBoard = TensorMetricBoard(configs["tensorboard_log_dir"])
        self.update_step: int = 0
        self.history_buffer: HistoryBuffer = (
            history_buffer
            if history_buffer is not None
            else HistoryBuffer(max_episodes=configs.get("replay_buffer_size"))
        )
        self.episode_service: EpisodeService = EpisodeService(self.history_buffer)

        self.krips_env = KripsEnv(
            action_count=configs["action_count"],
            observation_size=configs["observation_size"],
            reward_config=configs["reward"],
            max_episode_steps=configs["max_episode_steps"],
        )





    def run_agent_batched(self, configs: dict = CONFIG):
        batch_size: int = configs["collection_batch_size"]
        epsilon = configs["epsilon"]
        neural_network = self.load_nn(configs["nn_file_path"], configs)
        agent = AgentDoubleDQN(
            neural_network,
            loss=configs["loss"],
            gradient_clip_norm=configs["gradient_clip_norm"],
        )
        first_episode_number = self.episode_service.next_episode_id()

        active: list[dict] = []
        for index in range(batch_size):
            seed = configs["seed"] + index
            env = KripsEnv(
                action_count=configs["action_count"],
                observation_size=configs["observation_size"],
                reward_config=configs["reward"],
                max_episode_steps=configs["max_episode_steps"],
            )
            observation, info = env.reset(seed)
            active.append({
                "env": env,
                "episode": Episode(first_episode_number + index, seed),
                "observation": observation,
                "legal_actions": info["legal_actions"],
                "player_number": info["player_number"],
                "move_number": 0,
                "bot": RandomBot(seed),
                "done": False,
                "agent_off_turn": False,
            })

        def advance(game: dict, actor: int, off_turn: bool, action: int) -> None:
            next_observation, done, info, move_number = self._apply_step(
                game["env"], game["episode"], game["observation"], game["legal_actions"],
                action, actor, off_turn, game["move_number"],
            )
            game["move_number"] = move_number
            if done:
                game["done"] = True
                self._add_terminal_rewards(game["env"], game["episode"], configs)
                self.episode_service.save_episode(game["episode"])
                return
            game["observation"] = next_observation
            game["legal_actions"] = info["legal_actions"]
            game["player_number"] = info["player_number"]

        while active:
            for game in active:
                game["agent_off_turn"] = game["player_number"] == 2

            for game in active:
                if game["agent_off_turn"]:
                    action = game["bot"].act(game["legal_actions"])
                    advance(game, 2, False, action)

            agent_games = [game for game in active if not game["done"]]
            if agent_games:
                actions = agent.select_action(
                    [(game["observation"], game["legal_actions"]) for game in agent_games],
                    epsilon,
                )
                for game, action in zip(agent_games, actions):
                    advance(game, 1, game["agent_off_turn"], action)

            for game in active:
                if not game["agent_off_turn"] and not game["done"]:
                    action = game["bot"].act_off_turn(game["legal_actions"])
                    advance(game, 2, True, action)

            active = [game for game in active if not game["done"]]

        return self.history_buffer

    def train_agent(self, configs: dict = CONFIG, new_episode_count: int | None = None):
        neural_network = self.load_nn(configs["target_nn_file_path"], configs)
        target_network: QNetwork = self._create_nn(configs["target_nn_file_path"], configs)
        agent = AgentDoubleDQN(
            neural_network,
            target_network,
            loss=configs["loss"],
            gradient_clip_norm=configs["gradient_clip_norm"],
        )
        agent.sync_target()# target network gets created
        target_network.requires_grad_(False)

        episodes: list[Episode] = self.episode_service.history
        transitions: list[Transition] = self.episode_service.get_player_transitions(1)
        if not transitions:
            return None

        if new_episode_count is None:
            new_episode_count = len(episodes)
        updates: int = configs["updates_per_episode"] * new_episode_count

        if updates <= 0:
            return None
        total_loss: float = 0.0

        for update in range(updates):
            batch = random.sample(transitions, min(configs["batch_size"], len(transitions)))
            loss = agent.train_one_turn(batch)
            total_loss += loss
            self.update_step += 1
            if self.update_step % configs["log_every"] == 0:
                self.tensorboard.log_train(self.update_step, loss)
            if (update + 1) % configs["target_update_every"] == 0:
                agent.sync_target()

        agent.save(os.path.join(configs["savestate_dir"], configs["target_nn_file_path"]))
        if configs["target_nn_file_path"] != configs["nn_file_path"]:
            self.copy_over_nn_file(configs["target_nn_file_path"], configs["nn_file_path"], configs["savestate_dir"])
        mean_loss: float = total_loss / updates
        print(f"{len(episodes)} Episoden im Buffer ({new_episode_count} neu), {updates} Updates, mittlerer Loss {mean_loss:.4f}")
        return mean_loss
    def _apply_step(self, env: KripsEnv, episode: Episode, observation, legal_actions, action: int, actor: int, off_turn: bool, move_number: int) -> tuple:
        next_observation, reward, terminated, truncated, info = env.step(action, off_turn)
        done: bool = terminated or truncated
        self.episode_service.add_new_state(
            episode, observation, action, legal_actions, actor, off_turn,
            reward, terminated, truncated, move_number,
        )
        return next_observation, done, info, move_number + 1

    def _add_terminal_rewards(self, env: KripsEnv, episode: Episode, configs: dict = CONFIG) -> None:
        self.episode_service.finalize_episode(
            episode,
            env.game,
            configs["reward"],
            configs["discount_factor"],
        )


    def load_nn(self, file_path: str, configs: dict = CONFIG) -> QNetwork:
        nn: QNetwork = self._create_nn(file_path, configs)
        try:
            nn.load_savestate()
        except FileNotFoundError:
            print(f"No savestate found for {file_path}, starting from scratch")
        return nn

    def _create_nn(self, file_path: str, configs: dict = CONFIG) -> QNetwork:
        return QNetwork(
            learning_rate=configs["learning_rate"],
            savestate_file_name=file_path,
            savestate_dir=configs["savestate_dir"],
            input_size=configs["observation_size"],
            hidden_sizes=configs["hidden_sizes"],
            output_size=configs["action_count"],
            device=configs["device"],
        )
    def copy_over_nn_file(self, from_path: str, to_path: str, savestate_dir: str) -> None:
        from_file: str = os.path.join(savestate_dir, from_path)
        to_file: str = os.path.join(savestate_dir, to_path)
        shutil.copyfile(from_file, to_file)
