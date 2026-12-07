import os
import random
import shutil

from Klassen import Game
from Neuralnetwork_Stuff import Agent,QNetwork, TensorMetricBoard,Episode,HistoryBuffer
from Gymnasium import KripsEnv,RandomBot

from Neuralnetwork_Stuff.reward_engine import RewardEngine
from Neuralnetwork_Stuff.configs import CONFIG


class AgentTrainer:
    def __init__(self):
        self.game: Game = None
        self.current_playing_agent:Agent = None
        self.tensorboard: TensorMetricBoard = TensorMetricBoard()
        self.update_step: int = 0

        self.krips_env = KripsEnv()





    def run_agent_batched(self, history_buffer: HistoryBuffer, configs: dict = CONFIG):
        batch_size: int = configs["collection_batch_size"]
        epsilon = configs["epsilon"]
        neural_network = self.load_nn(configs["nn_file_path"], configs["learning_rate"])
        agent = Agent(neural_network)
        first_episode_number = len(history_buffer.history) // 2 + 1

        active: list[dict] = []
        for index in range(batch_size):
            seed = configs["seed"] + index
            env = KripsEnv()
            observation, info = env.reset(seed)
            active.append({
                "env": env,
                "episode_player1": Episode(1, first_episode_number + index, seed),
                "episode_player2": Episode(2, first_episode_number + index, seed),
                "observation": observation,
                "legal_actions": info["legal_actions"],
                "player_number": info["player_number"],
                "move_number": 0,
                "bot": RandomBot(seed),
                "done": False,
                "agent_off_turn": False,
            })

        def advance(game: dict, episode: Episode, off_turn: bool, action: int) -> None:
            next_observation, done, info, move_number = self._apply_step(
                game["env"], episode, game["observation"], game["legal_actions"],
                action, off_turn, game["move_number"],
            )
            game["move_number"] = move_number
            if done:
                game["done"] = True
                self._add_terminal_rewards(game["env"], game["episode_player1"], game["episode_player2"])
                history_buffer.add_new_episode(game["episode_player1"])
                history_buffer.add_new_episode(game["episode_player2"])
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
                    advance(game, game["episode_player2"], False, action)

            agent_games = [game for game in active if not game["done"]]
            if agent_games:
                actions = agent.select_action(
                    [(game["observation"], game["legal_actions"]) for game in agent_games],
                    epsilon,
                )
                for game, action in zip(agent_games, actions):
                    advance(game, game["episode_player1"], game["agent_off_turn"], action)

            for game in active:
                if not game["agent_off_turn"] and not game["done"]:
                    action = game["bot"].act_off_turn(game["legal_actions"])
                    advance(game, game["episode_player2"], True, action)

            active = [game for game in active if not game["done"]]

        return history_buffer

    def train_agent(self, history_buffer: HistoryBuffer, configs: dict = CONFIG):
        neural_network = self.load_nn(configs["target_nn_file_path"], configs["learning_rate"])
        target_network: QNetwork = QNetwork(configs["learning_rate"], configs["target_nn_file_path"])
        target_network.load_state_dict(neural_network.state_dict())
        target_network.requires_grad_(False)
        agent = Agent(neural_network, target_network)

        episodes: list[Episode] = [
            episode for episode in history_buffer.history if episode.player_number == 1
        ]
        transitions: list[tuple] = []
        for episode in episodes:
            transitions.extend(episode.prepare_transitions(configs["discount_factor"]))
        if not transitions:
            return None

        updates: int = configs["updates_per_episode"] * len(episodes)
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

        agent.nn.save_savestate()
        if configs["target_nn_file_path"] != configs["nn_file_path"]:
            self.copy_over_nn_file(configs["target_nn_file_path"], configs["nn_file_path"])
        mean_loss: float = total_loss / updates
        print(f"{len(episodes)} Episoden, {updates} Updates, mittlerer Loss {mean_loss:.4f}")
        return mean_loss
    def _apply_step(self, env: KripsEnv, episode: Episode, observation, legal_actions, action: int, off_turn: bool, move_number: int) -> tuple:
        next_observation, reward, terminated, truncated, info = env.step(action, off_turn)
        done: bool = terminated or truncated
        episode.add_new_step(observation, action, legal_actions, off_turn, done, reward, move_number)
        return next_observation, done, info, move_number + 1

    def _add_terminal_rewards(self, env: KripsEnv, episode_player1: Episode, episode_player2: Episode) -> None:
        episode_player1.add_terminal_reward(RewardEngine.terminal_reward(env.game, 1))
        episode_player2.add_terminal_reward(RewardEngine.terminal_reward(env.game, 2))


    def load_nn(self, file_path: str, learning_rate: float) -> QNetwork:
        nn: QNetwork = QNetwork(learning_rate, file_path)
        try:
            nn.load_savestate()
        except FileNotFoundError:
            print(f"No savestate found for {file_path}, starting from scratch")
        return nn
    def copy_over_nn_file(self, from_path: str, to_path: str) -> None:
        from_file: str = os.path.join("Savestates", from_path)
        to_file: str = os.path.join("Savestates", to_path)
        shutil.copyfile(from_file, to_file)