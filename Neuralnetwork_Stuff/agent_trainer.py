import os
import random
import shutil

import torch as T

from Klassen import Game
from Agent import Agent, AgentDQN, AgentDoubleDQN, AgentDTQN
from Network import DTQN, QNetwork, resolve_device
from Neuralnetwork_Stuff import CONFIG, TensorMetricBoard
from Gymnasium import KripsEnv,RandomBot

from Transitions import Episode, EpisodeService, HistoryBuffer, Transition


_AGENT_CLASSES: dict[str, type[Agent]] = {
    "dqn": AgentDQN,
    "double_dqn": AgentDoubleDQN,
    "dtqn": AgentDTQN,
}


class AgentTrainer:
    def __init__(
        self,
        configs: dict = CONFIG,
        history_buffer: HistoryBuffer | None = None,
        agent_class: type[Agent] | None = None,
    ):
        self.game: Game = None
        self.current_playing_agent: Agent | None = None
        self.agent_class: type[Agent] | None = agent_class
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
        agent: Agent = self._create_agent(configs, training=False)
        self.current_playing_agent = agent
        uses_sequences: bool = isinstance(agent, AgentDTQN)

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
                selection_batch = self._selection_batch(agent_games, uses_sequences)
                actions = agent.select_action(selection_batch, epsilon)
                for game, action in zip(agent_games, actions):
                    advance(game, 1, game["agent_off_turn"], action)

            for game in active:
                if not game["agent_off_turn"] and not game["done"]:
                    action = game["bot"].act_off_turn(game["legal_actions"])
                    advance(game, 2, True, action)

            active = [game for game in active if not game["done"]]

        return self.history_buffer

    def train_agent(self, configs: dict = CONFIG, new_episode_count: int | None = None):
        agent: Agent = self._create_agent(configs, training=True)
        self.current_playing_agent = agent
        uses_sequences: bool = isinstance(agent, AgentDTQN)

        episodes: list[Episode] = self.episode_service.history
        transitions: list[Transition] | list[list[Transition]]
        if uses_sequences:
            transitions = [
                list(episode.get_next_player_transition(1))
                for episode in episodes
            ]
            transitions = [sequence for sequence in transitions if sequence]
        else:
            transitions = self.episode_service.get_player_transitions(1)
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

    def _create_agent(self, configs: dict, training: bool) -> Agent:
        agent_class = self._get_agent_class(configs)
        file_path = configs["target_nn_file_path"] if training else configs["nn_file_path"]
        target_network: QNetwork | DTQN | None
        if issubclass(agent_class, AgentDTQN):
            network = self._load_dtqn(file_path, configs)
            target_network = self._create_dtqn(configs) if training else None
            dtqn_config = configs.get("dtqn", {})
            agent: Agent = agent_class(
                network,
                target_nn=target_network,
                learning_rate=dtqn_config.get("learning_rate", 0.0003),
                gamma=dtqn_config.get("gamma", 0.99),
                history=dtqn_config.get("history", 50),
                gradient_clip_norm=configs["gradient_clip_norm"],
                target_update_frequency=dtqn_config.get(
                    "target_update_frequency", configs.get("target_update_every", 10_000)
                ),
            )
        else:
            network = self.load_nn(file_path, configs)
            target_network = self._create_nn(file_path, configs) if training else None
            agent = agent_class(
                network,
                target_nn=target_network,
                loss=configs["loss"],
                gradient_clip_norm=configs["gradient_clip_norm"],
            )
        if training and target_network is not None:
            agent.sync_target()# target network gets created
            target_network.requires_grad_(False)
        return agent

    def _get_agent_class(self, configs: dict) -> type[Agent]:
        agent_class = (
            self.agent_class
            if self.agent_class is not None
            else self._resolve_agent_class(configs)
        )
        if not (isinstance(agent_class, type) and issubclass(agent_class, Agent)):
            raise TypeError("agent_class must be a subclass of Agent")
        return agent_class

    def _resolve_agent_class(self, configs: dict) -> type[Agent]:
        agent_choice = configs.get("agent", "double_dqn")
        if isinstance(agent_choice, type) and issubclass(agent_choice, Agent):
            return agent_choice
        if not isinstance(agent_choice, str):
            raise TypeError("configs['agent'] must be an agent class or a name")
        agent_name = agent_choice.strip().lower()
        if agent_name not in _AGENT_CLASSES:
            raise ValueError(
                f"Unknown agent {agent_choice!r}; expected one of {sorted(_AGENT_CLASSES)}"
            )
        return _AGENT_CLASSES[agent_name]

    def _create_dtqn(self, configs: dict = CONFIG) -> DTQN:
        dtqn_config = configs.get("dtqn", {})
        network = DTQN(
            obs_dim=configs["observation_size"],
            num_actions=configs["action_count"],
            embed_per_obs_dim=dtqn_config.get("embed_per_obs_dim", 1),
            action_dim=dtqn_config.get("action_dim", 16),
            inner_embed_size=dtqn_config.get("inner_embed_size", 128),
            num_heads=dtqn_config.get("num_heads", 4),
            num_layers=dtqn_config.get("num_layers", 2),
            history_len=dtqn_config.get("history_len", 50),
            dropout=dtqn_config.get("dropout", 0.0),
            gate=dtqn_config.get("gate", "res"),
            identity=dtqn_config.get("identity", False),
            pos=dtqn_config.get("pos", "learned"),
            discrete=dtqn_config.get("discrete", False),
            vocab_sizes=dtqn_config.get("vocab_sizes"),
            bag_size=dtqn_config.get("bag_size", 0),
        )
        return network.to(resolve_device(configs.get("device", "auto")))

    def _load_dtqn(self, file_path: str, configs: dict = CONFIG) -> DTQN:
        network = self._create_dtqn(configs)
        full_path = os.path.join(configs["savestate_dir"], file_path)
        try:
            state = T.load(full_path, map_location=next(network.parameters()).device)
            network.load_state_dict(state)
        except FileNotFoundError:
            print(f"No savestate found for {file_path}, starting from scratch")
        except RuntimeError:
            print(f"Incompatible savestate for {file_path}, starting from scratch")
        return network

    def _selection_batch(self, agent_games: list[dict], uses_sequences: bool) -> list:
        if uses_sequences:
            return [self._sequence_for_game(game) for game in agent_games]
        return [
            (game["observation"], game["legal_actions"])
            for game in agent_games
        ]

    def _sequence_for_game(self, game: dict) -> list[Transition]:
        sequence: list[Transition] = [
            Transition(
                state=state.state,
                action=state.action,
                legal_actions=state.legal_actions,
                next_player_state=None,
                next_legal_player_actions=None,
                reward=state.reward,
                discount=0.0,
                done=state.done,
                terminated=state.terminated,
                truncated=state.truncated,
                player_number=state.player_number,
                off_turn=state.off_turn,
            )
            for state in game["episode"].state_history
            if state.player_number == 1
        ]
        sequence.append(
            Transition(
                state=game["observation"],
                action=0,
                legal_actions=game["legal_actions"],
                next_player_state=None,
                next_legal_player_actions=None,
                reward=0.0,
                discount=0.0,
                done=False,
                terminated=False,
                truncated=False,
                player_number=1,
                off_turn=game["agent_off_turn"],
            )
        )
        return sequence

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
        except RuntimeError:
            print(f"Incompatible savestate for {file_path}, starting from scratch")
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
