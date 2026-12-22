import os
import random
import shutil
import time
from collections import deque

import numpy as np

import torch as T

from Klassen import Game
from Agent import Agent, AgentDQN, AgentDoubleDQN, AgentDTQN, SequenceAgent
from Agent.dtqn import build_card_belief, update_known_cards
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
        self._disable_collection_pipeline: bool = False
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
        uses_sequences: bool = isinstance(agent, SequenceAgent)
        ring_selection: bool = (
            uses_sequences and hasattr(agent, "init_selection_cache")
        )
        if ring_selection:
            agent.init_selection_cache(batch_size)

        first_episode_number = self.episode_service.next_episode_id()
        dtqn_config = configs.get("dtqn", {})
        aux_card_enabled = bool(dtqn_config.get("aux_card_task", False))
        aux_card_stock_depth = int(dtqn_config.get("aux_card_stock_depth", 35))
        aux_card_reserve_depth = int(dtqn_config.get("aux_card_reserve_depth", 13))

        history_len = getattr(agent.nn, "history_len", 50) if uses_sequences else 0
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
                "sequence": (
                    deque(maxlen=max(0, history_len - 1))
                    if uses_sequences and not ring_selection
                    else None
                ),
                "ring_index": index,
                "known_cards": {},
            })

        def advance(game: dict, actor: int, off_turn: bool, action: int) -> None:
            aux_card_belief = None
            if aux_card_enabled and uses_sequences and actor == 1:
                belief_game = game["env"].game
                update_known_cards(game["known_cards"], belief_game)
                aux_card_belief = build_card_belief(
                    belief_game,
                    game["known_cards"],
                    aux_card_stock_depth,
                    aux_card_reserve_depth,
                )
            next_observation, done, info, move_number = self._apply_step(
                game["env"], game["episode"], game["observation"], game["legal_actions"],
                action, actor, off_turn, game["move_number"], aux_card_belief,
            )
            if uses_sequences and actor == 1 and game["sequence"] is not None:
                state = game["episode"].state_history[-1]
                game["sequence"].append(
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
                        aux_card_belief=state.aux_card_belief,
                    )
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

        def prepare_group(group: list[dict]) -> list[dict]:
            for game in group:
                game["agent_off_turn"] = game["player_number"] == 2
            for game in group:
                if game["agent_off_turn"]:
                    action = game["bot"].act(game["legal_actions"])
                    advance(game, 2, False, action)
            return [game for game in group if not game["done"]]

        def launch_group(group: list[dict]):
            return agent.launch_action_ring(
                [game["ring_index"] for game in group],
                np.stack([game["observation"] for game in group]),
                [game["legal_actions"] for game in group],
                epsilon,
            )

        def advance_and_prepare_group(
            group: list[dict], actions: list[int]
        ) -> list[dict]:
            for game, action in zip(group, actions):
                advance(game, 1, game["agent_off_turn"], action)
            for game in group:
                if not game["agent_off_turn"] and not game["done"]:
                    action = game["bot"].act_off_turn(game["legal_actions"])
                    advance(game, 2, True, action)
            return prepare_group([game for game in group if not game["done"]])

        pipeline = (
            ring_selection
            and not self._disable_collection_pipeline
            and hasattr(agent, "launch_action_ring")
            and hasattr(agent, "finish_action_ring")
            and batch_size >= 256
            and all(game["observation"].dtype == np.int8 for game in active)
        )
        if pipeline:
            self._run_pipelined_collection(
                agent,
                active,
                prepare_group,
                launch_group,
                advance_and_prepare_group,
            )
            groups_done = True
        else:
            groups_done = False

        while active and not groups_done:
            for game in active:
                game["agent_off_turn"] = game["player_number"] == 2

            for game in active:
                if game["agent_off_turn"]:
                    action = game["bot"].act(game["legal_actions"])
                    advance(game, 2, False, action)

            agent_games = [game for game in active if not game["done"]]
            if agent_games:
                actions = self._select_actions_for_games(
                    agent, agent_games, epsilon, uses_sequences, ring_selection
                )
                for game, action in zip(agent_games, actions):
                    advance(game, 1, game["agent_off_turn"], action)

            for game in active:
                if not game["agent_off_turn"] and not game["done"]:
                    action = game["bot"].act_off_turn(game["legal_actions"])
                    advance(game, 2, True, action)

            active = [game for game in active if not game["done"]]

        return self.history_buffer

    def _run_pipelined_collection(
        self,
        agent,
        active: list[dict],
        prepare_group,
        launch_group,
        advance_and_prepare_group,
    ) -> None:
        half = len(active) // 2
        group_a = prepare_group(active[:half])
        handle_a = launch_group(group_a) if group_a else None
        group_b = prepare_group(active[half:])
        actions_a = (
            agent.finish_action_ring(handle_a)
            if handle_a is not None
            else []
        )
        handle_b = launch_group(group_b) if group_b else None
        while handle_b is not None:
            if group_a:
                group_a = advance_and_prepare_group(group_a, actions_a)
            actions_b = agent.finish_action_ring(handle_b)
            handle_a = launch_group(group_a) if group_a else None
            if group_b:
                group_b = advance_and_prepare_group(group_b, actions_b)
            actions_a = (
                agent.finish_action_ring(handle_a)
                if handle_a is not None
                else []
            )
            handle_b = launch_group(group_b) if group_b else None
        while group_a:
            group_a = advance_and_prepare_group(group_a, actions_a)
            if not group_a:
                break
            handle_a = launch_group(group_a)
            actions_a = agent.finish_action_ring(handle_a)

    def _select_actions_for_games(
        self,
        agent,
        agent_games: list[dict],
        epsilon: float,
        uses_sequences: bool,
        ring_selection: bool,
    ) -> list[int]:
        if ring_selection:
            obs_np = np.stack([game["observation"] for game in agent_games])
            if obs_np.dtype == np.int8:
                return agent.select_action_ring(
                    [game["ring_index"] for game in agent_games],
                    obs_np,
                    [game["legal_actions"] for game in agent_games],
                    epsilon,
                )
        selection_batch = self._selection_batch(agent_games, uses_sequences)
        return agent.select_action(selection_batch, epsilon)

    def _log_collection_monitoring(self, round_index: int) -> None:
        agent = self.current_playing_agent
        if agent is None:
            return
        monitor = getattr(agent, "monitor", None)
        if monitor is None or not getattr(monitor, "enabled", False):
            return
        metrics = agent.pop_monitoring_metrics()
        if metrics:
            monitor.write_metrics(
                self.tensorboard,
                round_index,
                metrics,
                round_index=round_index,
            )

    def _probe_and_log_monitoring(
        self,
        agent,
        transitions,
        step: int,
        probe_rng,
    ) -> None:
        monitor = getattr(agent, "monitor", None)
        if monitor is None or not getattr(monitor, "enabled", False):
            return
        probe_method = getattr(agent, "probe_monitoring", None)
        if not callable(probe_method) or not transitions:
            return
        count = min(monitor.config.probe_batch_size, len(transitions))
        if count <= 0:
            return
        sample = probe_rng.sample(transitions, count)
        metrics = probe_method(sample)
        if metrics:
            monitor.write_metrics(self.tensorboard, step, metrics)

    def _split_dtqn_windows(
        self,
        raw_sequence: list[Transition],
        history_len: int,
        stride: int,
    ) -> list[list[Transition]]:
        if len(raw_sequence) <= history_len:
            return [raw_sequence]
        stride = max(1, stride)
        ends = list(range(history_len - 1, len(raw_sequence) - 1, stride))
        if not ends or ends[-1] != len(raw_sequence) - 1:
            ends.append(len(raw_sequence) - 1)
        windows: list[list[Transition]] = []
        for end in ends:
            start = max(0, end - history_len + 1)
            windows.append(raw_sequence[start : end + 1])
        return windows

    def _dtqn_sequences(
        self,
        agent: SequenceAgent,
        episodes: list[Episode],
        configs: dict,
    ) -> list[dict]:
        history_len = agent.nn.history_len
        max_stride = max(1, history_len - agent.n_steps)
        stride = configs.get("context_stride")
        if stride is None or stride <= 0:
            stride = max(1, history_len // 2)
        stride = min(int(stride), max_stride)
        cache_key = (
            history_len,
            agent.history,
            agent.n_steps,
            agent.gamma,
            int(stride),
        )
        transitions: list[dict] = []
        for episode in episodes:
            cached = getattr(episode, "_dtqn_sequence_cache", None)
            if (
                isinstance(cached, tuple)
                and len(cached) == 2
                and cached[0] == cache_key
            ):
                sequences = cached[1]
            else:
                raw_sequence = list(episode.get_next_player_transition(1))
                if not raw_sequence:
                    sequences = []
                else:
                    windows = self._split_dtqn_windows(
                        raw_sequence, history_len, stride
                    )
                    sequences = []
                    for window in windows:
                        prepared = agent.prepare_sequence(window, cache=False)
                        if prepared["valid"].any():
                            sequences.append(prepared)
                episode._dtqn_sequence_cache = (cache_key, sequences)
            for sequence in sequences:
                sequence["episode_id"] = episode.episode_id
            transitions.extend(sequences)
        return transitions

    def train_semi_online(self, configs: dict = CONFIG) -> None:
        training_agent: Agent = self._create_agent(configs, training=True)
        epsilon = configs["epsilon"]
        for round_index in range(configs["training_rounds"]):
            seed = (
                configs["seed"]
                if configs["seed"] is not None
                else random.randrange(2 ** 32)
            )
            round_config = dict(configs, seed=seed, epsilon=epsilon)
            previous_episodes = len(self.history_buffer.history)
            collection_start = time.perf_counter()
            self.run_agent_batched(round_config)
            collection_end = time.perf_counter()
            self._log_collection_monitoring(round_index)
            new_episodes = self.history_buffer.history[previous_episodes:]
            if new_episodes:
                mean_length = sum(
                    1
                    for episode in new_episodes
                    for state in episode.state_history
                    if state.player_number == 1
                ) / len(new_episodes)
                mean_reward = sum(
                    sum(
                        state.reward
                        for state in episode.state_history
                        if state.player_number == 1
                    )
                    for episode in new_episodes
                ) / len(new_episodes)
                outcomes = [
                    episode.terminal_outcomes.get(1) for episode in new_episodes
                ]
                wins = sum(1 for outcome in outcomes if outcome == "win")
                losses = sum(1 for outcome in outcomes if outcome == "loss")
                draws = sum(1 for outcome in outcomes if outcome == "draw")
                self.tensorboard.log_games(
                    round_index,
                    mean_length,
                    mean_reward,
                    wins / len(new_episodes),
                    losses / len(new_episodes),
                    draws / len(new_episodes),
                )
            self.history_buffer.trim()
            training_start = time.perf_counter()
            mean_loss = self.train_agent(
                round_config, len(new_episodes), agent=training_agent
            )
            training_end = time.perf_counter()
            if mean_loss is not None:
                self.tensorboard.log_round(
                    round_index,
                    epsilon,
                    mean_loss,
                    len(self.history_buffer.history),
                    collection_end - collection_start,
                    training_end - training_start,
                )
            epsilon = max(
                configs["epsilon_min"], epsilon * configs["epsilon_decay"]
            )
            print(
                f"Runde {round_index + 1}/{configs['training_rounds']}: "
                f"seed {seed}, epsilon {epsilon:.4f}"
            )
        self.tensorboard.close()

    def train_agent(
        self,
        configs: dict = CONFIG,
        new_episode_count: int | None = None,
        agent: Agent | None = None,
    ):
        if agent is None:
            agent = self._create_agent(configs, training=True)
        self.current_playing_agent = agent
        uses_sequences: bool = isinstance(agent, SequenceAgent)

        episodes: list[Episode] = self.episode_service.history
        transitions: list[Transition] | list[list[Transition]] | list[dict]
        if uses_sequences:
            transitions = self._dtqn_sequences(agent, episodes, configs)
        else:
            transitions = self.episode_service.get_player_transitions(1)
        if not transitions:
            return None

        if new_episode_count is None:
            new_episode_count = len(episodes)
        new_episode_ids: set[int] = set()
        if uses_sequences and episodes:
            new_count = max(0, min(new_episode_count, len(episodes)))
            if new_count:
                new_episode_ids = {
                    episode.episode_id for episode in episodes[-new_count:]
                }
        reserve_caches = getattr(agent, "reserve_caches", None)
        if callable(reserve_caches) and uses_sequences:
            reset_cache = getattr(agent, "reset_sequence_cache", None)
            if callable(reset_cache) and agent.sequence_slot_count > max(
                1024, 2 * len(transitions)
            ):
                reset_cache()
            reserve_caches(
                len(transitions),
                max(sequence["length"] for sequence in transitions),
            )
        updates: int = configs["updates_per_episode"] * new_episode_count

        if updates <= 0:
            return None
        log_every = max(1, int(configs.get("log_every", 50)))
        window_losses: list[float] = []
        window_new = 0
        window_total = 0
        if uses_sequences:
            total_loss_tensor = None
            monitor = getattr(agent, "monitor", None)
            probe_rng = None
            if monitor is not None and getattr(monitor, "enabled", False):
                probe_rng = random.Random(monitor.config.probe_seed)
            for update in range(updates):
                batch = random.sample(
                    transitions, min(configs["batch_size"], len(transitions))
                )
                loss = agent.compute_loss(batch)
                agent.update_network(loss)
                agent.num_train_steps += 1
                if agent.num_train_steps % agent.target_update_frequency == 0:
                    agent.sync_target()
                detached = loss.detach()
                total_loss_tensor = (
                    detached
                    if total_loss_tensor is None
                    else total_loss_tensor + detached
                )
                loss_value = float(detached.item())
                window_losses.append(loss_value)
                if new_episode_ids:
                    window_new += sum(
                        1
                        for sequence in batch
                        if isinstance(sequence, dict)
                        and sequence.get("episode_id") in new_episode_ids
                    )
                    window_total += len(batch)
                self.update_step += 1
                if self.update_step % log_every == 0:
                    self.tensorboard.log_train(
                        self.update_step,
                        loss_value,
                        mean_loss=float(
                            sum(window_losses) / len(window_losses)
                        ),
                        max_loss=float(max(window_losses)),
                        new_fraction=(
                            window_new / window_total
                            if window_total > 0
                            else None
                        ),
                    )
                    window_losses = []
                    window_new = 0
                    window_total = 0
                if (
                    probe_rng is not None
                    and monitor.config.probe_interval > 0
                    and self.update_step % monitor.config.probe_interval == 0
                ):
                    self._probe_and_log_monitoring(
                        agent, transitions, self.update_step, probe_rng
                    )
            if probe_rng is not None:
                self._probe_and_log_monitoring(
                    agent, transitions, self.update_step, probe_rng
                )
            flush_finite = getattr(agent, "flush_finite_checks", None)
            if callable(flush_finite):
                flush_finite()
            mean_loss: float = float(total_loss_tensor.item() / updates)
            if new_episode_ids:
                new_transitions = [
                    sequence
                    for sequence in transitions
                    if sequence.get("episode_id") in new_episode_ids
                ]
                old_transitions = [
                    sequence
                    for sequence in transitions
                    if sequence.get("episode_id") not in new_episode_ids
                ]
                new_loss: float | None = None
                old_loss: float | None = None
                with T.no_grad():
                    if new_transitions:
                        sample = random.sample(
                            new_transitions,
                            min(configs["batch_size"], len(new_transitions)),
                        )
                        new_loss = float(agent.compute_loss(sample).item())
                    if old_transitions:
                        sample = random.sample(
                            old_transitions,
                            min(configs["batch_size"], len(old_transitions)),
                        )
                        old_loss = float(agent.compute_loss(sample).item())
                if new_loss is not None or old_loss is not None:
                    self.tensorboard.log_episode_age_loss(
                        self.update_step, new_loss, old_loss
                    )
        else:
            total_loss: float = 0.0
            for update in range(updates):
                batch = random.sample(
                    transitions, min(configs["batch_size"], len(transitions))
                )
                loss = agent.train_one_turn(batch)
                total_loss += loss
                window_losses.append(float(loss))
                self.update_step += 1
                if self.update_step % log_every == 0:
                    self.tensorboard.log_train(
                        self.update_step,
                        float(loss),
                        mean_loss=float(
                            sum(window_losses) / len(window_losses)
                        ),
                        max_loss=float(max(window_losses)),
                    )
                    window_losses = []
                if (update + 1) % configs["target_update_every"] == 0:
                    agent.sync_target()
            mean_loss = total_loss / updates

        agent.save(os.path.join(configs["savestate_dir"], configs["target_nn_file_path"]))
        if configs["target_nn_file_path"] != configs["nn_file_path"]:
            self.copy_over_nn_file(configs["target_nn_file_path"], configs["nn_file_path"], configs["savestate_dir"])
        print(f"{len(episodes)} Episoden im Buffer ({new_episode_count} neu), {updates} Updates, mittlerer Loss {mean_loss:.4f}")
        return mean_loss

    def _create_agent(self, configs: dict, training: bool) -> Agent:
        agent_class = self._get_agent_class(configs)
        if issubclass(agent_class, AgentDTQN):
            return self._build_sequence_agent(agent_class, configs, training)
        file_path = configs["target_nn_file_path"] if training else configs["nn_file_path"]
        target_network: QNetwork | DTQN | None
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

    def _build_sequence_agent(
        self,
        agent_class: type[Agent],
        configs: dict,
        training: bool,
    ) -> Agent:
        file_path = configs["target_nn_file_path"] if training else configs["nn_file_path"]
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
            n_steps=dtqn_config.get(
                "n_steps", configs.get("n_steps", 1)
            ),
            loss=configs.get("loss", "mse"),
            aux_loss_weight=dtqn_config.get("aux_loss_weight", 0.0),
            monitor=dtqn_config.get("monitor"),
            window_size=dtqn_config.get("window_size", 0),
            deep_window_size=dtqn_config.get("deep_window_size", 0),
            deep_window_noise_std=dtqn_config.get(
                "deep_window_noise_std", 0.05
            ),
            deep_window_passes=dtqn_config.get("deep_window_passes", 5),
            deep_window_probe_batch=dtqn_config.get(
                "deep_window_probe_batch", 64
            ),
            deep_window_uncertainty=dtqn_config.get(
                "deep_window_uncertainty", True
            ),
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
            qk_norm=dtqn_config.get("qk_norm", "none"),
            attention_entropy_regularization=dtqn_config.get(
                "attention_entropy_regularization", False
            ),
            attention_entropy_target_fraction=dtqn_config.get(
                "attention_entropy_target_fraction", 0.8
            ),
            attention_entropy_targets=dtqn_config.get(
                "attention_entropy_targets"
            ),
            attention_entropy_temperature_init=dtqn_config.get(
                "attention_entropy_temperature_init", 0.01
            ),
            attention_entropy_temperature_min=dtqn_config.get(
                "attention_entropy_temperature_min", 1e-4
            ),
            attention_entropy_temperature_max=dtqn_config.get(
                "attention_entropy_temperature_max", 10.0
            ),
            aux_card_task=dtqn_config.get("aux_card_task", False),
            aux_card_hidden=dtqn_config.get("aux_card_hidden", 64),
            aux_card_stock_depth=dtqn_config.get("aux_card_stock_depth", 35),
            aux_card_reserve_depth=dtqn_config.get("aux_card_reserve_depth", 13),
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
        cached = game.get("sequence")
        if cached is not None:
            sequence: list[Transition] = list(cached)
        else:
            sequence = [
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
                    aux_card_belief=state.aux_card_belief,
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

    def _apply_step(self, env: KripsEnv, episode: Episode, observation, legal_actions, action: int, actor: int, off_turn: bool, move_number: int, aux_card_belief=None) -> tuple:
        next_observation, reward, terminated, truncated, info = env.step(action, off_turn)
        done: bool = terminated or truncated
        episode.add_new_state(
            observation, action, legal_actions, actor, off_turn,
            reward, terminated, truncated, move_number,
            aux_card_belief,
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
