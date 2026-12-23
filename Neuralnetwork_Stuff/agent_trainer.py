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
from Neuralnetwork_Stuff.rule_bot_data import bot_action, make_bot
from Gymnasium import KripsEnv,RandomBot
from Gymnasium.vectorized_krips import VectorizedKripsEnv

from Transitions import Episode, EpisodeService, HistoryBuffer, Transition


_AGENT_CLASSES: dict[str, type[Agent]] = {
    "dqn": AgentDQN,
    "double_dqn": AgentDoubleDQN,
    "dtqn": AgentDTQN,
}


def _left_skew_weights(
    progress_values,
    alpha: float,
    beta: float,
    phase: float,
):
    values = np.asarray(progress_values, dtype=np.float64)
    finite = np.isfinite(values)
    clipped = np.clip(
        np.where(finite, np.clip(values, 0.0, 1.0), 0.5),
        1e-4,
        1.0 - 1e-4,
    )
    alpha = max(1e-3, float(alpha))
    beta = max(1e-3, float(beta))
    log_weights = (alpha - 1.0) * np.log(clipped) + (
        beta - 1.0
    ) * np.log(1.0 - clipped)
    log_weights = log_weights - np.max(log_weights)
    weights = np.exp(log_weights)
    mean_weight = float(weights.mean())
    if not np.isfinite(mean_weight) or mean_weight <= 0.0:
        weights = np.ones_like(weights)
    else:
        weights = weights / mean_weight
    phase = float(np.clip(phase, 0.0, 1.0))
    mixed = (1.0 - phase) * weights + phase
    mixed = np.maximum(mixed, 1e-12)
    total = float(mixed.sum())
    if not np.isfinite(total) or total <= 0.0:
        return np.full(len(values), 1.0 / max(1, len(values)))
    return mixed / total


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
        self._vectorized_env: VectorizedKripsEnv | None = None
        self._vectorized_env_key = None
        self._vectorized_selection_agent: Agent | None = None
        self._vectorized_selection_key = None
        self._collection_reference_agent: Agent | None = None
        self._curriculum_rng = None
        self._curriculum_aux_rng = None
        self._curriculum_round_index: int | None = None
        self._curriculum_total_rounds: int = 1
        self._last_curriculum_phase: float | None = None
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





    def _get_vectorized_env(self, configs: dict) -> VectorizedKripsEnv:
        batch_size = int(configs["collection_batch_size"])
        device = resolve_device(configs.get("device", "auto"))
        max_episode_steps = configs.get("max_episode_steps")
        reward_items = tuple(sorted(configs["reward"].items()))
        compile_enabled = bool(configs.get("vectorized_compile", True))
        key = (
            batch_size,
            str(device),
            max_episode_steps,
            reward_items,
            compile_enabled,
        )
        if self._vectorized_env is None or self._vectorized_env_key != key:
            env = VectorizedKripsEnv(
                batch_size=batch_size,
                device=device,
                max_episode_steps=max_episode_steps,
                reward_config=configs["reward"],
            )
            if compile_enabled and device.type in ("xpu", "cuda"):
                try:
                    env.enable_compile()
                except Exception as error:
                    print(f"Vectorized compile disabled: {error}")
            self._vectorized_env = env
            self._vectorized_env_key = key
        return self._vectorized_env

    def _vectorized_known_cards(
        self,
        env: VectorizedKripsEnv,
        known_mask: T.Tensor,
        actor_rows: T.Tensor,
    ) -> T.Tensor:
        visible = env.visible_card_mask()
        return known_mask | (visible & actor_rows.unsqueeze(1))

    def run_agent_batched_vectorized(self, configs: dict = CONFIG):
        batch_size: int = int(configs["collection_batch_size"])
        epsilon = float(configs["epsilon"])
        device = resolve_device(configs.get("device", "auto"))
        env = self._get_vectorized_env(configs)
        dtqn_config = configs.get("dtqn", {})
        agent_class = self._get_agent_class(configs)
        selection_key = (
            agent_class,
            str(device),
            configs["observation_size"],
            configs["action_count"],
            repr(dtqn_config),
        )
        reference_agent = self._collection_reference_agent
        agent = None
        if self._vectorized_selection_key == selection_key:
            agent = self._vectorized_selection_agent
        if agent is None:
            agent = self._create_agent(configs, training=False)
            self._vectorized_selection_agent = agent
            self._vectorized_selection_key = selection_key
        if reference_agent is not None:
            agent.nn.load_state_dict(reference_agent.nn.state_dict())
        else:
            state_path = os.path.join(
                configs["savestate_dir"], configs["nn_file_path"]
            )
            try:
                state = T.load(
                    state_path, map_location=next(agent.nn.parameters()).device
                )
                agent.nn.load_state_dict(state)
            except (FileNotFoundError, RuntimeError):
                pass
        sync_from_master = getattr(agent.precision, "sync_from_master", None)
        if callable(sync_from_master):
            sync_from_master()
        self.current_playing_agent = agent
        if hasattr(agent, "init_gpu_selection_cache"):
            agent.init_gpu_selection_cache(batch_size)
        if (
            configs.get("vectorized_compile", True)
            and device.type in ("xpu", "cuda")
            and hasattr(agent, "enable_compiled_selection")
        ):
            try:
                agent.enable_compiled_selection()
            except Exception as error:
                print(f"Selection compile disabled: {error}")
        aux_card_enabled = bool(dtqn_config.get("aux_card_task", False))
        aux_stock_depth = int(dtqn_config.get("aux_card_stock_depth", 35))
        aux_reserve_depth = int(dtqn_config.get("aux_card_reserve_depth", 13))
        first_episode_number = self.episode_service.next_episode_id()
        base_seed = configs.get("seed")
        if base_seed is None:
            base_seed = random.randrange(2 ** 32 - batch_size - 1)
        seeds = [int(base_seed) + index for index in range(batch_size)]
        observations = env.reset(seeds=seeds)
        info = env.current_info()
        legal_mask = info["legal_mask"]
        player_number = info["player_number"]
        active = T.ones(batch_size, dtype=T.bool, device=device)
        observations = observations.to(device)
        max_steps = configs.get("max_episode_steps")
        capacity = int(max_steps) + 2 if max_steps is not None else 4096
        obs_dim = int(configs["observation_size"])
        action_count = int(configs["action_count"])
        buffers = {
            "obs": T.zeros(
                (capacity, batch_size, obs_dim), dtype=T.int8, device=device
            ),
            "legal": T.zeros(
                (capacity, batch_size, action_count),
                dtype=T.bool,
                device=device,
            ),
            "action": T.zeros(
                (capacity, batch_size), dtype=T.int16, device=device
            ),
            "reward": T.zeros(
                (capacity, batch_size), dtype=T.float32, device=device
            ),
            "terminated": T.zeros(
                (capacity, batch_size), dtype=T.bool, device=device
            ),
            "truncated": T.zeros(
                (capacity, batch_size), dtype=T.bool, device=device
            ),
            "actor": T.zeros(
                (capacity, batch_size), dtype=T.int8, device=device
            ),
            "off_turn": T.zeros(
                (capacity, batch_size), dtype=T.bool, device=device
            ),
            "move": T.zeros(
                (capacity, batch_size), dtype=T.int32, device=device
            ),
        }
        slot_count = 2 * (aux_stock_depth + aux_reserve_depth)
        aux_slots_buffer = None
        aux_unseen_buffer = None
        known_mask = None
        if aux_card_enabled:
            aux_slots_buffer = T.zeros(
                (capacity, batch_size, slot_count),
                dtype=T.int8,
                device=device,
            )
            aux_unseen_buffer = T.zeros(
                (capacity, batch_size, 52), dtype=T.int8, device=device
            )
            known_mask = T.zeros(
                (batch_size, 104), dtype=T.bool, device=device
            )
        lengths = T.zeros(batch_size, dtype=T.long, device=device)
        phase_index = 0
        off_normal = T.zeros(batch_size, dtype=T.bool, device=device)
        while True:
            if not bool(active.any().item()):
                break
            if phase_index >= capacity:
                raise RuntimeError(
                    "vectorized rollout exceeded episode buffer capacity"
                )
            active_normal = active
            agent_normal = active_normal & (player_number == 1)
            bot_normal = active_normal & (player_number == 2)
            if aux_card_enabled:
                known_mask = self._vectorized_known_cards(
                    env, known_mask, agent_normal
                )
                belief_slots, belief_unseen = env.card_belief_tensors(
                    known_mask, aux_stock_depth, aux_reserve_depth
                )
                aux_slots_buffer[phase_index] = belief_slots
                aux_unseen_buffer[phase_index] = belief_unseen
            agent_actions = agent.select_action_gpu(
                observations, legal_mask, agent_normal, epsilon
            )
            bot_actions = env.sample_legal_actions(legal_mask)
            actions_normal = T.where(
                agent_normal, agent_actions, bot_actions
            )
            buffers["obs"][phase_index] = observations
            buffers["legal"][phase_index] = legal_mask
            buffers["move"][phase_index] = env.move_count
            buffers["actor"][phase_index] = T.where(
                active_normal,
                player_number.to(T.int8),
                T.zeros(batch_size, dtype=T.int8, device=device),
            )
            buffers["off_turn"][phase_index] = off_normal
            player_before = player_number
            result = env.step(
                actions_normal,
                off_turn=off_normal,
                active_mask=active_normal,
            )
            terminated = result["terminated"]
            truncated = result["truncated"]
            buffers["action"][phase_index] = T.where(
                active_normal,
                actions_normal.to(T.int16),
                T.zeros(batch_size, dtype=T.int16, device=device),
            )
            buffers["reward"][phase_index] = result["rewards"]
            buffers["terminated"][phase_index] = terminated & active_normal
            buffers["truncated"][phase_index] = truncated & active_normal
            lengths = lengths + active_normal.long()
            phase_index += 1
            observations = result["observations"]
            legal_mask = result["legal_mask"]
            player_number = result["player_number"]
            active_after_normal = (
                active_normal & ~(terminated | truncated)
            )
            if bool(active_after_normal.any().item()):
                if phase_index >= capacity:
                    raise RuntimeError(
                        "vectorized rollout exceeded episode buffer capacity"
                    )
                actor_off = T.where(
                    player_before == 1,
                    T.ones(batch_size, dtype=T.int8, device=device) * 2,
                    T.where(
                        player_before == 2,
                        T.ones(batch_size, dtype=T.int8, device=device),
                        T.zeros(batch_size, dtype=T.int8, device=device),
                    ),
                )
                agent_off = active_after_normal & (actor_off == 1)
                bot_off = active_after_normal & (actor_off == 2)
                if aux_card_enabled:
                    known_mask = self._vectorized_known_cards(
                        env, known_mask, agent_off
                    )
                    belief_slots, belief_unseen = env.card_belief_tensors(
                        known_mask, aux_stock_depth, aux_reserve_depth
                    )
                    aux_slots_buffer[phase_index] = belief_slots
                    aux_unseen_buffer[phase_index] = belief_unseen
                agent_off_actions = agent.select_action_gpu(
                    observations, legal_mask, agent_off, epsilon
                )
                bot_off_actions = env.sample_legal_actions(legal_mask)
                actions_off = T.where(
                    agent_off, agent_off_actions, bot_off_actions
                )
                buffers["obs"][phase_index] = observations
                buffers["legal"][phase_index] = legal_mask
                buffers["move"][phase_index] = env.move_count
                buffers["actor"][phase_index] = T.where(
                    active_after_normal,
                    actor_off,
                    T.zeros(batch_size, dtype=T.int8, device=device),
                )
                buffers["off_turn"][phase_index] = active_after_normal
                result = env.step(
                    actions_off,
                    off_turn=active_after_normal,
                    active_mask=active_after_normal,
                )
                terminated = result["terminated"]
                truncated = result["truncated"]
                buffers["action"][phase_index] = T.where(
                    active_after_normal,
                    actions_off.to(T.int16),
                    T.zeros(batch_size, dtype=T.int16, device=device),
                )
                buffers["reward"][phase_index] = result["rewards"]
                buffers["terminated"][phase_index] = (
                    terminated & active_after_normal
                )
                buffers["truncated"][phase_index] = (
                    truncated & active_after_normal
                )
                lengths = lengths + active_after_normal.long()
                phase_index += 1
                observations = result["observations"]
                legal_mask = result["legal_mask"]
                player_number = result["player_number"]
                active = active_after_normal & ~(terminated | truncated)
            else:
                active = active_after_normal

        lengths_np = lengths.cpu().numpy()
        max_len = int(lengths_np.max()) if lengths_np.size else 0
        obs_np = (
            buffers["obs"][:max_len].permute(1, 0, 2).cpu().numpy()
            if max_len
            else np.zeros((batch_size, 0, obs_dim), dtype=np.int8)
        )
        legal_np = (
            buffers["legal"][:max_len].permute(1, 0, 2).cpu().numpy()
            if max_len
            else np.zeros((batch_size, 0, action_count), dtype=bool)
        )
        action_np = (
            buffers["action"][:max_len].permute(1, 0).cpu().numpy()
            if max_len
            else np.zeros((batch_size, 0), dtype=np.int16)
        )
        reward_np = (
            buffers["reward"][:max_len].permute(1, 0).cpu().numpy()
            if max_len
            else np.zeros((batch_size, 0), dtype=np.float32)
        )
        terminated_np = (
            buffers["terminated"][:max_len].permute(1, 0).cpu().numpy()
            if max_len
            else np.zeros((batch_size, 0), dtype=bool)
        )
        truncated_np = (
            buffers["truncated"][:max_len].permute(1, 0).cpu().numpy()
            if max_len
            else np.zeros((batch_size, 0), dtype=bool)
        )
        actor_np = (
            buffers["actor"][:max_len].permute(1, 0).cpu().numpy()
            if max_len
            else np.zeros((batch_size, 0), dtype=np.int8)
        )
        off_np = (
            buffers["off_turn"][:max_len].permute(1, 0).cpu().numpy()
            if max_len
            else np.zeros((batch_size, 0), dtype=bool)
        )
        move_np = (
            buffers["move"][:max_len].permute(1, 0).cpu().numpy()
            if max_len
            else np.zeros((batch_size, 0), dtype=np.int32)
        )
        aux_slots_np = None
        aux_unseen_np = None
        if aux_card_enabled:
            aux_slots_np = (
                aux_slots_buffer[:max_len].permute(1, 0, 2).cpu().numpy()
                if max_len
                else np.zeros(
                    (batch_size, 0, slot_count), dtype=np.int8
                )
            )
            aux_unseen_np = (
                aux_unseen_buffer[:max_len].permute(1, 0, 2).cpu().numpy()
                if max_len
                else np.zeros((batch_size, 0, 52), dtype=np.int8)
            )
        won1_np = env.won1.cpu().numpy()
        won2_np = env.won2.cpu().numpy()
        terminal_win = configs["reward"]["terminal_win"]
        terminal_draw = configs["reward"]["terminal_draw"]
        gamma = configs["discount_factor"]
        for row in range(batch_size):
            episode = Episode(
                first_episode_number + row, seeds[row]
            )
            row_length = int(lengths_np[row])
            for step_index in range(row_length):
                actor = int(actor_np[row, step_index])
                legal_actions = np.flatnonzero(
                    legal_np[row, step_index]
                ).tolist()
                aux_belief = None
                if aux_card_enabled and actor == 1:
                    aux_belief = (
                        aux_slots_np[row, step_index].copy(),
                        aux_unseen_np[row, step_index].copy(),
                    )
                episode.add_new_state(
                    obs_np[row, step_index].copy(),
                    int(action_np[row, step_index]),
                    legal_actions,
                    actor,
                    bool(off_np[row, step_index]),
                    float(reward_np[row, step_index]),
                    bool(terminated_np[row, step_index]),
                    bool(truncated_np[row, step_index]),
                    int(move_np[row, step_index]),
                    aux_belief,
                )
            if bool(won1_np[row]):
                outcome1, outcome2 = "win", "loss"
            elif bool(won2_np[row]):
                outcome1, outcome2 = "loss", "win"
            else:
                outcome1, outcome2 = "draw", "draw"
            episode.finalize_episode(
                outcome1, outcome2, terminal_win, terminal_draw, gamma
            )
            self.episode_service.save_episode(episode)
        return self.history_buffer

    def run_agent_batched(self, configs: dict = CONFIG):
        batch_size: int = configs["collection_batch_size"]
        opponent = str(configs.get("opponent", "random")).strip().lower()
        if opponent not in ("random", "rule_based"):
            raise ValueError(
                f"Unknown opponent {opponent!r}; expected 'random' or 'rule_based'"
            )
        bc_anchor_weight = float(
            configs.get(
                "bc_anchor_weight",
                configs.get("dtqn", {}).get("bc_anchor_weight", 0.0),
            )
        )
        needs_teacher = bc_anchor_weight > 0.0
        vectorized_setting = configs.get("vectorized_collection", False)
        if (
            isinstance(vectorized_setting, str)
            and vectorized_setting.strip().lower() == "auto"
        ):
            vectorized_requested = (
                resolve_device(configs.get("device", "auto")).type == "cuda"
                and opponent == "random"
                and not needs_teacher
            )
        else:
            vectorized_requested = (
                bool(vectorized_setting)
                and opponent == "random"
                and not needs_teacher
            )
        vectorized_min_batch = int(
            configs.get("vectorized_min_batch_size", 256)
        )
        if (
            vectorized_requested
            and batch_size >= vectorized_min_batch
            and issubclass(self._get_agent_class(configs), AgentDTQN)
        ):
            return self.run_agent_batched_vectorized(configs)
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
            if opponent == "rule_based":
                opponent_bot = make_bot(
                    "rule_based",
                    seed,
                    mistake_rate=configs.get("opponent_mistake_rate", 0.1),
                    krips_miss_rate=configs.get(
                        "opponent_krips_miss_rate", 0.1
                    ),
                )
            else:
                opponent_bot = RandomBot(seed)
            teacher_bot = (
                make_bot(
                    "rule_based",
                    seed + 1_000_003,
                    mistake_rate=configs.get("teacher_mistake_rate", 0.0),
                    krips_miss_rate=configs.get(
                        "teacher_krips_miss_rate", 0.0
                    ),
                )
                if needs_teacher
                else None
            )
            active.append({
                "env": env,
                "episode": Episode(first_episode_number + index, seed),
                "observation": observation,
                "legal_actions": info["legal_actions"],
                "player_number": info["player_number"],
                "move_number": 0,
                "bot": opponent_bot,
                "teacher": teacher_bot,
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

        def advance(
            game: dict,
            actor: int,
            off_turn: bool,
            action: int,
            teacher_action: int | None = None,
        ) -> None:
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
                teacher_action,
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
                        teacher_action=state.teacher_action,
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

        def teacher_label(game: dict, off_turn: bool) -> int | None:
            teacher = game.get("teacher")
            if teacher is None:
                return None
            return bot_action(
                teacher, game["env"], game["legal_actions"], off_turn
            )

        def prepare_group(group: list[dict]) -> list[dict]:
            for game in group:
                game["agent_off_turn"] = game["player_number"] == 2
            for game in group:
                if game["agent_off_turn"]:
                    action = bot_action(
                        game["bot"],
                        game["env"],
                        game["legal_actions"],
                        False,
                    )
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
                label = teacher_label(game, game["agent_off_turn"])
                advance(game, 1, game["agent_off_turn"], action, label)
            for game in group:
                if not game["agent_off_turn"] and not game["done"]:
                    action = bot_action(
                        game["bot"],
                        game["env"],
                        game["legal_actions"],
                        True,
                    )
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
                    action = bot_action(
                        game["bot"],
                        game["env"],
                        game["legal_actions"],
                        False,
                    )
                    advance(game, 2, False, action)

            agent_games = [game for game in active if not game["done"]]
            if agent_games:
                actions = self._select_actions_for_games(
                    agent, agent_games, epsilon, uses_sequences, ring_selection
                )
                for game, action in zip(agent_games, actions):
                    label = teacher_label(game, game["agent_off_turn"])
                    advance(game, 1, game["agent_off_turn"], action, label)

            for game in active:
                if not game["agent_off_turn"] and not game["done"]:
                    action = bot_action(
                        game["bot"],
                        game["env"],
                        game["legal_actions"],
                        True,
                    )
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
        future_steps: int = 0,
    ):
        if len(raw_sequence) <= history_len:
            if future_steps > 0:
                return [(raw_sequence, [])]
            return [raw_sequence]
        stride = max(1, stride)
        ends = list(range(history_len - 1, len(raw_sequence) - 1, stride))
        if not ends or ends[-1] != len(raw_sequence) - 1:
            ends.append(len(raw_sequence) - 1)
        windows: list = []
        for end in ends:
            start = max(0, end - history_len + 1)
            window = raw_sequence[start : end + 1]
            if future_steps > 0:
                future = raw_sequence[end + 1 : end + 1 + future_steps]
                windows.append((window, future))
            else:
                windows.append(window)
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
                        raw_sequence,
                        history_len,
                        stride,
                        future_steps=agent.n_steps,
                    )
                    position_by_id = {
                        id(transition): index
                        for index, transition in enumerate(raw_sequence)
                    }
                    sequences = []
                    for window, future in windows:
                        prepared = agent.prepare_sequence(
                            window, cache=False, future=future
                        )
                        if prepared["valid"].any():
                            end_index = position_by_id.get(
                                id(window[-1]), len(raw_sequence) - 1
                            )
                            prepared["curriculum_progress"] = (
                                end_index / max(1, len(raw_sequence) - 1)
                            )
                            sequences.append(prepared)
                episode._dtqn_sequence_cache = (cache_key, sequences)
            for sequence in sequences:
                sequence["episode_id"] = episode.episode_id
            transitions.extend(sequences)
        return transitions

    def evaluate_greedy(
        self,
        configs: dict,
        agent: Agent,
        round_index: int,
    ) -> None:
        batch_size = int(configs["collection_batch_size"])
        eval_buffer = HistoryBuffer(max_episodes=batch_size)
        original_buffer = self.history_buffer
        original_service = self.episode_service
        eval_config = dict(
            configs,
            epsilon=0.0,
            seed=int(configs.get("eval_seed", 424242)),
            bc_anchor_weight=0.0,
        )
        self.history_buffer = eval_buffer
        self.episode_service = EpisodeService(eval_buffer)
        self._collection_reference_agent = agent
        try:
            self.run_agent_batched(eval_config)
        finally:
            self.history_buffer = original_buffer
            self.episode_service = original_service
            self._collection_reference_agent = None
        for candidate in (
            agent,
            getattr(self, "_vectorized_selection_agent", None),
        ):
            if candidate is not None and hasattr(
                candidate, "pop_monitoring_metrics"
            ):
                candidate.pop_monitoring_metrics()
        episodes = eval_buffer.history
        if not episodes:
            return
        mean_length = sum(
            1
            for episode in episodes
            for state in episode.state_history
            if state.player_number == 1
        ) / len(episodes)
        mean_reward = sum(
            sum(
                state.reward
                for state in episode.state_history
                if state.player_number == 1
            )
            for episode in episodes
        ) / len(episodes)
        outcomes = [episode.terminal_outcomes.get(1) for episode in episodes]
        wins = sum(1 for outcome in outcomes if outcome == "win")
        losses = sum(1 for outcome in outcomes if outcome == "loss")
        draws = sum(1 for outcome in outcomes if outcome == "draw")
        self.tensorboard.log_evaluation(
            round_index,
            mean_length,
            mean_reward,
            wins / len(episodes),
            losses / len(episodes),
            draws / len(episodes),
        )
        print(
            f"Greedy-Eval Runde {round_index + 1}: "
            f"Win {wins / len(episodes):.3f}, "
            f"Draw {draws / len(episodes):.3f}, "
            f"Loss {losses / len(episodes):.3f}"
        )

    def _curriculum_phase(self, configs: dict) -> float:
        curriculum = configs.get("curriculum", {})
        if not curriculum.get("enabled", False):
            return 1.0
        anneal_fraction = max(
            1e-6, float(curriculum.get("anneal_fraction", 0.75))
        )
        round_index = self._curriculum_round_index
        total_rounds = max(1, int(self._curriculum_total_rounds))
        if round_index is None or total_rounds <= 1:
            progress = 0.0
        else:
            progress = min(
                1.0,
                max(0.0, float(round_index) / float(total_rounds - 1)),
            )
        return min(1.0, progress / anneal_fraction)

    def _sample_training_sequences(
        self,
        transitions: list,
        count: int,
        configs: dict,
    ) -> list:
        count = min(int(count), len(transitions))
        if count <= 0:
            return []
        if count >= len(transitions):
            return random.sample(transitions, count)
        curriculum = configs.get("curriculum", {})
        if not curriculum.get("enabled", False):
            return random.sample(transitions, count)
        progress_values = []
        for sequence in transitions:
            value = (
                sequence.get("curriculum_progress")
                if isinstance(sequence, dict)
                else None
            )
            progress_values.append(
                float(value) if value is not None else 0.5
            )
        phase = self._curriculum_phase(configs)
        self._last_curriculum_phase = phase
        probabilities = _left_skew_weights(
            progress_values,
            float(curriculum.get("alpha", 5.0)),
            float(curriculum.get("beta", 1.0)),
            phase,
        )
        if not np.isfinite(probabilities).all() or probabilities.sum() <= 0:
            return random.sample(transitions, count)
        if self._curriculum_rng is None:
            seed = curriculum.get(
                "seed", configs.get("seed")
            )
            if seed is None:
                seed = random.randrange(0, 2 ** 32)
            self._curriculum_rng = np.random.default_rng(int(seed))
        indices = self._curriculum_rng.choice(
            len(transitions),
            size=count,
            replace=False,
            p=probabilities,
        )
        return [transitions[int(index)] for index in indices]

    def _sample_aux_sequences(
        self,
        transitions: list,
        count: int,
        configs: dict,
    ) -> list:
        count = min(int(count), len(transitions))
        if count <= 0:
            return []
        curriculum = configs.get("curriculum", {})
        if not curriculum.get("enabled", False) or count >= len(
            transitions
        ):
            return random.sample(transitions, count)
        use_mirror = bool(
            configs.get("experimental_aux_path", {}).get(
                "enabled", False
            )
        )
        if not use_mirror:
            if self._curriculum_aux_rng is None:
                seed = curriculum.get(
                    "aux_seed", configs.get("seed")
                )
                if seed is None:
                    seed = random.randrange(0, 2 ** 32)
                self._curriculum_aux_rng = np.random.default_rng(
                    int(seed) + 1_000_003
                )
            indices = self._curriculum_aux_rng.choice(
                len(transitions), size=count, replace=False
            )
            return [transitions[int(index)] for index in indices]
        progress_values = []
        for sequence in transitions:
            value = (
                sequence.get("curriculum_progress")
                if isinstance(sequence, dict)
                else None
            )
            progress = float(value) if value is not None else 0.5
            progress_values.append(1.0 - progress)
        phase = self._curriculum_phase(configs)
        self._last_curriculum_phase = phase
        probabilities = _left_skew_weights(
            progress_values,
            float(curriculum.get("alpha", 5.0)),
            float(curriculum.get("beta", 1.0)),
            phase,
        )
        if not np.isfinite(probabilities).all() or probabilities.sum() <= 0:
            return random.sample(transitions, count)
        if self._curriculum_aux_rng is None:
            seed = curriculum.get("aux_seed", configs.get("seed"))
            if seed is None:
                seed = random.randrange(0, 2 ** 32)
            self._curriculum_aux_rng = np.random.default_rng(
                int(seed) + 1_000_003
            )
        indices = self._curriculum_aux_rng.choice(
            len(transitions),
            size=count,
            replace=False,
            p=probabilities,
        )
        return [transitions[int(index)] for index in indices]

    def train_semi_online(self, configs: dict = CONFIG) -> None:
        training_agent: Agent = self._create_agent(configs, training=True)
        epsilon = configs["epsilon"]
        self._curriculum_total_rounds = max(
            1, int(configs["training_rounds"])
        )
        for round_index in range(configs["training_rounds"]):
            self._curriculum_round_index = round_index
            seed = (
                configs["seed"]
                if configs["seed"] is not None
                else random.randrange(2 ** 32)
            )
            round_config = dict(configs, seed=seed, epsilon=epsilon)
            previous_episodes = len(self.history_buffer.history)
            collection_start = time.perf_counter()
            self._collection_reference_agent = training_agent
            try:
                self.run_agent_batched(round_config)
            finally:
                self._collection_reference_agent = None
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
            training_device = next(training_agent.nn.parameters()).device
            if (
                training_device.type == "xpu"
                and hasattr(T.xpu, "empty_cache")
            ):
                T.xpu.empty_cache()
            elif (
                training_device.type == "cuda"
                and hasattr(T.cuda, "empty_cache")
            ):
                T.cuda.empty_cache()
            if mean_loss is not None:
                self.tensorboard.log_round(
                    round_index,
                    epsilon,
                    mean_loss,
                    len(self.history_buffer.history),
                    collection_end - collection_start,
                    training_end - training_start,
                )
            eval_every = int(configs.get("eval_every", 0))
            if eval_every > 0 and (round_index + 1) % eval_every == 0:
                self.evaluate_greedy(configs, training_agent, round_index)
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
                1024, int(len(transitions) * 1.4)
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
        window_losses: list = []
        window_new = 0
        window_total = 0
        if uses_sequences:
            total_loss_tensor = None
            window_aux_sums: dict[str, float] = {}
            window_aux_counts: dict[str, int] = {}
            window_component_sums: dict[str, float] = {}
            window_component_counts: dict[str, int] = {}
            monitor = getattr(agent, "monitor", None)
            probe_rng = None
            if monitor is not None and getattr(monitor, "enabled", False):
                probe_rng = random.Random(monitor.config.probe_seed)
            curriculum = configs.get("curriculum", {})
            experimental_aux = configs.get("experimental_aux_path", {})
            aux_separate = bool(
                experimental_aux.get("enabled", False)
                and getattr(agent, "aux_card_task", False)
                and float(getattr(agent, "aux_loss_weight", 0.0)) > 0.0
                and hasattr(agent, "compute_aux_loss")
            )
            aux_batch_size = max(
                1,
                int(
                    experimental_aux.get(
                        "aux_batch_size",
                        configs.get("batch_size", 128),
                    )
                ),
            )
            for update in range(updates):
                batch = self._sample_training_sequences(
                    transitions,
                    configs["batch_size"],
                    configs,
                )
                collect_diagnostics = (
                    (self.update_step + 1) % log_every == 0
                )
                if hasattr(agent, "collect_aux_metrics"):
                    agent.collect_aux_metrics = collect_diagnostics
                if hasattr(agent, "collect_loss_metrics"):
                    agent.collect_loss_metrics = collect_diagnostics
                if aux_separate:
                    q_loss = agent.compute_loss(batch, include_aux=False)
                    aux_batch = self._sample_aux_sequences(
                        transitions,
                        aux_batch_size,
                        configs,
                    )
                    aux_loss = agent.compute_aux_loss(aux_batch)
                    update_losses = [q_loss]
                    if aux_loss is not None:
                        update_losses.append(aux_loss)
                    agent.update_network(update_losses)
                    detached = q_loss.detach()
                    if aux_loss is not None:
                        detached = detached + aux_loss.detach()
                    loss = q_loss
                else:
                    loss = agent.compute_loss(batch)
                    agent.update_network(loss)
                    detached = loss.detach()
                agent.num_train_steps += 1
                if agent.num_train_steps % agent.target_update_frequency == 0:
                    agent.sync_target()
                total_loss_tensor = (
                    detached
                    if total_loss_tensor is None
                    else total_loss_tensor + detached
                )
                window_losses.append(detached)
                aux_metrics = getattr(agent, "last_aux_metrics", None)
                if aux_metrics:
                    for aux_key, aux_value in aux_metrics.items():
                        window_aux_sums[aux_key] = (
                            window_aux_sums.get(aux_key, 0.0) + float(aux_value)
                        )
                        window_aux_counts[aux_key] = (
                            window_aux_counts.get(aux_key, 0) + 1
                        )
                loss_metrics = getattr(agent, "last_loss_metrics", None)
                if loss_metrics:
                    for component_key, component_value in loss_metrics.items():
                        window_component_sums[component_key] = (
                            window_component_sums.get(component_key, 0.0)
                            + float(component_value)
                        )
                        window_component_counts[component_key] = (
                            window_component_counts.get(component_key, 0) + 1
                        )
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
                    window_values = T.stack(window_losses).cpu().tolist()
                    self.tensorboard.log_train(
                        self.update_step,
                        float(window_values[-1]),
                        mean_loss=float(
                            sum(window_values) / len(window_values)
                        ),
                        max_loss=float(max(window_values)),
                        new_fraction=(
                            window_new / window_total
                            if window_total > 0
                            else None
                        ),
                    )
                    if window_aux_sums:
                        self.tensorboard.log_train_aux(
                            self.update_step,
                            {
                                key: window_aux_sums[key]
                                / window_aux_counts[key]
                                for key in window_aux_sums
                            },
                        )
                    if window_component_sums:
                        self.tensorboard.log_train_components(
                            self.update_step,
                            {
                                key: window_component_sums[key]
                                / window_component_counts[key]
                                for key in window_component_sums
                            },
                        )
                    window_losses = []
                    window_new = 0
                    window_total = 0
                    window_aux_sums = {}
                    window_aux_counts = {}
                    window_component_sums = {}
                    window_component_counts = {}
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
                diagnostic_kwargs = (
                    {"include_aux": False} if aux_separate else {}
                )
                with T.no_grad():
                    if new_transitions:
                        sample = random.sample(
                            new_transitions,
                            min(configs["batch_size"], len(new_transitions)),
                        )
                        new_loss = float(
                            agent.compute_loss(
                                sample, **diagnostic_kwargs
                            ).item()
                        )
                    if old_transitions:
                        sample = random.sample(
                            old_transitions,
                            min(configs["batch_size"], len(old_transitions)),
                        )
                        old_loss = float(
                            agent.compute_loss(
                                sample, **diagnostic_kwargs
                            ).item()
                        )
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
            td_lambda=dtqn_config.get("td_lambda", 0.0),
            loss=configs.get("loss", "mse"),
            aux_loss_weight=dtqn_config.get("aux_loss_weight", 0.0),
            bc_anchor_weight=configs.get(
                "bc_anchor_weight",
                dtqn_config.get("bc_anchor_weight", 0.0),
            ),
            aux_known_loss_weight=dtqn_config.get(
                "aux_known_loss_weight", 1.0
            ),
            aux_task_interval=dtqn_config.get("aux_task_interval", 1),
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
            aux_card_position_stride=dtqn_config.get(
                "aux_card_position_stride", 1
            ),
            aux_feedback_experimental=bool(
                configs.get("experimental_aux_path", {}).get(
                    "enabled", False
                )
            ),
            aux_feedback_steps=configs.get(
                "experimental_aux_path", {}
            ).get("feedback_steps", 1),
            aux_feedback_hidden=configs.get(
                "experimental_aux_path", {}
            ).get("feedback_hidden", 32),
            aux_feedback_detach=configs.get(
                "experimental_aux_path", {}
            ).get("feedback_detach", False),
        )
        return network.to(resolve_device(configs.get("device", "auto")))

    def _load_dtqn(self, file_path: str, configs: dict = CONFIG) -> DTQN:
        network = self._create_dtqn(configs)
        full_path = os.path.join(configs["savestate_dir"], file_path)
        try:
            state = T.load(
                full_path, map_location=next(network.parameters()).device
            )
        except FileNotFoundError:
            print(f"No savestate found for {file_path}, starting from scratch")
            return network
        try:
            network.load_state_dict(state)
        except RuntimeError:
            if hasattr(state, "keys"):
                model_keys = set(network.state_dict().keys())
                state_keys = set(state.keys())
                differing_keys = model_keys.symmetric_difference(
                    state_keys
                )
                if differing_keys and all(
                    key.startswith("aux_feedback_proj.")
                    for key in differing_keys
                ):
                    try:
                        network.load_state_dict(state, strict=False)
                        print(
                            f"Loaded {file_path} with experimental "
                            "aux_feedback_proj initialized separately"
                        )
                        return network
                    except RuntimeError:
                        pass
            print(
                f"Incompatible savestate for {file_path}, starting from scratch"
            )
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
                    teacher_action=state.teacher_action,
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

    def _apply_step(self, env: KripsEnv, episode: Episode, observation, legal_actions, action: int, actor: int, off_turn: bool, move_number: int, aux_card_belief=None, teacher_action=None) -> tuple:
        next_observation, reward, terminated, truncated, info = env.step(action, off_turn)
        done: bool = terminated or truncated
        episode.add_new_state(
            observation, action, legal_actions, actor, off_turn,
            reward, terminated, truncated, move_number,
            aux_card_belief, teacher_action,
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
