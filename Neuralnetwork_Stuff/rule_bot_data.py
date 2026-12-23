from pathlib import Path

import numpy as np
import torch as T

from Gymnasium import KripsEnv, LeakyRuleBasedBot, RandomBot
from Network import DTQN, resolve_device


def bot_action(bot, env, legal_actions, off_turn: bool) -> int:
    if isinstance(bot, LeakyRuleBasedBot):
        moves = env.action_move_converter.convert_multiple_actions_to_moves(
            list(legal_actions)
        )
        move = (
            bot.act_off_turn(env.game, moves)
            if off_turn
            else bot.act(env.game, moves)
        )
        return int(env.action_move_converter.convert_move_to_action(move))
    return int(
        bot.act_off_turn(legal_actions)
        if off_turn
        else bot.act(legal_actions)
    )


def make_bot(
    kind: str,
    seed: int,
    mistake_rate: float = 0.1,
    krips_miss_rate: float = 0.1,
):
    normalized = str(kind).strip().lower()
    if normalized == "rule_based":
        return LeakyRuleBasedBot(
            seed,
            mistake_rate=float(mistake_rate),
            krips_miss_rate=float(krips_miss_rate),
        )
    if normalized == "random":
        return RandomBot(seed)
    raise ValueError(
        f"Unknown bot kind {kind!r}; expected 'rule_based' or 'random'"
    )


def generate_rule_bot_dataset(
    configs: dict,
    episodes: int,
    seed: int = 0,
    opponent: str = "rule_based",
    max_steps: int | None = None,
    teacher_mistake_rate: float = 0.0,
    teacher_krips_miss_rate: float = 0.0,
    opponent_mistake_rate: float = 0.1,
    opponent_krips_miss_rate: float = 0.1,
    progress: bool = True,
) -> dict:
    if episodes < 1:
        raise ValueError("episodes must be at least 1")
    if max_steps is None:
        max_steps = configs.get("max_episode_steps")
    action_count = int(configs["action_count"])
    observation_size = int(configs["observation_size"])
    observations = []
    legal_masks = []
    actions = []
    off_turn_flags = []
    episode_offsets = [0]
    seeds = np.zeros(episodes, dtype=np.int64)
    report_every = max(1, episodes // 10)
    for episode_index in range(episodes):
        seed_value = int(seed) + episode_index
        seeds[episode_index] = seed_value
        env = KripsEnv(
            action_count=action_count,
            observation_size=observation_size,
            reward_config=configs["reward"],
            max_episode_steps=max_steps,
        )
        observation, info = env.reset(seed_value)
        teacher = LeakyRuleBasedBot(
            seed_value + 1_000_003,
            mistake_rate=float(teacher_mistake_rate),
            krips_miss_rate=float(teacher_krips_miss_rate),
        )
        if str(opponent).strip().lower() == "mix":
            opponent_kind = "rule_based" if episode_index % 2 == 0 else "random"
        else:
            opponent_kind = str(opponent).strip().lower()
        opponent_bot = make_bot(
            opponent_kind,
            seed_value + 2_000_003,
            mistake_rate=opponent_mistake_rate,
            krips_miss_rate=opponent_krips_miss_rate,
        )
        legal_actions = info["legal_actions"]
        player_number = info["player_number"]
        done = False
        while not done:
            agent_off_turn = player_number == 2
            if agent_off_turn:
                if not legal_actions:
                    break
                opponent_action = bot_action(
                    opponent_bot, env, legal_actions, False
                )
                observation, _, terminated, truncated, info = env.step(
                    opponent_action, False
                )
                done = terminated or truncated
                if done:
                    break
                legal_actions = info["legal_actions"]
                player_number = info["player_number"]
            if (
                not legal_actions
                or env.game is None
                or not env.game.is_running
            ):
                break
            teacher_action = bot_action(
                teacher, env, legal_actions, agent_off_turn
            )
            observations.append(np.asarray(observation, dtype=np.int8).copy())
            mask = np.zeros(action_count, dtype=bool)
            mask[legal_actions] = True
            legal_masks.append(mask)
            actions.append(teacher_action)
            off_turn_flags.append(agent_off_turn)
            observation, _, terminated, truncated, info = env.step(
                teacher_action, agent_off_turn
            )
            done = terminated or truncated
            if done:
                break
            legal_actions = info["legal_actions"]
            player_number = info["player_number"]
            if not agent_off_turn:
                if not legal_actions:
                    break
                opponent_action = bot_action(
                    opponent_bot, env, legal_actions, True
                )
                observation, _, terminated, truncated, info = env.step(
                    opponent_action, True
                )
                done = terminated or truncated
                if done:
                    break
                legal_actions = info["legal_actions"]
                player_number = info["player_number"]
        episode_offsets.append(len(actions))
        if progress and (
            (episode_index + 1) % report_every == 0
            or episode_index + 1 == episodes
        ):
            print(
                f"Episoden {episode_index + 1}/{episodes}, "
                f"Zustaende {len(actions)}"
            )
    if not actions:
        raise RuntimeError("No teacher decisions were generated")
    return {
        "observations": np.stack(observations).astype(np.int8, copy=False),
        "legal_masks": np.stack(legal_masks).astype(bool, copy=False),
        "actions": np.asarray(actions, dtype=np.int64),
        "off_turn": np.asarray(off_turn_flags, dtype=bool),
        "seeds": seeds,
        "episode_offsets": np.asarray(episode_offsets, dtype=np.int64),
    }


def save_rule_bot_dataset(path: str | Path, dataset: dict) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("wb") as handle:
        np.savez_compressed(handle, **dataset)
    return target


def load_rule_bot_dataset(path: str | Path) -> dict:
    source = Path(path)
    with np.load(source) as archive:
        return {key: archive[key] for key in archive.files}


def build_bc_windows(
    dataset: dict, history_len: int, stride: int
) -> list[tuple[int, int]]:
    offsets = np.asarray(dataset["episode_offsets"], dtype=np.int64)
    stride = max(1, int(stride))
    windows: list[tuple[int, int]] = []
    for episode_index in range(len(offsets) - 1):
        episode_start = int(offsets[episode_index])
        episode_end = int(offsets[episode_index + 1])
        length = episode_end - episode_start
        if length <= 0:
            continue
        if length <= history_len:
            windows.append((episode_start, episode_end))
            continue
        ends = list(range(history_len - 1, length, stride))
        if not ends or ends[-1] != length - 1:
            ends.append(length - 1)
        for local_end in ends:
            window_end = episode_start + local_end + 1
            window_start = max(episode_start, window_end - history_len)
            windows.append((window_start, window_end))
    return windows


def build_dtqn_from_config(
    configs: dict, history_len: int | None = None
) -> DTQN:
    dtqn_config = configs.get("dtqn", {})
    network = DTQN(
        obs_dim=configs["observation_size"],
        num_actions=configs["action_count"],
        embed_per_obs_dim=dtqn_config.get("embed_per_obs_dim", 1),
        action_dim=dtqn_config.get("action_dim", 16),
        inner_embed_size=dtqn_config.get("inner_embed_size", 128),
        num_heads=dtqn_config.get("num_heads", 4),
        num_layers=dtqn_config.get("num_layers", 2),
        history_len=(
            history_len
            if history_len is not None
            else dtqn_config.get("history_len", 50)
        ),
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
        attention_entropy_targets=dtqn_config.get("attention_entropy_targets"),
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
    )
    return network


def pretrain_behavior_cloning(
    configs: dict,
    dataset: dict,
    epochs: int = 10,
    batch_size: int = 128,
    learning_rate: float = 0.0005,
    stride: int | None = None,
    device: str | None = None,
    seed: int = 1234,
    max_windows: int | None = None,
    verbose: bool = True,
) -> dict:
    if epochs < 1:
        raise ValueError("epochs must be at least 1")
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    dtqn_config = configs.get("dtqn", {})
    history_len = int(dtqn_config.get("history_len", 50))
    if stride is None or int(stride) <= 0:
        stride = max(1, history_len // 2)
    observations = np.asarray(dataset["observations"], dtype=np.int8)
    legal_masks = np.asarray(dataset["legal_masks"], dtype=bool)
    actions = np.asarray(dataset["actions"], dtype=np.int64)
    if len(observations) != len(actions) or len(legal_masks) != len(actions):
        raise ValueError("Dataset arrays have inconsistent lengths")
    action_count = int(configs["action_count"])
    if actions.min() < 0 or actions.max() >= action_count:
        raise ValueError("Dataset contains out-of-range actions")
    if not legal_masks[np.arange(len(actions)), actions].all():
        raise ValueError("Dataset contains illegal teacher actions")
    windows = build_bc_windows(dataset, history_len, int(stride))
    if max_windows is not None:
        windows = windows[: int(max_windows)]
    if not windows:
        raise ValueError("No behavior-cloning windows available")
    target_device = resolve_device(device or configs.get("device", "auto"))
    T.manual_seed(int(seed))
    rng = np.random.default_rng(int(seed))
    network = build_dtqn_from_config(configs, history_len).to(target_device)
    network.train()
    optimizer = T.optim.Adam(network.parameters(), lr=float(learning_rate))
    gradient_clip = configs.get("gradient_clip_norm", 1.0)
    obs_shape = observations.shape[1:]
    mean_loss = float("nan")
    accuracy = float("nan")
    if verbose:
        print(
            f"BC-Pretraining: {len(windows)} Fenster, {len(actions)} Zustaende, "
            f"{epochs} Epochen, Batch {batch_size}, Geraet {target_device}"
        )
    for epoch in range(epochs):
        order = rng.permutation(len(windows))
        total_loss = 0.0
        total_batches = 0
        total_positions = 0
        total_correct = 0
        for batch_start in range(0, len(order), batch_size):
            batch_indices = order[batch_start : batch_start + batch_size]
            batch_windows = [windows[index] for index in batch_indices]
            max_len = max(end - start for start, end in batch_windows)
            obs_batch = np.zeros(
                (len(batch_windows), max_len, *obs_shape), dtype=np.int8
            )
            legal_batch = np.zeros(
                (len(batch_windows), max_len, action_count), dtype=bool
            )
            action_batch = np.zeros(
                (len(batch_windows), max_len), dtype=np.int64
            )
            mask_batch = np.zeros(
                (len(batch_windows), max_len), dtype=bool
            )
            for row, (start, end) in enumerate(batch_windows):
                length = end - start
                obs_batch[row, :length] = observations[start:end]
                legal_batch[row, :length] = legal_masks[start:end]
                action_batch[row, :length] = actions[start:end]
                mask_batch[row, :length] = True
            obs_tensor = T.from_numpy(obs_batch).to(target_device)
            legal_tensor = T.from_numpy(legal_batch).to(target_device)
            action_tensor = T.from_numpy(action_batch).to(target_device)
            mask_tensor = T.from_numpy(mask_batch).to(
                target_device, dtype=T.float32
            )
            logits = network(obs_tensor, action_tensor.unsqueeze(-1)).float()
            masked_logits = logits.masked_fill(~legal_tensor, -1e9)
            log_probs = T.log_softmax(masked_logits, dim=-1)
            nll = -log_probs.gather(
                -1, action_tensor.unsqueeze(-1)
            ).squeeze(-1)
            loss = (nll * mask_tensor).sum() / mask_tensor.sum().clamp_min(
                1.0
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if gradient_clip is not None:
                T.nn.utils.clip_grad_norm_(
                    network.parameters(), float(gradient_clip)
                )
            optimizer.step()
            with T.no_grad():
                predictions = masked_logits.argmax(dim=-1)
                correct = (
                    (predictions == action_tensor) & (mask_tensor > 0.0)
                ).sum().item()
                positions = int(mask_tensor.sum().item())
            total_loss += float(loss.detach().item())
            total_batches += 1
            total_correct += int(correct)
            total_positions += positions
        mean_loss = total_loss / max(1, total_batches)
        accuracy = total_correct / max(1, total_positions)
        if verbose:
            print(
                f"Epoche {epoch + 1}/{epochs}: Loss {mean_loss:.4f}, "
                f"Treffer {accuracy:.4f}"
            )
    network.eval()
    return {
        "network": network,
        "history_len": history_len,
        "windows": len(windows),
        "loss": mean_loss,
        "accuracy": accuracy,
    }
