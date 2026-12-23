#!/usr/bin/env python3
import argparse
import random
import sys
from pathlib import Path

import torch as T

sys.path.insert(0, str(Path(__file__).resolve().parent))

from Neuralnetwork_Stuff import CONFIG
from Neuralnetwork_Stuff.rule_bot_data import (
    generate_rule_bot_dataset,
    load_rule_bot_dataset,
    pretrain_behavior_cloning,
    save_rule_bot_dataset,
)


def main() -> None:
    defaults = CONFIG.get("pretraining", {})
    parser = argparse.ArgumentParser(
        description="Pretrain the DTQN Q-network with behavior cloning from rule-bot data."
    )
    parser.add_argument(
        "--data",
        default=str(
            defaults.get("data_path", "Savestates/rule_bot_dataset.npz")
        ),
    )
    parser.add_argument("--regenerate", action="store_true")
    parser.add_argument("--static-data", action="store_true")
    parser.add_argument(
        "--episodes",
        type=int,
        default=int(defaults.get("episodes", 400)),
    )
    parser.add_argument(
        "--data-seed", type=int, default=int(defaults.get("seed", 100000))
    )
    parser.add_argument("--random-data-seed", action="store_true")
    parser.add_argument(
        "--live-episodes-per-epoch",
        type=int,
        default=int(defaults.get("live_episodes_per_epoch", 50)),
    )
    parser.add_argument(
        "--validation-episodes",
        type=int,
        default=int(defaults.get("validation_episodes", 50)),
    )
    parser.add_argument(
        "--early-stopping-patience",
        type=int,
        default=int(defaults.get("early_stopping_patience", 5)),
    )
    parser.add_argument(
        "--min-delta",
        type=float,
        default=float(defaults.get("min_delta", 0.0005)),
    )
    parser.add_argument(
        "--opponent",
        choices=("rule_based", "random", "mix"),
        default=str(defaults.get("opponent", "rule_based")),
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=CONFIG.get("max_episode_steps"),
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=int(defaults.get("epochs", 10)),
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=int(defaults.get("batch_size", 128)),
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=float(defaults.get("learning_rate", 0.0005)),
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=int(defaults.get("context_stride", 25)),
    )
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--device", default=CONFIG.get("device", "auto"))
    parser.add_argument("--max-windows", type=int, default=None)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    live = bool(defaults.get("live_generation", True)) and not args.static_data
    data_seed = (
        random.randrange(0, 2 ** 31)
        if args.random_data_seed
        else args.data_seed
    )
    dataset = None
    if not live:
        data_path = Path(args.data)
        if args.regenerate or not data_path.exists():
            dataset = generate_rule_bot_dataset(
                CONFIG,
                episodes=args.episodes,
                seed=data_seed,
                opponent=args.opponent,
                max_steps=args.max_steps,
                teacher_mistake_rate=CONFIG.get(
                    "teacher_mistake_rate", 0.0
                ),
                teacher_krips_miss_rate=CONFIG.get(
                    "teacher_krips_miss_rate", 0.0
                ),
                opponent_mistake_rate=CONFIG.get(
                    "opponent_mistake_rate", 0.1
                ),
                opponent_krips_miss_rate=CONFIG.get(
                    "opponent_krips_miss_rate", 0.1
                ),
            )
            data_path = save_rule_bot_dataset(data_path, dataset)
            print(
                f"Datensatz gespeichert: {data_path} "
                f"({len(dataset['actions'])} Zustaende)"
            )
        dataset = load_rule_bot_dataset(data_path)
    state_dir = Path(CONFIG["savestate_dir"])
    state_dir.mkdir(parents=True, exist_ok=True)
    primary = (
        Path(args.output)
        if args.output is not None
        else state_dir / CONFIG["target_nn_file_path"]
    )
    checkpoint_paths = [primary]
    if args.output is None:
        agent_name = str(CONFIG.get("agent", "dtqn")).strip().lower()
        checkpoint_paths.extend(
            [
                state_dir / CONFIG["target_nn_file_path"],
                state_dir / CONFIG["nn_file_path"],
                state_dir / f"Agent3_{agent_name}.txt",
                state_dir / f"Agent2_{agent_name}.txt",
            ]
        )
    checkpoint_paths = list(
        dict.fromkeys(path.resolve() for path in checkpoint_paths)
    )
    checkpoint_paths = [Path(path) for path in checkpoint_paths]
    result = pretrain_behavior_cloning(
        CONFIG,
        dataset,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        stride=args.stride,
        device=args.device,
        seed=args.seed,
        max_windows=args.max_windows,
        live_episodes=args.live_episodes_per_epoch if live else 0,
        validation_episodes=args.validation_episodes,
        data_seed=data_seed,
        opponent=args.opponent,
        early_stopping_patience=args.early_stopping_patience,
        min_delta=args.min_delta,
        checkpoint_paths=checkpoint_paths,
    )
    network = result["network"]
    state = {
        key: value.detach().cpu() for key, value in network.state_dict().items()
    }
    for path in checkpoint_paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        T.save(state, path)
    print(
        f"Checkpoint gespeichert: {checkpoint_paths[0]} "
        f"(Treffer {result['accuracy']:.4f}, Loss {result['loss']:.4f}, "
        f"beste Epoche {result['best_epoch']})"
    )


if __name__ == "__main__":
    main()
