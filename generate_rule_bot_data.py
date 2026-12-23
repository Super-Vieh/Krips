#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from Neuralnetwork_Stuff import CONFIG
from Neuralnetwork_Stuff.rule_bot_data import (
    generate_rule_bot_dataset,
    save_rule_bot_dataset,
)


def main() -> None:
    defaults = CONFIG.get("pretraining", {})
    parser = argparse.ArgumentParser(
        description="Generate offline behavior-cloning data from the rule-based bot."
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=int(defaults.get("episodes", 400)),
    )
    parser.add_argument(
        "--seed", type=int, default=int(defaults.get("seed", 100000))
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
        "--teacher-mistake-rate",
        type=float,
        default=float(CONFIG.get("teacher_mistake_rate", 0.0)),
    )
    parser.add_argument(
        "--teacher-krips-miss-rate",
        type=float,
        default=float(CONFIG.get("teacher_krips_miss_rate", 0.0)),
    )
    parser.add_argument(
        "--opponent-mistake-rate",
        type=float,
        default=float(CONFIG.get("opponent_mistake_rate", 0.1)),
    )
    parser.add_argument(
        "--opponent-krips-miss-rate",
        type=float,
        default=float(CONFIG.get("opponent_krips_miss_rate", 0.1)),
    )
    parser.add_argument(
        "--data",
        default=str(
            defaults.get("data_path", "Savestates/rule_bot_dataset.npz")
        ),
    )
    args = parser.parse_args()
    dataset = generate_rule_bot_dataset(
        CONFIG,
        episodes=args.episodes,
        seed=args.seed,
        opponent=args.opponent,
        max_steps=args.max_steps,
        teacher_mistake_rate=args.teacher_mistake_rate,
        teacher_krips_miss_rate=args.teacher_krips_miss_rate,
        opponent_mistake_rate=args.opponent_mistake_rate,
        opponent_krips_miss_rate=args.opponent_krips_miss_rate,
    )
    target = save_rule_bot_dataset(args.data, dataset)
    print(
        f"Datensatz gespeichert: {target} "
        f"({len(dataset['actions'])} Zustaende, "
        f"{len(dataset['episode_offsets']) - 1} Episoden)"
    )


if __name__ == "__main__":
    main()
