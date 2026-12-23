
import argparse
import random
import json
import torch
import numpy as np
import pandas as pd

from pathlib import Path
from datetime import datetime
from time import perf_counter

from scipy.stats import binomtest
from sb3_contrib import MaskablePPO

from poke_env.player import (
    RandomPlayer,
    MaxBasePowerPlayer,
    SimpleHeuristicsPlayer
)

from environments.universal_env import (
    MaskedPokemonEnv
)


OPPONENTS = {
    "random": RandomPlayer,
    "max_power": MaxBasePowerPlayer,
    "heuristic": SimpleHeuristicsPlayer
}


def evaluate(
    model_path,
    generation,
    opponent_name,
    n_battles,
    seed,
    deterministic
):

    model = MaskablePPO.load(
        str(model_path),
        device="cpu"
    )

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    env = MaskedPokemonEnv(
        generation=generation,
        opponent_class=OPPONENTS[opponent_name]
    )

    records = []

    start = perf_counter()

    try:

        for episode in range(n_battles):

            obs, info = env.reset(
                seed=seed + episode
            )

            terminated = False
            truncated = False

            episode_reward = 0.0
            steps = 0

            action_counts = np.zeros(
                env.action_space.n,
                dtype=int
            )

            while not (terminated or truncated):

                mask = env.action_masks()

                action, _ = model.predict(
                    obs,
                    action_masks=mask,
                    deterministic=deterministic
                )

                action = int(action.item())

                if not mask[action]:
                    raise RuntimeError(
                        f"Illegal action: {action}"
                    )

                action_counts[action] += 1

                obs, reward, terminated, truncated, info = (
                    env.step(action)
                )

                episode_reward += reward
                steps += 1

            record = {
                "model": model_path.stem,
                "model_path": str(model_path),
                "generation": generation,
                "opponent": opponent_name,
                "episode": episode + 1,
                "seed": seed + episode,
                "deterministic": deterministic,
                "result": info["result"],
                "reward": episode_reward,
                "steps": steps,
                "turns": info["turns"],
                "switch_actions": int(
                    action_counts[0:6].sum()
                ),
                "move_actions": int(
                    action_counts[6:10].sum()
                ),
                "mega_actions": int(
                    action_counts[10:14].sum()
                ),
                "z_move_actions": int(
                    action_counts[14:18].sum()
                ),
                "dynamax_actions": int(
                    action_counts[18:22].sum()
                ),
                "tera_actions": int(
                    action_counts[22:26].sum()
                ),
                "automatic_actions": int(
                    action_counts[26]
                )
            }

            records.append(record)

            if (episode + 1) % 20 == 0:

                print(
                    f"{model_path.stem} | "
                    f"Gen {generation} | "
                    f"{opponent_name} | "
                    f"{episode + 1}/{n_battles}"
                )

    finally:

        env.close()

    df = pd.DataFrame(records)

    wins = int((df["result"] == "win").sum())

    losses = int((df["result"] == "loss").sum())

    draws = int((df["result"] == "draw").sum())

    elapsed = perf_counter() - start

    ci = binomtest(
        wins,
        len(df)
    ).proportion_ci(
        confidence_level=0.95,
        method="wilson"
    )

    summary = {
        "model": model_path.stem,
        "generation": generation,
        "opponent": opponent_name,
        "deterministic": deterministic,
        "battles": len(df),
        "wins": wins,
        "losses": losses,
        "draws": draws,
        "win_rate": wins / len(df),
        "ci_low": ci.low,
        "ci_high": ci.high,
        "mean_reward": df["reward"].mean(),
        "mean_steps": df["steps"].mean(),
        "mean_turns": df["turns"].mean(),
        "elapsed_seconds": elapsed
    }

    print(
        f"\nRESULT | {model_path.stem} | "
        f"Gen {generation} | "
        f"{opponent_name} | "
        f"Win rate: {wins / len(df):.2%} | "
        f"W/D/L: {wins}/{draws}/{losses}\n"
    )

    return df, summary


def main(args):

    torch.set_num_threads(2)

    model_dir = Path(args.model_dir)

    models = [
        model_dir / "initial_model.zip",
        model_dir / "final_model.zip"
    ]

    for model in models:

        if not model.exists():
            raise FileNotFoundError(model)

    run_id = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    output_dir = (
        Path("results/evaluation") / run_id
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    config = vars(args)

    with open(
        output_dir / "config.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(config, file, indent=4)

    all_battles = []

    summaries = []

    for generation in args.gens:

        for model_path in models:

            for opponent_name in OPPONENTS:

                battles, summary = evaluate(
                    model_path=model_path,
                    generation=generation,
                    opponent_name=opponent_name,
                    n_battles=args.battles,
                    seed=args.seed,
                    deterministic=args.deterministic
                )

                all_battles.append(battles)

                summaries.append(summary)

                pd.concat(
                    all_battles,
                    ignore_index=True
                ).to_csv(
                    output_dir / "battles.csv",
                    index=False
                )

                pd.DataFrame(summaries).to_csv(
                    output_dir / "summary.csv",
                    index=False
                )

    summary_df = pd.DataFrame(summaries)

    print("\n=== EVALUATION SUMMARY ===\n")

    print(
        summary_df.round(4).to_string(index=False)
    )

    print(f"\nResults saved in: {output_dir}")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model-dir",
        required=True
    )

    parser.add_argument(
        "--gens",
        nargs="+",
        type=int,
        choices=range(1, 10),
        default=[1]
    )

    parser.add_argument(
        "--battles",
        type=int,
        default=100
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=2027
    )

    parser.add_argument(
        "--deterministic",
        action="store_true"
    )

    main(parser.parse_args())
