
import asyncio
import json
import platform
import subprocess
import pandas as pd

from pathlib import Path
from datetime import datetime
from time import perf_counter
from importlib.metadata import version

from poke_env.player import (
    RandomPlayer,
    MaxBasePowerPlayer,
    SimpleHeuristicsPlayer
)


# ==========================================
# EXPERIMENT CONFIGURATION
# ==========================================

GENERATIONS = list(range(1, 10))

N_BATTLES = 20

CONCURRENCY = {
    1: 8,
    2: 4,
    3: 4,
    4: 4,
    5: 4,
    6: 4,
    7: 4,
    8: 4,
    9: 4
}

AGENTS = {
    "random": RandomPlayer,
    "max_power": MaxBasePowerPlayer,
    "heuristic": SimpleHeuristicsPlayer
}

MATCHUPS = [
    ("random", "random"),
    ("max_power", "random"),
    ("heuristic", "random"),
    ("heuristic", "max_power")
]

RUN_ID = datetime.now().strftime(
    "%Y%m%d_%H%M%S"
)

OUTPUT_DIR = (
    Path("results/tournaments") / RUN_ID
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ==========================================
# EXPERIMENT METADATA
# ==========================================

def save_metadata():

    try:
        commit = subprocess.check_output(
            [
                "git",
                "-C",
                "../pokemon-showdown",
                "rev-parse",
                "HEAD"
            ],
            text=True
        ).strip()

    except (
        subprocess.CalledProcessError,
        FileNotFoundError
    ):
        commit = None

    metadata = {
        "run_id": RUN_ID,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "poke_env_version": version("poke-env"),
        "showdown_commit": commit,
        "generations": GENERATIONS,
        "battles_per_matchup": N_BATTLES,
        "concurrency": CONCURRENCY,
        "matchups": MATCHUPS
    }

    with open(
        OUTPUT_DIR / "metadata.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metadata,
            file,
            indent=4
        )


# ==========================================
# INDIVIDUAL MATCHUP
# ==========================================

async def run_matchup(
    generation,
    agent_a,
    agent_b
):

    battle_format = (
        f"gen{generation}randombattle"
    )

    concurrency = CONCURRENCY[generation]

    player_a = AGENTS[agent_a](
        battle_format=battle_format,
        max_concurrent_battles=concurrency
    )

    player_b = AGENTS[agent_b](
        battle_format=battle_format,
        max_concurrent_battles=concurrency
    )

    try:

        start = perf_counter()

        await asyncio.wait_for(
            player_a.battle_against(
                player_b,
                n_battles=N_BATTLES
            ),
            timeout=300
        )

        elapsed = perf_counter() - start

        records = []

        for battle_id, battle in (
            player_a.battles.items()
        ):

            if not battle.finished:
                continue

            if battle.won:
                result = "win"

            elif battle.lost:
                result = "loss"

            else:
                result = "draw"

            records.append({
                "run_id": RUN_ID,
                "generation": generation,
                "battle_format": battle_format,
                "battle_id": battle_id,
                "agent_a": agent_a,
                "agent_b": agent_b,
                "result_a": result,
                "turns": battle.turn
            })

        finished = len(records)

        if finished != N_BATTLES:

            raise RuntimeError(
                f"Expected {N_BATTLES} battles, "
                f"but finished {finished}"
            )

        wins = sum(
            r["result_a"] == "win"
            for r in records
        )

        losses = sum(
            r["result_a"] == "loss"
            for r in records
        )

        draws = finished - wins - losses

        summary = {
            "generation": generation,
            "agent_a": agent_a,
            "agent_b": agent_b,
            "battles": finished,
            "wins": wins,
            "losses": losses,
            "draws": draws,
            "win_rate": wins / finished,
            "mean_turns": sum(
                r["turns"] for r in records
            ) / finished,
            "elapsed_seconds": elapsed,
            "battles_per_second": (
                finished / elapsed
            )
        }

        print(
            f"Gen {generation} | "
            f"{agent_a:10s} vs "
            f"{agent_b:10s} | "
            f"Win rate: "
            f"{wins / finished:6.1%} | "
            f"W/D/L: {wins}/{draws}/{losses} | "
            f"{finished / elapsed:.2f} battles/s"
        )

        return records, summary

    finally:

        await player_a.ps_client.stop_listening()

        await player_b.ps_client.stop_listening()


# ==========================================
# FULL TOURNAMENT
# ==========================================

async def main():

    save_metadata()

    all_battles = []

    all_summaries = []

    failures = []

    for generation in GENERATIONS:

        print(
            f"\n=== GENERATION {generation} ==="
        )

        for agent_a, agent_b in MATCHUPS:

            try:

                records, summary = await run_matchup(
                    generation,
                    agent_a,
                    agent_b
                )

                all_battles.extend(records)

                all_summaries.append(summary)

                pd.DataFrame(all_battles).to_csv(
                    OUTPUT_DIR / "battles.csv",
                    index=False
                )

                pd.DataFrame(all_summaries).to_csv(
                    OUTPUT_DIR / "summary.csv",
                    index=False
                )

            except Exception as error:

                print(
                    f"ERROR | Gen {generation} | "
                    f"{agent_a} vs {agent_b} | "
                    f"{error!r}"
                )

                failures.append({
                    "generation": generation,
                    "agent_a": agent_a,
                    "agent_b": agent_b,
                    "error": repr(error)
                })

                pd.DataFrame(failures).to_csv(
                    OUTPUT_DIR / "failures.csv",
                    index=False
                )

    print("\n=== TOURNAMENT COMPLETED ===")

    print(
        f"Successful matchups: "
        f"{len(all_summaries)}"
    )

    print(
        f"Failed matchups: {len(failures)}"
    )

    print(
        f"Total completed battles: "
        f"{len(all_battles)}"
    )

    print(f"Results saved in: {OUTPUT_DIR}")


if __name__ == "__main__":

    asyncio.run(main())
