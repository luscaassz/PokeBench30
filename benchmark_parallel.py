
import asyncio
import random
import pandas as pd

from pathlib import Path
from time import perf_counter
from datetime import datetime

from poke_env.player import RandomPlayer


GENERATIONS = [1, 9]

CONCURRENCIES = [1, 2, 4, 8, 16, 32]

N_BATTLES = 100

REPETITIONS = 3

RUN_ID = datetime.now().strftime("%Y%m%d_%H%M%S")

OUTPUT_DIR = Path("results/benchmarks") / RUN_ID

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


async def benchmark(generation, concurrency, repetition):

    battle_format = f"gen{generation}randombattle"

    player = RandomPlayer(
        battle_format=battle_format,
        max_concurrent_battles=concurrency
    )

    opponent = RandomPlayer(
        battle_format=battle_format,
        max_concurrent_battles=concurrency
    )

    try:

        start = perf_counter()

        await player.battle_against(
            opponent,
            n_battles=N_BATTLES
        )

        elapsed = perf_counter() - start

        finished = player.n_finished_battles

        if finished != N_BATTLES:
            raise RuntimeError(
                f"Expected {N_BATTLES} battles, "
                f"but finished {finished}"
            )

        turns = sum(
            battle.turn
            for battle in player.battles.values()
            if battle.finished
        )

        result = {
            "generation": generation,
            "concurrency": concurrency,
            "repetition": repetition,
            "battles": finished,
            "elapsed_seconds": elapsed,
            "battles_per_second": finished / elapsed,
            "total_turns": turns,
            "turns_per_second": turns / elapsed,
            "wins": player.n_won_battles
        }

        print(
            f"Gen {generation} | "
            f"Concurrency {concurrency:2d} | "
            f"Rep {repetition} | "
            f"{finished / elapsed:.2f} battles/s | "
            f"{elapsed:.2f}s"
        )

        return result

    finally:

        await player.ps_client.stop_listening()
        await opponent.ps_client.stop_listening()


async def main():

    records = []

    rng = random.Random(42)

    # Warm-up: not included in the final results
    print("Warming up simulator...")

    for generation in GENERATIONS:
        await benchmark(generation, 1, 0)

    print("\nStarting benchmark...\n")

    for repetition in range(1, REPETITIONS + 1):

        conditions = [
            (generation, concurrency)
            for generation in GENERATIONS
            for concurrency in CONCURRENCIES
        ]

        rng.shuffle(conditions)

        for generation, concurrency in conditions:

            result = await benchmark(
                generation,
                concurrency,
                repetition
            )

            records.append(result)

            # Save after every completed test
            pd.DataFrame(records).to_csv(
                OUTPUT_DIR / "benchmark_raw.csv",
                index=False
            )

    df = pd.DataFrame(records)

    summary = df.groupby(
        ["generation", "concurrency"]
    ).agg(
        mean_bps=("battles_per_second", "mean"),
        std_bps=("battles_per_second", "std"),
        mean_tps=("turns_per_second", "mean"),
        mean_time=("elapsed_seconds", "mean")
    ).reset_index()

    baseline = summary[
        summary["concurrency"] == 1
    ].set_index("generation")["mean_bps"]

    summary["speedup"] = (
        summary["mean_bps"]
        / summary["generation"].map(baseline)
    )

    summary.to_csv(
        OUTPUT_DIR / "benchmark_summary.csv",
        index=False
    )

    print("\n=== BENCHMARK SUMMARY ===\n")

    print(summary.round(3).to_string(index=False))

    print("\n=== BEST CONFIGURATIONS ===\n")

    best = summary.loc[
        summary.groupby("generation")["mean_bps"].idxmax()
    ]

    print(best.round(3).to_string(index=False))

    print(f"\nResults saved in: {OUTPUT_DIR}")


if __name__ == "__main__":
    asyncio.run(main())
