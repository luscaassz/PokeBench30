import asyncio
import pandas as pd

from pathlib import Path
from datetime import datetime
from time import perf_counter

from poke_env.player import RandomPlayer
from agents.tracked_random import TrackedRandomPlayer


GENERATIONS = [1, 9]

N_BATTLES = 100

CONCURRENT_BATTLES = 1

RUN_ID = datetime.now().strftime("%Y%m%d_%H%M%S")

OUTPUT_DIR = Path("data/raw") / RUN_ID

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


async def run_experiment(generation):

    battle_format = f"gen{generation}randombattle"

    player = TrackedRandomPlayer(
        battle_format=battle_format,
        max_concurrent_battles=CONCURRENT_BATTLES
    )

    opponent = RandomPlayer(
        battle_format=battle_format,
        max_concurrent_battles=CONCURRENT_BATTLES
    )

    print(f"\nRunning Generation {generation}")

    start = perf_counter()

    try:

        await player.battle_against(
            opponent,
            n_battles=N_BATTLES
        )

        elapsed = perf_counter() - start

        battle_records = []

        for battle_id, battle in player.battles.items():

            if not battle.finished:
                continue

            if battle.won:
                result = "win"
            elif battle.lost:
                result = "loss"
            else:
                result = "draw"

            record = {
                "run_id": RUN_ID,
                "generation": generation,
                "battle_id": battle_id,
                "agent": "random",
                "opponent": "random",
                "result": result,
                "turns": battle.turn,

                "team_size": len(battle.team),

                "surviving_pokemon": sum(
                    not pokemon.fainted
                    for pokemon in battle.team.values()
                ),

                "remaining_team_hp": sum(
                    pokemon.current_hp_fraction
                    for pokemon in battle.team.values()
                )
            }

            battle_records.append(record)

        battles_df = pd.DataFrame(battle_records)

        decisions_df = pd.DataFrame(
            player.decision_records
        )

        decisions_df["generation"] = generation

        decisions_df["run_id"] = RUN_ID

        battles_df.to_csv(
            OUTPUT_DIR / f"gen{generation}_battles.csv",
            index=False
        )

        decisions_df.to_csv(
            OUTPUT_DIR / f"gen{generation}_decisions.csv",
            index=False
        )

        wins = player.n_won_battles

        finished = player.n_finished_battles

        print(f"Finished battles: {finished}")
        print(f"Wins: {wins}")
        print(f"Win rate: {wins / finished:.2%}")

        print(
            f"Decisions recorded: {len(decisions_df)}"
        )

        print(f"Elapsed time: {elapsed:.2f}s")

        print(
            f"Battles per second: {finished / elapsed:.2f}"
        )

        print(f"Saved results in: {OUTPUT_DIR}")

    finally:

        await player.ps_client.stop_listening()

        await opponent.ps_client.stop_listening()


async def main():

    for generation in GENERATIONS:

        await run_experiment(generation)


if __name__ == "__main__":

    asyncio.run(main())
