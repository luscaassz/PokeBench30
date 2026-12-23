
import asyncio
import json

from pathlib import Path

from poke_env.player import RandomPlayer

from agents.universal_random import (
    UniversalRandomPlayer
)

from environments.action_space import N_ACTIONS

from environments.observation_encoder import (
    OBSERVATION_SIZE
)


GENERATIONS = list(range(1, 10))

N_BATTLES = 100


async def test_generation(generation):

    battle_format = (
        f"gen{generation}randombattle"
    )

    player = UniversalRandomPlayer(

        battle_format=battle_format,

        max_concurrent_battles=1,

        seed=42
    )

    opponent = RandomPlayer(

        battle_format=battle_format,

        max_concurrent_battles=1
    )

    try:

        await asyncio.wait_for(

            player.battle_against(
                opponent,
                n_battles=N_BATTLES
            ),

            timeout=300
        )

        total = player.total_decisions

        errors = len(player.errors)

        valid = player.valid_decisions

        passed = (
            errors == 0
            and total > 0
            and total == valid
            and player.n_finished_battles == N_BATTLES
        )

        print(f"\n=== GENERATION {generation} ===")

        print(
            f"Observation size: {OBSERVATION_SIZE}"
        )

        print(
            f"Action space size: {N_ACTIONS}"
        )

        print(
            f"Finished battles: "
            f"{player.n_finished_battles}"
        )

        print(f"Total decisions: {total}")

        print(f"Valid decisions: {valid}")

        print(f"Errors: {errors}")

        print(
            f"Win rate: "
            f"{player.n_won_battles / N_BATTLES:.2%}"
        )

        print(
            f"Mean legal actions: "
            f"{player.legal_actions_total / max(valid, 1):.2f}"
        )

        print(
            f"Actions used: "
            f"{sorted(player.action_counts.keys())}"
        )

        print(
            f"Validation: "
            f"{'PASS' if passed else 'FAIL'}"
        )

        if errors:

            print("\nFirst errors:")

            for error in player.errors[:5]:

                print(error)

        return {

            "generation": generation,

            "finished_battles":
                player.n_finished_battles,

            "total_decisions": total,

            "valid_decisions": valid,

            "passed": passed,

            "action_counts":
                dict(player.action_counts),

            "errors": player.errors

        }

    finally:

        await player.ps_client.stop_listening()

        await opponent.ps_client.stop_listening()


async def main():

    results = []

    output = Path("results/universal_validation.json")

    output.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    for generation in GENERATIONS:

        try:

            result = await test_generation(
                generation
            )

        except Exception as error:

            result = {
                "generation": generation,
                "passed": False,
                "error": repr(error)
            }

            print(result)

        results.append(result)

        with output.open(
            "w", encoding="utf-8"
        ) as file:

            json.dump(
                results,
                file,
                indent=4
            )

    passed = sum(
        result["passed"]
        for result in results
    )

    print("\n=== FINAL VALIDATION ===")

    print(
        f"Generations passed: "
        f"{passed}/{len(GENERATIONS)}"
    )

    if passed != len(GENERATIONS):

        raise SystemExit(1)


if __name__ == "__main__":

    asyncio.run(main())
