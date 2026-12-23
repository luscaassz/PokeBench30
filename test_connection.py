import asyncio
from time import perf_counter
from poke_env.player import RandomPlayer

async def test_generation(generation, n_battles=10):

    battle_format = f"gen{generation}randombattle"

    player_1 = RandomPlayer(
        battle_format=battle_format,
        max_concurrent_battles=1
    )

    player_2 = RandomPlayer(
        battle_format=battle_format,
        max_concurrent_battles=1
    )

    print(f"Testing {battle_format} for generation {generation}...")

    start = perf_counter()

    try:
        await player_1.battle_against(
            player_2, 
            n_battles=n_battles
        )

        elapsed = perf_counter() - start

        print(f"Finished battles: {player_1.n_finished_battles}")
        print(f"Player 1 wins: {player_1.n_won_battles}")
        print(f"Player 2 wins: {player_2.n_won_battles}")

        win_rate = (player_1.n_won_battles / player_1.n_finished_battles)*100

        print(f"Win rate for player 1: {win_rate:.2f}%")
        print(f"Elapsed time: {elapsed:.2f} seconds")
        print(f"Battles per second: {n_battles / elapsed:.2f}")

    finally:
        await player_1.ps_client.stop_listening()
        await player_2.ps_client.stop_listening()

async def main():

    await test_generation(1)
    await test_generation(9)

if __name__ == "__main__":
    asyncio.run(main())