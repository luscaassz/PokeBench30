
import numpy as np

from collections import Counter

from environments.universal_env import (
    MaskedPokemonEnv
)


GENERATIONS = [1, 9]

N_EPISODES = 20

SEED = 42


def test_environment(generation):

    env = MaskedPokemonEnv(
        generation=generation
    )

    rng = np.random.default_rng(SEED)

    results = Counter()

    total_steps = 0

    print(f"\n=== GENERATION {generation} ===")

    print("Observation space:", env.observation_space)

    print("Action space:", env.action_space)

    try:

        for episode in range(N_EPISODES):

            obs, info = env.reset(
                seed=SEED + episode
            )

            terminated = False

            truncated = False

            episode_reward = 0.0

            steps = 0

            while not (terminated or truncated):

                mask = env.action_masks()

                legal_actions = np.flatnonzero(mask)

                action = int(
                    rng.choice(legal_actions)
                )

                obs, reward, terminated, truncated, info = (
                    env.step(action)
                )

                assert env.observation_space.contains(obs)

                assert np.isfinite(reward)

                episode_reward += reward

                steps += 1

            result = info["result"]

            results[result] += 1

            total_steps += steps

            print(
                f"Episode {episode + 1:02d} | "
                f"Result: {result:4s} | "
                f"Reward: {episode_reward:+.3f} | "
                f"Steps: {steps} | "
                f"Turns: {info['turns']}"
            )

        print("\nResults:", dict(results))

        print("Total transitions:", total_steps)

        print("Validation: PASS")

    finally:

        env.close()


if __name__ == "__main__":

    for generation in GENERATIONS:

        test_environment(generation)
