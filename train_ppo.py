
import argparse
import json
import torch

from pathlib import Path
from datetime import datetime
from time import perf_counter

from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import CheckpointCallback

from sb3_contrib import MaskablePPO

from poke_env.player import RandomPlayer

from environments.universal_env import MaskedPokemonEnv

from environments.observation_encoder import (
    OBSERVATION_SIZE,
    ENCODER_VERSION
)

from environments.action_space import N_ACTIONS


def train(generation, timesteps, seed):

    torch.set_num_threads(2)

    run_id = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    run_name = (
        f"ppo_gen{generation}_seed{seed}_{run_id}"
    )

    checkpoint_dir = Path("checkpoints") / run_name

    log_dir = Path("results/training") / run_name

    checkpoint_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    log_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    config = {

        "algorithm": "MaskablePPO",

        "generation": generation,

        "timesteps": timesteps,

        "seed": seed,

        "device": "cpu",

        "opponent": "RandomPlayer",

        "encoder_version": ENCODER_VERSION,

        "observation_size": OBSERVATION_SIZE,

        "action_space": N_ACTIONS,

        "learning_rate": 3e-4,

        "gamma": 0.99,

        "gae_lambda": 0.95,

        "n_steps": 2048,

        "batch_size": 128,

        "n_epochs": 10,

        "ent_coef": 0.01,

        "clip_range": 0.2

    }

    with open(
        log_dir / "config.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            config,
            file,
            indent=4
        )

    env = Monitor(

        MaskedPokemonEnv(
            generation=generation,
            opponent_class=RandomPlayer
        ),

        filename=str(log_dir / "monitor"),

        info_keywords=("result", "turns")
    )

    model = None

    try:

        model = MaskablePPO(

            policy="MlpPolicy",

            env=env,

            learning_rate=config["learning_rate"],

            gamma=config["gamma"],

            gae_lambda=config["gae_lambda"],

            n_steps=config["n_steps"],

            batch_size=config["batch_size"],

            n_epochs=config["n_epochs"],

            ent_coef=config["ent_coef"],

            clip_range=config["clip_range"],

            policy_kwargs={

                "net_arch": {

                    "pi": [256, 256],

                    "vf": [256, 256]

                }

            },

            verbose=1,

            seed=seed,

            device="cpu",

            tensorboard_log=str(log_dir / "tensorboard")
        )

        checkpoint_callback = CheckpointCallback(

            save_freq=8192,

            save_path=str(checkpoint_dir),

            name_prefix="ppo"
        )

        # Save untrained network for comparison
        model.save(
            str(checkpoint_dir / "initial_model")
        )

        print("\n=== TRAINING STARTED ===")

        print("Generation:", generation)

        print("Timesteps:", timesteps)

        print("Device:", model.device)

        print("Seed:", seed)

        start = perf_counter()

        model.learn(

            total_timesteps=timesteps,

            callback=checkpoint_callback,

            progress_bar=False
        )

        elapsed = perf_counter() - start

        model.save(
            str(checkpoint_dir / "final_model")
        )

        print("\n=== TRAINING FINISHED ===")

        print(
            f"Actual timesteps: {model.num_timesteps}"
        )

        print(
            f"Elapsed time: {elapsed:.2f}s"
        )

        print(
            f"Steps per second: "
            f"{model.num_timesteps / elapsed:.2f}"
        )

        print(
            f"Model saved in: {checkpoint_dir}"
        )

    except KeyboardInterrupt:

        if model is not None:

            model.save(
                str(checkpoint_dir / "interrupted_model")
            )

        print("Training interrupted.")

    finally:

        env.close()


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--gen",
        type=int,
        choices=range(1, 10),
        default=1
    )

    parser.add_argument(
        "--steps",
        type=int,
        default=32768
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )

    args = parser.parse_args()

    train(
        args.gen,
        args.steps,
        args.seed
    )
