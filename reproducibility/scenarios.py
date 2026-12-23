
import json
import hashlib
from pathlib import Path


MASTER_SEED = 20261211

SCHEMA_VERSION = "1.0"


def derive_digest(
    master_seed,
    generation,
    scenario_index,
    stream
):

    payload = (
        f"pokebench-v1:"
        f"{master_seed}:"
        f"{generation}:"
        f"{scenario_index}:"
        f"{stream}"
    )

    return hashlib.sha256(
        payload.encode("utf-8")
    ).digest()


def showdown_seed(
    master_seed,
    generation,
    scenario_index,
    stream
):

    digest = derive_digest(
        master_seed,
        generation,
        scenario_index,
        stream
    )

    return "sodium," + digest[:16].hex()


def python_seed(
    master_seed,
    generation,
    scenario_index,
    stream
):

    digest = derive_digest(
        master_seed,
        generation,
        scenario_index,
        stream
    )

    return int.from_bytes(
        digest[:4],
        byteorder="big"
    )


def create_scenario(
    generation,
    scenario_index,
    master_seed=MASTER_SEED
):

    if generation not in range(1, 10):
        raise ValueError("Invalid generation")

    if scenario_index < 0:
        raise ValueError("Invalid scenario index")

    args = (
        master_seed,
        generation,
        scenario_index
    )

    return {
        "schema_version": SCHEMA_VERSION,

        "scenario_id": (
            f"gen{generation}_"
            f"{scenario_index:06d}"
        ),

        "master_seed": master_seed,

        "generation": generation,

        "format": f"gen{generation}randombattle",

        "scenario_index": scenario_index,

        "battle_seed": showdown_seed(
            *args, "battle"
        ),

        "team_p1_seed": showdown_seed(
            *args, "team_p1"
        ),

        "team_p2_seed": showdown_seed(
            *args, "team_p2"
        ),

        "policy_seed": python_seed(
            *args, "policy"
        ),

        "opponent_seed": python_seed(
            *args, "opponent"
        )
    }


def generate_scenarios(
    n_scenarios=100,
    master_seed=MASTER_SEED
):

    return [
        create_scenario(
            generation,
            index,
            master_seed
        )

        for generation in range(1, 10)

        for index in range(n_scenarios)
    ]


def save_scenarios(scenarios, destination):

    destination = Path(destination)

    destination.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    destination.write_text(
        json.dumps(
            scenarios,
            indent=4,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )


if __name__ == "__main__":

    scenarios = generate_scenarios(
        n_scenarios=100
    )

    destination = (
        "data/scenarios/"
        "evaluation_v1.json"
    )

    save_scenarios(
        scenarios,
        destination
    )

    print("=== SCENARIO GENERATOR ===")

    print("Master seed:", MASTER_SEED)

    print("Generations:", 9)

    print("Scenarios:", len(scenarios))

    print("Saved to:", destination)

    print("\nExample scenario:\n")

    print(
        json.dumps(
            scenarios[0],
            indent=4
        )
    )
