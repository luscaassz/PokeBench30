
import json
import hashlib
import subprocess

from pathlib import Path

from reproducibility.scenarios import (
    create_scenario
)


SHOWDOWN_DIR = (
    Path(__file__).resolve().parent.parent
    / "pokemon-showdown"
)

OUTPUT_DIR = Path(
    "results/reproducibility"
)

N_SCENARIOS = 5


def generate_team(battle_format, seed):

    result = subprocess.run(

        [
            "node",
            "pokemon-showdown",
            "generate-team",
            battle_format,
            seed
        ],

        cwd=SHOWDOWN_DIR,

        capture_output=True,

        text=True,

        check=True,

        timeout=120,

        encoding="utf-8"
    )

    team = result.stdout.strip()

    if not team:

        raise RuntimeError(
            "Showdown returned an empty team"
        )

    return team


def fingerprint(team):

    return hashlib.sha256(
        team.encode("utf-8")
    ).hexdigest()


def main():

    if not SHOWDOWN_DIR.exists():

        raise FileNotFoundError(
            f"Showdown not found: {SHOWDOWN_DIR}"
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    results = []

    for generation in range(1, 10):

        print(
            f"\n=== GENERATION {generation} ==="
        )

        for index in range(N_SCENARIOS):

            scenario = create_scenario(
                generation,
                index
            )

            battle_format = scenario["format"]

            p1_seed = scenario["team_p1_seed"]

            p2_seed = scenario["team_p2_seed"]

            # Generate player 1 twice
            team_p1_a = generate_team(
                battle_format,
                p1_seed
            )

            team_p1_b = generate_team(
                battle_format,
                p1_seed
            )

            # Generate player 2 twice
            team_p2_a = generate_team(
                battle_format,
                p2_seed
            )

            team_p2_b = generate_team(
                battle_format,
                p2_seed
            )

            p1_reproducible = (
                team_p1_a == team_p1_b
            )

            p2_reproducible = (
                team_p2_a == team_p2_b
            )

            different_teams = (
                team_p1_a != team_p2_a
            )

            record = {
                **scenario,

                "p1_reproducible": p1_reproducible,

                "p2_reproducible": p2_reproducible,

                "different_teams": different_teams,

                "team_p1": team_p1_a,

                "team_p2": team_p2_a,

                "team_p1_hash": fingerprint(
                    team_p1_a
                ),

                "team_p2_hash": fingerprint(
                    team_p2_a
                )
            }

            results.append(record)

            print(

                f"Scenario {index:02d} | "

                f"P1: {'PASS' if p1_reproducible else 'FAIL'} | "

                f"P2: {'PASS' if p2_reproducible else 'FAIL'} | "

                f"Different teams: {different_teams}"
            )

        # Save incrementally

        destination = (
            OUTPUT_DIR
            / "team_seed_validation.json"
        )

        destination.write_text(

            json.dumps(
                results,
                indent=4
            ),

            encoding="utf-8"
        )

    passed = sum(

        r["p1_reproducible"]

        and r["p2_reproducible"]

        for r in results
    )

    print("\n=== FINAL VALIDATION ===")

    print("Scenarios tested:", len(results))

    print("Scenarios passed:", passed)

    print(
        "Team generations:",
        len(results) * 4
    )

    print(
        "Validation:",
        "PASS" if passed == len(results)
        else "FAIL"
    )

    print("Results saved to:", destination)


if __name__ == "__main__":

    main()
