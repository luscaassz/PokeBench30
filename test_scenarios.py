
from reproducibility.scenarios import (
    create_scenario,
    generate_scenarios
)


first = generate_scenarios(100)

second = generate_scenarios(100)


# Test 1: reproducibility

assert first == second

print("Reproducibility: PASS")


# Test 2: scenario count

assert len(first) == 900

print("Scenario count: PASS")


# Test 3: unique identifiers

ids = [
    s["scenario_id"]
    for s in first
]

assert len(ids) == len(set(ids))

print("Unique scenario IDs: PASS")


# Test 4: simulator seed uniqueness

seeds = []

for scenario in first:

    for key in (
        "battle_seed",
        "team_p1_seed",
        "team_p2_seed"
    ):

        seed = scenario[key]

        assert seed.startswith("sodium,")

        assert len(seed.split(",")[1]) == 32

        seeds.append(seed)


assert len(seeds) == len(set(seeds))

print("Unique simulator seeds: PASS")


# Test 5: master seed sensitivity

a = create_scenario(
    generation=1,
    scenario_index=0,
    master_seed=42
)

b = create_scenario(
    generation=1,
    scenario_index=0,
    master_seed=43
)

assert a["battle_seed"] != b["battle_seed"]

assert a["team_p1_seed"] != b["team_p1_seed"]

assert a["team_p2_seed"] != b["team_p2_seed"]

print("Master seed sensitivity: PASS")


# Test 6: individual scenario retrieval

for scenario in first:

    recovered = create_scenario(

        generation=scenario["generation"],

        scenario_index=scenario["scenario_index"],

        master_seed=scenario["master_seed"]
    )

    assert recovered == scenario


print("Independent scenario retrieval: PASS")


print("\n=== FINAL VALIDATION ===")

print("Scenarios:", len(first))

print("Simulator seeds:", len(seeds))

print("Validation: PASS")
