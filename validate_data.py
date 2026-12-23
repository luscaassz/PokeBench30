
from pathlib import Path
import pandas as pd


DATA_DIR = Path("data/raw/20261211_124136")

GENERATIONS = [1, 9]


for generation in GENERATIONS:

    print(f"\n=== GENERATION {generation} ===")

    battles = pd.read_csv(
        DATA_DIR / f"gen{generation}_battles.csv"
    )

    decisions = pd.read_csv(
        DATA_DIR / f"gen{generation}_decisions.csv"
    )

    checks = {
        "Correct number of battles":
            len(battles) == 100,

        "Unique battle IDs":
            battles["battle_id"].is_unique,

        "Unique decision IDs":
            decisions["decision_id"].is_unique,

        "Valid battle references":
            decisions["battle_id"].isin(
                battles["battle_id"]
            ).all(),

        "All battles have decisions":
            battles["battle_id"].isin(
                decisions["battle_id"]
            ).all(),

        "Valid battle results":
            battles["result"].isin(
                ["win", "loss", "draw"]
            ).all(),

        "Valid Pokemon HP":
            decisions["pokemon_hp"].dropna()
            .between(0, 1).all(),

        "Valid opponent HP":
            decisions["opponent_hp"].dropna()
            .between(0, 1).all(),

        "Non-negative turns":
            decisions["turn"].ge(0).all(),

        "Recorded actions":
            decisions["selected_action"].notna().all()
    }

    for name, passed in checks.items():
        status = "PASS" if passed else "FAIL"
        print(f"[{status}] {name}")

    print("\nBattle results:")
    print(battles["result"].value_counts())

    print("\nTurn statistics:")
    print(battles["turns"].describe())

    print("\nDecisions per battle:")
    print(
        decisions.groupby("battle_id")
        .size()
        .describe()
    )

    print("\nMissing values:")
    print(decisions.isna().sum())

    print(
        f"\nValidation: "
        f"{sum(checks.values())}/{len(checks)}"
    )
