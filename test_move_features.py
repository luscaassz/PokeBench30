
import numpy as np

from poke_env.battle import Move
from poke_env.data import GenData

from environments.observation_encoder import (
    encode_move
)


total = 0
errors = []


for generation in range(1, 10):

    data = GenData.from_gen(generation)

    generation_errors = []

    tested = 0

    for move_id in data.moves:

        try:

            move = Move(
                move_id=move_id,
                gen=generation
            )

            features = encode_move(
                move,
                active=None
            )

            assert features.shape == (30,)

            assert np.isfinite(features).all()

            tested += 1

        except Exception as error:

            generation_errors.append({

                "generation": generation,

                "move": move_id,

                "error": repr(error)

            })

    total += tested

    errors.extend(generation_errors)

    print(f"\n=== GENERATION {generation} ===")

    print(f"Valid moves: {tested}")

    print(f"Errors: {len(generation_errors)}")

    for error in generation_errors[:10]:

        print(error)


print("\n=== FINAL RESULTS ===")

print(f"Valid move entries: {total}")

print(f"Total errors: {len(errors)}")


if errors:

    print("\nValidation requires review.")

else:

    print("\nValidation: PASS")
