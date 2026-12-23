
import numpy as np

from collections import Counter

from poke_env.player import RandomPlayer

from environments.action_space import (
    get_action_orders,
    get_action_mask
)

from environments.observation_encoder import (
    encode_battle,
    OBSERVATION_SIZE
)


class UniversalRandomPlayer(RandomPlayer):

    def __init__(self, *args, seed=42, **kwargs):

        super().__init__(*args, **kwargs)

        self.rng = np.random.default_rng(seed)

        self.total_decisions = 0

        self.valid_decisions = 0

        self.errors = []

        self.action_counts = Counter()

        self.legal_actions_total = 0

    def choose_move(self, battle):

        self.total_decisions += 1

        try:

            observation = encode_battle(battle)

            mask = get_action_mask(battle)

            orders = get_action_orders(battle)

            assert observation.shape == (
                OBSERVATION_SIZE,
            )

            legal_actions = np.flatnonzero(mask)

            assert len(legal_actions) > 0

            # Validate against the native orders
            native = {
                order.message
                for order in battle.valid_orders
            }

            encoded = {
                order.message
                for order in orders.values()
            }

            assert native == encoded

            action = int(
                self.rng.choice(legal_actions)
            )

            order = orders[action]

            self.action_counts[action] += 1

            self.legal_actions_total += len(
                legal_actions
            )

            self.valid_decisions += 1

            return order

        
        except Exception as error:

            import traceback

            self.errors.append({

                "battle_id": battle.battle_tag,

                "turn": battle.turn,

                "generation": battle.gen,

                "active_pokemon": (
                    battle.active_pokemon.species
                    if battle.active_pokemon
                    else None
                ),

                "available_moves": [
                    move.id
                    for move in battle.available_moves
                ],

                "available_orders": [
                    order.message
                    for order in battle.valid_orders
                ],

                "error": repr(error),

                "traceback": traceback.format_exc()

            })

            return super().choose_move(battle)

