
import numpy as np

from poke_env.battle import Move, Pokemon

from environments.action_space import (
    N_ACTIONS,
    get_action_orders
)


GLOBAL_FEATURES = 10

ACTION_FEATURES = 10

OBSERVATION_SIZE = (
    GLOBAL_FEATURES
    + N_ACTIONS * ACTION_FEATURES
)


def pokemon_hp(pokemon):

    if pokemon is None:
        return -1.0

    return float(pokemon.current_hp_fraction)


def pokemon_level(pokemon):

    if pokemon is None:
        return -1.0

    return pokemon.level / 100.0


def pokemon_status(pokemon):

    if pokemon is None:
        return -1.0

    return float(pokemon.status is not None)


def encode_battle(battle):

    active = battle.active_pokemon

    opponent = battle.opponent_active_pokemon

    # ==========================
    # GLOBAL BATTLE FEATURES
    # ==========================

    own_fainted = sum(
        pokemon.fainted
        for pokemon in battle.team.values()
    )

    opponent_fainted = sum(
        pokemon.fainted
        for pokemon in battle.opponent_team.values()
    )

    global_features = np.array([

        pokemon_hp(active),

        pokemon_hp(opponent),

        pokemon_level(active),

        pokemon_level(opponent),

        own_fainted / 6.0,

        opponent_fainted / 6.0,

        min(len(battle.opponent_team), 6) / 6.0,

        float(battle.force_switch),

        pokemon_status(active),

        pokemon_status(opponent)

    ], dtype=np.float32)

    # ==========================
    # ACTION FEATURES
    # ==========================

    action_features = np.zeros(
        (N_ACTIONS, ACTION_FEATURES),
        dtype=np.float32
    )

    orders = get_action_orders(battle)

    for action, order in orders.items():

        features = action_features[action]

        features[0] = 1.0

        target = order.order

        # Movement
        if isinstance(target, Move):

            move = target

            # Special protocol actions, not regular attacks
            if move.id in {"fight", "recharge"}:
                continue

            features[1] = (
                move.base_power / 250.0
            )

            features[2] = float(move.accuracy)

            if opponent is not None:

                features[3] = (
                    opponent.damage_multiplier(move)
                    / 4.0
                )

            else:

                features[3] = -1.0

            features[4] = (
                move.current_pp
                / max(move.max_pp, 1)
            )

            features[5] = (
                move.priority / 7.0
            )

            features[8] = float(
                move.category.name == "PHYSICAL"
            )

            features[9] = float(
                move.category.name == "SPECIAL"
            )

        # Pokemon switch
        elif isinstance(target, Pokemon):

            pokemon = target

            features[6] = pokemon_hp(pokemon)

            features[7] = (
                pokemon.base_stats["spe"]
                / 255.0
            )

    # ==========================
    # FINAL OBSERVATION
    # ==========================

    observation = np.concatenate([

        global_features,

        action_features.flatten()

    ]).astype(np.float32)

    if observation.shape != (OBSERVATION_SIZE,):

        raise ValueError(
            f"Invalid observation shape: "
            f"{observation.shape}"
        )

    if not np.isfinite(observation).all():

        raise ValueError(
            "Observation contains NaN or Infinity"
        )

    return observation
