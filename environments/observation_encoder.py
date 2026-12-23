
import numpy as np

from poke_env.battle import Move, Pokemon

from environments.action_space import (
    N_ACTIONS,
    get_action_orders
)

from environments.observation_encoder_v1 import (
    encode_battle as encode_v1
)


# ==========================================
# ENCODER CONFIGURATION
# ==========================================

ENCODER_VERSION = "2.0.1"

GLOBAL_FEATURES = 52

ACTION_FEATURES = 70

OBSERVATION_SIZE = (
    GLOBAL_FEATURES
    + N_ACTIONS * ACTION_FEATURES
)

STAT_KEYS = (
    "hp", "atk", "def",
    "spa", "spd", "spe"
)

BOOST_KEYS = (
    "atk", "def", "spa", "spd",
    "spe", "accuracy", "evasion"
)

STATUS_KEYS = (
    "BRN", "FRZ", "PAR", "PSN",
    "SLP", "TOX", "FNT"
)

PROTOCOL_MOVES = {
    "fight",
    "recharge"
}


# ==========================================
# POKEMON FEATURES
# ==========================================

def encode_pokemon(pokemon):

    # 1 presence indicator
    # 6 base stats
    # 7 stat boosts
    # 7 status indicators

    features = np.zeros(
        21,
        dtype=np.float32
    )

    if pokemon is None:
        return features

    features[0] = 1.0

    # Base stats
    stats = pokemon.base_stats

    for i, key in enumerate(STAT_KEYS):

        value = stats.get(key)

        # Generation I special stat fallback
        if value is None and key == "spd":
            value = stats.get("spa")

        features[1 + i] = (
            float(value) / 255.0
            if value is not None
            else -1.0
        )

    # Stat stages
    for i, key in enumerate(BOOST_KEYS):

        features[7 + i] = (
            pokemon.boosts.get(key, 0)
            / 6.0
        )

    # Status one-hot encoding
    status = pokemon.status

    if status is not None:

        status_name = status.name

        for i, key in enumerate(STATUS_KEYS):

            features[14 + i] = float(
                status_name == key
            )

    return features


# ==========================================
# MOVE FEATURES
# ==========================================

def safe_self_boost(move):

    try:
        return move.self_boost or {}

    except TypeError:

        entry = move.entry

        # Handle explicitly null self effects
        if (
            "self" in entry
            and entry["self"] is None
            and "selfBoost" not in entry
        ):
            return {}

        # Do not hide unrelated errors
        raise

def encode_move(move, active):

    features = np.zeros(
        30,
        dtype=np.float32
    )

    # Special protocol actions
    if move.id == "fight":

        features[28] = 1.0

        return features

    if move.id == "recharge":

        features[29] = 1.0

        return features

    # Same-type indicator (STAB proxy)
    if active is not None:

        features[0] = float(
            move.type in active.types
        )

    # Status category
    features[1] = float(
        move.category.name == "STATUS"
    )

    # Recovery and recoil
    features[2] = float(move.heal)

    features[3] = float(move.drain)

    features[4] = float(move.recoil)

    # Fixed damage
    damage = move.damage

    if isinstance(damage, (int, float)):

        features[5] = damage / 250.0

    elif damage == "level":

        features[6] = 1.0

    # Effects
    features[7] = float(
        move.status is not None
    )

    features[8] = float(
        bool(move.secondary)
    )

    features[9] = float(
        bool(move.is_protect_move)
    )

    features[10] = float(
        bool(move.self_destruct)
    )

    features[11] = float(
        bool(move.force_switch)
    )

    features[12] = float(
        bool(move.self_switch)
    )

    # Expected hits
    features[13] = (
        float(move.expected_hits) / 10.0
    )

    # Target stat modifications
    target_boosts = move.boosts or {}

    for i, key in enumerate(BOOST_KEYS):

        features[14 + i] = (
            target_boosts.get(key, 0)
            / 6.0
        )

    # User stat modifications
    self_boosts = safe_self_boost(move)

    for i, key in enumerate(BOOST_KEYS):

        features[21 + i] = (
            self_boosts.get(key, 0)
            / 6.0
        )

    return features


# ==========================================
# SWITCH FEATURES
# ==========================================

def encode_switch(pokemon, opponent):

    features = np.zeros(
        23,
        dtype=np.float32
    )

    # Pokemon stats, boosts and status
    features[:21] = encode_pokemon(
        pokemon
    )

    if opponent is None:

        features[21:] = -1.0

        return features

    # Maximum offensive type effectiveness
    offensive = [
        opponent.damage_multiplier(p_type)
        for p_type in pokemon.types
        if p_type is not None
    ]

    # Maximum incoming type effectiveness
    defensive = [
        pokemon.damage_multiplier(p_type)
        for p_type in opponent.types
        if p_type is not None
    ]

    features[21] = (
        max(offensive) / 4.0
        if offensive else -1.0
    )

    features[22] = (
        max(defensive) / 4.0
        if defensive else -1.0
    )

    return features


# ==========================================
# ACTION CATEGORY
# ==========================================

def encode_action_category(action):

    features = np.zeros(
        7,
        dtype=np.float32
    )

    if action < 6:
        features[0] = 1.0

    elif action < 10:
        features[1] = 1.0

    elif action < 14:
        features[2] = 1.0

    elif action < 18:
        features[3] = 1.0

    elif action < 22:
        features[4] = 1.0

    elif action < 26:
        features[5] = 1.0

    else:
        features[6] = 1.0

    return features


# ==========================================
# UNIVERSAL OBSERVATION
# ==========================================

def encode_battle(battle):

    active = battle.active_pokemon

    opponent = battle.opponent_active_pokemon

    # Preserve validated V1 features
    legacy = encode_v1(battle)

    legacy_global = legacy[:10]

    legacy_actions = legacy[10:].reshape(
        N_ACTIONS,
        10
    )

    # Global state: 52 features
    global_features = np.concatenate([

        legacy_global,

        encode_pokemon(active),

        encode_pokemon(opponent)

    ])

    # Action state: 27 x 70 features
    action_features = np.zeros(

        (N_ACTIONS, ACTION_FEATURES),

        dtype=np.float32
    )

    action_features[:, :10] = legacy_actions

    orders = get_action_orders(battle)

    for action, order in orders.items():

        target = order.order

        features = action_features[action]

        # Explicit action category
        features[63:70] = (
            encode_action_category(action)
        )

        # Move characteristics
        if isinstance(target, Move):

            features[10:40] = encode_move(
                target,
                active
            )

        # Switch characteristics
        elif isinstance(target, Pokemon):

            features[40:63] = encode_switch(
                target,
                opponent
            )

    observation = np.concatenate([

        global_features,

        action_features.flatten()

    ]).astype(np.float32)

    # Validation
    if observation.shape != (
        OBSERVATION_SIZE,
    ):

        raise ValueError(
            f"Invalid observation shape: "
            f"{observation.shape}"
        )

    if not np.isfinite(observation).all():

        raise ValueError(
            "Observation contains NaN or Infinity"
        )

    return observation
