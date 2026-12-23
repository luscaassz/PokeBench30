"""Universal actions, with narrowly scoped recovery for missing move IDs."""
import logging
from functools import lru_cache
import numpy as np
from poke_env.battle import Move
from poke_env.environment import SinglesEnv
from poke_env.player.battle_order import DefaultBattleOrder

N_ACTIONS = 27
DEFAULT_ACTION = 26
ACTION_MAPPING_VERSION = '1.0.1'


def _missing_move(exc, order, battle):
    target = order.order
    return (isinstance(target, Move) and str(exc) == f'{target.id!r} is not in list'
            and battle.active_pokemon is not None
            and target.id in [m.id for m in battle.available_moves])


def _gimmick(order):
    return next((i for i, name in enumerate(('mega','z_move','dynamax','terastallize'), 1)
                 if getattr(order, name)), 0)


@lru_cache(maxsize=2048)
def _warn(tag, turn, role, available, slots):
    logging.getLogger(__name__).warning(
        'ACTION_MAPPING_RECOVERY battle=%s turn=%s side=%s available=%s recovered=%s',
        tag, turn, role, available, slots)


def get_action_orders(battle):
    entries = []
    missing = []
    for order in battle.valid_orders:
        if isinstance(order, DefaultBattleOrder):
            action = DEFAULT_ACTION
        else:
            try:
                action = int(SinglesEnv.order_to_action(order, battle, strict=True))
            except ValueError as exc:
                if not _missing_move(exc, order, battle):
                    raise
                action = None
                missing.append(order.order.id)
        entries.append((action, order))

    recovered = {}
    if missing:
        available = list(dict.fromkeys(m.id for m in battle.available_moves))
        if len(available) > 4:
            raise ValueError(f'Cannot represent {len(available)} distinct legal moves in four slots')
        # Reserve every slot used by a successfully converted legal move, across gimmicks.
        used = {}
        for action, order in entries:
            if action is None or not isinstance(order.order, Move):
                continue
            if not 6 <= action < 26:
                raise ValueError(f'Unexpected native move action {action}')
            slot = (action - 6) % 4
            move_id = order.order.id
            if slot in used and used[slot] != move_id:
                raise ValueError(f'Native move slot collision: {slot}')
            used[slot] = move_id
        for move_id in available:
            if move_id not in missing:
                continue
            if move_id in used.values():
                slot = next(i for i, m in used.items() if m == move_id)
            else:
                free = [i for i in range(4) if i not in used]
                if not free:
                    raise ValueError(f'No free move slot for {move_id}')
                preferred = available.index(move_id)
                slot = preferred if preferred in free else free[0]
                used[slot] = move_id
            recovered[move_id] = slot
        _warn(str(battle.battle_tag), getattr(battle,'turn',None),
              getattr(battle,'player_role',None), tuple(available), tuple(recovered.items()))

    orders = {}
    for action, order in entries:
        if action is None:
            action = 6 + recovered[order.order.id] + 4 * _gimmick(order)
        if not 0 <= action < N_ACTIONS:
            raise ValueError(f'Invalid action index: {action}')
        if action in orders and orders[action].message != order.message:
            raise ValueError(f'Action collision: {action}')
        orders[action] = order
    if not orders:
        raise RuntimeError(f'No valid actions: {battle.battle_tag}')
    return orders


def get_action_mask(battle):
    mask = np.zeros(N_ACTIONS, dtype=np.bool_)
    for action in get_action_orders(battle):
        mask[action] = True
    return mask


def action_to_order(action, battle):
    orders = get_action_orders(battle)
    action = int(action)
    if action not in orders:
        raise ValueError(f'Illegal action {action} in generation {battle.gen}')
    return orders[action]


def order_to_action(order, battle, fake=False, strict=True):
    # Existing native mappings are unchanged. Only a missing legal move ID
    # uses the same recovery map as the observation, mask and forward conversion.
    try:
        action = SinglesEnv.order_to_action(order, battle, fake=fake, strict=True)
    except ValueError as exc:
        if not _missing_move(exc, order, battle):
            raise
        matches = [i for i, legal in get_action_orders(battle).items()
                   if legal.message == order.message]
        if len(matches) != 1:
            raise ValueError(f'Expected one legal mapping for {order.message}, got {matches}') from exc
        action = matches[0]
    return np.int64(DEFAULT_ACTION if int(action) == -2 else action)
