"""Regression test with real poke-env classes, or --mock for offline development."""
import sys,types
from types import SimpleNamespace as S
if '--mock' in sys.argv:
    class Move:
        def __init__(self,id,gen=9): self.id=id
    class SingleBattleOrder:
        def __init__(self,order,**kw):
            self.order=order
            for k in ('mega','z_move','dynamax','terastallize'): setattr(self,k,kw.get(k,False))
        @property
        def message(self): return str(getattr(self.order,'id',self.order))+str([self.mega,self.z_move,self.dynamax,self.terastallize])
    class DefaultBattleOrder(SingleBattleOrder):
        def __init__(self): super().__init__('default')
    class SinglesEnv:
        @staticmethod
        def order_to_action(o,b,**kw):
            if isinstance(o,DefaultBattleOrder): return -2
            if o.message not in [x.message for x in b.valid_orders]: raise ValueError('not legal')
            a=[m.id for m in b.available_moves]; k=list(b.active_pokemon.moves)[:4]
            ids=a if len(a)==1 and a[0] not in k else k
            return 6+ids.index(o.order.id)+4*next((i for i,x in enumerate((o.mega,o.z_move,o.dynamax,o.terastallize),1) if x),0)
    for name,attrs in [('poke_env',{}),('poke_env.battle',{'Move':Move}),('poke_env.environment',{'SinglesEnv':SinglesEnv}),('poke_env.player',{}),('poke_env.player.battle_order',{'DefaultBattleOrder':DefaultBattleOrder,'SingleBattleOrder':SingleBattleOrder})]:
        mod=types.ModuleType(name);mod.__dict__.update(attrs);sys.modules[name]=mod
else:
    from poke_env.battle import Move
    from poke_env.environment import SinglesEnv
    from poke_env.player.battle_order import SingleBattleOrder,DefaultBattleOrder
from environments.action_space import get_action_orders,get_action_mask,action_to_order,order_to_action

def battle(known,avail,tera=True):
    moves=[Move(x,gen=9) for x in avail]
    orders=[SingleBattleOrder(m) for m in moves]
    if tera: orders += [SingleBattleOrder(m,terastallize=True) for m in moves]
    return S(active_pokemon=S(moves={x:Move(x,gen=9) for x in known}),available_moves=moves,valid_orders=orders,battle_tag='regression',player_username='test',player_role='p1',turn=1,gen=9)

def check(b):
    d=get_action_orders(b)
    assert set(o.message for o in d.values())==set(o.message for o in b.valid_orders)
    assert set(get_action_mask(b).nonzero()[0])==set(d)
    for i,o in d.items():
        assert order_to_action(o,b)==i
        assert action_to_order(i,b).message==o.message
    return d
known=['protect','psychic','rest','surf']
b=battle(known,['psychic','surf']);d=check(b)
assert list(d)==[7,9,23,25]
assert all(i==SinglesEnv.order_to_action(o,b,strict=True) for i,o in d.items())
b=battle(known,['psychic','storedpower','surf']);d=check(b)
assert d[7].order.id=='psychic' and d[9].order.id=='surf'
assert any(o.order.id=='storedpower' for o in d.values())
assert next(i for i,o in d.items() if o.order.id=='storedpower' and not o.terastallize)+16==next(i for i,o in d.items() if o.order.id=='storedpower' and o.terastallize)
b=battle(known,['storedpower','calmmind','recover','dazzlinggleam']);check(b)
b=battle(known,['storedpower']);assert list(check(b))==[6,22]
b=battle(known,[],False);b.valid_orders=[DefaultBattleOrder()];assert list(check(b))==[26]
b=battle(known,['psychic','storedpower']);
try: order_to_action(SingleBattleOrder(Move('surf',gen=9)),b)
except ValueError: pass
else: raise AssertionError('illegal order accepted')
print('PASS: native indices, missing Stored Power, multiple unknown moves, Tera, singleton, default, illegal order, round trips'+(' (mock)' if '--mock' in sys.argv else ' (real poke-env classes)'))
