import sys,types
from types import SimpleNamespace as S
import numpy as np
import torch
# Minimal doubles for the external API, not a simulator integration test.
class Move: pass
class Pokemon: pass
bmod=types.ModuleType('poke_env.battle'); bmod.Move=Move;bmod.Pokemon=Pokemon
sys.modules['poke_env']=types.ModuleType('poke_env');sys.modules['poke_env.battle']=bmod
am=types.ModuleType('environments.action_space');am.N_ACTIONS=27;am.get_action_orders=lambda b:b.orders
sys.modules['environments.action_space']=am
from environments import observation_encoder_v3 as v3, observation_encoder as v2
from agents.shared_action_network_v3 import SharedActionNetworkV3

def p(type,ability,item):
    x=Pokemon();x.types=(type,None);x.ability=ability;x.item=item;x.effects={};x.is_dynamaxed=False;x.is_terastallized=False;x.current_hp_fraction=.75;x.moves={};x.fainted=False;x.status=None;x.level=80;x.base_stats=dict(hp=80,atk=100,def_=80,spa=90,spd=80,spe=90);x.base_stats['def']=80;x.boosts={};x.damage_multiplier=lambda m:2.;return x
x=p('FIRE','flashfire','leftovers');y=p('GRASS',None,'unknown_item')
m=Move();m.id='flamethrower';m.type='FIRE';m.category=S(name='SPECIAL');m.damage=None;m.base_power=90;m.accuracy=1.;m.current_pp=10;m.max_pp=15;m.priority=0;m.heal=m.drain=m.recoil=0.;m.status=None;m.secondary=[];m.is_protect_move=m.self_destruct=m.force_switch=m.self_switch=False;m.expected_hits=1;m.boosts={};m.self_boost={}
b=S(active_pokemon=x,opponent_active_pokemon=y,team={'p1':x},opponent_team={'p2':y},force_switch=False,turn=5,weather={'RAINDANCE':1},fields={'TRICK_ROOM':2},side_conditions={'SPIKES':2},opponent_side_conditions={},orders={6:S(order=m),0:S(order=x)})
old=v2.encode_battle(b);obs=v3.encode_battle(b)
assert np.array_equal(obs[:52],old[:52]); rows=obs[v3.GLOBAL_FEATURES:].reshape(27,-1);assert np.array_equal(rows[:,:70],old[52:].reshape(27,70));assert np.count_nonzero(rows[1])==0
G=dict(zip(v3.GLOBAL_EXTRA_NAMES,obs[52:v3.GLOBAL_FEATURES])); assert G['weather_RAINDANCE']==1 and G['field_TRICKROOM']==1 and np.isclose(G['own_SPIKES'],2/3) and G['opponent_ability_unknown_or_absent']==1
A=dict(zip(v3.ACTION_EXTRA_NAMES,rows[6,70:])); assert A['normal_damage_proxy_valid']==1 and 0<A['normal_damage_proxy']<1
assert G['active_item_leftovers']==1 and G['opponent_item_unknown_or_absent']==1
net=SharedActionNetworkV3();t=torch.from_numpy(obs[None]);mask=torch.tensor([[i in b.orders for i in range(27)]]);l,v=net(t,mask);perm=torch.randperm(27);t2=torch.cat([t[:,:v3.GLOBAL_FEATURES],t[:,v3.GLOBAL_FEATURES:].reshape(1,27,-1)[:,perm].reshape(1,-1)],1);l2,v2=net(t2,mask[:,perm]);assert torch.allclose(l.softmax(-1)[:,perm],l2.softmax(-1),atol=1e-6);assert torch.allclose(v,v2,atol=1e-6);assert (l.softmax(-1)[~mask]==0).all();(-l.log_softmax(-1)[0,6]+v.square().mean()).backward();assert all(z.grad is not None and torch.isfinite(z.grad).all() for z in net.parameters())
print('PASS synthetic encoder / preserved V2 / masks / permutation / gradient');print(v3.GLOBAL_FEATURES,v3.ACTION_FEATURES,v3.OBSERVATION_SIZE,sum(z.numel() for z in net.parameters()))
