"""V3.0: V2 plus observable context. No audits, team generator or opponent requests."""
import numpy as np
from poke_env.battle import Move, Pokemon
from environments.action_space import N_ACTIONS, get_action_orders
from environments import observation_encoder as v2

ENCODER_VERSION = '3.0.0'
TYPES = 'NORMAL FIRE WATER ELECTRIC GRASS ICE FIGHTING POISON GROUND FLYING PSYCHIC BUG ROCK GHOST DRAGON DARK STEEL FAIRY STELLAR'.split()
ABILITIES = 'levitate flashfire waterabsorb voltabsorb stormdrain lightningrod sapsipper wonderguard intimidate sturdy multiscale magicguard unaware adaptability technician regenerator poisonheal guts swiftswim'.split()
ITEMS = 'leftovers blacksludge choiceband choicespecs choicescarf lifeorb focussash assaultvest heavydutyboots eviolite rockyhelmet sitrusberry lumberry airballoon toxicorb flameorb'.split()
EFFECTS = 'CONFUSION SUBSTITUTE LEECHSEED TAUNT ENCORE DISABLE TORMENT YAWN PERISH3 AQUARING INGRAIN MAGNETRISE'.split()
WEATHER = 'SUNNYDAY RAINDANCE SANDSTORM HAIL SNOW DESOLATELAND PRIMORDIALSEA DELTASTREAM'.split()
FIELDS = 'ELECTRICTERRAIN GRASSYTERRAIN MISTYTERRAIN PSYCHICTERRAIN TRICKROOM GRAVITY MAGICROOM WONDERROOM'.split()
SIDE = 'STEALTHROCK SPIKES TOXICSPIKES STICKYWEB REFLECT LIGHTSCREEN AURORAVEIL SAFEGUARD TAILWIND MIST'.split()

def key(x):
    return ''.join(c for c in str(getattr(x,'name',x)).lower() if c.isalnum()) if x is not None else ''

def flags(values, vocabulary):
    present = {key(x) for x in values if x is not None}
    known = {key(x) for x in vocabulary}
    return [float(key(x) in present) for x in vocabulary] + [float(bool(present-known))]

def category(value, vocabulary):
    k = key(value)
    unknown = k in ('','unknown','unknownitem','unknownability','none')
    known = [float(not unknown and k == key(x)) for x in vocabulary]
    return known + [float(not unknown and not any(known)), float(unknown)]

def number(x, default=-1.):
    return float(x) if isinstance(x,(int,float,np.number)) and np.isfinite(x) else default

def context(p):
    if p is None:
        return [0.] * len(POKEMON_NAMES)
    return ([1.] + flags(p.types,TYPES) + category(p.ability,ABILITIES) + category(p.item,ITEMS)
            + flags(p.effects,EFFECTS) + [float(p.is_dynamaxed), float(p.is_terastallized),
            number(p.current_hp_fraction), min(len(p.moves),4)/4])

POKEMON_NAMES = (['present'] + ['type_'+x for x in TYPES]+['type_other']
    + ['ability_'+x for x in ABILITIES]+['ability_other','ability_unknown_or_absent']
    + ['item_'+x for x in ITEMS]+['item_other','item_unknown_or_absent']
    + ['effect_'+x for x in EFFECTS]+['effect_other']
    + ['dynamaxed','terastallized','hp_fraction','known_moves_fraction'])

def side(values):
    d={key(k):v for k,v in values.items()}
    return [min(max(number(d.get(key(x),0),0),0),3)/3 if x=='SPIKES' else
            min(max(number(d.get(key(x),0),0),0),2)/2 if x=='TOXICSPIKES' else
            float(key(x) in d) for x in SIDE] + [float(bool(set(d)-{key(x) for x in SIDE}))]

def team_summary(team):
    # Only the player's own view. Unknown opponent slots are not filled from team pools.
    mons=list(team.values()); alive=[p for p in mons if not p.fainted]
    hp=[number(p.current_hp_fraction) for p in alive]; hp=[v for v in hp if 0<=v<=1]
    return [min(len(mons),6)/6,min(len(alive),6)/6,min(sum(hp),6)/6,min(len(hp),6)/6,
            min(sum(p.status is not None for p in alive),6)/6]

GLOBAL_EXTRA_NAMES = (['turn_clipped'] + ['weather_'+x for x in WEATHER]+['weather_other']
    + ['field_'+x for x in FIELDS]+['field_other']
    + [s+'_'+x for s in ['own','opp'] for x in SIDE+['side_other']]
    + [s+'_'+x for s in ['active','opponent'] for x in POKEMON_NAMES]
    + [s+'_'+x for s in ['own_team','opp_team'] for x in ['known','alive_known','hp_sum','hp_known','status_known']])
ACTION_EXTRA_NAMES = (['switch_'+x for x in POKEMON_NAMES] + ['move_type_'+x for x in TYPES]+['move_type_other']
    + ['normal_damage_proxy_valid','normal_damage_proxy','normal_speed_proxy_valid','normal_speed_ratio'])
GLOBAL_FEATURES = v2.GLOBAL_FEATURES + len(GLOBAL_EXTRA_NAMES)
ACTION_FEATURES = v2.ACTION_FEATURES + len(ACTION_EXTRA_NAMES)
OBSERVATION_SIZE = GLOBAL_FEATURES + N_ACTIONS*ACTION_FEATURES

def stat_proxy(p, stat):
    if p is None: return -1.
    base=number(p.base_stats.get(stat))
    if base<=0: return -1.
    stage=number(p.boosts.get(stat,0),0)
    stage=max(-6,min(6,stage))
    # Base stat, not hidden actual stat; no nature, EV, IV, status, item modifiers.
    return base*((2+stage)/2 if stage>=0 else 2/(2-stage))

def move_extra(move, active, opponent, action):
    out=np.zeros(len(ACTION_EXTRA_NAMES),np.float32)
    if move.id in v2.PROTOCOL_MOVES: return out
    off=len(POKEMON_NAMES)
    out[off:off+len(TYPES)+1]=flags([move.type],TYPES)
    # Only normal actions: no pretending base move data describes transformed mechanics.
    if not 6<=action<10 or active is None or opponent is None: return out
    category_name=move.category.name
    if category_name not in ('PHYSICAL','SPECIAL') or move.damage is not None and move.damage != 0: return out
    bp=number(move.base_power)
    if bp<=0: return out
    atk=stat_proxy(active,'atk' if category_name=='PHYSICAL' else 'spa')
    defense=stat_proxy(opponent,'def' if category_name=='PHYSICAL' else 'spd')
    eff=number(opponent.damage_multiplier(move)); acc=number(move.accuracy)
    if atk>0 and defense>0 and eff>=0 and acc>=0:
        # Bounded relative score, NOT predicted damage or HP percent.
        raw=bp*atk/defense*eff*min(acc,1.)*(1.5 if move.type in active.types else 1.)
        out[-4]=1.;out[-3]=raw/(raw+100.)
    a,b=stat_proxy(active,'spe'),stat_proxy(opponent,'spe')
    if a>0 and b>0: out[-2:]=[1.,a/(a+b)]
    return out

def encode_battle(battle):
    old=v2.encode_battle(battle)
    old_rows=old[v2.GLOBAL_FEATURES:].reshape(N_ACTIONS,v2.ACTION_FEATURES)
    orders=get_action_orders(battle)
    a,b=battle.active_pokemon,battle.opponent_active_pokemon
    extra=([min(max(battle.turn,0),200)/200] + flags(battle.weather,WEATHER)+flags(battle.fields,FIELDS)
          + side(battle.side_conditions)+side(battle.opponent_side_conditions)
          + context(a)+context(b)+team_summary(battle.team)+team_summary(battle.opponent_team))
    if len(extra)!=len(GLOBAL_EXTRA_NAMES): raise RuntimeError('V3 global schema mismatch')
    rows=np.zeros((N_ACTIONS,ACTION_FEATURES),np.float32)
    rows[:,:v2.ACTION_FEATURES]=old_rows
    for i,order in orders.items():
        target=order.order
        if isinstance(target,Pokemon): rows[i,v2.ACTION_FEATURES:v2.ACTION_FEATURES+len(POKEMON_NAMES)]=context(target)
        elif isinstance(target,Move): rows[i,v2.ACTION_FEATURES:]=move_extra(target,a,b,i)
    obs=np.concatenate((old[:v2.GLOBAL_FEATURES],np.asarray(extra,np.float32),rows.ravel()))
    if obs.shape!=(OBSERVATION_SIZE,) or not np.isfinite(obs).all(): raise ValueError('Invalid V3 observation')
    return obs
