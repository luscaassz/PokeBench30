
import gymnasium as gym
import numpy as np
import secrets

from gymnasium.spaces import Box, Discrete

from poke_env import AccountConfiguration

from poke_env.environment import (
    SinglesEnv,
    SingleAgentWrapper
)

from poke_env.player import RandomPlayer

from environments.action_space import (
    N_ACTIONS,
    DEFAULT_ACTION,
    get_action_mask as universal_mask,
    action_to_order as universal_order,
    order_to_action as universal_reverse
)

from environments.observation_encoder_v3 import (
    OBSERVATION_SIZE,
    encode_battle
)



def create_unique_account():
    username = "pb" + secrets.token_hex(7)

    return AccountConfiguration(
        username,
        None
    )

class UniversalPokemonEnvV3(SinglesEnv):

    def __init__(self, generation=1, **kwargs):

        self.generation = generation

        super().__init__(
            battle_format=f"gen{generation}randombattle",
            **kwargs
        )

        # Same action space in every generation
        self.action_spaces = {
            agent: Discrete(N_ACTIONS)
            for agent in self.possible_agents
        }

        self.observation_spaces = {
            agent: Box(
                low=-np.inf,
                high=np.inf,
                shape=(OBSERVATION_SIZE,),
                dtype=np.float32
            )
            for agent in self.possible_agents
        }

    @staticmethod
    def get_action_space_size(gen):

        return N_ACTIONS

    @staticmethod
    def get_action_mask(battle):

        # Terminal or waiting states
        if battle.finished or battle.wait:

            mask = np.zeros(
                N_ACTIONS,
                dtype=np.bool_
            )

            mask[DEFAULT_ACTION] = True

            return mask.tolist()

        return universal_mask(battle).tolist()

    @staticmethod
    def action_to_order(
        action,
        battle,
        fake=False,
        strict=True
    ):

        return universal_order(
            int(action),
            battle
        )

    @staticmethod
    def order_to_action(
        order,
        battle,
        fake=False,
        strict=True
    ):

        return universal_reverse(order, battle, fake=fake, strict=strict)

    def embed_battle(self, battle):

        # No further decisions after battle termination
        if battle.finished or battle.wait:

            return np.zeros(
                OBSERVATION_SIZE,
                dtype=np.float32
            )

        return encode_battle(battle)

    def calc_reward(self, battle):

        return self.reward_computing_helper(
            battle,
            fainted_value=0.10,
            hp_value=0.05,
            status_value=0.0,
            victory_value=1.0,
            number_of_pokemons=6
        )

    @staticmethod
    def calc_term_trunc(battle):

        # A battle finished by Showdown is terminal,
        # including draws established by game rules.
        return bool(battle.finished), False


class MaskedPokemonEnvV3(gym.Env):

    def __init__(
        self,
        generation=1,
        opponent_class=RandomPlayer
    ):

        super().__init__()

        self.core = UniversalPokemonEnvV3(
            generation=generation,

            account_configuration1=create_unique_account(),

            account_configuration2=create_unique_account(),

            strict=True,

            choose_on_teampreview=False
        )

        opponent = opponent_class(
            account_configuration=create_unique_account(),

            battle_format=f"gen{generation}randombattle",

            start_listening=False
        )

        self.inner = SingleAgentWrapper(
            self.core,
            opponent
        )

        self.observation_space = Box(
            low=-np.inf,
            high=np.inf,
            shape=(OBSERVATION_SIZE,),
            dtype=np.float32
        )

        self.action_space = Discrete(N_ACTIONS)

        self._mask = None

    def unpack_observation(self, raw):

        observation = np.asarray(
            raw["observation"],
            dtype=np.float32
        )

        self._mask = np.asarray(
            raw["action_mask"],
            dtype=np.bool_
        )

        # The simulator may advance while only
        # the opponent has to make a decision.
        if not self.core.agent1_to_move:

            self._mask[:] = False

            self._mask[DEFAULT_ACTION] = True

        if observation.shape != (OBSERVATION_SIZE,):

            raise RuntimeError(
                f"Invalid observation: {observation.shape}"
            )

        if self._mask.shape != (N_ACTIONS,):

            raise RuntimeError(
                f"Invalid action mask: {self._mask.shape}"
            )

        if not np.isfinite(observation).all():

            raise RuntimeError(
                "Invalid numerical observation"
            )

        if not self._mask.any():

            raise RuntimeError(
                "No legal actions available"
            )

        return observation

    def action_masks(self):

        if self._mask is None:

            raise RuntimeError(
                "Reset the environment first"
            )

        return self._mask.copy()

    def reset(self, seed=None, options=None):

        super().reset(seed=seed)

        raw, info = self.inner.reset(
            seed=seed,
            options=options
        )

        observation = self.unpack_observation(raw)

        return observation, info

    def step(self, action):

        action = int(action)

        if not 0 <= action < N_ACTIONS:

            raise ValueError(
                f"Action out of range: {action}"
            )

        if not self._mask[action]:

            raise ValueError(
                f"Illegal action: {action}"
            )

        raw, reward, terminated, truncated, info = (
            self.inner.step(np.int64(action))
        )

        observation = self.unpack_observation(raw)

        battle = self.core.battle1

        info = dict(info)

        info["turns"] = battle.turn

        if terminated or truncated:

            if battle.won:

                info["result"] = "win"

            elif battle.lost:

                info["result"] = "loss"

            else:

                info["result"] = "draw"

        return (
            observation,
            float(reward),
            terminated,
            truncated,
            info
        )

    def close(self):

        self.inner.close()
