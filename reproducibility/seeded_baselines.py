"""Isolate Python/legacy NumPy RNG state during synchronous baseline decisions.

Sequential SingleAgentWrapper only; no parallel evaluation. Preserve the original
poke-env baseline rules and let illegal orders/errors propagate.
"""
import random
import inspect
import numpy as np
from poke_env.player import MaxBasePowerPlayer, SimpleHeuristicsPlayer


class SeededPolicyMixin:
    def reset_policy_rng(self, seed):
        self._python_rng = random.Random(int(seed))
        self._numpy_rng = np.random.RandomState(int(seed))

    def choose_move(self, battle):
        if not hasattr(self, '_python_rng'):
            raise RuntimeError('Call reset_policy_rng before the battle')
        python_state = random.getstate()
        numpy_state = np.random.get_state()
        try:
            random.setstate(self._python_rng.getstate())
            np.random.set_state(self._numpy_rng.get_state())
            order = super().choose_move(battle)
            if inspect.isawaitable(order):
                if inspect.iscoroutine(order):
                    order.close()
                raise RuntimeError('Asynchronous baseline is not supported')
            return order
        finally:
            self._python_rng.setstate(random.getstate())
            self._numpy_rng.set_state(np.random.get_state())
            random.setstate(python_state)
            np.random.set_state(numpy_state)


class SeededMaxPower(SeededPolicyMixin, MaxBasePowerPlayer):
    pass


class SeededHeuristic(SeededPolicyMixin, SimpleHeuristicsPlayer):
    pass
