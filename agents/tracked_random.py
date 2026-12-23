from poke_env.player import RandomPlayer

class TrackedRandomPlayer(RandomPlayer):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self.decision_records = []

    def choose_move(self, battle):

        active = battle.active_pokemon
        opponent = battle.opponent_active_pokemon

        # Select a legal move at random
        action = super().choose_move(battle)

        record = {
            "battle_id": battle.battle_tag,
            "decision_id": len(self.decision_records),
            "turn": battle.turn,

            "pokemon": (
                active.species if active else None
            ),

            "pokemon_type_1": (
                active.type_1.name if active else None
            ),

            "pokemon_type_2": (
                active.type_2.name if active and active.type_2 else None
            ),

            "pokemon_hp": (
                active.current_hp_fraction if active else None
            ),

            "opponent": (
                opponent.species if opponent else None
            ),

            "opponent_hp": (
                opponent.current_hp_fraction if opponent else None
            ),

            "available_moves": len(battle.available_moves),

            "available_switches": len(
                battle.available_switches
            ),

            "force_switch": battle.force_switch,

            "selected_action": action.message
        }

        self.decision_records.append(record)

        return action

        