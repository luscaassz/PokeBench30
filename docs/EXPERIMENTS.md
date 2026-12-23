# Experimental protocol

## Research question

How well does a policy trained on one ruleset transfer to other Pokémon battle generations when its weights are frozen and its observations and legal decisions are represented in a common interface?

## Final cohort

One specialist per generation (I–IX) per training seed (42, 43, 44) was trained from scratch. Each run used Shared Action V2 and Maskable PPO, with a 1,942-feature observation space, 27 action slots and 114,818 policy parameters. The shared action representation scores candidate actions in a common space; legal-action masking excludes unavailable choices. This enables the same network to operate in different generations without adding generation-specific output heads at evaluation.

Training ran on CPU for four stages of 32,768 environment transitions (131,072 per agent). The first stage selects random opponents and the remaining three select heuristic opponents; selection takes place when an episode begins, so a battle may extend across a stage boundary. The same optimizer continues across stages. Training seed masters are 2026121600 + training seed; orientations alternate.

The original hyperparameters are recorded in each archived [training configuration](../data/published/training_configs/). The final configuration includes learning rate 0.0003, gamma 0.99, GAE lambda 0.95, 2,048 rollout steps, batch size 128, 10 epochs, entropy coefficient 0.01, clipping range 0.2, value coefficient 0.5 and maximum gradient norm 0.5.

## Evaluation design

| Property | Development | Confirmatory |
| --- | --- | --- |
| Master seed | 20261215 | 20261217 |
| Scenario indices | 30–39 | 0–9 |
| Evaluation generations | I–IX | I–IX |
| Generation-specific scenarios | 90 | 90 |
| Frozen specialists | 27 | Same 27 |
| Opponent families | seeded random, max power, heuristic | Same |
| Orientations | A and B | A and B |
| Primary battles | 14,580 | 14,580 |

Each evaluation panel contains 9 seeds-by-opponents conditions: 3 training seeds × 3 opponent families. Each condition contains 9 training generations × 9 evaluation generations × 10 scenarios × 2 orientations = 1,620 primary battles. The two panels contain 29,160 primary outcomes in total. Repeated smoke-test trajectories are excluded.

- **Native:** training and evaluation generations match.
- **Zero-shot:** training and evaluation generations differ; no adaptation or fine-tuning is performed.
- **Paired:** teams are swapped between orientations; policies evaluated in a block receive the same scenario and team seed assignment. Each evaluation policy uses scenario-seeded stochastic action selection.
- **Baseline opponents:** seeded random samples legal decisions; max power favors high base-power available moves; heuristic uses additional battle features. See [baseline implementation](../reproducibility/seeded_baselines.py).
- **Auditing:** the local seed bridge records simulator seeds, team identities, terminal outcomes and turn counts. Model/config source hashes, scenario IDs, action counts and terminal records are checked. Historical exceptional draws have explicit turn-normalization validation.

The confirmatory panel used disjoint recorded battle/team seeds and distinct team fingerprints from development; its seeds also did not overlap the logged specialist training battle/team seeds. The original pilot generator stored in `data/scenarios/evaluation_v1.json` is a separate 900-scenario artifact using master 20261211, not the list of confirmatory scenarios.

## Development history

Pilot experiments established interoperability and seed consistency across nine generations. Architecture and encoder ablations explored fixed-output and shared-action policies, followed by curriculum and self-play training. Those earlier experimental scripts are retained, but their historical data/checkpoints are separate archives, not required for recomputing the main tables. They were not evaluated in the final confirmatory panel; do not use it to rank those alternatives.

## Scope

The benchmark uses random singles battles and three fixed algorithmic opponents, not human ladder rankings or all possible competitive formats. Generations differ simultaneously in mechanics, available Pokémon, moves and random-team distributions. Cross-generation effects cannot be attributed uniquely to a mechanic or interpreted as direct evidence of the internal strategies learned by the policy.
