# PokeBench30

**Cross-generational generalization of reinforcement learning agents across Pokémon Generations I–IX.**

PokeBench30 investigates a simple question: **can an agent trained on the battle mechanics of one Pokémon generation play competitively in other generations without further training?**

This research benchmark uses local Pokémon Showdown random battles, a generation-independent observation and action interface, legal-action masking, paired scenarios, and auditable simulator seeds. It is a research project, not a competitive battle bot or an official Pokémon product.

## Main findings

| Metric | Development | Confirmatory |
| --- | ---: | ---: |
| Overall win rate | 78.51% | **79.44%** |
| Same-generation (native) | 80.12% | 80.49% |
| Cross-generation (zero-shot) | 78.31% | **79.31%** |
| Against seeded random | 98.27% | 98.11% |
| Against max-power baseline | 84.88% | 86.75% |
| Against heuristic baseline | 52.39% | 53.48% |

In the held-out confirmatory panel, a Gen I specialist won 79.44% of its battles in Gen IX, while a Gen IX specialist won 78.33% in Gen I (averaged over the three seeds and baseline opponents).

The frozen agents retained substantial performance across unseen generations. The native-minus-zero-shot difference was just +1.18 percentage points in the confirmatory panel; an exploratory seed-and-scenario bootstrap interval was −1.20 to +3.47 pp. This supports descriptive transfer, **not statistical equivalence**. The heuristic opponent was much more challenging than the random baseline.

![Development and confirmatory cross-generation win-rate matrices](docs/figures/panel_transfer_heatmaps.png)

Rows are training generations; columns are evaluation generations. The white-outlined diagonal represents same-generation evaluation. All cells use the same balanced protocol within a panel.

## Experimental scale

- **27 specialist agents:** 9 training generations × 3 independent training seeds (42, 43, 44).
- **3,538,944 training transitions:** 131,072 per agent, with 108,182 completed training episodes.
- **29,160 primary evaluation battles:** 14,580 development and 14,580 held-out confirmatory battles.
- **27 frozen checkpoints**, each with 114,818 trainable policy parameters.
- Three baseline opponents, both team orientations, and 90 generation-specific scenarios in each evaluation panel.

## Pre-trained models

All 27 trained specialist agents are available in the v1.0.0 release.

[Download trained models](https://github.com/luscaassz/PokeBench30/releases/tag/v1.0.0)

The archive includes the original frozen checkpoints and their
corresponding training configurations, verified using SHA-256.

Extract the archive into the repository root and follow the
[reproducibility guide](docs/REPRODUCIBILITY.md) to evaluate
the agents without retraining.

## Explore the project

| Location | Purpose |
| --- | --- |
| [agents/](agents/) | Shared-action policies and networks, baseline agents |
| [environments/](environments/) | Universal observation encoder and legal-action interface |
| [reproducibility/](reproducibility/) | Seed generation, local Showdown integration, baseline policies |
| [train_specialist.py](train_specialist.py) | Final specialist training protocol |
| [evaluate_specialists.py](evaluate_specialists.py) | Frozen-checkpoint evaluation with paired blocks and resume support |
| [analysis/confirmatory/](analysis/confirmatory/) | Analysis and archive-audit code |
| [data/published/](data/published/) | Primary battle table, aggregate results, provenance and checksums |
| [docs/](docs/) | Methods, results, reproducibility and release notes |

Earlier pilot, architecture, encoder-ablation, curriculum and self-play scripts are retained for research provenance. The final confirmatory experiment evaluates the specialist agents, not all earlier variants. Earlier checkpoints, intermediate exports and local experiment archives are not part of this source tree.

## Quick start: inspect the results

No simulator or trained model is required to inspect the published tables or verify the source.

```bash
python tools/check_release.py
python -m unittest test_specialist_offline test_specialist_eval_offline test_curriculum_offline test_curriculum_audit test_selfplay_audit_v2 test_selfplay_eval_offline
python test_scenarios.py
```

To regenerate tables, bootstrap estimates and figures from the recorded primary outcomes, install NumPy, pandas and Matplotlib (the research versions are recorded in [requirements.txt](requirements.txt)), then run:

```bash
python analysis/confirmatory/reproduce_tables.py
```

Output is written to `results/public_analysis/`. This recomputes the statistics, not a simulator rerun or a new audit of raw battle logs.

For installation, local server setup, training and evaluation, follow [Reproducibility](docs/REPRODUCIBILITY.md). For exact historical checkpoint replay, obtain the separately packaged, checksum-verified artifacts from the project maintainer; the model binaries are not embedded here.

## Research documentation

- [Experimental protocol and architecture](docs/EXPERIMENTS.md)
- [Results, uncertainty and limitations](docs/RESULTS.md)
- [Reproducibility and installation](docs/REPRODUCIBILITY.md)
- [Release and artifact checklist](docs/RELEASING.md)

## Citation and attribution

See [CITATION.cff](CITATION.cff) for the software citation metadata. PokeBench30 depends on [Pokémon Showdown](https://github.com/smogon/pokemon-showdown), [poke-env](https://github.com/hsahovic/poke-env), Gymnasium, PyTorch, Stable-Baselines3 and SB3-Contrib. Pokémon names and trademarks belong to their respective owners. This project is independent and unaffiliated with Nintendo, Game Freak, Creatures or The Pokémon Company.

The repository does not bundle the Showdown simulator, proprietary game assets, or a license on behalf of third-party projects. See [release notes](docs/RELEASING.md) for outstanding licensing and artifact-publication decisions.
