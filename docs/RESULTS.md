# Results

## Primary analysis (confirmatory)

The frozen specialist cohort achieved 11,583 wins, 2,949 losses and 48 draws across 14,580 primary battles (79.44% win rate). Native evaluation yielded 1,304 wins / 1,620 battles (80.49%); zero-shot evaluation yielded 10,279 / 12,960 (79.31%). Draws are counted as non-wins in win rates; the separate score statistic assigns a draw 0.5.

| Opponent | Wins | Battles | Win rate |
| --- | ---: | ---: | ---: |
| Seeded random | 4,768 | 4,860 | 98.11% |
| Max power | 4,216 | 4,860 | 86.75% |
| Heuristic | 2,599 | 4,860 | 53.48% |

![Performance by opponent](figures/panel_opponent_comparison.png)

Endpoint transfer: Gen I → IX 79.44% (143/180); Gen IX → I 78.33% (141/180). The corresponding destination-native rates are 82.22% in Gen IX and 78.89% in Gen I. These endpoint estimates are subsets of the full analysis, not independent samples.

![Performance by training and evaluation generation](figures/panel_generation_comparison.png)

Gen I had the lowest evaluation win rate in both panels (71.54% development; 72.59% confirmatory). Gen VII-trained agents had the highest average confirmatory win rate (81.79%), while Gen VI-trained agents led development (80.06%). These are rankings in this benchmark, not proofs of inherent difficulty or an optimal universal training generation.

## Uncertainty and interpretation

The paired native-minus-mean-nonnative win-rate difference is +1.18 percentage points on the confirmatory panel. The 95% percentile scenario-only bootstrap interval is −0.63 to +2.89 pp. The exploratory joint seed/scenario resampling interval is −1.20 to +3.47 pp. The analysis uses 10,000 replicates with scenario IDs sampled within evaluation generations, keeping paired conditions together; the sensitivity analysis additionally resamples the three seed blocks. With only three training seeds, training-seed uncertainty remains imperfectly characterized.

The result supports substantial cross-generation transfer on this benchmark. It does not establish equivalence, causal effects of particular mechanics, or superiority of native training. Relative forward/backward transfer asymmetry was not robust across panels. Random-opponent results are near ceiling, so report the heuristic results separately.

The development panel achieved 78.51% overall, 80.12% native and 78.31% zero-shot. Its difference from confirmatory is descriptive; both panels share the same agents, and use different scenarios.

## Data and verification

The [published data directory](../data/published/) contains the compressed primary battle table and CSV summaries. Rates and uncertainty bounds are proportions (multiply by 100 for percentages or percentage points). The [stored confirmatory validation report](../data/published/validation.json) records 14,580 exact terminal turn records and zero action-mapping warnings. Development also recorded zero warnings and exact terminal turns. Archived records were checked against committed blocks; this is not proof of bitwise-identical simulator reruns. The original audit did not independently rerun those 14,580 confirmatory battles or inspect every checkpoint byte/raw server audit.

To recompute the statistics and plots, run from the repository root:

```bash
python analysis/confirmatory/reproduce_tables.py
```

For the deeper archived-record audit, obtain the separate source archives listed in [Reproducibility](REPRODUCIBILITY.md). The public statistical recomputation deliberately does not claim to re-audit raw simulator logs or reload the frozen models.
