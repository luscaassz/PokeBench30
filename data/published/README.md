# Published evaluation records

- `battles_both_panels.csv.gz`: 29,160 primary outcomes, one row per battle, excluding smoke and repeat checks. The gzip file can be read directly by pandas.
- `overall.csv`, `by_opponent.csv`, `native_zero_shot_overall.csv`: main descriptive estimates.
- `matrix_*.csv`: training (rows) × evaluation (columns) generation win rates.
- `paired_contrasts.csv`: native-minus-nonnative paired estimates and bootstrap intervals.
- `transfer*.csv`, `direction.csv`, `distance.csv`: generalization diagnostics.
- `by_*.csv`, `actions.csv`, `native_*.csv`, and `*_comparison.csv`: detailed aggregations.
- `runs.csv`: confirmatory run identifier, seed, opponent, count and elapsed seconds.
- `validation.json`: stored report from the original confirmatory archive validation (not a new simulator audit).
- `training_configs/`: 27 historical training configs, exact bytes, verified against the frozen evaluation manifest.
- `SHA256SUMS.json`: integrity fingerprints for the data, configs and figures.

Rates are fractions, not percentages. The score assigns a draw half a point; win rate does not. Battle-level rows carry pseudorandom local simulator/ticket identifiers and cryptographic hashes, not raw battle chat, account credentials or trained model weights.

The primary inference concerns the confirmatory panel; the development panel is descriptive. Battles are paired and the 29,160 rows are not independent experimental units. See [Results](../../docs/RESULTS.md).
