# Release checklist

This source package is prepared for publication. It does not imply that a GitHub Release or an open-source license has already been created.

## Included

- Source code and experiment manifests from the final research checkout; the 28 specialist-manifest source hash checks pass.
- Original training configuration bytes for all 27 frozen specialists.
- Published primary battle table, plots, aggregate tables, and analysis scripts.
- Exact recorded dependency versions and setup instructions.

Line endings are preserved by `.gitattributes`: several historical files are byte-hashed. Do not mass-format or normalize sources before a replay. The original absolute Conda prefix was removed and the historical self-play candidate path index was made relative; these files are not pinned by the final specialist manifests. All pinned source/config bytes are unchanged.

## Not included

- Raw local results, bridge audits, personal paths in historical run configs, intermediate and failed training runs.
- Model binaries, training snapshots, large ZIP exports, raw/processed data directories, local caches, or archived pre-hotfix sources.
- A vendored Pokémon Showdown checkout or commercial game artwork.

Do not add the excluded directories to Git just to make the repository larger. Keep your complete research workspace and archives safe outside the public repository.

## Publish the exact final-model artifact

After extracting the source release candidate, run this from the new public checkout, substituting the path to the **original** complete experiment root:

```powershell
python tools/package_specialist_checkpoints.py --source "C:\path\to\original\PokeBench" --output artifacts/specialist_final_checkpoints.zip
```

This standard-library script requires all 27 model files and 27 matching config files; it verifies every SHA-256 before packaging. If a required file has changed or is missing, it stops rather than substituting a model. The archive is excluded from Git; publish it as a separately named release asset or research data artifact only after reviewing permissions and size. The source package itself contains neither the final checkpoint ZIPs nor a fabricated download URL. If an artifact is published, update the README with the real URL and record its checksum.

The smaller published tables suffice for statistical recomputation. If sharing the original audit archives as well, separately inspect them for personal paths, private logs and third-party content. Do not edit byte-hashed historical evidence and then represent it as unchanged. The original raw training records, intermediate snapshots and exceptional-tie audits are required for full training validation; the final-model bundle is sufficient for evaluator preflight/replay only.

## Before the public push

1. Confirm the backup branch of the previous GitHub version exists remotely.
2. Verify the new checkout with `python tools/check_release.py`, the offline test commands and `git diff --cached --stat`.
3. Check the author list in `CITATION.cff`; add any actual contributors/coauthors and their approved metadata. The candidate only lists Lucas V. Souza; no publication DOI or version is invented.
4. Decide the license for your own code and data. No license has been placed here without the rightsholder's decision. Preserve applicable upstream notices/terms and do not present third-party assets or trademarks as your own. The simulator stays in a separately cloned upstream repository.
5. Review the staged files for unintended content and publish a normal commit on the repository's default branch. A force push is unnecessary if you are replacing the current working tree while preserving history.
6. Upload any separately approved model/research artifacts and add their actual URLs to the documentation.

## Checks performed for this package

All specialist manifest source hashes and 27 historical training config hashes were verified. Public data/figure SHA-256 checks, offline tests, and statistical recomputation were performed. The full dependency installation, new live battles, full retraining and replay of all 27 model binaries were not performed during this packaging review.
