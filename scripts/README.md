# Reproduce the final ensemble

The final pass starts from the team's V29 Bayesian ensemble. It collects replacements supported by several decoders, ranks them by expected character edit distance, and checks them with three neural scorers. The strict output is `trineural_champ_strict.csv`.

## Inputs

Install the local dependencies from the repository root.

```bash
python -m pip install -r scripts/requirements.txt
```

Use these default paths or set the corresponding environment variables.

| Directory | Environment override | Required files |
| --- | --- | --- |
| `local/competition_plan2/` | `ARABIZI_DATA_DIR` | Official `test.csv` and `sample_submission.csv` |
| `local/v11/` | `ARABIZI_WORK_DIR` | An `inputs/` directory containing the candidate CSVs listed below |
| `models/` | `ARABIZI_MODELS_DIR` | `best_egyptian_causal_lm_phase2.pt`, `best_reverse.pt`, and `best_E2_clean_phase2.pt` |

Use the team's private exports for the intermediate ensemble predictions. Canonical filenames in `inputs/` are:

- Anchor and earlier blends — `v29_bayes_team.csv`, `v24_bayes_team.csv`, `v21_bayes_prec.csv`, `v23_surgical_bayes.csv`, `grand_finale_team_full.csv`, `v23_quad_p2_full.csv`, and `team_all45_2137.csv`.
- Later decoder predictions — `v28_ens650.csv`, `v27_650.csv`, `v25_650.csv`, and `v30_mbr2.csv`.

The final pass expects the full set of authorized intermediate CSVs. The [notebook guide](../notebooks/README.md) covers their component models and the later decoder runs. Some candidates are earlier team ensemble exports and require those original run artifacts.

```bash
python scripts/build_trineural_champ_polish.py
```

The script writes to `out/` inside the working directory. It checks that the output contains the official 5,668 IDs in sample order with single-line predictions. It leaves Kaggle submission to the operator.

## Earlier reranking

[The V19 pipeline](build_v19_neural_lm.py) uses word and span agreement, language-model scores, and training-only phonetic statistics. It expects its original audit and beam exports under `inputs/`, the V19 candidate CSVs, and `best_lm.pt` in the model directory. Build the phrase-count index with `python scripts/lexicon.py` after putting the verified training parquet at `local/kaggle-cache/_cache_train.parquet`. The retained [V19 experiment code](build_v19_phonetic.py) and [final report](../report/report.md) record the comparison.
