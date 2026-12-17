# Checkpoints

Obtain these files from the authorized team bundle or the private Kaggle outputs referenced in the [notebook guide](../notebooks/README.md). Place them in this directory. The models are PyTorch checkpoints and include tokenizer metadata for the corresponding architecture.

| Filename | Use |
| --- | --- |
| `v27_full100_p7.pt` | Default CaseDoc Conformer for the local demo |
| `v24_polish_p7.pt` | Earlier V27-family checkpoint and demo fallback |
| `best_egyptian_causal_lm_phase2.pt` | Optional demo reranker and champion Arabic LM |
| `best_reverse.pt` | Champion reverse Arabic-to-Franco scorer |
| `best_E2_clean_phase2.pt` | Champion character-to-BPE forward and CTC scorer |
| `v25_polish_e1ctc.pt` | Long-context E1 checkpoint |
| `v29_char_e2ctc.pt` | Long-context E2 checkpoint |

Use these SHA-256 values to check the team copies of the demo and champion inputs.

| Filename | SHA-256 |
| --- | --- |
| `v27_full100_p7.pt` | `c5a879c88f02c274821e815917d98ec5cc86de26fdb2b73131923e3c8095daba` |
| `best_egyptian_causal_lm_phase2.pt` | `5059982abe88ad73a1792db283e18a157a1104004db79f925ba3134e1ee885d8` |
| `best_reverse.pt` | `e315d859a39c0be6c4b1316b8849ea02997c7629c340fbe8040b46283ecc53b2` |
| `best_E2_clean_phase2.pt` | `2ca92ef6232839d2d4954329e207652e6155830ffff1f861c56921e8e532fae3` |
