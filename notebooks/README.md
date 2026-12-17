# Experiment notebooks

Run notebooks in order within each model family. Attach the course dataset containing `dataset.csv` and any upstream checkpoints named in the notebook. Attach the official competition input for notebooks that decode `test.csv`. Later notebooks use Kaggle's `/kaggle/input` and `/kaggle/working` directories. Select a GPU runtime. For dual-GPU notebooks, select two T4s or a compatible environment.

| Stage | Notebooks | Main inputs |
| --- | --- | --- |
| Train the baselines | [Transformer](transformer_v1_bpe3k.ipynb), [Conv-Transformer](conv_transformer_v2_bpe6k.ipynb), [Conformer V3](conformer_v3_bpe6k.ipynb) | Course dataset |
| Check alignment and compare decoders | [Realignment pilot](conformer_v3_realignment_kaggle.ipynb), [V2/V3 ensemble audit](conformer_v2_v3_ensemble_audit_kaggle.ipynb), [Plan 2 noisy-channel reranker](conformer_v4_plan2_kaggle.ipynb) | Baseline checkpoints and course inputs |
| Adapt to paragraphs | [V12](v12.ipynb), [V15](v15.ipynb), [V20](v20.ipynb), [V21](v21.ipynb) | Compact P7 for V12/V15/V20, E1 Clean for V21, and the V12 output for V15 |
| Clean-prose fine-tuning | [V24](v24_polish.ipynb), [V25](v25_e1_polish.ipynb), [V27](v27_full100.ipynb) | V20 for V24, V21 for V25, and V24 for V27, plus their base checkpoint |
| Generate alternative predictions | [V19](v19.ipynb), [V28](v28_grand_logit.ipynb), [V29](v29_char_context.ipynb) | Checkpoints from the corresponding forward families. V29 starts from E2 Clean. |
| Compare noisy-channel decoders | [V30](v30_bayesian_mbr.ipynb), [V31](v31_fixed_mbr.ipynb), [V32](v32_noisy-channel_xscore_mbr.ipynb) | Compact P7, V24/V25/V27, E1 Phase 2, E2 Clean Phase 2, and both Phase 2 scorers |

V32 performs teacher-forced cross-scoring and two-pass minimum Bayes risk decoding. Its output is one candidate source for the champion pipeline. See the [final ensemble instructions](../scripts/README.md) for the remaining input files. Notebook outputs have been cleared.
