# Egyptian Arabic transliteration

This project converts multiline Franco-Arabic (Arabizi) text into Egyptian Arabic script. It uses the course-provided CMP27 data and PyTorch models trained from scratch. The experiments use a grouped 85% training, 10% development, and 5% held-out local test split. They evaluate corpus character error rate (CER), word error rate (WER), and exact-match accuracy.

## Notebooks

| Notebook | What it does | Kaggle inputs |
| --- | --- | --- |
| [Transformer v1](notebooks/transformer_v1_bpe3k.ipynb) | Trains and evaluates a 4-layer encoder and 4-layer decoder Transformer. The default tokenizer is SentencePiece BPE with 3,000 pieces. The notebook also supports character tokenization and includes attention and error analysis. | Course dataset containing `dataset.csv`. |
| [Conv-Transformer v2](notebooks/conv_transformer_v2_bpe6k.ipynb) | Trains a 6-layer encoder and 6-layer decoder Transformer with a convolutional encoder front end and SentencePiece BPE-6000. It benchmarks greedy and beam decoding on dev and local test and exports a model checkpoint. | Course dataset containing `dataset.csv`. |
| [Conformer v3](notebooks/conformer_v3_bpe6k.ipynb) | Trains an 8-layer Conformer encoder and 4-layer Transformer decoder with SentencePiece BPE-6000. It evaluates single-epoch and averaged checkpoints and benchmarks greedy and beam decoding. The saved beam benchmark reached **9.24% dev CER** and **8.62% local-test CER**. | Course dataset containing `dataset.csv`. The notebook can train its own tokenizers or reuse compatible v2 tokenizers if attached. |
| [Conformer v3 realignment pilot](notebooks/conformer_v3_realignment_kaggle.ipynb) | Uses the trained v3 model to recover high-confidence line matches from up to 24,000 training documents, then fine-tunes for two epochs. It compares both checkpoints on the same 3,000 dev documents and reports CER for documents with matching and differing line counts. | Course dataset containing `dataset.csv` and one copy of `best_conformer_v3_bpe6k.pt`, which includes the tokenizers. |

## Run on Kaggle

1. Import a notebook and attach the course dataset containing `dataset.csv`.
2. Select a GPU accelerator. Enable Internet if the first cell needs to install Python dependencies, then run the notebook from the top.
3. For the realignment pilot, attach `best_conformer_v3_bpe6k.pt` from the saved v3 notebook output or a private Kaggle input. The pilot writes `realignment_stats.json` and `realignment_metrics.json` to `/kaggle/working`. It writes `best_conformer_v3_realigned.pt` when the candidate improves overall dev beam CER. A completed pilot benchmark has yet to be recorded here.
4. For submission inference, attach the official `test.csv` when available. The final inference cells in the v1, v2, and v3 training notebooks can export `submission.csv`.

The Git repository contains the experiment notebooks and this documentation. Checkpoints, tokenizers, course files, and Kaggle outputs are kept in the ignored `local/` directory in the working copy.
