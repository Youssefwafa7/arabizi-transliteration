# Egyptian Arabizi transliteration

Convert Egyptian Arabizi, also known as Franco-Arabic, into Egyptian Arabic script. For example, `ana 3ayz aroo7 el gam3a` becomes **أنا عايز أروح الجامعة**.

Cairo University · Computer Engineering · Natural Language Processing, Fall 2026 · Super Awesome Team (Team 13)

## Results

| Evaluation | System | CER | WER |
| --- | --- | ---: | ---: |
| Kaggle public leaderboard | Tri-Neural Champion ensemble, entry 59951576 | **2.122%** | — |
| 480-document audit, out of fold | Learned span ensemble | **2.0718%** | 6.5200% |
| 480-document audit, single model | V27 CaseDoc Conformer | **2.1765%** | 6.8126% |

The champion improved on Compact P7's **2.203%** public CER by **0.081 percentage points**. CER divides total character edits by total reference characters. WER applies the same calculation to words. The 480-document audit has 634,509 reference characters. The course report records the leaderboard progression, audit results, error analysis, and team contributions. [Final report](report/report.md) · [Aggregate metrics](report/metrics_config.json) · [Competition](https://www.kaggle.com/competitions/arabizi-nlp-f-26-semester)

## Run the local demo

Use Python 3.10 or newer with a compatible PyTorch build. The demo runs on CPU and uses CUDA when available. Place the authorized V27 checkpoint in `models/`, then run these commands from the repository root. [Checkpoint guide](models/README.md)

```bash
python -m pip install -r demo/requirements.txt
python demo/app.py --model models/v27_full100_p7.pt
```

The app serves a local page at `http://127.0.0.1:7860`. It displays the prediction, alternative beams, and inference time. Put `best_egyptian_causal_lm_phase2.pt` in the same model folder to enable optional language-model reranking. The demo illustrates a single model. The reported leaderboard result combines multiple sets of predictions.

## Approach

1. Clean and align Franco and Arabic text while retaining punctuation and document context. The original baselines use document-grouped training, development, and test splits.
2. Train three Conformer families using the course corpus. Two use independent 6,000-piece BPE tokenizers. The third reads Franco characters and predicts 2,000-piece Arabic subwords. The E1 and E2 families combine sequence cross-entropy with CTC.
3. Adapt the models to longer passages. Case embeddings and document features preserve capitalization cues and help the decoder follow the register of each paragraph.
4. Align model predictions and choose local edits using expected character edit distance. For the champion, an Arabic language model, an Arabic-to-Franco reverse Conformer, and an E2 forward scorer verify candidate edits.

The models and tokenizers were built using the course's competition data. Reproduction requires authorized access to those inputs. This repository contains source code, clean notebooks, checkpoint documentation, and aggregate metrics. Course data, test predictions, cached beams, credentials, and model weights stay in private storage. [Competition rules](https://www.kaggle.com/competitions/arabizi-nlp-f-26-semester/rules)

## Repository guide

| Directory | Contents | Start here |
| --- | --- | --- |
| `demo/` | Local web app and inference engine | [App](demo/app.py) |
| `notebooks/` | Training baselines, adaptation, and Kaggle decoding | [Notebook guide](notebooks/README.md) |
| `scripts/` | Candidate generation, rescoring, and final ensemble | [Reproduction guide](scripts/README.md) |
| `report/` | Final project report, evaluation tables, and error taxonomy | [Report](report/report.md) |
| `models/` | Model filenames, roles, and checksums | [Checkpoint guide](models/README.md) |
