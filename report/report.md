# Egyptian Arabizi to Egyptian Arabic Transliteration — Final Project Report
**Computer Engineering Department, Faculty of Engineering, Cairo University** | Natural Language Processing — Fall 2026 | **Super Awesome Team (Team 13)**

- **Best Public Kaggle LB CER:** `2.122%` (Entry `#59951576`, `trineural_champ_strict.csv`)
- **Best 480-Doc Out-of-Fold CER:** `2.0718%`
- **Best Single Model (480-Doc Audit):** `2.1765% CER` / `6.8126% WER` (V27 Full-Corpus Low-LR Polish (CaseDoc214, 74.6M))
- **Rule Compliance:** 100% trained from scratch on `dataset.csv` (`542,947` pairs). Zero external data, zero pretrained models.

## Team Workload Division
| Member | Kaggle | Contributions |
|---|---|---|
| Abdallah Farag | `@abdallahfaragjr` | CaseDoc214 Long-Context Conformers (V12–V28), Cross-Scored 2-Pass MBR (V30–V32), Tri-Neural Bayesian Ensemble, Demo & Final Packaging |
| Moustafa Hassan | `@moustafahassan04` | Conformer v3 BPE-6k Backbone (P4/P7/P9/V5/V6), Multi-Model Logit Blending & Beam Decoding |
| Youssef Wafa | `@youssefwafa` | Orthogonal Hybrid CE/CTC Families (E1 v4-6k & E2 Char->BPE-2k), Phase-2 Causal LM (PPL 49.39) & Reverse Scorer |
| Omar Hassan Elsherif | `@omarhassan` | Data Preprocessing, Document-Disjoint Split Verification, Error Analysis & Experimental Evaluation |

## 480-Document Audit Evaluation (CER, WER, Exact-Match)
| Model | Family | Params | CER (%) | WER (%) | Doc Exact (%) | Edits |
|---|---|---:|---:|---:|---:|---:|
| E2 Clean FT (Char->BPE2k+CTC) | Char->BPE2k + CTC | 68.5M | 2.8225% | 8.7511% | 0.63% | 17,909 |
| E2 Phase-2 (Char->BPE2k+CTC) | Char->BPE2k + CTC | 68.5M | 2.6008% | 8.0500% | 0.63% | 16,502 |
| E1 Clean FT (v4 BPE-6k+CTC) | BPE-6k v4 + CTC | 78.0M | 2.4340% | 7.6095% | 0.63% | 15,444 |
| V21 Long-Ctx CaseDoc (E1+CTC) | BPE-6k v4 + CTC | 78.4M | 2.3606% | 7.3017% | 0.42% | 14,978 |
| V25 Clean-Prose Polish (E1+CTC) | BPE-6k v4 + CTC | 78.4M | 2.3136% | 7.1940% | 0.42% | 14,680 |
| P7 Solo (BPE-6k v3 Conformer) | BPE-6k v3 Conformer | 74.4M | 2.3089% | 7.0971% | 0.63% | 14,650 |
| V15 CaseDoc154 (doc320) | BPE-6k v3 + CaseDoc | 74.5M | 2.2346% | 6.9930% | 0.63% | 14,179 |
| V24 Clean-Prose Polish (650ch) | BPE-6k v3 + CaseDoc | 74.6M | 2.2044% | 6.8996% | 0.63% | 13,987 |
| V28 3-Model Logit Ensemble (650ch) | Logit Ensemble (3x) | 224M | 2.1896% | 6.8422% | 0.63% | 13,893 |
| V27 Full-Corpus Polish (650ch) | BPE-6k v3 + CaseDoc | 74.6M | 2.1765% | 6.8126% | 0.63% | 13,810 |
| V32 Cross-Scored 2-Pass MBR | 3-Family Noisy-Channel | 4-Model+LM+Rev | 2.1746% | 6.8341% | 0.83% | 13,798 |
| V27 Tri-Neural Bayesian OOF | 18-Model + 3-Neural | Ensemble | 2.0718% | 6.5200% | 1.04% | 13,146 |

## Public Kaggle Leaderboard Progression
| Milestone | Public CER | Entry ID | Notes |
|---|---:|---:|---|
| Early Baseline (Transformer) | 2.535% | `59924122` | Initial seq2seq baseline |
| Conformer v3 (V3) | 2.384% | `59925878` | BPE-6k Conformer |
| P7 Solo (BPE-6k) | 2.203% | `59929405` | Strong solo Conformer |
| V17 Risk Ensemble | 2.189% | `59933867` | Word-risk calibration |
| V18 Beam + V15 Doc | 2.176% | `59934975` | First CaseDoc154 |
| Team Anchor (team2156) | 2.156% | `59935144` | Multi-model team blend |
| V19 Super Ensemble | 2.149% | `59936515` | 7-model 6-beam OOF |
| V19 + Neural LM + Phonetics | 2.138% | `59938775` | 25M LM + 16 phonetic feat |
| V21 Bayes + 74M Rev | 2.127% | `59941887` | +V20 +V21 +74M Reverse +٪ |
| V29 Tri-Neural Super-Ens | 2.124% | `59948008` | +V24 +V29 Char+CTC +LM2 +E2p2 |
| Tri-Neural Champion MBR | 2.122% | `59951576` | +V27 +V28 +V25 +V30 Tri-Neural MBR |

## Error Taxonomy (480-Doc Audit, V24 Solo — 13,987 Edits / 634,509 Chars)
| Category | Edits | Share (%) |
|---|---:|---:|
| Lexical, Phonetic & Dialectal | 9,455 | 67.60% |
| Hamza Orthography (أ/إ/آ/ا) | 2,290 | 16.37% |
| Ta Marbuta / Alif Maqsura (ة/ه، ى/ي) | 1,086 | 7.76% |
| Diacritics & Tanween | 663 | 4.74% |
| Punctuation & Whitespace | 361 | 2.58% |
| Digits & Latin Acronyms | 132 | 0.94% |

## Running the Live Demo
```bash
python demo/app.py --model models/v27_full100_p7.pt
```

See the [README](../README.md) for checkpoint access and reproduction instructions.
