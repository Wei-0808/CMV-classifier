# CMV Classifier — Histopathology Report Classification

Detecting cytomegalovirus (CMV) positivity from surgical/histopathology reports
by fine-tuning clinical transformer encoders. This repository contains the code
for two fine-tuning paradigms and the evaluation that produces the report-level
metrics.

> **Data is not included.** The clinical reports are not distributed with this
> repository. See [Data](#data) for the expected file format so you can run the
> pipeline on your own data.

## The two paradigms

| Paradigm | What it does | Training script | Output folder |
|---|---|---|---|
| **Direct** (report-level) | Fine-tune each encoder directly on the **full report text**; predict positive/negative per report. | `train/train_report_direct.py` | `results_nested_cv/` |
| **2-step** (sentence-level) | Fine-tune each encoder on **individual sentences**, then aggregate sentence predictions back to the report level with an **OR rule** (a report is positive if any sentence is predicted positive; scores are max-pooled). | `train/train_sentence_2step.py` | `results_nested_cv_sentence_report_or_fixedhp/` |

Both are evaluated at the **report level** on the same 279 reports (52 positive,
227 negative), so their metrics are directly comparable.

**Cross-validation.** The Direct pipeline runs a 10×3 nested stratified
cross-validation with a hyperparameter grid search in the inner loop. The 2-step
pipeline runs the same outer 10-fold stratified CV but with **fixed**
per-model hyperparameters (selected beforehand from the sentence-level HP
search — hence the `nohp` / `fixedhp` naming), then rolls each fold's sentence
predictions up to the report level.

**Encoders evaluated** (public Hugging Face checkpoints):

| Name | Checkpoint |
|---|---|
| ClinicalBERT | `medicalai/ClinicalBERT` |
| BioClinicalBERT | `emilyalsentzer/Bio_ClinicalBERT` |
| BioMed-RoBERTa | `allenai/biomed_roberta_base` |
| Clinical_ModernBERT | `Simonlee711/Clinical_ModernBERT` |

## Repository layout

```
CMV-classifier/
├── train/
│   ├── train_report_direct.py     # Direct (report-level) fine-tuning  -> results_nested_cv/
│   └── train_sentence_2step.py    # 2-step (sentence-level) fine-tuning -> results_nested_cv_sentence_report_or_fixedhp/
├── evaluation/
│   ├── report_level_ci.py         # report-level P/R/F1 + bootstrap 95% CI (Direct & 2-step)
│   ├── sentence_level_ci.py       # sentence-level P/R/F1 + cluster-bootstrap CI (2-step)
│   ├── roc_direct_vs_2step.py     # faceted ROC curves, Direct vs 2-step (+ AUROC CIs)
│   └── extract_errors.py          # FP/FN report ids and offending sentences (2-step)
├── requirements.txt
├── LICENSE
└── README.md
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

A CUDA-capable GPU is strongly recommended for the training scripts. The
evaluation scripts are CPU-only.

## Data

The data files are **not** in this repository. Place them in a folder (default:
`./Datasets/`) and point `CMV_DATA_DIR` at it. Two Excel files are expected:

**`CMV-reports.xlsx`** — one row per report (required by both paradigms):

| Column | Meaning |
|---|---|
| `order_id` | Unique report identifier |
| `order_results` | Full raw report text |
| `Adjudication ` | Gold label — `Positive` → 1, `Negative`/`Unknown` → 0 (note the trailing space in the column name) |

**`CMV-reports-sentence(in).xlsx`** — one row per sentence (required by the 2-step paradigm only):

| Column | Meaning |
|---|---|
| `order_id` | Report id this sentence belongs to (links to the report file) |
| `order_results` | Sentence text |
| `CMV Positive` | Sentence-level label, `1` = positive |

## Usage

Run everything **from the repository root** so the training scripts write their
`results_*/` folders where the evaluation scripts expect them.

```bash
# where the two .xlsx files live (default: ./Datasets)
export CMV_DATA_DIR=/path/to/Datasets
# repo root that holds the results_* folders (default: current directory)
export CMV_ROOT=.

# ---- Train ----
python train/train_report_direct.py     # -> results_nested_cv/
python train/train_sentence_2step.py    # -> results_nested_cv_sentence_report_or_fixedhp/

# ---- Evaluate ----
python evaluation/report_level_ci.py    # report-level table (Direct + 2-step)
python evaluation/sentence_level_ci.py  # sentence-level table (2-step)
python evaluation/roc_direct_vs_2step.py
python evaluation/extract_errors.py
```

Each training run writes, per model and per outer fold, the full test-row
predictions and error rows under its `results_*/error_analysis/` folder, plus
`metrics_*` summary CSVs. The evaluation scripts pool the 10 out-of-fold test
files (each report appears in exactly one fold → 279 unique reports) and compute
metrics with stratified bootstrap confidence intervals.

## Reference results (report level)

Reproduced by `evaluation/report_level_ci.py`. Columns: TP, FP, FN, TN,
Precision [95% CI], Recall [95% CI], F1 [95% CI].

### Fine-tuning (Direct)

| Model | TP | FP | FN | TN | Precision | Recall | F1 |
|---|---|---|---|---|---|---|---|
| BioMed-RoBERTa | 39 | 35 | 13 | 192 | 0.53 [0.45, 0.62] | 0.75 [0.63, 0.87] | 0.62 [0.53, 0.70] |
| Clinical_ModernBERT | 35 | 15 | 17 | 212 | 0.70 [0.59, 0.82] | 0.67 [0.54, 0.81] | 0.69 [0.58, 0.78] |
| ClinicalBERT | 37 | 35 | 15 | 192 | 0.51 [0.43, 0.61] | 0.71 [0.58, 0.83] | 0.60 [0.51, 0.69] |
| BioClinicalBERT | 38 | 54 | 14 | 173 | 0.41 [0.35, 0.49] | 0.73 [0.62, 0.85] | 0.53 [0.45, 0.61] |

### Fine-tuning (2-step)

| Model | TP | FP | FN | TN | Precision | Recall | F1 |
|---|---|---|---|---|---|---|---|
| BioMed-RoBERTa | 51 | 14 | 1 | 213 | 0.78 [0.70, 0.88] | 0.98 [0.94, 1.00] | 0.87 [0.81, 0.93] |
| Clinical_ModernBERT | 52 | 11 | 0 | 216 | 0.83 [0.74, 0.91] | 1.00 [1.00, 1.00] | 0.90 [0.85, 0.95] |
| ClinicalBERT | 50 | 9 | 2 | 218 | 0.85 [0.77, 0.91] | 0.96 [0.90, 1.00] | 0.90 [0.85, 0.95] |
| BioClinicalBERT | 51 | 7 | 1 | 220 | 0.88 [0.80, 0.96] | 0.98 [0.94, 1.00] | 0.93 [0.88, 0.97] |

The 2-step (sentence-level) paradigm substantially outperforms Direct
(report-level) fine-tuning across all four encoders.

## Author

Wei Han — RMIT University, School of Computing Technologies
(`s4133831@student.rmit.edu.au`)

## License

Released under the MIT License — see [LICENSE](LICENSE).
Copyright (c) 2026 Wei Han, RMIT University, School of Computing Technologies.
