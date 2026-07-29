# CMV Classifier — Detecting Cytomegalovirus in Histopathology Reports

Code for classifying cytomegalovirus (CMV) positivity in histopathology reports
of allogeneic haematopoietic cell transplant (allo-HCT) recipients, by
supervised fine-tuning of clinical language models. Models are fine-tuned with
both **report-level** and **sentence-level** labels to identify CMV-related
evidence at different granularities of clinical text.

> **Data is not included.** The clinical reports are not distributed with this
> repository. See [Data](#data) for the expected file format so you can run the
> pipeline on your own data.

## Study context

The full study developed three types of classifiers for CMV detection:

1. **Rule-based baseline** — MetaMapLite (UMLS CUI extraction with NegEx negation).
2. **Supervised fine-tuned clinical language models** — the main approach, **contained in this repository**.
3. **Prompt-based large language model** — OpenBioLLM-8B, instruction prompt at the report level.

This repository provides the code for approach (2): fine-tuning four BERT-based
clinical language models at both the report level (**Direct**) and the sentence
level (**2-step**). The rule-based baseline and the prompt-based LLM are
described here for context but their code is not part of this repository.

## Fine-tuning paradigms

Supervised fine-tuning (SFT) adapts a pre-trained model to a downstream task by
training it on task-specific labelled examples, so its learned representations
are further adjusted to the target objective. We fine-tune the same four
encoders under two paradigms:

| Paradigm | Description |
|---|---|
| **Direct** (report-level) | Each report is treated as a single input and the model is trained to predict the report-level label directly. |
| **2-step** (sentence-level) | The model is first trained for **sentence-level** CMV classification. Sentence predictions are then aggregated to the report level with an **OR rule**: a report is positive if **any** sentence is predicted positive, otherwise negative (report-level score = max-pooled sentence probability). |

Each paradigm has one training script and writes to its own results folder:

```text
Direct  →  train/train_report_direct.py    →  results_nested_cv/
2-step  →  train/train_sentence_2step.py   →  results_nested_cv_sentence_report_or_fixedhp/
```

Both paradigms are evaluated at the **report level** on the same 279 reports
(52 positive, 227 negative), so their metrics are directly comparable. Only the
2-step paradigm additionally supports **sentence-level** evaluation.

## Clinical language models

Four BERT-based clinical/biomedical encoders are fine-tuned (public Hugging Face
checkpoints):

| Name | Checkpoint | Domain adaptation |
|---|---|---|
| **ClinicalBERT** | `medicalai/ClinicalBERT` | Initialised from BERT, further pre-trained on MIMIC-III clinical notes (de-identified ICU EMR). Captures medical terminology and clinically meaningful relationships. |
| **BioClinicalBERT** | `emilyalsentzer/Bio_ClinicalBERT` | Initialised from BioBERT (PubMed abstracts + PMC articles), further pre-trained on MIMIC-III clinical notes — combines biomedical knowledge with clinical-note adaptation. |
| **Clinical_ModernBERT** | `Simonlee711/Clinical_ModernBERT` | Initialised from ModernBERT, further pre-trained on ~40M PubMed abstracts, MIMIC-IV clinical notes, and medical code/description pairs. Retains ModernBERT's extended 8,192-token context window and domain vocabulary refinements — well suited to longer documents. |
| **BioMed-RoBERTa** | `allenai/biomed_roberta_base` | Adapted from RoBERTa, further pre-trained on 2.68M full-text biomedical/scientific papers (Semantic Scholar). **Not** adapted to clinical notes, so may be less competitive on clinical-domain tasks. |

## Cross-validation & hyperparameters

To maximise the use of the dataset, training and evaluation use **stratified
nested 10-fold cross-validation**. The data is split into 10 outer folds; each
iteration uses ~90% as the outer training set and the held-out 10% as the outer
test set. Within the outer training set, an inner validation loop selects the
best hyperparameters.

- **Direct** (`train_report_direct.py`): a full hyperparameter grid search runs
  in the inner loop of every outer fold.
- **2-step** (`train_sentence_2step.py`): uses **fixed** per-model
  hyperparameters — the settings most frequently selected as best-performing
  across folds (Table 1). These are hard-coded in the script's `MODEL_HPARAMS`.

**Table 1 — fixed hyperparameters used by the 2-step script**

| Model | Learning rate | Weight decay | Warmup ratio |
|---|---|---|---|
| BioMed-RoBERTa | 3e-5 | 0.005 | 0.1 |
| Clinical_ModernBERT | 3e-5 | 0.0 | 0.0 |
| ClinicalBERT | 1e-5 | 0.0 | 0.0 |
| BioClinicalBERT | 2e-5 | 0.0 | 0.1 |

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
evaluation scripts are CPU-only. The training scripts require
`transformers >= 4.41` (they use the `eval_strategy` argument), which is pinned
in `requirements.txt`.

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

**Required columns.** `order_id` must be present and **unique** in both files — it
is the key that links each sentence to its report and that the evaluation scripts
group on (a duplicate `order_id` would silently misroute sentences). The
`extract_errors.py` analysis script additionally expects a `sentence_number`
column in the sentence file.

> **Outputs contain PHI.** The per-fold prediction/error CSVs written under
> `results_*/error_analysis/` embed the **full raw report text** of every row
> (kept for error analysis). They are excluded by `.gitignore` — never commit or
> share them.

**Dataset statistics.** The corpus used in the study contains 279 CMV-mentioned
histopathology reports (52 positive, 227 negative after grouping 3 "unknown"
reports with the negative class); the average report length is ~1,846
characters. At the sentence level, CMV-positive evidence is sparse — only a
small subset of sentences in a positive report carry the positive signal:

**Table 2 — dataset statistics by report type**

| Report type | Reports | Sentences | Positive sentences | Negative sentences |
|---|---|---|---|---|
| Positive | 52 | 2,294 | 162 | 2,132 |
| Negative | 227 | 7,779 | 0 | 7,779 |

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

## Results

Performance is reported as **Precision** (positive predictive value), **Recall**
(sensitivity), and **F1** (their harmonic mean). 95% confidence intervals are
computed with a stratified bootstrap of 10,000 resamples.

### Report-level performance (Table 3)

The fine-tuning rows (Direct and 2-step) are reproduced by
`evaluation/report_level_ci.py`. The baseline and prompt-based LLM rows are shown
for context; their code is not part of this repository.

**Baseline**

| Model | TP | FP | FN | TN | Prec. [95% CI] | Rec. [95% CI] | F1 [95% CI] |
|---|---|---|---|---|---|---|---|
| MetaMapLite | 39 | 67 | 13 | 160 | 0.37 [0.31, 0.43] | 0.75 [0.64, 0.87] | 0.49 [0.42, 0.57] |

**Fine-tuning (Direct)**

| Model | TP | FP | FN | TN | Prec. [95% CI] | Rec. [95% CI] | F1 [95% CI] |
|---|---|---|---|---|---|---|---|
| BioMed-RoBERTa | 39 | 35 | 13 | 192 | 0.53 [0.45, 0.62] | 0.75 [0.64, 0.87] | 0.62 [0.53, 0.70] |
| Clinical_ModernBERT | 35 | 15 | 17 | 212 | 0.70 [0.59, 0.82] | 0.67 [0.54, 0.81] | 0.69 [0.58, 0.78] |
| ClinicalBERT | 37 | 35 | 15 | 192 | 0.51 [0.43, 0.61] | 0.71 [0.58, 0.83] | 0.60 [0.51, 0.69] |
| BioClinicalBERT | 38 | 54 | 14 | 173 | 0.41 [0.35, 0.49] | 0.73 [0.62, 0.85] | 0.53 [0.45, 0.61] |

**Fine-tuning (2-step)**

| Model | TP | FP | FN | TN | Prec. [95% CI] | Rec. [95% CI] | F1 [95% CI] |
|---|---|---|---|---|---|---|---|
| BioMed-RoBERTa | 51 | 14 | 1 | 213 | 0.78 [0.70, 0.88] | 0.98 [0.94, 1.00] | 0.87 [0.81, 0.93] |
| Clinical_ModernBERT | 52 | 11 | 0 | 216 | 0.83 [0.74, 0.91] | 1.00 [1.00, 1.00] | 0.90 [0.85, 0.95] |
| ClinicalBERT | 50 | 9 | 2 | 218 | 0.85 [0.77, 0.91] | 0.96 [0.90, 1.00] | 0.90 [0.85, 0.95] |
| BioClinicalBERT | 51 | 7 | 1 | 220 | 0.88 [0.80, 0.96] | 0.98 [0.94, 1.00] | 0.93 [0.88, 0.97] |

**Prompt-based LLM**

| Model | TP | FP | FN | TN | Prec. [95% CI] | Rec. [95% CI] | F1 [95% CI] |
|---|---|---|---|---|---|---|---|
| OpenBioLLM-8B | 49 | 9 | 3 | 218 | 0.85 [0.77, 0.93] | 0.94 [0.87, 1.00] | 0.89 [0.83, 0.94] |

The rule-based baseline is not robust (low precision, 13 false negatives). Direct
fine-tuning improves over the baseline but remains moderate. The **2-step**
strategy greatly outperforms both the baseline and direct fine-tuning across all
four encoders — every model reaches F1 ≥ 0.87, with marked reductions in both
false positives and false negatives. Clinical_ModernBERT achieves perfect recall
(1.00), desirable in a screening-oriented setting where missed positives are
clinically important. The prompt-based LLM is also strong (F1 0.89) but with
lower recall than the fine-tuned models.

### ROC (report level)

`evaluation/roc_direct_vs_2step.py` produces faceted ROC curves (Direct vs
2-step) with AUROC and 95% CIs (10,000 bootstrap resamples). The report-level
score is the softmax positive probability for Direct, and the max-pooled
sentence-level positive probability for 2-step. The 2-step strategy shifts every
model's ROC curve toward the top-left and increases report-level AUROC by an
average of ~0.18, indicating that using sentence-level evidence before
report-level aggregation better captures local positive findings.

### Sentence-level performance (Table 4)

Only the 2-step strategy supports sentence-level evaluation. Reproduced by
`evaluation/sentence_level_ci.py` (cluster bootstrap over reports).

| Model | TP | FP | FN | TN | Prec. [95% CI] | Rec. [95% CI] | F1 [95% CI] |
|---|---|---|---|---|---|---|---|
| BioMed-RoBERTa | 152 | 23 | 10 | 9888 | 0.87 [0.81, 0.92] | 0.94 [0.89, 0.98] | 0.90 [0.86, 0.94] |
| Clinical_ModernBERT | 152 | 18 | 10 | 9893 | 0.89 [0.84, 0.94] | 0.94 [0.90, 0.97] | 0.92 [0.88, 0.95] |
| ClinicalBERT | 144 | 14 | 18 | 9897 | 0.91 [0.86, 0.96] | 0.89 [0.83, 0.94] | 0.90 [0.86, 0.93] |
| BioClinicalBERT | 150 | 14 | 12 | 9897 | 0.91 [0.86, 0.96] | 0.93 [0.88, 0.97] | 0.92 [0.88, 0.95] |

Clinical_ModernBERT and BioClinicalBERT achieve the best sentence-level F1
(0.92). Clinical_ModernBERT and BioMed-RoBERTa reach the highest recall (0.94);
ClinicalBERT is the most precise (0.91) but with lower recall (0.89).

## License

Released under the MIT License — see [LICENSE](LICENSE).
