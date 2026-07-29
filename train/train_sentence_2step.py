# -*- coding: utf-8 -*-
"""Sentence-level (2-step) fine-tuning of clinical language models for CMV
classification from histopathology reports.

Models are fine-tuned on sentence labels with fixed per-model hyperparameters;
sentence predictions are aggregated to the report level with an OR / max-pool
rule (a report is positive if any sentence is predicted positive). Stratified
outer 10-fold cross-validation, split at the report level so no report's
sentences leak across folds. Writes report- and sentence-level predictions and
error analyses under ./results_nested_cv_sentence_report_or_fixedhp/.

Data location is set via the CMV_DATA_DIR environment variable (default
./Datasets); the raw data is not distributed with this repository.
"""

import numpy as np
import pandas as pd

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments, set_seed, EarlyStoppingCallback
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import precision_recall_fscore_support, accuracy_score, confusion_matrix, average_precision_score, roc_auc_score, matthews_corrcoef, balanced_accuracy_score, brier_score_loss
from datasets import Dataset

import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support, accuracy_score
from collections import Counter

import os
import gc
import random
import re

import time
from itertools import product
from tqdm.auto import tqdm

random.seed(168)
np.random.seed(168)
torch.manual_seed(168)
torch.cuda.manual_seed_all(168)

# ---------------------------------------------------------------------------
# Data location. The raw data is NOT distributed with this repository.
# Point CMV_DATA_DIR at a folder that contains both
#   CMV-reports.xlsx  and  CMV-reports-sentence(in).xlsx   (see README).
#   export CMV_DATA_DIR=/path/to/Datasets
# ---------------------------------------------------------------------------
DATA_DIR = os.environ.get("CMV_DATA_DIR", "Datasets")

# Hugging Face Transformers
set_seed(168)

# !pip install captum
# from captum.attr import LayerIntegratedGradients
# from captum.attr import visualization as viz

"""# Pre-settings"""

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

MODELS = {
    # "BioBERT": "dmis-lab/biobert-base-cased-v1.1",
    "ClinicalBERT": "medicalai/ClinicalBERT",
    "BioClinicalBERT": "emilyalsentzer/Bio_ClinicalBERT",
    "BioMed-RoBERTa": "allenai/biomed_roberta_base",
    "Clinical_ModernBERT": "Simonlee711/Clinical_ModernBERT"
    }

def preprocess_data(df, tokenizer, max_length=512):
    texts = df['order_results'].tolist()
    labels = df['y'].tolist()
    encodings = tokenizer(texts, truncation=True, padding=True, max_length=max_length)
    dataset = torch.utils.data.Dataset()
    dataset.encodings = encodings
    dataset.labels = torch.tensor(labels)
    return dataset

class CustomDataset(torch.utils.data.Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
        item['labels'] = torch.tensor(self.labels[idx])
        return item

def compute_metrics(eval_pred, n_boot=1000, seed=0):
    logits, labels = eval_pred
    if isinstance(logits, torch.Tensor):
        logits = logits.detach().cpu().numpy()
    if isinstance(labels, torch.Tensor):
        labels = labels.detach().cpu().numpy()

    predictions = np.argmax(logits, axis=-1)
    probs = torch.softmax(torch.tensor(logits), dim=-1)[:, 1].numpy()

    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predictions, average='binary', zero_division=0
    )
    acc = accuracy_score(labels, predictions)
    pr_auc = average_precision_score(labels, probs)
    try:
        roc_auc = roc_auc_score(labels, probs)
    except ValueError:
        roc_auc = float('nan')
    mcc = matthews_corrcoef(labels, predictions)
    brier = brier_score_loss(labels, probs)

    results = {
        "accuracy": acc,
        "f1": f1,
        "precision": precision,
        "recall": recall,
        "PR_AUC": pr_auc,
        "ROC_AUC": roc_auc,
        "MCC": mcc,
        "brier": brier
    }
    return {k: (round(float(v), 6) if isinstance(v, (int, float)) else v)
            for k, v in results.items()}

def predict_on_test(texts, tokenizer, model, batch_size=8, max_length=512):
    predictions = []
    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i:i + batch_size]
        encodings = tokenizer(batch_texts, truncation=True, padding=True, max_length=max_length, return_tensors="pt").to(device)
        with torch.no_grad():
            outputs = model(**encodings)
        probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
        batch_predictions = torch.argmax(probs, dim=-1).cpu().tolist()
        predictions.extend(batch_predictions)
    return predictions

def clean_text(text, return_mapping=False):
    """
    Apply simple text preprocessing to reports and convert to lower case
    or return the mapping for character positions.
    v2 from 10.01.24
    """
    # --- FIX: ensure text is a string ---
    if text is None or (isinstance(text, float) and np.isnan(text)):
        text = ""
    else:
        text = str(text)

    if return_mapping:
        # Create a list of character position indices
        mapping = list(range(0, len(text)))

    # Add a full stop before a section header
    pattern = re.compile("(\s*\n\n[A-Z]{5,})")

    if return_mapping:
        # Adjust indices
        i = 0
        tmp = []
        for m in pattern.finditer(text):
            tmp += mapping[i:m.start()] + [np.nan]
            i = m.start()

        tmp += mapping[i:]
        mapping = tmp

    text = pattern.sub(r".\1", text)

    # Separate a plus sign from the preceding word with a space
    pattern = re.compile("(?<=\w)\+(?=\s)")

    if return_mapping:
        # Adjust indices
        i = 0
        tmp = []
        for m in pattern.finditer(text):
            tmp += mapping[i:m.start()] + [np.nan]
            i = m.start()

        tmp += mapping[i:]
        mapping = tmp

    text = pattern.sub(r" +", text)

    # Separate a hyphen from the following word with a space
    pattern = re.compile("(?<=\s)-(?=\w)")

    if return_mapping:
        # Adjust indices
        i = 0
        tmp = []
        for m in pattern.finditer(text):
            tmp += mapping[i:m.end()] + [np.nan]
            i = m.end()

        tmp += mapping[i:]
        mapping = tmp

    text = pattern.sub(r"- ", text)

    # Separate a question mark from the following word with a space
    pattern = re.compile("\?(?=\w)")

    if return_mapping:
        # Adjust indices
        i = 0
        tmp = []
        for m in pattern.finditer(text):
            tmp += mapping[i:m.end()] + [np.nan]
            i = m.end()

        tmp += mapping[i:]
        mapping = tmp

    text = pattern.sub(r"? ", text)

    # Replace semicolon with a space
    pattern = re.compile(";")
    text = pattern.sub(r" ", text)

    # Remove multiple full stops
    pattern = re.compile("\.{2,}")

    if return_mapping:
        # Adjust indices
        li = 0
        tmp = []
        for m in pattern.finditer(text):
            ri = m.start() + 1
            tmp += mapping[li:ri]
            li = m.end()

        tmp += mapping[li:]
        mapping = tmp

    text = pattern.sub(r".", text)

    # Remove multiple spaces
    pattern = re.compile("\s{2,}")

    if return_mapping:
        # Adjust indices
        li = 0
        tmp = []
        for m in pattern.finditer(text):
            ri = m.start() + 1
            tmp += mapping[li:ri]
            li = m.end()

        tmp += mapping[li:]
        mapping = tmp

    text = pattern.sub(r" ", text)

    # Rstrip
    text = text.rstrip()

    # Convert all whitespace characters to space
    pattern = re.compile("\s")
    text = pattern.sub(r" ", text)

    # Convert to lowercase
    text = text.lower()

    if return_mapping:
        return mapping
    else:
        return text

"""# Load Reports

## CMV Histopathology Reports
"""

df_1 = pd.read_excel(os.path.join(DATA_DIR, "CMV-reports.xlsx"))
print(df_1.shape)

df_1.rename(columns={'Adjudication ': 'y'}, inplace=True)
df_1['y'] = df_1['y'].map({'Positive': 1, 'Negative': 0, 'Unknown': 0})
df_1['clean_text'] = df_1['order_results'].apply(clean_text)
df_1.head()

# df_2 = pd.read_excel(os.path.join(DATA_DIR, "CMV-reports.xlsx"), sheet_name="CMV not mentioned")  # optional 2nd sheet
# print(df_2.shape)
# df_2.head()

# df_2.rename(columns={'Adjudication ': 'y'}, inplace=True)
# df_2['y'] = df_2['y'].map({'Positive': 1, 'Negative': 0, 'Unknown': 0})
# df_2['clean_text'] = df_2['order_results'].apply(clean_text)

df_1.iloc[1]

"""# Fine-tuned Classifier

## Based on CMV Reports

### Cross-validation & Full Parameters Tuning
"""

"""
10x Nested Stratified Cross-Validation (REPORT-level splits/eval) + FIXED per-model hyperparameters (NO tuning)
HF Trainer
REPORT-LEVEL evaluation, SENTENCE-LEVEL training (with sentence annotations).

Adds:
- Sentence-level prediction artifacts (VAL + TEST) per outer fold:
  error_analysis/
    <model>_outer<k>_test_SENTENCE_predictions_FULLROW.csv
    <model>_outer<k>_test_SENTENCE_errors_FULLROW.csv
    <model>_outer<k>_SENTENCE_errors_high_conf_top200_FULLROW.csv
    <model>_outer<k>_SENTENCE_errors_low_conf_top200_FULLROW.csv
  (optional audit artifact if enabled):
    <model>_outer<k>_val_SENTENCE_predictions_FULLROW.csv

Keeps:
- Report-level prediction + error analysis CSVs (VAL optional, TEST always).

Thresholds:
- Fixed REPORT threshold = 0.5
- Fixed SENTENCE threshold = 0.5 (for sentence predicted labels)

NOTE:
- Replace clean_text() with your project’s version if needed.
- Define MODELS with your actual checkpoints.
"""

import os
import gc
import time
import json
import re
import numpy as np
import pandas as pd
import torch

from tqdm import tqdm

from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    roc_auc_score,
    average_precision_score,
    matthews_corrcoef,
)

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback,
    DataCollatorWithPadding,
    set_seed,
)

# -----------------------------
# Config
# -----------------------------
SEED = 168
OUTER_SPLITS = 10
OUTER_VAL_RATIO = 0.1

num_train_epochs = 10
per_device_batch_size = 8
max_length = 512

RESULTS_DIR = "./results_nested_cv_sentence_report_or_fixedhp"
ERROR_DIR = os.path.join(RESULTS_DIR, "error_analysis")
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(ERROR_DIR, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -----------------------------
# Fixed thresholds
# -----------------------------
FIXED_REPORT_THRESHOLD = 0.5
FIXED_SENTENCE_THRESHOLD = 0.5

SAVE_OUTER_VAL_PREDICTIONS_FULLROW = True  # report-level audit artifact
SAVE_OUTER_VAL_SENTENCE_PREDICTIONS_FULLROW = True  # sentence-level audit artifact

# -----------------------------
# Fixed per-model hyperparameters (NO tuning)
# -----------------------------
MODEL_HPARAMS = {
    "BioMed-RoBERTa": {"learning_rate": 3e-5, "weight_decay": 0.005, "warmup_ratio": 0.1},
    "Clinical_ModernBERT": {"learning_rate": 3e-5, "weight_decay": 0.0, "warmup_ratio": 0.0},
    "ClinicalBERT": {"learning_rate": 1e-5, "weight_decay": 0.0, "warmup_ratio": 0.0},
    "BioClinicalBERT": {"learning_rate": 2e-5, "weight_decay": 0.0, "warmup_ratio": 0.1},
}

# -----------------------------
# Define your model checkpoints here (REQUIRED)
# -----------------------------

# -----------------------------
# Text cleaning (replace with your own if you already have one)
# -----------------------------
def clean_text(s: str) -> str:
    if s is None:
        return ""
    s = str(s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

# -----------------------------
# Data loading (REPORTS)
# -----------------------------
df_1 = pd.read_excel(os.path.join(DATA_DIR, "CMV-reports.xlsx"))
df_1.rename(columns={"Adjudication ": "y"}, inplace=True)
df_1["y"] = df_1["y"].map({"Positive": 1, "Negative": 0, "Unknown": 0}).fillna(0).astype(int)

df_1["row_id"] = np.arange(len(df_1))
df_1["clean_text"] = df_1["order_results"].apply(clean_text)

y_report = df_1["y"].to_numpy().astype(int)

if "order_id" not in df_1.columns:
    raise ValueError("df_1 must contain column 'order_id' to match sentences to reports.")

report_order_ids = df_1["order_id"].to_numpy()
order_id_to_report_index = {oid: idx for idx, oid in enumerate(report_order_ids)}

print("REPORT dataset shape:", df_1.shape)
print("REPORT label distribution:", dict(zip(*np.unique(y_report, return_counts=True))))

# -----------------------------
# Data loading (SENTENCES)
# -----------------------------
SENT_FILE = os.path.join(DATA_DIR, "CMV-reports-sentence(in).xlsx")
df_s = pd.read_excel(SENT_FILE)
df_s.columns = df_s.columns.str.strip()

required_cols = {"order_id", "order_results", "CMV Positive"}
missing = required_cols - set(df_s.columns)
if missing:
    raise ValueError(f"Sentence file missing required columns: {missing}")

df_s["clean_text"] = df_s["order_results"].apply(clean_text)

# interpret 1 as POSITIVE
df_s["y_sent"] = pd.to_numeric(df_s["CMV Positive"], errors="coerce").fillna(0).astype(int)
df_s["y_sent"] = df_s["y_sent"].clip(0, 1)

# Map each sentence row to its report index
df_s["report_index"] = df_s["order_id"].map(order_id_to_report_index)
df_s = df_s.dropna(subset=["report_index"]).copy()
df_s["report_index"] = df_s["report_index"].astype(int)

# (optional but useful) attach report label to each sentence row
df_s["y_report"] = df_s["report_index"].apply(lambda i: int(y_report[int(i)]))

sentence_texts = df_s["clean_text"].tolist()
y_sent = df_s["y_sent"].to_numpy().astype(int)
sent_report_idx = df_s["report_index"].to_numpy().astype(int)

print("SENTENCE dataset shape:", df_s.shape)
print("SENTENCE label distribution:", dict(zip(*np.unique(y_sent, return_counts=True))))

reports_with_sent = set(df_s["report_index"].unique().tolist())
missing_reports = [i for i in range(len(df_1)) if i not in reports_with_sent]
if len(missing_reports) > 0:
    print(
        f"[WARN] {len(missing_reports)} reports have NO sentences in the sentence file. "
        f"They will have report_prob_pos=0.0 during evaluation unless you add sentences for them."
    )

# -----------------------------
# Dataset + metrics
# -----------------------------
class IndexedDataset(torch.utils.data.Dataset):
    """
    Uses pre-tokenized encodings for full dataset and selects examples by indices.
    Dynamic padding is handled by DataCollatorWithPadding.
    """
    def __init__(self, encodings, labels, indices):
        self.encodings = encodings
        self.labels = labels
        self.indices = np.array(indices)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        i = int(self.indices[idx])
        item = {k: torch.tensor(v[i]) for k, v in self.encodings.items()}
        item["labels"] = torch.tensor(int(self.labels[i]))
        return item


def safe_auc(metric_fn, y_true, y_score):
    try:
        if len(np.unique(y_true)) < 2:
            return 0.0
        return float(metric_fn(y_true, y_score))
    except Exception:
        return 0.0


def fbeta_from_pr(precision: float, recall: float, beta: float = 2.0) -> float:
    p = float(precision)
    r = float(recall)
    b2 = beta * beta
    denom = (b2 * p + r)
    if denom <= 0:
        return 0.0
    return float((1 + b2) * p * r / denom)


def metrics_from_probs(probs_pos: np.ndarray, labels: np.ndarray, threshold: float = 0.5):
    labels = np.asarray(labels).astype(int)
    probs_pos = np.asarray(probs_pos).astype(float)

    preds = (probs_pos >= threshold).astype(int)
    prec, rec, f1, _ = precision_recall_fscore_support(labels, preds, average="binary", zero_division=0)
    f2 = fbeta_from_pr(prec, rec, beta=2.0)

    acc = accuracy_score(labels, preds)
    mcc = matthews_corrcoef(labels, preds)

    roc_auc = safe_auc(roc_auc_score, labels, probs_pos)
    pr_auc = safe_auc(average_precision_score, labels, probs_pos)

    return {
        "accuracy": float(acc),
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(f1),
        "f2": float(f2),
        "roc_auc": float(roc_auc),
        "pr_auc": float(pr_auc),
        "mcc": float(mcc),
    }


def metrics_from_logits(logits: np.ndarray, labels: np.ndarray, threshold: float = 0.5):
    probs_pos = torch.softmax(torch.tensor(logits), dim=-1).numpy()[:, 1]
    return metrics_from_probs(probs_pos, labels, threshold=threshold)


def compute_metrics(eval_pred):
    # training-time eval at threshold=0.5 (SENTENCE-level)
    logits, labels = eval_pred
    return metrics_from_logits(logits, labels, threshold=FIXED_SENTENCE_THRESHOLD)

# -----------------------------
# Sentence->Report aggregation (OR rule via max pooling)
# -----------------------------
def report_probs_from_sentence_probs(
    probs_pos_sent: np.ndarray,
    report_idx_for_each_sentence: np.ndarray,
    report_indices_in_order: np.ndarray,
):
    """
    For each report index in report_indices_in_order, return report_prob_pos = max(sentence_prob_pos).
    If a report has no sentences, prob=0.0.
    """
    probs_pos_sent = np.asarray(probs_pos_sent, dtype=float)
    report_idx_for_each_sentence = np.asarray(report_idx_for_each_sentence, dtype=int)
    report_indices_in_order = np.asarray(report_indices_in_order, dtype=int)

    df_tmp = pd.DataFrame({"report_idx": report_idx_for_each_sentence, "prob": probs_pos_sent})
    max_by_report = df_tmp.groupby("report_idx")["prob"].max()

    out = np.zeros(len(report_indices_in_order), dtype=float)
    for i, ridx in enumerate(report_indices_in_order):
        out[i] = float(max_by_report.get(ridx, 0.0))
    return out


def sentence_indices_for_report_indices(report_indices: np.ndarray, sent_report_idx_all: np.ndarray):
    report_indices = np.asarray(report_indices, dtype=int)
    sent_report_idx_all = np.asarray(sent_report_idx_all, dtype=int)
    mask = np.isin(sent_report_idx_all, report_indices)
    return np.where(mask)[0]

# -----------------------------
# Weighted CE Trainer
# -----------------------------
class WeightedTrainer(Trainer):
    def __init__(self, class_weights=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits

        if self.class_weights is None:
            loss_fct = torch.nn.CrossEntropyLoss()
        else:
            loss_fct = torch.nn.CrossEntropyLoss(weight=self.class_weights.to(logits.device))

        loss = loss_fct(logits, labels)
        return (loss, outputs) if return_outputs else loss


def compute_class_weights_for_indices(labels_all: np.ndarray, train_indices: np.ndarray):
    classes = np.array([0, 1])
    y_train = labels_all[train_indices]
    cw = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
    return torch.tensor(cw, dtype=torch.float)

# -----------------------------
# Split helpers
# -----------------------------
def adjust_splits_if_needed(labels: np.ndarray, desired_splits: int, min_splits: int = 2):
    counts = np.bincount(labels) if labels.size else np.array([0])
    if counts.size < 2:
        return min_splits
    min_class = int(counts.min())
    if min_class < desired_splits:
        return max(min_splits, min_class)
    return desired_splits


def stratified_train_val_from_outer_train(outer_train_idx, y_all, val_ratio, seed):
    y_outer = y_all[outer_train_idx]
    sss = StratifiedShuffleSplit(n_splits=1, test_size=val_ratio, random_state=seed)
    fit_rel, val_rel = next(sss.split(np.zeros(len(outer_train_idx)), y_outer))
    outer_fit_idx = outer_train_idx[fit_rel]
    outer_val_idx = outer_train_idx[val_rel]
    return outer_fit_idx, outer_val_idx

# -----------------------------
# Report-level error analysis saving (FULL report rows + report predictions)
# -----------------------------
def save_fold_error_analysis_fullrow(
    save_dir: str,
    model_name: str,
    outer_fold: int,
    split_name: str,            # "test" or "val"
    indices: np.ndarray,        # REPORT indices
    df_all: pd.DataFrame,       # REPORT df
    y_true: np.ndarray,         # REPORT labels aligned with indices
    probs_pos: np.ndarray,      # REPORT prob_pos aligned with indices (max sentence prob)
    y_pred: np.ndarray,         # REPORT preds aligned with indices
    threshold_used: float,
):
    os.makedirs(save_dir, exist_ok=True)

    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    probs_pos = np.asarray(probs_pos).astype(float)

    probs_neg = 1.0 - probs_pos
    confidence = np.maximum(probs_pos, probs_neg)

    def error_type(t, p):
        if t == 1 and p == 0:
            return "FN"
        if t == 0 and p == 1:
            return "FP"
        return "OK"

    base = df_all.iloc[indices].copy()
    base.insert(0, "orig_index", indices)

    base["model_name"] = model_name
    base["outer_fold"] = outer_fold
    base["split"] = split_name
    base["threshold_used"] = float(threshold_used)

    base["y_true"] = y_true
    base["y_pred"] = y_pred
    base["prob_pos"] = probs_pos
    base["prob_neg"] = probs_neg
    base["confidence"] = confidence
    base["aggregation_rule"] = "OR_any_sentence_positive (max_pool)"
    base["threshold_mode"] = "fixed_0.5"
    base["error_type"] = [error_type(t, p) for t, p in zip(y_true, y_pred)]

    df_err = base[base["error_type"].isin(["FP", "FN"])].copy()
    df_err_high_conf = df_err.sort_values("confidence", ascending=False)
    df_err_low_conf = df_err.sort_values("confidence", ascending=True)

    if split_name == "test":
        base.to_csv(
            os.path.join(save_dir, f"{model_name}_outer{outer_fold}_test_REPORT_predictions_FULLROW.csv"),
            index=False,
        )
        df_err.to_csv(
            os.path.join(save_dir, f"{model_name}_outer{outer_fold}_test_REPORT_errors_FULLROW.csv"),
            index=False,
        )
        df_err_high_conf.head(200).to_csv(
            os.path.join(save_dir, f"{model_name}_outer{outer_fold}_REPORT_errors_high_conf_top200_FULLROW.csv"),
            index=False,
        )
        df_err_low_conf.head(200).to_csv(
            os.path.join(save_dir, f"{model_name}_outer{outer_fold}_REPORT_errors_low_conf_top200_FULLROW.csv"),
            index=False,
        )
    else:
        base.to_csv(
            os.path.join(save_dir, f"{model_name}_outer{outer_fold}_val_REPORT_predictions_FULLROW.csv"),
            index=False,
        )

    return base["error_type"].value_counts().to_dict()

# -----------------------------
# NEW: Sentence-level prediction saving (FULL sentence rows + sentence predictions)
# -----------------------------
def save_fold_sentence_predictions_fullrow(
    save_dir: str,
    model_name: str,
    outer_fold: int,
    split_name: str,              # "test" or "val"
    sent_indices: np.ndarray,     # SENTENCE row indices into df_s
    df_sent_all: pd.DataFrame,    # SENTENCE df (already aligned/mapped)
    probs_pos_sent: np.ndarray,   # sentence prob_pos aligned with sent_indices
    threshold_used: float,
):
    os.makedirs(save_dir, exist_ok=True)

    sent_indices = np.asarray(sent_indices, dtype=int)
    probs_pos_sent = np.asarray(probs_pos_sent, dtype=float)

    base = df_sent_all.iloc[sent_indices].copy()
    base.insert(0, "orig_sent_index", sent_indices)

    # true/pred
    y_true = base["y_sent"].astype(int).to_numpy()
    y_pred = (probs_pos_sent >= threshold_used).astype(int)

    probs_neg = 1.0 - probs_pos_sent
    confidence = np.maximum(probs_pos_sent, probs_neg)

    def error_type(t, p):
        if t == 1 and p == 0:
            return "FN"
        if t == 0 and p == 1:
            return "FP"
        return "OK"

    # metadata + preds
    base["model_name"] = model_name
    base["outer_fold"] = outer_fold
    base["split"] = split_name
    base["threshold_used"] = float(threshold_used)

    base["y_true_sent"] = y_true
    base["y_pred_sent"] = y_pred
    base["prob_pos_sent"] = probs_pos_sent
    base["prob_neg_sent"] = probs_neg
    base["confidence_sent"] = confidence
    base["threshold_mode"] = "fixed_0.5"
    base["error_type_sent"] = [error_type(t, p) for t, p in zip(y_true, y_pred)]

    df_err = base[base["error_type_sent"].isin(["FP", "FN"])].copy()
    df_err_high_conf = df_err.sort_values("confidence_sent", ascending=False)
    df_err_low_conf = df_err.sort_values("confidence_sent", ascending=True)

    if split_name == "test":
        base.to_csv(
            os.path.join(save_dir, f"{model_name}_outer{outer_fold}_test_SENTENCE_predictions_FULLROW.csv"),
            index=False,
        )
        df_err.to_csv(
            os.path.join(save_dir, f"{model_name}_outer{outer_fold}_test_SENTENCE_errors_FULLROW.csv"),
            index=False,
        )
        df_err_high_conf.head(200).to_csv(
            os.path.join(save_dir, f"{model_name}_outer{outer_fold}_SENTENCE_errors_high_conf_top200_FULLROW.csv"),
            index=False,
        )
        df_err_low_conf.head(200).to_csv(
            os.path.join(save_dir, f"{model_name}_outer{outer_fold}_SENTENCE_errors_low_conf_top200_FULLROW.csv"),
            index=False,
        )
    else:
        base.to_csv(
            os.path.join(save_dir, f"{model_name}_outer{outer_fold}_val_SENTENCE_predictions_FULLROW.csv"),
            index=False,
        )

    return base["error_type_sent"].value_counts().to_dict()

# -----------------------------
# Outer CV per model (SENTENCE training, REPORT eval) - NO HP TUNING
# -----------------------------
def run_outer_cv_for_model(model_name: str, model_ckpt: str):
    set_seed(SEED)

    if model_name not in MODEL_HPARAMS:
        raise ValueError(
            f"Missing fixed hyperparameters for model_name='{model_name}'. Add it to MODEL_HPARAMS."
        )

    hp = MODEL_HPARAMS[model_name]
    lr = float(hp["learning_rate"])
    wd = float(hp["weight_decay"])
    wr = float(hp["warmup_ratio"])

    tokenizer = AutoTokenizer.from_pretrained(model_ckpt)

    added_pad = False
    if tokenizer.pad_token is None:
        if tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token
        else:
            tokenizer.add_special_tokens({"pad_token": "[PAD]"})
            added_pad = True

    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    # Tokenize SENTENCES once
    encodings = tokenizer(
        sentence_texts,
        truncation=True,
        max_length=max_length,
        padding=False,
    )

    outer_splits = adjust_splits_if_needed(y_report, OUTER_SPLITS)
    if outer_splits != OUTER_SPLITS:
        print(f"[WARN] {model_name}: OUTER_SPLITS {OUTER_SPLITS} -> {outer_splits} (minority class too small).")

    outer_cv = StratifiedKFold(n_splits=outer_splits, shuffle=True, random_state=SEED)

    outer_fold_records = []

    for outer_fold, (outer_train_idx, outer_test_idx) in enumerate(
        outer_cv.split(np.zeros(len(y_report)), y_report), start=1
    ):
        print(f"\n[{model_name}] OUTER fold {outer_fold}/{outer_splits} | FIXED HP: lr={lr} wd={wd} wr={wr}")

        outer_fit_reports, outer_val_reports = stratified_train_val_from_outer_train(
            outer_train_idx, y_report, OUTER_VAL_RATIO, SEED
        )

        outer_fit_sent_idx = sentence_indices_for_report_indices(outer_fit_reports, sent_report_idx)
        outer_val_sent_idx = sentence_indices_for_report_indices(outer_val_reports, sent_report_idx)
        outer_test_sent_idx = sentence_indices_for_report_indices(outer_test_idx, sent_report_idx)

        # Guards (can happen if many reports have no sentences)
        if len(outer_fit_sent_idx) == 0:
            print(f"[WARN] {model_name} OUTER{outer_fold}: outer_fit has 0 sentences. Skipping fold.")
            continue
        if len(outer_val_sent_idx) == 0:
            print(f"[WARN] {model_name} OUTER{outer_fold}: outer_val has 0 sentences. Skipping fold.")
            continue
        if len(outer_test_sent_idx) == 0:
            print(f"[WARN] {model_name} OUTER{outer_fold}: outer_test has 0 sentences. Skipping fold.")
            continue

        train_ds_outer = IndexedDataset(encodings, y_sent, outer_fit_sent_idx)
        val_ds_outer = IndexedDataset(encodings, y_sent, outer_val_sent_idx)
        test_ds_outer = IndexedDataset(encodings, y_sent, outer_test_sent_idx)

        class_weights_outer = compute_class_weights_for_indices(y_sent, outer_fit_sent_idx)

        run_id_outer = f"{model_name}_OUTER{outer_fold}"
        out_dir_outer = os.path.join(RESULTS_DIR, "checkpoints", run_id_outer)

        training_args_outer = TrainingArguments(
            output_dir=out_dir_outer,
            eval_strategy="epoch",
            save_strategy="epoch",
            logging_strategy="epoch",
            per_device_train_batch_size=per_device_batch_size,
            per_device_eval_batch_size=per_device_batch_size,
            num_train_epochs=num_train_epochs,
            learning_rate=lr,
            weight_decay=wd,
            warmup_ratio=wr,
            lr_scheduler_type="linear",
            metric_for_best_model="eval_f1",  # sentence-level F1 (thr=0.5)
            greater_is_better=True,
            load_best_model_at_end=True,
            save_total_limit=1,
            report_to="none",
            fp16=False,
            seed=SEED,
            data_seed=SEED,
        )

        model_outer = AutoModelForSequenceClassification.from_pretrained(model_ckpt, num_labels=2).to(device)

        if added_pad:
            model_outer.resize_token_embeddings(len(tokenizer))

        if model_outer.config.pad_token_id is None and tokenizer.pad_token_id is not None:
            model_outer.config.pad_token_id = tokenizer.pad_token_id

        trainer_outer = WeightedTrainer(
            model=model_outer,
            args=training_args_outer,
            train_dataset=train_ds_outer,
            eval_dataset=val_ds_outer,
            tokenizer=tokenizer,
            data_collator=data_collator,
            compute_metrics=compute_metrics,
            callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
            class_weights=class_weights_outer,
        )

        start_time = time.time()
        trainer_outer.train()
        train_time_sec = time.time() - start_time

        # -----------------------------
        # SENTENCE-LEVEL predictions (VAL)
        # -----------------------------
        pred_val = trainer_outer.predict(val_ds_outer)
        logits_val = pred_val.predictions
        probs_pos_val_sent = torch.softmax(torch.tensor(logits_val), dim=-1).numpy()[:, 1]

        if SAVE_OUTER_VAL_SENTENCE_PREDICTIONS_FULLROW:
            _ = save_fold_sentence_predictions_fullrow(
                save_dir=ERROR_DIR,
                model_name=model_name,
                outer_fold=outer_fold,
                split_name="val",
                sent_indices=np.array(outer_val_sent_idx),
                df_sent_all=df_s,
                probs_pos_sent=probs_pos_val_sent,
                threshold_used=FIXED_SENTENCE_THRESHOLD,
            )

        # -----------------------------
        # REPORT-LEVEL evaluation (VAL) via max-pool OR
        # -----------------------------
        report_probs_val = report_probs_from_sentence_probs(
            probs_pos_sent=probs_pos_val_sent,
            report_idx_for_each_sentence=sent_report_idx[outer_val_sent_idx],
            report_indices_in_order=outer_val_reports,
        )
        y_true_val_reports = y_report[outer_val_reports]
        val_metrics_fixed = metrics_from_probs(
            report_probs_val, y_true_val_reports, threshold=FIXED_REPORT_THRESHOLD
        )

        print(
            f"[{model_name}] OUTER{outer_fold} REPORT metrics on OUTER-VAL | "
            f"threshold={FIXED_REPORT_THRESHOLD:.2f} | "
            f"Rec={val_metrics_fixed['recall']:.4f} Prec={val_metrics_fixed['precision']:.4f} "
            f"F1={val_metrics_fixed['f1']:.4f} F2={val_metrics_fixed['f2']:.4f} "
            f"PR-AUC={val_metrics_fixed['pr_auc']:.4f}"
        )

        if SAVE_OUTER_VAL_PREDICTIONS_FULLROW:
            y_pred_val_reports = (report_probs_val >= FIXED_REPORT_THRESHOLD).astype(int)
            _ = save_fold_error_analysis_fullrow(
                save_dir=ERROR_DIR,
                model_name=model_name,
                outer_fold=outer_fold,
                split_name="val",
                indices=np.array(outer_val_reports),
                df_all=df_1,
                y_true=y_true_val_reports,
                probs_pos=report_probs_val,
                y_pred=y_pred_val_reports,
                threshold_used=FIXED_REPORT_THRESHOLD,
            )

        # -----------------------------
        # SENTENCE-LEVEL predictions (TEST)
        # -----------------------------
        pred_test = trainer_outer.predict(test_ds_outer)
        logits_test = pred_test.predictions
        probs_pos_test_sent = torch.softmax(torch.tensor(logits_test), dim=-1).numpy()[:, 1]

        # Save sentence predictions + sentence predicted labels (what you asked for)
        sent_err_counts = save_fold_sentence_predictions_fullrow(
            save_dir=ERROR_DIR,
            model_name=model_name,
            outer_fold=outer_fold,
            split_name="test",
            sent_indices=np.array(outer_test_sent_idx),
            df_sent_all=df_s,
            probs_pos_sent=probs_pos_test_sent,
            threshold_used=FIXED_SENTENCE_THRESHOLD,
        )

        # -----------------------------
        # REPORT-LEVEL evaluation (TEST) via max-pool OR
        # -----------------------------
        report_probs_test = report_probs_from_sentence_probs(
            probs_pos_sent=probs_pos_test_sent,
            report_idx_for_each_sentence=sent_report_idx[outer_test_sent_idx],
            report_indices_in_order=outer_test_idx,
        )
        y_true_test_reports = y_report[outer_test_idx]
        y_pred_test_reports = (report_probs_test >= FIXED_REPORT_THRESHOLD).astype(int)

        test_metrics_fixed = metrics_from_probs(
            report_probs_test, y_true_test_reports, threshold=FIXED_REPORT_THRESHOLD
        )

        report_err_counts = save_fold_error_analysis_fullrow(
            save_dir=ERROR_DIR,
            model_name=model_name,
            outer_fold=outer_fold,
            split_name="test",
            indices=np.array(outer_test_idx),
            df_all=df_1,
            y_true=y_true_test_reports,
            probs_pos=report_probs_test,
            y_pred=y_pred_test_reports,
            threshold_used=FIXED_REPORT_THRESHOLD,
        )

        record = {
            "model_name": model_name,
            "model_ckpt": model_ckpt,
            "outer_fold": outer_fold,
            "outer_splits": outer_splits,
            "fixed_hp": {"learning_rate": lr, "weight_decay": wd, "warmup_ratio": wr},
            "threshold_mode": "fixed_0.5",
            "threshold_used_report": float(FIXED_REPORT_THRESHOLD),
            "threshold_used_sentence": float(FIXED_SENTENCE_THRESHOLD),
            "val_metrics_at_threshold_REPORT": val_metrics_fixed,
            "test_metrics_REPORT": test_metrics_fixed,
            "error_counts_REPORT": report_err_counts,
            "error_counts_SENTENCE": sent_err_counts,
            "train_time_sec": float(train_time_sec),
        }
        outer_fold_records.append(record)

        print(
            f"[{model_name}] OUTER{outer_fold} TEST REPORT (thr={FIXED_REPORT_THRESHOLD:.2f}) | "
            f"F1={test_metrics_fixed['f1']:.4f} F2={test_metrics_fixed['f2']:.4f} "
            f"PR-AUC={test_metrics_fixed['pr_auc']:.4f} ROC-AUC={test_metrics_fixed['roc_auc']:.4f} "
            f"Rec={test_metrics_fixed['recall']:.4f} Prec={test_metrics_fixed['precision']:.4f} "
            f"MCC={test_metrics_fixed['mcc']:.4f} Acc={test_metrics_fixed['accuracy']:.4f} | "
            f"REPORT_errors={report_err_counts} | SENT_errors={sent_err_counts} | time={train_time_sec/60:.2f} min"
        )

        del trainer_outer, model_outer
        torch.cuda.empty_cache()
        gc.collect()

    return outer_fold_records

# -----------------------------
# Run all models + save summaries
# -----------------------------
if __name__ == "__main__":
    if "MODELS" not in globals() or not MODELS:
        raise ValueError(
            "MODELS is empty or undefined. Please define MODELS = {name: checkpoint, ...} before running."
        )

    for m in MODELS.keys():
        if m not in MODEL_HPARAMS:
            raise ValueError(f"Model '{m}' is missing from MODEL_HPARAMS. Add its fixed HPs there.")

    all_outer_records = []

    for model_name, model_ckpt in tqdm(list(MODELS.items()), desc="Models (outer CV, fixed HPs)"):
        model_records = run_outer_cv_for_model(model_name, model_ckpt)
        all_outer_records.extend(model_records)

        with open(os.path.join(RESULTS_DIR, f"{model_name}_outer_records.json"), "w") as f:
            json.dump(model_records, f, indent=2)

    # Flatten outer fold records to CSV (REPORT metrics)
    flat_rows = []
    for r in all_outer_records:
        row = {
            "model_name": r["model_name"],
            "model_ckpt": r["model_ckpt"],
            "outer_fold": r["outer_fold"],
            "outer_splits": r["outer_splits"],
            "train_time_sec": r["train_time_sec"],
            # fixed HPs
            "lr": r["fixed_hp"]["learning_rate"],
            "wd": r["fixed_hp"]["weight_decay"],
            "wr": r["fixed_hp"]["warmup_ratio"],
            # thresholds
            "threshold_mode": r["threshold_mode"],
            "threshold_used_report": r["threshold_used_report"],
            "threshold_used_sentence": r["threshold_used_sentence"],
            # test metrics (REPORT)
            "test_f1": r["test_metrics_REPORT"]["f1"],
            "test_f2": r["test_metrics_REPORT"]["f2"],
            "test_pr_auc": r["test_metrics_REPORT"]["pr_auc"],
            "test_roc_auc": r["test_metrics_REPORT"]["roc_auc"],
            "test_mcc": r["test_metrics_REPORT"]["mcc"],
            "test_accuracy": r["test_metrics_REPORT"]["accuracy"],
            "test_precision": r["test_metrics_REPORT"]["precision"],
            "test_recall": r["test_metrics_REPORT"]["recall"],
            # report error counts
            "n_REPORT_FP": r["error_counts_REPORT"].get("FP", 0),
            "n_REPORT_FN": r["error_counts_REPORT"].get("FN", 0),
            "n_REPORT_OK": r["error_counts_REPORT"].get("OK", 0),
            # sentence error counts
            "n_SENT_FP": r["error_counts_SENTENCE"].get("FP", 0),
            "n_SENT_FN": r["error_counts_SENTENCE"].get("FN", 0),
            "n_SENT_OK": r["error_counts_SENTENCE"].get("OK", 0),
        }
        flat_rows.append(row)

    df_outer = pd.DataFrame(flat_rows)
    df_outer.to_csv(os.path.join(RESULTS_DIR, "metrics_outer_folds_REPORT.csv"), index=False)

    # Summary mean ± std across outer folds per model (REPORT)
    summary_rows = []
    for model_name in df_outer["model_name"].unique():
        sub = df_outer[df_outer["model_name"] == model_name].copy()

        def mean_std(col):
            vals = sub[col].astype(float).to_numpy()
            mean = float(np.mean(vals))
            std = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            return mean, std

        f1_m, f1_s = mean_std("test_f1")
        f2_m, f2_s = mean_std("test_f2")
        pr_m, pr_s = mean_std("test_pr_auc")
        roc_m, roc_s = mean_std("test_roc_auc")
        mcc_m, mcc_s = mean_std("test_mcc")
        acc_m, acc_s = mean_std("test_accuracy")
        rec_m, rec_s = mean_std("test_recall")
        prec_m, prec_s = mean_std("test_precision")

        summary_rows.append(
            {
                "model_name": model_name,
                "outer_folds_used": int(sub["outer_fold"].nunique()),
                "threshold_mode": "fixed_0.5",
                "threshold_report": float(sub["threshold_used_report"].iloc[0]),
                "threshold_sentence": float(sub["threshold_used_sentence"].iloc[0]),
                "test_recall_mean": rec_m,
                "test_recall_std": rec_s,
                "test_precision_mean": prec_m,
                "test_precision_std": prec_s,
                "test_f1_mean": f1_m,
                "test_f1_std": f1_s,
                "test_f2_mean": f2_m,
                "test_f2_std": f2_s,
                "test_pr_auc_mean": pr_m,
                "test_pr_auc_std": pr_s,
                "test_roc_auc_mean": roc_m,
                "test_roc_auc_std": roc_s,
                "test_mcc_mean": mcc_m,
                "test_mcc_std": mcc_s,
                "test_accuracy_mean": acc_m,
                "test_accuracy_std": acc_s,
                "avg_train_time_min": float(sub["train_time_sec"].mean() / 60.0),
                "fixed_lr": float(sub["lr"].iloc[0]),
                "fixed_wd": float(sub["wd"].iloc[0]),
                "fixed_wr": float(sub["wr"].iloc[0]),
            }
        )

    df_summary = pd.DataFrame(summary_rows).sort_values("test_f2_mean", ascending=False)
    df_summary.to_csv(os.path.join(RESULTS_DIR, "metrics_summary_by_model_REPORT.csv"), index=False)

    print("\n=== Summary (mean ± std across outer folds; REPORT uses fixed thr=0.5; OR aggregation; fixed HPs) ===")
    for _, s in df_summary.iterrows():
        print(
            f"{s['model_name']:<18} | "
            f"Rec={s['test_recall_mean']:.4f}±{s['test_recall_std']:.4f} | "
            f"Prec={s['test_precision_mean']:.4f}±{s['test_precision_std']:.4f} | "
            f"F1={s['test_f1_mean']:.4f}±{s['test_f1_std']:.4f} | "
            f"F2={s['test_f2_mean']:.4f}±{s['test_f2_std']:.4f} | "
            f"PR-AUC={s['test_pr_auc_mean']:.4f}±{s['test_pr_auc_std']:.4f} | "
            f"ROC-AUC={s['test_roc_auc_mean']:.4f}±{s['test_roc_auc_std']:.4f} | "
            f"MCC={s['test_mcc_mean']:.4f}±{s['test_mcc_std']:.4f} | "
            f"Acc={s['test_accuracy_mean']:.4f}±{s['test_accuracy_std']:.4f} | "
            f"avg_time={s['avg_train_time_min']:.2f} min"
        )

    print(f"\nSaved fold metrics to: {os.path.join(RESULTS_DIR, 'metrics_outer_folds_REPORT.csv')}")
    print(f"Saved summary metrics to: {os.path.join(RESULTS_DIR, 'metrics_summary_by_model_REPORT.csv')}")
    print(f"Saved FULL-row error analysis CSVs (REPORT + SENTENCE) to: {ERROR_DIR}")