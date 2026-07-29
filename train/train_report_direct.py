# -*- coding: utf-8 -*-
"""Report-level (Direct) fine-tuning of clinical language models for CMV
classification from histopathology reports.

Stratified nested 10-fold cross-validation (outer 10 x inner 3) with an inner
hyperparameter grid search. Per model and outer fold, writes full test-row
predictions and error analyses under ./results_nested_cv/error_analysis/.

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
# Point CMV_DATA_DIR at a folder that contains CMV-reports.xlsx (see README).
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
10x3 Nested Stratified Cross-Validation + Hyperparameter Grid Search (HF Trainer)
- Outer loop (≈10 folds): unbiased evaluation on outer-test fold
- Inner loop (≈3 folds): hyperparameter selection on outer-train only
- Class imbalance:
  (a) stratified splits everywhere
  (b) optional class-weighted loss (enabled below)
- Error analysis:
  Saves FULL original rows (all columns from df_1) for each outer-test fold, plus predictions.

Outputs (default):
./results_nested_cv/
  metrics_outer_folds.csv
  metrics_summary_by_model.csv
  error_analysis/
    <model>_outer<k>_test_predictions_FULLROW.csv
    <model>_outer<k>_test_errors_FULLROW.csv
    <model>_outer<k>_errors_high_conf_top200_FULLROW.csv
    <model>_outer<k>_errors_low_conf_top200_FULLROW.csv
"""

import os
import gc
import time
import json
import numpy as np
import pandas as pd
import torch

from tqdm import tqdm
from itertools import product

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
INNER_SPLITS = 3
OUTER_VAL_RATIO = 0.1

learning_rates = [1e-5, 2e-5, 3e-5]
weight_decays = [0.0, 0.005, 0.01]
warmup_ratios = [0.0, 0.1]

num_train_epochs = 10
per_device_batch_size = 8
max_length = 512

RESULTS_DIR = "./results_nested_cv"
ERROR_DIR = os.path.join(RESULTS_DIR, "error_analysis")
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(ERROR_DIR, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -----------------------------
# Data loading
# -----------------------------
df_1 = pd.read_excel(os.path.join(DATA_DIR, "CMV-reports.xlsx"))
df_1.rename(columns={"Adjudication ": "y"}, inplace=True)
df_1["y"] = df_1["y"].map({"Positive": 1, "Negative": 0, "Unknown": 0}).fillna(0).astype(int)

df_1["row_id"] = np.arange(len(df_1))

# Clean text (use your clean_text function)
df_1["clean_text"] = df_1["order_results"].apply(clean_text).fillna("")

texts = df_1["clean_text"].tolist()
y = df_1["y"].to_numpy().astype(int)

print("Dataset shape:", df_1.shape)
print("Label distribution:", dict(zip(*np.unique(y, return_counts=True))))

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
    """
    AUC metrics can fail if y_true has only one class in a fold.
    Return 0.0 in that case.
    """
    try:
        if len(np.unique(y_true)) < 2:
            return 0.0
        return float(metric_fn(y_true, y_score))
    except Exception:
        return 0.0


def metrics_from_logits(logits: np.ndarray, labels: np.ndarray, threshold: float = 0.5):
    labels = np.asarray(labels).astype(int)
    probs_pos = torch.softmax(torch.tensor(logits), dim=-1).numpy()[:, 1]
    preds = (probs_pos >= threshold).astype(int)

    prec, rec, f1, _ = precision_recall_fscore_support(labels, preds, average="binary", zero_division=0)
    acc = accuracy_score(labels, preds)
    mcc = matthews_corrcoef(labels, preds)

    roc_auc = safe_auc(roc_auc_score, labels, probs_pos)
    pr_auc = safe_auc(average_precision_score, labels, probs_pos)

    return {
        "accuracy": float(acc),
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(f1),
        "roc_auc": float(roc_auc),
        "pr_auc": float(pr_auc),
        "mcc": float(mcc),
    }


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    return metrics_from_logits(logits, labels, threshold=0.5)

# -----------------------------
# Optional: class-weighted loss for imbalance (enabled)
# -----------------------------
class WeightedTrainer(Trainer):
    def __init__(self, class_weights=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        """
        Compatible with newer Transformers which may pass num_items_in_batch.
        """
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
    """
    Returns torch.FloatTensor of class weights [w0, w1] using sklearn 'balanced'.
    """
    classes = np.array([0, 1])
    y_train = labels_all[train_indices]
    cw = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
    return torch.tensor(cw, dtype=torch.float)

# -----------------------------
# Split helpers
# -----------------------------
def adjust_splits_if_needed(labels: np.ndarray, desired_splits: int, min_splits: int = 2):
    """
    If minority class count < desired_splits, reduce splits safely.
    """
    counts = np.bincount(labels) if labels.size else np.array([0])
    if counts.size < 2:
        return min_splits
    min_class = int(counts.min())
    if min_class < desired_splits:
        return max(min_splits, min_class)
    return desired_splits


def stratified_train_val_from_outer_train(outer_train_idx, y_all, val_ratio, seed):
    """
    Create a small validation split from outer-train for early stopping / checkpoint selection.
    """
    y_outer = y_all[outer_train_idx]
    sss = StratifiedShuffleSplit(n_splits=1, test_size=val_ratio, random_state=seed)
    fit_rel, val_rel = next(sss.split(np.zeros(len(outer_train_idx)), y_outer))
    outer_fit_idx = outer_train_idx[fit_rel]
    outer_val_idx = outer_train_idx[val_rel]
    return outer_fit_idx, outer_val_idx

# -----------------------------
# Error analysis: save FULL original rows + predictions
# -----------------------------
def save_fold_error_analysis_fullrow(
    save_dir: str,
    model_name: str,
    outer_fold: int,
    test_indices: np.ndarray,
    df_all: pd.DataFrame,      # full original dataframe
    y_true: np.ndarray,
    probs_pos: np.ndarray,
    y_pred: np.ndarray,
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

    # Pull full rows
    base = df_all.iloc[test_indices].copy()
    base.insert(0, "orig_index", test_indices)

    # Append prediction columns
    base["model_name"] = model_name
    base["outer_fold"] = outer_fold
    base["y_true"] = y_true
    base["y_pred"] = y_pred
    base["prob_pos"] = probs_pos
    base["prob_neg"] = probs_neg
    base["confidence"] = confidence
    base["error_type"] = [error_type(t, p) for t, p in zip(y_true, y_pred)]

    df_err = base[base["error_type"].isin(["FP", "FN"])].copy()
    df_err_high_conf = df_err.sort_values("confidence", ascending=False)
    df_err_low_conf = df_err.sort_values("confidence", ascending=True)

    base.to_csv(
        os.path.join(save_dir, f"{model_name}_outer{outer_fold}_test_predictions_FULLROW.csv"),
        index=False,
    )
    df_err.to_csv(
        os.path.join(save_dir, f"{model_name}_outer{outer_fold}_test_errors_FULLROW.csv"),
        index=False,
    )
    df_err_high_conf.head(200).to_csv(
        os.path.join(save_dir, f"{model_name}_outer{outer_fold}_errors_high_conf_top200_FULLROW.csv"),
        index=False,
    )
    df_err_low_conf.head(200).to_csv(
        os.path.join(save_dir, f"{model_name}_outer{outer_fold}_errors_low_conf_top200_FULLROW.csv"),
        index=False,
    )

    return base["error_type"].value_counts().to_dict()

# -----------------------------
# Inner-loop utility: choose best epoch metrics from log_history (no checkpoint saving)
# -----------------------------
def best_eval_from_log_history(trainer: Trainer):
    best = None
    for entry in trainer.state.log_history:
        if "eval_f1" in entry:
            if (best is None) or (entry["eval_f1"] > best["eval_f1"]):
                best = entry
    if best is None:
        best = trainer.evaluate()
    return best

# -----------------------------
# Nested CV per model
# -----------------------------
def run_nested_cv_for_model(model_name: str, model_ckpt: str):
    set_seed(SEED)

    tokenizer = AutoTokenizer.from_pretrained(model_ckpt)

    # Ensure pad token exists (important for some checkpoints)
    added_pad = False
    if tokenizer.pad_token is None:
        if tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token
        else:
            tokenizer.add_special_tokens({"pad_token": "[PAD]"})
            added_pad = True

    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    # Pre-tokenize once per model (dynamic padding happens in collator)
    encodings = tokenizer(
        texts,
        truncation=True,
        max_length=max_length,
        padding=False,
    )

    # Adjust folds if minority class is too small
    outer_splits = adjust_splits_if_needed(y, OUTER_SPLITS)
    if outer_splits != OUTER_SPLITS:
        print(f"[WARN] {model_name}: OUTER_SPLITS {OUTER_SPLITS} -> {outer_splits} (minority class too small).")

    outer_cv = StratifiedKFold(n_splits=outer_splits, shuffle=True, random_state=SEED)
    inner_grid = list(product(learning_rates, weight_decays, warmup_ratios))

    outer_fold_records = []

    for outer_fold, (outer_train_idx, outer_test_idx) in enumerate(
        outer_cv.split(np.zeros(len(y)), y), start=1
    ):
        print(f"\n[{model_name}] OUTER fold {outer_fold}/{outer_splits}")

        # Inner CV feasibility depends on outer-train label counts
        y_outer_train = y[outer_train_idx]
        inner_splits = adjust_splits_if_needed(y_outer_train, INNER_SPLITS)
        if inner_splits != INNER_SPLITS:
            print(f"[WARN] {model_name} outer{outer_fold}: INNER_SPLITS {INNER_SPLITS} -> {inner_splits}.")

        inner_cv = StratifiedKFold(n_splits=inner_splits, shuffle=True, random_state=SEED)

        # -----------------------------
        # Inner loop: HP search (outer-train only)
        # -----------------------------
        hp_scores = []

        for lr, wd, wr in tqdm(inner_grid, desc=f"{model_name} inner grid (outer{outer_fold})", leave=False):
            inner_fold_metrics = []

            for inner_fold, (inner_tr_rel, inner_val_rel) in enumerate(
                inner_cv.split(np.zeros(len(outer_train_idx)), y_outer_train), start=1
            ):
                inner_train_idx = outer_train_idx[inner_tr_rel]
                inner_val_idx = outer_train_idx[inner_val_rel]

                train_ds = IndexedDataset(encodings, y, inner_train_idx)
                val_ds = IndexedDataset(encodings, y, inner_val_idx)

                class_weights = compute_class_weights_for_indices(y, inner_train_idx)

                run_id = f"{model_name}_outer{outer_fold}_lr{lr}_wd{wd}_wr{wr}_inner{inner_fold}"
                tmp_dir = os.path.join(RESULTS_DIR, "tmp_inner", run_id)

                training_args = TrainingArguments(
                    output_dir=tmp_dir,
                    eval_strategy="epoch",
                    save_strategy="no",          # reduce I/O in inner CV
                    logging_strategy="epoch",
                    per_device_train_batch_size=per_device_batch_size,
                    per_device_eval_batch_size=per_device_batch_size,
                    num_train_epochs=num_train_epochs,
                    learning_rate=lr,
                    weight_decay=wd,
                    warmup_ratio=wr,
                    lr_scheduler_type="linear",
                    report_to="none",
                    fp16=False,
                    seed=SEED,
                    data_seed=SEED,
                    metric_for_best_model="eval_f1",
                    greater_is_better=True,
                    load_best_model_at_end=False,
                )

                model = AutoModelForSequenceClassification.from_pretrained(model_ckpt, num_labels=2).to(device)

                # If we added tokens (rare), resize embeddings
                if added_pad:
                    model.resize_token_embeddings(len(tokenizer))

                if model.config.pad_token_id is None and tokenizer.pad_token_id is not None:
                    model.config.pad_token_id = tokenizer.pad_token_id

                trainer = WeightedTrainer(
                    model=model,
                    args=training_args,
                    train_dataset=train_ds,
                    eval_dataset=val_ds,
                    tokenizer=tokenizer,
                    data_collator=data_collator,
                    compute_metrics=compute_metrics,
                    callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
                    class_weights=class_weights,
                )

                trainer.train()
                best_inner = best_eval_from_log_history(trainer)

                inner_fold_metrics.append(
                    {
                        "eval_f1": float(best_inner.get("eval_f1", 0.0)),
                        "eval_pr_auc": float(best_inner.get("eval_pr_auc", 0.0)),
                        "eval_recall": float(best_inner.get("eval_recall", 0.0)),
                        "eval_precision": float(best_inner.get("eval_precision", 0.0)),
                        "eval_roc_auc": float(best_inner.get("eval_roc_auc", 0.0)),
                        "eval_mcc": float(best_inner.get("eval_mcc", 0.0)),
                        "eval_accuracy": float(best_inner.get("eval_accuracy", 0.0)),
                    }
                )

                del trainer, model
                torch.cuda.empty_cache()
                gc.collect()

            # Average inner-fold performance for this HP combo
            avg = {k: float(np.mean([m[k] for m in inner_fold_metrics])) for k in inner_fold_metrics[0].keys()}
            hp_scores.append(
                {
                    "learning_rate": lr,
                    "weight_decay": wd,
                    "warmup_ratio": wr,
                    **avg,
                }
            )

        # Select best HPs (primary: F1; tie-breakers: PR-AUC, Recall, MCC)
        hp_scores_sorted = sorted(
            hp_scores,
            key=lambda d: (d["eval_f1"], d["eval_pr_auc"], d["eval_recall"], d["eval_mcc"]),
            reverse=True,
        )
        best_hp = hp_scores_sorted[0]
        print(
            f"[{model_name}] Best HPs (outer{outer_fold}): "
            f"lr={best_hp['learning_rate']} wd={best_hp['weight_decay']} wr={best_hp['warmup_ratio']} "
            f"(inner avg F1={best_hp['eval_f1']:.4f}, PR-AUC={best_hp['eval_pr_auc']:.4f})"
        )

        # -----------------------------
        # Outer loop training:
        # Train on outer_fit, early stop/select on outer_val, evaluate ONCE on outer_test
        # -----------------------------
        outer_fit_idx, outer_val_idx = stratified_train_val_from_outer_train(
            outer_train_idx, y, OUTER_VAL_RATIO, SEED
        )

        train_ds_outer = IndexedDataset(encodings, y, outer_fit_idx)
        val_ds_outer = IndexedDataset(encodings, y, outer_val_idx)
        test_ds_outer = IndexedDataset(encodings, y, outer_test_idx)

        class_weights_outer = compute_class_weights_for_indices(y, outer_fit_idx)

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
            learning_rate=best_hp["learning_rate"],
            weight_decay=best_hp["weight_decay"],
            warmup_ratio=best_hp["warmup_ratio"],
            lr_scheduler_type="linear",
            metric_for_best_model="eval_f1",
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
            eval_dataset=val_ds_outer,  # IMPORTANT: outer-val, not outer-test
            tokenizer=tokenizer,
            data_collator=data_collator,
            compute_metrics=compute_metrics,
            callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
            class_weights=class_weights_outer,
        )

        start_time = time.time()
        trainer_outer.train()
        train_time_sec = time.time() - start_time

        # Final evaluation on outer-test (no training decisions)
        pred_out = trainer_outer.predict(test_ds_outer)
        logits = pred_out.predictions
        y_true_test = pred_out.label_ids

        probs_pos = torch.softmax(torch.tensor(logits), dim=-1).numpy()[:, 1]
        y_pred_test = (probs_pos >= 0.5).astype(int)

        test_metrics = metrics_from_logits(logits, y_true_test, threshold=0.5)

        # Save FULL rows + predictions for error analysis
        err_counts = save_fold_error_analysis_fullrow(
            save_dir=ERROR_DIR,
            model_name=model_name,
            outer_fold=outer_fold,
            test_indices=np.array(outer_test_idx),
            df_all=df_1,                 # <-- full original dataframe (entire row output)
            y_true=y_true_test,
            probs_pos=probs_pos,
            y_pred=y_pred_test,
        )

        record = {
            "model_name": model_name,
            "model_ckpt": model_ckpt,
            "outer_fold": outer_fold,
            "outer_splits": outer_splits,
            "inner_splits": inner_splits,
            "best_hp": best_hp,
            "test_metrics": test_metrics,
            "error_counts": err_counts,
            "train_time_sec": float(train_time_sec),
        }
        outer_fold_records.append(record)

        print(
            f"[{model_name}] OUTER{outer_fold} TEST | "
            f"F1={test_metrics['f1']:.4f} PR-AUC={test_metrics['pr_auc']:.4f} ROC-AUC={test_metrics['roc_auc']:.4f} "
            f"Rec={test_metrics['recall']:.4f} Prec={test_metrics['precision']:.4f} "
            f"MCC={test_metrics['mcc']:.4f} Acc={test_metrics['accuracy']:.4f} | "
            f"errors={err_counts} | time={train_time_sec/60:.2f} min"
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
        raise ValueError("MODELS is empty or undefined. Please define MODELS = {name: checkpoint, ...} before running.")

    all_outer_records = []

    for model_name, model_ckpt in tqdm(list(MODELS.items()), desc="Models (nested CV)"):
        model_records = run_nested_cv_for_model(model_name, model_ckpt)
        all_outer_records.extend(model_records)

        with open(os.path.join(RESULTS_DIR, f"{model_name}_outer_records.json"), "w") as f:
            json.dump(model_records, f, indent=2)

    # Flatten outer fold records to CSV
    flat_rows = []
    for r in all_outer_records:
        row = {
            "model_name": r["model_name"],
            "model_ckpt": r["model_ckpt"],
            "outer_fold": r["outer_fold"],
            "outer_splits": r["outer_splits"],
            "inner_splits": r["inner_splits"],
            "train_time_sec": r["train_time_sec"],
            # best HPs
            "lr": r["best_hp"]["learning_rate"],
            "wd": r["best_hp"]["weight_decay"],
            "wr": r["best_hp"]["warmup_ratio"],
            # test metrics
            "test_f1": r["test_metrics"]["f1"],
            "test_pr_auc": r["test_metrics"]["pr_auc"],
            "test_roc_auc": r["test_metrics"]["roc_auc"],
            "test_mcc": r["test_metrics"]["mcc"],
            "test_accuracy": r["test_metrics"]["accuracy"],
            "test_precision": r["test_metrics"]["precision"],
            "test_recall": r["test_metrics"]["recall"],
            # error counts
            "n_FP": r["error_counts"].get("FP", 0),
            "n_FN": r["error_counts"].get("FN", 0),
            "n_OK": r["error_counts"].get("OK", 0),
        }
        flat_rows.append(row)

    df_outer = pd.DataFrame(flat_rows)
    df_outer.to_csv(os.path.join(RESULTS_DIR, "metrics_outer_folds.csv"), index=False)

    # Summary mean ± std across outer folds per model
    summary_rows = []
    for model_name in df_outer["model_name"].unique():
        sub = df_outer[df_outer["model_name"] == model_name].copy()

        def mean_std(col):
            vals = sub[col].astype(float).to_numpy()
            mean = float(np.mean(vals))
            std = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            return mean, std

        f1_m, f1_s = mean_std("test_f1")
        pr_m, pr_s = mean_std("test_pr_auc")
        roc_m, roc_s = mean_std("test_roc_auc")
        mcc_m, mcc_s = mean_std("test_mcc")
        acc_m, acc_s = mean_std("test_accuracy")

        summary_rows.append(
            {
                "model_name": model_name,
                "outer_folds_used": int(sub["outer_fold"].nunique()),
                "test_f1_mean": f1_m,
                "test_f1_std": f1_s,
                "test_pr_auc_mean": pr_m,
                "test_pr_auc_std": pr_s,
                "test_roc_auc_mean": roc_m,
                "test_roc_auc_std": roc_s,
                "test_mcc_mean": mcc_m,
                "test_mcc_std": mcc_s,
                "test_accuracy_mean": acc_m,
                "test_accuracy_std": acc_s,
                "avg_train_time_min": float(sub["train_time_sec"].mean() / 60.0),
                "most_common_lr": sub["lr"].mode().iloc[0],
                "most_common_wd": sub["wd"].mode().iloc[0],
                "most_common_wr": sub["wr"].mode().iloc[0],
            }
        )

    df_summary = pd.DataFrame(summary_rows).sort_values("test_f1_mean", ascending=False)
    df_summary.to_csv(os.path.join(RESULTS_DIR, "metrics_summary_by_model.csv"), index=False)

    print("\n=== Summary (mean ± std across outer folds) ===")
    for _, s in df_summary.iterrows():
        print(
            f"{s['model_name']:<18} | "
            f"F1={s['test_f1_mean']:.4f}±{s['test_f1_std']:.4f} | "
            f"PR-AUC={s['test_pr_auc_mean']:.4f}±{s['test_pr_auc_std']:.4f} | "
            f"ROC-AUC={s['test_roc_auc_mean']:.4f}±{s['test_roc_auc_std']:.4f} | "
            f"MCC={s['test_mcc_mean']:.4f}±{s['test_mcc_std']:.4f} | "
            f"Acc={s['test_accuracy_mean']:.4f}±{s['test_accuracy_std']:.4f} | "
            f"avg_time={s['avg_train_time_min']:.2f} min"
        )

    print(f"\nSaved fold metrics to: {os.path.join(RESULTS_DIR, 'metrics_outer_folds.csv')}")
    print(f"Saved summary metrics to: {os.path.join(RESULTS_DIR, 'metrics_summary_by_model.csv')}")
    print(f"Saved FULL-row error analysis CSVs to: {ERROR_DIR}")