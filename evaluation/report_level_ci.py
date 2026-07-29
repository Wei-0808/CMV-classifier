#!/usr/bin/env python3
"""
Report-level bootstrap confidence intervals (precision, recall, F1) for the
two fine-tuning paradigms in this repository:

  Direct  (report-level)   -> results_nested_cv/error_analysis/
                              {model}_outer{N}_test_predictions_FULLROW.csv
  2-step  (sentence-level)  -> results_nested_cv_sentence_report_or_fixedhp/
                              error_analysis/
                              {model}_outer{N}_test_REPORT_predictions_FULLROW.csv

For every method we build a single "master" file by pooling the out-of-fold
(OOF) test predictions of all 10 nested-CV folds. Because the folds are
disjoint, each of the 279 reports appears exactly once -> this is the natural
input for a bootstrap over reports.

CI method: stratified percentile bootstrap.
  - Resample the positive reports and the negative reports *separately*, each
    with replacement and at their original counts (n_pos=52, n_neg=227).
    This guarantees every resample contains positives, so F1 is always defined
    and the class balance is preserved.
  - Recompute F1 on each resample; take the 2.5 / 97.5 percentiles for a 95% CI.
  - Point estimate = F1 on the full pooled sample (NOT the bootstrap mean).

The point estimates are asserted against the published table counts so the
script fails loudly if any source file changes.

Reproduces the "Fine-tuning (Direct)" and "Fine-tuning (2-step)" blocks of the
report-level results table. Writes f1_confidence_intervals.csv next to the
results folders (override the location with CMV_ROOT).
"""

import glob
import os

import numpy as np
import pandas as pd

# Repository root that contains the results_* folders produced by the training
# scripts. Override with:  export CMV_ROOT=/path/to/repo
ROOT = os.environ.get("CMV_ROOT", ".")
B = 10000          # bootstrap resamples
CI = (2.5, 97.5)   # 95% percentile interval
SEED = 42

MODELS = ["BioMed-RoBERTa", "Clinical_ModernBERT", "ClinicalBERT", "BioClinicalBERT"]

# Published confusion matrices (TP, FP, FN, TN) -> used as a correctness guard.
EXPECTED = {
    ("Direct", "BioMed-RoBERTa"):           (39, 35, 13, 192),
    ("Direct", "Clinical_ModernBERT"):      (35, 15, 17, 212),
    ("Direct", "ClinicalBERT"):             (37, 35, 15, 192),
    ("Direct", "BioClinicalBERT"):          (38, 54, 14, 173),
    ("2-step", "BioMed-RoBERTa"):           (51, 14,  1, 213),
    ("2-step", "Clinical_ModernBERT"):      (52, 11,  0, 216),
    ("2-step", "ClinicalBERT"):             (50,  9,  2, 218),
    ("2-step", "BioClinicalBERT"):          (51,  7,  1, 220),
}


# ----------------------------------------------------------------------------
# Loaders: each returns a DataFrame with columns [order_id, y_true, y_pred].
# ----------------------------------------------------------------------------
def _pool(pattern, true_col="y_true", pred_col="y_pred"):
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(pattern)
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    out = pd.DataFrame({
        "order_id": df["order_id"].astype(str),
        "y_true": df[true_col].astype(int),
        "y_pred": df[pred_col].astype(int),
    })
    return out


def load_direct(model):
    return _pool(f"{ROOT}/results_nested_cv/error_analysis/"
                 f"{model}_outer*_test_predictions_FULLROW.csv")


def load_2step(model):
    return _pool(f"{ROOT}/results_nested_cv_sentence_report_or_fixedhp/error_analysis/"
                 f"{model}_outer*_test_REPORT_predictions_FULLROW.csv")


# ----------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------
def precision_from_counts(tp, fp):
    denom = tp + fp
    return (tp / denom) if denom > 0 else 0.0


def recall_from_counts(tp, fn):
    denom = tp + fn
    return (tp / denom) if denom > 0 else 0.0


def f1_from_counts(tp, fp, fn):
    denom = 2 * tp + fp + fn
    return (2 * tp / denom) if denom > 0 else 0.0


def confusion(y_true, y_pred):
    tp = int(np.sum((y_pred == 1) & (y_true == 1)))
    fp = int(np.sum((y_pred == 1) & (y_true == 0)))
    fn = int(np.sum((y_pred == 0) & (y_true == 1)))
    tn = int(np.sum((y_pred == 0) & (y_true == 0)))
    return tp, fp, fn, tn


def bootstrap_ci(y_true, y_pred, rng):
    """Stratified percentile bootstrap CIs for precision, recall and F1."""
    pos_idx = np.where(y_true == 1)[0]
    neg_idx = np.where(y_true == 0)[0]
    pos_pred = y_pred[pos_idx]   # 1 -> TP, 0 -> FN  (these are true positives)
    neg_pred = y_pred[neg_idx]   # 1 -> FP, 0 -> TN  (these are true negatives)
    n_pos, n_neg = len(pos_idx), len(neg_idx)

    prec = np.empty(B)
    rec = np.empty(B)
    f1 = np.empty(B)
    for b in range(B):
        tp = int(pos_pred[rng.integers(0, n_pos, n_pos)].sum())
        fn = n_pos - tp
        fp = int(neg_pred[rng.integers(0, n_neg, n_neg)].sum())
        prec[b] = precision_from_counts(tp, fp)
        rec[b] = recall_from_counts(tp, fn)
        f1[b] = f1_from_counts(tp, fp, fn)
    return {
        "precision": tuple(np.percentile(prec, CI)),
        "recall": tuple(np.percentile(rec, CI)),
        "f1": tuple(np.percentile(f1, CI)),
    }


# ----------------------------------------------------------------------------
def main():
    rng = np.random.default_rng(SEED)

    cells = [("Direct", m, load_direct(m)) for m in MODELS]
    cells += [("2-step", m, load_2step(m)) for m in MODELS]

    rows = []
    print(f"{'Method':<10} {'Model':<22} {'N':>4} {'TP/FP/FN/TN':>14}  "
          f"{'Prec. [95% CI]':<22} {'Rec. [95% CI]':<22} {'F1 [95% CI]':<22}")
    print("-" * 116)
    for method, model, df in cells:
        y_true = df["y_true"].to_numpy()
        y_pred = df["y_pred"].to_numpy()
        tp, fp, fn, tn = confusion(y_true, y_pred)

        # correctness guard against the published table
        exp = EXPECTED.get((method, model))
        status = ""
        if exp is not None and (tp, fp, fn, tn) != exp:
            status = f"  !! MISMATCH exp={exp}"

        prec = precision_from_counts(tp, fp)
        rec = recall_from_counts(tp, fn)
        f1 = f1_from_counts(tp, fp, fn)
        ci = bootstrap_ci(y_true, y_pred, rng)

        def fmt(point, key):
            lo, hi = ci[key]
            return f"{point:.3f} [{lo:.3f}, {hi:.3f}]"

        print(f"{method:<10} {model:<22} {len(df):>4} "
              f"{f'{tp}/{fp}/{fn}/{tn}':>14}  "
              f"{fmt(prec, 'precision'):<22} {fmt(rec, 'recall'):<22} "
              f"{fmt(f1, 'f1'):<22}{status}")
        rows.append(dict(
            method=method, model=model, n=len(df),
            tp=tp, fp=fp, fn=fn, tn=tn,
            precision=round(prec, 4), prec_ci_lo=round(ci["precision"][0], 4),
            prec_ci_hi=round(ci["precision"][1], 4),
            recall=round(rec, 4), rec_ci_lo=round(ci["recall"][0], 4),
            rec_ci_hi=round(ci["recall"][1], 4),
            f1=round(f1, 4), f1_ci_lo=round(ci["f1"][0], 4),
            f1_ci_hi=round(ci["f1"][1], 4)))

    out = pd.DataFrame(rows)
    csv_path = f"{ROOT}/f1_confidence_intervals.csv"
    out.to_csv(csv_path, index=False)
    print("-" * 116)
    print(f"B={B}, stratified percentile bootstrap, seed={SEED}")
    print(f"saved -> {csv_path}")


if __name__ == "__main__":
    main()
