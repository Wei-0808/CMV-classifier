#!/usr/bin/env python3
"""
SENTENCE-level bootstrap confidence intervals (precision, recall, F1) for the
2-step classifier.

Unit-of-analysis caveat: sentences inside the same report are NOT independent,
so a naive sentence-level bootstrap would pretend there are 10,073 independent
observations when there are really only 279 independent clusters (reports) and
would badly understate the CI width.

We therefore use a CLUSTER bootstrap, stratified by report label (consistent
with the report-level analysis in f1_confidence_intervals.py):
  - The resampling unit is the report (order_id), not the sentence.
  - Resample the 52 positive reports and the 227 negative reports separately,
    each with replacement at their original counts; a drawn report contributes
    ALL of its sentences (with multiplicity).
  - Recompute the sentence-level F1 on each resample; 2.5 / 97.5 percentiles.

Because F1 is a function of summed TP/FP/FN, we precompute each report's
sentence-level (tp, fp, fn) contribution and just sum over the sampled reports.

Source: results_nested_cv_sentence_report_or_fixedhp/error_analysis/
        {model}_outer{N}_test_SENTENCE_predictions_FULLROW.csv  (10 folds pooled)
"""

import glob
import os

import numpy as np
import pandas as pd

# Repository root that contains the results_* folders produced by the training
# scripts. Override with:  export CMV_ROOT=/path/to/repo
ROOT = os.environ.get("CMV_ROOT", ".")
SENT_DIR = f"{ROOT}/results_nested_cv_sentence_report_or_fixedhp/error_analysis"
B = 10000
CI = (2.5, 97.5)
SEED = 42

MODELS = ["BioMed-RoBERTa", "Clinical_ModernBERT", "ClinicalBERT", "BioClinicalBERT"]

# published sentence-level confusion matrices (TP, FP, FN, TN) -> correctness guard
EXPECTED = {
    "BioMed-RoBERTa":      (152, 23, 10, 9888),
    "Clinical_ModernBERT": (152, 18, 10, 9893),
    "ClinicalBERT":        (144, 14, 18, 9897),
    "BioClinicalBERT":     (150, 14, 12, 9897),
}


def load_sentence(model):
    files = sorted(glob.glob(f"{SENT_DIR}/{model}_outer*_test_SENTENCE_predictions_FULLROW.csv"))
    if len(files) != 10:
        raise FileNotFoundError(f"{model}: expected 10 folds, found {len(files)}")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    return pd.DataFrame({
        "order_id": df["order_id"].astype(str),
        "y_report": df["y_report"].astype(int),     # report-level label (stratum)
        "y_true": df["y_true_sent"].astype(int),
        "y_pred": df["y_pred_sent"].astype(int),
    })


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


def cluster_bootstrap_ci(df, rng):
    """Stratified (by report label) cluster bootstrap over reports.

    Returns percentile CIs for precision, recall and F1.
    """
    # per-report sentence-level tp/fp/fn contributions (vectorized, then summed)
    d = df.assign(
        tp=((df.y_pred == 1) & (df.y_true == 1)).astype(int),
        fp=((df.y_pred == 1) & (df.y_true == 0)).astype(int),
        fn=((df.y_pred == 0) & (df.y_true == 1)).astype(int),
    )
    rep = d.groupby("order_id").agg(
        tp=("tp", "sum"), fp=("fp", "sum"), fn=("fn", "sum"),
        y_report=("y_report", "first"),
    )
    pos = rep[rep.y_report == 1]
    neg = rep[rep.y_report == 0]
    pos_tp, pos_fp, pos_fn = pos.tp.to_numpy(), pos.fp.to_numpy(), pos.fn.to_numpy()
    neg_tp, neg_fp, neg_fn = neg.tp.to_numpy(), neg.fp.to_numpy(), neg.fn.to_numpy()
    n_pos, n_neg = len(pos), len(neg)

    prec = np.empty(B)
    rec = np.empty(B)
    f1 = np.empty(B)
    for b in range(B):
        ip = rng.integers(0, n_pos, n_pos)
        ino = rng.integers(0, n_neg, n_neg)
        tp = pos_tp[ip].sum() + neg_tp[ino].sum()
        fp = pos_fp[ip].sum() + neg_fp[ino].sum()
        fn = pos_fn[ip].sum() + neg_fn[ino].sum()
        prec[b] = precision_from_counts(tp, fp)
        rec[b] = recall_from_counts(tp, fn)
        f1[b] = f1_from_counts(tp, fp, fn)
    ci = {
        "precision": tuple(np.percentile(prec, CI)),
        "recall": tuple(np.percentile(rec, CI)),
        "f1": tuple(np.percentile(f1, CI)),
    }
    return ci, (n_pos, n_neg)


def main():
    rng = np.random.default_rng(SEED)
    rows = []
    print(f"{'Model':<22} {'sentences':>9} {'TP/FP/FN/TN':>16}  "
          f"{'Prec. [95% CI]':<22} {'Rec. [95% CI]':<22} {'F1 [95% CI]':<22} "
          f"(cluster bootstrap)")
    print("-" * 116)
    for model in MODELS:
        df = load_sentence(model)
        tp, fp, fn, tn = confusion(df.y_true.to_numpy(), df.y_pred.to_numpy())
        exp = EXPECTED[model]
        status = "" if (tp, fp, fn, tn) == exp else f"  !! MISMATCH exp={exp}"
        prec = precision_from_counts(tp, fp)
        rec = recall_from_counts(tp, fn)
        f1 = f1_from_counts(tp, fp, fn)
        ci, (n_pos, n_neg) = cluster_bootstrap_ci(df, rng)

        def fmt(point, key):
            lo, hi = ci[key]
            return f"{point:.3f} [{lo:.3f}, {hi:.3f}]"

        print(f"{model:<22} {len(df):>9} {f'{tp}/{fp}/{fn}/{tn}':>16}  "
              f"{fmt(prec, 'precision'):<22} {fmt(rec, 'recall'):<22} "
              f"{fmt(f1, 'f1'):<22}{status}")
        rows.append(dict(
            model=model, n_sentences=len(df),
            tp=tp, fp=fp, fn=fn, tn=tn,
            precision=round(prec, 4), prec_ci_lo=round(ci["precision"][0], 4),
            prec_ci_hi=round(ci["precision"][1], 4),
            recall=round(rec, 4), rec_ci_lo=round(ci["recall"][0], 4),
            rec_ci_hi=round(ci["recall"][1], 4),
            f1=round(f1, 4), f1_ci_lo=round(ci["f1"][0], 4),
            f1_ci_hi=round(ci["f1"][1], 4),
            n_pos_reports=n_pos, n_neg_reports=n_neg))
    out = pd.DataFrame(rows)
    csv_path = f"{ROOT}/f1_confidence_intervals_sentence.csv"
    out.to_csv(csv_path, index=False)
    print("-" * 116)
    print(f"B={B}, stratified CLUSTER bootstrap over {rows[0]['n_pos_reports']}+"
          f"{rows[0]['n_neg_reports']} reports, seed={SEED}")
    print(f"saved -> {csv_path}")


if __name__ == "__main__":
    main()
